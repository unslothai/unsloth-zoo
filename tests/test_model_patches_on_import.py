# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Patches that run when their model is imported leave the same models as patches that run at start."""

import json
import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("transformers")

_ROOT = pathlib.Path(__file__).resolve().parents[1]

_COMMON = r"""
import builtins, importlib, inspect, json, os, sys, types
import torch
import unsloth_zoo
from unsloth_zoo import model_patches_on_import as on_import
from unsloth_zoo.fused_losses.forward_install import install_modeling_import_hook
from unsloth_zoo.temporary_patches import TEMPORARY_PATCHES
install_modeling_import_hook()  # unsloth_zoo itself does so only with a GPU build of torch
MODELS = "transformers.models."
"""

_STATE = _COMMON + r"""
how = os.environ["_HOW"]
if how != "start":
    on_import.run_with(lambda patch: patch())
def run_phase():
    for patch in [x for x in TEMPORARY_PATCHES if not on_import.is_waiting(x)]:
        patch()
on_import._running.importing = True  # no patch may ask the GPU meanwhile
run_phase()
if "_LOAD_PHASE" in os.environ:
    # The load of a model on a float16 GPU: the forced float32 patches import Qwen3 MoE and Gemma 4 in between.
    os.environ["UNSLOTH_FORCE_FLOAT32"] = "1"
    run_phase()
on_import._running.importing = False
loaded = sorted(on_import.WATCHED & set(sys.modules))

def load(name):
    try: importlib.import_module(name)
    except Exception: pass

def where(value):
    found = []
    while value is not None and len(found) < 20:
        value = getattr(value, "__func__", value)
        code = getattr(value, "__code__", None)
        if code is None: break
        found.append((os.path.basename(code.co_filename), code.co_firstlineno, len(code.co_code)))
        value = getattr(value, "__wrapped__", None)
    return found

def state_of(names):
    state = {}
    for name in names:
        for key, value in list(vars(sys.modules[name]).items()):
            if isinstance(value, types.FunctionType): state[f"{name}:{key}"] = where(value)
            elif isinstance(value, type) and value.__module__ == name:
                state[f"{name}:{key}"] = [
                    (k, where(v) or (v if isinstance(v, (bool, int, str)) else type(v).__name__))
                    for k, v in sorted(vars(value).items()) if (where(v) or "unsloth" in k)
                    # What a second pass over a patched model saves as its original is the first patch.
                    and not ("_LOAD_PHASE" in os.environ and k.startswith("_original_"))]
    return state

names = sorted(on_import.WATCHED, reverse = how == "reversed")
try: import peft
except ImportError: peft = None
# TRL's trainers capture it when they are imported, before any model is.
state = {} if how == "alone" or peft is None else {"peft:get_peft_model": where(peft.get_peft_model)}
if how in ("alone", "start") and hasattr(os, "fork"):
    # One model per process: nothing else has to be imported for its patches to be complete.
    for name in names:
        read, write = os.pipe()
        if os.fork() == 0:
            load(name)
            with os.fdopen(write, "w") as file: json.dump(state_of([name] if name in sys.modules else []), file)
            os._exit(0)
        os.close(write)
        with os.fdopen(read) as file: state.update({f"alone:{k}": v for k, v in json.load(file).items()})
        os.wait()
if how != "alone":
    with torch.device("meta" if how == "meta" else "cpu"):
        for name in names: load(name)
    state.update(state_of(sorted(on_import.WATCHED & set(sys.modules))))
print("RESULT " + json.dumps(dict(state = state, loaded = loaded, sizes = [len(names), len(state)])))
"""

_ASKED = _COMMON + r"""
asked, current = {}, [None]
real_import, real_module = builtins.__import__, importlib.import_module

def note(name):
    if current[0] and name.startswith(MODELS) and name.count(".") > 2: asked.setdefault(current[0], set()).add(name)

def spy_import(name, globals = None, locals = None, fromlist = (), level = 0):
    if not level and "unsloth_zoo" in ((globals or {}).get("__name__") or ""):
        note(name)
        if name.startswith(MODELS) and name.count(".") == 2:
            for x in fromlist or (): note(f"{name}.{x}")
    return real_import(name, globals, locals, fromlist, level)

def spy_module(name, package = None):
    note(name)
    return real_module(name, package)

builtins.__import__, importlib.import_module = spy_import, spy_module
for patch in TEMPORARY_PATCHES:
    current[0] = patch.__name__
    try: patch()
    except Exception: pass
current[0] = None
print("RESULT " + json.dumps({k: sorted(x for x in v if x.rsplit(".", 1)[-1].partition("_")[0] in
    ("modeling", "configuration", "processing", "image", "video", "feature")) for k, v in asked.items()}))
"""


def _run(code, **env):
    path = os.pathsep.join([str(_ROOT), *filter(None, [os.environ.get("PYTHONPATH")])])
    env = {**os.environ, "PYTHONPATH": path, "UNSLOTH_ALLOW_CPU": "1", "UNSLOTH_IS_PRESENT": "1", **env}
    run = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, env = env, timeout = 1200)
    lines = [x for x in run.stdout.splitlines() if x.startswith("RESULT ")]
    assert run.returncode == 0 and lines, run.stderr[-3000:]
    return json.loads(lines[-1][len("RESULT "):])


@pytest.fixture(scope = "module")
def patched_at_start():
    return _run(_STATE, _HOW = "start")


@pytest.mark.parametrize("how", ["import", "reversed", "meta", "alone"])
def test_the_models_are_patched_as_at_start(patched_at_start, how):
    if how == "alone" and not hasattr(os, "fork"):
        pytest.skip("one process per model needs os.fork")
    late = _run(_STATE, _HOW = how)
    wanted = {k: v for k, v in patched_at_start["state"].items() if k.startswith("alone:") == (how == "alone")}
    assert len(patched_at_start["loaded"]) > 20 and patched_at_start["sizes"][1] > 200
    # The point of waiting: hardly any model is imported before it is used.
    assert len(late["loaded"]) < len(patched_at_start["loaded"]) / 2, late["loaded"]
    differ = [k for k, v in wanted.items() if late["state"].get(k) != v]
    assert wanted and not differ and set(late["state"]) == set(wanted), differ[:5]


def test_a_model_imported_during_or_after_the_patches_of_a_load():
    start, late = (_run(_STATE, _HOW = how, _LOAD_PHASE = "1", UNSLOTH_FORCE_FLOAT32 = "0")["state"]
                   for how in ("start", "import"))
    start = {k: v for k, v in start.items() if not k.startswith("alone:")}
    differ = [k for k, v in start.items() if late.get(k) != v]
    assert start and not differ and set(late) == set(start), differ[:5]


def test_the_compiler_reads_the_forward_that_was_chosen_on_this_machine():
    # At the import of the model the choice has to wait, and the source of a forward that waits cannot be compiled.
    code = _COMMON + (
        "import importlib\n"
        "name = 'transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe'\n"
        "on_import.run_with(lambda patch: patch())\n"
        "experts = importlib.import_module(name).Qwen3VLMoeTextExperts\n"
        "waits = lambda: '_resolved' in experts.forward.__code__.co_freevars\n"
        "before = waits()\n"
        "on_import.patch_before_compile(name)\n"
        "print('RESULT ' + json.dumps([before, waits(), on_import.is_patching()]))\n"
    )
    assert _run(code) == [True, False, False]


def test_every_patch_names_the_models_it_imports():
    from unsloth_zoo.model_patches_on_import import PATCHED_MODULES

    # At start on purpose, see PATCHED_MODULES; the first five import only configs and mappings.
    at_start = {
        "patch_ministral3_config_mapping", "patch_mamba_kernels_missing_fallback", "patch_vendor_fla",
        "patch_trl_vision_model_mapping", "patch_config_model_type_from_architectures",
        *(x for x in _run(_COMMON + "print('RESULT ' + json.dumps([p.__name__ for p in TEMPORARY_PATCHES]))")
          if "Gemma3" in x and "Gemma3n" not in x or "gemma3_" in x or "Csm" in x),
    }
    asked = _run(_ASKED)
    assert len(asked) > 40
    missing = {
        patch: sorted(set(modules) - set(PATCHED_MODULES.get(patch, ())))
        for patch, modules in asked.items()
        if patch not in at_start
    }
    missing = {patch: modules for patch, modules in missing.items() if modules}
    assert not missing, f"add these to PATCHED_MODULES in model_patches_on_import.py: {missing}"


def test_the_switch_and_a_caller_without_run_with_patch_at_start():
    code = _COMMON + (
        "on = lambda: sum(map(on_import.is_waiting, TEMPORARY_PATCHES))\n"
        "before = on()\n"
        "on_import.run_with(lambda patch: patch())\n"
        "print('RESULT ' + json.dumps([before, on()]))\n"
    )
    assert _run(code)[0] == 0 and _run(code)[1] > 40
    assert _run(code, UNSLOTH_LAZY_MODEL_PATCHES = "0") == [0, 0]
    assert _run(code, UNSLOTH_FUSED_FORWARD = "0") == [0, 0]
