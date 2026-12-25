# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""An Auto class must hand out the compiled class even when the stock one was looked up before the compiler ran."""

import json
import os
import subprocess
import sys
import types

import pytest

_CHILD = r'''
import os, io, sys, json, contextlib, importlib
model_type, name, touch = sys.argv[1], sys.argv[2], sys.argv[3] == "touch"
os.environ["UNSLOTH_COMPILE_LOCATION"] = os.path.abspath("unsloth_compiled_cache")
from transformers import AutoConfig, AutoModelForCausalLM
config = type(AutoConfig.for_model(model_type))
def looked_up():
    found = AutoModelForCausalLM._model_mapping[config]
    return found if isinstance(found, type) else found[0]
def exported():
    return getattr(importlib.import_module("transformers"), name)
if touch:
    looked_up(), exported()
import unsloth_zoo.compiler
from unsloth_zoo.compiler import unsloth_compile_transformers
unsloth_zoo.compiler.OLD_TRITON_VERSION = False  # Windows runners have no triton: the class is swapped all the same
modeling = importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
before = getattr(modeling, name)
def compile_again():
    with contextlib.redirect_stdout(io.StringIO()):
        unsloth_compile_transformers(
            model_type = model_type, fast_lora_forwards = False, fullgraph = True,
            import_from_cache = False, disable = False, supports_sdpa = [None],
        )
compile_again()
first = getattr(modeling, name)
out = {
    "swapped": first is not before,
    "auto": looked_up() is first,
    "top": exported() is first,
}
# Another dtype regenerates the module: the class of the first pass must not stay behind.
os.environ["UNSLOTH_FORCE_FLOAT32"] = "1" if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "0" else "0"
compile_again()
second = getattr(modeling, name)
out["again"] = second is not first
out["auto_again"] = looked_up() is second
out["top_again"] = exported() is second
print("RESULT", json.dumps(out))
'''


@pytest.mark.parametrize("touch", ["touch", "clean"])
@pytest.mark.parametrize(
    "model_type, name", [("gemma2", "Gemma2ForCausalLM"), ("granite", "GraniteForCausalLM")]
)
def test_auto_class_follows_the_compiled_class(model_type, name, touch, tmp_path):
    env = dict(os.environ, UNSLOTH_IS_PRESENT = "1")
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), env.get("PYTHONPATH", "")]
    )
    ran = subprocess.run(
        [sys.executable, "-c", _CHILD, model_type, name, touch],
        cwd = tmp_path, env = env, capture_output = True, text = True, encoding = "utf-8",
        errors = "replace", timeout = 600,
    )
    lines = [line for line in ran.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, ran.stdout[-2000:] + ran.stderr[-4000:]
    out = json.loads(lines[-1][len("RESULT "):])
    assert out == dict.fromkeys(out, True), out


# One or more per group: text models, vision and audio models, hybrid and MoE models. The second table needs a newer transformers.
_FAMILIES = {
    "gemma2": "Gemma2ForCausalLM",
    "granite": "GraniteForCausalLM",
    "llama": "LlamaForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
    "gpt_oss": "GptOssForCausalLM",
    "gemma3": "Gemma3ForConditionalGeneration",
    "gemma3n": "Gemma3nForConditionalGeneration",
    "qwen2_5_vl": "Qwen2_5_VLForConditionalGeneration",
    "qwen3_vl": "Qwen3VLForConditionalGeneration",
    "qwen3_vl_moe": "Qwen3VLMoeForConditionalGeneration",
    "mistral3": "Mistral3ForConditionalGeneration",
    "llava": "LlavaForConditionalGeneration",
    "mllama": "MllamaForConditionalGeneration",
}
_NEWER_FAMILIES = {
    "gemma4": "Gemma4ForConditionalGeneration",
    "qwen3_5": "Qwen3_5ForConditionalGeneration",
    "qwen3_5_moe": "Qwen3_5MoeForConditionalGeneration",
    "qwen4_moe": "Qwen4MoeForConditionalGeneration",
    "qwen4_exp": "Qwen4ExpForConditionalGeneration",
}
_FAMILY_CHILD = r'''
import os, io, sys, json, contextlib, importlib
os.environ["UNSLOTH_COMPILE_LOCATION"] = os.path.abspath("unsloth_compiled_cache")
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
families, out, stock = json.loads(sys.argv[1]), {}, {}
def looked_up(config, name):
    for auto in (AutoModelForImageTextToText, AutoModelForCausalLM):
        if config in auto._model_mapping:
            found = auto._model_mapping[config]
            found = found if isinstance(found, (tuple, list)) else (found,)
            for one in found:
                if one.__name__ == name:
                    return one
    raise LookupError(name)
for model_type, name in families.items():
    try:
        config = type(AutoConfig.for_model(model_type))
    except (ValueError, KeyError):
        out[model_type] = "unknown to this transformers"
        continue
    stock[model_type] = (config, name, looked_up(config, name))
import unsloth_zoo.compiler
from unsloth_zoo.compiler import unsloth_compile_transformers
unsloth_zoo.compiler.OLD_TRITON_VERSION = False
for model_type, (config, name, before) in stock.items():
    with contextlib.redirect_stdout(io.StringIO()):
        unsloth_compile_transformers(
            model_type = model_type, fast_lora_forwards = False, fullgraph = True,
            import_from_cache = False, disable = False, supports_sdpa = [None],
        )
    current = getattr(importlib.import_module(before.__module__), name)
    out[model_type] = [current is not before, looked_up(config, name) is current]
print("RESULT", json.dumps(out))
'''


def test_every_family_group_hands_out_the_current_class(tmp_path):
    env = dict(os.environ, UNSLOTH_IS_PRESENT = "1")
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), env.get("PYTHONPATH", "")]
    )
    ran = subprocess.run(
        [sys.executable, "-c", _FAMILY_CHILD, json.dumps({**_FAMILIES, **_NEWER_FAMILIES})],
        cwd = tmp_path, env = env, capture_output = True, text = True, encoding = "utf-8",
        errors = "replace", timeout = 1200,
    )
    lines = [line for line in ran.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, ran.stdout[-2000:] + ran.stderr[-4000:]
    out = json.loads(lines[-1][len("RESULT "):])
    absent = {family for family, result in out.items() if isinstance(result, str)}
    assert absent <= set(_NEWER_FAMILIES), absent
    checked = {family: result for family, result in out.items() if family not in absent}
    stale = [family for family, (_, right) in checked.items() if not right]
    assert not stale, stale
    # The check means something only where Unsloth replaces the class.
    replaced = {family for family, (swapped, _) in checked.items() if swapped}
    vision = {"gemma3", "gemma3n", "qwen2_5_vl", "qwen3_vl", "mistral3", "llava", "mllama"}
    assert {"gemma2", "granite"} | vision <= replaced, set(checked) - replaced


def test_only_classes_of_this_modeling_file_are_replaced(monkeypatch):
    from unsloth_zoo.compiler import _sync_package_classes

    where = "_unsloth_fake_pkg.modeling_fake"
    package, modeling = types.ModuleType("_unsloth_fake_pkg"), types.ModuleType(where)
    monkeypatch.setitem(sys.modules, "_unsloth_fake_pkg", package)
    monkeypatch.setitem(sys.modules, where, modeling)

    def make(name, module):
        return type(name, (), {"__module__": module})

    names = ["Stock", "Foreign", "Absent", "Function"]
    for name in names:
        setattr(modeling, name, make(name, "unsloth_compiled_module_fake"))
    package.Stock = make("Stock", where)
    package.Foreign = foreign = make("Foreign", "someone_else")
    package.Function = function = lambda: None
    _sync_package_classes(modeling, where, names)
    assert package.Stock is modeling.Stock
    assert package.Foreign is foreign
    assert package.Function is function
    assert "Absent" not in vars(package)
