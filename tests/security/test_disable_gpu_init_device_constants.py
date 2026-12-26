# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import ast
import importlib.util
import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
INIT_PY = REPO_ROOT / "unsloth_zoo" / "__init__.py"

_NAMES = ("DEVICE_TYPE", "DEVICE_TYPE_TORCH", "DEVICE_COUNT", "ALLOW_PREQUANTIZED_MODELS")


def _mlx_branch_is_live() -> bool:
    """Copies is_mlx_available(); importing it would load the package under test."""
    return (
        os.environ.get("UNSLOTH_FORCE_GPU_PATH", "0") != "1"
        and platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and importlib.util.find_spec("mlx") is not None
    )


def _load_real_predicate():
    path = REPO_ROOT / "unsloth_zoo" / "mlx" / "runtime.py"
    spec = importlib.util.spec_from_file_location("_zoo_mlx_runtime_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.is_mlx_available


# Under MLX the constants bind eagerly, so the no-torch check would pass vacuously.
_needs_lazy_path = pytest.mark.skipif(
    _mlx_branch_is_live(),
    reason = "MLX branch defines the device constants eagerly; the lazy path is not taken",
)

# compiler imports torch at module scope; torch-less Apple Silicon is supported.
_needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason = "torch is not installed; unsloth_zoo.compiler cannot import by design",
)


def _public_upper_names(body) -> set:
    found = set()
    stack = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        targets = ()
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = (node.target,)
        for target in targets:
            for leaf in ast.walk(target):
                if isinstance(leaf, ast.Name) and leaf.id.isupper():
                    found.add(leaf.id)
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.asname or alias.name
                if name.isupper():
                    found.add(name)
        stack.extend(ast.iter_child_nodes(node))
    return {name for name in found if not name.startswith("_")}


def _cross_path_contract() -> set:
    """Names bound by both MLX and normal branches; the skip path must keep them."""
    tree = ast.parse(INIT_PY.read_text(encoding = "utf-8"))
    mlx, normal = set(), set()
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = ast.unparse(node.test)
        if "_is_mlx_only" in test:
            mlx |= _public_upper_names(node.body)
        elif test == "not _SKIP_GPU_INIT":
            normal |= _public_upper_names(node.body)
    assert mlx, "could not find the MLX branch in __init__.py; this test needs rewriting"
    assert normal, "could not find the normal branch in __init__.py; this test needs rewriting"
    return mlx & normal


def _run(code: str, skip_gpu_init: bool = True) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    if skip_gpu_init:
        env["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"
    else:
        env.pop("UNSLOTH_ZOO_DISABLE_GPU_INIT", None)
    # CI has no accelerator; get_device_type honours UNSLOTH_ALLOW_CPU.
    env.setdefault("UNSLOTH_ALLOW_CPU", "1")
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd = str(REPO_ROOT),
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )


@pytest.mark.parametrize("name", _NAMES)
def test_device_constant_is_importable_under_the_skip(name):
    result = _run(f"from unsloth_zoo import {name}\nprint(repr({name}))\n")
    assert result.returncode == 0, (
        f"`from unsloth_zoo import {name}` failed under "
        f"UNSLOTH_ZOO_DISABLE_GPU_INIT=1:\n{result.stderr}"
    )


@_needs_torch
def test_the_module_that_actually_broke_imports():
    result = _run("import unsloth_zoo.compiler\nprint('ok')\n")
    assert result.returncode == 0, (
        "unsloth_zoo.compiler failed to import under "
        f"UNSLOTH_ZOO_DISABLE_GPU_INIT=1:\n{result.stderr}"
    )


@_needs_lazy_path
@_needs_torch
def test_importing_the_package_does_not_pull_in_torch():
    result = _run(
        "import sys\n"
        "import unsloth_zoo\n"
        "print('torch' in sys.modules)\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("False"), (
        "importing unsloth_zoo under UNSLOTH_ZOO_DISABLE_GPU_INIT=1 pulled torch "
        "into the process; the device constants are no longer resolved lazily and "
        "the flag no longer skips the work it exists to skip"
    )


_needs_unsloth = pytest.mark.skipif(
    importlib.util.find_spec("unsloth") is None,
    reason = "unsloth is not installed; importing unsloth_zoo without the skip flag raises",
)


@_needs_lazy_path
@_needs_torch
@_needs_unsloth
def test_reading_a_constant_is_what_pulls_torch_in():
    result = _run(
        "import sys\n"
        "import unsloth_zoo\n"
        "unsloth_zoo.DEVICE_TYPE\n"
        "print('torch' in sys.modules)\n",
        skip_gpu_init = False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("True"), (
        "reading unsloth_zoo.DEVICE_TYPE did not import torch, so the previous "
        f"test proves nothing about laziness:\n{result.stdout}"
    )


@_needs_lazy_path
@_needs_torch
def test_reading_a_constant_under_the_skip_asks_torch_nothing():
    result = _run(
        "import sys\n"
        "import unsloth_zoo\n"
        "print(unsloth_zoo.DEVICE_TYPE, unsloth_zoo.DEVICE_COUNT)\n"
        "print('torch' in sys.modules)\n"
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[-2].split() == ["cpu", "0"], result.stdout
    assert lines[-1] == "False", (
        "reading a device constant under UNSLOTH_ZOO_DISABLE_GPU_INIT=1 pulled torch "
        f"in, so the flag no longer skips the work it exists to skip:\n{result.stdout}"
    )


def test_an_unknown_attribute_still_raises_attribute_error():
    result = _run(
        "import unsloth_zoo\n"
        "try:\n"
        "    unsloth_zoo.NOT_A_REAL_NAME\n"
        "except AttributeError:\n"
        "    print('raised')\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("raised"), result.stdout


def test_the_skip_path_covers_every_name_the_other_two_paths_promise():
    contract = _cross_path_contract()
    assert contract == set(_NAMES), (
        f"the set of names bound by BOTH the MLX branch and the normal path is "
        f"{sorted(contract)}, but this suite checks {sorted(_NAMES)}. Extend the "
        f"lazy resolver in unsloth_zoo/__init__.py and _NAMES here to match, or "
        f"the skip path is short a name that every other path defines."
    )


@pytest.mark.parametrize(
    "snippet",
    (
        "NEW_CONST = 1",
        "NEW_CONST : bool = True",
        "NEW_CONST, OTHER = 1, 2",
        "if True:\n    NEW_CONST = 1",
        "from .device_type import NEW_CONST",
    ),
)
def test_the_contract_parser_sees_every_shape_a_constant_can_arrive_in(snippet):
    assert "NEW_CONST" in _public_upper_names(ast.parse(snippet).body), snippet


@pytest.mark.parametrize(
    "system, machine, has_mlx, force_gpu, expected",
    (
        ("Darwin", "arm64", True,  None,  True),
        ("Darwin", "arm64", False, None,  False),
        ("Darwin", "x86_64", True, None,  False),
        ("Linux",  "x86_64", True, None,  False),
        ("Windows", "AMD64", True, None,  False),
        ("Darwin", "arm64", True,  "1",   False),
        ("Darwin", "arm64", True,  "0",   True),   # only when exactly "1"
    ),
)
def test_the_mlx_guard_agrees_with_is_mlx_available(
    monkeypatch, system, machine, has_mlx, force_gpu, expected,
):
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: (
            object() if has_mlx else None
        ) if name == "mlx" else real_find_spec(name, *a, **k),
    )
    if force_gpu is None:
        monkeypatch.delenv("UNSLOTH_FORCE_GPU_PATH", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_FORCE_GPU_PATH", force_gpu)
    real = _load_real_predicate()
    real.cache_clear() # functools.cache would keep a stale answer
    assert _mlx_branch_is_live() is expected
    assert real() is expected, (
        f"unsloth_zoo/mlx/runtime.py::is_mlx_available returned {real()!r} where the "
        f"copy in this file returned {expected!r}. The two have diverged, so "
        f"_needs_lazy_path now skips the wrong environments; update the copy."
    )


def test_every_contract_name_actually_resolves_under_the_skip():
    names = sorted(_cross_path_contract())
    code = (
        "import unsloth_zoo\n"
        f"for name in {names!r}:\n"
        "    getattr(unsloth_zoo, name)\n"
        "print('all resolved')\n"
    )
    result = _run(code)
    assert result.returncode == 0, (
        f"one of {names} did not resolve under UNSLOTH_ZOO_DISABLE_GPU_INIT=1:\n"
        f"{result.stderr}"
    )
    assert result.stdout.strip().endswith("all resolved"), result.stdout
