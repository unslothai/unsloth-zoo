# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import ast
import pathlib

import pytest
from packaging.version import Version

SOURCE = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo" / "vllm_utils.py"


def _helper():
    tree = ast.parse(SOURCE.read_text(encoding = "utf-8"))
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_vllm_cascade_attn_needs_disable"
    )
    namespace = {"Version": Version}
    exec(compile(ast.Module(body = [node], type_ignores = []), str(SOURCE), "exec"), namespace)
    return namespace["_vllm_cascade_attn_needs_disable"]


@pytest.mark.parametrize(
    "vllm_version, major, expected",
    [
        ("0.10.2", 8, True),
        ("0.11.0", 8, True),
        ("0.11.1", 8, False),
        ("0.11.2", 8, False),
        ("0.18.0", 8, False),
        ("0.10.2", 9, False),
        ("0.11.0", 10, False),
        ("0.11.0", 12, False),
    ],
)
def test_cascade_attention_is_only_ever_disabled(vllm_version, major, expected):
    assert _helper()(vllm_version, major) is expected


def test_load_vllm_never_forces_cascade_attention_on():
    tree = ast.parse(SOURCE.read_text(encoding = "utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
            for target in targets:
                name = None
                if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant):
                    name = target.slice.value
                elif isinstance(target, ast.Name):
                    name = target.id
                if name == "disable_cascade_attn":
                    assert not (isinstance(value, ast.Constant) and value.value is False), (
                        f"line {node.lineno} forces cascade attention on"
                    )


def test_load_vllm_reads_the_engine_card_capability():
    # Outside torchrun the engine runs on ordinal 0, not the caller's current card.
    tree = ast.parse(SOURCE.read_text(encoding = "utf-8"))
    load = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_vllm")
    calls = [
        n for n in ast.walk(load)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get_device_capability"
    ]
    assert calls
    for call in calls:
        arg = call.args[0] if call.args else None
        assert (
            isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == "get_target_device"
            and not arg.args
        ), f"line {call.lineno} queries the current card, not the engine's"
