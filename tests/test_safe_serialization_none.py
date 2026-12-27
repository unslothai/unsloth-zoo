# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""safe_serialization = None must mean safetensors, not a pickle (unslothai/unsloth issue 1792)."""

import ast
import inspect
from pathlib import Path

import pytest

from unsloth_zoo.saving_utils import normalize_safe_serialization
import unsloth_zoo.saving_utils as SU


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, True),
        (True, True),
        (False, False),
    ],
)
def test_none_is_the_safetensors_default(value, expected):
    assert normalize_safe_serialization(value) is expected


def test_false_still_means_a_pickle():
    assert normalize_safe_serialization(False) is False


def test_it_is_exported():
    assert "normalize_safe_serialization" in SU.__all__


def test_the_dequantizing_merge_normalises_before_it_writes():
    source = inspect.getsource(SU.merge_and_dequantize_lora)
    tree = ast.parse(source.lstrip())
    body = tree.body[0].body

    normalisation_index = None
    for index, node in enumerate(body):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "safe_serialization" for t in node.targets)
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", None) == "normalize_safe_serialization"
        ):
            normalisation_index = index
            break
    assert normalisation_index is not None, (
        "merge_and_dequantize_lora must normalise safe_serialization"
    )

    forwarding_lines = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.keyword)
        and node.arg == "safe_serialization"
        and isinstance(node.value, ast.Name)
        and node.value.id == "safe_serialization"
    ]
    assert forwarding_lines, "expected safe_serialization to be forwarded to a writer"
    assert min(forwarding_lines) > body[normalisation_index].lineno


def test_no_save_entry_point_forwards_an_unnormalised_parameter():
    package = Path(SU.__file__).resolve().parent
    offenders = []
    for path in sorted(package.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding = "utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            arguments = node.args
            names = [
                a.arg
                for a in list(arguments.posonlyargs) + list(arguments.args) + list(arguments.kwonlyargs)
            ]
            if "safe_serialization" not in names:
                continue
            forwards = any(
                isinstance(inner, ast.keyword)
                and inner.arg == "safe_serialization"
                and isinstance(inner.value, ast.Name)
                and inner.value.id == "safe_serialization"
                for inner in ast.walk(node)
            )
            if not forwards:
                continue
            normalises = any(
                isinstance(inner, ast.Call)
                and getattr(inner.func, "id", None) == "normalize_safe_serialization"
                for inner in ast.walk(node)
            )
            if not normalises:
                offenders.append(f"{path.relative_to(package.parent)}::{node.name}")
    assert offenders == [], (
        "these take safe_serialization and forward it without normalising `None` first: "
        + ", ".join(offenders)
    )
