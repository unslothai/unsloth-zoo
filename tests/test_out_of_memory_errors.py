# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import pathlib

import pytest
import torch

import unsloth_zoo
from _card_errors import BROKEN_CARD, FULL_CARD, driver_error, full_card_errors
from unsloth_zoo.out_of_memory import is_out_of_memory, out_of_memory_errors
from unsloth_zoo.temporary_patches import moe_routed_lora, moe_triton_kernels, moe_utils

PACKAGE = pathlib.Path(unsloth_zoo.__file__).parent


def _which(error):
    try:
        raise error
    except out_of_memory_errors() as caught:
        assert caught is error
        return "full"
    except Exception:
        return "other"


@FULL_CARD
def test_a_full_card_is_recognized(full_card):
    error = full_card_errors()[full_card]
    assert is_out_of_memory(error) and _which(error) == "full"


def test_other_errors_are_not():
    errors = [driver_error(what) for what in BROKEN_CARD]
    errors += [RuntimeError("shape mismatch"), ValueError("out of memory"), KeyError("x")]
    for error in errors:
        assert not is_out_of_memory(error) and _which(error) == "other", error
    assert is_out_of_memory(None) is False


@FULL_CARD
def test_a_full_card_does_not_turn_the_routed_lora_kernels_off(full_card, monkeypatch):
    error = full_card_errors()[full_card]

    def launch(*args):
        raise error

    monkeypatch.setattr(moe_routed_lora, "triton", object())
    monkeypatch.setattr(moe_routed_lora, "_DISABLED_REASON", None)
    monkeypatch.setattr(moe_routed_lora, "moe_triton_kernels_available", lambda device: True)
    monkeypatch.setattr(moe_routed_lora, "_run", launch)
    with pytest.raises(RuntimeError) as raised:
        moe_routed_lora._impl(None, torch.zeros(1))
    assert raised.value is error and moe_routed_lora._DISABLED_REASON is None


@FULL_CARD
def test_a_full_card_does_not_turn_the_moe_kernels_off(full_card, monkeypatch):
    monkeypatch.setattr(moe_triton_kernels, "_DISABLED_REASON", None)
    error = full_card_errors()[full_card]
    with pytest.raises(RuntimeError) as raised:
        moe_triton_kernels._disable("kernel", error)
    assert raised.value is error and moe_triton_kernels._DISABLED_REASON is None
    assert moe_utils.is_out_of_memory(error)
    moe_triton_kernels._disable("kernel", driver_error(BROKEN_CARD[0]))
    assert moe_triton_kernels._DISABLED_REASON is not None


def _names_pytorchs_error(node):
    return any(
        isinstance(n, ast.Attribute) and n.attr == "OutOfMemoryError" for n in ast.walk(node)
    )


def test_no_place_looks_for_pytorchs_error_alone():
    """`except torch.OutOfMemoryError` misses the driver's error: use unsloth_zoo.out_of_memory."""
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        source = path.read_text(encoding = "utf-8")
        if path.name == "out_of_memory.py" or "OutOfMemoryError" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ExceptHandler) and node.type is not None:
                bad = _names_pytorchs_error(node.type)
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "isinstance":
                bad = _names_pytorchs_error(node.args[1])
            else:
                continue
            if bad:
                found.append(f"{path.relative_to(PACKAGE)}:{node.lineno}")
    assert not found, found
