# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The Gemma-4 float16 SDPA choice follows the card the operands sit on, not the current device."""

import ast
import inspect

import torch

from unsloth_zoo.temporary_patches import gemma4_float32 as patches

CAPABILITIES = {0: (8, 0), 1: (7, 5)}  # current card sm80, Gemma 4 on a T4


def _mixed_host(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(CAPABILITIES))

    def capability(device = None):
        index = torch.cuda.current_device() if device is None else getattr(device, "index", device)
        return CAPABILITIES[index]

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)


def test_native_bf16_reads_the_given_card(monkeypatch):
    _mixed_host(monkeypatch)
    assert patches._gemma4_native_bf16() is True
    assert patches._gemma4_native_bf16(0) is True
    assert patches._gemma4_native_bf16(1) is False
    assert patches._gemma4_native_bf16(torch.device("cuda", 1)) is False


def test_forward_picks_float16_by_the_query_device():
    source = inspect.getsource(patches._patch_gemma4_text_attention)
    tree = ast.parse(source.lstrip())
    # The per-card table is built from every visible card, and the forward indexes it by the query's device.
    assert "_gemma4_native_bf16(index)" in source
    subscripts = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Subscript)]
    assert "fp16_sdpa_cards[query_states.device.index]" in subscripts
    assert "_gemma4_native_bf16()" not in source
