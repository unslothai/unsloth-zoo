# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The Pixtral attention patch must run the stock (possibly kernels-decorated) __init__."""

import pytest
import torch


def _patch(monkeypatch):
    from unsloth_zoo.temporary_patches import pixtral as patch
    monkeypatch.setattr(patch, "patch_function", lambda cls, name, fn, **kw: monkeypatch.setattr(cls, name, fn))
    patch.patch_PixtralAttention()


def test_pixtral_patched_init_runs_stock_init_once(monkeypatch):
    pixtral = pytest.importorskip("transformers.models.pixtral.modeling_pixtral")
    cls = pixtral.PixtralAttention
    stock_init = cls.__init__
    calls = []

    # Stand-in for transformers' use_kernelized_func, which sets per-instance state in __init__.
    def kernelized_init(self, config):
        stock_init(self, config)
        calls.append(1)
        self._kernel_funcs = {}
    monkeypatch.setattr(cls, "__init__", kernelized_init)

    _patch(monkeypatch)
    _patch(monkeypatch)  # patches can run once per model load

    config = pixtral.PixtralVisionConfig(hidden_size = 32, num_attention_heads = 4, head_dim = 8)
    torch.manual_seed(0)
    attn = cls(config)
    assert calls == [1]
    assert attn._kernel_funcs == {}
    assert attn.scale == attn.scaling == 8 ** -0.5
    assert attn.is_causal is False

    # Same projection order as stock, so seeded init is unchanged.
    torch.manual_seed(0)
    ref = object.__new__(cls)
    stock_init(ref, config)
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        assert torch.equal(getattr(attn, name).weight, getattr(ref, name).weight)
