# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The Pixtral attention patch must run the stock (possibly kernels-decorated) __init__."""

import os
import subprocess
import sys
from pathlib import Path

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
    def kernelized_init(self, *args, **kwargs):
        stock_init(self, *args, **kwargs)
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


WORKER = r'''
import torch
from unsloth_zoo.temporary_patches.pixtral import patch_PixtralAttention
import transformers.models.pixtral.modeling_pixtral as px
patch_PixtralAttention()
patch_PixtralAttention()
assert "unsloth_zoo" in px.PixtralAttention.__init__.__code__.co_filename, "__init__ not patched"
assert "unsloth_zoo" in px.PixtralAttention.forward.__code__.co_filename, "forward not patched"
for impl in ("sdpa", "eager"):
    config = px.PixtralVisionConfig(
        hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 4,
        head_dim = 8, image_size = 8, patch_size = 2, attn_implementation = impl,
    )
    model = px.PixtralVisionModel(config).eval()
    attention = model.transformer.layers[0].attention
    assert attention.scale == attention.scaling == 8 ** -0.5
    out = model(torch.randn(1, 3, 8, 8), image_sizes = [(8, 8)]).last_hidden_state
    assert torch.isfinite(out).all()
print("OK")
'''


def test_pixtral_patch_applies_through_the_real_patch_function():
    # Real patch_function: with kernels installed the stock __init__ is (self, *args, **kwargs).
    pytest.importorskip("transformers.models.pixtral.modeling_pixtral")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, UNSLOTH_IS_PRESENT = "1", UNSLOTH_ALLOW_CPU = "1",
               PYTHONPATH = str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    result = subprocess.run([sys.executable, "-c", WORKER], env = env, cwd = root,
                            capture_output = True, text = True, timeout = 600)
    assert result.returncode == 0 and "OK" in result.stdout, result.stdout[-2000:] + result.stderr[-4000:]
