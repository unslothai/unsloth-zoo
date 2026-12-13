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

"""CPU chunked CE default chunks: ~64 MB of fp32 logits, and at least 1024 rows for fp32 head GEMMs (small chunks
re-stream the head per chunk and were slower than the unchunked loss there); bf16 head GEMMs keep the small chunks. An
explicit UNSLOTH_CPU_CE_CHUNK_ELEMENTS keeps its exact rows."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from unsloth_zoo.cpu import ops


@pytest.fixture(autouse = True)
def _no_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", raising = False)


@pytest.mark.parametrize("vocab, rows", [(151936, 1024), (49152, 1024), (32000, 1024), (8192, 2048), (1, 16 * 1024 * 1024)])
def test_default_rows_have_a_floor(vocab, rows):
    assert ops._ce_chunk_rows(vocab) == rows
    assert ops._ce_chunk_rows(vocab, 16) == max(16, 16 * 1024 * 1024 // vocab)


@pytest.mark.parametrize("elements, vocab, rows", [(16 * 1024 * 1024, 151936, 110), (16 * 13, 13, 16), (100, 13, 16),
                                                   (5 * 32, 32, 16), (64 * 1000, 1000, 64)])
def test_explicit_chunk_elements_keep_their_rows(monkeypatch, elements, vocab, rows):
    monkeypatch.setenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", str(elements))
    assert ops._ce_chunk_rows(vocab) == rows


def _spy_rows(monkeypatch):
    seen = []
    loop = ops._chunked_ce_forward_loop

    def spy(hidden, weight, labels, chunk_rows, *args, **kwargs):
        seen.append(chunk_rows)
        return loop(hidden, weight, labels, chunk_rows, *args, **kwargs)

    monkeypatch.setattr(ops, "_chunked_ce_forward_loop", spy)
    return seen


def test_default_call_uses_floored_chunks(monkeypatch):
    torch.manual_seed(0)
    N, H, V = 300, 8, 151936
    h = torch.randn(1, N, H, requires_grad = True)
    w = torch.randn(V, H) * 0.1
    labels = torch.randint(0, V, (1, N))
    seen = _spy_rows(monkeypatch)
    loss = ops.chunked_linear_cross_entropy(h, w, labels)
    loss.backward()
    assert seen == [1024]
    ref_h = h.detach().clone().requires_grad_()
    ref = F.cross_entropy((ref_h @ w.t())[0, :-1], labels[0, 1:])
    ref.backward()
    torch.testing.assert_close(loss, ref, rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(h.grad, ref_h.grad, rtol = 1e-4, atol = 1e-6)


@pytest.mark.parametrize("case", ["bf16", "fp32_under_bf16_autocast"])
def test_bf16_head_gemms_keep_small_chunks(monkeypatch, case):
    torch.manual_seed(0)
    N, H, V = 300, 8, 151936
    dtype = torch.bfloat16 if case == "bf16" else torch.float32
    h = torch.randn(1, N, H, dtype = dtype, requires_grad = True)
    w = (torch.randn(V, H) * 0.1).to(dtype)
    labels = torch.randint(0, V, (1, N))
    seen = _spy_rows(monkeypatch)
    with torch.autocast("cpu", dtype = torch.bfloat16, enabled = case != "bf16"):
        ops.chunked_linear_cross_entropy(h, w, labels).backward()
    assert seen == [16 * 1024 * 1024 // V]


def _gc_llama(monkeypatch, ram_mib):
    from transformers import LlamaConfig, LlamaForCausalLM
    from unsloth_zoo.cpu import trainer
    monkeypatch.setattr(trainer, "available_ram", lambda: ram_mib << 20)
    for name in ("UNSLOTH_CPU_AUTO_GC", "LOCAL_WORLD_SIZE", "UNSLOTH_CPU_PARTIAL_GC"):
        monkeypatch.delenv(name, raising = False)
    config = LlamaConfig(vocab_size = 32000, hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                         num_attention_heads = 4, num_key_value_heads = 2, attn_implementation = "sdpa")
    model = LlamaForCausalLM(config)
    model.requires_grad_(False)
    model._unsloth_cpu_chunked_ce = True
    model._unsloth_cpu_gradient_checkpointing = "unsloth"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    args = type("Args", (), dict(gradient_checkpointing = True, max_length = 2048, per_device_train_batch_size = 2,
                                 label_smoothing_factor = 0.0, gradient_checkpointing_kwargs = None))()
    return trainer, model, args


@pytest.mark.parametrize("bf16, expect_off", [(True, True), (False, False)])
def test_fp32_weights_under_bf16_autocast_budget_small_chunks(monkeypatch, bf16, expect_off):
    """600 MiB fits 2 x 2048 tokens with a ~125 MiB small chunk, not with a ~250 MiB 1024-row chunk."""
    trainer, model, args = _gc_llama(monkeypatch, 600)
    args.bf16 = bf16
    assert bool(trainer._auto_cpu_gradient_checkpointing(model, args)) is expect_off
    assert "_unsloth_cpu_ce_chunk_rows" not in vars(model)


@pytest.mark.parametrize("ram_mib, rows", [(520, 16 * 1024 * 1024 // 32000), (680, None)])
def test_fp32_floor_falls_back_when_it_cannot_fit(monkeypatch, ram_mib, rows):
    """Checkpointing cannot shrink the loss: a 1024-row chunk that does not fit even with every layer recomputed
    keeps the small chunks, and the patched forward runs them."""
    trainer, model, args = _gc_llama(monkeypatch, ram_mib)
    model._unsloth_cpu_ce_chunk_rows = 7  # a previous trainer's choice is cleared first
    trainer._auto_cpu_gradient_checkpointing(model, args)
    assert vars(model).get("_unsloth_cpu_ce_chunk_rows") == rows
    del model._unsloth_cpu_chunked_ce
    assert ops.patch_chunked_causal_lm_loss(model)
    model._unsloth_cpu_chunked_ce_active = True
    seen = _spy_rows(monkeypatch)
    ids = torch.randint(0, 32000, (1, 40))
    model.train().requires_grad_(True)
    model(input_ids = ids, labels = ids).loss.backward()
    assert seen == [rows or 1024]
