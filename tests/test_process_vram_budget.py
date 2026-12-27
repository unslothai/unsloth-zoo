# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

from unsloth_zoo import rl_replacements as rr

GiB = 1024**3


def _card(monkeypatch, free, total, fraction, allocated, reserved = None):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (int(free), int(total)))
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda *a, **k: fraction, raising = False)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: int(allocated))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: int(allocated if reserved is None else reserved))


def _working_set(rows, total_rows, seq, hidden, vocab, dtype_bytes, multiplier):
    return rows * seq * hidden * dtype_bytes + (rows / total_rows) * rows * seq * vocab * dtype_bytes / multiplier


ROWS, SEQ, HIDDEN, VOCAB, DTYPE_BYTES = 16, 4096, 4096, 151936, 4


def test_autotune_fits_the_process_fraction(monkeypatch):
    _card(monkeypatch, free = 70 * GiB, total = 80 * GiB, fraction = 0.25, allocated = 12 * GiB)
    rows, multiplier = rr.autotune_batch_and_chunks(ROWS, SEQ, HIDDEN, VOCAB, DTYPE_BYTES, None)
    planned = _working_set(rows, ROWS, SEQ, HIDDEN, VOCAB, DTYPE_BYTES, multiplier)
    assert planned <= 0.8 * 8 * GiB, (rows, planned / GiB)
    assert rows < ROWS


@pytest.mark.parametrize("fraction", [1.0, 0.0])
@pytest.mark.parametrize("free_gb", [70, 9])
def test_autotune_without_a_fraction_is_unchanged(monkeypatch, fraction, free_gb):
    _card(monkeypatch, free = free_gb * GiB, total = 80 * GiB, fraction = fraction, allocated = 12 * GiB)
    capped = rr.autotune_batch_and_chunks(ROWS, SEQ, HIDDEN, VOCAB, DTYPE_BYTES, None)
    monkeypatch.delattr(torch.cuda, "get_per_process_memory_fraction", raising = False)
    assert capped == rr.autotune_batch_and_chunks(ROWS, SEQ, HIDDEN, VOCAB, DTYPE_BYTES, None)
    assert capped[0] == (16 if free_gb == 70 else 13)


def _bf16_head(monkeypatch, requires_grad = True):
    class _Head:
        device = torch.device("cuda", 0)
        dtype = torch.bfloat16

        def numel(self):
            return 151936 * 4096

        def element_size(self):
            return 2

    fake = _Head()
    fake.requires_grad = requires_grad
    return fake


def test_fused_head_gate_counts_only_the_process_fraction(monkeypatch):
    # The 0.25 cap leaves 20 - 14 = 6 GB to this process.
    _card(monkeypatch, free = 40 * GiB, total = 80 * GiB, fraction = 0.25, allocated = 14 * GiB, reserved = 16 * GiB)
    from unsloth_zoo.fused_losses import fused_grpo
    monkeypatch.setattr(fused_grpo, "GRPO_FP32_HEAD_GRAD", True, raising = False)
    # 6 V H bytes = 3.48 GiB of head gradient buffers > 0.5 * 6 GB.
    assert rr.grpo_fused_head_fits(_bf16_head(monkeypatch)) is False


@pytest.mark.parametrize("fraction", [1.0, 0.0])
def test_fused_head_gate_without_a_fraction_is_unchanged(monkeypatch, fraction):
    _card(monkeypatch, free = 40 * GiB, total = 80 * GiB, fraction = fraction, allocated = 14 * GiB, reserved = 16 * GiB)
    from unsloth_zoo.fused_losses import fused_grpo
    monkeypatch.setattr(fused_grpo, "GRPO_FP32_HEAD_GRAD", True, raising = False)
    assert rr.grpo_fused_head_fits(_bf16_head(monkeypatch)) is True
    _card(monkeypatch, free = 4 * GiB, total = 80 * GiB, fraction = fraction, allocated = 14 * GiB, reserved = 16 * GiB)
    assert rr.grpo_fused_head_fits(_bf16_head(monkeypatch)) is False


def test_gc_offload_free_bytes_follow_the_process_fraction(monkeypatch):
    import unsloth_zoo.gradient_checkpointing as GC

    # The cap leaves 10 - 9 = 1 GB to this process.
    _card(monkeypatch, free = 60 * GiB, total = 80 * GiB, fraction = 0.125, allocated = 9 * GiB, reserved = 10 * GiB)
    free, total = GC._device_free_bytes(0)
    assert (free, total) == (1 * GiB, 80 * GiB)
    # Side stream copies need max(1 GB, 4 * 4 * 128 MB) = 2 GB free.
    need = (GC.GC_AUTO_STREAM_INFLIGHT + 1 + 1) * 128 * 1024**2
    assert free < max(GC.GC_AUTO_STREAM_MIN_FREE, GC.GC_AUTO_STREAM_FACTOR * need)


@pytest.mark.parametrize("fraction", [1.0, 0.0])
def test_gc_offload_free_bytes_without_a_fraction_are_unchanged(monkeypatch, fraction):
    import unsloth_zoo.gradient_checkpointing as GC

    _card(monkeypatch, free = 60 * GiB, total = 80 * GiB, fraction = fraction, allocated = 9 * GiB, reserved = 10 * GiB)
    assert GC._device_free_bytes(0) == (61 * GiB, 80 * GiB)


def test_block_swap_decode_checks_use_the_capped_helper(monkeypatch):
    import inspect
    import unsloth_zoo.block_swap as BS

    assert "mem_get_info(d)[0] + torch.cuda.memory_reserved(d)" not in inspect.getsource(BS)
    _card(monkeypatch, free = 60 * GiB, total = 80 * GiB, fraction = 0.125, allocated = 9 * GiB, reserved = 10 * GiB)
    assert BS._free_device_bytes(0) == 1 * GiB
    _card(monkeypatch, free = 60 * GiB, total = 80 * GiB, fraction = 1.0, allocated = 9 * GiB, reserved = 10 * GiB)
    assert BS._free_device_bytes(0) == 61 * GiB
