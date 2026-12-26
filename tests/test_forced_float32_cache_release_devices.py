# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import pytest
import torch

pytest.importorskip("transformers")

from transformers import LlamaConfig, LlamaForCausalLM

from unsloth_zoo.patching_utils import patch_model_and_tokenizer


def _tiny_model():
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        max_position_embeddings = 64,
    )
    return LlamaForCausalLM(config)


class _CudaCallRecorder:

    def __init__(self):
        self.synchronised = []
        self.empty_cache_calls = 0
        self._synchronize = torch.cuda.synchronize
        self._empty_cache = torch.cuda.empty_cache

    def __enter__(self):
        def synchronize(device = None):
            self.synchronised.append(device)
            return self._synchronize(device)

        def empty_cache():
            self.empty_cache_calls += 1
            return self._empty_cache()

        torch.cuda.synchronize = synchronize
        torch.cuda.empty_cache = empty_cache
        return self

    def __exit__(self, *exception):
        torch.cuda.synchronize = self._synchronize
        torch.cuda.empty_cache = self._empty_cache
        return False


def test_cpu_model_never_touches_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)

    model = _tiny_model()
    with _CudaCallRecorder() as recorder:
        patch_model_and_tokenizer(model, None, do_forced_float32 = True)

    assert recorder.synchronised == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA device")
def test_gpu_model_syncs_its_own_devices_once():
    model = _tiny_model().to("cuda:0")
    n_modules = len(list(model.named_modules()))
    expected = {p.device for p in model.parameters()}
    expected |= {b.device for b in model.buffers()}

    with _CudaCallRecorder() as recorder:
        patch_model_and_tokenizer(model, None, do_forced_float32 = True)

    assert set(recorder.synchronised) == expected
    assert len(recorder.synchronised) == len(expected)
    # The trailing gc loop makes three of the four calls.
    assert recorder.empty_cache_calls < n_modules
    assert recorder.empty_cache_calls == 4
