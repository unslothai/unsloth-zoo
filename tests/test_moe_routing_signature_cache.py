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

"""Regression & hardening tests for the bounded thread-safe LRU cache in _routing_signature:
parity, invalidation, ownership/immutability, lifetime/bounded memory, FakeTensor/meta/CUDA-graph guards,
and multi-threaded concurrency."""

import concurrent.futures

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from unsloth_zoo.temporary_patches import moe_utils as mu


def test_routing_signature_cache_exact_parity_and_immutability(monkeypatch):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtypes = [torch.float32, torch.float16] + (
        [torch.bfloat16] if (device == "cpu" or torch.cuda.is_bf16_supported()) else []
    )
    mu._clear_routing_signature_cache()
    for dtype in dtypes:
        torch.manual_seed(42)
        x = torch.randn(128, 256, device = device, dtype = dtype, requires_grad = True)
        offs = torch.tensor([32, 64, 96, 128], device = device, dtype = torch.int32)

        monkeypatch.setattr(mu, "_ROUTING_SIG_CACHE_ENABLED", False)
        sig_uncached = mu._routing_signature(x, offs)

        monkeypatch.setattr(mu, "_ROUTING_SIG_CACHE_ENABLED", True)
        sig_c1 = mu._routing_signature(x, offs)
        sig_c2 = mu._routing_signature(x, offs)
        assert sig_c1 == sig_uncached
        assert sig_c2 == sig_uncached

        key = (256, x.device.type, x.device.index, dtype)
        w = mu._ROUTING_SIG_WEIGHTS_CACHE[key]
        assert not w.requires_grad
        assert w._version == 0
        w_snap = w.clone()
        x.detach().mul_(2.5)
        _ = mu._routing_signature(x, offs)
        assert w._version == 0
        assert torch.equal(w, w_snap)


def test_routing_signature_cache_bounded_lru_clear_and_large_hidden_skip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mu._clear_routing_signature_cache()
    offs = torch.tensor([2, 4], device = device, dtype = torch.int32)
    for h in range(16, 16 + mu._ROUTING_SIG_CACHE_MAX + 20):
        x = torch.randn(4, h, device = device, dtype = torch.float32)
        mu._routing_signature(x, offs)
        assert len(mu._ROUTING_SIG_WEIGHTS_CACHE) <= mu._ROUTING_SIG_CACHE_MAX

    mu._clear_routing_signature_cache()
    w_big = mu._routing_signature_weights(mu._ROUTING_SIG_MAX_HIDDEN + 1, torch.device("cpu"), torch.float32)
    assert w_big.shape == (mu._ROUTING_SIG_MAX_HIDDEN + 1, len(mu._SIGNATURE_STRIDES))
    assert len(mu._ROUTING_SIG_WEIGHTS_CACHE) == 0

    _ = mu._routing_signature_weights(64, torch.device(device), torch.float32)
    assert len(mu._ROUTING_SIG_WEIGHTS_CACHE) == 1
    mu._clear_routing_signature_cache()
    assert len(mu._ROUTING_SIG_WEIGHTS_CACHE) == 0


def test_routing_signature_cache_meta_faketensor_and_cuda_graph_guards(monkeypatch):
    mu._clear_routing_signature_cache()

    # 1. Meta device must never enter cache.
    w_meta = mu._routing_signature_weights(64, torch.device("meta"), torch.float32)
    assert w_meta.device.type == "meta"
    assert len(mu._ROUTING_SIG_WEIGHTS_CACHE) == 0

    # 2. FakeTensorMode must never store FakeTensor in global cache or serve cached real tensors.
    with FakeTensorMode():
        w_fake = mu._routing_signature_weights(64, torch.device("cpu"), torch.float32)
        assert w_fake.shape == (64, len(mu._SIGNATURE_STRIDES))
    assert len(mu._ROUTING_SIG_WEIGHTS_CACHE) == 0

    w_real = mu._routing_signature_weights(64, torch.device("cpu"), torch.float32)
    assert len(mu._ROUTING_SIG_WEIGHTS_CACHE) == 1
    with FakeTensorMode():
        w_fake_warm = mu._routing_signature_weights(64, torch.device("cpu"), torch.float32)
        assert w_fake_warm is not w_real
        assert (torch.randn(4, 64) @ w_fake_warm).shape == (4, len(mu._SIGNATURE_STRIDES))
    mu._clear_routing_signature_cache()

    # 3. Real CUDA graph capture must never populate global cache with graph-pool allocations,
    #    must match uncaptured weights bit-for-bit, and warm hits remain usable during capture.
    if torch.cuda.is_available():
        ref_128 = mu._routing_signature_weights(128, torch.device("cuda:0"), torch.float16).clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ = mu._routing_signature_weights(64, torch.device("cuda:0"), torch.float16)
        torch.cuda.current_stream().wait_stream(s)
        mu._clear_routing_signature_cache()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            w_cap = mu._routing_signature_weights(128, torch.device("cuda:0"), torch.float16)
            assert w_cap.shape == (128, len(mu._SIGNATURE_STRIDES))
        assert len(mu._ROUTING_SIG_WEIGHTS_CACHE) == 0
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(w_cap, ref_128)
        assert len(mu._ROUTING_SIG_WEIGHTS_CACHE) == 0


def test_routing_signature_cache_concurrent_multithreaded_eviction_and_parity():
    """8 threads concurrently invoking _routing_signature with heavy LRU eviction churn must never race or diverge."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mu._clear_routing_signature_cache()
    offs = torch.tensor([8, 16], device = device, dtype = torch.int32)

    inputs_by_h = {}
    expected_by_h = {}
    mu._ROUTING_SIG_CACHE_ENABLED = False
    try:
        for h in range(32, 80):
            torch.manual_seed(h)
            x = torch.randn(16, h, device = device, dtype = torch.float32)
            inputs_by_h[h] = x
            expected_by_h[h] = mu._routing_signature(x, offs)
    finally:
        mu._ROUTING_SIG_CACHE_ENABLED = True

    def _worker(tid):
        for step in range(40):
            h = 32 + ((tid * 7 + step) % 48)
            sig = mu._routing_signature(inputs_by_h[h], offs)
            assert sig == expected_by_h[h]

    with concurrent.futures.ThreadPoolExecutor(max_workers = 8) as pool:
        futs = [pool.submit(_worker, t) for t in range(8)]
        for f in futs:
            f.result()
    assert len(mu._ROUTING_SIG_WEIGHTS_CACHE) <= mu._ROUTING_SIG_CACHE_MAX


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA required for normalized device key test")
def test_routing_signature_cache_device_key_normalization():
    mu._clear_routing_signature_cache()
    w0 = mu._routing_signature_weights(128, torch.device("cuda"), torch.float16)
    w1 = mu._routing_signature_weights(128, torch.device(f"cuda:{torch.cuda.current_device()}"), torch.float16)
    assert w0 is w1
    assert len(mu._ROUTING_SIG_WEIGHTS_CACHE) == 1
