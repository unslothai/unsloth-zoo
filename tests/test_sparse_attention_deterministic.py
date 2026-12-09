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

import contextlib
import os
import warnings
from pathlib import Path

import pytest
import torch

from unsloth_zoo import sparse_attention as sa

REPO_ROOT = Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def _deterministic_mode():
    # torch.use_deterministic_algorithms also sets torch._inductor.config.deterministic: restore it on its own, or an
    # Inductor-only setting (TORCHINDUCTOR_DETERMINISTIC=1) is lost for the rest of the worker.
    import torch._inductor.config as inductor_config

    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    inductor = getattr(inductor_config, "deterministic", None)

    def enable(warn_only = False):
        torch.use_deterministic_algorithms(True, warn_only = warn_only)

    try:
        yield enable
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only = previous[1])
        if inductor is not None:
            inductor_config.deterministic = inductor


@pytest.fixture
def deterministic():
    with _deterministic_mode() as enable:
        yield enable


def test_deterministic_fixture_restores_an_inductor_only_setting(monkeypatch):
    import torch._inductor.config as inductor_config

    if not hasattr(inductor_config, "deterministic"):
        pytest.skip(reason = "this torch has no torch._inductor.config.deterministic")
    monkeypatch.setattr(inductor_config, "deterministic", True)
    before = torch.are_deterministic_algorithms_enabled()
    with _deterministic_mode() as enable:
        enable()
    assert inductor_config.deterministic is True
    assert torch.are_deterministic_algorithms_enabled() == before


def test_imports_this_tree():
    assert Path(sa.__file__).resolve().is_relative_to(REPO_ROOT)


def _bwd_args(b = 1, s = 3, h = 2, d = 16, n = 5, k = 4):
    q, kv = torch.randn(b, s, h, d), torch.randn(b, n, d)
    idx = torch.randint(0, n, (b, s, k), dtype = torch.int32)
    return q, kv, idx, torch.randn(b, s, h, d), torch.zeros(b, s, h), torch.zeros(b, s, h), 0.25


def test_index_backward_raises_under_deterministic_algorithms(monkeypatch, deterministic):
    pytest.importorskip("triton")
    from unsloth_zoo import sparse_mqa_kernel as sk

    launches = []
    monkeypatch.setattr(sk, "_launch", lambda *a, **k: launches.append(1))
    deterministic()
    with pytest.raises(RuntimeError, match = "deterministic"):
        sk._index_bwd(*_bwd_args())
    assert launches == []


def test_index_backward_warns_with_warn_only(monkeypatch, deterministic):
    pytest.importorskip("triton")
    from unsloth_zoo import sparse_mqa_kernel as sk

    launches = []
    monkeypatch.setattr(sk, "_launch", lambda *a, **k: launches.append(1))
    deterministic(warn_only = True)
    with pytest.warns(UserWarning, match = "deterministic"):
        sk._index_bwd(*_bwd_args())
    assert launches == [1]
    torch.use_deterministic_algorithms(False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sk._index_bwd(*_bwd_args())


@pytest.fixture
def auto_triton(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.delenv("UNSLOTH_SPARSE_ATTN_BACKEND", raising = False)
    monkeypatch.setattr(sa, "_gather_eligible", lambda *a, **k: False)
    monkeypatch.setattr(sa, "_flex_eligible", lambda *a, **k: False)
    monkeypatch.setattr(sa, "_triton_eligible", lambda *a, **k: True)
    monkeypatch.setattr(sa, "_tensor_core_triton", lambda *a, **k: True)
    ran = []
    run = sa._run

    def spy(backend, *args):
        ran.append(backend)
        return run("torch", *args)

    monkeypatch.setattr(sa, "_run", spy)
    from unsloth_zoo import sparse_mqa_kernel as sk

    def kernel(*args, **kwargs):
        ran.append("triton_kernel")
        raise AssertionError("the Triton index kernel was dispatched")

    monkeypatch.setattr(sk, "sparse_mqa_attention", kernel)
    monkeypatch.setattr(sk, "sparse_mqa_window_attention", kernel)
    monkeypatch.setattr(sk, "sparse_mqa_window_supported", lambda *a, **k: True)
    return ran


def _inputs(grad = True, b = 2, s = 6, h = 4, d = 16, n = 9, k = 5):
    g = torch.Generator().manual_seed(0)
    q = torch.randn(b, s, h, d, generator = g, requires_grad = grad)
    kv = torch.randn(b, n, d, generator = g, requires_grad = grad)
    sink = torch.randn(h, generator = g)
    idx = torch.randint(-1, n, (b, s, k), generator = g, dtype = torch.int32)
    return q, kv, sink, idx


def test_auto_dispatch_skips_the_index_kernel_under_deterministic_algorithms(auto_triton, deterministic):
    q, kv, sink, idx = _inputs()
    sa.sparse_attn(q, kv, sink, idx, 0.25)
    assert auto_triton == ["triton"]
    auto_triton.clear()
    deterministic()
    out = sa.sparse_attn(q, kv, sink, idx, 0.25)
    out.sum().backward()
    # no_grad too (a reentrant checkpoint's forward), so the recomputation takes the same backend.
    with torch.no_grad():
        sa.sparse_attn(q, kv, sink, idx, 0.25)
    assert auto_triton == ["torch", "torch"]


def test_deterministic_dispatch_compiles_without_a_graph_break(deterministic):
    import torch._dynamo.testing

    deterministic()
    counter = torch._dynamo.testing.CompileCounter()
    torch._dynamo.reset()
    fn = torch.compile(lambda x: x + 1 if sa._deterministic_dispatch() else x - 1, backend = counter, fullgraph = True)
    assert torch.equal(fn(torch.zeros(2)), torch.ones(2))
    assert counter.frame_count == 1


def test_gqa_fast_path_probe_agrees_with_the_dispatch(auto_triton, deterministic, monkeypatch):
    query, key, value = torch.randn(1, 8, 4, 32), torch.randn(1, 2, 6, 32), torch.randn(1, 2, 6, 32)
    assert sa.sparse_gqa_fast_path(query, key, value)
    deterministic()
    assert not sa.sparse_gqa_fast_path(query, key, value)


def test_forced_backend_still_runs_the_kernel(auto_triton, deterministic, monkeypatch):
    deterministic()
    q, kv, sink, idx = _inputs()
    sa.sparse_attn(q, kv, sink, idx, 0.25, backend = "triton")
    monkeypatch.setenv("UNSLOTH_SPARSE_ATTN_BACKEND", "triton")
    sa.sparse_attn(q, kv, sink, idx, 0.25)
    assert auto_triton == ["triton", "triton"]


def test_window_and_gqa_auto_dispatch_skip_the_index_kernel(auto_triton, deterministic):
    g = torch.Generator().manual_seed(1)
    b, s, h, d, nc, k = 1, 6, 4, 16, 5, 3
    q = torch.randn(b, s, h, d, generator = g, requires_grad = True)
    window_kv = torch.randn(b, s, d, generator = g, requires_grad = True)
    compress_kv = torch.randn(b, nc, d, generator = g, requires_grad = True)
    compress_idx = torch.randint(-1, nc, (b, s, k), generator = g, dtype = torch.int32)
    deterministic()
    sa.sparse_attn_window(q, window_kv, compress_kv, compress_idx, None, 0.25, 3).sum().backward()
    query = torch.randn(b, 4, s, d, generator = g, requires_grad = True)
    key = torch.randn(b, 2, 7, d, generator = g, requires_grad = True)
    value = torch.randn(b, 2, 7, d, generator = g, requires_grad = True)
    idx = torch.randint(-1, 7, (b, s, k), generator = g, dtype = torch.int32)
    sa.sparse_gqa_attn(query, key, value, idx, 0.25).sum().backward()
    assert "triton_kernel" not in auto_triton and "triton" not in auto_triton, auto_triton


def _cuda_bf16():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 and torch.version.hip is None


@pytest.mark.skipif(not _cuda_bf16(), reason = "needs an sm80+ CUDA GPU")
def test_gpu_deterministic_training_is_bitwise_repeatable(deterministic, monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", os.environ.get("CUBLAS_WORKSPACE_CONFIG", ":4096:8"))
    from unsloth_zoo import sparse_mqa_kernel as sk

    monkeypatch.delenv("UNSLOTH_SPARSE_ATTN_BACKEND", raising = False)
    g = torch.Generator(device = "cuda").manual_seed(0)
    b, s, h, d, n, k = 1, 256, 16, 64, 512, 64
    q0 = torch.randn(b, s, h, d, device = "cuda", dtype = torch.bfloat16, generator = g)
    kv0 = torch.randn(b, n, d, device = "cuda", dtype = torch.bfloat16, generator = g)
    sink = torch.randn(h, device = "cuda", generator = g)
    # Distinct slots per query (flex fallback assumes no repeats); first 128 kv rows only, so each gets many atomic adds.
    idx = torch.stack([torch.randperm(128, device = "cuda", generator = g)[:k] for _ in range(b * s)])
    idx = idx.view(b, s, k).to(torch.int32)
    deterministic()

    def step():
        q, kv = q0.clone().requires_grad_(), kv0.clone().requires_grad_()
        sa.sparse_attn(q, kv, sink, idx, d ** -0.5).float().square().sum().backward()
        return q.grad, kv.grad

    before = sk.SPARSE_MQA_STATS["bwd"]
    first = step()
    for _ in range(3):
        again = step()
        assert torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])
    assert sk.SPARSE_MQA_STATS["bwd"] == before
    q, kv = q0.float().requires_grad_(), kv0.float().requires_grad_()
    sa.sparse_attn_reference(q, kv, sink, idx, d ** -0.5).square().sum().backward()
    for got, want in zip(first, (q.grad, kv.grad)):
        assert (got.float() - want).abs().max() <= 0.05 * want.abs().max() + 1e-3
    # A forced Triton backend raises in its backward instead of silently reordering sums.
    q, kv = q0.clone().requires_grad_(), kv0.clone().requires_grad_()
    out = sa.sparse_attn(q, kv, sink, idx, d ** -0.5, backend = "triton")
    with pytest.raises(RuntimeError, match = "deterministic"):
        out.float().sum().backward()
