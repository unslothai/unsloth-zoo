# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Route and graph count of compiled packed GGUF linears: real Dynamo, faked device probes, no GPU."""

import pytest
import torch

from unsloth_zoo.gguf_kernels import GGMLType as T, dequantize_reference, gguf_linear
from unsloth_zoo.gguf_kernels import ops as gguf_ops
from unsloth_zoo.gguf_kernels.testing import random_packed

N, K, CAP = 48, 512, gguf_ops._COMPILED_FUSED_MAX_ROWS


@pytest.fixture
def route(monkeypatch):
    packed = random_packed(T.Q4_K, N, K, special = False)
    dense = dequantize_reference(packed, T.Q4_K, (N, K), torch.bfloat16)
    monkeypatch.setattr(gguf_ops, "_traced_ok", lambda *a: torch.compiler.is_compiling())
    monkeypatch.setattr(gguf_ops, "_fused_ok", lambda *a: True)
    monkeypatch.setattr(gguf_ops, "_dequant_traced", lambda *a: dense)
    monkeypatch.setattr(gguf_ops, "_fused_max_rows", lambda *a: 2 * CAP)
    monkeypatch.setattr(gguf_ops, "_gemv_rows_max", lambda *a: 0)
    monkeypatch.setattr(gguf_ops, "_FUSED_MAX_ROWS", None)
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda *a: False)
    monkeypatch.setattr(gguf_ops, "_COMPILED_DENSE_ELEMS", 0)
    monkeypatch.setattr(gguf_ops, "_linear_impl", lambda x, *a: torch.nn.functional.linear(x, dense))
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(any("gguf_linear" in str(n.target) for n in gm.graph.nodes))
        return gm.forward

    class Layer(torch.nn.Module):
        def forward(self, x):
            return gguf_linear(x, packed, T.Q4_K, (N, K))

    layer = Layer()
    torch._dynamo.reset()
    compiled = torch.compile(layer, backend = backend, fullgraph = True)

    def call(*lead, grad = False):
        before = len(graphs)
        x = (torch.randn(*lead, K) * 1e-2).to(torch.bfloat16)
        with torch.set_grad_enabled(grad):
            assert torch.equal(compiled(x.requires_grad_(grad)), torch.nn.functional.linear(x, dense))
        return graphs[before:]

    yield call
    torch._dynamo.reset()


def test_batch_sizes_share_one_graph_on_each_side_of_the_limit(route):
    assert route(4, 64) == [False]
    first = route(4, 1) + route(2, 1)
    assert first and all(first), first
    for batch in (8, 3, 16, 5, 50, CAP):
        assert route(batch, 1) == [], batch
    route(3, 80), route(2, 77)
    for batch, length in ((5, 90), (7, 300), (2, 2048), (4, 64)):
        assert route(batch, length) == [], (batch, length)
    for batch in (2, 4, 8, CAP):
        assert route(batch, 1) == [], batch


def test_rows_above_the_limit_keep_the_dense_product(route):
    assert route(1, CAP) == [True]
    assert route(1, CAP + 1)[-1:] == [False]


def test_small_weights_keep_the_dense_product(route, monkeypatch):
    monkeypatch.setattr(gguf_ops, "_COMPILED_DENSE_ELEMS", N * K)
    assert route(4, 1) == [False]
    route(2, 1)
    assert route(8, 1) == route(CAP + 1, 1) == []


def test_one_limit_for_eager_and_compiled(monkeypatch):
    x = torch.zeros(1, K, dtype = torch.bfloat16)
    monkeypatch.setattr(gguf_ops, "_FUSED_MAX_ROWS", None)
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda *a: False)
    monkeypatch.setattr(gguf_ops, "_COMPILED_DENSE_ELEMS", N * K)
    monkeypatch.setattr(gguf_ops, "_fused_max_rows", lambda *a: 0)
    monkeypatch.setattr(gguf_ops, "_gemv_rows_max", lambda *a: 8)
    rows = lambda x, shape = (N, K): gguf_ops._linear_fused_rows(x, T.Q4_K, shape)
    assert rows(x) == 8
    assert rows(x.float()) == 0
    assert gguf_ops._linear_fused_rows(x, T.Q4_K, (N, K), compiled = True) == 0
    assert gguf_ops._linear_fused_rows(x, T.Q4_K, (N + 1, K), compiled = True) == 8
    monkeypatch.setattr(gguf_ops, "_fused_max_rows", lambda *a: 2 * CAP)
    assert rows(x) == 2 * CAP
    assert gguf_ops._linear_fused_rows(x, T.Q4_K, (N + 1, K), compiled = True) == CAP
    monkeypatch.setattr(gguf_ops, "_FUSED_MAX_ROWS", 4)
    assert rows(x) == 4
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda *a: True)
    assert rows(x) == 4
    assert gguf_ops._linear_fused_rows(x, T.Q4_K, (N + 1, K), compiled = True) == 0


def test_a_product_one_launch_can_take_stays_an_op(route, monkeypatch):
    monkeypatch.setattr(gguf_ops, "_COMPILED_DENSE_ELEMS", N * K)
    assert route(4, 1) == [False]
    monkeypatch.setattr(gguf_ops, "ONE_LAUNCH", [(lambda index, t, n, k: 8 if (t, n, k) == (T.Q4_K, N, K) else 0, None)])
    torch._dynamo.reset()
    assert route(4, 1) == [True]
    assert route(3, 3)[-1:] == [False]


@pytest.mark.parametrize("dynamic", [False, None, True])
def test_every_layer_of_a_chain_keeps_the_kernel_when_its_sizes_change(route, monkeypatch, dynamic):
    asked, launches = set(), []

    def launch(x, packed, ggml_type, shape, bias, trans_b):
        launches.append(tuple(shape))
        return x + 1

    monkeypatch.setattr(gguf_ops, "_COMPILED_DENSE_ELEMS", 1 << 60)  # only the kernel below keeps the op
    monkeypatch.setattr(gguf_ops, "ONE_LAUNCH", [(lambda index, t, n, k: asked.add((type(n), n, k)) or k // 64, None)])
    monkeypatch.setattr(gguf_ops, "_linear_impl", launch)
    monkeypatch.setattr(gguf_ops, "_dequant_traced", lambda packed, t, shape, dtype: torch.zeros(*shape, dtype = dtype))

    def chain(x, weights):
        for packed in weights:
            x = gguf_linear(x, packed, T.Q4_K, (packed.shape[0], x.shape[-1]))
        return x

    torch._dynamo.reset()
    compiled = torch.compile(chain, backend = "eager", fullgraph = True, dynamic = dynamic)
    for size in (256, 512, 768, 256):
        weights = [random_packed(T.Q4_K, size, size, special = False).reshape(size, -1) for _ in range(4)]
        for rows in (size // 64, size // 64 + 1):
            launches.clear()
            with torch.no_grad():
                out = compiled(torch.zeros(rows, size, dtype = torch.bfloat16), weights)
            took = rows == size // 64
            assert launches == [(size, size)] * 4 * took, (size, rows)
            assert (out == 4 * took).all(), (size, rows)
    assert asked == {(int, size, size) for size in (256, 512, 768)}
