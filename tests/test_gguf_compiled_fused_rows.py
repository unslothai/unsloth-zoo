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

"""Which compiled calls of a packed GGUF linear multiply from the packed blocks, and how many graphs that costs.
Dynamo is real; only the device probes are replaced, so this runs without a GPU."""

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
    # The op itself decodes: what is under test is the choice, not the kernels.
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
    # Rollouts: a long prompt pass, then one token per step for changing batch sizes.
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
    assert rows(x) == 8  # below sm80 the multi-row GEMV sets the limit
    assert rows(x.float()) == 0
    # Small weights: compiled code decodes them, eager keeps its route.
    assert gguf_ops._linear_fused_rows(x, T.Q4_K, (N, K), compiled = True) == 0
    assert gguf_ops._linear_fused_rows(x, T.Q4_K, (N + 1, K), compiled = True) == 8
    monkeypatch.setattr(gguf_ops, "_fused_max_rows", lambda *a: 2 * CAP)
    assert rows(x) == 2 * CAP  # eager as before
    assert gguf_ops._linear_fused_rows(x, T.Q4_K, (N + 1, K), compiled = True) == CAP
    monkeypatch.setattr(gguf_ops, "_FUSED_MAX_ROWS", 4)
    assert rows(x) == 4
    monkeypatch.setattr(gguf_ops, "is_rocm_torch", lambda *a: True)
    assert rows(x) == 4
    assert gguf_ops._linear_fused_rows(x, T.Q4_K, (N + 1, K), compiled = True) == 0
