# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
pytest.importorskip("triton")

from unsloth_zoo.gguf_kernels import ops  # noqa: E402


@pytest.mark.parametrize("dynamic", [False, True])
def test_another_process_finds_the_graph_of_a_gguf_decode(monkeypatch, tmp_path, dynamic):
    from torch._dynamo.utils import counters
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    keep = []

    def table(device):
        keep.append(torch.tensor(ops.table_values(), dtype = torch.int8))
        return keep[-1]

    monkeypatch.setattr(ops, "_table", table)

    def decode(x):
        return x * 2 + ops._cuda_table(0)[: x.shape[1]].to(x.dtype)

    x, got = torch.randn(4, 17), []
    try:
        for _ in range(2):
            # A new process has its table at another address.
            for name in list(vars(ops._GRAPH_TABLES)):
                monkeypatch.delattr(ops._GRAPH_TABLES, name)
            torch._dynamo.reset()
            counters.clear()
            got.append(torch.compile(decode, dynamic = dynamic)(x))
            seen = {kind: dict(counters[kind]) for kind in ("inductor", "aot_autograd")}
    finally:
        torch._dynamo.reset()
        vars(ops._GRAPH_TABLES).clear()
    assert len(keep) == 2 and keep[0] is not keep[1]
    assert seen["inductor"].get("fxgraph_cache_hit") == 1 and "fxgraph_cache_miss" not in seen["inductor"], seen
    assert not seen["aot_autograd"].get("autograd_cache_miss"), seen
    torch.testing.assert_close(got[0], decode(x))
    torch.testing.assert_close(got[1], got[0], atol = 0, rtol = 0)


def test_a_chain_of_gguf_layers_reads_one_static_table(monkeypatch):
    from torch._dynamo.backends.common import aot_autograd
    from torch._guards import TracingContext
    tab, graphs, decodes = torch.tensor(ops.table_values(), dtype = torch.int8), [], []

    class Kernel:
        def __getitem__(self, grid):
            def launch(packed, out, table, *args, **kwargs):
                decodes.append(table.shape)
                out.copy_(packed.view(out.shape).to(out.dtype) + table[: out.shape[-1]].to(out.dtype))
            return launch

    def static_tables(gm, inputs):
        static = TracingContext.get().fw_metadata.static_input_indices
        nodes = [n for n in gm.graph.nodes if n.op == "placeholder"]
        graphs.append([i in static for i, n in enumerate(nodes) if n.meta["val"].dtype == torch.int8])
        return gm

    monkeypatch.setattr(ops, "_table", lambda device: tab)
    monkeypatch.setattr(ops, "_traced_ok", lambda *args: ops._compiling())
    monkeypatch.setattr(ops, "_check", lambda *args: None)
    monkeypatch.setattr(ops, "_dense_q4_k", lambda *args: False)
    monkeypatch.setattr(ops, "_dequant_tile", lambda *args: (16, 1))
    monkeypatch.setattr(ops, "ggml_row_bytes", lambda ggml_type, K: K)
    monkeypatch.setattr(ops._tk, "dequantize_kernel", Kernel())
    # Dynamic shapes would add sizes to the inputs of the graph.
    monkeypatch.setattr("torch._dynamo.config.assume_static_by_default", True)
    saved = dict(vars(ops._GRAPH_TABLES))
    vars(ops._GRAPH_TABLES).clear()
    torch._dynamo.reset()

    class Layer(torch.nn.Module):
        def __init__(self, seed):
            super().__init__()
            self.register_buffer("packed", torch.full((32 * 32,), seed, dtype = torch.uint8))
            self.lora = torch.nn.Parameter(torch.ones(32))

        def forward(self, x):
            return (x * self.lora) @ ops.dequantize_gguf(self.packed, "Q8_0", (32, 32), torch.float32) / 4096

    layers = [Layer(seed) for seed in range(4)]
    want = x = torch.randn(2, 32)
    try:
        for layer in layers:
            x = torch.compile(layer, backend = aot_autograd(fw_compiler = static_tables), fullgraph = True)(x)
            want = want @ (layer.packed.view(32, 32).float() + tab[:32].float()) / 4096
        x.sum().backward()
    finally:
        torch._dynamo.reset()
        vars(ops._GRAPH_TABLES).clear()
        vars(ops._GRAPH_TABLES).update(saved)
    assert len(decodes) == len(layers)
    assert [g for g in graphs if g] == [[True]] * len(layers)
    torch.testing.assert_close(x, want)
    assert all(layer.lora.grad.abs().sum() > 0 for layer in layers)
