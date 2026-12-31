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
