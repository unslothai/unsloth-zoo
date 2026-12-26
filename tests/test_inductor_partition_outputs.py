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

"""Inductor's graph pieces hand their results to the next piece without overwriting each other (memory_planning on)."""

import shutil

import pytest
import torch

pytest.importorskip("torch._inductor.codegen.memory_planning")
import torch._inductor.config as config
import torch._inductor.scheduler as scheduler
from torch._inductor.codegen import wrapper
from torch._inductor.codegen.memory_planning import MemoryPlanner

from unsloth_zoo.inductor_partition_outputs import PARTITION_OUTPUTS_CACHE_TAG, patch_inductor_partition_outputs

pytestmark = [
    pytest.mark.skipif(shutil.which("g++") is None, reason = "Inductor's CPU backend needs a C++ compiler"),
    pytest.mark.skipif(
        "partition_signatures" not in getattr(wrapper, "SubgraphPythonWrapperCodegen", type).__init__.__code__.co_varnames
        if hasattr(wrapper, "SubgraphPythonWrapperCodegen") else True,
        reason = "this torch does not cut graphs into pieces",
    ),
]


@torch.library.custom_op("unsloth_zoo_test::outside_the_graph", mutates_args = ())
def outside(x: torch.Tensor) -> torch.Tensor:
    return x.sum(0, keepdim = True).clone()


@outside.register_fake
def _(x):
    return x.new_empty((1, x.shape[1]))


def _cut(self, node, *args, **kwargs):
    # Without a GPU every op would be cut out; here only the op above, as on a card.
    if isinstance(node, scheduler.FusedSchedulerNode):
        return next((why for s in node.snodes if (why := _cut(self, s))), None)
    return "test op" if "outside_the_graph" in str(getattr(node.node, "op_overload", "")) else None


def _model(x, w1, w2, w3):
    a, b, c = x @ w1, x @ w2, x @ w3
    n = torch.ops.unsloth_zoo_test.outside_the_graph(a * 2)
    return a * n + b.sin() - c.exp(), (a @ b.t()) @ c


@pytest.mark.parametrize("pool", ["none", "intermediates"])
@pytest.mark.parametrize("patched", [True, False])
def test_results_of_a_piece_do_not_share_memory(monkeypatch, tmp_path, pool, patched):
    assert patch_inductor_partition_outputs()
    if not patched:
        monkeypatch.setattr(MemoryPlanner, "compute_buffer_groups", MemoryPlanner.compute_buffer_groups._unsloth_original)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(scheduler.Scheduler, "should_partition", _cut)
    # Another test file leaves this off, which hides the overlap. Not config.patch: it cannot read the setting then.
    monkeypatch.setattr(config, "inplace_buffers", True, raising = False)
    torch.manual_seed(0)
    inputs = [torch.randn(16, 16) * 0.1 for _ in range(4)]
    torch._dynamo.reset()
    with config.patch(memory_planning = True, memory_pool = pool, graph_partition = True), torch.no_grad():
        got = torch.compile(_model)(*inputs)
    torch._dynamo.reset()
    gap = max(float((x - y).abs().max()) for x, y in zip(got, _model(*inputs)))
    if patched:
        assert gap < 1e-5
    elif gap < 1e-5:
        pytest.skip("this torch keeps the results apart by itself")


def test_cache_key_and_kwargs(monkeypatch):
    import torch.compiler.config as compiler_config
    assert patch_inductor_partition_outputs()
    assert PARTITION_OUTPUTS_CACHE_TAG in compiler_config.cache_key_tag.split(",")
    planner = MemoryPlanner.compute_buffer_groups
    assert patch_inductor_partition_outputs() and MemoryPlanner.compute_buffer_groups is planner
    monkeypatch.setenv("TORCHINDUCTOR_FX_COMPILE_MODE", "SUBPROCESS")
    with config.patch(memory_planning = True):
        assert patch_inductor_partition_outputs()
        assert config.memory_planning is False
