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

"""Qwen4 PLE layer forward under torch.compile: the half-precision autocast check must not graph break.
torch.amp.is_autocast_available is untraceable on torch <= 2.11, so every block-compiled PLE layer of
Qwen4-35B-A3B (GGUF, qwen4_exp) broke its graph there (seen on AMD gfx1151, torch 2.11)."""

import os

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
torch = pytest.importorskip("torch")
try:
    from unsloth_zoo.temporary_patches import qwen4_exp
except ImportError as _e:
    pytest.skip(f"unsloth_zoo import failed (needs unsloth + transformers): {_e}", allow_module_level = True)


class _PLE(torch.nn.Module):
    pass


def _reference(self, hidden_states, input_ids, past_key_values, conv_mask = None, **kwargs):
    return hidden_states.float() * 2 + 1


@pytest.mark.parametrize("autocast", [False, True])
def test_ple_forward_compiles_without_a_graph_break(monkeypatch, autocast):
    monkeypatch.setattr(qwen4_exp, "_reference_ple_forward", _reference)
    torch._dynamo.reset()
    x = torch.randn(1, 6, 8, dtype = torch.bfloat16)
    ids = torch.zeros(1, 6, dtype = torch.long)
    module = _PLE()

    def run(h, i):
        return qwen4_exp.qwen4_exp_ple_layer_forward(module, h, i, None)

    with torch.autocast("cpu", dtype = torch.bfloat16, enabled = autocast):
        explained = torch._dynamo.explain(run)(x, ids)
        compiled = torch.compile(run, fullgraph = True, backend = "eager")(x, ids)
    assert explained.graph_break_count == 0, [str(b.reason)[:200] for b in explained.break_reasons]
    torch.testing.assert_close(compiled, (x.float() * 2 + 1).to(torch.bfloat16))
