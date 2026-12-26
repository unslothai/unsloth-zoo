# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""torch.amp.is_autocast_available is untraceable on torch <= 2.11"""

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
