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

"""offload_layers = "auto" refuses Qwen4-35B-A3B at 64K on a 22 GB L4 at plan time (4 residual streams: the
activation reserve alone is about 24 GiB), instead of planning a fit that runs out of memory in training. The same
shape with one stream plans normally. Meta device, no GPU, no weights."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from unsloth_zoo import device_map_planner as dmp
from unsloth_zoo.device_map_planner import DeviceMapInfeasible, plan_block_swap

_GiB = 1024 ** 3
_HIDDEN, _VOCAB, _LAYERS = 2048, 248320, 40
_LAYER_BYTES = 240 << 20   # UD-IQ1_S: about 9.4 GiB of packed layers over 40


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(_HIDDEN, _HIDDEN, bias = False)
        self.o_proj = nn.Linear(_HIDDEN, _HIDDEN, bias = False)


class _Model(nn.Module):
    _no_split_modules = ["_Layer"]

    def __init__(self, **config):
        super().__init__()
        self.config = SimpleNamespace(hidden_size = _HIDDEN, vocab_size = _VOCAB, tie_word_embeddings = False, **config)
        self.embed_tokens = nn.Embedding(_VOCAB, _HIDDEN, dtype = torch.bfloat16)
        self.layers = nn.ModuleList([_Layer() for _ in range(_LAYERS)])
        self.lm_head = nn.Linear(_HIDDEN, _VOCAB, bias = False, dtype = torch.bfloat16)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


def _sizes(model, hf_quantizer = None):
    layers = {f"layers.{i}": _LAYER_BYTES for i in range(_LAYERS)}
    head = _VOCAB * _HIDDEN * 2
    return {"": sum(layers.values()) + 2 * head, "layers": sum(layers.values()), **layers,
            "embed_tokens": head, "lm_head": head}


def _plan(seq, **config):
    with torch.device("meta"):
        model = _Model(**config)
    return plan_block_swap(model = model, max_memory = {0: int(21.5 * _GiB)}, seq_len = seq, placement = "spread",
                           offload_embedding = True)


@pytest.fixture(autouse = True)
def _packed_sizes(monkeypatch):
    monkeypatch.setattr(dmp, "_compute_module_sizes", _sizes)


def test_qwen4_64k_is_refused_on_an_l4_at_plan_time():
    with pytest.raises(DeviceMapInfeasible):
        _plan(65536, model_type = "qwen4_moe_text", hc_count = 4)


def test_one_stream_same_shape_plans():
    assert _plan(65536, model_type = "llama").layers < _LAYERS


def test_qwen4_32k_still_plans_on_an_l4():
    plan = _plan(32768, model_type = "qwen4_moe_text", hc_count = 4)
    assert plan.layers < _LAYERS
