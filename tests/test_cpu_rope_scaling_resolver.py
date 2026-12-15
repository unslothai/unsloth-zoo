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

"""FastCPUModel.from_pretrained hands the checkpoint's config, the caller's rope_scaling and max_seq_length to
rope_scaling_resolver (Unsloth's GPU RoPE handling, passed in by unsloth) and loads with its overrides."""

import inspect

import pytest
import torch


class _StubTokenizer:
    pad_token, pad_token_id, eos_token, padding_side = "<pad>", 0, "</s>", "right"

    def __len__(self):
        return 64

    def save_pretrained(self, *a, **k):
        pass


def _tiny_llama_dir(path):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                         num_attention_heads = 4, num_key_value_heads = 4, max_position_embeddings = 128,
                         rope_theta = 50000.0, tie_word_embeddings = False)
    LlamaForCausalLM(config).save_pretrained(path)
    return str(path)


def _rope(config):
    params = dict(getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {})
    theta = params.get("rope_theta", getattr(config, "rope_theta", None))
    return params.get("rope_type") or params.get("type"), params.get("factor"), theta, config.max_position_embeddings


SCALED = {"rope_type": "linear", "type": "linear", "factor": 4.0, "rope_theta": 50000.0}


def _load(monkeypatch, path, resolver, **kwargs):
    import transformers
    from unsloth_zoo.cpu.loader import FastCPUModel
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer())
    model, _ = FastCPUModel.from_pretrained(path, dtype = torch.float32, load_in_4bit = False,
                                            rope_scaling_resolver = resolver, **kwargs)
    return model


def test_from_pretrained_takes_rope_scaling_resolver():
    from unsloth_zoo.cpu.loader import FastCPUModel
    assert "rope_scaling_resolver" in inspect.signature(FastCPUModel.from_pretrained).parameters


def test_resolver_overrides_reach_the_loaded_config(monkeypatch, tmp_path):
    path = _tiny_llama_dir(tmp_path / "llama")
    calls = []

    def resolver(config, rope_scaling, max_seq_length):
        calls.append((type(config).__name__, config.max_position_embeddings, rope_scaling, max_seq_length))
        return {"rope_scaling": dict(SCALED), "max_position_embeddings": max_seq_length}

    model = _load(monkeypatch, path, resolver, max_seq_length = 512)
    assert calls == [("LlamaConfig", 128, None, 512)]
    assert _rope(model.config) == ("linear", 4.0, 50000.0, 512)
    ids = torch.tensor([[1, 2, 3, 4]])
    assert torch.isfinite(model(input_ids = ids, labels = ids).loss)


def test_resolver_sees_the_callers_rope_scaling(monkeypatch, tmp_path):
    path = _tiny_llama_dir(tmp_path / "llama")
    seen = []

    def resolver(config, rope_scaling, max_seq_length):
        seen.append(rope_scaling)
        return {"rope_scaling": dict(SCALED)}

    model = _load(monkeypatch, path, resolver, max_seq_length = 64, rope_scaling = {"type": "linear", "factor": 4.0})
    assert seen == [{"type": "linear", "factor": 4.0}]
    assert _rope(model.config) == ("linear", 4.0, 50000.0, 128)


def test_resolver_overrides_go_on_a_copy_of_the_callers_config(monkeypatch, tmp_path):
    from transformers import AutoConfig
    path = _tiny_llama_dir(tmp_path / "llama")
    config = AutoConfig.from_pretrained(path)
    before = _rope(config)
    model = _load(monkeypatch, path, lambda c, r, m: {"rope_scaling": dict(SCALED), "max_position_embeddings": m},
                  max_seq_length = 512, config = config)
    assert _rope(model.config) == ("linear", 4.0, 50000.0, 512)
    assert _rope(config) == before


def test_no_resolver_or_no_overrides_keeps_the_checkpoint_rope(monkeypatch, tmp_path):
    path = _tiny_llama_dir(tmp_path / "llama")
    plain = _load(monkeypatch, path, None, max_seq_length = 512)
    empty = _load(monkeypatch, path, lambda c, r, m: {}, max_seq_length = 512)
    assert _rope(plain.config)[1:] == _rope(empty.config)[1:] == (None, 50000.0, 128)
