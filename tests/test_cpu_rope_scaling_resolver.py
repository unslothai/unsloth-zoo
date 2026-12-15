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

import inspect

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



_UNDECLARED_KEY_LOAD = """
import sys, torch, transformers
from transformers import MistralConfig, MistralForCausalLM
from unsloth_zoo.cpu.loader import FastCPUModel
torch.manual_seed(0)
MistralForCausalLM(MistralConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                                 num_attention_heads = 4, num_key_value_heads = 4, max_position_embeddings = 128,
                                 rope_theta = 50000.0, sliding_window = None)).save_pretrained(sys.argv[1])
class Tok:
    pad_token, pad_token_id, eos_token, padding_side = "<pad>", 0, "</s>", "right"
    def __len__(self):
        return 64
    def save_pretrained(self, *a, **k):
        pass
transformers.AutoTokenizer.from_pretrained = lambda *a, **k: Tok()
scaled = {"rope_type": "linear", "type": "linear", "factor": 4.0, "rope_theta": 50000.0}
model, _ = FastCPUModel.from_pretrained(sys.argv[1], dtype = torch.float32, load_in_4bit = False, max_seq_length = 512,
                                        use_cache = False, rope_scaling_resolver = lambda c, r, m: {"rope_scaling": scaled,
                                                                                 "max_position_embeddings": m})
print("ROPE", model.model.rotary_emb.rope_type, model.config.max_position_embeddings, model.config.use_cache)
"""


def test_overrides_for_keys_the_config_class_lacks_go_on_the_config(tmp_path):
    # transformers 4's MistralConfig declares no rope_scaling, so as a kwarg it reached MistralForCausalLM.__init__;
    # once a config is passed, the caller's config fields (use_cache) must go onto it too.
    # A fresh process: importing unsloth's GPU backend (as conftest does) adds rope_scaling to every config class.
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, UNSLOTH_ALLOW_CPU = "1", UNSLOTH_IS_PRESENT = "1", CUDA_VISIBLE_DEVICES = "", PYTHONPATH = root)
    result = subprocess.run([sys.executable, "-W", "ignore", "-c", _UNDECLARED_KEY_LOAD, str(tmp_path)], env = env,
                            capture_output = True, text = True, timeout = 600)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "ROPE linear 512 False" in result.stdout
