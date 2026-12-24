# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""What loads from a folder after a merged save must be the merged model, whatever the folder held before."""

import json

import pytest

pytest.importorskip("mlx.core")
from mlx_simulation import mlx_is_simulated

if mlx_is_simulated():
    pytest.skip("Requires native MLX", allow_module_level = True)

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from unsloth_zoo.mlx.loader import FastMLXModel

CONFIG = {
    "model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"], "hidden_size": 64, "intermediate_size": 128,
    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 128,
    "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
}


@pytest.fixture
def base(tmp_path):
    from mlx_lm.models import qwen2
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    mx.random.seed(0)
    folder = tmp_path / "base"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(CONFIG))
    model = qwen2.Model(qwen2.ModelArgs.from_dict(CONFIG))
    weights = {name: value.astype(mx.bfloat16) for name, value in tree_flatten(model.parameters())}
    mx.save_safetensors(str(folder / "model.safetensors"), weights, metadata = {"format": "mlx"})
    vocab = {f"t{i}": i for i in range(128)}
    PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel(vocab, unk_token = "t0")), unk_token = "t0", eos_token = "t1",
    ).save_pretrained(folder)
    return folder


def _load(folder, **kwargs):
    return FastMLXModel.from_pretrained(str(folder), max_seq_length = 64, **{"load_in_4bit": False, **kwargs})


def _train(model):
    """New LoRA weights, as another round of training would leave."""
    new = [(k, mx.random.normal(v.shape) * 0.3) for k, v in tree_flatten(model.trainable_parameters()) if k.endswith("lora_b")]
    assert new
    model.update(tree_unflatten(new))


def _lora(base):
    model, tokenizer = _load(base)
    model = FastMLXModel.get_peft_model(model, r = 4, lora_alpha = 8, lora_dropout = 0, use_gradient_checkpointing = False)
    _train(model)
    return model, tokenizer


def _tensors(model):
    return dict(tree_flatten(model.parameters()))


def _assert_loads_like(folder, clean, **kwargs):
    got, want = _tensors(_load(folder, **kwargs)[0]), _tensors(_load(clean, **kwargs)[0])
    assert got.keys() == want.keys()
    assert all(mx.array_equal(got[name], want[name]).item() for name in want)


@pytest.mark.parametrize("method", ["merged_16bit", "merged_4bit"])
def test_merged_save_over_an_earlier_adapter(base, tmp_path, method):
    model, tokenizer = _lora(base)
    adapter = _tensors(model)
    model.save_pretrained_merged(str(tmp_path / "out"), tokenizer, save_method = "lora")
    _train(model)
    for folder in ("out", "clean"):
        model.save_pretrained_merged(str(tmp_path / folder), tokenizer, save_method = method)
    _assert_loads_like(tmp_path / "out", tmp_path / "clean", load_in_4bit = method == "merged_4bit")
    moved = _tensors(_load(tmp_path / "out" / "lora_adapter_before_merge")[0])
    assert all(mx.array_equal(moved[name], value).item() for name, value in adapter.items())


@pytest.mark.parametrize("sharded_first", [True, False])
@pytest.mark.parametrize("method", ["merged_16bit", "merged_4bit"])
def test_merged_save_over_an_earlier_merged_save(base, tmp_path, monkeypatch, method, sharded_first):
    import mlx_lm.utils as lm
    one_shard = lm.make_shards

    def two_shards(weights, *args, **kwargs):
        items = list(weights.items())
        return [dict(items[::2]), dict(items[1::2])]

    out, clean = tmp_path / "out", tmp_path / "clean"
    first, second = (two_shards, one_shard) if sharded_first else (one_shard, two_shards)
    monkeypatch.setattr(lm, "make_shards", first)
    model, tokenizer = _lora(base)
    model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit")
    monkeypatch.setattr(lm, "make_shards", second)
    model, tokenizer = _lora(base)
    for folder in (out, clean):
        model.save_pretrained_merged(str(folder), tokenizer, save_method = method)
    _assert_loads_like(out, clean, load_in_4bit = method == "merged_4bit")
