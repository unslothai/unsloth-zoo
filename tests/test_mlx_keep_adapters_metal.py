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

"""get_peft_model on a model that already has adapters keeps them."""

import json

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
llama = pytest.importorskip("mlx_lm.models.llama")
tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")

from mlx.utils import tree_flatten, tree_unflatten

from unsloth_zoo.mlx.loader import FastMLXModel

ARGS = dict(
    model_type="llama", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
    num_attention_heads=4, rms_norm_eps=1e-5, vocab_size=16, tie_word_embeddings=False,
)


def _peft(model, **kwargs):
    return FastMLXModel.get_peft_model(model, r=4, use_gradient_checkpointing=False, **kwargs)


def _lora(model):
    return {k: v for k, v in tree_flatten(model.parameters()) if "lora_" in k}


def _train(model):
    model.update(tree_unflatten([(k, mx.full(v.shape, 0.2)) for k, v in _lora(model).items()]))


@pytest.fixture
def base_dir(tmp_path):
    path = tmp_path / "base"
    path.mkdir()
    weights = dict(tree_flatten(llama.Model(llama.ModelArgs(**ARGS)).parameters()))
    mx.save_safetensors(str(path / "model.safetensors"), weights, metadata={"format": "mlx"})
    (path / "config.json").write_text(json.dumps(dict(ARGS, architectures=["LlamaForCausalLM"])))
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, 16)}}
    words = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    words.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=words, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>",
    ).save_pretrained(path)
    return str(path)


@pytest.mark.parametrize("init_lora_weights", [True, False])
def test_reloaded_adapter_is_kept_and_saves_again(tmp_path, base_dir, init_lora_weights):
    model, _ = FastMLXModel.from_pretrained(base_dir, load_in_4bit=False)
    model = _peft(model)
    _train(model)
    model.save_pretrained(str(tmp_path / "first"))

    model, _ = FastMLXModel.from_pretrained(str(tmp_path / "first"), load_in_4bit=False)
    before = _lora(model)
    model = _peft(model, init_lora_weights=init_lora_weights)

    after = _lora(model)
    assert after.keys() == before.keys()
    assert all(mx.array_equal(after[k], before[k]) for k in before)
    assert dict(tree_flatten(model.trainable_parameters())).keys() == before.keys()
    model.save_pretrained(str(tmp_path / "second"))
    reloaded, _ = FastMLXModel.from_pretrained(str(tmp_path / "second"), load_in_4bit=False)
    assert _lora(reloaded).keys() == before.keys()


def test_base_layers_named_like_lora_still_get_adapters():
    class NativeLowRank(nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_a = mx.zeros((32, 2))
            self.lora_b = mx.zeros((2, 32))

    model = llama.Model(llama.ModelArgs(**ARGS))
    model.model.layers[0].native = NativeLowRank()
    model = _peft(model)

    assert "model.layers.0.self_attn.q_proj.lora_a" in _lora(model)


@pytest.mark.parametrize("use_dora", [False, True])
def test_kept_adapters_train_again_after_a_freeze(use_dora):
    model = _peft(llama.Model(llama.ModelArgs(**ARGS)), use_dora=use_dora)
    trainable = dict(tree_flatten(model.trainable_parameters())).keys()
    model.freeze()
    model = _peft(model, use_dora=use_dora)

    assert dict(tree_flatten(model.trainable_parameters())).keys() == trainable


@pytest.mark.parametrize("change", [dict(r=8), dict(lora_alpha=32), dict(use_rslora=True)])
def test_kept_adapters_refuse_different_parameters(change):
    model = _peft(llama.Model(llama.ModelArgs(**ARGS)))
    before = _lora(model)
    kwargs = dict(dict(r=4), **change)
    with pytest.raises(TypeError, match="already has LoRA adapters"):
        FastMLXModel.get_peft_model(model, use_gradient_checkpointing=False, **kwargs)
    assert _lora(model).keys() == before.keys()


def test_kept_dora_refuses_plain_lora_request():
    model = _peft(llama.Model(llama.ModelArgs(**ARGS)), use_dora=True)
    with pytest.raises(TypeError, match="use_dora=False"):
        _peft(model, use_dora=False)
