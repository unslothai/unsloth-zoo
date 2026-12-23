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
from mlx_simulation import mlx_is_simulated  # noqa: E402

pytestmark = pytest.mark.skipif(
    mlx_is_simulated() or not mx.metal.is_available(), reason = "requires real MLX on Apple Silicon Metal"
)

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


def _as_reloaded(model):
    # A reloaded adapter carries no record of the call that added it.
    object.__delattr__(model, "_unsloth_mlx_peft_request")
    return model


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


def test_kept_moe_adapters_with_per_expert_scales_are_accepted():
    mixtral = pytest.importorskip("mlx_lm.models.mixtral")
    args = dict(ARGS, model_type="mixtral", num_local_experts=4, num_experts_per_tok=2, num_key_value_heads=4)
    model = _peft(mixtral.Model(mixtral.ModelArgs(**args)))
    switch = [m for _n, m in model.named_modules() if type(m).__name__ == "LoRASwitchLinear"]
    assert switch
    for module in switch:
        # Per-expert scales, as some mlx-lm releases and reloads store them.
        module.scale = mx.full((4, 1, 1), float(module.scale))
    before = _lora(model)
    model = _peft(model)
    assert _lora(model).keys() == before.keys()


def test_kept_adapters_still_train_requested_full_modules():
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS))))
    model.freeze()
    model = _peft(model, modules_to_save=["embed_tokens"])
    trainable = dict(tree_flatten(model.trainable_parameters())).keys()
    assert "model.embed_tokens.weight" in trainable
    assert model._unsloth_cpt_full_module_weight_keys == {"model.embed_tokens.weight"}


def test_kept_adapters_refuse_a_qat_scheme_their_base_cannot_simulate():
    model = llama.Model(llama.ModelArgs(**ARGS))
    nn.quantize(model, group_size=32, bits=4)
    model = _peft(model)
    with pytest.raises(ValueError, match="requests 8-bit"):
        _peft(model, qat_scheme="int8")


def test_kept_adapters_freeze_a_trainable_base_but_keep_earlier_full_modules():
    model = _peft(llama.Model(llama.ModelArgs(**ARGS)), modules_to_save=["embed_tokens"])
    expected = dict(tree_flatten(model.trainable_parameters())).keys()
    _as_reloaded(model).unfreeze()
    model = _peft(model)
    assert dict(tree_flatten(model.trainable_parameters())).keys() == expected


def test_kept_qat_adapters_accept_the_same_request_again():
    model = llama.Model(llama.ModelArgs(**ARGS))
    nn.quantize(model, group_size=32, bits=4)
    model = _peft(_peft(model, qat_scheme="int4"), qat_scheme="int4")
    assert all(getattr(m, "_unsloth_mlx_qat_active", False)
               for _n, m in model.named_modules() if type(m).__name__ == "LoRALinear")


def test_kept_float32_per_expert_scales_match_their_own_settings():
    mixtral = pytest.importorskip("mlx_lm.models.mixtral")
    args = dict(ARGS, model_type="mixtral", num_local_experts=4, num_experts_per_tok=2, num_key_value_heads=4)
    config = dict(r=8, lora_alpha=128, use_rslora=True, use_gradient_checkpointing=False)
    model = FastMLXModel.get_peft_model(mixtral.Model(mixtral.ModelArgs(**args)), **config)
    for _n, module in model.named_modules():
        if type(module).__name__ == "LoRASwitchLinear":
            module.scale = mx.full((4, 1, 1), float(module.scale), dtype=mx.float32)
    FastMLXModel.get_peft_model(model, **config)


def test_kept_peft_full_state_modules_train_again():
    model = _peft(llama.Model(llama.ModelArgs(**ARGS)))
    model._unsloth_full_state_modules = {"lm_head": "modules_to_save"}
    model.freeze()
    model = _peft(model)
    assert "lm_head.weight" in dict(tree_flatten(model.trainable_parameters()))


def test_kept_embedding_adapters_refuse_qat():
    from mlx_lm.tuner.lora import LoRAEmbedding

    model = llama.Model(llama.ModelArgs(**ARGS))
    nn.quantize(model, group_size=32, bits=4)
    model = _peft(model)
    model.model.embed_tokens = LoRAEmbedding.from_base(model.model.embed_tokens, r=4, scale=4.0)
    with pytest.raises(ValueError, match="quantized LoRA targets"):
        _peft(model, qat_scheme="int4")


@pytest.mark.parametrize("saved, requested", [(0.25, 0.0), (0.0, 0.1)])
def test_kept_adapters_refuse_a_different_dropout(saved, requested):
    model = _peft(llama.Model(llama.ModelArgs(**ARGS)), lora_dropout=saved)
    with pytest.raises(TypeError, match="lora_dropout"):
        _peft(model, lora_dropout=requested)
    _peft(model, lora_dropout=saved)


def test_kept_adapters_leave_frozen_full_modules_frozen():
    from mlx_lm.tuner.lora import LoRALinear

    model = _peft(llama.Model(llama.ModelArgs(**ARGS)))
    model.lm_head = LoRALinear.from_base(model.lm_head, r=4, scale=4.0)
    model._unsloth_full_state_modules = {"lm_head": "embedding_auto", "model.embed_tokens": "embedding_auto"}
    model._unsloth_cpt_full_module_weight_keys = {"model.embed_tokens.weight"}
    model.freeze()
    model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
    model = _peft(model)
    trainable = dict(tree_flatten(model.trainable_parameters()))
    assert "lm_head.lora_a" in trainable
    assert "lm_head.linear.weight" not in trainable
    assert "model.embed_tokens.weight" not in trainable


@pytest.mark.parametrize("reloaded", [False, True])
@pytest.mark.parametrize("kwargs", [
    dict(target_modules=["lm_head"]),
    dict(target_modules=["q_proj", "lm_head"]),
    dict(target_modules=["q_proj", "lm_head"], finetune_language_layers=False),
])
def test_kept_lm_head_adapter_trains_again(recwarn, kwargs, reloaded):
    model = _peft(llama.Model(llama.ModelArgs(**ARGS)), **kwargs)
    trainable = dict(tree_flatten(model.trainable_parameters())).keys()
    assert "lm_head.lora_a" in trainable
    model = _peft(_as_reloaded(model) if reloaded else model, **kwargs)

    assert dict(tree_flatten(model.trainable_parameters())).keys() == trainable
    assert not [w for w in recwarn if "lm_head" in str(w.message)]


def test_kept_adapters_refuse_targets_they_do_not_cover():
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS)), target_modules=["q_proj"]))
    for targets in (["v_proj"], ["self_attn.v_proj"]):
        with pytest.raises(TypeError, match="v_proj"):
            _peft(model, target_modules=targets)
    _peft(model, target_modules=["q_proj"])


def test_kept_adapters_repair_modules_built_without_init():
    class Bare(nn.Module):
        pass

    model = _peft(llama.Model(llama.ModelArgs(**ARGS)))
    bare = Bare.__new__(Bare)
    dict.__init__(bare)
    model.model.layers[0].bare = bare
    model = _peft(model)
    assert hasattr(bare, "_no_grad")


def test_kept_adapters_keep_reloaded_auxiliary_tensors_training():
    model = _peft(llama.Model(llama.ModelArgs(**ARGS)))
    model._unsloth_reloaded_parameter_keys = {"model.norm.weight"}
    model.model.norm.unfreeze()
    model = _peft(model)
    assert "model.norm.weight" in dict(tree_flatten(model.trainable_parameters()))


@pytest.mark.parametrize("targets", [["q_proj", "lm_head"], "all-linear"])
def test_kept_adapters_refuse_uncovered_head_and_all_linear_targets(targets):
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS)), target_modules=["q_proj"]))
    with pytest.raises(TypeError, match="no adapter yet"):
        _peft(model, target_modules=targets)


def test_kept_adapters_accept_a_layer_local_path_they_cover():
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS)), target_modules=["q_proj"]))
    _peft(model, target_modules=["self_attn.q_proj"])


def test_a_qualified_target_is_a_different_request_in_the_same_session():
    model = _peft(llama.Model(llama.ModelArgs(**ARGS)), target_modules=["q_proj"])
    with pytest.raises(TypeError, match="target_modules"):
        _peft(model, target_modules=["self_attn.q_proj"])


def test_kept_all_linear_adapters_accept_all_linear_again():
    model = _peft(llama.Model(llama.ModelArgs(**ARGS)), target_modules="all-linear")
    _peft(model, target_modules="all-linear")


def _sparse():
    model = llama.Model(llama.ModelArgs(**ARGS))
    for layer in model.model.layers:
        layer.self_attn.indexer = nn.Module()
        layer.self_attn.indexer.q_proj = nn.Linear(32, 32, bias=False)
        layer.self_attn.indexer.wk = nn.Linear(32, 32, bias=False)
    return model


SPARSE_TARGETS = [None, "all-linear", ["q_proj", "v_proj"], ["q_proj", "wk"]]


@pytest.mark.parametrize("reloaded", [False, True])
@pytest.mark.parametrize("targets", SPARSE_TARGETS, ids=str)
def test_kept_adapters_beside_a_sparse_attention_indexer_accept_the_same_request(targets, reloaded):
    model = _peft(_sparse(), target_modules=targets)
    before = set(_lora(model))
    assert not any("indexer.q_proj" in name for name in before)
    if reloaded:
        _as_reloaded(model)
    assert set(_lora(_peft(model, target_modules=targets))) == before


@pytest.mark.parametrize("targets", SPARSE_TARGETS[:3], ids=str)
def test_older_adapters_on_a_sparse_attention_indexer_keep_training(monkeypatch, targets):
    from unsloth_zoo.mlx import loader
    with monkeypatch.context() as older:
        older.setattr(loader, "_in_token_selector", lambda path: False)
        model = _as_reloaded(_peft(_sparse(), target_modules=targets))
    before = set(_lora(model))
    assert any("indexer.q_proj" in name for name in before)
    model = _peft(model, target_modules=targets)
    assert set(_lora(model)) == before <= set(dict(tree_flatten(model.trainable_parameters())))


@pytest.mark.parametrize("change", [
    dict(finetune_language_layers=False), dict(finetune_mlp_modules=False),
    dict(target_modules=["q_proj"]), dict(modules_to_save=["embed_tokens"]), dict(finetune_last_n_layers=1),
])
def test_kept_adapters_refuse_any_changed_request_from_the_same_session(change):
    model = _peft(llama.Model(llama.ModelArgs(**ARGS)))
    with pytest.raises(TypeError, match=next(iter(change))):
        _peft(model, **change)


def test_recorded_request_stays_out_of_the_module_tree():
    model = _peft(llama.Model(llama.ModelArgs(**ARGS)))
    assert "_unsloth_mlx_peft_request" not in model.keys()
    assert model._unsloth_mlx_peft_request["target_modules"] is None


def test_kept_adapters_keep_dict_held_reloaded_tensors_training():
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS))))
    model.model.layers[0].external = {"scale": mx.ones((2,))}
    model._unsloth_reloaded_parameter_keys = {"model.layers.0.external.scale"}
    model.model.layers[0].unfreeze(keys=["external.scale"], recurse=False)
    model = _peft(model)
    assert "model.layers.0.external.scale" in dict(tree_flatten(model.trainable_parameters()))


def test_kept_full_module_keys_merge_with_a_new_full_module():
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS))))
    model._unsloth_cpt_full_module_weight_keys = {"model.embed_tokens.weight"}
    model = _peft(model, modules_to_save=["lm_head"])
    assert model._unsloth_cpt_full_module_weight_keys == {"model.embed_tokens.weight", "lm_head.weight"}


def test_reloaded_adapters_refuse_a_target_that_matches_nothing():
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS)), target_modules=["q_proj"]))
    with pytest.raises(ValueError, match="No MLX LoRA target modules"):
        _peft(model, target_modules=["typo"])


def test_reloaded_partial_adapters_refuse_the_default_language_request():
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS)), target_modules=["q_proj"]))
    with pytest.raises(TypeError, match="v_proj"):
        _peft(model)
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS))))
    _peft(model)


def test_reloaded_adapters_refuse_a_default_request_with_every_role_off():
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS))))
    with pytest.raises(ValueError):
        _peft(model, finetune_attention_modules=False, finetune_mlp_modules=False)


def test_kept_float16_full_state_modules_train_in_float32():
    model = llama.Model(llama.ModelArgs(**ARGS))
    model.set_dtype(mx.float16)
    model = _as_reloaded(_peft(model))
    model._unsloth_full_state_modules = {"model.embed_tokens": "modules_to_save"}
    model = _peft(model)
    assert model.model.embed_tokens.weight.dtype == mx.float32
    assert "model.embed_tokens.weight" in dict(tree_flatten(model.trainable_parameters()))
    assert model(mx.array([[1, 2]])).dtype == mx.float16


def test_kept_float16_adapters_leave_a_float32_base_embedding_float32():
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS))))
    model.update(tree_unflatten([(k, v.astype(mx.float16)) for k, v in _lora(model).items()]))
    model._unsloth_full_state_modules = {"model.embed_tokens": "modules_to_save"}
    model = _peft(model)
    assert model.model.embed_tokens(mx.array([[1]])).dtype == mx.float32


def test_reloaded_adapters_with_per_module_ranks_accept_the_top_level_settings():
    from mlx_lm.tuner.lora import LoRALinear

    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS)), lora_alpha=16))
    attn = model.model.layers[0].self_attn
    attn.v_proj = LoRALinear.from_base(attn.v_proj.linear, r=8, scale=2.0)
    _peft(model, lora_alpha=16)
    # Dropout is still checked across modules.
    with pytest.raises(TypeError, match="already has LoRA adapters"):
        _peft(model, lora_dropout=0.1)


@pytest.mark.parametrize("narrower", [
    dict(target_modules=["q_proj"], finetune_last_n_layers=1), dict(target_modules=["q_proj"]),
    dict(finetune_language_layers=False),
])
def test_reloaded_adapters_refuse_a_narrower_request(narrower):
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS)), target_modules=["q_proj", "o_proj"]))
    with pytest.raises(TypeError, match="outside the request"):
        _peft(model, **narrower)


def test_kept_float16_per_expert_scales_match_their_own_settings():
    mixtral = pytest.importorskip("mlx_lm.models.mixtral")
    args = dict(ARGS, model_type="mixtral", num_local_experts=4, num_experts_per_tok=2, num_key_value_heads=4)
    config = dict(r=8, lora_alpha=128, use_rslora=True, use_gradient_checkpointing=False,
                  target_modules=["gate_proj", "up_proj", "down_proj"])
    model = FastMLXModel.get_peft_model(mixtral.Model(mixtral.ModelArgs(**args)), **config)
    object.__delattr__(model, "_unsloth_mlx_peft_request")
    for _n, module in model.named_modules():
        if type(module).__name__ == "LoRASwitchLinear":
            module.scale = mx.full((4, 1, 1), float(module.scale), dtype=mx.float16)
    FastMLXModel.get_peft_model(model, **config)


def test_kept_adapters_with_layer_wrapped_tensors_refuse_another_rank():
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS))))
    attn = model.model.layers[0].self_attn
    for name in ("q_proj", "v_proj"):
        wrapper = getattr(attn, name)
        a, b = nn.Linear(32, 4, bias=False), nn.Linear(4, 32, bias=False)
        a.weight, b.weight = wrapper.lora_a.T, wrapper.lora_b.T
        wrapper.lora_a, wrapper.lora_b = a, b
    with pytest.raises(TypeError, match="already has LoRA adapters"):
        FastMLXModel.get_peft_model(model, r=8, lora_alpha=32, use_gradient_checkpointing=False)


def test_reloaded_patterned_adapters_without_a_top_level_pair_are_accepted():
    from mlx_lm.tuner.lora import LoRALinear

    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS)), target_modules=["q_proj", "v_proj"]))
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.q_proj = LoRALinear.from_base(attn.q_proj.linear, r=4, scale=4.0)
        attn.v_proj = LoRALinear.from_base(attn.v_proj.linear, r=8, scale=1.0)
    FastMLXModel.get_peft_model(
        model, r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], use_gradient_checkpointing=False,
    )


def test_kept_float16_scale_arrays_do_not_make_a_float32_base_float16():
    model = _as_reloaded(_peft(llama.Model(llama.ModelArgs(**ARGS))))
    model.model.layers[0].self_attn.q_proj.scale = mx.full((1,), 4.0, dtype=mx.float16)
    model._unsloth_full_state_modules = {"model.embed_tokens": "modules_to_save"}
    model = _peft(model)
    assert model.model.embed_tokens(mx.array([[1]])).dtype == mx.float32
