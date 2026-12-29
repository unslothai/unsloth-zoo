# SPDX-License-Identifier: AGPL-3.0-only
"""A 16-bit save on MLX has the base model's tensor names and shapes: transformers gives any other tensor random values."""

import json

import pytest

from mlx_simulation import mlx_is_simulated

mx = pytest.importorskip("mlx.core")
if mlx_is_simulated():
    pytest.skip(reason = "Needs native MLX, not the torch shim", allow_module_level = True)
else:
    from mlx.utils import tree_flatten, tree_unflatten
    from unsloth_zoo.mlx import utils
    from unsloth_zoo.mlx.hub_names import base_layout, source_shapes, to_base

EXPERTS = {f"model.experts.{e}.up.weight": (6, 4) for e in range(3)}
BASE = {
    "model.embed.weight": (8, 4), "model.proj.weight": (4, 4), "model.conv.weight": (5, 3, 2, 2), "model.depthwise.weight": (5, 1, 3),
    "model.norm.weight": (6,), "model.scale": (1,), "model.fused.weight": (3, 8, 6), "model.kv.weight": (2 * (5 + 3), 4), **EXPERTS,
}


def _sanitize(w):
    """What mlx-lm's and mlx-vlm's loaders do: rename, permute, stack, split, reshape, copy, and add 1 in place."""
    kv = w["model.kv.weight"].reshape(2, 8, 4)
    norm = w["model.norm.weight"]
    norm += 1
    return {
        "embed.weight": w["model.embed.weight"], "head.weight": w["model.embed.weight"],
        "proj.weight": w["model.proj.weight"].T, "conv.weight": w["model.conv.weight"].transpose(0, 2, 3, 1),
        "depthwise.weight": w["model.depthwise.weight"].moveaxis(2, 1), "norm.weight": norm, "scale": w["model.scale"].squeeze(),
        "gate.weight": w["model.fused.weight"][:, :3], "up.weight": w["model.fused.weight"][:, 3:],
        "k.weight": kv[:, :5].swapaxes(-1, -2), "v.weight": kv[:, 5:],
        "experts.weight": mx.stack([w[name] for name in EXPERTS]),
    }


def _save(folder, weights, **config):
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    return folder


def _same(found, expected):
    assert set(found) == set(expected)
    for name, value in expected.items():
        assert found[name].shape == value.shape and mx.allclose(found[name], value, atol = 1e-6), name


def _weights():
    return {name: mx.random.normal(shape) for name, shape in BASE.items()}


def test_every_change_of_a_loader_is_undone(tmp_path):
    base = _weights()
    folder = _save(tmp_path / "base", base)
    loaded = _sanitize({name: mx.array(value) for name, value in base.items()})
    _same(to_base(loaded, base_layout(source_shapes(folder), _sanitize, loaded), source_shapes(folder)), base)


def _double_in_place(value):
    value *= 2


@pytest.mark.parametrize("change", [
    lambda w: w.update({"proj.weight": w["proj.weight"] * 2}),                       # scaled
    lambda w: _double_in_place(w["embed.weight"]),                                   # the same array, scaled
    lambda w: w.update({"proj.weight": w["proj.weight"][::-1]}),                     # reordered
    lambda w: w.update({"proj.weight": mx.zeros((4, 4))}),                           # from no tensor of the base
    lambda w: w.update({"experts.weight": w["experts.weight"][mx.array([0, 0, 1])]}),  # one expert twice
], ids = ["scaled", "scaled_in_place", "reordered", "invented", "repeated"])
def test_what_cannot_be_undone_is_refused(tmp_path, change):
    def sanitize(weights):
        loaded = _sanitize(weights)
        change(loaded)
        return loaded
    folder = _save(tmp_path / "base", _weights())
    assert base_layout(source_shapes(folder), sanitize, sanitize(_weights())) is None


def test_a_scaled_number_is_not_taken_for_another_one():
    shapes = {f"gate.{i}": (1,) for i in range(4)}
    given = {name: mx.zeros(shape) for name, shape in shapes.items()}
    assert base_layout(shapes, lambda w: w, given)
    for scaled in shapes:
        assert base_layout(shapes, lambda w: {**w, scaled: w[scaled] * 2}, given) is None


def test_half_a_tensor_is_refused(tmp_path):
    folder, loaded = _save(tmp_path / "base", _weights()), _sanitize(_weights())
    del loaded["gate.weight"]
    assert base_layout(source_shapes(folder), _sanitize, loaded) is None


def test_a_head_trained_apart_from_its_embedding_is_refused(tmp_path):
    folder, loaded = _save(tmp_path / "base", _weights()), _sanitize(_weights())
    assert base_layout(source_shapes(folder), _sanitize, loaded, {"head.weight"})
    loaded["head.weight"] = loaded["head.weight"] + 1
    assert base_layout(source_shapes(folder), _sanitize, loaded, {"head.weight"}) is None


def _lora(folder):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from unsloth_zoo.mlx.loader import FastMLXModel
    PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel({f"t{i}": i for i in range(64)}, unk_token = "t0")), unk_token = "t0", eos_token = "t1",
    ).save_pretrained(folder)
    model, tokenizer = FastMLXModel.from_pretrained(str(folder), max_seq_length = 64, load_in_4bit = False)
    model = FastMLXModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "up_proj"], use_gradient_checkpointing = False)
    model.update(tree_unflatten([(k, mx.random.normal(v.shape) * 0.3) for k, v in tree_flatten(model.trainable_parameters()) if k.endswith("lora_b")]))
    return model, tokenizer, FastMLXModel


def test_merged_experts_get_their_own_names_back(tmp_path):
    from mlx_lm.models import qwen3_moe
    config = dict(
        model_type = "qwen3_moe", architectures = ["Qwen3MoeForCausalLM"], hidden_size = 32, num_hidden_layers = 2, intermediate_size = 48,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8, num_experts = 4, num_experts_per_tok = 2, decoder_sparse_step = 1,
        mlp_only_layers = [], moe_intermediate_size = 16, rms_norm_eps = 1e-6, vocab_size = 64, rope_theta = 10000.0,
        tie_word_embeddings = False, max_position_embeddings = 128, norm_topk_prob = True, torch_dtype = "bfloat16",
    )
    base = {}
    for name, value in tree_flatten(qwen3_moe.Model(qwen3_moe.ModelArgs.from_dict(config)).parameters()):
        value = value.astype(mx.bfloat16)
        for expert in range(4) if ".switch_mlp." in name else ():
            base[name.replace("switch_mlp", f"experts.{expert}")] = value[expert]
        if ".switch_mlp." not in name:
            base[name] = value
    model, tokenizer, loader = _lora(_save(tmp_path / "base", base, **config))
    tokens = mx.array([[3, 17, 42, 9, 7, 21]])
    live = model(tokens)
    model.save_pretrained_merged(str(tmp_path / "merged"), tokenizer, save_method = "merged_16bit")
    merged, metadata = mx.load(str(tmp_path / "merged" / "model.safetensors"), return_metadata = True)
    assert {name: value.shape for name, value in merged.items()} == {name: value.shape for name, value in base.items()}
    assert metadata["format"] == "pt"
    assert set(json.loads((tmp_path / "merged" / "model.safetensors.index.json").read_text())["weight_map"]) == set(base)
    _same({k: v for k, v in merged.items() if "q_proj" not in k and "up_proj" not in k},
          {k: v for k, v in base.items() if "q_proj" not in k and "up_proj" not in k})
    assert not mx.allclose(merged["model.layers.1.mlp.experts.3.up_proj.weight"], base["model.layers.1.mlp.experts.3.up_proj.weight"])
    reloaded, _ = loader.from_pretrained(str(tmp_path / "merged"), max_seq_length = 64, load_in_4bit = False)
    assert mx.abs(reloaded(tokens) - live).max().item() < 0.05
    # Full fine-tuning saves through the trainer.
    from types import SimpleNamespace
    from unsloth_zoo.mlx.trainer import MLXTrainer
    whole, _ = loader.from_pretrained(str(tmp_path / "base"), max_seq_length = 64, load_in_4bit = False, full_finetuning = True)
    MLXTrainer._save_model_impl(SimpleNamespace(model = whole, tokenizer = tokenizer), str(tmp_path / "whole"))
    assert set(mx.load(str(tmp_path / "whole" / "model.safetensors"))) == set(base)
    # GGUF export renames the tensors itself, from MLX's names.
    utils.save_merged_model(model, tokenizer, tmp_path / "gguf", dequantize = True)
    assert any(".switch_mlp." in name for name in mx.load(str(tmp_path / "gguf" / "model.safetensors")))


def test_a_vision_model_gets_its_names_and_picture_kernel_back(tmp_path):
    qwen3_vl = pytest.importorskip("mlx_vlm.models.qwen3_vl")
    text = dict(model_type = "qwen3_vl_text", hidden_size = 32, num_hidden_layers = 1, intermediate_size = 48, num_attention_heads = 4,
                num_key_value_heads = 2, head_dim = 8, rms_norm_eps = 1e-6, vocab_size = 64, rope_theta = 10000.0, max_position_embeddings = 128,
                tie_word_embeddings = True, rope_scaling = {"mrope_section": [2, 1, 1], "rope_type": "default"})
    vision = dict(model_type = "qwen3_vl", depth = 1, hidden_size = 32, intermediate_size = 48, num_heads = 4, out_hidden_size = 32,
                  patch_size = 4, spatial_merge_size = 2, temporal_patch_size = 2, num_position_embeddings = 16, deepstack_visual_indexes = [0])
    config = dict(model_type = "qwen3_vl", tie_word_embeddings = True, text_config = text, vision_config = vision)
    model = qwen3_vl.Model(qwen3_vl.ModelConfig(
        text_config = qwen3_vl.TextConfig.from_dict(text), vision_config = qwen3_vl.VisionConfig.from_dict(vision), model_type = "qwen3_vl"))
    loaded = dict(tree_flatten(model.parameters()))
    base = {}
    for name, value in loaded.items():
        if name.endswith("patch_embed.proj.weight"):
            value = value.transpose(0, 4, 1, 2, 3)
        base[name.replace("language_model.model.", "model.language_model.").replace("vision_tower.", "model.visual.")] = value
    assert base["model.visual.patch_embed.proj.weight"].shape == (32, 3, 2, 4, 4)
    model._src_path, model._config = str(_save(tmp_path / "base", base, **config)), config
    layout = utils._base_layout(model, {"language_model.model.embed_tokens.weight": None}, ())  # one written in pieces
    assert all(value is loaded[name] for name, value in tree_flatten(model.parameters()))
    _same(to_base(loaded, *layout), base)


def test_a_model_with_its_base_names_is_saved_as_before(tmp_path, capsys):
    from mlx_lm.models import qwen2
    config = dict(model_type = "qwen2", hidden_size = 32, intermediate_size = 48, num_hidden_layers = 1, num_attention_heads = 4,
                  num_key_value_heads = 2, vocab_size = 64, rms_norm_eps = 1e-6, tie_word_embeddings = False)
    model = qwen2.Model(qwen2.ModelArgs.from_dict(config))
    model._src_path, model._config = str(_save(tmp_path / "base", dict(tree_flatten(model.parameters())), **config)), config
    assert utils._base_layout(model, {}, ()) is None and not capsys.readouterr().out
    model.sanitize = lambda weights: {}["lm_head"]  # Gemma 3's fails on a loaded model
    assert utils._base_layout(model, {}, ()) is None and not capsys.readouterr().out
    model._src_path = str(tmp_path / "gone")
    assert utils._base_layout(model, {}, ()) is None and "keeps MLX's tensor names" in capsys.readouterr().out
