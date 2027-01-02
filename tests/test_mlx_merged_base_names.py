# SPDX-License-Identifier: AGPL-3.0-only

import json

import pytest

from mlx_simulation import mlx_is_simulated

mx = pytest.importorskip("mlx.core")
if mlx_is_simulated():
    pytest.skip(reason = "Needs native MLX, not the torch shim", allow_module_level = True)
else:
    from mlx.utils import tree_flatten, tree_unflatten
    from unsloth_zoo.mlx import utils

EXPERTS = {f"model.experts.{e}.up.weight": (6, 4) for e in range(3)}
BASE = {
    "model.embed.weight": (8, 4), "model.proj.weight": (4, 4), "model.conv.weight": (5, 3, 2, 2), "model.depthwise.weight": (5, 1, 3),
    "model.norm.weight": (6,), "model.scale": (1,), "model.fused.weight": (3, 8, 6), "model.kv.weight": (2 * (5 + 3), 4), **EXPERTS,
}


def _sanitize(w):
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
    (folder / "config.json").write_text(json.dumps(config), encoding = "utf-8")
    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    return folder


def _same(found, expected):
    assert set(found) == set(expected)
    for name, value in expected.items():
        assert found[name].shape == value.shape and mx.allclose(found[name], value, atol = 1e-6), name


def _weights():
    return {name: mx.random.normal(shape) for name, shape in BASE.items()}


def test_every_change_of_a_loader_is_undone():
    from unsloth_zoo.mlx.hub_names import base_layout, to_base

    base = _weights()
    loaded = _sanitize({name: mx.array(value) for name, value in base.items()})
    _same(to_base(loaded, base_layout(BASE, _sanitize, loaded), BASE), base)


def _double_in_place(value):
    value *= 2


@pytest.mark.parametrize("change", [
    lambda w: w.update({"proj.weight": w["proj.weight"] * 2}),
    lambda w: _double_in_place(w["embed.weight"]),
    lambda w: w.update({"proj.weight": w["proj.weight"][::-1]}),
    lambda w: w.update({"proj.weight": mx.zeros((4, 4))}),
    lambda w: w.update({"experts.weight": w["experts.weight"][mx.array([0, 0, 1])]}),
], ids = ["scaled", "scaled_in_place", "reordered", "invented", "repeated"])
def test_what_cannot_be_undone_is_refused(change):
    from unsloth_zoo.mlx.hub_names import base_layout

    def sanitize(weights):
        loaded = _sanitize(weights)
        change(loaded)
        return loaded
    assert base_layout(BASE, sanitize, sanitize(_weights())) is None


def test_a_scaled_number_is_not_taken_for_another_one():
    from unsloth_zoo.mlx.hub_names import base_layout

    shapes = {f"gate.{i}": (1,) for i in range(4)}
    given = {name: mx.zeros(shape) for name, shape in shapes.items()}
    assert base_layout(shapes, lambda w: w, given)
    for scaled in shapes:
        assert base_layout(shapes, lambda w: {**w, scaled: w[scaled] * 2}, given) is None


def test_half_a_tensor_is_refused():
    from unsloth_zoo.mlx.hub_names import base_layout

    loaded = _sanitize(_weights())
    del loaded["gate.weight"]
    assert base_layout(BASE, _sanitize, loaded) is None


def test_a_head_trained_apart_from_its_embedding_is_refused():
    from unsloth_zoo.mlx.hub_names import base_layout

    loaded = _sanitize(_weights())
    assert base_layout(BASE, _sanitize, loaded, {"head.weight"})
    loaded["head.weight"] = loaded["head.weight"] + 1
    assert base_layout(BASE, _sanitize, loaded, {"head.weight"}) is None


def _shift(model, scale = 0.3):
    model.update(tree_unflatten([(k, mx.random.normal(v.shape) * scale) for k, v in tree_flatten(model.trainable_parameters()) if k.endswith("lora_b")]))


def _lora(folder, scale = 0.3, **load):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from unsloth_zoo.mlx.loader import FastMLXModel
    PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel({f"t{i}": i for i in range(64)}, unk_token = "t0")), unk_token = "t0", eos_token = "t1",
    ).save_pretrained(folder)
    model, tokenizer = FastMLXModel.from_pretrained(str(folder), max_seq_length = 64, load_in_4bit = False, **load)
    model = FastMLXModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "up_proj"], use_gradient_checkpointing = False)
    _shift(model, scale)
    return model, tokenizer, FastMLXModel


def test_merged_experts_get_their_own_names_back(tmp_path):
    from mlx_lm.models import qwen3_moe
    from transformers import AutoModelForCausalLM
    mx.random.seed(42)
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
    mx.save_safetensors(str(tmp_path / "base" / "optimizer.safetensors"), {"model.layers.0.mlp.experts.0.up_proj.weight": mx.zeros((1,))})
    model.save_pretrained_merged(str(tmp_path / "merged"), tokenizer, save_method = "merged_16bit")
    _, info = AutoModelForCausalLM.from_pretrained(tmp_path / "merged", output_loading_info = True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    merged, metadata = mx.load(str(tmp_path / "merged" / "model.safetensors"), return_metadata = True)
    assert {name: value.shape for name, value in merged.items()} == {name: value.shape for name, value in base.items()}
    assert metadata["format"] == "pt"
    assert set(json.loads((tmp_path / "merged" / "model.safetensors.index.json").read_bytes())["weight_map"]) == set(base)
    _same({k: v for k, v in merged.items() if "q_proj" not in k and "up_proj" not in k},
          {k: v for k, v in base.items() if "q_proj" not in k and "up_proj" not in k})
    assert not mx.allclose(merged["model.layers.1.mlp.experts.3.up_proj.weight"], base["model.layers.1.mlp.experts.3.up_proj.weight"])
    reloaded, _ = loader.from_pretrained(str(tmp_path / "merged"), max_seq_length = 64, load_in_4bit = False)
    from types import SimpleNamespace
    from unsloth_zoo.mlx.trainer import MLXTrainer
    whole, _ = loader.from_pretrained(str(tmp_path / "base"), max_seq_length = 64, load_in_4bit = False, full_finetuning = True)
    MLXTrainer._save_model_impl(SimpleNamespace(model = whole, tokenizer = tokenizer), str(tmp_path / "whole"))
    assert set(mx.load(str(tmp_path / "whole" / "model.safetensors"))) == set(base)
    # Without base_names, the tensors keep MLX's names.
    utils.save_merged_model(model, tokenizer, tmp_path / "gguf", dequantize = True)
    assert any(".switch_mlp." in name for name in mx.load(str(tmp_path / "gguf" / "model.safetensors")))
    if mx.default_device() == mx.cpu:
        model.set_dtype(mx.float32)
        reloaded.set_dtype(mx.float32)
    assert mx.abs(reloaded(tokens) - model(tokens)).max().item() < 0.05


def test_a_vision_model_gets_its_names_and_picture_kernel_back(tmp_path):
    from unsloth_zoo.mlx.hub_names import to_base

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
    folder = _save(tmp_path / "base", base, **config)
    model._src_path, model._config = str(folder), config
    index = {"weight_map": dict.fromkeys(base, "model.safetensors")}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index), encoding = "utf-8")
    mx.save_safetensors(str(folder / "old.safetensors"), {"model.visual.patch_embed.proj.weight": mx.zeros((1,))})
    layout = utils._base_layout(model, {"language_model.model.embed_tokens.weight": None}, ())
    assert all(value is loaded[name] for name, value in tree_flatten(model.parameters()))
    _same(to_base(loaded, *layout), base)


def test_a_model_with_its_base_names_is_saved_as_before(tmp_path, capsys):
    from mlx_lm.models import qwen2
    config = dict(model_type = "qwen2", hidden_size = 32, intermediate_size = 48, num_hidden_layers = 1, num_attention_heads = 4,
                  num_key_value_heads = 2, vocab_size = 64, rms_norm_eps = 1e-6, tie_word_embeddings = False)
    model = qwen2.Model(qwen2.ModelArgs.from_dict(config))
    model._src_path, model._config = str(_save(tmp_path / "base", dict(tree_flatten(model.parameters())), **config)), config
    assert utils._base_layout(model, {}, ()) is None and not capsys.readouterr().out
    model.sanitize = lambda weights: {}["lm_head"]
    assert utils._base_layout(model, {}, ()) is None and not capsys.readouterr().out
    model._src_path = str(tmp_path / "gone")
    assert utils._base_layout(model, {}, ()) is None and "keeps MLX's tensor names" in capsys.readouterr().out


@pytest.mark.parametrize("packed", [True, False], ids = ["mxfp4", "16bit"])
def test_gpt_oss_is_read_and_saved_as_transformers_does(tmp_path, packed, monkeypatch):
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, GptOssConfig

    torch.manual_seed(0)
    mx.random.seed(0)
    reference = AutoModelForCausalLM.from_config(GptOssConfig(
        hidden_size = 64, num_hidden_layers = 2, intermediate_size = 96, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16,
        num_local_experts = 4, num_experts_per_tok = 2, vocab_size = 64, max_position_embeddings = 128, sliding_window = 64,
        layer_types = ["sliding_attention", "full_attention"], pad_token_id = None, eos_token_id = 1, bos_token_id = None,
    )).float().eval()
    weights = {name: value.contiguous() for name, value in reference.state_dict().items()}
    for name, value in weights.items():
        if name.endswith(("experts.gate_up_proj_bias", "experts.down_proj_bias")):
            value.normal_(std = 0.02)
    for name in [name for name in weights if name.endswith(("experts.gate_up_proj", "experts.down_proj"))]:
        experts, inputs, rows = weights[name].shape
        codes = torch.randint(0, 16, (experts, rows, inputs // 32, 32), dtype = torch.uint8)
        scales = torch.randint(123, 126, codes.shape[:3], dtype = torch.uint8)
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        values = torch.cat([levels, -levels])[codes.long()] * torch.exp2(scales - 127.0)[..., None]
        weights[name].copy_(values.reshape(experts, rows, inputs).transpose(1, 2))
        if packed:
            del weights[name]
            weights.update({f"{name}_blocks": codes[..., ::2] | codes[..., 1::2] << 4, f"{name}_scales": scales})
        else:
            weights[name] = weights[name].bfloat16()
    base = tmp_path / "base"
    base.mkdir()
    save_file(weights, base / "model.safetensors", metadata = {"format": "pt"})
    config = {**reference.config.to_dict(), "architectures": ["GptOssForCausalLM"], "torch_dtype": "float32"}
    config.pop("dtype", None)
    if packed:
        config["quantization_config"] = {"quant_method": "mxfp4"}
    (base / "config.json").write_text(json.dumps(config), encoding = "utf-8")

    ids = [[3, 17, 42, 9, 7, 21]]

    def torch_logits(model):
        with torch.no_grad():
            return model(torch.tensor(ids)).logits.float().numpy()

    def mlx_logits(model):
        if mx.default_device() == mx.cpu:
            model.set_dtype(mx.float32)
        return np.array(model(mx.array(ids)).astype(mx.float32))

    model, tokenizer, loader = _lora(base, scale = 0.0)
    expected = torch_logits(reference)
    assert np.allclose(mlx_logits(model), expected, atol = 0.02)
    _shift(model)
    live = mlx_logits(model)
    assert abs(live - expected).max() > 0.2
    # The GGUF export saves without base_names, and llama.cpp reads the same names.
    for folder, base_names in (tmp_path / "merged", True), (tmp_path / "gguf", False):
        utils.save_merged_model(model, tokenizer, folder, dequantize = True, base_names = base_names)
        merged, info = AutoModelForCausalLM.from_pretrained(folder, torch_dtype = torch.float32, output_loading_info = True)
        assert not info["missing_keys"] and not info["unexpected_keys"]
        assert np.allclose(torch_logits(merged.eval()), live, atol = 0.05)
        assert set(load_file(folder / "model.safetensors")) == set(reference.state_dict())
    again, _ = loader.from_pretrained(str(tmp_path / "merged"), max_seq_length = 64, load_in_4bit = False)
    assert np.allclose(mlx_logits(again), live, atol = 0.05)
    # A distillation teacher loads without FastMLXModel, which patched mlx-lm above.
    from mlx_lm.models import gpt_oss
    from unsloth_zoo.mlx.distill import load_teacher
    monkeypatch.setattr(gpt_oss.Model, "sanitize", gpt_oss.Model.sanitize.__wrapped__)
    teacher, _ = load_teacher(str(tmp_path / "merged"))
    assert np.allclose(mlx_logits(teacher), live, atol = 0.05)


@pytest.mark.parametrize("truncate, text_only", [(False, None), (True, None), (False, False)])
def test_gpt_oss_turns_positions_as_transformers_does(tmp_path, truncate, text_only):
    import numpy as np
    from mlx_lm.models import gpt_oss
    from transformers import GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding
    if text_only is False:  # loads through mlx-vlm
        pytest.importorskip("mlx_vlm.models.gpt_oss")

    # The settings of openai/gpt-oss-20b, which say truncate = False.
    scaling = {"rope_type": "yarn", "factor": 32.0, "beta_fast": 32.0, "beta_slow": 1.0, "original_max_position_embeddings": 4096, "truncate": truncate}
    config = dict(
        hidden_size = 32, num_hidden_layers = 2, intermediate_size = 32, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 64,
        num_local_experts = 2, num_experts_per_tok = 1, vocab_size = 64, sliding_window = 64, rope_theta = 150000.0,
        layer_types = ["sliding_attention", "full_attention"],
    )
    base = gpt_oss.Model(gpt_oss.ModelArgs.from_dict(config))
    folder = _save(tmp_path / "base", dict(tree_flatten(base.parameters())), model_type = "gpt_oss", rope_scaling = scaling, **config)
    model = _lora(folder, text_only = text_only)[0]
    expected = GptOssRotaryEmbedding(GptOssConfig(**config, rope_scaling = scaling, max_position_embeddings = 131072)).inv_freq.numpy()
    ropes = [module._freqs for name, module in model.named_modules() if name.endswith("self_attn.rope")]
    assert len(ropes) == 2
    for freqs in ropes:
        assert np.allclose(1 / np.array(freqs), expected, rtol = 1e-5, atol = 0)
