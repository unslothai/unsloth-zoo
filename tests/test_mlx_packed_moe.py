# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A Qwen3 MoE folder in bitsandbytes, GPTQ, AWQ or MLX 4-bit loads, and a merged save has the tensor names of the base."""

import json
import shutil

import pytest

from mlx_simulation import mlx_is_simulated

pytest.importorskip("mlx.core")
if mlx_is_simulated():
    pytest.skip(reason = "Needs native MLX, not the torch shim", allow_module_level = True)
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("mlx_lm")

from safetensors.torch import load_file, save_file

EXPERTS, GROUP = 4, 32
CONFIG = {
    "model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"], "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
    "moe_intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "num_experts": EXPERTS,
    "num_experts_per_tok": 2, "decoder_sparse_step": 1, "mlp_only_layers": [], "norm_topk_prob": True, "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
}


def _dense():
    torch.manual_seed(0)
    shapes = {"model.embed_tokens.weight": (256, 64), "lm_head.weight": (256, 64), "model.norm.weight": (64,)}
    for layer in range(2):
        at = f"model.layers.{layer}."
        shapes.update({at + "self_attn.q_proj.weight": (64, 64), at + "self_attn.k_proj.weight": (32, 64), at + "self_attn.v_proj.weight": (32, 64)})
        shapes.update({at + "self_attn.o_proj.weight": (64, 64), at + "self_attn.q_norm.weight": (16,), at + "self_attn.k_norm.weight": (16,)})
        shapes.update({at + "input_layernorm.weight": (64,), at + "post_attention_layernorm.weight": (64,), at + "mlp.gate.weight": (EXPERTS, 64)})
        shapes.update({f"{at}mlp.experts.{e}.{name}_proj.weight": (64, 64) for e in range(EXPERTS) for name in ("gate", "up", "down")})
    return {name: torch.ones(shape) if len(shape) == 1 else torch.randn(shape) / 8 for name, shape in shapes.items()}


def _write(folder, tensors, quantization = None, config = CONFIG):
    from tokenizers import Tokenizer, models

    folder.mkdir()
    save_file({name: value.contiguous() for name, value in tensors.items()}, folder / "model.safetensors", metadata = {"format": "pt"})
    (folder / "config.json").write_text(json.dumps({**config, **({"quantization_config": quantization} if quantization else {})}))
    words = Tokenizer(models.WordLevel({f"w{i}": i for i in range(256)}, unk_token = "w3"))
    transformers.PreTrainedTokenizerFast(tokenizer_object = words, eos_token = "w2", unk_token = "w3").save_pretrained(folder)


def _nibbles(value, order):
    """[a, 8 b] of 0..15 as [a, b] int32, value i of eight at 4 * order[i] bits."""
    words = sum(value[:, i::8].long() << (4 * bit) for i, bit in enumerate(order))
    return (words - (words >= 2**31).long() * 2**32).to(torch.int32)


def _packed(kind, dense):
    tensors = {name: value.half() for name, value in dense.items() if not name.endswith("_proj.weight")}
    for name, value in dense.items():
        if name in tensors:
            continue
        if kind == "bitsandbytes_8bit":
            scale = value.abs().amax(1)
            tensors.update({name: (value / scale[:, None] * 127).round().to(torch.int8), name.removesuffix("weight") + "SCB": scale})
            tensors[name + "_format"] = torch.tensor(0, dtype = torch.uint8)
            continue
        if kind == "bitsandbytes":
            from bitsandbytes.functional import quantize_4bit
            weight, state = quantize_4bit(value, quant_type = "nf4", compress_statistics = True)
            tensors[name] = weight
            tensors.update({f"{name}.{key}": part for key, part in state.as_dict(packed = True).items()})
            continue
        groups = value.view(value.shape[0], -1, GROUP)
        low, high = groups.amin(-1).clamp(max = 0), groups.amax(-1).clamp(min = 0)
        scale = (high - low) / 15
        zero = (-low / scale).round().clamp(1, 15)
        codes = ((groups / scale[..., None]).round() + zero[..., None]).clamp(0, 15).view_as(value)
        path = name.removesuffix(".weight")
        if kind == "gptq":
            weight, zeros = _nibbles(codes, range(8)).T, _nibbles(zero.T - 1, range(8))
        else:
            order = [0, 4, 1, 5, 2, 6, 3, 7]
            weight, zeros = _nibbles(codes.T, order), _nibbles(zero.T, order)
        tensors.update({path + ".qweight": weight, path + ".qzeros": zeros, path + ".scales": scale.T.half()})
    return tensors


@pytest.fixture(params = ["bitsandbytes", "bitsandbytes_8bit", "gptq", "awq", "mlx"])
def source(request, tmp_path):
    from unsloth_zoo.mlx import loader

    kind, dense = request.param, _dense()
    folder = tmp_path / kind
    if kind == "bitsandbytes":
        try:
            with loader._BNB_IMPORT_LOCK, loader._lifted_bitsandbytes_stub(), loader._package_or_own_bitsandbytes():
                tensors = _packed(kind, dense)
        except ImportError:
            pytest.skip(reason = "needs bitsandbytes or Unsloth's stand-in for it")
        _write(folder, tensors, {"quant_method": kind, "load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True})
    elif kind == "bitsandbytes_8bit":
        _write(folder, _packed(kind, dense), {"quant_method": "bitsandbytes", "load_in_8bit": True})
    elif kind == "mlx":
        from mlx_lm.convert import convert
        _write(tmp_path / "dense", {name: value.half() for name, value in dense.items()})
        convert(str(tmp_path / "dense"), mlx_path = str(folder), quantize = True, q_group_size = GROUP, q_bits = 4)
    else:
        size = {"group_size": GROUP} if kind == "gptq" else {"q_group_size": GROUP, "version": "gemm", "zero_point": True}
        _write(folder, _packed(kind, dense), {"quant_method": kind, "bits": 4, **size})
    return folder, dense


@pytest.mark.parametrize("load_in_4bit", [True, False])
def test_it_loads_and_merges_under_the_names_of_the_base(source, tmp_path, load_in_4bit, monkeypatch, capsys):
    from unsloth_zoo.mlx import loader
    from unsloth_zoo.mlx.loader import FastMLXModel

    monkeypatch.setattr(loader, "_DEQUANT_SHARD_BYTES", 1 << 15)  # so that the 16-bit copy has many files
    folder, dense = source
    model, tokenizer = FastMLXModel.from_pretrained(str(folder), max_seq_length = 64, load_in_4bit = load_in_4bit)
    model = FastMLXModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"])
    merged = tmp_path / "merged"
    model.save_pretrained_merged(str(merged), tokenizer)
    assert "keeps MLX's tensor names" not in capsys.readouterr().out
    got = {name: value.float() for file in merged.glob("*.safetensors") for name, value in load_file(file).items()}
    assert {name: value.shape for name, value in got.items()} == {name: value.shape for name, value in dense.items()}
    # The step of 4 bits is about 0.05 here; an expert under another's name would be several times as far away.
    assert max(float((got[name] - value).abs().mean()) for name, value in dense.items()) < 0.03
    _, info = transformers.AutoModelForCausalLM.from_pretrained(merged, output_loading_info = True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    shutil.rmtree(merged)


MODELS = {
    "mixtral": dict(num_local_experts = EXPERTS),
    "lfm2_moe": dict(num_experts = EXPERTS, moe_intermediate_size = 64, num_dense_layers = 1, layer_types = ["conv", "full_attention"], tie_word_embeddings = True),
    "glm4_moe_lite": dict(
        n_routed_experts = EXPERTS, moe_intermediate_size = 64, n_shared_experts = 1, first_k_dense_replace = 1, num_key_value_heads = 4,
        q_lora_rank = 32, kv_lora_rank = 32, qk_rope_head_dim = 16, qk_nope_head_dim = 32, v_head_dim = 32),
}


@pytest.mark.parametrize("model_type", MODELS)
def test_an_mlx_source_merges_under_the_names_of_transformers(model_type, tmp_path):
    from mlx_lm.convert import convert
    from unsloth_zoo.mlx.loader import FastMLXModel

    if model_type not in transformers.CONFIG_MAPPING:
        pytest.skip(reason = f"this transformers has no {model_type}")
    config = transformers.CONFIG_MAPPING[model_type](**{
        "vocab_size": 256, "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "num_experts_per_tok": 2, "max_position_embeddings": 64, "tie_word_embeddings": False, "pad_token_id": 0, **MODELS[model_type]})
    transformers.AutoModelForCausalLM.from_config(config).half().save_pretrained(tmp_path / "base")
    base = load_file(tmp_path / "base" / "model.safetensors")
    written = json.loads((tmp_path / "base" / "config.json").read_text())
    shutil.rmtree(tmp_path / "base")
    _write(tmp_path / "base", base, config = {"rope_theta": 10000.0, "num_experts": EXPERTS, **written})
    convert(str(tmp_path / "base"), mlx_path = str(tmp_path / "mlx"), quantize = True, q_group_size = GROUP, q_bits = 4)
    model, tokenizer = FastMLXModel.from_pretrained(str(tmp_path / "mlx"), max_seq_length = 64, load_in_4bit = True)
    model.save_pretrained_merged(str(tmp_path / "merged"), tokenizer)
    merged = {name: value for file in (tmp_path / "merged").glob("*.safetensors") for name, value in load_file(file).items()}
    assert {name: value.shape for name, value in merged.items()} == {name: value.shape for name, value in base.items()}


@pytest.mark.parametrize("model_type, name, needed", [
    ("mixtral", "block_sparse_moe.experts.0.w1", False), ("qwen3_moe", "mlp.experts.0.up_proj", True),
    ("kimi_linear", "block_sparse_moe.experts.0.w1", True), ("qwen3", "mlp.up_proj", False),
])
def test_gptq_experts_that_mlx_lm_stacks_keep_their_codes(model_type, name, needed, tmp_path):
    from unsloth_zoo.mlx import loader

    save_file({f"model.layers.0.{name}.qweight": torch.zeros(1)}, tmp_path / "gptq_model-4bit-128g.safetensors")
    assert loader._packed_experts_need_dense(tmp_path, {"model_type": model_type}, "gptq") is needed
