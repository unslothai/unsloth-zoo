# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import json
import os
import re

import pytest
import torch

pytest.importorskip("compressed_tensors")
import transformers
from packaging.version import Version
from safetensors.torch import load_file, save_file

from unsloth_zoo.cpu import FastCPUModel, loader
from unsloth_zoo.cpu.runtime import cpu_bf16_supported

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_COMMON = dict(
    vocab_size = 96, hidden_size = 64, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
    num_key_value_heads = 2, max_position_embeddings = 64, tie_word_embeddings = False, initializer_range = 0.1,
)
_MOE = dict(moe_intermediate_size = 32, num_experts_per_tok = 2)
_DEEPSEEK = dict(_MOE, n_routed_experts = 4, n_shared_experts = 1, first_k_dense_replace = 1, n_group = 1, topk_group = 1)
_FAMILIES = {
    "llama": lambda: transformers.LlamaConfig(**_COMMON),
    "qwen3_moe": lambda: transformers.Qwen3MoeConfig(**_COMMON, **_MOE, num_experts = 4, head_dim = 16),
    "glm4_moe": lambda: transformers.Glm4MoeConfig(**_COMMON, **_DEEPSEEK, head_dim = 16),
    "deepseek_v3": lambda: transformers.DeepseekV3Config(
        **{**_COMMON, "num_key_value_heads": 4}, **_DEEPSEEK, q_lora_rank = 32, kv_lora_rank = 32,
        qk_rope_head_dim = 16, v_head_dim = 16, qk_nope_head_dim = 16),
}


def _pack_nvfp4(weight):
    rows, cols = weight.shape
    groups = weight.view(rows, -1, 16)
    global_scale = (448 * 6 / weight.abs().max()).reshape(1)
    scale = (groups.abs().amax(-1) / 6 * global_scale).clamp(2 ** -6, 448).to(torch.float8_e4m3fn)
    step = (scale.float() / global_scale).unsqueeze(-1)
    codes = ((groups / step).abs().unsqueeze(-1) - _E2M1).abs().argmin(-1)
    decoded = (torch.where(groups < 0, -_E2M1[codes], _E2M1[codes]) * step).view(rows, cols)
    codes = (codes + 8 * (groups < 0)).view(rows, cols).to(torch.uint8)
    return {"weight_packed": codes[:, ::2] | (codes[:, 1::2] << 4), "weight_scale": scale,
            "weight_global_scale": global_scale}, decoded


def _pack_fp8(weight):
    scale = (weight.abs().amax(1, keepdim = True) / 448).to(torch.bfloat16)
    codes = (weight / scale).to(torch.float8_e4m3fn)
    return {"weight": codes, "weight_scale": scale}, codes.float() * scale.float()


_NVFP4 = {"num_bits": 4, "type": "float", "strategy": "tensor_group", "group_size": 16, "symmetric": True}
_FP8 = {"num_bits": 8, "type": "float", "strategy": "channel", "symmetric": True}
_KINDS = {"nvfp4": (_pack_nvfp4, "nvfp4-pack-quantized", _NVFP4), "fp8": (_pack_fp8, "float-quantized", _FP8)}


def _checkpoint(folder, family, kind):
    """As llm-compressor writes it: every projection, each expert included, is quantized on its own."""
    folder, (pack, fmt, weights) = str(folder), _KINDS[kind]
    config = _FAMILIES[family]()
    torch.manual_seed(0)
    transformers.AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(folder)
    path = os.path.join(folder, "model.safetensors")
    decoded, stored = {}, {}
    for key, value in load_file(path).items():
        name, value = key[: -len(".weight")], value.float()
        if not name.endswith(("_proj", "_a_proj_with_mqa")):
            stored[key], decoded[key] = value.to(torch.bfloat16), value
            continue
        state, decoded[key] = pack(value)
        stored.update({f"{name}.{k}": v for k, v in state.items()})
    save_file({k: v.contiguous() for k, v in stored.items()}, path, metadata = {"format": "pt"})
    with open(os.path.join(folder, "config.json")) as f:
        saved = json.load(f)
    if "num_local_experts" in saved:
        saved["num_experts"] = saved["num_local_experts"]  # the name released configs use
    saved["quantization_config"] = {
        "quant_method": "compressed-tensors", "format": fmt, "quantization_status": "compressed",
        "config_groups": {"group_0": {"format": fmt, "targets": ["Linear"], "weights": weights}},
        "ignore": ["lm_head", "re:.*mlp.gate$"],
    }
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump(saved, f)
    return decoded


@pytest.fixture
def load(monkeypatch):
    class _Tokenizer:
        pad_token = eos_token = "</s>"
        pad_token_id = eos_token_id = 2
        padding_side = "right"
        init_kwargs = {}

        def __len__(self):
            return 96

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())

    def _load(folder, **kwargs):
        try:
            return FastCPUModel.from_pretrained(str(folder), max_seq_length = 32, load_in_4bit = False, **kwargs)[0]
        except RuntimeError as error:
            # 5.13 and 5.14 refuse FP8 experts themselves, with the second message.
            refused = re.search("cannot load the experts|conversion of the weights", str(error))
            if not refused or Version(transformers.__version__) >= Version("5.15"):
                raise
            pytest.skip(str(error))

    return _load


@pytest.fixture(params = ["bf16", "float32", "bf16_storage"])
def cpu(request, monkeypatch):
    """Without native bfloat16 a CPU computes in float32; one without AVX-512 also stores frozen Linears in bfloat16."""
    monkeypatch.setenv("UNSLOTH_CPU_BF16", str(int(request.param == "bf16")))
    monkeypatch.setattr(loader, "_fp32_frozen_storage_pays", lambda: request.param == "float32")
    cpu_bf16_supported.cache_clear()
    yield request.param
    cpu_bf16_supported.cache_clear()


def _written(folder):
    out = {}
    for name in os.listdir(folder):
        if name.endswith(".safetensors"):
            out.update(load_file(os.path.join(folder, name)))
    with open(os.path.join(folder, "config.json")) as f:
        return out, json.load(f)


def _assert_same(folder, decoded, dtype):
    written, config = _written(folder)
    assert "quantization_config" not in config and set(written) == set(decoded)
    for key, value in decoded.items():
        # transformers keeps a few router tensors in float32.
        assert written[key].dtype == dtype or "gate" in key.split(".")[-2], key
        torch.testing.assert_close(written[key].float(), value, rtol = 2 ** -6, atol = 0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("kind", list(_KINDS))
@pytest.mark.parametrize("family", list(_FAMILIES))
def test_merged_save_is_the_released_model_in_16_bit(load, tmp_path, family, kind, dtype):
    decoded = _checkpoint(tmp_path / "base", family, kind)
    model, out = load(tmp_path / "base"), tmp_path / "out"
    config, conversions = model.config.to_dict(), getattr(model, "_weight_conversions", None)
    stored = {name: param.dtype for name, param in model.named_parameters()}
    out.mkdir()
    (out / "hf_quant_config.json").write_text("{}")  # left by an earlier FP8 / NVFP4 export
    model.save_pretrained_merged(str(out), None, save_method = "merged_16bit", dtype = dtype)
    _assert_same(str(out), decoded, dtype)
    assert not (out / "hf_quant_config.json").exists()
    assert model.config.to_dict() == config and getattr(model, "_weight_conversions", None) is conversions
    assert {name: param.dtype for name, param in model.named_parameters()} == stored


@pytest.mark.parametrize("frozen_bf16", [False, True])
@pytest.mark.parametrize("kind", list(_KINDS))
@pytest.mark.parametrize("family", list(_FAMILIES))
def test_lora_trains_and_merges(load, tmp_path, monkeypatch, family, kind, frozen_bf16):
    decoded = _checkpoint(tmp_path / "base", family, kind)
    # A CPU without native bfloat16 trains in float32 and keeps the frozen weights in bfloat16.
    monkeypatch.setenv("UNSLOTH_CPU_FROZEN_BF16", str(int(frozen_bf16)))
    model = load(tmp_path / "base", dtype = torch.float32 if frozen_bf16 else torch.bfloat16)
    model = FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["o_proj"])
    try:
        from transformers.trainer_utils import validate_quantization_for_training
    except ImportError:  # transformers 4.x checks this inside Trainer
        assert not getattr(model, "is_quantized", False)
    else:
        validate_quantization_for_training(model)
    ids = torch.arange(1, 17).view(2, 8)
    optimizer = torch.optim.SGD([param for param in model.parameters() if param.requires_grad], lr = 1.0)
    for _ in range(2):
        model(input_ids = ids, labels = ids).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    adapters = {name[: -len(".lora_A.default.weight")]: param for name, param in model.named_parameters() if ".lora_A." in name}
    for name, a in adapters.items():
        b = model.get_parameter(name + ".lora_B.default.weight")
        assert b.abs().max() > 0
        decoded[name.removeprefix("base_model.model.") + ".weight"] += 2 * (b.detach().float() @ a.detach().float())
    model.save_pretrained_merged(str(tmp_path / "out"), None, save_method = "merged_16bit")
    written, config = _written(str(tmp_path / "out"))
    assert adapters and "quantization_config" not in config and set(written) == set(decoded)
    for key, value in decoded.items():
        assert (written[key].float() - value).norm() <= 0.01 * value.norm(), key


@pytest.mark.parametrize("kind", list(_KINDS))
def test_layers_kept_in_float32_are_decoded_too(load, tmp_path, monkeypatch, kind, cpu):
    decoded = _checkpoint(tmp_path / "base", "llama", kind)
    monkeypatch.setattr(transformers.LlamaForCausalLM, "_keep_in_fp32_modules_strict", ["q_proj"], raising = False)
    model = load(tmp_path / "base", dtype = torch.bfloat16)
    params = dict(model.named_parameters())
    kept = params["model.layers.0.self_attn.q_proj.weight"].dtype
    # transformers 4 keeps a quantized layer's codes in FP8 and decodes them to bfloat16, not float32.
    assert Version(transformers.__version__).major < 5 or kept == torch.float32
    assert set(params) == set(decoded) and not hasattr(model.config, "quantization_config")
    for key, value in decoded.items():
        in_bf16 = cpu == "bf16" or cpu == "bf16_storage" and "_proj." in key
        assert params[key].dtype == (kept if ".q_proj." in key else torch.bfloat16 if in_bf16 else torch.float32), key
        torch.testing.assert_close(params[key].detach().float(), value, rtol = 2 ** -6, atol = 0)
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        before = model(input_ids = torch.arange(1, 9)[None]).logits
        peft_model = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"])
        torch.testing.assert_close(peft_model(input_ids = torch.arange(1, 9)[None]).logits, before)


@pytest.mark.parametrize("kind", list(_KINDS))
def test_grouped_layers_still_compute_in_groups(load, tmp_path, monkeypatch, kind, cpu):
    class GroupedLinear(torch.nn.Linear):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.n_groups = 2

        def forward(self, x):
            weight = self.weight.view(self.n_groups, -1, self.in_features)
            return torch.einsum("...gi,goi->...go", x.unflatten(-1, (self.n_groups, -1)), weight).flatten(-2)

    init = transformers.models.llama.modeling_llama.LlamaMLP.__init__

    def grouped(self, config):
        init(self, config)
        self.up_proj = GroupedLinear(config.hidden_size // 2, config.intermediate_size, bias = False)

    monkeypatch.setattr(transformers.models.llama.modeling_llama.LlamaMLP, "__init__", grouped)
    decoded = _checkpoint(tmp_path / "base", "llama", kind)
    model = load(tmp_path / "base", dtype = torch.float32)
    layer = model.model.layers[0].mlp.up_proj
    assert type(layer) is GroupedLinear and layer.n_groups == 2
    weight = layer.weight.detach()
    torch.testing.assert_close(
        weight, decoded["model.layers.0.mlp.up_proj.weight"], rtol = 0 if cpu == "bf16" else 2 ** -8, atol = 0)
    x = torch.randn(3, 64)
    want = torch.einsum("bgi,goi->bgo", x.view(3, 2, 32), weight.view(2, 32, 32))
    torch.testing.assert_close(layer(x), want.flatten(-2))


@pytest.mark.parametrize("kind", list(_KINDS))
def test_full_finetuning_loads_plain_weights(load, tmp_path, kind):
    decoded = _checkpoint(tmp_path / "base", "llama", kind)
    params = dict(load(tmp_path / "base", full_finetuning = True).named_parameters())
    assert set(params) == set(decoded)
    for key, value in decoded.items():
        assert params[key].requires_grad and params[key].dtype in (torch.float32, torch.bfloat16), key
        torch.testing.assert_close(params[key].detach().float(), value, rtol = 2 ** -6, atol = 0)


@pytest.mark.parametrize("kind", list(_KINDS))
def test_the_load_says_that_it_unpacked_the_weights(load, tmp_path, capsys, kind):
    _checkpoint(tmp_path / "base", "llama", kind)
    model = load(tmp_path / "base")
    size = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 ** 3
    text = " ".join(capsys.readouterr().out.split())
    assert f"weights were unpacked and now take {size:.2f} GB of RAM" in text
    model.save_pretrained(tmp_path / "plain")
    load(tmp_path / "plain")
    assert "unpacked" not in capsys.readouterr().out


def test_an_int8_model_stays_quantized(load, tmp_path, capsys):
    folder = tmp_path / "base"
    _checkpoint(folder, "llama", "fp8")
    path, config = folder / "model.safetensors", json.loads((folder / "config.json").read_text())
    save_file({k: v.to(torch.int8) if v.dtype == torch.float8_e4m3fn else v for k, v in load_file(path).items()},
              path, metadata = {"format": "pt"})
    config["quantization_config"]["format"] = "int-quantized"
    config["quantization_config"]["config_groups"]["group_0"].update(
        format = "int-quantized", weights = {"num_bits": 8, "type": "int", "strategy": "channel", "symmetric": True})
    (folder / "config.json").write_text(json.dumps(config))
    model = load(folder)
    assert model.config.quantization_config is not None and model.model.layers[0].mlp.up_proj.weight.dtype == torch.int8
    assert "unpacked" not in capsys.readouterr().out


@pytest.mark.parametrize("kind", list(_KINDS))
def test_experts_that_were_not_decoded_stop_the_load(load, tmp_path, kind):
    from unsloth_zoo.cpu.loader import _check_experts_were_decoded

    _checkpoint(tmp_path / "base", "qwen3_moe", kind)
    quant = json.loads((tmp_path / "base" / "config.json").read_text())["quantization_config"]
    model = load(tmp_path / "base")

    class _Merge:  # a converter that only merges, as transformers 5.0 to 5.12 use
        operations = []
        _original_source_patterns = ["mlp.experts.*.down_proj.weight"]
        _original_target_patterns = ["mlp.experts.down_proj"]

    if not any(name.endswith("mlp.experts.down_proj") for name, _ in model.named_parameters()):
        pytest.skip("this transformers keeps each expert as its own layers")
    model._weight_conversions = [_Merge()]
    with pytest.raises(RuntimeError, match = "cannot load the experts"):
        _check_experts_were_decoded(model, quant)
    _check_experts_were_decoded(model, {**quant, "ignore": ["re:.*mlp.experts.*"]})


def test_nvfp4_experts_without_their_global_scale_stop_the_load():
    from unsloth_zoo.temporary_patches.nvfp4_expert_global_scale import _global_scales

    key = "mlp.experts.*.down_proj.weight_packed"
    experts = {key: [torch.zeros(4, 16, dtype = torch.uint8)] * 2,
               key.replace("packed", "scale"): [torch.ones(4, 2, dtype = torch.float8_e4m3fn)] * 2}
    with pytest.raises(RuntimeError, match = "weight_global_scale"):
        _global_scales(experts, key)
    experts[key.replace("packed", "global_scale")] = [torch.tensor([2.0]), torch.tensor([3.0])]
    assert [float(scale) for scale in _global_scales(experts, key)] == [2.0, 3.0]
    experts[key] = [torch.zeros(4, 4, dtype = torch.int32)] * 2
    assert _global_scales(experts, key) is None  # an int4 pack has no global scale


def test_a_packed_embedding_is_decoded():
    """The int8 `embed_tokens_per_layer` of the Gemma 4 E2B / E4B NVFP4 releases: its class scales the embeddings."""
    from compressed_tensors.compressors import compress_module
    from compressed_tensors.quantization import QuantizationConfig, apply_quantization_config
    from unsloth_zoo.cpu.loader import _dequantize_compressed_linears

    class Scaled(torch.nn.Embedding):
        def forward(self, ids):
            return super().forward(ids) * 4

    torch.manual_seed(0)
    model = torch.nn.Module()
    model.table = Scaled(8, 16)
    model.proj = torch.nn.Linear(16, 16, bias = False)
    dense = {"table": model.table.weight.detach().clone(), "proj": model.proj.weight.detach().clone()}
    quant = {"config_groups": {
        "table": {"targets": ["re:table$"], "format": "pack-quantized",
                  "weights": {"num_bits": 8, "type": "int", "strategy": "channel", "symmetric": True}},
        "proj": {"targets": ["re:proj$"], "format": "float-quantized", "weights": _FP8},
    }, "format": "mixed-precision", "quantization_status": "compressed", "quant_method": "compressed-tensors"}
    apply_quantization_config(model, QuantizationConfig.model_validate(quant))
    for name, top in (("table", 127.5), ("proj", 448)):
        module = getattr(model, name)
        module.weight_scale.data.copy_(dense[name].abs().amax(1, keepdim = True) / top)
        compress_module(module)
    assert "weight" not in model.table._parameters
    model.config = type("Config", (), {"quantization_config": quant, "dtype": torch.float32, "torch_dtype": torch.float32})()
    assert _dequantize_compressed_linears(model)
    assert type(model.table) is Scaled and list(model.table._parameters) == ["weight"]
    for name, want in dense.items():
        got = getattr(model, name).weight.float()
        assert (got - want).norm() <= 0.05 * want.norm(), name
    ids = torch.arange(8)
    assert torch.equal(model.table(ids), 4 * model.table.weight[ids])
