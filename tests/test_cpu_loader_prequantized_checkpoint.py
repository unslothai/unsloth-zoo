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

"""FP8 and compressed-tensors checkpoints keep their own config, not a BitsAndBytesConfig; the
decision reads the config the load uses: config=, subfolder, composite LM."""

import json
import os

import pytest
import torch
import types

FP8 = {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"}
NVFP4 = {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"}

# A tiny, local Qwen3 config: no hub access needed.
_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "vocab_size": 128, "hidden_size": 16,
    "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
    "head_dim": 8, "max_position_embeddings": 64,
}


class _Captured(Exception):
    pass


def _write(path, quantization_config = None, **extra):
    config = dict(_CONFIG, **extra)
    if quantization_config is not None:
        config["quantization_config"] = quantization_config
    os.makedirs(path, exist_ok = True)
    with open(os.path.join(path, "config.json"), "w", encoding = "utf-8") as f:
        json.dump(config, f)
    return str(path)


def _load_kwargs(monkeypatch, path, bnb_cpu = True, **load):
    import transformers
    from unsloth_zoo.cpu import loader

    seen = {}
    printed = []

    def capture(name, *args, **kwargs):
        # Keyword names and the quantization config type only: the loader also forwards the hub token.
        seen.update({k: type(v).__name__ for k, v in kwargs.items()})
        raise _Captured

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", capture)
    # The decision is under test, not the host's bitsandbytes CPU backend.
    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: bnb_cpu)
    # The quantization decision is under test, not whether this host's RAM fits the 16-bit weights.
    monkeypatch.setattr(loader, "available_ram", lambda: 0)
    monkeypatch.setattr(loader, "_print", printed.append)
    with pytest.raises(_Captured):
        loader.FastCPUModel.from_pretrained(path, load_in_4bit = True, **load)
    return seen, printed


@pytest.mark.parametrize("quant", [FP8, NVFP4])
def test_a_checkpoint_quantized_another_way_gets_no_bitsandbytes_config(tmp_path, monkeypatch, quant):
    seen, printed = _load_kwargs(monkeypatch, _write(tmp_path, quant))
    assert "quantization_config" not in seen
    assert any(quant["quant_method"] in line for line in printed), printed


def test_a_plain_checkpoint_still_loads_in_4bit(tmp_path, monkeypatch):
    seen, _ = _load_kwargs(monkeypatch, _write(tmp_path))
    assert seen.get("quantization_config") == "BitsAndBytesConfig"


def test_the_subfolder_the_load_reads_decides(tmp_path, monkeypatch):
    root = _write(tmp_path / "a", FP8)
    _write(tmp_path / "a" / "child")
    seen, _ = _load_kwargs(monkeypatch, root, subfolder = "child")
    assert seen.get("quantization_config") == "BitsAndBytesConfig"
    root = _write(tmp_path / "b")
    _write(tmp_path / "b" / "child", FP8)
    seen, _ = _load_kwargs(monkeypatch, root, subfolder = "child")
    assert "quantization_config" not in seen


def test_an_explicit_config_decides(tmp_path, monkeypatch):
    from transformers import AutoConfig

    path = _write(tmp_path / "fp8", FP8)
    plain = AutoConfig.from_pretrained(_write(tmp_path / "plain"))
    seen, _ = _load_kwargs(monkeypatch, path, config = plain)
    assert seen.get("quantization_config") == "BitsAndBytesConfig"


def test_the_hardware_fallback_names_the_checkpoints_own_quantization(tmp_path, monkeypatch):
    _, printed = _load_kwargs(monkeypatch, _write(tmp_path, FP8), bnb_cpu = False)
    assert any("fp8" in line for line in printed) and not any("does not work on this CPU" in line for line in printed)


@pytest.mark.parametrize("key", ["text_config", "language_config", "llm_config", "decoder", "generator"])
def test_quant_method_is_read_from_language_model_sub_configs(key):
    from unsloth_zoo.cpu.loader import _quant_method_of

    assert _quant_method_of({key: {"quantization_config": {"quant_method": "FP8"}}}) == "fp8"
    assert _quant_method_of({key: None}) is None
    assert _quant_method_of([]) is None


class Fp8Dequantize:  # named like transformers.integrations.finegrained_fp8.Fp8Dequantize
    pass


class _Rename:
    pass


def _with_conversions(*operations):
    import types

    return types.SimpleNamespace(_weight_conversions = [types.SimpleNamespace(operations = list(operations))])


def _block_unsloth_models(monkeypatch):
    # Records the attempt: a loader that swallows the ImportError would otherwise pass silently.
    import sys

    attempted = []

    class _Blocked:
        def find_spec(self, name, path = None, target = None):
            if name == "unsloth.models" or name.startswith("unsloth.models."):
                attempted.append(name)
                raise ImportError(name)
            return None

    for name in [m for m in sys.modules if m == "unsloth.models" or m.startswith("unsloth.models.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_Blocked(), *sys.meta_path])
    return attempted


def test_reverse_fp8_conversions_are_dropped_without_the_gpu_model_stack(monkeypatch):
    from unsloth_zoo.cpu import loader

    attempted = _block_unsloth_models(monkeypatch)
    rename = _Rename()
    model = _with_conversions(Fp8Dequantize())
    model._weight_conversions.append(_with_conversions(rename)._weight_conversions[0])
    assert loader._drop_reverse_fp8_conversions(model) == 1
    assert [c.operations for c in model._weight_conversions] == [[rename]]
    assert model._unsloth_fp8_dequantized is True
    assert attempted == []


@pytest.mark.parametrize(
    "model",
    [object(), _with_conversions(), _with_conversions(_Rename())],
    ids = ["no-conversions", "empty", "non-fp8"],
)
def test_a_model_without_fp8_dequantize_never_imports_the_gpu_model_stack(monkeypatch, model):
    from unsloth_zoo.cpu import loader

    attempted = _block_unsloth_models(monkeypatch)
    assert loader._drop_reverse_fp8_conversions(model) == 0
    assert attempted == []


@pytest.mark.parametrize("quant", [None, FP8], ids = ["dense", "deepseek-fp8"])
def test_a_model_without_compressed_tensors_never_imports_the_gpu_patches(monkeypatch, quant):
    """saving_utils imports unsloth_zoo.temporary_patches, the GPU patch modules."""
    import sys

    from unsloth_zoo.cpu import loader

    monkeypatch.setitem(sys.modules, "unsloth_zoo.saving_utils", None)  # importing it now raises
    model = torch.nn.Linear(2, 2)
    model.config = types.SimpleNamespace(quantization_config = quant)
    assert loader._dequantize_compressed_linears(model) is False


def test_a_plain_lm_head_never_imports_the_gpu_patches(monkeypatch):
    """Every CPU generate asks whether the head is packed; fused_losses imports unsloth_zoo.temporary_patches."""
    import builtins

    from unsloth_zoo.cpu import ops

    asked, real_import = [], builtins.__import__

    def tracking_import(name, *args, **kwargs):
        if name.startswith("unsloth_zoo.fused_losses"):
            asked.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", tracking_import)
    assert ops._packed_head(torch.nn.Linear(2, 2)) is None
    assert asked == []


def test_a_plain_checkpoint_loads_16bit_when_the_weights_fit_in_ram(tmp_path, monkeypatch):
    """4-bit only costs CPU time when the 16-bit weights fit: load those (UNSLOTH_CPU_LOAD_IN_4BIT=1 keeps 4-bit)."""
    from unsloth_zoo.cpu import loader
    path = _write(tmp_path)
    monkeypatch.setattr(loader, "available_ram", lambda: 1 << 40)
    import transformers
    seen, printed = {}, []

    def capture(name, *args, **kwargs):
        seen.update({k: type(v).__name__ for k, v in kwargs.items()})
        raise _Captured

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", capture)
    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: True)
    monkeypatch.setattr(loader, "_print", printed.append)
    with pytest.raises(_Captured):
        loader.FastCPUModel.from_pretrained(path, load_in_4bit = True)
    assert "quantization_config" not in seen
    lines = [line for line in printed if "16-bit weights" in line]
    assert len(lines) == 1 and "load_in_4bit = True" in lines[0] and "UNSLOTH_CPU_LOAD_IN_4BIT=1" in lines[0], printed
    seen.clear()
    monkeypatch.setenv("UNSLOTH_CPU_LOAD_IN_4BIT", "1")
    with pytest.raises(_Captured):
        loader.FastCPUModel.from_pretrained(path, load_in_4bit = True)
    assert seen.get("quantization_config") == "BitsAndBytesConfig"


def test_dense_parameter_count_matches_a_built_model():
    import transformers
    from unsloth_zoo.cpu.loader import _dense_parameter_count
    config = transformers.LlamaConfig(hidden_size = 64, intermediate_size = 160, num_hidden_layers = 3,
                                      num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 300,
                                      tie_word_embeddings = False)
    model = transformers.LlamaForCausalLM(config)
    norms = sum(p.numel() for n, p in model.named_parameters() if "norm" in n)
    assert _dense_parameter_count(config) == sum(p.numel() for p in model.parameters()) - norms
    moe = transformers.MixtralConfig(num_local_experts = 4)
    assert _dense_parameter_count(moe) is None


def test_a_caller_quantization_config_is_never_swapped_for_16bit(tmp_path, monkeypatch):
    import transformers
    from unsloth_zoo.cpu import loader
    path = _write(tmp_path)
    monkeypatch.setattr(loader, "available_ram", lambda: 1 << 40)
    seen, printed = {}, []

    def capture(name, *args, **kwargs):
        seen.update({k: type(v).__name__ for k, v in kwargs.items()})
        raise _Captured

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", capture)
    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: True)
    monkeypatch.setattr(loader, "_print", printed.append)
    with pytest.raises(_Captured):
        loader.FastCPUModel.from_pretrained(path, load_in_4bit = True,
                                            quantization_config = transformers.BitsAndBytesConfig(load_in_4bit = True))
    assert seen.get("quantization_config") == "BitsAndBytesConfig"
    assert not any("16-bit weights" in line for line in printed), printed


def _no_bnb(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name == "bitsandbytes" else real(name, *a, **k))


def test_missing_bitsandbytes_is_named_with_the_fix(tmp_path, monkeypatch):
    from unsloth_zoo.cpu import loader

    _no_bnb(monkeypatch)
    monkeypatch.setattr(loader, "_fallback_weight_bytes", lambda *a, **k: (1 << 20, 1 << 34))
    seen, printed = _load_kwargs(monkeypatch, _write(tmp_path), bnb_cpu = False)
    assert "quantization_config" not in seen
    line = next(line for line in printed if "load_in_4bit" in line)
    assert "not installed" in line and "pip install bitsandbytes" in line and "16-bit" in line, printed


def test_broken_bitsandbytes_keeps_the_cpu_message(tmp_path, monkeypatch):
    from unsloth_zoo.cpu import loader

    monkeypatch.setattr(loader, "_fallback_weight_bytes", lambda *a, **k: (1 << 20, 1 << 34))
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: object() if name == "bitsandbytes" else real(name, *a, **k))
    _, printed = _load_kwargs(monkeypatch, _write(tmp_path), bnb_cpu = False)
    assert any("does not work on this CPU" in line for line in printed), printed


def test_no_4bit_and_16bit_too_big_for_ram_refuses(tmp_path, monkeypatch):
    import transformers
    from unsloth_zoo.cpu import loader

    _no_bnb(monkeypatch)
    monkeypatch.setattr(loader, "_fallback_weight_bytes", lambda *a, **k: (8 << 30, 4 << 30))
    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: False)
    monkeypatch.setattr(loader, "_print", lambda *a: None)
    with pytest.raises(RuntimeError, match = "not installed.*do not fit in the free RAM.*load_in_4bit = False"):
        loader.FastCPUModel.from_pretrained(_write(tmp_path), load_in_4bit = True)

    def capture(name, *args, **kwargs):
        raise _Captured

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", capture)
    with pytest.raises(_Captured):
        loader.FastCPUModel.from_pretrained(_write(tmp_path), load_in_4bit = False)


def test_16bit_weight_bytes_reads_the_config(tmp_path, monkeypatch):
    import torch
    from unsloth_zoo.cpu import loader

    monkeypatch.setattr(loader, "available_ram", lambda: 123)
    size, available = loader._16bit_weight_bytes(_write(tmp_path), torch.bfloat16, None, None, False)
    assert available == 123 and size == 2 * loader._dense_parameter_count(
        __import__("transformers").AutoConfig.from_pretrained(str(tmp_path)))


@pytest.mark.parametrize("frozen_env, loads", [("", True), ("0", False)])
def test_no_bf16_cpu_sizes_frozen_storage_as_it_loads(tmp_path, monkeypatch, frozen_env, loads):
    import torch
    from unsloth_zoo.cpu import loader

    path = _write(tmp_path, torch_dtype = "bfloat16", intermediate_size = 256)
    mixed, _ = loader._fallback_weight_bytes(path, torch.bfloat16, True, None, None, False)
    full, _ = loader._fallback_weight_bytes(path, torch.float32, False, None, None, False)
    assert mixed < full
    loader = _refusal_setup(monkeypatch, mixed)
    monkeypatch.setenv("UNSLOTH_CPU_FROZEN_BF16", frozen_env)
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: False)
    with pytest.raises(_Captured if loads else RuntimeError, match = None if loads else "float32 weights"):
        loader.FastCPUModel.from_pretrained(path, load_in_4bit = True)
    if loads:
        loader.available_ram = lambda: mixed - 1
        with pytest.raises(RuntimeError, match = "bfloat16 / float32 weights"):
            loader.FastCPUModel.from_pretrained(path, load_in_4bit = True)


def _refusal_setup(monkeypatch, available):
    import transformers
    from unsloth_zoo.cpu import loader

    _no_bnb(monkeypatch)
    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: False)
    monkeypatch.setattr(loader, "available_ram", lambda: available)
    monkeypatch.setattr(loader, "_print", lambda *a: None)

    def capture(name, *args, **kwargs):
        raise _Captured

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", capture)
    return loader


def test_refusal_counts_a_non_gated_mlp_exactly(tmp_path, monkeypatch):
    # OPT has two MLP projections, not the dense formula's three: count the built model instead.
    import torch
    import transformers

    path = str(tmp_path)
    os.makedirs(path, exist_ok = True)
    transformers.OPTConfig(vocab_size = 128, hidden_size = 64, ffn_dim = 256, num_hidden_layers = 4,
                           num_attention_heads = 4, word_embed_proj_dim = 64, max_position_embeddings = 64,
                           torch_dtype = "float32").save_pretrained(path)
    from unsloth_zoo.cpu import loader

    config = transformers.AutoConfig.from_pretrained(path)
    real = sum(p.numel() for p in transformers.AutoModelForCausalLM.from_config(config).parameters())
    assert loader._fallback_weight_bytes(path, torch.float32, False, None, None, False)[0] == 4 * real
    assert loader._dense_parameter_count(config) > 1.2 * real
    loader = _refusal_setup(monkeypatch, 4 * real + 16)
    with pytest.raises(_Captured):
        loader.FastCPUModel.from_pretrained(path, load_in_4bit = True, dtype = torch.float32)


def test_auto_dtype_sizes_the_checkpoints_float32(tmp_path, monkeypatch):
    import transformers

    path = _write(tmp_path, torch_dtype = "float32")
    real = sum(p.numel() for p in transformers.AutoModelForCausalLM.from_config(
        transformers.AutoConfig.from_pretrained(path)).parameters())
    loader = _refusal_setup(monkeypatch, 3 * real)
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: True)
    with pytest.raises(RuntimeError, match = "float32 weights"):
        loader.FastCPUModel.from_pretrained(path, load_in_4bit = True, dtype = "auto")


def test_refusal_sizes_the_loads_config_overrides(tmp_path, monkeypatch):
    import torch
    from unsloth_zoo.cpu import loader

    path = _write(tmp_path, torch_dtype = "float32", num_hidden_layers = 4)
    one, _ = loader._fallback_weight_bytes(path, torch.float32, False, None, None, False, num_hidden_layers = 1)
    four, _ = loader._fallback_weight_bytes(path, torch.float32, False, None, None, False)
    assert one < four
    loader = _refusal_setup(monkeypatch, one)
    with pytest.raises(_Captured):
        loader.FastCPUModel.from_pretrained(path, load_in_4bit = True, dtype = torch.float32, num_hidden_layers = 1)
    with pytest.raises(RuntimeError, match = "do not fit"):
        loader.FastCPUModel.from_pretrained(path, load_in_4bit = True, dtype = torch.float32)


def test_a_caller_quantization_config_is_never_refused_on_unquantized_size(tmp_path, monkeypatch):
    import torch
    import transformers

    loader = _refusal_setup(monkeypatch, 1)
    with pytest.raises(_Captured):
        loader.FastCPUModel.from_pretrained(_write(tmp_path, torch_dtype = "float32"), dtype = torch.float32,
                                            quantization_config = transformers.BitsAndBytesConfig(load_in_4bit = True))


def test_auto_dtype_reads_an_explicit_configs_dtype(tmp_path, monkeypatch):
    import torch
    import transformers

    path = _write(tmp_path, torch_dtype = "float32")
    config = transformers.AutoConfig.from_pretrained(path)
    config.torch_dtype = torch.bfloat16
    real = sum(p.numel() for p in transformers.AutoModelForCausalLM.from_config(config).parameters())
    loader = _refusal_setup(monkeypatch, 3 * real)
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: True)
    with pytest.raises(_Captured):
        loader.FastCPUModel.from_pretrained(path, load_in_4bit = True, dtype = "auto", config = config)


def test_auto_dtype_without_a_config_dtype_never_refuses(tmp_path, monkeypatch):
    # No dtype in the config: transformers reads the weights' dtype, which the config cannot tell.
    loader = _refusal_setup(monkeypatch, 1)
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: False)
    with pytest.raises(_Captured):
        loader.FastCPUModel.from_pretrained(_write(tmp_path), load_in_4bit = True, dtype = "auto")


def _captured_quantization(monkeypatch, path, **load):
    import transformers
    from unsloth_zoo.cpu import loader

    seen, printed = {}, []

    def capture(name, *args, **kwargs):
        seen["quantization_config"] = kwargs.get("quantization_config")
        raise _Captured

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", capture)
    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: True)
    monkeypatch.setattr(loader, "available_ram", lambda: 1 << 40)
    monkeypatch.setattr(loader, "_print", printed.append)
    with pytest.raises(_Captured):
        loader.FastCPUModel.from_pretrained(path, **load)
    return seen["quantization_config"], printed


@pytest.mark.parametrize("load_in_4bit", [True, False])
@pytest.mark.parametrize("as_dict", [False, True])
def test_a_caller_fp4_config_reaches_the_weights(tmp_path, monkeypatch, load_in_4bit, as_dict):
    """A caller's BitsAndBytesConfig(bnb_4bit_quant_type = "fp4") was dropped: NF4 loaded with load_in_4bit = True,
    16-bit weights (no message) with load_in_4bit = False."""
    import transformers

    config = transformers.BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "fp4",
                                             bnb_4bit_use_double_quant = False, llm_int8_skip_modules = ["lm_head"])
    passed, printed = _captured_quantization(monkeypatch, _write(tmp_path), load_in_4bit = load_in_4bit,
                                             quantization_config = config.to_dict() if as_dict else config)
    assert type(passed).__name__ == "BitsAndBytesConfig", printed
    assert passed.load_in_4bit and passed.bnb_4bit_quant_type == "fp4"
    assert passed.bnb_4bit_use_double_quant is False and passed.llm_int8_skip_modules == ["lm_head"]


def test_the_default_4bit_config_is_still_nf4(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_LOAD_IN_4BIT", "1")  # not the "16-bit fits in RAM" choice
    passed, _ = _captured_quantization(monkeypatch, _write(tmp_path), load_in_4bit = True)
    assert passed.bnb_4bit_quant_type == "nf4" and passed.bnb_4bit_use_double_quant is True


@pytest.mark.parametrize("load_in_4bit", [True, False])
def test_a_caller_8bit_config_says_it_loads_16bit(tmp_path, monkeypatch, load_in_4bit):
    import transformers

    monkeypatch.setenv("UNSLOTH_CPU_LOAD_IN_4BIT", "1")
    passed, printed = _captured_quantization(monkeypatch, _write(tmp_path), load_in_4bit = load_in_4bit,
                                             quantization_config = transformers.BitsAndBytesConfig(load_in_8bit = True))
    assert passed is None
    assert any("8-bit loading is not supported on CPU" in line for line in printed), printed


def test_full_finetuning_never_quantizes_a_caller_config(tmp_path, monkeypatch):
    import transformers

    passed, _ = _captured_quantization(
        monkeypatch, _write(tmp_path), load_in_4bit = False, full_finetuning = True,
        quantization_config = transformers.BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "fp4"))
    assert passed is None


def test_the_load_mode_that_ran_is_recorded_on_the_model(tmp_path, monkeypatch):
    """load_in_4bit = True can end up 16-bit on CPU; the model says which mode ran and why."""
    import torch
    import transformers
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.runtime import cpu_bnb_4bit_supported
    if not cpu_bnb_4bit_supported():
        pytest.skip("bitsandbytes 4-bit does not run on this CPU")
    config = transformers.Qwen3Config(**dict(
        _CONFIG, vocab_size = 256, hidden_size = 128, intermediate_size = 256, head_dim = 64,
        tie_word_embeddings = False,
    ))
    torch.manual_seed(0)
    transformers.Qwen3ForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    monkeypatch.setattr(loader, "available_ram", lambda: 1 << 40)
    printed = []
    monkeypatch.setattr(loader, "_print", printed.append)
    # The load mode is under test, not the tokenizer.
    tokenizer = type("Tokenizer", (), {"pad_token": "<pad>", "eos_token": "<pad>", "pad_token_id": 0})()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)

    model, _ = loader.FastCPUModel.from_pretrained(str(tmp_path), load_in_4bit = True, dtype = torch.bfloat16)
    assert model._unsloth_cpu_load_mode == "16bit" and model._unsloth_cpu_load_in_4bit_requested
    assert model._unsloth_cpu_4bit_skipped == "fits_in_ram"
    assert any("16bit because: fits_in_ram" in line for line in printed), printed

    monkeypatch.setenv("UNSLOTH_CPU_LOAD_IN_4BIT", "1")
    model, _ = loader.FastCPUModel.from_pretrained(str(tmp_path), load_in_4bit = True, dtype = torch.bfloat16)
    import bitsandbytes as bnb
    assert any(isinstance(m, bnb.nn.Linear4bit) for m in model.modules())
    assert model._unsloth_cpu_load_mode == "4bit" and model._unsloth_cpu_4bit_skipped is None

    model, _ = loader.FastCPUModel.from_pretrained(str(tmp_path), load_in_4bit = False, dtype = torch.bfloat16)
    assert model._unsloth_cpu_load_mode == "16bit" and not model._unsloth_cpu_load_in_4bit_requested
    assert model._unsloth_cpu_4bit_skipped is None


@pytest.mark.parametrize("quant_method, packed_dtype, expected", [
    ("gguf", torch.uint8, "gguf"),                  # GgufConfig() keeps the blocks packed
    ("fp8", torch.float8_e4m3fn, "fp8"),
    ("fp8", None, "16bit"),                         # quantizer left attached over dequantized weights
    (None, torch.uint8, "16bit"),
])
def test_a_kept_quantizer_with_packed_weights_is_not_recorded_as_16bit(quant_method, packed_dtype, expected):
    from unsloth_zoo.cpu.loader import _cpu_load_mode
    model = torch.nn.Linear(4, 4)
    model.register_buffer("mask", torch.ones(2, dtype = torch.bool))
    if packed_dtype is not None:
        model.register_buffer("blocks", torch.zeros(8, dtype = torch.uint8).view(packed_dtype))
    if quant_method is not None:
        model.hf_quantizer = types.SimpleNamespace(quantization_config = types.SimpleNamespace(quant_method = quant_method))
    assert _cpu_load_mode(model) == expected
    model.is_loaded_in_4bit = True
    assert _cpu_load_mode(model) == "4bit"


@pytest.mark.parametrize("launcher", [{"LOCAL_WORLD_SIZE": "2"}, {"WORLD_SIZE": "2"}])
def test_several_training_processes_keep_4bit_whatever_their_free_ram(tmp_path, monkeypatch, launcher):
    from unsloth_zoo.cpu import loader
    path = _write(tmp_path)
    for name in ("LOCAL_WORLD_SIZE", "WORLD_SIZE", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE",
                 "MPI_LOCALNRANKS", "OMPI_COMM_WORLD_LOCAL_SIZE", "MV2_COMM_WORLD_LOCAL_SIZE", "UNSLOTH_CPU_LOAD_IN_4BIT"):
        monkeypatch.delenv(name, raising = False)
    import transformers
    seen, printed = {}, []

    def capture(name, *args, **kwargs):
        seen.update({k: type(v).__name__ for k, v in kwargs.items()})
        raise _Captured

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", capture)
    monkeypatch.setattr(loader, "cpu_bnb_4bit_supported", lambda: True)
    monkeypatch.setattr(loader, "_print", printed.append)
    picked = []
    for ram in (1 << 40, 1 << 10):
        monkeypatch.setattr(loader, "available_ram", lambda ram = ram: ram)
        for key, value in launcher.items():
            monkeypatch.setenv(key, value)
        seen.clear()
        with pytest.raises(_Captured):
            loader.FastCPUModel.from_pretrained(path, load_in_4bit = True)
        picked.append(seen.get("quantization_config"))
    assert picked == ["BitsAndBytesConfig", "BitsAndBytesConfig"], picked
    assert any("several training processes" in line for line in printed), printed
    assert not any("loading 16-bit weights instead" in line for line in printed), printed
