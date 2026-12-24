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

import glob
import json
import os

import pytest
import torch

_RANK_VARS = ("LOCAL_WORLD_SIZE", "MPI_LOCALNRANKS", "OMPI_COMM_WORLD_LOCAL_SIZE", "MV2_COMM_WORLD_LOCAL_SIZE",
              "WORLD_SIZE", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE")
_EMBEDDING = "model.embed_tokens.weight"
_PATHS = ["lora-streamed", "lora-copied", "full-streamed", "full-copied"]


def _write_checkpoint(path, dtype, sentinel):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size = 128, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 16, max_position_embeddings = 64, tie_word_embeddings = True,
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config).to(dtype)
    with torch.no_grad():
        model.get_input_embeddings().weight[0, 0] = sentinel
    model.save_pretrained(path)
    vocab = {"<unk>": 0, "<eos>": 1, **{f"t{i}": i for i in range(2, 128)}}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token = "<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object = tokenizer, unk_token = "<unk>", eos_token = "<eos>").save_pretrained(path)
    return str(path)


@pytest.fixture(autouse = True)
def _single_process_plenty_of_ram(monkeypatch):
    from unsloth_zoo.cpu import loader
    for name in _RANK_VARS:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(loader, "available_ram", lambda: 1024 ** 4)


def _host(monkeypatch, native_bf16):
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: native_bf16)


def _train_and_save(src, out, path, **load_kwargs):
    from safetensors.torch import load_file
    from unsloth_zoo.cpu.loader import FastCPUModel
    model, tokenizer = FastCPUModel.from_pretrained(src, load_in_4bit = False, local_files_only = True,
                                                    full_finetuning = path.startswith("full"), **load_kwargs)
    assert model.dtype == torch.float32
    if path.startswith("lora"):
        model = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"],
                                            use_gradient_checkpointing = False)
    # safe_serialization = False skips the streamed save, so the merge goes through the full merged copy.
    extra = {"safe_serialization": False} if path.endswith("copied") else {}
    model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit", **extra)
    with open(os.path.join(out, "config.json")) as f:
        config = json.load(f)
    tensors = {}
    for file in glob.glob(os.path.join(out, "*.safetensors")):
        tensors.update(load_file(file))
    for file in glob.glob(os.path.join(out, "*.bin")):
        tensors.update(torch.load(file, weights_only = True))
    assert tensors
    return config.get("dtype") or config.get("torch_dtype"), tensors


@pytest.mark.parametrize("path", _PATHS)
def test_bfloat16_checkpoint_saves_bfloat16_without_native_bfloat16(tmp_path, monkeypatch, path):
    _host(monkeypatch, False)
    src = _write_checkpoint(tmp_path / "src", torch.bfloat16, sentinel = 70000.0)
    dtype, tensors = _train_and_save(src, tmp_path / "out", path)
    assert dtype == "bfloat16"
    assert {t.dtype for t in tensors.values()} == {torch.bfloat16}
    # Past float16's 65504: bfloat16 holds it as 70144, float16 as inf.
    assert tensors[_EMBEDDING][0, 0].item() == 70144.0


@pytest.mark.parametrize("path", _PATHS)
def test_float16_checkpoint_saves_float16_with_native_bfloat16(tmp_path, monkeypatch, path):
    _host(monkeypatch, True)
    src = _write_checkpoint(tmp_path / "src", torch.float16, sentinel = 1 + 2 ** -10)
    # LoRA on a native-bf16 CPU loads bfloat16 unless float32 is asked for.
    extra = {} if path.startswith("full") else {"dtype": torch.float32}
    dtype, tensors = _train_and_save(src, tmp_path / "out", path, **extra)
    assert dtype == "float16"
    assert {t.dtype for t in tensors.values()} == {torch.float16}
    # float16 keeps 1 + 2**-10, bfloat16 rounds it to 1.0.
    assert tensors[_EMBEDDING][0, 0].item() == 1 + 2 ** -10


@pytest.mark.parametrize("native_bf16, expected", [(False, torch.float16), (True, torch.bfloat16)])
@pytest.mark.parametrize("path", _PATHS)
def test_float32_checkpoint_takes_the_host_16bit_dtype(tmp_path, monkeypatch, path, native_bf16, expected):
    _host(monkeypatch, native_bf16)
    src = _write_checkpoint(tmp_path / "src", torch.float32, sentinel = 1.0)
    dtype, tensors = _train_and_save(src, tmp_path / "out", path, dtype = torch.float32)
    assert dtype == str(expected).split(".")[1]
    assert {t.dtype for t in tensors.values()} == {expected}


def test_checkpoint_dtype_probe_runs_no_config_code(tmp_path, monkeypatch):
    import transformers
    from unsloth_zoo.cpu.loader import _stored_checkpoint_dtype
    src = _write_checkpoint(tmp_path / "src", torch.bfloat16, sentinel = 1.0)

    def refuse(*args, **kwargs):
        raise AssertionError("AutoConfig would run remote config code")
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", refuse)
    assert _stored_checkpoint_dtype(src, local_files_only = True) == torch.bfloat16


@pytest.mark.parametrize("kind", ["buffer", "parameter"])
def test_copied_16bit_save_keeps_the_router_bias_in_float32(kind):
    from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
    from unsloth_zoo.cpu import loader
    model = DeepseekV3ForCausalLM(DeepseekV3Config(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, moe_intermediate_size = 16, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 2, n_routed_experts = 4, num_experts_per_tok = 2, n_group = 1,
        topk_group = 1, first_k_dense_replace = 0, q_lora_rank = 8, kv_lora_rank = 8, qk_rope_head_dim = 8,
        v_head_dim = 8, qk_nope_head_dim = 8, max_position_embeddings = 64,
    )).float()
    model._keep_in_fp32_modules_strict = ["e_score_correction_bias"]
    gate, bias = model.model.layers[0].mlp.gate, torch.tensor([0.1234567, 0.2345671, 0.3456712, 0.4567123])
    del gate.e_score_correction_bias
    if kind == "buffer":
        gate.register_buffer("e_score_correction_bias", bias.clone())
    else:
        gate.e_score_correction_bias = torch.nn.Parameter(bias.clone())
    merged, _ = loader._merged_copy(model, "merged_16bit")
    saved = merged.model.layers[0].mlp.gate.e_score_correction_bias
    assert saved.dtype == torch.float32 and torch.equal(saved, bias)
    assert merged.model.embed_tokens.weight.dtype in (torch.bfloat16, torch.float16)


@pytest.mark.parametrize("streamed", [True, False])
def test_16bit_save_keeps_a_trained_float32_module_in_float32(tmp_path, monkeypatch, streamed):
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from unsloth_zoo.cpu import loader
    monkeypatch.setenv("UNSLOTH_CPU_STREAM_MERGE", str(int(streamed)))
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 16, max_position_embeddings = 64,
    )).float()
    model._keep_in_fp32_modules_strict = ["up_proj.weight"]
    model = get_peft_model(model, LoraConfig(target_modules = ["up_proj", "down_proj"]))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std = 0.1)
    up = model.base_model.model.model.layers[0].mlp.up_proj
    want = up.base_layer.weight.detach() + up.get_delta_weight("default").detach()
    loader._save_merged(model, str(tmp_path), "merged_16bit")
    saved = load_file(tmp_path / "model.safetensors")
    got = saved["model.layers.0.mlp.up_proj.weight"]
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, want, rtol = 0, atol = 1e-6)
    assert saved["model.layers.0.mlp.down_proj.weight"].dtype in (torch.bfloat16, torch.float16)
