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

"""CPU merged save of a model that keeps an fp8 table with its own scale (FP8Embedding: the Qwen4 FP8 n-gram table).

A CPU load of a block-FP8 checkpoint dequantizes the experts and drops quantization_config, but transformers keeps
the n-gram table as FP8Embedding (fp8 codes times one per-tensor scale). The merged save must write that table in
16bit: fp8 codes without their scale and without a quantization_config are read back as raw values."""

import glob
import os

import pytest
import torch

FP8 = getattr(torch, "float8_e4m3fn", None)
pytestmark = pytest.mark.skipif(FP8 is None, reason = "this torch has no float8_e4m3fn")


class ScaledFp8Embedding(torch.nn.Embedding):
    """transformers' FP8Embedding (fp8 rows times a (1,) weight_scale), without needing a transformers that has it."""

    def __init__(self, num_embeddings, embedding_dim):
        super().__init__(num_embeddings, embedding_dim)
        self.weight = torch.nn.Parameter(torch.empty(num_embeddings, embedding_dim, dtype = FP8), requires_grad = False)
        self.weight_scale = torch.nn.Parameter(torch.ones(1), requires_grad = False)

    def forward(self, input):
        rows = super().forward(input)
        return rows.to(self.weight_scale.dtype) * self.weight_scale


def _table_class():
    try:
        from transformers.integrations.finegrained_fp8 import FP8Embedding
        return FP8Embedding
    except Exception:
        return ScaledFp8Embedding


class Table(torch.nn.Module):
    def __init__(self, cls, rows, dim):
        super().__init__()
        self.ngram_embedding = cls(rows, dim)


def _model(tmp_path, dtype):
    import transformers
    from peft import LoraConfig, get_peft_model
    config = transformers.LlamaConfig(hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                                      num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 256)
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(config).to(dtype).save_pretrained(tmp_path / "base")
    model = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "base", dtype = dtype)
    cls = _table_class()
    with torch.device("meta"):
        table = Table(cls, 96, 16)
    table.to_empty(device = "cpu")
    values = torch.randn(96, 16) * 0.01
    scale = (values.abs().amax() / 448.0).to(torch.bfloat16)
    table.ngram_embedding.weight.data = (values / scale.float()).to(FP8)
    table.ngram_embedding.weight_scale.data = scale.reshape(1)
    model.model.ple = table
    lora = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"],
                                            init_lora_weights = False))
    expect = table.ngram_embedding.weight.detach().to(torch.bfloat16) * scale
    return lora, expect


def _read(directory):
    from safetensors.torch import load_file
    tensors = {}
    for path in sorted(glob.glob(os.path.join(directory, "*.safetensors"))):
        tensors.update(load_file(path))
    return tensors


@pytest.mark.parametrize("stream", ["1", "0"], ids = ["streamed", "copying"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids = ["bf16", "fp32"])
def test_merged_16bit_writes_the_fp8_table_dequantized(tmp_path, monkeypatch, stream, dtype):
    from unsloth_zoo.cpu import loader
    monkeypatch.setenv("UNSLOTH_CPU_STREAM_MERGE", stream)
    model, expect = _model(tmp_path, dtype)
    live = model.get_base_model().model.ple.ngram_embedding
    codes_before = live.weight.detach().view(torch.uint8).clone()
    loader._save_merged(model, str(tmp_path / "merged"), "merged_16bit")
    tensors = _read(tmp_path / "merged")
    key = "model.ple.ngram_embedding.weight"
    assert key in tensors
    assert "model.ple.ngram_embedding.weight_scale" not in tensors
    assert tensors[key].dtype in (torch.bfloat16, torch.float16), tensors[key].dtype
    assert not any(t.dtype == FP8 for t in tensors.values())
    assert torch.equal(tensors[key].to(torch.bfloat16), expect)
    # The live model keeps its fp8 table and scale: only the saved copy is dequantized.
    assert live.weight.dtype == FP8 and torch.equal(live.weight.detach().view(torch.uint8), codes_before)
    assert hasattr(live, "weight_scale")


def test_lora_save_leaves_the_table_alone(tmp_path):
    from unsloth_zoo.cpu import loader
    model, _ = _model(tmp_path, torch.bfloat16)
    loader.save_pretrained_merged(model, str(tmp_path / "lora"), save_method = "lora")
    assert os.path.exists(tmp_path / "lora" / "adapter_model.safetensors")
    assert model.get_base_model().model.ple.ngram_embedding.weight.dtype == FP8


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids = ["bf16", "fp32"])
def test_full_finetune_merged_16bit_writes_the_fp8_table_dequantized(tmp_path, dtype):
    """No LoRA (full finetuning): nothing to merge, the table still leaves in 16bit and the live model keeps fp8."""
    from unsloth_zoo.cpu import loader
    model, expect = _model(tmp_path, dtype)
    base = model.get_base_model()
    loader._save_merged(base, str(tmp_path / "full"), "merged_16bit")
    tensors = _read(tmp_path / "full")
    assert "model.ple.ngram_embedding.weight_scale" not in tensors
    assert not any(t.dtype == FP8 for t in tensors.values())
    assert torch.equal(tensors["model.ple.ngram_embedding.weight"].to(torch.bfloat16), expect)
    assert base.model.ple.ngram_embedding.weight.dtype == FP8
