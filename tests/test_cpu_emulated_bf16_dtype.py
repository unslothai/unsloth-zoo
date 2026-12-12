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

"""An explicit dtype = bfloat16 on a CPU without native bf16: LoRA training computes in float32 (as dtype = None
does) when the float32 model fits comfortably in RAM, merged 16-bit saves still write bfloat16; low RAM, full
finetuning and native bf16 keep bfloat16."""

import json
import struct

import pytest
import torch


def _tiny_bf16_llama(path):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                         num_attention_heads = 4, num_key_value_heads = 4, max_position_embeddings = 32,
                         tie_word_embeddings = False)
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(path)


class _Tok:
    pad_token = eos_token = "</s>"
    pad_token_id = eos_token_id = 1
    padding_side = "right"

    def __len__(self):
        return 64

    def save_pretrained(self, path):
        pass


def _safetensors_dtypes(directory):
    dtypes = set()
    for file in directory.glob("*.safetensors"):
        with open(file, "rb") as handle:
            header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
        dtypes |= {v["dtype"] for k, v in header.items() if k != "__metadata__"}
    return dtypes


@pytest.mark.parametrize("native, parameters, full_finetuning, expect_fp32", [
    (False, None, False, True),        # emulated bf16, plenty of RAM: float32 compute
    (False, 3 << 30, False, False),    # 12 GB in float32 is over a quarter of 16 GB free: keep bfloat16
    (False, None, True, False),        # full finetuning: float32 would double weights and AdamW states
    (True, None, False, False),        # AMX / AVX512-BF16 / Arm BF16: bfloat16
])
def test_explicit_bfloat16_on_emulated_cpu(monkeypatch, tmp_path, native, parameters, full_finetuning, expect_fp32):
    import transformers
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: native)
    monkeypatch.setattr(loader, "available_ram", lambda: 16 << 30)
    if parameters is not None:  # the size the fit check reads, as for a 3B model
        monkeypatch.setattr(loader, "_dense_parameter_count", lambda config, vocab_size = None: parameters)
    monkeypatch.setattr(loader, "_multi_process", lambda: False)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tok())
    _tiny_bf16_llama(tmp_path / "base")
    model, tok = loader.FastCPUModel.from_pretrained(str(tmp_path / "base"), load_in_4bit = False,
                                                     dtype = torch.bfloat16, full_finetuning = full_finetuning)
    norm = model.model.norm.weight  # never bf16-stored: shows the compute dtype
    assert norm.dtype == (torch.float32 if expect_fp32 else torch.bfloat16)
    assert getattr(model, "_unsloth_cpu_requested_dtype", None) == (torch.bfloat16 if expect_fp32 else None)
    if expect_fp32:
        model = loader.FastCPUModel.get_peft_model(model, r = 4, lora_alpha = 4)
        model.save_pretrained_merged(str(tmp_path / "merged"), tok, save_method = "merged_16bit")
        assert _safetensors_dtypes(tmp_path / "merged") == {"BF16"}


def test_merged_16bit_dtype_without_a_request(monkeypatch):
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: False)
    assert loader._merged_16bit_dtype(torch.nn.Linear(1, 1)) == torch.float16  # dtype = None on this CPU: unchanged
    module = torch.nn.Linear(1, 1)
    module._unsloth_cpu_requested_dtype = torch.bfloat16
    assert loader._merged_16bit_dtype(module) == torch.bfloat16
