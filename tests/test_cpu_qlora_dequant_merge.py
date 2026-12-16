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

"""CPU QLoRA merged export with UNSLOTH_QLORA_MERGE_BASE=dequant: the GPU path merges LoRA into the dequantized
4-bit base on that request; the CPU path refused every 4-bit merge. Unset / original still refuse on CPU (it does not
reload the original 16-bit weights)."""

import glob
import json
import os

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")


def _base(folder, arch):
    import tokenizers
    import transformers
    from transformers import PreTrainedTokenizerFast

    torch.manual_seed(0)
    config = getattr(transformers, arch + "Config")(
        vocab_size = 256, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 128,
        tie_word_embeddings = False, bos_token_id = 2, eos_token_id = 2, pad_token_id = 1,
    )
    getattr(transformers, arch + "ForCausalLM")(config).save_pretrained(folder)
    vocab = {"<unk>": 0, "<pad>": 1, "<eos>": 2, **{f"t{i}": i for i in range(3, 256)}}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object = tok, unk_token = "<unk>", pad_token = "<pad>",
                            eos_token = "<eos>").save_pretrained(folder)


def _qlora(folder, quant_type):
    from transformers import BitsAndBytesConfig
    from unsloth_zoo.cpu.loader import FastCPUModel

    quantization_config = BitsAndBytesConfig(
        load_in_4bit = True, bnb_4bit_quant_type = quant_type, bnb_4bit_use_double_quant = quant_type == "nf4",
        bnb_4bit_compute_dtype = torch.float32,
    )
    model, tokenizer = FastCPUModel.from_pretrained(
        str(folder), max_seq_length = 64, load_in_4bit = True, dtype = torch.float32, local_files_only = True,
        quantization_config = quantization_config, use_gradient_checkpointing = False,
    )
    if getattr(model, "_unsloth_cpu_4bit_skipped", None) is not None:
        pytest.skip(reason = f"the CPU loader fell back from 4-bit: {model._unsloth_cpu_4bit_skipped}")
    model = FastCPUModel.get_peft_model(model, r = 8, lora_alpha = 16, target_modules = ["q_proj", "v_proj"],
                                        lora_dropout = 0, random_state = 3)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.02)  # a trained, nonzero delta
    return model, tokenizer


def _reference(model):
    """Dense tensors: each 4-bit weight decoded by bitsandbytes plus its scaled B @ A, in float32."""
    hf = model.get_base_model()
    modules = dict(hf.named_modules())
    ref, decoded, adapted = {}, 0, 0
    for name, p in hf.named_parameters():
        if ".lora_" in name:
            continue
        key = name.replace(".base_layer.", ".")
        state = getattr(p, "quant_state", None)
        if state is not None:
            decoded += 1
            value = bnb.functional.dequantize_4bit(p.data, quant_state = state).float()
        else:
            value = p.detach().float().clone()
        layer = modules[key.rsplit(".", 1)[0]]
        if name.endswith(".base_layer.weight"):
            adapted += 1
            value = value + (layer.lora_B["default"].weight.float() @ layer.lora_A["default"].weight.float()) \
                * layer.scaling["default"]
        ref[key] = value
    assert decoded > adapted == 2
    return ref


def _read(folder):
    from safetensors.torch import load_file

    tensors = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
        tensors.update(load_file(path))
    return tensors


@pytest.mark.parametrize("arch, quant_type", [("Llama", "nf4"), ("Qwen2", "fp4")])
def test_dequant_opt_in_exports_dense_merged_weights(tmp_path, monkeypatch, arch, quant_type):
    from transformers import AutoModelForCausalLM

    _base(tmp_path / "base", arch)
    model, tokenizer = _qlora(tmp_path / "base", quant_type)
    ref = _reference(model)
    live = {k: v.clone() for k, v in model.state_dict().items()}

    for choice in (None, "original"):
        if choice is None:
            monkeypatch.delenv("UNSLOTH_QLORA_MERGE_BASE", raising = False)
        else:
            monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", choice)
        with pytest.raises(NotImplementedError, match = "4-bit"):
            model.save_pretrained_merged(str(tmp_path / f"refused_{choice}"), tokenizer, save_method = "merged_16bit")

    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    for name, kwargs in (("fp32", dict(dtype = torch.float32)), ("default", {})):
        out = tmp_path / name
        model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit", max_shard_size = "64KB",
                                     **kwargs)
        config = json.loads((out / "config.json").read_text())
        assert "quantization_config" not in config
        tensors = _read(out)
        assert set(tensors) == set(ref)
        dtypes = {t.dtype for t in tensors.values()}
        assert len(dtypes) == 1
        dtype = dtypes.pop()
        assert dtype == torch.float32 if name == "fp32" else dtype in (torch.float16, torch.bfloat16)
        for key, value in ref.items():
            assert tensors[key].shape == value.shape, key
            assert torch.equal(tensors[key], value.to(dtype)), key
        # Stock transformers loads it as a dense model with no missing or unexpected keys.
        dense, info = AutoModelForCausalLM.from_pretrained(str(out), dtype = torch.float32, output_loading_info = True)
        assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
        assert not hasattr(dense.config, "quantization_config")
    # The live QLoRA model is untouched.
    after = model.state_dict()
    assert set(after) == set(live) and all(torch.equal(after[k], v) for k, v in live.items())
