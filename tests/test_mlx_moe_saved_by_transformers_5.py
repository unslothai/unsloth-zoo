# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Transformers 5 saves Qwen3 MoE's num_experts as num_local_experts, which mlx-lm does not read."""

import inspect
import json
import subprocess
import sys

import pytest

from mlx_simulation import mlx_is_simulated

mx = pytest.importorskip("mlx.core")
if mlx_is_simulated():
    pytest.skip(reason = "Needs native MLX, not the torch shim", allow_module_level = True)
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3MoeConfig

from unsloth_zoo.mlx import loader

PACK = """
import sys, torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
four = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_compute_dtype = torch.float32)
AutoModelForCausalLM.from_pretrained(sys.argv[1], quantization_config = four, device_map = {"": "cpu"}).save_pretrained(sys.argv[2])
"""


def _tokenizer(folder):
    from tokenizers import Tokenizer, models
    PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t0")), unk_token = "t0", eos_token = "t1",
    ).save_pretrained(folder)


@pytest.fixture
def saved(tmp_path):
    torch.manual_seed(3407)
    model = AutoModelForCausalLM.from_config(Qwen3MoeConfig(
        hidden_size = 64, num_hidden_layers = 2, intermediate_size = 128, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16,
        vocab_size = 128, max_position_embeddings = 128, num_experts = 4, num_experts_per_tok = 2, moe_intermediate_size = 64,
        decoder_sparse_step = 1, mlp_only_layers = [], tie_word_embeddings = False,
    )).float().eval()
    folder = tmp_path / "saved"
    model.save_pretrained(folder)
    _tokenizer(folder)
    return folder, model


def _knows_the_new_name():
    return Qwen3MoeConfig.attribute_map.get("num_experts") == "num_local_experts"


@pytest.mark.skipif(not _knows_the_new_name(), reason = "this transformers saves num_experts")
def test_a_moe_model_saved_by_transformers_5_answers_the_same(saved, capsys):
    folder, model = saved
    assert "num_experts" not in json.loads((folder / "config.json").read_text())
    ours, _ = loader.FastMLXModel.from_pretrained(str(folder), max_seq_length = 64, load_in_4bit = False, dtype = mx.float32)
    assert "num_experts=4" in capsys.readouterr().out
    ids = [[3, 17, 42, 9, 7, 21]]
    with torch.no_grad():
        want = model(torch.tensor(ids)).logits.numpy()
    assert mx.abs(ours(mx.array(ids)) - mx.array(want)).max().item() < 1e-3


@pytest.mark.skipif(not _knows_the_new_name(), reason = "this transformers saves num_experts")
def test_only_required_keys_are_filled_in(saved):
    def args(num_experts, num_experts_per_tok, other = 1): ...
    parameters = inspect.signature(args).parameters
    config = {"model_type": "qwen3_moe", "num_local_experts": 4}
    assert loader._renamed_backfills(config, parameters) == {"num_experts": 4}
    assert loader._renamed_backfills({**config, "num_experts": 8}, parameters) == {}
    assert loader._renamed_backfills({"model_type": "qwen3_moe"}, parameters) == {}
    assert loader._renamed_backfills({**config, "model_type": "not_a_model"}, parameters) == {}
    assert loader._renamed_backfills(config, inspect.signature(lambda num_experts = 2: None).parameters) == {}


@pytest.mark.skipif(not _knows_the_new_name(), reason = "this transformers saves num_experts")
def test_the_text_half_of_a_vision_moe_model_too():
    config = pytest.importorskip("mlx_vlm.models.qwen3_vl_moe.config")
    filled = loader._text_config_backfill({"model_type": "qwen3_vl_moe_text", "num_local_experts": 4}, config.TextConfig)
    assert filled["text_config"]["num_experts"] == 4


def test_a_bitsandbytes_moe_checkpoint_keeps_the_names_mlx_lm_reads(saved, tmp_path):
    """The 4-bit copy is written back in 16 bit by transformers and then read by mlx-lm."""
    pytest.importorskip("bitsandbytes")
    folder, _ = saved
    # Packed by plain transformers, as on the Hub: this process holds Unsloth's patches.
    packing = subprocess.run([sys.executable, "-c", PACK, str(folder), str(tmp_path / "bnb")], capture_output = True, text = True)
    if packing.returncode:
        pytest.skip(f"no bitsandbytes here: {packing.stderr[-300:]}")
    _tokenizer(tmp_path / "bnb")
    model, _ = loader.FastMLXModel.from_pretrained(str(tmp_path / "bnb"), max_seq_length = 64, load_in_4bit = True)
    assert mx.isfinite(model(mx.array([[3, 17, 42]]))).all().item()
