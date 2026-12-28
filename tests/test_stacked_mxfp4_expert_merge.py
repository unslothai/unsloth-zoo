# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A DeepSeek-V4.1 checkpoint converted by Unsloth stores whole MXFP4 expert stacks: a merge must write their LoRAs."""

import json
import os
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file

from unsloth_zoo import saving_utils
from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch

EXPERTS = "model.layers.0.mlp.experts."
TEXT = dict(
    vocab_size = 512, hidden_size = 64, moe_intermediate_size = 32, num_hidden_layers = 6, num_attention_heads = 2,
    head_dim = 32, qk_rope_head_dim = 8, q_lora_rank = 32, o_groups = 2, o_lora_rank = 16, n_routed_experts = 4,
    num_experts_per_tok = 2, sliding_window = 8, compress_ratios = [0, 0, 2, 2, 1, 1, 0], kv_source_layer_ids = [2, 4],
    index_source_layer_ids = [2, 3, 4, 5], candidate_source_layer_id = 4, candidate_topk_blocks = 2,
    candidate_block_size = 2, index_n_heads = 2, index_head_dim = 16, index_topk = 3, engram_layer_ids = [],
    num_nextn_predict_layers = 1, max_position_embeddings = 1024,
)


def _packed(experts, rows, columns, seed):
    g = torch.Generator().manual_seed(seed)
    blocks = torch.randint(0, 256, (experts, rows, columns // 32, 16), generator = g, dtype = torch.uint8)
    return blocks, torch.randint(119, 124, (experts, rows, columns // 32), generator = g, dtype = torch.uint8)


@pytest.mark.parametrize("dtype", [None, torch.float16])
def test_blocks_and_scales_become_dense_stacks(tmp_path, dtype):
    gate_up, down = _packed(3, 128, 64, 0), _packed(3, 64, 64, 1)
    norm = torch.arange(8, dtype = torch.float16)
    # The scales of `gate_up` sit in the other file.
    save_file({EXPERTS + "gate_up_blocks": gate_up[0], "norm.weight": norm}, tmp_path / "a.safetensors", metadata = {"format": "pt"})
    save_file(
        {EXPERTS + "gate_up_scales": gate_up[1], EXPERTS + "down_blocks": down[0], EXPERTS + "down_scales": down[1]},
        tmp_path / "b.safetensors", metadata = {"format": "pt"},
    )
    saving_utils._decode_stacked_mxfp4_shards(str(tmp_path), ["a.safetensors", "b.safetensors"], dtype)
    a, b = load_file(tmp_path / "a.safetensors"), load_file(tmp_path / "b.safetensors")
    assert set(a) == {EXPERTS + "gate_up_proj", "norm.weight"} and set(b) == {EXPERTS + "down_proj"}
    assert torch.equal(a["norm.weight"], norm)
    for got, (blocks, scales) in ((a[EXPERTS + "gate_up_proj"], gate_up), (b[EXPERTS + "down_proj"], down)):
        assert got.dtype == (dtype or torch.bfloat16)
        assert torch.equal(got, mxfp4_dequantize_torch(blocks, scales, dtype = torch.float32).to(got.dtype))
    assert sorted(os.listdir(tmp_path)) == ["a.safetensors", "b.safetensors"]


def test_shards_read_from_the_base_folder_leave_it_alone(tmp_path):
    base, out = tmp_path / "base", tmp_path / "out"
    base.mkdir(), out.mkdir()
    blocks, scales = _packed(2, 64, 64, 0)
    save_file({EXPERTS + "down_blocks": blocks, EXPERTS + "down_scales": scales}, base / "a.safetensors")
    save_file({"norm.weight": torch.ones(2)}, base / "b.safetensors")
    os.chmod(base / "a.safetensors", 0o400)
    before = (base / "a.safetensors").read_bytes()
    sources = {name: str(base / name) for name in ("a.safetensors", "b.safetensors")}
    saving_utils._decode_stacked_mxfp4_shards(str(out), list(sources), sources = sources)
    # The merge itself writes the shard that holds no experts.
    assert list(sources) == ["b.safetensors"] and os.listdir(out) == ["a.safetensors"]
    assert (base / "a.safetensors").read_bytes() == before and os.access(out / "a.safetensors", os.W_OK)
    assert torch.equal(load_file(out / "a.safetensors")[EXPERTS + "down_proj"], mxfp4_dequantize_torch(blocks, scales))


def test_an_interrupted_decode_leaves_no_half_file(tmp_path, monkeypatch):
    from unsloth_zoo import mxfp4_dequant

    blocks, scales = _packed(2, 64, 64, 0)
    save_file({EXPERTS + "down_blocks": blocks, EXPERTS + "down_scales": scales}, tmp_path / "a.safetensors")
    before = (tmp_path / "a.safetensors").read_bytes()

    calls = [mxfp4_dequant.mxfp4_dequantize_torch]

    def stop(*args, **kwargs):
        if calls:
            return calls.pop()(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(mxfp4_dequant, "mxfp4_dequantize_torch", stop)
    with pytest.raises(KeyboardInterrupt):
        saving_utils._decode_stacked_mxfp4_shards(str(tmp_path), ["a.safetensors"])
    assert os.listdir(tmp_path) == ["a.safetensors"] and (tmp_path / "a.safetensors").read_bytes() == before


def test_blocks_without_scales_are_refused(tmp_path):
    save_file({EXPERTS + "down_blocks": _packed(2, 64, 64, 0)[0]}, tmp_path / "a.safetensors")
    with pytest.raises(RuntimeError, match = "miss the blocks or scales"):
        saving_utils._decode_stacked_mxfp4_shards(str(tmp_path), ["a.safetensors"])


@pytest.mark.parametrize("trained", ["experts", "attention"])
def test_expert_loras_reach_the_merged_checkpoint(tmp_path, monkeypatch, trained):
    modeling = pytest.importorskip("unsloth.models.deepseek_v41.modeling")
    from peft import LoraConfig, get_peft_model
    from unsloth.models.deepseek_v41.configuration import DeepseekV41Config
    from unsloth_zoo.temporary_patches.moe_utils import patch_param_wrapper_for_moe

    monkeypatch.setattr(saving_utils, "DEVICE_TYPE", "cpu")
    text = dict(TEXT, unsloth_experts_format = "mxfp4")
    config = DeepseekV41Config(text_config = text, unsloth_experts_format = "mxfp4")
    torch.manual_seed(0)
    model = modeling.DeepseekV41ForCausalLM(config).to(torch.bfloat16)
    base = tmp_path / "base"
    config.save_pretrained(base)
    state = {k: v.contiguous().clone() for k, v in model.state_dict().items()}
    for key in state:
        if key.endswith(("_blocks", "_scales")):
            low, high = (0, 256) if key.endswith("_blocks") else (119, 124)
            state[key] = torch.randint(low, high, state[key].shape, dtype = torch.uint8)
    save_file(state, base / "model.safetensors", metadata = {"format": "pt"})
    model = modeling.DeepseekV41ForCausalLM.from_pretrained(str(base), dtype = torch.bfloat16)
    patch_param_wrapper_for_moe()
    parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"] if trained == "experts" else None
    model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = ["kv_proj"], target_parameters = parameters))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.normal_(std = 0.25)
    out = tmp_path / "merged"
    if trained == "experts":
        # Room for the packed files, not for the decoded ones: nothing is written.
        with monkeypatch.context() as patch:
            decoded = sum(v.nbytes * (4 if k.endswith("_blocks") else not k.endswith("_scales")) for k, v in state.items())
            free = (os.path.getsize(base / "model.safetensors") + decoded) // 2
            patch.setattr(saving_utils, "_REFRESH_DISK_MARGIN", 0)
            patch.setattr(saving_utils.shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(free * 9, 0, free))
            with pytest.raises(RuntimeError, match = "Not enough disk space to dequantize"):
                saving_utils.merge_and_overwrite_lora(lambda name, **k: name, model, save_directory = str(out))
        assert os.listdir(out) == []
    saving_utils.merge_and_overwrite_lora(lambda name, **k: name, model, save_directory = str(out))
    saved = load_file(out / "model.safetensors")
    with open(out / "config.json") as f:
        written = json.load(f)
    packed = {k for k in saved if k.endswith(("_blocks", "_scales"))}
    if trained == "attention":
        # Nothing to merge into the experts: they stay packed, as before.
        assert packed and written["unsloth_experts_format"] == "mxfp4"
        return
    assert not packed and "unsloth_experts_format" not in written
    assert "unsloth_experts_format" not in written["text_config"]
    merged = model.merge_and_unload().state_dict()
    reloaded = modeling.DeepseekV41ForCausalLM.from_pretrained(str(out), dtype = torch.bfloat16)
    assert not any(k.endswith("_blocks") for k in reloaded.state_dict())
    for key, value in reloaded.state_dict().items():
        torch.testing.assert_close(value.float(), merged[key].float(), rtol = 0, atol = 1e-2, msg = key)
