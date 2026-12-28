# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import collections
import json
import os

import pytest
import torch

import _merge_e2e_helpers as H
from safetensors.torch import save_file

_LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_Usage = collections.namedtuple("usage", "total used free")


def _fp8_base_and_model(tmp_path):
    import transformers
    from peft import LoraConfig, get_peft_model
    H.set_offline_cpu_env()
    config = transformers.LlamaConfig(hidden_size = 256, intermediate_size = 1024, num_hidden_layers = 2,
                                      num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 256,
                                      tie_word_embeddings = False)
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).to(torch.bfloat16)
    base = tmp_path / "base_fp8"
    base.mkdir()
    tensors = {}
    for key, value in model.state_dict().items():
        if key.endswith(".weight") and key.split(".")[-2] in _LINEARS:
            scale = value.float().abs().amax().clamp_min(1e-12) / 448.0
            tensors[key] = (value.float() / scale).to(torch.float8_e4m3fn)
            tensors[key[:-len("weight")] + "weight_scale_inv"] = scale.reshape(1, 1)
        else:
            tensors[key] = value.contiguous()
    save_file(tensors, str(base / "model.safetensors"), metadata = {"format": "pt"})
    config_dict = config.to_dict()
    config_dict["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
                                          "weight_block_size": [512, 1024]}
    (base / "config.json").write_text(json.dumps(config_dict))
    model.config._name_or_path = str(base)
    for name, module in model.named_modules():
        if name.split(".")[-1] in ("k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            module.weight = torch.nn.Parameter(module.weight.data.to(torch.float8_e4m3fn), requires_grad = False)
    torch.manual_seed(1)
    peft_model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], init_lora_weights = False))
    return peft_model, str(base)


def _export(peft_model, base, out, monkeypatch, free):
    from unsloth_zoo import saving_utils
    seen = {}
    real_prepare = saving_utils.prepare_saving
    def prepare(*args, **kwargs):
        result = real_prepare(*args, **kwargs)
        seen["save_size"] = result[8]
        return result
    monkeypatch.setattr(saving_utils, "prepare_saving", prepare)
    monkeypatch.setattr(saving_utils, "_REFRESH_DISK_MARGIN", 0)
    monkeypatch.setattr(saving_utils.shutil, "disk_usage", lambda path: _Usage(free * 2, free, free))
    H.run_merge(peft_model, base, out, save_dtype = torch.bfloat16)
    return seen["save_size"]


def test_fp8_merged_16bit_refuses_a_disk_that_only_holds_the_fp8_size(tmp_path, monkeypatch):
    peft_model, base = _fp8_base_and_model(tmp_path)
    full = str(tmp_path / "full")
    resident = _export(peft_model, base, full, monkeypatch, free = 1 << 40)
    written = sum(os.path.getsize(os.path.join(full, f)) for f in os.listdir(full) if f.endswith(".safetensors"))
    fp8_size = os.path.getsize(os.path.join(base, "model.safetensors"))
    # Room for the resident size (prepare_saving keeps 5%) but not for the 16-bit rewrite.
    free = int(resident / 0.95) + 4096
    assert fp8_size + 4096 < free < written, (resident, written, fp8_size)
    out = str(tmp_path / "small")
    with pytest.raises(RuntimeError, match = "Not enough disk space to dequantize"):
        _export(peft_model, base, out, monkeypatch, free = free)
    assert not [f for f in os.listdir(out) if ".safetensors" in f]


def test_fp8_merged_16bit_passes_a_disk_with_room(tmp_path, monkeypatch):
    from unsloth_zoo.saving_utils import _dequantized_shard_bytes
    peft_model, base = _fp8_base_and_model(tmp_path)
    # With one shard, the peak is its 16-bit rewrite beside the original.
    needed = _dequantized_shard_bytes(os.path.join(base, "model.safetensors"), 2)
    _export(peft_model, base, str(tmp_path / "fits"), monkeypatch, free = needed + 1)


def test_a_base_read_where_it_is_needs_the_whole_new_file(tmp_path, monkeypatch):
    from unsloth_zoo import saving_utils
    base, out = tmp_path / "base", tmp_path / "out"
    base.mkdir(), out.mkdir()
    names = ["1.safetensors", "2.safetensors"]
    for name, tensors in zip(names, _LAYOUTS["together"]):
        save_file(tensors, str(base / name))
    sources = {name: str(base / name) for name in names}
    new = [saving_utils._dequantized_shard_bytes(sources[n], 2) for n in names]
    monkeypatch.setattr(saving_utils, "_REFRESH_DISK_MARGIN", 0)
    def check(free):
        monkeypatch.setattr(saving_utils.shutil, "disk_usage", lambda path: _Usage(free * 2, free, free))
        saving_utils._check_disk_for_dequantized_export(str(out), names, torch.bfloat16, fp8_cleanup = True, sources = sources)
    check(sum(new))
    with pytest.raises(RuntimeError, match = "Nothing was"):
        check(sum(new) - 1)
    # An earlier export of the same shard frees its space once replaced.
    (out / names[0]).write_bytes(bytes(1000))
    check(sum(new) - 1000)


def _w():
    return torch.zeros(256, 256, dtype = torch.float8_e4m3fn)


_LAYOUTS = {
    "together": ({"a.weight": _w(), "a.weight_scale_inv": torch.ones(1, 1), "b.weight": _w()},
                 {"c.weight": _w(), "c.weight_scale_inv": torch.ones(1, 1)}),
    "apart": ({"a.weight": _w(), "b.weight": _w()},
              {"c.weight": _w(), "c.weight_scale_inv": torch.ones(1, 1), "a.weight_scale_inv": torch.ones(1, 1)}),
    # A row-sharded table's shared scale belongs to every `<table>.shard_<i>.weight`.
    "table": ({"t.shard_0.weight": _w(), "b.weight": _w()},
              {"t.shard_1.weight": _w(), "t.weight_scale": torch.ones(1, 1)}),
}


@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_cleanup_rewrite_needs_all_growth_plus_largest(tmp_path, monkeypatch, layout):
    from unsloth_zoo import saving_utils
    names = ["1.safetensors", "2.safetensors"]
    for name, tensors in zip(names, _LAYOUTS[layout]):
        save_file(tensors, str(tmp_path / name))
    d = str(tmp_path)
    new = [saving_utils._dequantized_shard_bytes(os.path.join(d, n), 2) for n in names]
    growth = [n - os.path.getsize(os.path.join(d, f)) for n, f in zip(new, names)]
    one_pass, both = max(new[0], growth[0] + new[1]), sum(growth) + max(new)
    monkeypatch.setattr(saving_utils, "_REFRESH_DISK_MARGIN", 0)
    def check(free, fp8_cleanup = True):
        monkeypatch.setattr(saving_utils.shutil, "disk_usage", lambda path: _Usage(free * 2, free, free))
        saving_utils._check_disk_for_dequantized_export(d, names, torch.bfloat16, fp8_cleanup = fp8_cleanup)
    check(both)
    with pytest.raises(RuntimeError):
        check((one_pass if layout == "together" else both) - 1)
    # Without the FP8 cleanup, one pass is the peak.
    check(one_pass, fp8_cleanup = False)


def test_fp4_weight_found_from_a_scale_in_another_shard(tmp_path, monkeypatch):
    from unsloth_zoo import saving_utils
    names = ["1.safetensors", "2.safetensors"]
    save_file({"e.weight": torch.zeros(256, 128, dtype = torch.int8)}, str(tmp_path / names[0]))
    save_file({"e.scale": torch.ones(256, 8).to(torch.float8_e8m0fnu)}, str(tmp_path / names[1]))
    sizes = [os.path.getsize(tmp_path / n) for n in names]
    monkeypatch.setattr(saving_utils, "_REFRESH_DISK_MARGIN", 0)
    # 256x256 bf16 values widen from 256x128 packed bytes.
    free = sum(sizes) + 256 * 128
    monkeypatch.setattr(saving_utils.shutil, "disk_usage", lambda path: _Usage(free * 2, free, free))
    with pytest.raises(RuntimeError):
        saving_utils._check_disk_for_dequantized_export(str(tmp_path), names, torch.bfloat16)


def test_dequantized_shard_bytes_widen_only_quantized_weights(tmp_path):
    from unsloth_zoo.saving_utils import _dequantized_shard_bytes
    path = str(tmp_path / "s.safetensors")
    save_file({
        "a.weight": torch.zeros(64, 64, dtype = torch.float8_e4m3fn),
        "a.weight_scale_inv": torch.ones(1, 1),
        "b.weight": torch.zeros(64, 64, dtype = torch.bfloat16),
        "experts.gate_up_proj_blocks": torch.zeros(4, 8, 16, dtype = torch.uint8),
        "experts.gate_up_proj_scales": torch.zeros(4, 8, dtype = torch.uint8),
        "c.weight_packed": torch.zeros(64, 8, dtype = torch.int32),
    }, path)
    header = os.path.getsize(path) - (64 * 64 + 4 + 64 * 64 * 2 + 512 + 32 + 64 * 8 * 4)
    base = header + 4 + 64 * 64 * 2 + 32
    assert _dequantized_shard_bytes(path, 2) == base + 64 * 64 * 2 + 2048 + 64 * 8 * 4
    assert _dequantized_shard_bytes(path, 2, int_pack_bits = 4) == base + 64 * 64 * 2 + 2048 + 64 * 64 * 2


def test_fp8_merge_budgets_the_selected_dense_sibling(tmp_path, monkeypatch):
    import transformers
    from unsloth_zoo import saving_utils

    monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
    model, base = _fp8_base_and_model(tmp_path)
    # base_fp8 resolves to base. Untargeted layers occupy one byte in memory, two on disk.
    sibling = tmp_path / "base"
    torch.manual_seed(0)
    dense = transformers.LlamaForCausalLM(model.config).to(torch.bfloat16)
    dense.save_pretrained(sibling, max_shard_size = "1MB")
    assert saving_utils._resolve_fp8_16bit_sibling(base) == str(sibling)
    sizes = [p.stat().st_size for p in sibling.glob("*.safetensors")]
    assert len(sizes) > 1
    out = tmp_path / "fresh"
    out.mkdir()
    sentinel = out / "config.json"
    sentinel.write_text("preserve me")
    with pytest.raises(RuntimeError, match = "16-bit model needs"):
        _export(model, base, str(out), monkeypatch, free = sum(sizes) - 1)
    assert sentinel.read_text() == "preserve me"
    assert list(out.iterdir()) == [sentinel]


def test_fresh_merge_uses_real_free_space_and_respects_existing_files(tmp_path, monkeypatch):
    from unsloth_zoo import saving_utils as S

    monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
    monkeypatch.setattr(S.shutil, "disk_usage", lambda path: _Usage(200, 100, 100))
    names = ["model.safetensors"]
    S._check_disk_for_new_merge(tmp_path, names, 100)
    with pytest.raises(RuntimeError, match = "16-bit model needs"):
        S._check_disk_for_new_merge(tmp_path, names, 101)
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_DISK_PREFLIGHT", "0")
        S._check_disk_for_new_merge(tmp_path, names, 101)
    (tmp_path / names[0]).touch()
    S._check_disk_for_new_merge(tmp_path, names, 101)


def _raise_disk_error(path):
    raise OSError("unsupported")


@pytest.mark.parametrize("disk_usage", [_raise_disk_error, lambda path: _Usage(0, 0, 0)])
def test_fresh_merge_goes_on_when_the_drive_reports_nothing(tmp_path, monkeypatch, disk_usage):
    from unsloth_zoo import saving_utils as S

    monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
    monkeypatch.setattr(S.shutil, "disk_usage", disk_usage)
    S._check_disk_for_new_merge(tmp_path, ["model.safetensors"], 101)


def test_fresh_merge_counts_a_partial_download_and_root_blocks(tmp_path, monkeypatch):
    from unsloth_zoo import saving_utils as S

    monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT", raising = False)
    monkeypatch.setattr(S.os, "geteuid", lambda: 1000, raising = False)
    monkeypatch.setattr(S.shutil, "disk_usage", lambda path: _Usage(200, 80, 100))
    names = ["model.safetensors"]
    with pytest.raises(RuntimeError, match = "16-bit model needs"):
        S._check_disk_for_new_merge(tmp_path, names, 110)
    with monkeypatch.context() as m:
        m.setattr(S.os, "geteuid", lambda: 0, raising = False)
        S._check_disk_for_new_merge(tmp_path, names, 120)
        with pytest.raises(RuntimeError, match = "16-bit model needs"):
            S._check_disk_for_new_merge(tmp_path, names, 121)
    partial = tmp_path / ".cache" / "huggingface" / "download" / "x.incomplete"
    partial.parent.mkdir(parents = True)
    partial.write_bytes(bytes(10))
    S._check_disk_for_new_merge(tmp_path, names, 110, downloads = True)
    with pytest.raises(RuntimeError, match = "16-bit model needs"):
        S._check_disk_for_new_merge(tmp_path, names, 110)
