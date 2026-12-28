# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import json
import os
import sys
import types

import pytest

_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "vocab_size": 128, "hidden_size": 16,
    "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
    "head_dim": 8, "max_position_embeddings": 64,
}
BNB = {"quant_method": "bitsandbytes", "load_in_4bit": True, "bnb_4bit_quant_type": "nf4"}


class _Captured(Exception):
    pass


def _write(path, **extra):
    os.makedirs(path, exist_ok = True)
    with open(os.path.join(path, "config.json"), "w", encoding = "utf-8") as f:
        json.dump(dict(_CONFIG, **extra), f)
    return str(path)


def _load(monkeypatch, path, ram, shim = True, platform = "linux", ranks = 1, card = False, load = {}, need = 0, **env):
    """(is a 4-bit config passed, what loads, printed lines)."""
    import torch
    import transformers
    from unsloth_zoo.cpu import loader, without_bitsandbytes

    seen, printed = {}, []

    def capture(name, *args, **kwargs):
        seen.update(four = "quantization_config" in kwargs, name = name)
        raise _Captured

    for name in ("UNSLOTH_CPU_LOAD_IN_4BIT", "UNSLOTH_BNB_SHIM"):
        monkeypatch.delenv(name, raising = False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    bnb = types.ModuleType("bitsandbytes")
    bnb.__unsloth_shim__ = shim
    with monkeypatch.context() as m:
        m.setattr(transformers.AutoModelForCausalLM, "from_pretrained", capture)
        m.setitem(sys.modules, "bitsandbytes", bnb)
        m.setattr(without_bitsandbytes, "sys", types.SimpleNamespace(platform = platform, modules = sys.modules))
        m.setattr(torch.cuda, "is_available", lambda: card)
        m.setattr(loader, "cpu_bnb_4bit_supported", lambda: True)
        m.setattr(loader, "available_ram", lambda: ram)
        if need is not None:  # these models are tiny: the fixed part of a load would decide alone
            m.setattr(without_bitsandbytes, "_nf4_load_bytes", lambda *a, **k: need)
        m.setattr(loader, "_multi_process", lambda: ranks > 1)
        m.setattr(loader, "_print", printed.append)
        with pytest.raises(_Captured):
            loader.FastCPUModel.from_pretrained(path, load_in_4bit = True, **load)
    return seen["four"], seen["name"], printed


def _bytes(path):
    import torch
    from unsloth_zoo.cpu.loader import _fallback_weight_bytes

    return _fallback_weight_bytes(path, torch.bfloat16, False, None, None, False)[0]


def test_16bit_wherever_it_fits_and_4bit_where_loading_stopped(tmp_path, monkeypatch):
    path = _write(tmp_path)
    size = _bytes(path)
    four, _, printed = _load(monkeypatch, path, 2 * size)  # float32 on a CPU without bf16
    assert not four and any("UNSLOTH_CPU_LOAD_IN_4BIT=1" in line for line in printed), printed
    assert _load(monkeypatch, path, size // 2)[0]
    assert _load(monkeypatch, path, 2 * size, UNSLOTH_CPU_LOAD_IN_4BIT = "1")[0]


@pytest.mark.parametrize("other", [
    dict(shim = False), dict(platform = "win32"), dict(card = True), dict(UNSLOTH_BNB_SHIM = "1")])
def test_the_package_windows_a_card_and_a_forced_stand_in_keep_the_quarter_rule(tmp_path, monkeypatch, other):
    path = _write(tmp_path)
    size = _bytes(path)
    assert _load(monkeypatch, path, 2 * size, **other)[0]
    assert not _load(monkeypatch, path, 16 * size, **other)[0]


def test_a_4bit_folder_stays_4bit_and_a_4bit_repo_loads_its_16bit_model(tmp_path, monkeypatch):
    assert _load(monkeypatch, _write(tmp_path / "plain", quantization_config = BNB), 1 << 40)[0]
    folder = _write(tmp_path / "x-bnb-4bit", quantization_config = BNB)
    assert _load(monkeypatch, folder, 1 << 40)[1:] == (folder, [])  # 4-bit by its own config

    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "_checkpoint_quant_method", lambda name, **k: "bitsandbytes" if "4bit" in name else None)
    for known in (True, False):
        monkeypatch.setattr(loader, "_fallback_weight_bytes", lambda name, *a, **k: (100 if known else None, 200))
        name = _load(monkeypatch, "org/x-unsloth-bnb-4bit", 200)[1]
        assert name == ("org/x" if known else "org/x-unsloth-bnb-4bit")


def test_an_image_text_model_is_sized_and_an_unknown_size_loads_16bit(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    text = {k: v for k, v in _CONFIG.items() if k not in ("architectures", "model_type", "head_dim")}
    path = str(tmp_path / "vl")
    transformers.Qwen2_5_VLConfig(text_config = text, architectures = ["Qwen2_5_VLForConditionalGeneration"]).save_pretrained(path)
    from unsloth_zoo.cpu import loader
    assert _bytes(path) is None
    assert _load(monkeypatch, path, 1 << 10)[0] and not _load(monkeypatch, path, 1 << 40)[0]
    monkeypatch.setattr(loader, "_dense_parameter_count", lambda *a, **k: None)
    assert not _load(monkeypatch, path, 1 << 10)[0]


def _cached(cache, repo, sha, weights = ("model.safetensors",), index = (), ref = "main", **extra):
    import torch
    from safetensors.torch import save_file

    folder = cache / ("models--" + repo.replace("/", "--"))
    path = _write(folder / "snapshots" / sha, **extra)
    (folder / "refs").mkdir()
    (folder / "refs" / ref).write_text(sha, encoding = "utf-8")
    for name in weights:
        save_file({"x": torch.zeros(1)}, os.path.join(path, name))
    if index:
        with open(os.path.join(path, "model.safetensors.index.json"), "w", encoding = "utf-8") as f:
            json.dump({"weight_map": {f"x{i}": name for i, name in enumerate(index)}}, f)


_SHARDS = ("model-1-of-2.safetensors", "model-2-of-2.safetensors")


@pytest.mark.parametrize("base, revision, loads", [
    (dict(), None, "org/x"),
    (None, None, "org/x-bnb-4bit"),
    (dict(weights = ()), None, "org/x-bnb-4bit"),
    (dict(weights = _SHARDS[:1], index = _SHARDS), None, "org/x-bnb-4bit"),
    (dict(weights = _SHARDS, index = _SHARDS), None, "org/x"),
    (dict(), "v2", "org/x-bnb-4bit"),
], ids = ["both cached", "no 16-bit repo", "only its config cached", "an interrupted download", "all its files",
        "a revision only the 4-bit repo has"])
def test_offline_loads_what_is_there(tmp_path, monkeypatch, base, revision, loads):
    if base is not None:
        _cached(tmp_path, "org/x", "a" * 40, **base)
    _cached(tmp_path, "org/x-bnb-4bit", "b" * 40, ref = revision or "main", quantization_config = BNB)
    load = dict(cache_dir = str(tmp_path), local_files_only = True, revision = revision)
    assert _load(monkeypatch, "org/x-bnb-4bit", 1 << 40, load = load)[1] == loads
    if loads != "org/x":
        with pytest.raises(RuntimeError, match = "org/x-bnb-4bit needs about 3.0 GB"):
            _load(monkeypatch, "org/x-bnb-4bit", 1 << 30, need = 3 << 30, load = load)


def test_the_callers_config_of_a_4bit_repo_keeps_its_weights(tmp_path, monkeypatch):
    from transformers import AutoConfig

    _cached(tmp_path, "org/x", "a" * 40)
    _cached(tmp_path, "org/x-bnb-4bit", "b" * 40, quantization_config = BNB)
    hub = dict(cache_dir = str(tmp_path), local_files_only = True)
    for repo, loads in (("org/x-bnb-4bit", "org/x-bnb-4bit"), ("org/x", "org/x")):
        load = dict(hub, config = AutoConfig.from_pretrained(repo, **hub))
        assert _load(monkeypatch, "org/x-bnb-4bit", 1 << 40, load = load)[1] == loads


def test_every_rank_loads_the_same_weights(tmp_path, monkeypatch):
    path = _write(tmp_path)
    size = _bytes(path)
    assert not _load(monkeypatch, path, 2 * size, ranks = 2)[0]
    with pytest.raises(RuntimeError, match = "UNSLOTH_CPU_LOAD_IN_4BIT=1"):
        _load(monkeypatch, path, size // 2, ranks = 2)
    assert _load(monkeypatch, path, size // 2, ranks = 2, UNSLOTH_CPU_LOAD_IN_4BIT = "1")[0]


def test_4bit_that_does_not_fit_either_stops_with_the_numbers(tmp_path, monkeypatch):
    path = _write(tmp_path / "plain")
    folder = _write(tmp_path / "packed", quantization_config = BNB)
    size = _bytes(path)
    for where in (path, folder):
        with pytest.raises(RuntimeError, match = r"needs about 3\.0 GB of free RAM to load in 4-bit.*only 0\.0 GB are free") as e:
            _load(monkeypatch, where, size // 2, need = 3 << 30)
        assert "UNSLOTH_CPU_LOAD_IN_4BIT=1" in str(e.value)
        assert ("in 16-bit" in str(e.value)) == (where == path)
        assert _load(monkeypatch, where, size // 2, need = 3 << 30, UNSLOTH_CPU_LOAD_IN_4BIT = "1")[0]
    assert _load(monkeypatch, folder, 3 << 30, need = 3 << 30)[0]
    # The package, Windows and a stand-in that was asked for never stopped there.
    for other in (dict(shim = False), dict(platform = "win32"), dict(UNSLOTH_BNB_SHIM = "1")):
        assert _load(monkeypatch, path, size // 2, need = 3 << 30, **other)[0]


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("asked, stored, counted", [
    ("auto", "float32", "float32"), ("auto", "bfloat16", "bfloat16"), (None, "float32", "bfloat16")])
def test_the_count_uses_the_dtype_that_loads(tmp_path, monkeypatch, packed, asked, stored, counted):
    import torch
    from unsloth_zoo.cpu import loader, without_bitsandbytes as W

    path = _write(tmp_path, torch_dtype = stored, **(dict(quantization_config = BNB) if packed else {}))
    seen = []
    monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: True)
    monkeypatch.setattr(W, "_nf4_load_bytes", lambda name, dtype, *a, **k: seen.append(dtype) or 0)
    assert _load(monkeypatch, path, 1 << 10, need = None, load = dict(dtype = asked))[0]
    assert seen == [getattr(torch, counted)]


def test_what_a_4bit_load_needs(tmp_path, monkeypatch):
    import torch
    from unsloth_zoo.cpu import loader, without_bitsandbytes as W
    from transformers import AutoConfig, AutoModelForCausalLM

    path = _write(tmp_path / "plain")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path))
    head = model.get_output_embeddings()
    linear = [m.weight.numel() for m in model.modules() if type(m) is torch.nn.Linear and m is not head]
    rest = sum(p.numel() for p in model.parameters()) - sum(linear)
    for native, width in ((False, 4), (True, 2)):
        monkeypatch.setattr(loader, "cpu_bf16_supported", lambda: native)
        need = W._nf4_load_bytes(path, torch.bfloat16, False, None, None, False) - W._LOAD_EXTRA
        assert abs(need - (sum(linear) * 0.5625 + rest * width + 2 * max(linear))) < len(linear)
    assert W._nf4_load_bytes(str(tmp_path / "none"), torch.bfloat16, False, None, None, False) is None


@pytest.mark.parametrize("skips", ["the checkpoint's", "Unsloth's own", "the architecture's"])
def test_layers_that_stay_in_16bit_count_as_16bit(tmp_path, monkeypatch, skips):
    from unsloth_zoo import peft_utils
    from unsloth_zoo.cpu import without_bitsandbytes as W
    import torch

    def need(path, packed, **kwargs):
        return W._nf4_load_bytes(path, torch.float32, packed, None, None, False, **kwargs)

    plain = _write(tmp_path / "plain")
    if skips == "the checkpoint's":
        quant = dict(BNB, llm_int8_skip_modules = ["lm_head", "model.layers.0.mlp"])
        got = need(_write(tmp_path / "packed", quantization_config = quant), True)
    elif skips == "Unsloth's own":
        monkeypatch.setattr(peft_utils, "SKIP_QUANTIZATION_MODULES", ["lm_head", "mlp"])
        got = need(plain, False)
        monkeypatch.undo()
    else:
        got = need(plain, False, architecture_skip_modules = lambda types: ["mlp"] if types == ["qwen3"] else [])
    mlp = 3 * _CONFIG["hidden_size"] * _CONFIG["intermediate_size"]
    # The largest quantized layer is then a query projection.
    largest = 2 * (_CONFIG["hidden_size"] * _CONFIG["intermediate_size"] - _CONFIG["hidden_size"] * 16)
    assert got - need(plain, False) == mlp * 4 - mlp * 9 // 16 - largest


def test_gpt2_projections_count_as_4bit(tmp_path):
    import torch
    import transformers
    from unsloth_zoo.cpu import without_bitsandbytes as W

    config = transformers.GPT2Config(vocab_size = 128, n_embd = 64, n_layer = 1, n_head = 4, n_positions = 64)
    config.save_pretrained(tmp_path)
    with torch.device("meta"):
        model = transformers.GPT2LMHeadModel(config)
    projections = [p.numel() for name, p in model.named_parameters() if ".c_" in name and p.dim() == 2]
    rest = sum(p.numel() for p in model.parameters()) - sum(projections)
    need = W._nf4_load_bytes(str(tmp_path), torch.float32, False, None, None, False) - W._LOAD_EXTRA
    assert len(projections) == 4 and need == sum(projections) * 9 // 16 + rest * 4 + 2 * max(projections)


def test_experts_that_the_checkpoint_holds_in_4bit_count_as_4bit(tmp_path, monkeypatch):
    import torch
    import transformers
    from unsloth_zoo.cpu import loader, without_bitsandbytes as W

    path = str(tmp_path / "moe")
    config = transformers.GptOssConfig(
        vocab_size = 128, hidden_size = 64, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 16, num_local_experts = 4, num_experts_per_tok = 2, pad_token_id = 0,
        layer_types = ["full_attention"])
    config.save_pretrained(path)
    with torch.device("meta"):
        model = transformers.AutoModelForCausalLM.from_config(config)
    stacks = sum(p.numel() for name, p in model.named_parameters() if ".experts." in name and p.dim() == 3)
    assert stacks
    key = "model.layers.0.mlp.experts.down_projs.0.weight"
    need = {}
    for state, keys in (("4-bit", [key, key + ".quant_state.bitsandbytes__nf4"]), ("16-bit", [key])):
        monkeypatch.setattr(loader, "_checkpoint_keys", lambda *a, keys = keys, **k: keys)
        need[state] = W._nf4_load_bytes(path, torch.float32, True, None, None, False)
        assert W._nf4_load_bytes(path, torch.float32, False, None, None, False) >= need[state]
    assert abs(need["16-bit"] - need["4-bit"] - stacks * (4 - 0.5625)) < 4
