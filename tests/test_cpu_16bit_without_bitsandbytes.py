# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""load_in_4bit = True on a CPU where unsloth stands in for a missing bitsandbytes (Linux and Mac): 16-bit weights
wherever they fit, as before there was a stand-in; 4-bit only where loading stopped."""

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


def _load(monkeypatch, path, ram, shim = True, platform = "linux", ranks = 1, **env):
    """(is a 4-bit config passed, what loads, printed lines)."""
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
        m.setattr(loader, "cpu_bnb_4bit_supported", lambda: True)
        m.setattr(loader, "available_ram", lambda: ram)
        m.setattr(loader, "_multi_process", lambda: ranks > 1)
        m.setattr(loader, "_print", printed.append)
        with pytest.raises(_Captured):
            loader.FastCPUModel.from_pretrained(path, load_in_4bit = True)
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


@pytest.mark.parametrize("other", [dict(shim = False), dict(platform = "win32"), dict(UNSLOTH_BNB_SHIM = "1")])
def test_the_package_windows_and_a_forced_stand_in_keep_the_quarter_rule(tmp_path, monkeypatch, other):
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


def test_every_rank_loads_the_same_weights(tmp_path, monkeypatch):
    path = _write(tmp_path)
    size = _bytes(path)
    assert not _load(monkeypatch, path, 2 * size, ranks = 2)[0]
    with pytest.raises(RuntimeError, match = "UNSLOTH_CPU_LOAD_IN_4BIT=1"):
        _load(monkeypatch, path, size // 2, ranks = 2)
    assert _load(monkeypatch, path, size // 2, ranks = 2, UNSLOTH_CPU_LOAD_IN_4BIT = "1")[0]
