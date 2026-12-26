# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import warnings

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

RANK, HIDDEN = 4, 8


def _lora_module(wrapped=False):
    module = nn.Linear(HIDDEN, HIDDEN)
    if wrapped:                     # adapters held as modules, not arrays
        module.lora_a = nn.Linear(HIDDEN, RANK)
        module.lora_b = nn.Linear(RANK, HIDDEN)
    else:
        module.lora_a = mx.zeros((HIDDEN, RANK))
        module.lora_b = mx.zeros((RANK, HIDDEN))
    return module


def _model(names, wrapped=False):
    model = type("M", (nn.Module,), {})()
    for name in names:
        setattr(model, name, _lora_module(wrapped))
    return model


def _checkpoint(tmp_path, names, wrapped=False):
    path = tmp_path / "adapters.safetensors"
    suffix = ".weight" if wrapped else ""
    mx.save_safetensors(str(path), {
        f"{name}.{leaf}{suffix}": mx.zeros((HIDDEN, RANK) if leaf == "lora_a"
                                           else (RANK, HIDDEN))
        for name in names for leaf in ("lora_a", "lora_b")})
    return str(path)


def _warn_on(model, path):
    from unsloth_zoo.mlx.trainer import _warn_resume_adapter_mismatch
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_resume_adapter_mismatch(model, path)
    return [str(w.message) for w in caught]


# Module-held adapters sit at q_proj.lora_a.weight.
@pytest.mark.parametrize("wrapped", [False, True],
                         ids=["adapters as arrays", "adapters as modules"])
def test_a_checkpoint_covering_every_module_is_silent(tmp_path, wrapped):
    names = ["q_proj", "o_proj"]
    assert _warn_on(_model(names, wrapped),
                    _checkpoint(tmp_path, names, wrapped)) == []


def test_a_narrower_checkpoint_names_what_it_does_not_cover(tmp_path):
    path = _checkpoint(tmp_path, ["q_proj"])
    said = _warn_on(_model(["q_proj", "in_proj_qkv", "out_proj"]), path)
    assert len(said) == 1
    assert "2 of the LoRA modules" in said[0]
    assert "in_proj_qkv" in said[0] and "out_proj" in said[0]
    assert "q_proj" not in said[0].split("for example")[1]


def test_a_missing_checkpoint_is_not_an_error(tmp_path):
    assert _warn_on(_model(["q_proj"]), str(tmp_path / "absent.safetensors")) == []
