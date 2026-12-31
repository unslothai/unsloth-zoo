# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The patches run at every model load: a patch that wraps its own wrapper ends in a RecursionError after enough loads."""

import functools
import importlib
import importlib.util
import inspect
import itertools

import pytest

pytest.importorskip("transformers")


def _param_wrapper():
    layer = pytest.importorskip("peft.tuners.lora.layer")
    if not hasattr(layer, "ParamWrapper"):
        pytest.skip("this PEFT has no ParamWrapper")
    return layer.ParamWrapper


def _call(*names):
    for name in names:
        module, _, function = name.rpartition(".")
        getattr(importlib.import_module("unsloth_zoo." + module), function)()


def _foreign(function):
    """Another library's wrapper: wraps() copies our marks onto it."""
    return functools.wraps(function)(lambda *args: function(*args))


def _depth(function):
    cells = [cell.cell_contents for cell in function.__closure__ or ()]
    return 1 + max((_depth(value) for value in cells if inspect.isfunction(value)), default = 0)


def _functions(owner, names):
    return [getattr(getattr(owner, name), "__func__", getattr(owner, name)) for name in names]


GET_PARAM = {
    "temporary_patches.moe_utils_bnb4bit.patch_peft_param_wrapper_4bit_expert_shape": "_unsloth_4bit_expert_patched",
    "temporary_patches.mxfp4.patch_peft_param_wrapper_mxfp4": "_unsloth_mxfp4_patched",
    "temporary_patches.moe_utils_fp8.patch_peft_param_wrapper_fp4_expert_shape": "_unsloth_fp4_expert_patched",
}


def test_the_tokenizer_and_config_patches_apply_once():
    from transformers import configuration_utils
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    config = getattr(configuration_utils, "PreTrainedConfig", None) or configuration_utils.PretrainedConfig
    patches = "temporary_patches.misc.patch_tokenizer_convert_added_tokens", "patching_utils.patch_to_dict"
    _call(*patches)
    owners = (PreTrainedTokenizerBase, ["convert_added_tokens"]), (config, ["to_dict", "to_diff_dict"])
    before = [_functions(*owner) for owner in owners]
    _call(*patches)
    assert [_functions(*owner) for owner in owners] == before
    token = PreTrainedTokenizerBase.convert_added_tokens({"content": "<a>"})
    assert type(token).__name__ == "AddedToken" and token.content == "<a>"


def test_a_tokenizer_loads_after_many_model_loads(tmp_path):
    from tokenizers import Tokenizer, models
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    vocab = Tokenizer(models.WordLevel({"a": 0, "<unk>": 1}, unk_token = "<unk>"))
    PreTrainedTokenizerFast(tokenizer_object = vocab, unk_token = "<unk>").save_pretrained(tmp_path)
    for _ in range(400):
        _call("temporary_patches.misc.patch_tokenizer_convert_added_tokens")
    assert AutoTokenizer.from_pretrained(tmp_path).convert_tokens_to_ids("a") == 0


def test_the_expert_lora_patches_apply_once():
    wrapper = _param_wrapper()
    names = ["get_param", "merge", "unmerge"]
    patches = [*GET_PARAM, "temporary_patches.moe_utils_bnb4bit.patch_peft_param_wrapper_merge_4bit"]
    _call(*patches)
    before = _functions(wrapper, names)
    _call(*patches)
    _call(*reversed(patches))
    assert _functions(wrapper, names) == before
    assert all(hasattr(wrapper.get_param, mark) for mark in GET_PARAM.values())


@pytest.mark.parametrize("order", list(itertools.permutations(GET_PARAM)))
def test_every_expert_lora_patch_runs_in_any_order(monkeypatch, order):
    wrapper = _param_wrapper()
    for name in ("merge", "unmerge"):
        monkeypatch.setattr(wrapper, name, getattr(wrapper, name))
    stock = inspect.unwrap(wrapper.get_param)
    for _ in range(2):
        monkeypatch.setattr(wrapper, "get_param", stock)
        for patch in order:
            assert not hasattr(wrapper.get_param, GET_PARAM[patch])
            _call(patch)
            assert hasattr(wrapper.get_param, GET_PARAM[patch])
            wrapper.get_param = _foreign(wrapper.get_param)


def test_the_pixtral_patch_picks_up_the_compiled_rotary_function(monkeypatch):
    modeling = pytest.importorskip("transformers.models.pixtral.modeling_pixtral")

    def compiled(*args, **kwargs):
        raise AssertionError

    _call("temporary_patches.pixtral.patch_PixtralAttention")
    monkeypatch.setattr(modeling, "apply_rotary_pos_emb", compiled)
    _call("temporary_patches.pixtral.patch_PixtralAttention")
    full = inspect.getclosurevars(modeling.PixtralAttention.forward).nonlocals["_full_forward"]
    assert inspect.getclosurevars(full).nonlocals["apply_rotary_pos_emb"] is compiled
    monkeypatch.undo()
    _call("temporary_patches.pixtral.patch_PixtralAttention")


def test_the_config_patch_returns_after_the_original_is_put_back(monkeypatch):
    import torch
    from transformers import configuration_utils

    config = getattr(configuration_utils, "PreTrainedConfig", None) or configuration_utils.PretrainedConfig
    for name in ("to_dict", "to_diff_dict"):
        monkeypatch.setattr(config, name, inspect.unwrap(getattr(config, name)))
    _call("patching_utils.patch_to_dict")
    value = config()
    value.some_dtype = torch.float16
    assert value.to_dict()["some_dtype"] == value.to_diff_dict()["some_dtype"] == "float16"


@pytest.mark.parametrize("patch, model, owner, name", [
    ("gemma4.patch_Gemma4AudioAttention", "gemma4", "Gemma4AudioAttention", "forward"),
    ("pixtral.patch_PixtralAttention", "pixtral", "PixtralAttention", "forward"),
    ("ministral.patch_MinistralModel_forward", "ministral", "MinistralModel", "forward"),
    ("misc.patch_modernbert_attention_mask", "modernbert", "ModernBertModel", "_update_attention_mask"),
])
def test_the_model_patches_apply_once(patch, model, owner, name):
    module = f"transformers.models.{model}"
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"this Transformers has no {model}")
    owner = getattr(importlib.import_module(f"{module}.modeling_{model}"), owner)
    if not hasattr(owner, name):
        pytest.skip(f"this Transformers has no {owner.__name__}.{name}")
    _call("temporary_patches." + patch)
    before = getattr(owner, name)
    assert "unsloth_zoo" in before.__code__.co_filename
    _call("temporary_patches." + patch)
    assert _depth(getattr(owner, name)) == _depth(before)
