# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The patches run at every model load: a patch that wraps its own wrapper ends in a RecursionError after enough loads."""

import importlib
import importlib.util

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


def _functions(owner, names):
    return [getattr(getattr(owner, name), "__func__", getattr(owner, name)) for name in names]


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
    patches = [
        "temporary_patches.moe_utils_bnb4bit.patch_peft_param_wrapper_4bit_expert_shape",
        "temporary_patches.moe_utils_bnb4bit.patch_peft_param_wrapper_merge_4bit",
        "temporary_patches.mxfp4.patch_peft_param_wrapper_mxfp4",
        "temporary_patches.moe_utils_fp8.patch_peft_param_wrapper_fp4_expert_shape",
    ]
    _call(*patches)
    before = _functions(wrapper, names)
    _call(*patches)
    _call(*reversed(patches))
    assert _functions(wrapper, names) == before
    marks = "_unsloth_4bit_expert_patched", "_unsloth_mxfp4_patched", "_unsloth_fp4_expert_patched"
    assert all(getattr(wrapper.get_param, mark, False) for mark in marks)


def test_the_gemma4_audio_patch_applies_once():
    if importlib.util.find_spec("transformers.models.gemma4") is None:
        pytest.skip("this Transformers has no Gemma 4")
    from transformers.models.gemma4 import modeling_gemma4

    if not hasattr(modeling_gemma4, "Gemma4AudioAttention"):
        pytest.skip("no Gemma4AudioAttention")
    _call("temporary_patches.gemma4.patch_Gemma4AudioAttention")
    before = modeling_gemma4.Gemma4AudioAttention.forward
    _call("temporary_patches.gemma4.patch_Gemma4AudioAttention")
    assert modeling_gemma4.Gemma4AudioAttention.forward is before
