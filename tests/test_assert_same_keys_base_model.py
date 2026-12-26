# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""base_model.model raises on Phi-3 and Phi-4-mini (PR 95)."""
import pytest
import torch
import torch.nn as nn

from unsloth_zoo.saving_utils import assert_same_keys, find_lora_base_model


class _Cfg:
    tie_word_embeddings = False


class _BaseNoModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4, bias=False)
        self.config = _Cfg()


class _PeftLikeNoInnerModel(nn.Module):

    def __init__(self, base):
        super().__init__()
        self.base_model = base


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4, bias=False)
        self.config = _Cfg()


class _LoraModel(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.model = inner


class _PeftLike(nn.Module):
    def __init__(self, lora):
        super().__init__()
        self.base_model = lora


def test_assert_same_keys_survives_peft_base_without_model():
    base = _BaseNoModel()
    model = _PeftLikeNoInnerModel(base)
    assert find_lora_base_model(model) is base
    new_state_dict = dict(base.state_dict())
    assert_same_keys(model, new_state_dict)


def test_assert_same_keys_normal_peft_layout_unchanged():
    inner = _Inner()
    model = _PeftLike(_LoraModel(inner))
    assert find_lora_base_model(model) is inner
    assert_same_keys(model, dict(inner.state_dict()))


def test_assert_same_keys_still_detects_real_mismatch():
    inner = _Inner()
    model = _PeftLike(_LoraModel(inner))
    bad = dict(inner.state_dict())
    bad["not_a_real.weight"] = inner.linear.weight
    with pytest.raises(RuntimeError):
        assert_same_keys(model, bad)
