# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""output_router_logits / router_aux_loss_coef given to from_pretrained reach a nested text config too."""

import pytest
import torch
import transformers

NESTED = {
    "qwen3_5_moe": "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
    "qwen3_vl_moe": "hf-internal-testing/tiny-random-Qwen3VLMoeForConditionalGeneration",
}
FLAT = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"


def _load(repo, **options):
    from unsloth_zoo.cpu.loader import FastCPUModel
    options = dict(load_in_4bit = False, dtype = torch.float32, max_seq_length = 128, **options)
    return FastCPUModel.from_pretrained(repo, **options)[0]


def _config(repo):
    try:
        config = transformers.AutoConfig.from_pretrained(repo)
    except (KeyError, ValueError):
        pytest.skip("this transformers version does not have the model")
    if not hasattr(config.get_text_config(), "output_router_logits"):
        pytest.skip("this transformers version has no router loss for the model")
    return config


def _check(model, coef):
    config = model.config.get_text_config()
    assert config.output_router_logits is True
    assert config.router_aux_loss_coef == coef
    ids = torch.arange(5, 17)[None]
    with torch.no_grad():
        on = model(input_ids = ids, labels = ids)
        off = model(input_ids = ids, labels = ids, output_router_logits = False)
    assert float(on.aux_loss) > 0
    assert float(on.loss - off.loss) == pytest.approx(coef * float(on.aux_loss), abs = 1e-4)


@pytest.mark.parametrize("coef", [0.02, 0])
@pytest.mark.parametrize("repo", [FLAT, *NESTED.values()], ids = ["qwen3_moe", *NESTED])
def test_the_options_reach_the_model(repo, coef):
    _config(repo)
    model = _load(repo, output_router_logits = True, router_aux_loss_coef = coef)
    _check(model, coef)


def test_other_settings_still_reach_a_nested_config():
    repo = NESTED["qwen3_vl_moe"]
    _config(repo)
    model = _load(repo, output_router_logits = True, image_token_id = 7)
    assert model.config.image_token_id == 7


@pytest.mark.parametrize("repo", [FLAT, *NESTED.values()], ids = ["qwen3_moe", *NESTED])
def test_the_options_beside_a_config_leave_the_callers_config_alone(repo):
    config = _config(repo)
    before = config.to_dict()
    model = _load(repo, config = config, output_router_logits = True, router_aux_loss_coef = 0.02)
    _check(model, 0.02)
    assert config.to_dict() == before


@pytest.mark.parametrize("repo", [FLAT, NESTED["qwen3_vl_moe"]], ids = ["qwen3_moe", "qwen3_vl_moe"])
def test_none_means_the_value_of_the_checkpoint(repo):
    want = _config(repo).get_text_config()
    got = _load(repo, output_router_logits = None, router_aux_loss_coef = None).config.get_text_config()
    for name in ("output_router_logits", "router_aux_loss_coef"):
        assert getattr(got, name, None) == getattr(want, name, None)


def test_an_option_the_model_lacks_is_named():
    with pytest.raises(TypeError, match = "`router_aux_loss_coef` cannot be set for glm4_moe"):
        _load("trl-internal-testing/tiny-Glm4MoeForCausalLM", router_aux_loss_coef = 0.02)
