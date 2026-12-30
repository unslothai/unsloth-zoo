# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""One GRPOConfig can serve several trials: what is written into it later must not reach the first trainer's loss."""

import collections
import os
import types

import pytest
import torch

import unsloth_zoo.rl_replacements as rr

SAMPLING = {"temperature": 0.7, "top_k": 20, "top_p": 0.9, "min_p": 0.05, "repetition_penalty": 1.1}
NEXT = {"temperature": 0.3, "top_k": 0, "top_p": 1.0, "min_p": None, "repetition_penalty": 1.0}
IDS = torch.tensor([[1, 2, 3, 4, 5, 6], [1, 2, 3, 6, 5, 4]])
MASK = torch.ones(2, 3, dtype = torch.long)
LOSS = {
    "vllm_importance_sampling_mode": "token_truncate",
    "vllm_importance_sampling_cap": 3.0,
    "vllm_importance_sampling_clip_max": 3.0,
    "vllm_importance_sampling_clip_min": None,
    "off_policy_mask_threshold": None,
    "top_entropy_quantile": 1.0,
    "use_adaptive_entropy": False,
}
NEXT_LOSS = {
    "vllm_importance_sampling_mode": "token_mask",
    "vllm_importance_sampling_cap": 1.1,
    "vllm_importance_sampling_clip_max": 1.1,
    "vllm_importance_sampling_clip_min": 0.9,
    "off_policy_mask_threshold": 0.5,
    "top_entropy_quantile": 0.2,
}


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(8, 8)
        self.lm_head = torch.nn.Linear(8, 8, bias = False)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask = None, logits_to_keep = 0, **kwargs):
        hidden = self.emb(input_ids)
        if logits_to_keep: hidden = hidden[:, -logits_to_keep:]
        # As Unsloth's models do for the GRPO loss.
        wants_hidden = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1"
        return types.SimpleNamespace(logits = hidden if wants_hidden else self.lm_head(hidden))


def _trainer(settings, own = True, model = None, **extra):
    """own = False: a trainer that keeps none of them, as TRL versions before these fields."""
    trainer = types.SimpleNamespace(
        args = types.SimpleNamespace(
            unsloth_grpo_mini_batch = 1, unsloth_logit_chunk_multiplier = 1, **settings,
        ),
        processing_class = types.SimpleNamespace(pad_token_id = 0),
        model = model,
        accelerator = types.SimpleNamespace(
            unwrap_model = lambda m, keep_fp32_wrapper = False: m, scaler = None, gather = lambda t: t,
        ),
        control = types.SimpleNamespace(should_evaluate = False),
        _metrics = {"train": collections.defaultdict(list), "eval": collections.defaultdict(list)},
        use_vllm = True, vllm_importance_sampling_correction = True, _autocast_dtype = None,
        beta = 0.0, loss_type = "grpo",
        get_off_policy_mask = lambda advantages, per_token_logps, sampling_per_token_logps, mask,
            off_policy_threshold: torch.zeros_like(advantages),
        get_high_entropy_mask = lambda entropies, mask, threshold: torch.zeros_like(mask),
        **extra,
    )
    if own: vars(trainer).update(settings)
    return trainer


def _loss_and_gradient(monkeypatch, trainer):
    for name, value in {"SEQ_PACKING": "0", "PREFIX_GROUPER": "0", "TRUNCATED_SUPPORT": "0"}.items():
        monkeypatch.setenv(f"UNSLOTH_GRPO_{name}", value)
    monkeypatch.setenv("UNSLOTH_RETURN_HIDDEN_STATES", "0")
    monkeypatch.delenv("UNSLOTH_GRPO_VLLM_IS_MODE", raising = False)
    logps = torch.full(MASK.shape, -1.0)
    out = rr.grpo_accumulated_loss(
        trainer, IDS, torch.ones_like(IDS), 3, MASK, torch.tensor([1.0, -1.0]), logps, None,
        loss_type = "grpo", sampling_per_token_logps = logps + torch.tensor([[-2.0, 0.5, 0.0], [1.0, -1.0, 0.2]]),
        epsilon_low = 0.2, epsilon_high = 0.2, max_completion_length = 3, temperature = 1.0,
        num_items_in_batch = None, current_gradient_accumulation_steps = 1, num_processes = 1,
    )
    out[0].sum().backward()
    return out[0].detach(), trainer.model.emb.weight.grad.clone()


@pytest.mark.parametrize("setting", NEXT_LOSS)
def test_the_loss_keeps_the_settings_of_its_trainer(monkeypatch, setting):
    # TRL < 0.28 has only the cap; later the clip limits replace it.
    settings = {**LOSS, "vllm_importance_sampling_clip_max": None} if setting.endswith("_cap") else LOSS

    def run(edit, own = True):
        torch.manual_seed(0)
        trainer = _trainer(settings, own = own, model = _Model().train())
        if edit: setattr(trainer.args, setting, NEXT_LOSS[setting])
        return _loss_and_gradient(monkeypatch, trainer)

    (loss, grad), (edited_loss, edited_grad), (_, config_grad) = run(False), run(True), run(True, own = False)
    assert torch.equal(edited_loss, loss) and torch.equal(edited_grad, grad)
    # The setting does matter, and a trainer that keeps none still reads the config.
    assert not torch.equal(config_grad, grad)


def test_the_scoring_keeps_the_truncation_of_its_rollouts():
    trainer = _trainer(SAMPLING)
    vars(trainer.args).update(NEXT)
    assert rr.grpo_sampling_support(trainer) == (20, 0.9, 0.05)
    assert rr._grpo_rollout_sampling_params(trainer, tuple(SAMPLING)) == SAMPLING
    assert rr.grpo_truncated_support_blockers(trainer) == ["repetition_penalty=1.1"]
    # The config still decides for a trainer that keeps nothing.
    old = _trainer(SAMPLING, own = False)
    vars(old.args).update(NEXT)
    assert rr.grpo_sampling_support(old) is None


def _generation(**settings):
    """What TRL >= 0.28 samples with."""
    model = types.SimpleNamespace(config = types.SimpleNamespace(image_token_id = 7, vision_start_token_id = 6))
    return types.SimpleNamespace(**{"model": model, "mode": "colocate", "generation_kwargs": {}, **SAMPLING, **settings})


def test_a_callback_that_edits_the_trainer_does_not_reach_trls_vllm_generation():
    trainer = _trainer(SAMPLING, vllm_generation = _generation())
    vars(trainer).update(NEXT)
    vars(trainer.args).update(NEXT)
    assert rr.grpo_sampling_support(trainer) == (20, 0.9, 0.05)
    # The loss divides by the edited temperature, vLLM still samples with the first one.
    assert rr.grpo_truncated_support_blockers(trainer) == [
        "repetition_penalty=1.1", "rollout temperature=0.7 != trainer temperature=0.3",
    ]


def test_the_overrides_of_the_rollouts_are_those_that_vllm_got():
    trainer = _trainer(SAMPLING)
    trainer.args.generation_kwargs = {"top_k": 5}
    assert rr.grpo_sampling_support(trainer) == (5, 0.9, 0.05)
    trainer.vllm_generation = _generation(generation_kwargs = {"top_k": 5})
    trainer.args.generation_kwargs = {"top_k": 9, "top_p": 0.5}
    assert rr.grpo_sampling_support(trainer) == (5, 0.9, 0.05)


def _bias(trainer):
    return rr._grpo_rollout_sampling_params(trainer, ("logit_bias",))["logit_bias"]


@pytest.mark.parametrize("trl_bias", [{7: -100}, {7: -100, 6: -100}])
def test_trls_own_image_token_ban_is_not_a_setting_of_the_user(trl_bias):
    trainer = _trainer(SAMPLING, vllm_generation = _generation(generation_kwargs = {"logit_bias": trl_bias}))
    trainer.args.generation_kwargs = None
    assert _bias(trainer) is None
    trainer.args.generation_kwargs = {"logit_bias": {3: 1.0}}  # for the next trial
    assert _bias(trainer) is None
    trainer.args.generation_kwargs = {"logit_bias": trl_bias}
    assert _bias(trainer) == trl_bias


@pytest.mark.parametrize("user_bias", [{3: 1.0}, {3: -100}, {7: -50}])
def test_the_bias_of_the_user_stays_when_the_next_trial_drops_it(user_bias):
    trainer = _trainer(SAMPLING, vllm_generation = _generation(generation_kwargs = {"logit_bias": user_bias}))
    trainer.args.generation_kwargs = {}
    assert _bias(trainer) == user_bias


@pytest.mark.parametrize("field, kept", [
    ("vllm_guided_decoding_regex", "guided_decoding_regex"),
    ("vllm_structured_outputs_regex", "structured_outputs_regex"),
])
@pytest.mark.parametrize("regex, edit", [("a+", None), (None, "a+")])
def test_a_regex_that_trl_keeps_under_another_name(field, kept, regex, edit):
    on_trainer = _trainer(SAMPLING, **{kept: regex})
    on_generation = _trainer(SAMPLING, vllm_generation = _generation(**{kept: regex}))
    for trainer in (on_trainer, on_generation):
        setattr(trainer.args, field, edit)
        assert rr._grpo_rollout_sampling_params(trainer, (field,)) == {field: regex}


def test_the_sampling_params_are_those_of_the_generate_wrapper():
    class Generation(types.SimpleNamespace):
        def generate(self): pass
    Generation.generate._unsloth_vllm_generation_lora_wrapped = True
    first, second = (types.SimpleNamespace(_set_kwargs = {"top_k": k}) for k in (3, 4))
    trainer = _trainer(SAMPLING, vllm_generation = Generation(
        **vars(_generation()), llm = types.SimpleNamespace(shared_weights = True), _unsloth_vllm_sampling_params = first,
    ))
    trainer.args.vllm_sampling_params = second
    trainer.args.vllm_mode = "server"
    assert rr.grpo_sampling_support(trainer) == (3, 0.9, 0.05)
    # Older Unsloth versions keep no copy.
    del trainer.vllm_generation._unsloth_vllm_sampling_params
    assert rr.grpo_sampling_support(trainer) == (4, 0.9, 0.05)
