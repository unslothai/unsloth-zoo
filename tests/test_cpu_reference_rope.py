# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU DPO / KTO / GRPO / RLOO implicit reference: TRL reloads the checkpoint's config, so RoPE scaling set at load
time (rope_scaling or Unsloth's automatic scaling) must be carried over from the policy, else the reference scores
with the checkpoint's rotary frequencies even with identical weights."""

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

_ROPES = {
    "linear": {"rope_type": "linear", "factor": 4.0},
    "yarn": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64},
    "llama3": {
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 16,
    },
    "dynamic": {"rope_type": "dynamic", "factor": 4.0},
}


def _llama(seed, rope = None):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 64,
    )
    if rope is not None:
        # Transformers 5 keeps the base inside rope_parameters; 4.x reads rope_scaling.
        if getattr(cfg, "rope_parameters", None) is not None:
            cfg.rope_parameters = {**cfg.rope_parameters, **rope}
        else:
            cfg.rope_scaling = dict(rope)
    torch.manual_seed(seed)
    return LlamaForCausalLM(cfg).eval()


def create_model_from_path(path, **kwargs):
    # TRL's reload of config._name_or_path: the checkpoint's own RoPE, different weights.
    return _llama(1)


class _PreferenceTrainer:
    def __init__(self, model, ref_model = None, args = None):
        self.model = model
        self.args = args
        self.is_deepspeed_enabled = self.is_fsdp_enabled = False
        self.ref_model = ref_model if ref_model is not None else create_model_from_path("checkpoint")


def _fields(model):
    return [
        repr(getattr(model.config, name, None))
        for name in ("rope_parameters", "rope_scaling", "rope_theta", "max_position_embeddings")
    ]


@pytest.mark.parametrize("precompute", [False, True])
@pytest.mark.parametrize("rope", sorted(_ROPES))
def test_cpu_implicit_reference_keeps_load_time_rope(rope, precompute):
    from unsloth_zoo.cpu.trainer import _patch_cpu_preference_reference

    cls = type("_Trainer", (_PreferenceTrainer,), {})
    _patch_cpu_preference_reference(cls)
    policy = _llama(0, _ROPES[rope])
    policy._unsloth_cpu_load_mode = "16bit"
    trainer = cls(policy, args = types.SimpleNamespace(precompute_ref_log_probs = precompute))
    ref = trainer.ref_model.eval()
    assert ref is not policy
    assert torch.equal(ref.model.rotary_emb.inv_freq, policy.model.rotary_emb.inv_freq)
    assert _fields(ref) == _fields(policy)
    if not precompute:
        # Identical weights and RoPE: step-0 reference scores equal the policy's. Longer than
        # max_position_embeddings, so dynamic scaling engages too.
        ids = torch.randint(0, 64, (1, 96), generator = torch.Generator().manual_seed(0))
        with torch.no_grad():
            assert torch.equal(ref(input_ids = ids).logits, policy(input_ids = ids).logits)


def test_cpu_reference_rope_untouched_when_it_matches_or_is_explicit():
    from unsloth_zoo.cpu.trainer import _patch_cpu_preference_reference

    cls = type("_Trainer", (_PreferenceTrainer,), {})
    _patch_cpu_preference_reference(cls)
    args = types.SimpleNamespace(precompute_ref_log_probs = False)
    policy = _llama(0)
    policy._unsloth_cpu_load_mode = "16bit"
    ref = cls(policy, args = args).ref_model
    assert ref.model.rotary_emb is not policy.model.rotary_emb
    # A reference the caller passed is theirs, RoPE included.
    scaled = _llama(0, _ROPES["linear"])
    scaled._unsloth_cpu_load_mode = "16bit"
    explicit = _llama(2)
    rotary = explicit.model.rotary_emb
    assert cls(scaled, ref_model = explicit, args = args).ref_model.model.rotary_emb is rotary
