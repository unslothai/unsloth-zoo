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
    "llama_linear": ("llama", {"rope_type": "linear", "factor": 4.0}),
    "llama_yarn": ("llama", {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64}),
    "llama_llama3": (
        "llama",
        {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 16,
        },
    ),
    "llama_dynamic": ("llama", {"rope_type": "dynamic", "factor": 4.0}),
    "qwen3_linear": ("qwen3", {"rope_type": "linear", "factor": 4.0}),
    # Transformers 5 keeps Gemma 3's frequencies per layer type (sliding_attention_inv_freq / full_attention_inv_freq).
    "gemma3_yarn": ("gemma3", {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64}),
    "gemma3_vlm_yarn": ("gemma3_vlm", {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64}),
}


def _with_rope(cfg, rope):
    params = getattr(cfg, "rope_parameters", None)
    if isinstance(params, dict) and "full_attention" in params:
        cfg.rope_parameters = {**params, "full_attention": {**params["full_attention"], **rope}}
    elif params is not None:
        # Transformers 5 keeps the base inside rope_parameters.
        cfg.rope_parameters = {**params, **rope}
    else:
        cfg.rope_scaling = dict(rope)


def _model(seed, case = "llama_linear", scaled = True):
    import transformers

    family, rope = _ROPES[case]
    size = dict(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
    )
    if family == "llama":
        cfg = transformers.LlamaConfig(**size)
        cls = transformers.LlamaForCausalLM
    elif family == "qwen3":
        cfg = transformers.Qwen3Config(head_dim = 8, **size)
        cls = transformers.Qwen3ForCausalLM
    else:
        cfg = transformers.Gemma3TextConfig(
            head_dim = 8, sliding_window = 16, layer_types = ["sliding_attention", "full_attention"], **size
        )
        cls = transformers.Gemma3ForCausalLM
    if scaled:
        _with_rope(cfg, rope)
    if family == "gemma3_vlm":
        cfg = transformers.Gemma3Config(
            text_config = cfg.to_dict(),
            vision_config = dict(
                hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
                image_size = 28, patch_size = 14,
            ),
            mm_tokens_per_image = 4,
        )
        cls = transformers.Gemma3ForConditionalGeneration
    torch.manual_seed(seed)
    return cls(cfg).eval()


def _frequencies(model):
    return {
        f"{name}.{key}": value
        for name, module in model.named_modules()
        for key, value in module._buffers.items()
        if "inv_freq" in key
    }


def _fields(model):
    configs = [model.config, model.config.get_text_config()]
    return [
        repr(getattr(config, name, None))
        for config in configs
        for name in (
            "rope_parameters", "rope_scaling", "rope_theta", "max_position_embeddings", "original_max_position_embeddings",
        )
    ]


def _assert_same_rope(reference, policy):
    ours, theirs = _frequencies(reference), _frequencies(policy)
    assert ours.keys() == theirs.keys() and ours
    assert all(torch.equal(ours[k], theirs[k]) for k in ours)
    assert _fields(reference) == _fields(policy)
    # Longer than max_position_embeddings, so dynamic scaling engages too.
    ids = torch.randint(5, 64, (1, 96), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.equal(reference(input_ids = ids).logits, policy(input_ids = ids).logits)


def create_model_from_path(case):
    # TRL's reload of config._name_or_path: the checkpoint's own RoPE, different weights.
    return _model(1, case, scaled = False)


class _PreferenceTrainer:
    checkpoint = "llama_linear"

    def __init__(self, model, ref_model = None, args = None):
        self.model = model
        self.args = args
        self.is_deepspeed_enabled = self.is_fsdp_enabled = False
        self.ref_model = ref_model if ref_model is not None else create_model_from_path(self.checkpoint)


def _trainer_class(case):
    from unsloth_zoo.cpu.trainer import _patch_cpu_preference_reference

    cls = type("_Trainer", (_PreferenceTrainer,), {"checkpoint": case})
    _patch_cpu_preference_reference(cls)
    return cls


@pytest.mark.parametrize("precompute", [False, True])
@pytest.mark.parametrize("case", sorted(_ROPES))
def test_cpu_implicit_reference_keeps_load_time_rope(case, precompute):
    cls = _trainer_class(case)
    policy = _model(0, case)
    policy._unsloth_cpu_load_mode = "16bit"
    ref = cls(policy, args = types.SimpleNamespace(precompute_ref_log_probs = precompute)).ref_model.eval()
    assert ref is not policy
    if precompute:
        # No weight copy here (TRL scores the dataset once); the RoPE still has to match.
        assert _fields(ref) == _fields(policy)
        assert all(torch.equal(a, b) for a, b in zip(_frequencies(ref).values(), _frequencies(policy).values()))
    else:
        _assert_same_rope(ref, policy)


def test_cpu_reference_rope_untouched_when_it_matches_or_is_explicit():
    cls = _trainer_class("llama_linear")
    args = types.SimpleNamespace(precompute_ref_log_probs = False)
    policy = _model(0, scaled = False)
    policy._unsloth_cpu_load_mode = "16bit"
    ref = cls(policy, args = args).ref_model
    assert ref.model.rotary_emb is not policy.model.rotary_emb
    # A reference the caller passed is theirs, RoPE included.
    scaled = _model(0)
    scaled._unsloth_cpu_load_mode = "16bit"
    explicit = _model(2, scaled = False)
    rotary = explicit.model.rotary_emb
    assert cls(scaled, ref_model = explicit, args = args).ref_model.model.rotary_emb is rotary
