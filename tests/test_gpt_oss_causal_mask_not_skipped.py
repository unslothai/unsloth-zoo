# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The flex skip keys on the training flag: requires_grad is set at inference too."""
import os
import sys
import types

import pytest
import torch

# Warm lazy imports (bitsandbytes.nn too) at collection: conftest blames the first toucher.
for _warm in ("transformers.models.gpt_oss.modeling_gpt_oss", "bitsandbytes.nn"):
    try:
        __import__(_warm)
    except Exception:
        pass


@pytest.fixture
def wrapper(monkeypatch):
    pytest.importorskip("transformers.masking_utils")
    import transformers.masking_utils as masking_utils

    monkeypatch.setenv("UNSLOTH_MODEL_NAME", "unsloth/gpt-oss-20b")
    monkeypatch.setenv("UNSLOTH_ENABLE_FLEX_ATTENTION", "1")
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)

    from unsloth_zoo.temporary_patches import gpt_oss

    if gpt_oss.UNSLOTH_COMPILE_DISABLE:
        pytest.skip("patch_GptOssModel is inert under UNSLOTH_COMPILE_DISABLE")
    # Without a GPU the package lacks these two names; the patch imports them, the mask wrapper never calls them.
    import unsloth_zoo.flex_attention as flex
    for name in ("is_flex_attention_decoding", "flex_attention_with_sink_decoding"):
        if not hasattr(flex, name): monkeypatch.setattr(flex, name, None, raising = False)

    calls = []

    def factory(*args, **kwargs):
        cfg = kwargs.get("config", None)
        if cfg is None:
            cfg = next((a for a in args if hasattr(a, "_attn_implementation")), None)
        # Record the value now: the wrapper restores the setting after the call.
        calls.append({
            "kwargs": kwargs,
            "attn_implementation": getattr(cfg, "_attn_implementation", None),
        })
        return "DENSE_MASK"

    import transformers.generation.utils as generation_utils
    import transformers.models.gpt_oss.modeling_gpt_oss as modeling

    # Snapshot all names, else later forwards hit `factory`.
    touched = [
        (masking_utils, "create_causal_mask"),
        (masking_utils, "create_sliding_window_causal_mask"),
        (masking_utils, "create_masks_for_generate"),
        (masking_utils, "_old_create_causal_mask"),
        (masking_utils, "_old_create_sliding_window_causal_mask"),
        (masking_utils, "__patched_causal_mask__"),
        (generation_utils, "create_masks_for_generate"),
        (modeling, "create_causal_mask"),
        (modeling, "create_sliding_window_causal_mask"),
    ]
    _MISSING = object()
    snapshot = [(obj, name, getattr(obj, name, _MISSING)) for obj, name in touched]
    # Read __dict__: getattr returns an inherited forward, and restoring it would define one.
    forward_before = modeling.GptOssModel.__dict__.get("forward", _MISSING)

    def restore():
        for obj, name, value in snapshot:
            if value is _MISSING:
                if hasattr(obj, name):
                    delattr(obj, name)
            else:
                setattr(obj, name, value)
        if forward_before is _MISSING:
            if "forward" in modeling.GptOssModel.__dict__:
                delattr(modeling.GptOssModel, "forward")
        else:
            modeling.GptOssModel.forward = forward_before

    for name in ("__patched_causal_mask__", "_old_create_causal_mask",
                 "_old_create_sliding_window_causal_mask"):
        if hasattr(masking_utils, name):
            delattr(masking_utils, name)
    masking_utils.create_causal_mask = factory
    masking_utils.create_sliding_window_causal_mask = factory
    masking_utils.create_masks_for_generate = factory
    generation_utils.create_masks_for_generate = factory

    try:
        gpt_oss.patch_GptOssModel()
        live = masking_utils.create_causal_mask
        if live is factory:
            pytest.skip("patch_GptOssModel declined to install (model gate or import)")
        yield types.SimpleNamespace(fn = live, calls = calls)
    finally:
        restore()


def _config(attn_implementation, training = None):
    cfg = types.SimpleNamespace()
    cfg._attn_implementation = attn_implementation
    if training is not None:
        from unsloth_zoo.temporary_patches.gpt_oss import _TRAINING_FLAG_ATTR
        setattr(cfg, _TRAINING_FLAG_ATTR, training)
    return cfg


@pytest.fixture
def flex_installed(monkeypatch):
    from unsloth_zoo.temporary_patches import gpt_oss
    monkeypatch.setattr(gpt_oss, "_GPT_OSS_FLEX_SINK_ATTENTION_INSTALLED", True)


@pytest.fixture
def flex_absent(monkeypatch):
    from unsloth_zoo.temporary_patches import gpt_oss
    monkeypatch.setattr(gpt_oss, "_GPT_OSS_FLEX_SINK_ATTENTION_INSTALLED", False)


def _embeds(requires_grad):
    x = torch.zeros(1, 4, 8, dtype = torch.float32)
    x.requires_grad_(requires_grad)
    return x


def test_eager_inference_gets_a_real_mask(wrapper, flex_installed):
    with torch.enable_grad():
        got = wrapper.fn(
            config = _config("eager", training = False),
            input_embeds = _embeds(True),
            attention_mask = None,
        )
    assert got == "DENSE_MASK"
    assert wrapper.calls, "the factory must actually be called"


def test_eager_inference_without_grad_gets_a_real_mask(wrapper, flex_installed):
    with torch.no_grad():
        got = wrapper.fn(
            config = _config("eager", training = False),
            input_embeds = _embeds(False),
            attention_mask = None,
        )
    assert got == "DENSE_MASK"


def test_flex_training_still_skips_the_dense_mask(wrapper, flex_installed):
    with torch.enable_grad():
        got = wrapper.fn(
            config = _config("flex_attention", training = True),
            input_embeds = _embeds(True),
            attention_mask = "RAW_2D_MASK",
        )
    assert got == "RAW_2D_MASK"
    assert not wrapper.calls


def test_eager_config_training_still_skips_when_flex_will_run(wrapper, flex_installed):
    with torch.enable_grad():
        got = wrapper.fn(
            config = _config("eager", training = True),
            input_embeds = _embeds(True),
            attention_mask = "RAW_2D_MASK",
        )
    assert got == "RAW_2D_MASK"
    assert not wrapper.calls


def test_training_builds_the_mask_when_the_flex_forward_is_absent(wrapper, flex_absent):
    with torch.enable_grad():
        got = wrapper.fn(
            config = _config("eager", training = True),
            input_embeds = _embeds(True),
            attention_mask = None,
        )
    assert got == "DENSE_MASK"


def test_flex_training_builds_the_mask_when_the_flex_forward_is_absent(wrapper, flex_absent):
    """Stock flex attention takes causality from this factory's mask."""
    with torch.enable_grad():
        got = wrapper.fn(
            config = _config("flex_attention", training = True),
            input_embeds = _embeds(True),
            attention_mask = torch.ones(2, 4, dtype = torch.int64),
        )
    assert got == "DENSE_MASK"


def test_grad_enabled_inference_gets_a_mask(wrapper, flex_installed):
    with torch.enable_grad():
        got = wrapper.fn(
            config = _config("eager", training = False),
            input_embeds = _embeds(True),
            attention_mask = None,
        )
    assert got == "DENSE_MASK"


def test_flex_inference_under_no_grad_builds_the_mask(wrapper, flex_installed):
    with torch.no_grad():
        got = wrapper.fn(
            config = _config("flex_attention", training = False),
            input_embeds = _embeds(True),
            attention_mask = None,
        )
    assert got == "DENSE_MASK"


def test_flex_config_is_swapped_to_eager_while_building(wrapper):
    cfg = _config("flex_attention", training = False)
    with torch.no_grad():
        wrapper.fn(config = cfg, input_embeds = _embeds(False), attention_mask = None)
    assert wrapper.calls[-1]["attn_implementation"] == "eager", "swapped for the call"
    assert cfg._attn_implementation == "flex_attention", "and restored afterwards"


def test_no_config_still_builds_a_mask(wrapper, flex_absent):
    with torch.enable_grad():
        got = wrapper.fn(input_embeds = _embeds(True), attention_mask = None)
    assert got == "DENSE_MASK"


def test_fallback_guess_applies_only_without_a_recorded_flag(wrapper, flex_installed):
    with torch.no_grad():
        assert wrapper.fn(config = _config("flex_attention"),
                          input_embeds = _embeds(True), attention_mask = None) == "DENSE_MASK"
    with torch.enable_grad():
        assert wrapper.fn(config = _config("flex_attention"),
                          input_embeds = _embeds(True),
                          attention_mask = "RAW_2D_MASK") == "RAW_2D_MASK"


@pytest.mark.parametrize("model_type", ["", "qwen3_vl_text"])
def test_another_model_of_the_process_builds_its_own_mask(wrapper, flex_installed, model_type):
    cfg = _config("flex_attention")
    cfg.model_type = model_type
    with torch.enable_grad():
        got = wrapper.fn(config = cfg, input_embeds = _embeds(True), attention_mask = "RAW_2D_MASK")
    assert got == "DENSE_MASK"
    assert wrapper.calls[-1]["attn_implementation"] == "flex_attention", "its own attention backend is kept"


@pytest.mark.parametrize("model_type, training", [("gpt_oss", None), ("gpt_oss", True), ("gpt_oss_variant", True)])
def test_gpt_oss_and_models_built_on_it_still_skip(wrapper, flex_installed, model_type, training):
    cfg = _config("flex_attention", training = training)
    cfg.model_type = model_type
    with torch.enable_grad():
        got = wrapper.fn(config = cfg, input_embeds = _embeds(True), attention_mask = "RAW_2D_MASK")
    assert got == "RAW_2D_MASK"


def test_positional_embeds_are_recognised(wrapper, flex_installed):
    with torch.enable_grad():
        got = wrapper.fn(_config("eager", training = False), _embeds(True))
    assert got == "DENSE_MASK"


def test_model_forward_drops_the_mask_only_when_the_flex_forward_is_installed():
    import ast
    import inspect
    import textwrap

    from unsloth_zoo.temporary_patches import gpt_oss

    source = inspect.getsource(gpt_oss.patch_GptOssModel)
    tree = ast.parse(textwrap.dedent(source))

    drops = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        assigns_none = any(
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value is None
            and any(getattr(t, "id", None) == "attention_mask" for t in stmt.targets)
            for stmt in node.body
        )
        if assigns_none:
            drops.append(node)

    assert drops, "expected the training mask drop in patch_GptOssModel"
    for node in drops:
        names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
        assert "_GPT_OSS_FLEX_SINK_ATTENTION_INSTALLED" in names, (
            "the model-level mask drop must require the patched attention forward, "
            f"but its condition is {ast.unparse(node.test)}"
        )
