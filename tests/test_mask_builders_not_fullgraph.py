# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import inspect

import pytest
import torch

from unsloth_zoo import compiler as compiler_module
from unsloth_zoo.compiler import (
    DISABLED_KEYWORDS,
    calls_mask_creation_function,
    get_mask_functions,
)

# Probed, not required: gemma4* are absent on older transformers.
_VISION_MASK_MODELS = ("gemma3", "gemma4", "gemma4_unified")


def _vision_mask_builder(model):
    try:
        module = __import__(
            f"transformers.models.{model}.modeling_{model}", fromlist=["_"]
        )
    except Exception:
        return None
    return getattr(module, "create_masks_for_vision_model", None)


def _installed_vision_mask_builders():
    found = {}
    for model in _VISION_MASK_MODELS:
        function = _vision_mask_builder(model)
        if function is not None:
            found[model] = function
    return found


def test_mask_factories_are_discoverable():
    factories = get_mask_functions()

    assert "create_causal_mask" in factories, (
        "transformers.masking_utils no longer exports create_causal_mask, so "
        "calls_mask_creation_function cannot recognise a mask builder and every "
        f"builder goes back to fullgraph = True. Found: {sorted(factories)}"
    )


@pytest.mark.parametrize("model", _VISION_MASK_MODELS)
def test_vision_mask_builders_are_not_compiled(model):
    function = _vision_mask_builder(model)
    if function is None:
        pytest.skip(f"transformers has no {model}.create_masks_for_vision_model")

    source = inspect.getsource(function)
    matched = calls_mask_creation_function(source)

    assert len(matched) != 0, (
        f"transformers.models.{model}.modeling_{model}.create_masks_for_vision_model "
        "calls a transformers.masking_utils factory, but the compiler does not see "
        "it, so the rewriter stamps @torch_compile_with_fallback(fullgraph = True, "
        "...) on it and the first vision generate dies with `Unsupported: "
        "Data-dependent branching` inside flex_attention_mask. The detector has "
        "drifted away from how upstream now spells the call."
    )


def test_a_defined_vision_mask_builder_is_always_resolved():
    defines = []
    for model in _VISION_MASK_MODELS:
        try:
            module = __import__(
                f"transformers.models.{model}.modeling_{model}", fromlist=["_"]
            )
            source = inspect.getsource(module)
        except Exception:
            continue
        if "def create_masks_for_vision_model" in source:
            defines.append(model)

    if len(defines) == 0:
        pytest.skip("this transformers defines no create_masks_for_vision_model")

    found = _installed_vision_mask_builders()

    assert sorted(found) == sorted(defines), (
        f"{sorted(defines)} define create_masks_for_vision_model but only "
        f"{sorted(found)} could be resolved by name, so the cases above skipped a "
        "builder that really is compiled. The lookup has drifted from upstream."
    )


def test_a_mask_builder_really_is_uncapturable_fullgraph():
    torch = pytest.importorskip("torch")
    gemma3 = pytest.importorskip("transformers.models.gemma3.modeling_gemma3")
    builder = getattr(gemma3, "create_masks_for_vision_model", None)
    if builder is None:
        pytest.skip("transformers has no gemma3.create_masks_for_vision_model")

    from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig

    config = Gemma3TextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        sliding_window=8,
    )
    config._attn_implementation = "flex_attention"

    length = 16
    inputs_embeds = torch.zeros(1, length, config.hidden_size)
    # A padded row makes `fast_all` False, taking the uncapturable branch.
    attention_mask = torch.ones(1, length, dtype=torch.long)
    attention_mask[:, -4:] = 0
    position_ids = torch.arange(length).unsqueeze(0)
    token_type_ids = torch.zeros(1, length, dtype=torch.long)
    token_type_ids[:, 4:8] = 1
    block_sequence_ids = gemma3.get_block_sequence_ids_for_mask(token_type_ids)

    kwargs = dict(
        config=config,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        past_key_values=None,
        position_ids=position_ids,
        block_sequence_ids=block_sequence_ids,
    )

    # Flex compiles create_block_mask and fails without triton, so skip.
    try:
        eager = builder(**kwargs)
    except Exception as exception:
        pytest.skip(f"platform cannot build a flex block mask: {type(exception).__name__}")
    assert set(eager) == {"full_attention", "sliding_attention"}

    # The break is a Dynamo tracing failure, so backend="eager" needs no inductor.
    torch._dynamo.reset()
    try:
        torch.compile(builder, fullgraph=True, dynamic=True, backend="eager")(**kwargs)
    except Exception as exception:
        assert len(calls_mask_creation_function(inspect.getsource(builder))) != 0, (
            "create_masks_for_vision_model cannot be traced with fullgraph = True "
            f"({type(exception).__name__}: "
            f"{str(exception).strip().splitlines()[0][:200]}), and the compiler does "
            "not exclude it, so it is compiled and Gemma3 vision generate crashes."
        )
    finally:
        torch._dynamo.reset()


def test_the_call_is_matched_whatever_its_arguments():
    drifted = "    full_mask = create_causal_mask(**mask_kwargs, block_sequence_ids=ids)\n"
    original = "    full_mask = create_causal_mask(**mask_kwargs)\n"
    split = "    mask = create_causal_mask(\n        **mask_kwargs,\n    )\n"
    spaced = "    mask = create_causal_mask (**mask_kwargs)\n"

    for source in (drifted, original, split, spaced):
        assert calls_mask_creation_function(source) == ["create_causal_mask"], source

    assert original not in "".join(DISABLED_KEYWORDS), (
        "the spelling-sensitive literal is back in DISABLED_KEYWORDS; it silently "
        "stops matching the moment upstream adds a keyword argument"
    )


def test_unrelated_sources_are_not_matched():
    assert calls_mask_creation_function("    m = self.create_causal_mask(x)\n") == []
    assert calls_mask_creation_function("    m = utils.create_causal_mask(x)\n") == []
    assert calls_mask_creation_function("    m = my_create_causal_mask(x)\n") == []
    assert calls_mask_creation_function('    """See create_causal_mask."""\n') == []
    assert calls_mask_creation_function("    x = create_causal_mask\n") == []


@pytest.mark.parametrize(
    "name", ["rotate_half", "apply_rotary_pos_emb", "eager_attention_forward"]
)
def test_ordinary_lifted_functions_still_compile(name):
    gemma3 = pytest.importorskip("transformers.models.gemma3.modeling_gemma3")
    function = getattr(gemma3, name, None)
    if function is None:
        pytest.skip(f"transformers has no gemma3.{name}")

    if isinstance(function, torch.nn.Module):
        # transformers 5.25+ with `kernels`: a hub `Func` module around the plain function.
        function = inspect.getclosurevars(type(function).forward).nonlocals.get("func", function)
    assert calls_mask_creation_function(inspect.getsource(function)) == []


def test_disable_compile_functions_outranks_the_mask_rule():
    source = inspect.getsource(compiler_module)

    # Listed names must skip this branch so the disable branch below is reached.
    assert "if not bad and module not in disable_compile_functions:" in source, (
        "the copy loop applies the mask rule to names in DISABLE_COMPILE_FUNCTIONS, "
        "so such a function is emitted bare instead of with "
        "@torch.compiler.disable(recursive = False) and can be inlined into a "
        "compiled caller"
    )

    fixup = source.index("_mask_builders = calls_mask_creation_function(")
    window = source[fixup:fixup + 400]
    assert window.index("if module in disable_compile_functions:") < window.index(
        "elif len(_mask_builders) != 0:"
    ), "the signature-fixup loop tests the mask rule before DISABLE_COMPILE_FUNCTIONS"


def test_both_standalone_emit_sites_consult_the_detector():
    source = inspect.getsource(compiler_module)

    assert source.count("calls_mask_creation_function(") == 3, (
        "expected one definition plus the two standalone-function emit sites in "
        "unsloth_compile_transformers (the signature-fixup loop and the copy loop); "
        "a site that stopped consulting the detector will stamp "
        "@torch_compile_with_fallback(fullgraph = True, ...) on a mask builder again"
    )
