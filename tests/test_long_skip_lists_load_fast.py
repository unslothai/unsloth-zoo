# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""A 4-bit config that names hundreds of 16-bit modules must not compile its patterns again for every module."""

import functools
import re
import sys

import pytest

quantizers_utils = pytest.importorskip("transformers.quantizers.quantizers_utils")
if not hasattr(quantizers_utils, "should_convert_module"):
    pytest.skip(reason = "transformers 4.x has no should_convert_module", allow_module_level = True)

PARTS = ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate", "mlp.gate_proj", "mlp.experts", "mlp.shared_expert.up_proj", "router.proj")
NAMES = [f"model.layers.{i}.{part}" for i in range(60) for part in PARTS] + ["model", "lm_head", "model.visual.blocks.0.attn.qkv", "model.a+b", "model.x[0].y"]
LONG = [f"model.layers.{i}.{part}" for i in range(60) for part in PARTS[1:6]]


def _transformers_own():
    function = quantizers_utils.should_convert_module
    while hasattr(function, "_original_should_convert_module"):
        function = function._original_should_convert_module
    if function.__module__ != quantizers_utils.__name__:
        function = next(c.cell_contents for c in function.__closure__ if getattr(c.cell_contents, "__module__", "") == quantizers_utils.__name__ and callable(c.cell_contents))
    return function


@pytest.fixture
def convert(monkeypatch):
    from unsloth_zoo.quantization_skip_names import patch_should_convert_module
    own = _transformers_own()
    monkeypatch.setattr(quantizers_utils, "should_convert_module", own)
    bnb = sys.modules.get("transformers.integrations.bitsandbytes")
    if bnb is not None and hasattr(bnb, "should_convert_module"):
        monkeypatch.setattr(bnb, "should_convert_module", bnb.should_convert_module)
    patch_should_convert_module()
    return quantizers_utils.should_convert_module, own


def _before(own, name, patterns):
    skipped = any(
        re.match(f"{key}\\.", name) or re.match(f"{key}", name) or name.endswith(key) or f".{key}." in f".{name}."
        for key in patterns
    )
    return not skipped and own(name, patterns)


@pytest.mark.parametrize("patterns", [
    ["lm_head", "router", "mlp.gate"],
    [r"model\.layers\.1.*mlp", "visual", "a|b"],
    [r"model\.layers\.(1|2)\.", r"(?:lm)_head"],
    LONG,
    LONG + [r"model\.layers\.5\d\..*", "visual|lm_head"],
    ["a+b", "x[0].y", "model.layers.1", "lm_head$"],
    LONG + ["a+b", "x[0].y", r"(?:lm)_head", r"model\.(?=visual)"],
], ids = ["names", "regexes", "groups", "long", "long_with_regexes", "special", "long_with_special"])
def test_same_modules_stay_in_16bit(convert, patterns):
    new, own = convert
    want = [_before(own, name, patterns) for name in NAMES[::7] + NAMES[-10:]]
    assert [new(name, patterns) for name in NAMES[::7] + NAMES[-10:]] == want
    assert True in want and False in want


def _answer(function, *args):
    try:
        return function(*args)
    except re.error as error:
        return type(error), str(error)


@pytest.mark.parametrize("key", ["*lm_head", "(lm_head", "lm_head[", "lm_head\\", "(?i)LM_HEAD"])
@pytest.mark.parametrize("names", [[], LONG], ids = ["short", "long"])
def test_an_invalid_regex_raises_as_before(convert, names, key):
    new, own = convert
    for name in ("model.other", "lm_head", "model.layers.0.mlp.gate"):
        assert _answer(new, name, names + [key]) == _answer(_before, own, name, names + [key])


def test_a_second_pass_compiles_nothing(convert, monkeypatch):
    new, _ = convert
    assert len(LONG) == 300
    [new(name, LONG) for name in NAMES[:20]]
    compiler = getattr(re, "_compiler", None) or sys.modules["sre_compile"]
    compiled, compile_ = [], compiler.compile
    monkeypatch.setattr(compiler, "compile", lambda *a, **k: compiled.append(a[0]) or compile_(*a, **k))
    [new(name, LONG) for name in NAMES]
    assert compiled == []


@pytest.mark.parametrize("wraps", [False, True])
def test_a_wrapper_with_other_names_is_still_asked(monkeypatch, convert, wraps):
    _, own = convert
    from unsloth_zoo.quantization_skip_names import patch_should_convert_module

    def wrapper(name, patterns = None):
        return name != "model.aliased" and own(name, patterns)

    if wraps:
        wrapper = functools.wraps(own)(wrapper)
    wrapper._original_should_convert_module = own
    monkeypatch.setattr(quantizers_utils, "should_convert_module", wrapper)
    patch_should_convert_module()
    assert not quantizers_utils.should_convert_module("model.aliased", LONG)
    assert quantizers_utils.should_convert_module("model.other", LONG)
