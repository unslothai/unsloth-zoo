# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""past_key_values replacements must install over a 5.24 `cache` forward and receive `cache=`."""

import inspect

import pytest

from unsloth_zoo.temporary_patches import utils as U


def _stock_class():
    class Attention:
        def forward(self, hidden_states, position_embeddings, attention_mask, cache = None, **kwargs):
            raise AssertionError("stock forward must have been replaced")

    return Attention


def _replacement(seen):
    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values = None, **kwargs):
        seen.append((past_key_values, dict(kwargs)))
        return hidden_states

    return forward


@pytest.mark.parametrize("match_level", ["strict", "relaxed"])
def test_past_key_values_replacement_installs_over_stock_cache(match_level):
    cls, seen = _stock_class(), []
    assert U.patch_function(cls, "forward", _replacement(seen), match_level = match_level)
    assert list(inspect.signature(cls.forward).parameters)[4] == "cache"

    cache = object()
    assert cls().forward(1, 2, 3, cache = cache, use_cache = True) == 1
    assert cls().forward(1, 2, 3, cache) == 1  # positional
    assert cls().forward(1, 2, 3, past_key_values = cache) == 1  # Unsloth's own callers
    assert [s[0] for s in seen] == [cache, cache, cache]
    assert seen[0][1] == {"use_cache": True}, "cache= must not leak into **kwargs"


def test_patch_function_past_key_values_accepts_stock_cache():
    cls, seen = _stock_class(), []

    def singular(self, hidden_states, position_embeddings, attention_mask, past_key_value = None, **kwargs):
        raise AssertionError("singular variant must not be chosen")

    assert U.patch_function_past_key_values(cls, "forward", [singular, _replacement(seen)])
    cache = object()
    cls().forward(1, 2, 3, cache = cache)
    assert seen and seen[0][0] is cache


def test_older_stock_names_are_left_alone():
    class Attention:
        def forward(self, hidden_states, past_key_values = None, **kwargs):
            pass

    seen = []

    def forward(self, hidden_states, past_key_values = None, **kwargs):
        seen.append(past_key_values)

    assert U.patch_function(Attention, "forward", forward)
    assert Attention.forward is forward, "no adapter when stock still says past_key_values"


def test_cache_params_replacement_adapts_too():
    class Mixer:
        def forward(self, hidden_states, cache = None, attention_mask = None):
            pass

    seen = []

    def forward(self, hidden_states, cache_params = None, attention_mask = None):
        seen.append(cache_params)

    assert U.patch_function(Mixer, "forward", forward)
    cache = object()
    Mixer().forward(1, cache = cache)
    assert seen == [cache]


def test_cache_kwarg_name_and_output_cache():
    def new(self, x, cache = None, **kwargs):
        pass

    def old(self, x, past_key_values = None, **kwargs):
        pass

    def none(self, x):
        pass

    assert U.cache_kwarg_name(new) == "cache"
    assert U.cache_kwarg_name(old) == "past_key_values"
    assert U.cache_kwarg_name(none) == "past_key_values"
    assert U.output_cache({"cache": 1}) == 1
    assert U.output_cache({"past_key_values": 2}) == 2
    assert U.output_cache(None) is None


def test_process_return_uses_the_output_class_field_name():
    transformers = pytest.importorskip("transformers")
    from transformers.modeling_outputs import BaseModelOutputWithPast

    cache = object()
    out = U.process_return(BaseModelOutputWithPast, {"last_hidden_state": 1, "past_key_values": cache})
    assert U.output_cache(out) is cache
    assert out.past_key_values is cache


def _stash(cls):
    return vars(cls)[U._get_unique_storage_name(cls, "forward")]


@pytest.mark.parametrize("fullgraph", [None, False, True])
def test_every_load_keeps_the_library_forward_as_the_original(fullgraph, monkeypatch):
    # Ulysses context parallelism runs the kept forward: our own replacement there refused Gemma 3.
    monkeypatch.setattr(U, "UNSLOTH_COMPILE_DISABLE", False)
    cls = _stock_class()
    stock = cls.forward
    for _ in range(3):
        assert U.patch_function(cls, "forward", _replacement([]), fullgraph = fullgraph)
        assert _stash(cls) is stock
    assert U.restore_original(cls, "forward") and cls.forward is stock


def test_an_earlier_replacement_put_back_is_not_taken_for_the_library_forward():
    cls = _stock_class()
    stock = cls.forward
    assert U.patch_function(cls, "forward", _replacement([]))
    earlier = cls.forward
    assert U.patch_function(cls, "forward", _replacement([]))
    cls.forward = earlier
    assert U.patch_function(cls, "forward", _replacement([]))
    assert _stash(cls) is stock


def test_a_class_written_by_the_compiler_keeps_the_library_forward():
    cls = _stock_class()
    stock = cls.forward
    assert U.patch_function(cls, "forward", _replacement([]))

    def forward(self, hidden_states, position_embeddings, attention_mask, cache = None, **kwargs):
        return hidden_states

    written = type("Attention", (), {"forward": forward, "__module__": "unsloth_compiled_module_test"})
    assert U.patch_function(written, "forward", _replacement([]))
    assert _stash(written) is stock


def test_another_class_keeps_its_own_forward():
    first, second = _stock_class(), type("Other", (), {"forward": _stock_class().forward})
    stock = second.forward
    for cls in (first, second):
        assert U.patch_function(cls, "forward", _replacement([]))
    assert _stash(second) is stock


def test_gemma3_attention_keeps_the_transformers_forward(monkeypatch):
    modeling = pytest.importorskip("transformers.models.gemma3.modeling_gemma3")
    from unsloth_zoo.temporary_patches import gemma

    monkeypatch.setenv("UNSLOTH_MODEL_NAME", "gemma3")
    attention = modeling.Gemma3Attention
    monkeypatch.setattr(attention, "forward", attention.forward)
    for flag in ("0", "1", "0"):
        monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", flag)
        gemma.patch_Gemma3Attention()
        gemma.patch_Gemma3Attention_generic()
        kept = inspect.unwrap(_stash(attention))
        assert "ALL_ATTENTION_FUNCTIONS" in kept.__code__.co_names


def test_a_written_class_runs_the_library_forward_without_the_kernels_state():
    # The kernels package wraps transformers' forward and reads _kernel_funcs, which only its own __init__ sets.
    scope = {"inspect": inspect}
    source = (
        "import functools\n"
        "def wrap(forward):\n"
        "    @functools.wraps(forward)\n"
        "    def new_forward(self, *args, **kwargs):\n"
        "        self._kernel_funcs\n"
        "        return forward(self, *args, **kwargs)\n"
        "    return new_forward\n"
    )
    exec(compile(source, "/site-packages/kernels/layer.py", "exec"), scope)
    cls = _stock_class()
    cls.forward = scope["wrap"](lambda self, hidden_states, position_embeddings, attention_mask, cache = None, **kwargs: hidden_states)
    assert U.patch_function(cls, "forward", _replacement([]), match_level = "relaxed")
    written = type("Attention", (), {"forward": _replacement([]), "__module__": "unsloth_compiled_module_test"})
    assert U.patch_function(written, "forward", _replacement([]), match_level = "relaxed")
    assert _stash(written)(written(), 5, None, None) == 5


def test_every_compiled_loss_takes_targets_shifted_by_the_caller():
    from unsloth_zoo import compiler

    for template in (getattr(compiler, f"cross_entropy_replacement_{i}") for i in (1, 2, 3)):
        assert "shift_labels         = explicit_shift_labels is None" in template
