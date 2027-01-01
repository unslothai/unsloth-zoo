# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""TRL sends pictures with token ids that hold all their picture tokens already: vLLM must not expand them once more."""

import functools
import sys
import types

import pytest

from unsloth_zoo import vllm_utils

PICTURE, START, END = 5, 6, 7


def _processor(monkeypatch):
    """vLLM's two steps with one picture token as the target: expand the next target, or find the full expansion."""
    class BaseMultiModalProcessor:
        calls = 0

        def _find_mm_placeholders(self, token_ids, updates):
            found, at = {}, 0
            for name, sizes in updates.items():
                for size in sizes:
                    full = [PICTURE] * size
                    at = next((i for i in range(at, len(token_ids)) if token_ids[i:i + size] == full), None)
                    if at is None: return found
                    found.setdefault(name, []).append((at, size))
                    at += size
            return found

        def _apply_prompt_updates(self, token_ids, updates):
            type(self).calls += 1
            out, left = [], [size for sizes in updates.values() for size in sizes]
            for token in token_ids:
                out += [PICTURE] * left.pop(0) if token == PICTURE and left else [token]
            return out, self._find_mm_placeholders(out, updates)

    module = types.ModuleType("vllm.multimodal.processing")
    module.BaseMultiModalProcessor = BaseMultiModalProcessor
    for name in ("vllm", "vllm.multimodal"): monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.multimodal.processing", module)
    return BaseMultiModalProcessor


def _prompt(*sizes):
    return [1] + [t for size in sizes for t in [START] + [PICTURE] * size + [END, 2]]


@pytest.mark.parametrize("sizes", [(4,), (4, 9), (1,)])
def test_expanded_prompt_stays_as_it_is(monkeypatch, sizes):
    processor = _processor(monkeypatch)
    updates = {"image": list(sizes)}
    if max(sizes) > 1: assert len(processor()._apply_prompt_updates(_prompt(*sizes), updates)[0]) > len(_prompt(*sizes))
    assert vllm_utils.patch_vllm_expanded_prompts()
    ids, places = processor()._apply_prompt_updates(_prompt(*sizes), updates)
    assert ids == _prompt(*sizes)
    assert places == processor()._apply_prompt_updates(_prompt(*[1] * len(sizes)), updates)[1]


def test_short_prompt_is_expanded_as_before(monkeypatch):
    processor = _processor(monkeypatch)
    assert vllm_utils.patch_vllm_expanded_prompts() and vllm_utils.patch_vllm_expanded_prompts()
    ids, places = processor()._apply_prompt_updates(_prompt(1, 1), {"image": [4, 9]})
    assert ids == _prompt(4, 9) and [size for _, size in places["image"]] == [4, 9]
    assert processor.calls == 1


def test_a_prompt_with_only_one_of_two_expanded_goes_to_vllm(monkeypatch):
    processor = _processor(monkeypatch)
    assert vllm_utils.patch_vllm_expanded_prompts()
    processor()._apply_prompt_updates(_prompt(4, 1), {"image": [4, 9]})
    assert processor.calls == 1


def test_a_method_that_vllm_wraps_itself_is_still_patched(monkeypatch):
    processor = _processor(monkeypatch)
    original = processor._apply_prompt_updates
    processor._apply_prompt_updates = functools.wraps(original)(lambda self, *args: original(self, *args))
    assert vllm_utils.patch_vllm_expanded_prompts()
    assert processor()._apply_prompt_updates(_prompt(4), {"image": [4]})[0] == _prompt(4)
    assert processor.calls == 0


def test_switch_leaves_vllm_alone(monkeypatch):
    processor = _processor(monkeypatch)
    monkeypatch.setenv("UNSLOTH_VLLM_KEEP_EXPANDED_PROMPTS", "0")
    before = processor._apply_prompt_updates
    assert not vllm_utils.patch_vllm_expanded_prompts()
    assert processor._apply_prompt_updates is before
