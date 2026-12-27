# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Dynamo must not compile weakref __setitem__: it exhausts the recompile budget."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unsloth_zoo import patching_utils as P  # noqa: E402


def test_every_weak_dictionary_writer_is_marked():
    marked = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("torch._dynamo.eval_frame.skip_code",
                      lambda code: marked.append(code))
        count = P.stop_compiling_weak_dictionary_writes()
    import weakref
    expected = {
        weakref.WeakKeyDictionary.__setitem__.__code__,
        weakref.WeakKeyDictionary.__delitem__.__code__,
        weakref.WeakValueDictionary.__setitem__.__code__,
        weakref.WeakValueDictionary.__delitem__.__code__,
    }
    assert count == 4
    assert set(marked) == expected


def test_the_marked_frames_are_never_compiled():
    """This check is weaker than it looks."""
    import weakref
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list

    class Key:
        pass

    assert P.stop_compiling_weak_dictionary_writes() == 4
    box, keys = weakref.WeakKeyDictionary(), [Key() for _ in range(3)]
    compiled = torch.compile(weakref.WeakKeyDictionary.__setitem__,
                             backend = "eager")
    for index, key in enumerate(keys):
        compiled(box, key, index)
    assert len(box) == 3, "the skipped frame did not run"
    for owner_name, method_name in P._WEAK_DICTIONARY_WRITERS:
        code = getattr(getattr(weakref, owner_name), method_name).__code__
        assert _debug_get_cache_entry_list(code) == []


def test_a_skipped_write_still_works():
    import weakref

    class Key:
        pass

    P.stop_compiling_weak_dictionary_writes()
    kept, box = Key(), weakref.WeakKeyDictionary()
    box[kept] = "value"
    assert box[kept] == "value"
    dropped = Key()
    box[dropped] = "gone"
    del box[dropped]
    assert len(box) == 1


def test_it_is_safe_to_call_twice():
    assert P.stop_compiling_weak_dictionary_writes() == 4
    assert P.stop_compiling_weak_dictionary_writes() == 4


def test_a_torch_without_the_accessor_is_not_an_error():
    with pytest.MonkeyPatch.context() as patch:
        patch.delattr("torch._dynamo.eval_frame.skip_code")
        assert P.stop_compiling_weak_dictionary_writes() == 0


def test_one_refusal_does_not_stop_the_others():
    refused = []

    def flaky(code):
        if not refused:
            refused.append(code)
            raise RuntimeError("no")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("torch._dynamo.eval_frame.skip_code", flaky)
        assert P.stop_compiling_weak_dictionary_writes() == 3


def test_a_missing_weak_dictionary_is_skipped_quietly():
    import weakref
    with pytest.MonkeyPatch.context() as patch:
        patch.delattr(weakref, "WeakValueDictionary")
        assert P.stop_compiling_weak_dictionary_writes() == 2


def test_patching_torch_compile_marks_them():
    called = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(P, "stop_compiling_weak_dictionary_writes",
                      lambda: called.append(True) or 4)
        P.patch_torch_compile()
    assert called == [True]
