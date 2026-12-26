# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

IS_FIX = True

from unsloth_zoo.temporary_patches import utils as U  # noqa: E402

LABEL = "SimMod"

DISABLE_MSG = (
    "Skip calling `torch.compiler.disable()`d function\n"
    "  Explanation: Skip calling function "
    "`<function requires_grad_for_gradient_checkpointing.<locals>."
    "requires_grad_pre_hook at 0x7f00>` since it was wrapped with "
    "`torch.compiler.disable` (reason: None)\n"
    "  Hint: Remove the `torch.compiler.disable` call"
)
OLD_DISABLE_MSG = (
    "call torch._dynamo.disable() wrapped function "
    "<function requires_grad_pre_hook at 0x7f00>"
)


@pytest.fixture(autouse=True)
def _clean_label_state():
    """The eager latch is process-global and keyed by label, so clear it between tests."""
    sets = (U._LATCHED_EAGER_LABELS, U._PENDING_EAGER_LABELS,
            U._RECENT_EAGER_LABELS, U._COMPILED_OK_LABELS)
    for s in sets:
        s.discard(LABEL)
    packed = U._PACKED_COMPILED_IN_CHECKPOINT
    raised = getattr(U, "_RAISED_INSIDE_CHECKPOINT", False)
    U._PACKED_COMPILED_IN_CHECKPOINT = False
    U._RAISED_INSIDE_CHECKPOINT = False
    yield
    for s in sets:
        s.discard(LABEL)
    U._PACKED_COMPILED_IN_CHECKPOINT = packed
    U._RAISED_INSIDE_CHECKPOINT = raised


def _unsupported(msg):
    import torch._dynamo.exc as exc
    cls = getattr(exc, "Unsupported", None)
    if cls is None:
        pytest.skip("this torch has no torch._dynamo.exc.Unsupported")
    try:
        return cls(msg)
    except Exception:
        pytest.skip("Unsupported cannot be constructed on this torch")


def _wrap(compiled, eager=None, label=LABEL):
    eager = eager or (lambda *a, **k: "eager")
    return U._fall_back_to_eager_on_recompile_limit(compiled, eager, label)


def _raiser(msg=DISABLE_MSG):
    def compiled(*a, **k):
        raise _unsupported(msg)
    return compiled


def test_disabled_hook_outside_any_checkpoint_still_falls_back_to_eager():
    assert _wrap(_raiser())() == "eager"


def test_first_call_refusal_inside_checkpoint_still_falls_back():
    """Nothing compiled was packed under this label, so eager pack and recompute agree."""
    U._PACKED_COMPILED_IN_CHECKPOINT = True
    assert LABEL not in U._COMPILED_OK_LABELS
    assert _wrap(_raiser())() == "eager"


def test_old_torch_message_signature_also_falls_back():
    """torch < 2.7 words this message differently."""
    assert _wrap(_raiser(OLD_DISABLE_MSG))() == "eager"


def test_an_unrelated_graph_break_still_raises():
    with pytest.raises(Exception):
        _wrap(_raiser("Unsupported: something else entirely"))()


def test_refusal_after_compiling_ok_inside_a_live_region():
    U._COMPILED_OK_LABELS.add(LABEL)
    U._PACKED_COMPILED_IN_CHECKPOINT = True
    w = _wrap(_raiser())
    if IS_FIX:
        with pytest.raises(Exception):
            w()
        assert U._RAISED_INSIDE_CHECKPOINT is True
    else:
        assert w() == "eager"
        assert U._RAISED_INSIDE_CHECKPOINT is False


def test_fix_records_the_latch_in_the_global_label_sets():
    _wrap(_raiser())()
    if IS_FIX:
        assert LABEL in U._LATCHED_EAGER_LABELS
        assert LABEL in U._RECENT_EAGER_LABELS
    else:
        assert LABEL not in U._LATCHED_EAGER_LABELS


def test_a_new_wrapper_with_a_latched_label_starts_eager():
    _wrap(_raiser())()
    second = _wrap(lambda *a, **k: "compiled-should-not-run")
    if IS_FIX:
        assert second() == "eager"
    else:
        assert second() == "compiled-should-not-run"



def test_only_this_label_latches_not_every_borrower():
    other = "SimOther"
    for s in (U._LATCHED_EAGER_LABELS, U._RECENT_EAGER_LABELS):
        s.discard(other)
    try:
        other_wrapper = _wrap(lambda *a, **k: "compiled", label=other)
        _wrap(_raiser())()
        assert other not in U._LATCHED_EAGER_LABELS
        assert other_wrapper() == "compiled"
    finally:
        for s in (U._LATCHED_EAGER_LABELS, U._RECENT_EAGER_LABELS,
                  U._COMPILED_OK_LABELS):
            s.discard(other)



def test_marker_is_restored_to_what_it_was():
    U._PACKED_COMPILED_IN_CHECKPOINT = False
    _wrap(_raiser())()
    assert U._PACKED_COMPILED_IN_CHECKPOINT is False


def test_marker_true_is_preserved_when_no_raise_happens():
    U._PACKED_COMPILED_IN_CHECKPOINT = True
    _wrap(_raiser())()
    assert U._PACKED_COMPILED_IN_CHECKPOINT is True


def test_backend_refusal_arm_still_behaves():
    import torch

    class _BackendFail(Exception):
        pass

    def compiled(*a, **k):
        raise torch._dynamo.exc.BackendCompilerFailed(
            lambda: None, _BackendFail("inductor said no")
        ) if hasattr(torch._dynamo.exc, "BackendCompilerFailed") else _BackendFail("no")

    try:
        out = _wrap(compiled)()
    except Exception:
        pytest.skip("this torch does not expose the backend failure shape used here")
    assert out == "eager"



def test_changed_path_has_no_platform_or_device_branch():
    import inspect
    src = inspect.getsource(U._fall_back_to_eager_on_recompile_limit)
    start = src.find("def _give_up_at_compile_time")
    if start == -1:
        pytest.skip("main tree has no _give_up_at_compile_time")
    body = src[start:src.find("def _is_backend_refusal_we_handle", start)]
    for token in ("sys.platform", "platform.system", "cuda", "hip", "mps", "darwin", "win32"):
        assert token not in body, f"{token} appeared in the shared give-up path"


def test_conservative_when_another_region_packed_compiled_this_step():
    U._COMPILED_OK_LABELS.add(LABEL)
    U._PACKED_COMPILED_IN_CHECKPOINT = True
    w = _wrap(_raiser())
    if IS_FIX:
        with pytest.raises(Exception):
            w()
    else:
        assert w() == "eager"
