# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import inspect
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _raise_logits_error(*a, **k):
    raise NotImplementedError("Unsloth: Logits are empty from 2024.11 onwards.")


def _return_none(*a, **k):
    return None


class EmptyLogits:

    def raise_getattr_error(self, attr):
        return _return_none if attr == "to" else _raise_logits_error

    __getitem__ = _raise_logits_error
    __getattr__ = raise_getattr_error


@pytest.fixture(autouse = True)
def _pin_the_accelerate_device(monkeypatch):
    """PartialState is process-global; a dirty real dict breaks a later Accelerator()."""
    state = pytest.importorskip("accelerate.state")
    monkeypatch.setattr(state.PartialState, "_shared_state", {"device": torch.device("cpu")})


@pytest.fixture(scope="module")
def patched():
    trl_utils = pytest.importorskip("trl.trainer.utils")
    import trl.trainer.sft_trainer as sft
    from unsloth_zoo.temporary_patches.misc import patch_trl_entropy_from_logits

    # entropy_from_logits needs trl 0.20.0+; pyproject allows >= 0.18.2.
    original = getattr(trl_utils, "entropy_from_logits", None)
    if original is None:
        pytest.skip("this trl predates entropy_from_logits (added in 0.20.0)")
    # Unwrap __wrapped__, or the control calls the patched wrapper and finds no bug.
    while getattr(original, "_unsloth_patched", False) and \
            getattr(original, "__wrapped__", None) is not None:
        original = original.__wrapped__
    patch_trl_entropy_from_logits()
    yield trl_utils, sft, original
    trl_utils.entropy_from_logits = original
    sft.entropy_from_logits = original


def test_the_unsloth_sentinel_no_longer_raises(patched):
    trl_utils, _, _ = patched
    assert float(trl_utils.entropy_from_logits(EmptyLogits())) == 0.0


def test_the_unpatched_call_really_does_raise(patched):
    _, _, original = patched
    with pytest.raises(Exception):
        original(EmptyLogits())


@pytest.mark.parametrize("logits", [None, torch.randn(0, 7), torch.randn(5)])
def test_other_unusable_logits_degrade_too(patched, logits):
    trl_utils, _, _ = patched
    assert float(trl_utils.entropy_from_logits(logits)) == 0.0


def test_the_result_broadcasts_the_way_the_caller_uses_it(patched):
    trl_utils, _, _ = patched
    e = trl_utils.entropy_from_logits(EmptyLogits())
    mask = torch.ones(2, 5)
    assert float(torch.sum(e * mask) / mask.sum()) == 0.0
    assert float(torch.mean(e)) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "no accelerator to land on")
def test_the_fallback_lands_on_the_accelerate_device(patched, monkeypatch):
    """NCCL rejects a CPU scalar in gather_for_metrics."""
    trl_utils, _, _ = patched
    state = pytest.importorskip("accelerate.state")
    monkeypatch.setitem(state.PartialState._shared_state, "device", torch.device("cuda", 0))
    e = trl_utils.entropy_from_logits(EmptyLogits())
    assert e.device.type == "cuda"
    assert torch.mean(e).device.type == "cuda"
    mask = torch.ones(2, 5, device = "cuda")
    assert (torch.sum(e * mask) / mask.sum()).device.type == "cuda"


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "no accelerator to land on")
def test_a_cpu_sentinel_tensor_does_not_drag_the_scalar_to_cpu(patched, monkeypatch):
    trl_utils, _, _ = patched
    state = pytest.importorskip("accelerate.state")
    monkeypatch.setitem(state.PartialState._shared_state, "device", torch.device("cuda", 0))
    assert trl_utils.entropy_from_logits(torch.empty(0)).device.type == "cuda"


def test_a_cpu_sentinel_tensor_stays_on_cpu_for_a_cpu_run(patched, monkeypatch):
    trl_utils, _, _ = patched
    state = pytest.importorskip("accelerate.state")
    monkeypatch.setitem(state.PartialState._shared_state, "device", torch.device("cpu"))
    assert trl_utils.entropy_from_logits(torch.empty(0)).device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "no accelerator to land on")
def test_the_fallback_follows_the_logits_device(patched):
    trl_utils, _, _ = patched
    empty = torch.empty(0, 7, device = "cuda")
    assert trl_utils.entropy_from_logits(empty).device == empty.device


def test_the_fallback_stays_on_cpu_for_a_cpu_run(patched, monkeypatch):
    trl_utils, _, _ = patched
    state = pytest.importorskip("accelerate.state")
    monkeypatch.setitem(state.PartialState._shared_state, "device", torch.device("cpu"))
    assert trl_utils.entropy_from_logits(EmptyLogits()).device.type == "cpu"


def test_real_logits_are_untouched(patched):
    trl_utils, _, original = patched
    logits = torch.randn(2, 5, 11)
    assert torch.allclose(trl_utils.entropy_from_logits(logits), original(logits))


def test_a_genuine_error_still_raises(patched):
    trl_utils, _, _ = patched
    with pytest.raises(Exception):
        trl_utils.entropy_from_logits("not logits at all")


def test_it_patches_the_module_the_caller_actually_reads(patched):
    trl_utils, sft, _ = patched
    assert getattr(trl_utils.entropy_from_logits, "_unsloth_patched", False)
    if not hasattr(sft, "entropy_from_logits"):
        # trl 1.15 uses its fused LM head and no longer imports the helper.
        assert "entropy_from_logits" not in inspect.getsource(sft.SFTTrainer.compute_loss)
        pytest.skip("this trl's SFTTrainer does not call entropy_from_logits")
    assert getattr(sft.entropy_from_logits, "_unsloth_patched", False)


def test_applying_it_twice_does_not_stack(patched):
    from unsloth_zoo.temporary_patches.misc import patch_trl_entropy_from_logits
    trl_utils, _, _ = patched
    once = trl_utils.entropy_from_logits
    patch_trl_entropy_from_logits()
    assert trl_utils.entropy_from_logits is once


def test_it_is_registered(patched):
    from unsloth_zoo.temporary_patches.common import TEMPORARY_PATCHES
    assert any(getattr(f, "__name__", "") == "patch_trl_entropy_from_logits"
               for f in TEMPORARY_PATCHES)


def _src():
    return (ROOT / "unsloth_zoo" / "temporary_patches" / "misc.py").read_text(encoding="utf-8")


def test_detection_is_on_the_object_not_the_message():
    src = _src()
    i = src.index("def patch_trl_entropy_from_logits")
    body = src[i:src.index('TEMPORARY_PATCHES.append(patch_trl_entropy_from_logits)', i)]
    assert 'type(logits).__name__ == "EmptyLogits"' in body
    assert body.index("def _unusable") < body.index("except TypeError")


def test_the_backstop_stays_narrow():
    src = _src()
    i = src.index("def patch_trl_entropy_from_logits")
    body = src[i:src.index('TEMPORARY_PATCHES.append(patch_trl_entropy_from_logits)', i)]
    assert '"iteration over a 0-d tensor" not in str(e)' in body
    assert "raise" in body


def test_the_logger_is_imported():
    import unsloth_zoo.temporary_patches.misc as misc
    assert hasattr(misc, "logger")
    assert hasattr(misc, "functools")


def test_the_warning_says_how_to_get_the_real_number():
    src = _src()
    i = src.index("def patch_trl_entropy_from_logits")
    assert "UNSLOTH_RETURN_LOGITS=1" in src[i:src.index('TEMPORARY_PATCHES.append(patch_trl_entropy_from_logits)', i)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
