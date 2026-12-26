# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""monkeypatch.setattr on a torch config key puts the old value back: pytest >= 9.2 deleted the key instead, and every
later torch.compile in the same process failed (see _record_torch_config_values in conftest.py)."""

import pytest

pytest.importorskip("torch")
import torch._dynamo.config as dynamo_config
import torch._inductor.config as inductor_config


@pytest.mark.parametrize("target, name", [
    (dynamo_config, "capture_scalar_outputs"),
    (inductor_config, "max_autotune"),
    (inductor_config.triton, "cudagraphs"),
])
@pytest.mark.parametrize("before", [False, True])
def test_undo_restores_the_value(target, name, before):
    original = getattr(target, name)
    setattr(target, name, before)
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(target, name, not before)
            assert getattr(target, name) is (not before)
        assert getattr(target, name) is before
    finally:
        setattr(target, name, original)


def test_undo_restores_the_value_given_as_a_path():
    before = dynamo_config.capture_scalar_outputs
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("torch._dynamo.config.capture_scalar_outputs", not before)
        assert dynamo_config.capture_scalar_outputs is (not before)
    assert dynamo_config.capture_scalar_outputs is before


def test_other_targets_are_untouched():
    class Target:
        value = 1

    target = Target()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(target, "value", 2)
        with pytest.raises(AttributeError):
            patch.setattr(target, "absent", 2)
        with pytest.raises(AttributeError):
            patch.setattr(dynamo_config, "no_such_key", 2)
    assert target.value == 1
