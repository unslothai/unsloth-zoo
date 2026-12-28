# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

from unsloth_zoo import block_swap
from unsloth_zoo import block_swap_disk as disk
from unsloth_zoo.mxfp4_stacked_experts import Mxfp4StackedExperts

RAW = ("gate_up_blocks", "gate_up_scales", "down_blocks", "down_scales")


@pytest.fixture
def spilled(tmp_path, monkeypatch):
    if disk.disk_tier_reason() is not None:
        pytest.skip(reason = f"no disk tier here: {disk.disk_tier_reason()}")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(tmp_path))
    monkeypatch.setattr(disk, "_SPILL", [])
    module = Mxfp4StackedExperts(4, 64, 64, torch.nn.SiLU(), False, device = "cpu")
    torch.manual_seed(0)
    for p in module.parameters():
        p.data.random_(1, 255)
    real = {name: p.data.clone() for name, p in module.named_parameters()}
    block_swap._spill_layer_weights(module, set(), lambda first: first)
    return module, real


def test_a_spilled_stack_keeps_its_disk_reference_and_real_scales(spilled):
    module, real = spilled
    refs = {name: disk.disk_ref(p) for name, p in module.named_parameters()}
    module.finalize_packed()
    for name in ("gate_up", "down"):
        param, ref = getattr(module, f"{name}_proj"), refs[f"{name}_blocks"]
        assert ref is not None and disk.disk_ref(param) is ref
        assert torch.equal(param.mxfp4_scales, real[f"{name}_scales"])
        data, _owner = disk.read_bytes(ref.store, ref.offset, ref.nbytes)
        assert torch.equal(data.view(ref.shape), real[f"{name}_blocks"])


@pytest.mark.parametrize("bad", RAW[1:])
def test_a_stack_that_cannot_be_read_leaves_the_module_whole(spilled, bad):
    module, _ = spilled
    raw = dict(module._parameters)
    if bad.endswith("_scales"):
        ref = raw[bad]._unsloth_disk
        # The spill file ends before these bytes.
        raw[bad]._unsloth_disk = disk.DiskRef(
            ref.store, 1 << 40, ref.nbytes, ref.shape, ref.dtype, ref.placeholder)
    else:
        raw[bad].data = torch.ones_like(raw[bad])
    with pytest.raises((OSError, RuntimeError)):
        module.finalize()
    assert set(module._parameters) == set(raw) == set(RAW)
    assert all(module._parameters[name] is p for name, p in raw.items())
