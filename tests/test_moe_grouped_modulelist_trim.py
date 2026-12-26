# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_grouped_modulelist as ML

import test_moe_grouped_modulelist_lora as L  # noqa: E402  (pytest puts tests/ on sys.path)
import test_moe_grouped_modulelist_layout as LY  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (L.DEV == "cuda" and ML._grouped_mm_supported()),
    reason = "needs CUDA torch._grouped_mm",
)


def test_projection_lists_cached_and_follow_a_swap():
    model, blk = L.build("qwen3")
    L.enable(model, blk)
    x = torch.randn(1, 64, L.H, device = "cuda", dtype = L.DT)
    assert LY._engages(blk, x)
    first = blk.__dict__["_moe_projs"][3]
    assert LY._engages(blk, x)
    assert blk.__dict__["_moe_projs"][3] is first
    assert first.gate[5] is blk.experts[5].gate_proj and first.gate_up[11] is blk.experts[5].up_proj
    old = blk.experts[4].down_proj
    new = type(old).__new__(type(old))
    new.__dict__.update(old.__dict__)
    blk.experts[4].down_proj = new
    assert LY._engages(blk, x)
    assert blk.__dict__["_moe_projs"][3].down[4] is new


def test_projection_lists_spot_check_without_readiness_change():
    model, blk = L.build("qwen3")
    L.enable(model, blk)
    x = torch.randn(1, 64, L.H, device = "cuda", dtype = L.DT)
    assert LY._engages(blk, x)
    spec = blk._unsloth_moe_spec
    projs = ML._block_projs(blk, blk.experts, spec)
    blk.experts[-1]._modules["up_proj"] = blk.experts[0].up_proj   # entry untouched
    again = ML._block_projs(blk, blk.experts, spec)
    assert again is not projs and again.up[-1] is blk.experts[0].up_proj


def test_disable_drops_the_projection_lists():
    model, blk = L.build("qwen3")
    L.enable(model, blk)
    x = torch.randn(1, 64, L.H, device = "cuda", dtype = L.DT)
    assert LY._engages(blk, x)
    assert "_moe_projs" in blk.__dict__
    ML.disable_grouped_moe(model)
    assert "_moe_projs" not in blk.__dict__ and "_moe_ready" not in blk.__dict__


def test_compiled_forward_reads_the_live_projections():
    import copy
    model, blk = L.build("qwen3", base = "bf16", prefer_hf = False)
    L.enable(model, blk)
    x = torch.randn(1, 64, L.H, device = "cuda", dtype = L.DT)
    with torch.no_grad():
        stale = blk(x)[0]
    assert "_moe_projs" in blk.__dict__
    new = copy.deepcopy(blk.experts[4].down_proj)
    with torch.no_grad():
        new.lora_B["default"].weight.mul_(50)
    blk.experts[4].down_proj = new
    with torch.no_grad():
        eager = blk(x)[0]
        torch._dynamo.reset()
        compiled = torch.compile(blk.forward, fullgraph = True)(x)[0]
    swap = (eager - stale).abs().max().item()
    assert swap > 1, swap
    assert (compiled - eager).abs().max().item() < 0.02 * swap   # bf16 compile noise, not the old module
