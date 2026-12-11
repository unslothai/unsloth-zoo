# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""gpt-oss NF4 grouped QLoRA: the expert LoRA goes through moe_lora_fold (base + s (x @ A) @ B, fp32 accumulate, one
rounding) where the Triton grouped policy takes the base GEMM. The fold keeps a LoRA delta far below half a bf16 ulp of
the base output, which the separated sum (base rounded first) drops; UNSLOTH_MOE_LORA_FOLD=0 restores the separated
path; output and grads match the per-expert loop."""
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level = True)
pytest.importorskip("bitsandbytes")
pytest.importorskip("peft")

from test_gpt_oss_grouped_qlora import H, _Experts, _lora_wrap, _rel, _routing, _run, needs_grouped_mm

from unsloth_zoo.temporary_patches import gpt_oss_grouped_qlora as gq
from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
from unsloth_zoo.temporary_patches import moe_utils as mu

needs_triton_mma = pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] < 8 or mg.triton is None or mu._GROUPED_MM_TRITON_OP is None,
    reason = "the fold runs on the Triton grouped GEMM (sm80+)",
)


@pytest.fixture
def triton_on(monkeypatch):
    # Every arch's policy then sends the base GEMM to Triton, so the fold applies regardless of the row limits.
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    mu._TRITON_GROUPED_MM_POLICY.clear()
    yield
    mu._TRITON_GROUPED_MM_POLICY.clear()


def _counts():
    return dict(gq.FOLD_STATS), dict(mg.LORA_CALLS)


@needs_grouped_mm
@needs_triton_mma
@pytest.mark.parametrize("fold", ["1", "0"])
def test_fold_engages_and_matches_the_loop(fold, triton_on, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", fold)
    ex = _lora_wrap(_Experts(True)).train()
    T = 96
    x = torch.randn(1, T, H, device = "cuda", dtype = torch.bfloat16)
    idx, w = _routing(T)
    ref_out, ref_g, _ = _run(ex, x, idx, w, False, monkeypatch)
    fs0, lc0 = _counts()
    out, g, calls = _run(ex, x, idx, w, True, monkeypatch)
    fs1, lc1 = _counts()
    assert calls["forward_lora"] == 1
    folded = fs1["folded"] - fs0["folded"]
    kernel = (lc1["fold"] - lc0["fold"]) + (lc1["accumulate"] - lc0["accumulate"])
    if fold == "1":
        assert folded == 2 and kernel >= 2          # gate_up and down; forward (+ dX in backward)
    else:
        assert folded == 0 and kernel == 0
    assert _rel(out, ref_out) < 2e-2
    for n in ref_g:
        assert _rel(g[n], ref_g[n]) <= 0.05 + 1e-6, (n, _rel(g[n], ref_g[n]))


@needs_grouped_mm
@needs_triton_mma
def test_fold_keeps_a_sub_ulp_lora_delta(triton_on, monkeypatch):
    """gate_up lora_B one early Adam step away from 0 (down LoRA off): the gate_up sum rounds in bf16 for a bf16 input,
    so the separated path (base rounded first) loses most of the delta that the fold (one rounding) keeps."""
    T = 192
    x = torch.randn(1, T, H, device = "cuda", dtype = torch.bfloat16)
    idx, w = _routing(T)

    def outputs(fold):
        monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", fold)
        torch.manual_seed(0)
        ex = _lora_wrap(_Experts(True)).train()
        with torch.no_grad():
            for name, p in ex.named_parameters():
                if "lora_B" in name:
                    p.copy_(torch.sign(torch.randn_like(p)) * 2e-4 if "gate_up" in name else torch.zeros_like(p))
        on, _, _ = _run(ex, x, idx, w, True, monkeypatch)
        with torch.no_grad():
            for name, p in ex.named_parameters():
                if "lora_B" in name:
                    p.zero_()
        off, _, _ = _run(ex, x, idx, w, True, monkeypatch)
        return on, off

    on_f, off_f = outputs("1")
    on_s, off_s = outputs("0")
    ref = (on_f - off_f).double()   # the grouped fold's own measurement of the delta
    kept_s = float(((on_s - off_s).double() * ref).sum() / (ref * ref).sum())
    assert ref.norm() > 0
    assert kept_s < 0.8, kept_s         # the separated sum keeps visibly less of the same delta


@needs_grouped_mm
@needs_triton_mma
def test_fold_declines_on_the_loop_policy(monkeypatch):
    """Where the policy keeps the base GEMM on the per-expert loop (UNSLOTH_MOE_GROUPED_TRITON=0), the separated
    path runs as before."""
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "0")
    mu._TRITON_GROUPED_MM_POLICY.clear()
    try:
        ex = _lora_wrap(_Experts(True)).train()
        T = 64
        x = torch.randn(1, T, H, device = "cuda", dtype = torch.bfloat16)
        idx, w = _routing(T)
        fs0, lc0 = _counts()
        _, _, calls = _run(ex, x, idx, w, True, monkeypatch)
        fs1, lc1 = _counts()
        assert calls["forward_lora"] == 1
        assert fs1["folded"] == fs0["folded"] and fs1["declined"] - fs0["declined"] == 2
        assert lc1["fold"] == lc0["fold"]
    finally:
        mu._TRITON_GROUPED_MM_POLICY.clear()
