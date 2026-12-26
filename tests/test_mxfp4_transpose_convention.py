# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import torch

from unsloth_zoo.saving_utils import _mxfp4_base_returns_transposed


_CPU_SENTINEL = object()


def test_decision_matrix_patch_and_version():
    assert _mxfp4_base_returns_transposed(_CPU_SENTINEL, "4.55.4") is False
    assert _mxfp4_base_returns_transposed(_CPU_SENTINEL, "4.57.6") is False

    assert _mxfp4_base_returns_transposed(None, "4.55.2") is False
    assert _mxfp4_base_returns_transposed(None, "4.55.3") is False
    assert _mxfp4_base_returns_transposed(None, "4.55.4") is False

    assert _mxfp4_base_returns_transposed(None, "4.56.0") is True
    assert _mxfp4_base_returns_transposed(None, "4.56.2") is True
    assert _mxfp4_base_returns_transposed(None, "4.57.0") is True
    assert _mxfp4_base_returns_transposed(None, "4.57.6") is True

    # 4.56.0 dev/rc self-transpose; sorting them lower would double-transpose.
    assert _mxfp4_base_returns_transposed(None, "4.56.0.dev0") is True
    assert _mxfp4_base_returns_transposed(None, "4.56.0.dev20250801") is True
    assert _mxfp4_base_returns_transposed(None, "4.56.0rc1") is True
    assert _mxfp4_base_returns_transposed(None, "4.55.4.dev0") is False


def test_unparseable_version_defaults_to_modern_stock():
    assert _mxfp4_base_returns_transposed(None, None) is True
    assert _mxfp4_base_returns_transposed(None, "not-a-version") is True


def test_all_conventions_produce_identical_gpt_oss_layout():
    torch.manual_seed(0)
    E, D, N = 4, 6, 8  # [experts, rows, cols] of the un-transposed dequant `out`
    out = torch.randn(E, D, N)
    ground_truth = out.transpose(1, 2).contiguous()

    def apply(base_out, cpu_variant, version):
        base_returns_transposed = _mxfp4_base_returns_transposed(cpu_variant, version)
        return base_out.contiguous() if base_returns_transposed else base_out.transpose(1, 2).contiguous()

    assert torch.equal(apply(out, _CPU_SENTINEL, "4.57.6"), ground_truth)
    assert torch.equal(apply(out, None, "4.55.4"), ground_truth)
    assert torch.equal(apply(ground_truth, None, "4.56.0"), ground_truth)


def test_old_cpu_only_keying_would_corrupt_stock_4_55():
    torch.manual_seed(0)
    out = torch.randn(4, 6, 8)
    ground_truth = out.transpose(1, 2).contiguous()

    old_base_returns_transposed = (None is None)
    old_W = out.contiguous() if old_base_returns_transposed else out.transpose(1, 2).contiguous()
    assert not torch.equal(old_W, ground_truth)

    new_returns_transposed = _mxfp4_base_returns_transposed(None, "4.55.4")
    new_W = out.contiguous() if new_returns_transposed else out.transpose(1, 2).contiguous()
    assert torch.equal(new_W, ground_truth)
