# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

from unsloth_zoo.vllm_utils import _block_scale_grid_matches, _block_scale_rows


@pytest.mark.parametrize("weight, scale", [
    ((6144, 4096), (48, 32)),
    ((64, 128), (1, 1)),
    ((128, 64), (1, 1)),
    ((200, 300), (2, 3)),
])
def test_valid_grids_match(weight, scale):
    assert _block_scale_grid_matches(weight, scale, (128, 128))


@pytest.mark.parametrize("weight, scale", [
    ((0, 4096), (48, 32)),      # wrongly sliced [0, x] weight
    ((6144, 4096), (47, 32)),
    ((64, 128), (1, 2)),
])
def test_wrong_grids_are_refused(weight, scale):
    assert not _block_scale_grid_matches(weight, scale, (128, 128))


def _slices(widths, block):
    offsets = [0]
    for w in widths:
        offsets.append(offsets[-1] + w)
    return [_block_scale_rows(offsets[k], offsets[k + 1], block) for k in range(len(widths))]


def test_aligned_fused_slices_are_disjoint():
    assert _slices([4096, 1024, 1024], 128) == [(0, 32), (32, 40), (40, 48)]


def test_small_projections_inside_one_block_share_it():
    assert _slices([16, 16, 16], 128) == [(0, 1), (0, 1), (0, 1)]
    assert _slices([200], 128) == [(0, 2)]


def test_a_slice_starting_mid_block_and_crossing_a_boundary_is_refused():
    with pytest.raises(ValueError, match = "crosses into the next"):
        _slices([200, 100], 128)


def test_per_row_scales_slice_exactly():
    assert _slices([3, 5], 1) == [(0, 3), (3, 8)]
