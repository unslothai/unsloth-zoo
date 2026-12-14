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

"""MLX prompt / completion truncation keeps each row's start on a left padding tokenizer, like CUDA."""

import numpy as np
import pytest
import torch

from unsloth_zoo.vision_utils import UnslothVisionDataCollator


@pytest.fixture(autouse=True, scope="module")
def _install_mlx_shim():
    # Host-valued numpy path only; the shim stands in for mlx where it is not installed.
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        from mlx_simulation import simulate_mlx_on_torch
        simulate_mlx_on_torch()


BOS, S, IMG, Q, A, EOS, PAD = 2, 3, 200, 4, 5, 6, 0


def _halves(prompts, completions):
    p, c = np.array(prompts), np.array(completions)
    return p, (p != PAD).astype(np.int64), c, (c != PAD).astype(np.int64)


def _mlx_rows(prompts, completions, max_len):
    from unsloth_zoo.mlx.utils import _combine_vlm_prompt_completion_inputs

    p, pm, c, cm = _halves(prompts, completions)
    staged = _combine_vlm_prompt_completion_inputs(
        {"input_ids": p, "attention_mask": pm, "pixel_values": np.zeros((len(p), 1))},
        {"input_ids": c, "attention_mask": cm},
        "left", PAD, max_len, image_token_ids = [IMG],
    )
    ids, mask = staged.inputs["input_ids"], staged.inputs["attention_mask"]
    return [[int(t) for t, m in zip(r, mr) if m] for r, mr in zip(ids, mask)]


def _cuda_rows(prompts, completions, max_len):
    p, pm, c, cm = (torch.tensor(x) for x in _halves(prompts, completions))
    collator = UnslothVisionDataCollator.__new__(UnslothVisionDataCollator)
    ids, mask = torch.cat((p, c), 1), torch.cat((pm, cm), 1)
    mask, ids, (comp,) = collator._flush_to_side(mask, ids, "left", PAD, (torch.cat((torch.zeros_like(pm), cm), 1),))
    ids, mask, _ = collator._truncate_by_side(ids, mask, comp, "left", max_len)
    return [[t for t, m in zip(r, mr) if m] for r, mr in zip(ids.tolist(), mask.tolist())]


@pytest.mark.parametrize("prompts", [
    [[BOS, S, S, IMG, Q], [PAD, PAD, BOS, IMG, Q]],
    [[BOS, IMG, S, S, Q], [PAD, PAD, BOS, IMG, Q]],
])
def test_left_truncation_keeps_row_start_like_cuda(prompts):
    completions = [[A, A, A, A, EOS], [A, EOS, PAD, PAD, PAD]]
    rows = _mlx_rows(prompts, completions, 7)
    assert rows == _cuda_rows(prompts, completions, 7)
    assert rows[0] == prompts[0] + [A, A]


def test_right_padding_truncation_unchanged():
    prompts, completions = [[BOS, S, S, IMG, Q], [BOS, IMG, Q, PAD, PAD]], [[A, A, A, A, EOS], [A, EOS, PAD, PAD, PAD]]
    from unsloth_zoo.mlx.utils import _combine_vlm_prompt_completion_inputs

    p, pm, c, cm = _halves(prompts, completions)
    staged = _combine_vlm_prompt_completion_inputs(
        {"input_ids": p, "attention_mask": pm, "pixel_values": np.zeros((2, 1))},
        {"input_ids": c, "attention_mask": cm},
        "right", PAD, 7, image_token_ids = [IMG],
    )
    ids, mask = staged.inputs["input_ids"], staged.inputs["attention_mask"]
    rows = [[int(t) for t, m in zip(r, mr) if m] for r, mr in zip(ids, mask)]
    assert rows == [prompts[0] + [A, A], [BOS, IMG, Q, A, EOS]]
