"""MLX prompt / completion truncation keeps each row's start on a left padding tokenizer, like CUDA."""

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")
if "mlx_simulation" in str(getattr(mx, "__file__", "")):
    pytest.skip("requires real MLX runtime", allow_module_level=True)

from unsloth_zoo.mlx.utils import _combine_vlm_prompt_completion_inputs
from unsloth_zoo.vision_utils import UnslothVisionDataCollator

BOS, S, IMG, Q, A, EOS, PAD = 2, 3, 200, 4, 5, 6, 0


def _halves(prompts, completions):
    p, c = np.array(prompts), np.array(completions)
    return p, (p != PAD).astype(np.int64), c, (c != PAD).astype(np.int64)


def _mlx_rows(prompts, completions, max_len):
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
