# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg


@pytest.mark.parametrize("error, cached", [(torch.OutOfMemoryError("CUDA out of memory"), None), (RuntimeError("no out_dtype"), False)])
def test_mm_out_dtype_probe(monkeypatch, error, cached):
    monkeypatch.setattr(mg, "_MM_OUT_DTYPE", {})
    real_mm = torch.mm

    def mm(*args, **kwargs):
        if "out_dtype" in kwargs:
            raise error
        return real_mm(*args, **kwargs)

    monkeypatch.setattr(mg.torch, "mm", mm)
    x, w = torch.randn(4, 8, dtype = torch.float16), torch.randn(8, 3, dtype = torch.float16)
    if cached is None:
        with pytest.raises(torch.OutOfMemoryError):
            mg._mm(x, w, torch.float32)
    else:
        y = mg._mm(x, w, torch.float32)
        torch.testing.assert_close(y, x.float() @ w.float())
    assert mg._MM_OUT_DTYPE.get(torch.float16) is cached
