# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo.patching_utils import _protect_muse_glimmer_vision


@pytest.mark.parametrize("ij,dtype", [(True, torch.float16), (False, torch.float16), (True, torch.bfloat16)])
def test_muse_vision_output(ij, dtype):
    fc = torch.nn.Linear(2, 3, bias=False, dtype=dtype)
    with torch.no_grad():
        fc.weight.copy_(torch.tensor([[400, 400], [200, 0], [-400, -400]]))
    norm = torch.nn.LayerNorm(3, dtype=dtype)
    tower = SimpleNamespace(
        patch_embedder=SimpleNamespace(use_ij_pos_encoding=ij),
        layers=[SimpleNamespace(mlp=SimpleNamespace(fc2=fc))],
        ln_post=norm,
    )
    model = SimpleNamespace(config=SimpleNamespace(model_type="muse_glimmer"),
                            model=SimpleNamespace(vision_tower=tower))
    x = torch.full((1, 2), 200.0, dtype=dtype, requires_grad=True)
    _protect_muse_glimmer_vision(model)
    _protect_muse_glimmer_vision(model)
    if not ij or dtype != torch.float16:
        assert fc.weight.dtype == norm.weight.dtype == dtype
        assert not norm._forward_hooks
        return

    with torch.autocast("cpu", dtype=dtype):
        y = norm(fc(x) + 1)
    expected = torch.nn.functional.layer_norm(x.float() @ fc.weight.float().T + 1, (3,))
    torch.testing.assert_close(y, expected.half())
    assert len(norm._forward_hooks) == 1
    y[0, 0].backward()
    for p in (x, fc.weight, norm.weight):
        assert torch.isfinite(p.grad).all() and p.grad.any()
