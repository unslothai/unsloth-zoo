# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo import packed_experts  # noqa: E402


def test_packed_experts_mm_is_cudagraph_unsafe():
    tag = getattr(getattr(torch, "Tag", None), "cudagraph_unsafe", None)
    if tag is None:
        pytest.skip("this torch has no cudagraph_unsafe tag")
    op = packed_experts._register_op()
    assert op is not None, "packed_experts_mm did not register"
    assert tag in op.tags
    assert op is torch.ops.unsloth_zoo.packed_experts_mm_v2.default
