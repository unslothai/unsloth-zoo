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

"""torch 2.16's C++ fake tensors (CPP_FAKETENSOR=1) are plain torch.Tensor objects: a compiled layer_norm segfaults on
one outside its mode, and a raw Triton launch reads its null pointer."""
import pytest
import torch

if not hasattr(torch._dynamo.config, "use_cpp_fake_tensor"):
    pytest.skip(reason = "needs torch 2.16's C++ FakeTensorMode", allow_module_level = True)

from torch._subclasses.fake_tensor import FakeTensorMode
from unsloth_zoo import mxfp4_gemm, patch_torch_functions as ptf
from unsloth_zoo.temporary_patches import bitsandbytes as bnb_patches, gpt_oss_fused_glue as glue
from unsloth_zoo.temporary_patches import moe_fused_swiglu as swiglu, moe_utils

REAL = torch.ones(2, 4)


@pytest.fixture(params = [False, True], ids = ["python", "cpp"])
def fake_mode(request):
    # config.patch, not monkeypatch: its undo deletes a torch config entry instead of restoring it.
    with torch._dynamo.config.patch(use_cpp_fake_tensor = request.param):
        mode = FakeTensorMode()
    assert (type(mode).__name__ == "CppFakeTensorMode") == request.param
    return mode


def test_a_fake_outside_its_mode_is_seen(fake_mode):
    fake = fake_mode.from_tensor(REAL)
    assert ptf._in_fake_or_proxy_mode(fake) and not ptf._in_fake_or_proxy_mode(REAL)
    assert not bnb_patches._plain_eager(fake) and bnb_patches._plain_eager(REAL)
    out = ptf.layer_norm(fake, (4,))
    assert out.shape == REAL.shape and ptf._in_fake_or_proxy_mode(out)


@pytest.mark.parametrize("active", [
    moe_utils._raw_triton_launch_traced,
    swiglu.torch_mode_active,
    lambda: not bnb_patches._plain_eager(REAL),
    lambda: not mxfp4_gemm._probe_context_ok("cuda"),
], ids = ["moe", "swiglu", "bnb", "mxfp4"])
def test_an_active_fake_mode_is_seen(fake_mode, active):
    assert not active()
    with fake_mode:
        assert active()
    assert not active()


@pytest.mark.skipif(glue.triton is None, reason = "the fused kernels need Triton")
def test_fused_kernels_decline_a_fake(fake_mode, monkeypatch):
    monkeypatch.setitem(swiglu._STATE, "enabled", True)
    with fake_mode:
        gate_up = torch.ones(2, 4, dtype = torch.float16, device = "cuda")
    assert not glue.fused_glue_enabled(gate_up)
    assert not swiglu.fused_swiglu_supported(gate_up)
