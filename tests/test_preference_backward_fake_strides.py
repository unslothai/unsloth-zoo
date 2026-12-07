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

# The token_logps_backward fake must report the strides the real op returns for a non-contiguous
# lm_head weight / bias, on both the sliced and the chunked backward.
import sys

import pytest
import torch

from unsloth_zoo.fused_losses import preference_loss as pl

pytestmark = pytest.mark.skipif(not pl._HAS_CUSTOM_OP, reason = "torch.library.custom_op missing")

N, H, V = 24, 16, 64


def _inputs(dtype, need_bias):
    torch.manual_seed(0)
    hidden = torch.randn(N, H, dtype = dtype)
    weight = torch.randn(H, V, dtype = dtype).t()  # transposed: shape (V, H), stride (1, V)
    bias = torch.randn(2 * V, dtype = dtype)[::2] if need_bias else None  # stride (2,)
    labels = torch.randint(0, V, (N,))
    mask = torch.ones(N, dtype = torch.bool)
    mask[::3] = False
    assert not weight.is_contiguous()
    return hidden, weight, bias, labels, mask


# float32 / bfloat16 with need_hidden=False keep sliced; bfloat16 + need_hidden on a long row count goes chunked.
@pytest.mark.parametrize("sliced_ok", [True, False])
@pytest.mark.parametrize("need_bias", [True, False])
def test_backward_fake_matches_real(sliced_ok, need_bias):
    hidden, weight, bias, labels, mask = _inputs(torch.float32, need_bias)
    out = pl._token_logps_op(hidden, weight, bias, labels, mask, 0, 0.0, 0.0, 0.0,
                             False, False, sliced_ok, False)
    logps, _, _, saved_lse, meta = out
    assert bool(meta[1]) == sliced_ok
    grad = torch.randn(N)
    args = (grad, hidden, weight, bias, labels, mask, logps, saved_lse, meta, 0.0, 0.0, 0.0,
            True, True, need_bias)
    real = pl._token_logps_backward_op(*args)
    assert real[1].is_contiguous()
    torch.library.opcheck(pl._token_logps_backward_op._opoverload, args, test_utils = ("test_faketensor",))


# Inductor asserts the fake's strides at runtime; aot_eager does not.
@pytest.mark.parametrize("backend", [
    "aot_eager",
    pytest.param("inductor", marks = pytest.mark.skipif(sys.platform != "linux", reason = "CPU Inductor toolchain")),
])
@pytest.mark.parametrize("sliced_ok", [True, False])
def test_compiled_grads_match_eager(sliced_ok, backend, tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    hidden, weight, bias, labels, mask = _inputs(torch.float32, True)

    def run(fn):
        h = hidden.clone().requires_grad_()
        base = torch.empty_strided((V, H), (1, V)).copy_(weight).requires_grad_()
        b = bias.clone().requires_grad_()
        logps = fn(h, base, b)
        logps.sum().backward()
        return logps.detach(), h.grad, base.grad, b.grad

    def f(h, w, b):
        return pl._token_logps_op(h, w, b, labels, mask, 0, 0.0, 0.0, 0.0, False, False, sliced_ok, False)[0]

    eager = run(f)
    torch._dynamo.reset()
    compiled = run(torch.compile(f, backend = backend, fullgraph = True))
    for a, c in zip(eager, compiled):
        torch.testing.assert_close(c, a)


def test_fused_linear_logprobs_backward_fake_matches_real():
    # Same contract for the fused_linear logprobs backward op on a transposed head.
    from unsloth_zoo.fused_losses import fused_linear as fl

    captured = {}
    impl = fl._OPS["lp_bwd_impl"]

    def record(*args):
        captured["args"] = args
        return impl(*args)

    fl._OPS["lp_bwd_impl"] = record
    try:
        torch.manual_seed(0)
        hidden = torch.randn(N, H, requires_grad = True)
        weight = torch.empty_strided((V, H), (1, V)).copy_(torch.randn(V, H)).requires_grad_()
        targets = torch.randint(0, V, (N,))
        fl.fused_linear_logprobs(hidden, weight, targets).sum().backward()
    finally:
        fl._OPS["lp_bwd_impl"] = impl
    op = getattr(torch.ops.unsloth_zoo, fl._LP_BWD_OP).default
    assert op(*captured["args"])[1].is_contiguous()
    torch.library.opcheck(op, captured["args"], test_utils = ("test_faketensor",))
