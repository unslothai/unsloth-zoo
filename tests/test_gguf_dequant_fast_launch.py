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

"""The eager GGUF decode launches through the cached Triton launcher (host time per decode), with the same arguments
as the plain launch, and UNSLOTH_GGUF_FAST_LAUNCH=0 keeps Triton's own path."""
import pytest
import torch

ops = pytest.importorskip("unsloth_zoo.gguf_kernels.ops")
if ops._tk is None:
    pytest.skip("the GGUF Triton kernels and the cached launcher need Triton installed", allow_module_level = True)
from unsloth_zoo.gguf_kernels.formats import GGMLType as T, ggml_packed_bytes  # noqa: E402


def _capture(monkeypatch, fast):
    calls = []
    monkeypatch.setattr(ops, "_GGUF_FAST_LAUNCH", fast)
    monkeypatch.setattr(ops, "_fast_launch", lambda *a, **k: calls.append(("fast", a, k)))

    class _Kernel:
        def __getitem__(self, grid):
            return lambda *a, **k: calls.append(("full", (grid,) + a, k))

    monkeypatch.setattr(ops._tk, "dequantize_kernel", _Kernel())
    monkeypatch.setattr(ops, "_table", lambda device: torch.zeros(4, dtype = torch.int8))
    monkeypatch.setattr(torch.cuda, "device", lambda d: __import__("contextlib").nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return calls


@pytest.mark.parametrize("fast", [True, False])
def test_decode_launch_route(monkeypatch, fast):
    calls = _capture(monkeypatch, fast)
    packed = torch.zeros(ggml_packed_bytes(T.Q4_K, (8, 256)), dtype = torch.uint8)
    out = ops._dequant_triton(packed, int(T.Q4_K), (8, 256), torch.float16)
    assert out.shape == (8, 256) and len(calls) == 1
    kind, args, kwargs = calls[0]
    assert kind == ("fast" if fast else "full")
    if fast:
        kernel, grid, rt, constexprs, device, outs = args
        assert rt[0] is packed and rt[1] is out and outs == (out,)
        assert kwargs == dict(num_warps = 4, enable_fp_fusion = False)
        assert list(constexprs) == ["TYPE", "QK", "BS", "BLOCK_R", "NB", "SPLIT"]


def test_constexprs_follow_the_runtime_arguments():
    # triton_fast_launch caches a plan only when the constexprs are the signature's tail, in order: a reordered
    # kernel signature would silently fall back to the slow launch.
    import inspect
    fn = getattr(ops._tk.dequantize_kernel, "fn", None)
    names = list(inspect.signature(fn).parameters) if fn is not None else list(ops._tk.dequantize_kernel.arg_names)
    assert names[6:] == ["TYPE", "QK", "BS", "BLOCK_R", "NB", "SPLIT"]
