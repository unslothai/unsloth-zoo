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

"""UNSLOTH_ACTIVATION_FP8=1: offloaded bf16 / fp16 saved activations stored as 1x128 block float8_e4m3fn.
The format round trips +-Inf and NaN, the host copy is 1 byte per element (scales stay on the device), and only
bf16 / fp16 records use it.
"fake" runs the offloader bookkeeping on CPU tensors; "cuda" needs an sm89+ GPU."""
import contextlib

import pytest
import torch
import torch.utils.checkpoint as ckpt

pytestmark = pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason = "torch without float8_e4m3fn")


@pytest.fixture
def G(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ALLOW_CPU", "1")
    for name in ("UNSLOTH_GC_OFFLOAD_BACKEND", "UNSLOTH_GC_STREAM_KEEP_LAST", "UNSLOTH_GC_MAX_INFLIGHT_COPIES",
                 "UNSLOTH_GC_PINNED_MAX_GB", "UNSLOTH_ACTIVATION_FP8", "UNSLOTH_GC_OFFLOAD_PARAMS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_GC_OFFLOAD_MIN_BYTES", "0")
    from unsloth_zoo import gradient_checkpointing as G
    monkeypatch.setattr(G, "_reserve_pinned", lambda nbytes: True)
    monkeypatch.setattr(G, "_release_pinned", lambda nbytes: None)
    monkeypatch.setattr(G, "PINNED_MEMORY_AVAILABLE", True)
    return G


def _roundtrip(G, x):
    codes, scales = G.quantize_fp8_blockwise(x)
    return (codes, scales), G.dequantize_fp8_blockwise(codes, scales, tuple(x.shape), x.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("numel", [128, 129, 1000, 4096, 128 * 3 + 5])
def test_byte_ratio_and_error(G, dtype, numel):
    torch.manual_seed(0)
    x = torch.randn(numel, dtype = dtype)
    (codes, scales), y = _roundtrip(G, x)
    blocks = -(-numel // 128)
    assert codes.dtype == torch.uint8 and codes.numel() == blocks * 128
    assert scales.dtype == torch.float32 and scales.numel() == blocks
    assert y.dtype == dtype and y.shape == x.shape
    # e4m3 keeps 3 mantissa bits: half an ulp is 1/16 relative, plus the subnormal floor of each block.
    floor = x.float().abs().view(-1).amax() / 448 * 2.0 ** -9
    err = (y.float() - x.float()).abs()
    assert bool((err <= x.float().abs() / 16 + floor + 1e-12).all())
    if numel % 128 == 0:
        assert codes.numel() == numel and scales.numel() * 4 * 32 == numel


def test_inf_nan_roundtrip(G):
    x = torch.randn(4, 128, dtype = torch.bfloat16)
    x[0, 3], x[0, 9] = float("inf"), float("-inf")
    x[1, 0] = 1e30  # huge finite value next to infinities in its own block
    x[1, 1] = float("inf")
    x[2, 7] = float("nan")
    _, y = _roundtrip(G, x)
    assert y[0, 3].item() == float("inf") and y[0, 9].item() == float("-inf")
    # Infinities stay out of the amax: the finite values of their block keep their precision.
    finite = torch.isfinite(x[0])
    assert torch.allclose(y[0][finite].float(), x[0][finite].float(), rtol = 1 / 16, atol = 1e-2)
    assert y[1, 1].item() == float("inf")
    assert y[1, 0].item() == pytest.approx(1e30, rel = 1 / 16)
    assert bool(torch.isnan(y[2]).all())  # a NaN block decodes as NaN, never as an infinity
    assert bool(torch.isfinite(y[3]).all())
    assert torch.allclose(y[3].float(), x[3].float(), rtol = 1 / 16, atol = x[3].float().abs().max().item() / 448)


def test_zero_and_subnormal_blocks(G):
    x = torch.zeros(256, dtype = torch.float16)
    x[128:] = 1e-7  # fp16 subnormal
    _, y = _roundtrip(G, x)
    assert bool((y[:128] == 0).all())
    assert torch.allclose(y[128:].float(), x[128:].float(), rtol = 1 / 16)


class _FakeStream:
    def wait_event(self, event): pass
    def wait_stream(self, other): pass


class _FakeEvent:
    def record(self, stream = None): pass
    def query(self): return True


def _fake_offloader(G, capable = True, stream_mode = False):
    class Fake(G.NonReentrantActivationOffloader):
        def _on_host(self, x): return x.numel() == 0
        def _streamable(self, x): return True
        def _new_stream(self, device_index): return _FakeStream()
        def _current_stream(self, device_index): return _FakeStream()
        def _stream_ctx(self, stream): return contextlib.nullcontext()
        def _new_event(self): return _FakeEvent()
        def _record_stream(self, x, stream): pass
        def _host_copy(self, x, non_blocking = True): return x.detach().clone()
        def _device_copy(self, host, device): return host.clone()
        def _empty_on_device(self, host, device): return torch.empty_like(host)
        def _fp8_capable(self, x): return capable
    return Fake(stream_mode = stream_mode)


class _Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.a = torch.nn.Linear(d, 2 * d)
        self.b = torch.nn.Linear(2 * d, d)

    def forward(self, h):
        return h + self.b(torch.nn.functional.gelu(self.a(h)))


def _run(offloader, dtype, seed = 0, d = 256, rows = 512):
    torch.manual_seed(seed)
    layers = torch.nn.ModuleList([_Block(d) for _ in range(3)]).to(dtype)
    h = torch.randn(rows, d, dtype = dtype, requires_grad = True)
    out = h
    for layer in layers:
        if offloader is None:
            out = ckpt.checkpoint(layer, out, use_reentrant = False)
        else:
            with offloader.hooks():
                out = ckpt.checkpoint(layer, out, use_reentrant = False)
    out.float().square().mean().backward()
    return [p.grad.float() for p in layers.parameters()] + [h.grad.float()]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("stream_mode", [False, True])
def test_offloader_fp8_records(G, monkeypatch, dtype, stream_mode):
    reference = _run(None, dtype)
    off = _fake_offloader(G, stream_mode = stream_mode)
    assert all(torch.equal(a, b) for a, b in zip(_run(off, dtype), reference))
    assert off.stats["fp8"] == 0  # off by default: bit identical
    monkeypatch.setenv("UNSLOTH_ACTIVATION_FP8", "1")
    off = _fake_offloader(G, stream_mode = stream_mode)
    grads = _run(off, dtype)
    # 3 checkpoint inputs of 512 x 256; stream mode keeps the last one on the device unquantized.
    expected = 2 if stream_mode else 3
    assert off.stats["fp8"] == expected
    assert off.stats["fp8_saved_bytes"] == expected * 512 * 256
    assert off.stats["fp8_scale_bytes"] == expected * 512 * 256 // 32
    # The host copies are the 1 byte codes (stream mode never copies the one it keeps).
    assert off.stats["offloaded_bytes"] == expected * 512 * 256
    for g, r in zip(grads, reference):
        assert torch.isfinite(g).all()
        assert (g - r).norm() <= 0.1 * r.norm() + 1e-6
    assert any(not torch.equal(g, r) for g, r in zip(grads, reference))


@pytest.mark.parametrize("case", ["fp32", "incapable", "small"])
def test_offloader_fp8_skips(G, monkeypatch, case):
    monkeypatch.setenv("UNSLOTH_ACTIVATION_FP8", "1")
    off = _fake_offloader(G, capable = case != "incapable")
    dtype = torch.float32 if case == "fp32" else torch.bfloat16
    rows = 16 if case == "small" else 512
    reference = _run(None, dtype, rows = rows)
    grads = _run(off, dtype, rows = rows)
    assert off.stats["fp8"] == 0 and off.stats["offloaded"] == 3
    assert all(torch.equal(g, r) for g, r in zip(grads, reference))


def test_int_tensor_never_quantized(G, monkeypatch):
    monkeypatch.setenv("UNSLOTH_ACTIVATION_FP8", "1")
    off = _fake_offloader(G)
    assert not off._fp8_eligible(torch.zeros(1 << 17, dtype = torch.int64))
    assert not off._fp8_eligible(torch.zeros(1 << 17, dtype = torch.float32))
    assert not off._fp8_eligible(torch.zeros(512, 512, dtype = torch.bfloat16).t())  # non contiguous
    assert off._fp8_eligible(torch.zeros(1 << 17, dtype = torch.bfloat16))


def test_fp8_streams_recorded(G, monkeypatch):
    monkeypatch.setenv("UNSLOTH_ACTIVATION_FP8", "1")
    off = _fake_offloader(G)
    recorded = []
    off._record_stream = lambda x, stream: recorded.append(x)
    activation = torch.randn(512, 256, dtype = torch.bfloat16, requires_grad = True) * 1
    record = off.pack(activation)
    # The source is recorded on the quantizing stream, the scales on the dequantizing one.
    assert any(t.data_ptr() == activation.data_ptr() for t in recorded)
    scales = record.fp8[0]
    off.unpack(record)
    assert any(t is scales for t in recorded)


def test_offloaded_parameters_never_quantized(G, monkeypatch):
    # UNSLOTH_GC_OFFLOAD_PARAMS=1 (or FSDP2 / ZeRO-3) copies saved weights to the host: they stay exact.
    monkeypatch.setenv("UNSLOTH_ACTIVATION_FP8", "1")
    monkeypatch.setenv("UNSLOTH_GC_OFFLOAD_PARAMS", "1")
    off = _fake_offloader(G)
    weight = torch.nn.Parameter(torch.randn(512, 256, dtype = torch.bfloat16))
    activation = torch.randn(512, 256, dtype = torch.bfloat16, requires_grad = True) * 1
    records = [off.pack(t) for t in (weight, weight.t(), activation)]
    assert [r.fp8 is not None for r in records] == [False, False, True]
    assert off.stats["fp8"] == 1 and off.stats["offloaded"] == 3
    assert torch.equal(off.unpack(records[0]), weight.detach())
    assert torch.equal(off.unpack(records[1]), weight.detach().t())


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
                    reason = "needs an sm89+ GPU")
def test_cuda_offloader_fp8(G, monkeypatch):
    monkeypatch.setenv("UNSLOTH_ACTIVATION_FP8", "1")
    torch.manual_seed(0)
    layer = torch.nn.Linear(1024, 1024).cuda().bfloat16()
    x = torch.randn(256, 1024, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    off = G.NonReentrantActivationOffloader()
    with off.hooks():
        y = ckpt.checkpoint(layer, x, use_reentrant = False)
    y.float().sum().backward()
    assert off.stats["fp8"] == 1
    assert torch.isfinite(x.grad).all()
    big = torch.randn(1 << 20, device = "cuda", dtype = torch.bfloat16)
    big[5], big[77], big[300] = float("inf"), float("-inf"), float("nan")
    back = G.dequantize_fp8_blockwise(*G.quantize_fp8_blockwise(big), (1 << 20,), torch.bfloat16)
    assert back[5].item() == float("inf") and back[77].item() == float("-inf") and bool(back[256:384].isnan().all())
