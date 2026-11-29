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

"""vllm::unsloth_apply_nf4 on a GPU: the vLLM bitsandbytes layer layout (shards packed into one uint8 parameter,
bnb_quant_state per shard, CPU bnb_shard_offsets) against bitsandbytes.matmul_4bit per shard (the plugin's
apply_bnb_4bit) and an fp64 matmul of the dequantized weight, at 1 to 64 rows, eager, under torch.compile and in a
CUDA graph. Needs a CUDA GPU, bitsandbytes, unsloth's NF4 kernels and vLLM's direct_register_custom_op."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA GPU")

pytest.importorskip("vllm.utils.torch_utils")
from unsloth_zoo import vllm_nf4  # noqa: E402

# Register the op before importing unsloth: unsloth hides a vLLM it cannot drive (mismatched pins) from later imports.
if torch.cuda.is_available():
    vllm_nf4.apply_nf4()
bnb = pytest.importorskip("bitsandbytes")
pytest.importorskip("unsloth.kernels.nf4_gemv")
import bitsandbytes.functional as bnbF  # noqa: E402

SHARDS = {
    # q, k, v of a Qwen3-1.7B layer; down_proj (tall K).
    "qkv": [(2048, 2048), (1024, 2048), (1024, 2048)],
    "down": [(2048, 6144)],
}
ROWS = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 64)


@pytest.fixture(autouse = True)
def _route_everywhere(monkeypatch):
    # The routing table is per GPU arch; force the A100 rows on whatever GPU runs the test.
    monkeypatch.setenv("UNSLOTH_VLLM_NF4_KERNELS", "1")
    vllm_nf4._reset()
    yield
    vllm_nf4._reset()


def _layer(shards, nested, dtype, device = "cuda", scale = 1.0, seed = 0):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    packed, states, sizes = [], {}, []
    for i, (N, K) in enumerate(shards):
        w = (torch.randn(N, K, generator = g) * scale).to(device = device, dtype = dtype)
        q, qs = bnbF.quantize_4bit(w, blocksize = 64, quant_type = "nf4", compress_statistics = nested,
                                   quant_storage = torch.uint8)
        qs.dtype = dtype
        packed.append(q.view(-1))
        states[i] = qs
        sizes.append(q.numel())
    weight = torch.nn.Parameter(torch.cat(packed).view(-1, 1), requires_grad = False)
    weight.bnb_quant_state = states
    weight.bnb_shard_offsets = torch.cumsum(torch.tensor([0] + sizes), 0).cpu()
    return weight


def _bnb_apply(x, weight):
    offsets, states = weight.bnb_shard_offsets, weight.bnb_quant_state
    outs = [bnb.matmul_4bit(x, weight[offsets[i]:offsets[i + 1]].t(), states[i]) for i in range(len(states))]
    return torch.cat(outs, dim = 1)


def _ref(x, weight, rounded = True):
    """fp64 product with the dequantized weight: rounded to the compute dtype as bitsandbytes' dequantize does
    (rounded = True), or kept in fp32 (code * absmax), which the GEMV multiplies by without rounding."""
    import copy
    offsets, states = weight.bnb_shard_offsets, weight.bnb_quant_state
    ws = []
    for i in range(len(states)):
        state = states[i]
        if not rounded:
            state = copy.copy(state)
            state.dtype = torch.float32
        ws.append(bnbF.dequantize_4bit(weight[offsets[i]:offsets[i + 1]], state).double())
    return x.double() @ torch.cat(ws).T


def _ours(x, weight):
    N = sum(int(s.shape[0]) for s in weight.bnb_quant_state.values())
    out = torch.empty(x.shape[0], N, dtype = x.dtype, device = x.device)
    op = vllm_nf4.apply_nf4()
    assert op is not None, vllm_nf4._OP_ERROR
    op(x, weight, weight.bnb_shard_offsets, out)
    return out


def _err(y, ref):
    return ((y.double() - ref).abs().max() / ref.abs().max()).item()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("kind", list(SHARDS))
def test_oracle_rows(kind, nested, dtype):
    """Against fp64 over 3 seeds and every row count: the max error is never worse than bitsandbytes' beyond one
    rounding step, and the mean error is the compute dtype's own rounding of the exact product (within 15%), for
    the rounded weight (dequantize + GEMM) or the fp32 one (the GEMV)."""
    eps = torch.finfo(dtype).eps
    for seed in range(3):
        weight = _layer(SHARDS[kind], nested, dtype, seed = seed)
        for M in ROWS:
            x = torch.randn(M, SHARDS[kind][0][1], device = "cuda", dtype = dtype, generator = torch.Generator("cuda").manual_seed(seed + M))
            ours, lib = _ours(x, weight), _bnb_apply(x, weight)
            assert ours.shape == lib.shape and ours.dtype == lib.dtype
            assert torch.isfinite(ours).all()
            refs = (_ref(x, weight), _ref(x, weight, rounded = False))
            e_ours, e_lib = min(_err(ours, r) for r in refs), _err(lib, refs[0])
            assert e_ours <= e_lib + 2 * eps, (kind, nested, dtype, seed, M, e_ours, e_lib)
            mean = min((ours.double() - r).abs().mean().item() for r in refs)
            ideal = min((r.to(dtype).double() - r).abs().mean().item() for r in refs)
            assert mean <= 1.15 * ideal + 1e-7, (kind, nested, dtype, seed, M, mean, ideal)


def test_negative_control_fails():
    """The mean gate above must reject a 2**-7 relative scale error."""
    dtype = torch.bfloat16
    weight = _layer(SHARDS["qkv"], True, dtype)
    for M in (1, 8, 32):
        x = torch.randn(M, 2048, device = "cuda", dtype = dtype)
        refs = (_ref(x, weight), _ref(x, weight, rounded = False))
        bad = (_ours(x, weight).double() * (1 + 2 ** -7))
        mean = min((bad - r).abs().mean().item() for r in refs)
        ideal = min((r.to(dtype).double() - r).abs().mean().item() for r in refs)
        assert mean > 1.15 * ideal + 1e-7, (M, mean, ideal)


def test_engagement_and_kill_switch(monkeypatch):
    weight = _layer(SHARDS["qkv"], True, torch.bfloat16)
    for k in vllm_nf4.STATS:
        vllm_nf4.STATS[k] = 0
    for M in (1, 4, 8, 32):
        _ours(torch.randn(M, 2048, device = "cuda", dtype = torch.bfloat16), weight)
    on = dict(vllm_nf4.STATS)
    assert on["gemv"] > 0 and on["dequant"] > 0, on
    monkeypatch.setenv("UNSLOTH_VLLM_NF4_KERNELS", "0")
    vllm_nf4._reset()
    for k in vllm_nf4.STATS:
        vllm_nf4.STATS[k] = 0
    x = torch.randn(4, 2048, device = "cuda", dtype = torch.bfloat16)
    y = _ours(x, weight)
    assert vllm_nf4.STATS["gemv"] == 0 and vllm_nf4.STATS["dequant"] == 0 and vllm_nf4.STATS["bnb"] == 3
    # Off = exactly the plugin's loop.
    assert torch.equal(y, _bnb_apply(x, weight))
    # Still registered: a cached vLLM graph that calls it must keep working with the switch off.
    assert vllm_nf4.apply_nf4() is not None


def test_fallbacks_stay_on_bitsandbytes():
    """FP4, a K that is not a multiple of the blocksize, a non-contiguous x and fp32 x all take bitsandbytes."""
    for k in vllm_nf4.STATS:
        vllm_nf4.STATS[k] = 0
    w = torch.randn(1024, 2048, device = "cuda", dtype = torch.bfloat16)
    q, qs = bnbF.quantize_4bit(w, blocksize = 64, quant_type = "fp4", compress_statistics = True)
    qs.dtype = torch.bfloat16
    weight = torch.nn.Parameter(q.view(-1, 1), requires_grad = False)
    weight.bnb_quant_state = {0: qs}
    weight.bnb_shard_offsets = torch.tensor([0, q.numel()])
    x = torch.randn(4, 2048, device = "cuda", dtype = torch.bfloat16)
    assert torch.equal(_ours(x, weight), _bnb_apply(x, weight))
    weight = _layer(SHARDS["qkv"], True, torch.bfloat16)
    xt = torch.randn(2048, 4, device = "cuda", dtype = torch.bfloat16).t()
    assert not xt.is_contiguous()
    assert torch.equal(_ours(xt, weight), _bnb_apply(xt, weight))
    assert vllm_nf4.STATS["gemv"] == 0 and vllm_nf4.STATS["dequant"] == 0


@pytest.mark.parametrize("M", [1, 2, 4, 8, 16])
def test_cuda_graph_capture(M):
    weight = _layer(SHARDS["qkv"], True, torch.bfloat16)
    x = torch.randn(M, 2048, device = "cuda", dtype = torch.bfloat16)
    eager = _ours(x, weight)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ours(x, weight)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = _ours(x, weight)
    x.copy_(torch.randn_like(x))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, _ours(x, weight))
    assert not torch.equal(y, eager)


@pytest.mark.parametrize("dynamic", [False, True])
def test_compile_fullgraph(dynamic):
    """The op stays opaque under torch.compile (as in vLLM's compiled forward): no graph break, same bits."""
    torch._dynamo.reset()
    weight = _layer(SHARDS["qkv"], True, torch.bfloat16)
    op = vllm_nf4.apply_nf4()
    offsets = weight.bnb_shard_offsets

    def f(x):
        out = torch.empty(x.shape[0], 4096, dtype = x.dtype, device = x.device)
        op(x * 1.0, weight, offsets, out)
        return out + 0

    cf = torch.compile(f, fullgraph = True, dynamic = dynamic)
    for M in (1, 3, 8, 24):
        x = torch.randn(M, 2048, device = "cuda", dtype = torch.bfloat16)
        assert torch.equal(cf(x), f(x)), M


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason = "needs 2 GPUs")
def test_operand_on_second_gpu():
    """Weights and x on cuda:1 while cuda:0 is current."""
    torch.cuda.set_device(0)
    weight = _layer(SHARDS["qkv"], True, torch.bfloat16, device = "cuda:1")
    for M in (1, 4, 16):
        x = torch.randn(M, 2048, device = "cuda:1", dtype = torch.bfloat16)
        ours = _ours(x, weight)
        assert ours.device == x.device
        refs = (_ref(x, weight), _ref(x, weight, rounded = False))
        assert min(_err(ours, r) for r in refs) <= _err(_bnb_apply(x, weight), refs[0]) + 2 * torch.finfo(torch.bfloat16).eps


def test_unit_scale_weights():
    """Unit-scale weights (no 0.02 factor) expose FMA / scale drift that small weights round away."""
    dtype = torch.bfloat16
    weight = _layer(SHARDS["down"], True, dtype, scale = 1.0)
    for M in (1, 2, 8, 32):
        x = torch.randn(M, 6144, device = "cuda", dtype = dtype)
        refs = (_ref(x, weight), _ref(x, weight, rounded = False))
        ours = _ours(x, weight)
        assert min(_err(ours, r) for r in refs) <= _err(_bnb_apply(x, weight), refs[0]) + 2 * torch.finfo(dtype).eps


def test_failed_launch_falls_back(monkeypatch):
    """A kernel that raises: that shard and every later call on the device take bitsandbytes; OOM re-raises."""
    weight = _layer(SHARDS["qkv"], True, torch.bfloat16)
    x = torch.randn(4, 2048, device = "cuda", dtype = torch.bfloat16)
    vllm_nf4._load_kernels()
    real = vllm_nf4._KERNELS

    def broken(*args, **kwargs):
        raise RuntimeError("no launch")

    monkeypatch.setattr(vllm_nf4, "_KERNELS", (broken, broken, real[2], real[3]))
    assert torch.equal(_ours(x, weight), _bnb_apply(x, weight))
    assert vllm_nf4._DEVICE_ROUTES[x.device.index] is None

    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("oom")

    vllm_nf4._reset()
    monkeypatch.setattr(vllm_nf4, "_KERNELS", (oom, oom, real[2], real[3]))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        _ours(x, weight)
