# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""UNSLOTH_MOE_FP8_FUSED=0, ROCm and pre-sm80 GPUs keep the dequant path."""

import copy
import pickle
import sys, os
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch

from unsloth_zoo.packed_experts import Fp8BlockExpertParam
from unsloth_zoo.temporary_patches import moe_fp8_grouped as F

_FP8 = getattr(torch, "float8_e4m3fn", None)
pytestmark = pytest.mark.skipif(_FP8 is None, reason="no float8_e4m3fn")


def _quantize(E, R, C, block = (128, 128), device = "cpu", seed = 0, std = 0.02):
    g = torch.Generator(device = device).manual_seed(seed)
    w = torch.randn(E, R, C, device = device, generator = g) * std
    br, bc = block
    pr, pc = -(-R // br), -(-C // bc)
    wp = torch.nn.functional.pad(w, (0, pc * bc - C, 0, pr * br - R)).view(E, pr, br, pc, bc)
    s = wp.abs().amax(dim = (2, 4)).clamp(min = 1e-12) / 448.0
    q = (wp / s[:, :, None, :, None]).to(_FP8).view(E, pr * br, pc * bc)[:, :R, :C].contiguous()
    return q, s.float().contiguous()


def _fused_ok():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability() < F._min_capability():
        return False
    return F.fp8_fused_enabled(torch.device("cuda", torch.cuda.current_device()))


needs_fused = pytest.mark.skipif(not _fused_ok(), reason = "needs the W8A16 grouped GEMM (CUDA sm80+, not ROCm)")


def test_packed_view_decodes_like_the_dequant_and_survives_copies():
    q, s = _quantize(3, 200, 328)
    view = Fp8BlockExpertParam(q.view(torch.uint8), packed_scales = s, packed_block = (128, 128))
    assert view.packed_block == (128, 128) and tuple(view._original_shape) == (3, 200, 328)
    dense = view.dequantize(torch.bfloat16)
    want = (q.float() * s.repeat_interleave(128, 1)[:, :200].repeat_interleave(128, 2)[:, :, :328]).to(torch.bfloat16)
    assert torch.equal(dense, want)
    assert torch.equal(view.dequantize(torch.bfloat16, transpose = True), want.transpose(-2, -1))
    for other in (copy.deepcopy(view), pickle.loads(pickle.dumps(view)), view.to("cpu", copy = True), view.detach()):
        assert type(other) is Fp8BlockExpertParam and other.packed_block == (128, 128)
        assert torch.equal(other.dequantize(torch.bfloat16), want)


def test_packed_view_rejects_a_scale_grid_that_does_not_match_the_block():
    q, s = _quantize(2, 256, 256)
    with pytest.raises(ValueError):
        Fp8BlockExpertParam(q.view(torch.uint8), packed_scales = s, packed_block = (64, 64))


def test_kill_switch_and_rocm_keep_the_dequant_path(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_FP8_FUSED", "0")
    assert F.fp8_fused_mode() == "0"
    assert not F.fp8_fused_enabled(torch.device("cuda", 0))
    monkeypatch.setenv("UNSLOTH_MOE_FP8_FUSED", "auto")
    monkeypatch.setattr(torch.version, "hip", "7.0.0")
    monkeypatch.setattr(F, "_AVAILABLE", {})
    assert not F.fp8_fused_enabled(torch.device("cuda", 0))
    assert not F.fp8_fused_enabled(torch.device("cpu"))


def test_cpu_experts_are_not_viewed():
    q, s = _quantize(2, 256, 128)
    module = types.SimpleNamespace(
        gate_up_proj = q, gate_up_proj_scale_inv = s, down_proj = q.transpose(1, 2).contiguous(),
        down_proj_scale_inv = s.transpose(1, 2).contiguous(), block_size = (128, 128),
    )
    module.__dict__["_unsloth_fp8_block_views"] = {}
    x = torch.randn(4, 128, dtype = torch.bfloat16)
    assert F.fp8_experts_as_packed(module, x) is None


@needs_fused
@pytest.mark.parametrize("shape", [(128, 1536, 2048), (128, 2048, 768), (16, 1408, 704), (4, 200, 328)])
@pytest.mark.parametrize("rows", [1, 37, 4096])
def test_fused_matches_dequant_plus_grouped_mm(shape, rows):
    from unsloth_zoo.temporary_patches.moe_utils import _grouped_mm_with_backward_fix
    E, R, C = shape
    q, s = _quantize(E, R, C, device = "cuda", seed = rows)
    g = torch.Generator(device = "cuda").manual_seed(1)
    ids = torch.randint(0, max(1, E // 2), (rows,), device = "cuda", generator = g)  # half the experts stay empty
    counts = torch.bincount(ids, minlength = E).to(torch.int32)
    offsets = torch.cumsum(counts, 0, dtype = torch.int32)
    dense = F._dequant_stack(q, s, (128, 128), torch.bfloat16)
    for transpose_b, K in ((True, C), (False, R)):
        x = torch.randn(rows, K, device = "cuda", generator = g).to(torch.bfloat16)
        got = F.fp8_block_grouped_mm(x, q, s, counts, transpose_b, (128, 128)).float()
        want = _grouped_mm_with_backward_fix(x, dense.transpose(-2, -1) if transpose_b else dense, offsets).float()
        torch.testing.assert_close(got, want, rtol = 2e-2, atol = 2e-2 * want.abs().max().item())
    assert not F.FAILED_SHAPES


@needs_fused
def test_fused_backward_is_dx_and_compiles_without_graph_breaks():
    from torch._dynamo.utils import counters
    q, s = _quantize(8, 256, 384, device = "cuda")
    counts = torch.tensor([5, 0, 19, 1, 0, 0, 40, 7], dtype = torch.int32, device = "cuda")
    g = torch.Generator(device = "cuda").manual_seed(3)
    x = torch.randn(72, 384, device = "cuda", generator = g).to(torch.bfloat16)
    gy = torch.randn(72, 256, device = "cuda", generator = g).to(torch.bfloat16)

    def fn(t):
        return F.fp8_block_grouped_mm(t, q, s, counts, True, (128, 128)) * 2.0

    eager = x.clone().requires_grad_(True)
    out = fn(eager)
    out.backward(gy)
    want_dx = F.fp8_block_grouped_mm(gy * 2.0, q, s, counts, False, (128, 128))
    assert torch.equal(eager.grad, want_dx)
    torch._dynamo.reset()
    counters.clear()
    compiled = x.clone().requires_grad_(True)
    out_c = torch.compile(fn, fullgraph = True)(compiled)
    out_c.backward(gy)
    assert sum(counters["graph_break"].values()) == 0
    assert torch.equal(out_c, out) and torch.equal(compiled.grad, eager.grad)


def _fp8_experts(E = 8, hidden = 256, inter = 256):
    fp8 = pytest.importorskip("transformers.integrations.finegrained_fp8")
    experts = getattr(fp8, "FP8Experts", None)
    if experts is None:
        pytest.skip("this transformers has no FP8Experts")
    config = types.SimpleNamespace(hidden_size = hidden, num_experts = E, moe_intermediate_size = inter, hidden_act = "silu")
    try:
        module = experts(config, block_size = (128, 128)).cuda()
    except TypeError:
        pytest.skip("this FP8Experts takes other arguments")
    with torch.no_grad():
        for name in ("gate_up_proj", "down_proj"):
            w = getattr(module, name)
            q, s = _quantize(*w.shape, device = "cuda", seed = w.shape[1])
            w.copy_(q)
            getattr(module, f"{name}_scale_inv").copy_(s)
            w.requires_grad_(False)
    return module


@needs_fused
@pytest.mark.parametrize("tokens", [3, 512])
def test_fp8_experts_take_the_fused_gemm_and_match_the_dequant_path(monkeypatch, tokens):
    from unsloth_zoo.temporary_patches import moe_utils_fp8
    monkeypatch.setenv("UNSLOTH_MOE_BACKEND", "grouped_mm")
    module = _fp8_experts()
    g = torch.Generator(device = "cuda").manual_seed(2)
    x = torch.randn(tokens, 256, device = "cuda", dtype = torch.bfloat16, generator = g)
    index = torch.randint(0, 8, (tokens, 2), device = "cuda", generator = g)
    weights = torch.rand(tokens, 2, device = "cuda", generator = g)

    def run(mode):
        monkeypatch.setenv("UNSLOTH_MOE_FP8_FUSED", mode)
        before = dict(F.FP8_FUSED_STATS)
        inputs = x.clone().requires_grad_(True)
        out = moe_utils_fp8.forward_moe_backend_fp8(module, inputs, index, weights)
        out.float().pow(2).sum().backward()
        used = {k: F.FP8_FUSED_STATS[k] - before[k] for k in before}
        return out.detach().float(), inputs.grad.float(), used

    want_out, want_dx, used_off = run("0")
    assert all(v == 0 for v in used_off.values()), used_off
    got_out, got_dx, used_on = run("auto")
    assert used_on["fwd"] == 2 and used_on["dx"] == 2 and used_on["fallback"] == 0
    torch.testing.assert_close(got_out, want_out, rtol = 2e-2, atol = 2e-2 * want_out.abs().max().item())
    torch.testing.assert_close(got_dx, want_dx, rtol = 2e-2, atol = 2e-2 * want_dx.abs().max().item())


@needs_fused
def test_views_cached_under_inference_mode_still_train(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_utils_fp8
    monkeypatch.setenv("UNSLOTH_MOE_BACKEND", "grouped_mm")
    monkeypatch.setenv("UNSLOTH_MOE_FP8_FUSED", "auto")
    module = _fp8_experts()
    g = torch.Generator(device = "cuda").manual_seed(4)
    x = torch.randn(16, 256, device = "cuda", dtype = torch.bfloat16, generator = g)
    index = torch.randint(0, 8, (16, 2), device = "cuda", generator = g)
    weights = torch.rand(16, 2, device = "cuda", generator = g)
    with torch.inference_mode():
        moe_utils_fp8.forward_moe_backend_fp8(module, x, index, weights)
    inputs = x.clone().requires_grad_(True)
    moe_utils_fp8.forward_moe_backend_fp8(module, inputs, index, weights).float().sum().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()


@needs_fused
def test_stack_past_int32_indexing():
    # E * R * C > 2**31: the expert offset is int64; one row on the last expert reads its codes correctly.
    E, R, C = 160, 2048, 7168
    free, _ = torch.cuda.mem_get_info()
    if free < 8 * 2**30:
        pytest.skip("needs 8 GB free")
    q = torch.empty(E, R, C, dtype = _FP8, device = "cuda")
    s = torch.ones(E, R // 128, C // 128, device = "cuda")
    last, ls = _quantize(1, R, C, device = "cuda", seed = 9)
    q[-1].copy_(last[0]); s[-1].copy_(ls[0])
    counts = torch.zeros(E, dtype = torch.int32, device = "cuda"); counts[-1] = 3
    x = torch.randn(3, C, device = "cuda").to(torch.bfloat16)
    got = F.fp8_block_grouped_mm(x, q, s, counts, True, (128, 128)).float()
    dense = F._dequant_stack(last, ls, (128, 128), torch.bfloat16)[0].float()
    want = x.float() @ dense.T
    torch.testing.assert_close(got, want, rtol = 2e-2, atol = 2e-2 * want.abs().max().item())


@needs_fused
@pytest.mark.parametrize("transpose_b", [True, False])
def test_lora_folded_into_the_fused_gemm_matches_the_separated_path(transpose_b):
    from unsloth_zoo.temporary_patches.moe_utils import _grouped_mm_with_backward_fix
    E, R, C, r, rows = 8, 384, 256, 16, 300
    q, s = _quantize(E, R, C, device = "cuda", seed = 5)
    view = Fp8BlockExpertParam(q.view(torch.uint8), packed_scales = s, packed_block = (128, 128))
    K, N = (C, R) if transpose_b else (R, C)
    g = torch.Generator(device = "cuda").manual_seed(6)
    counts = torch.bincount(torch.randint(0, E - 2, (rows,), device = "cuda", generator = g), minlength = E).to(torch.int32)
    offsets = torch.cumsum(counts, 0, dtype = torch.int32)
    x0 = torch.randn(rows, K, device = "cuda", generator = g).to(torch.bfloat16)
    a0 = torch.randn(E, K, r, device = "cuda", generator = g) * 0.05
    b0 = torch.randn(E, r, N, device = "cuda", generator = g) * 0.05
    gy = torch.randn(rows, N, device = "cuda", generator = g).to(torch.bfloat16)

    def leaves():
        return (x0.clone().requires_grad_(True), a0.clone().requires_grad_(True), b0.clone().requires_grad_(True))

    before = F.FP8_FUSED_STATS["lora_fold"]
    x, a, b = leaves()
    out, left = F.fp8_block_base_and_lora(x, view, counts, offsets, transpose_b, (a, b, 2.0))
    assert left is None and F.FP8_FUSED_STATS["lora_fold"] == before + 1
    out.backward(gy)
    assert F.FP8_FUSED_STATS["lora_fold"] == before + 2  # dX also folded
    xr, ar, br = leaves()
    base = F.fp8_block_grouped_mm(xr, q, s, counts, transpose_b, (128, 128))
    t = _grouped_mm_with_backward_fix(xr, ar.to(torch.bfloat16), offsets)
    ref = base + _grouped_mm_with_backward_fix(t, br.to(torch.bfloat16), offsets) * 2.0
    ref.backward(gy)
    for got, want in ((out, ref), (x.grad, xr.grad), (a.grad, ar.grad), (b.grad, br.grad)):
        got, want = got.float(), want.float()
        torch.testing.assert_close(got, want, rtol = 2e-2, atol = 2e-2 * want.abs().max().item())


def test_launch_failure_latches_only_its_bucket_and_lora_rank(monkeypatch):
    import contextlib
    q, s = _quantize(4, 256, 256)
    counts = torch.tensor([4, 4, 4, 4], dtype = torch.int32)
    monkeypatch.setattr(F, "FAILED_SHAPES", {})
    monkeypatch.setattr(F, "_on_cuda", lambda x: True)
    monkeypatch.setitem(F._CAPABILITY, None, (12, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())
    calls = {"launch": 0, "fallback": 0}

    def launch(x, w, s, counts, out, transpose_b, block, launcher, lora_in = None, lora_w = None, scale = 1.0, addend = None):
        calls["launch"] += 1
        if x.shape[0] // w.shape[0] <= 32 or (lora_in is not None and lora_in.shape[1] > 16):
            raise RuntimeError("out of shared memory")
        return out

    def fallback(x, w, s, counts, *args, **kwargs):
        calls["fallback"] += 1
        return x.new_zeros((x.shape[0], w.shape[1]))

    monkeypatch.setattr(F, "_launch", launch)
    monkeypatch.setattr(F, "_fallback", fallback)
    small = torch.randn(16, 256, dtype = torch.bfloat16)
    large = torch.randn(4 * 64, 256, dtype = torch.bfloat16)
    F._grouped_eager(small, q, s, counts, True, (128, 128))
    F._grouped_eager(large, q, s, counts, True, (128, 128))
    assert calls["fallback"] == 1 and len(F.FAILED_SHAPES) == 1
    b32 = torch.randn(4, 32, 256, dtype = torch.bfloat16)
    F._grouped_eager(large, q, s, counts, True, (128, 128), torch.randn(256, 32, dtype = torch.bfloat16), b32)
    F._grouped_eager(large, q, s, counts, True, (128, 128), torch.randn(256, 16, dtype = torch.bfloat16), b32[:, :16])
    assert calls["fallback"] == 2 and len(F.FAILED_SHAPES) == 2


@needs_fused
@pytest.mark.parametrize("transpose_b", [True, False])
def test_folded_lora_keeps_the_base_for_the_checkpoint_replay(monkeypatch, transpose_b):
    from unsloth_zoo.temporary_patches.moe_gc_keep_base import KeepSlot

    class Frame:
        grad_forward = False

        def __init__(self):
            self.kept = {}

    E, R, C, r, rows = 8, 384, 256, 16, 300
    q, s = _quantize(E, R, C, device = "cuda", seed = 7)
    view = Fp8BlockExpertParam(q.view(torch.uint8), packed_scales = s, packed_block = (128, 128))
    K, N = (C, R) if transpose_b else (R, C)
    g = torch.Generator(device = "cuda").manual_seed(8)
    counts = torch.bincount(torch.randint(0, E - 2, (rows,), device = "cuda", generator = g), minlength = E).to(torch.int32)
    offsets = torch.cumsum(counts, 0, dtype = torch.int32)
    x0 = torch.randn(rows, K, device = "cuda", generator = g).to(torch.bfloat16)
    a0 = torch.randn(E, K, r, device = "cuda", generator = g) * 0.05
    b0 = torch.randn(E, r, N, device = "cuda", generator = g) * 0.05
    gy = torch.randn(rows, N, device = "cuda", generator = g).to(torch.bfloat16)
    launches = {"n": 0}
    real_launch = F._launch

    def counted(*args, **kwargs):
        launches["n"] += 1
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(F, "_launch", counted)

    def leaves():
        return (x0.clone().requires_grad_(True), a0.clone().requires_grad_(True), b0.clone().requires_grad_(True))

    def step(keep):
        monkeypatch.setenv("UNSLOTH_MOE_FP8_KEEP_FOLD", "1" if keep else "0")
        frame, module = Frame(), object()
        launches["n"] = 0
        kept = F.FP8_FUSED_STATS["kept"]
        with torch.no_grad():
            first, left = F.fp8_block_base_and_lora(
                x0, view, counts, offsets, transpose_b, (a0, b0, 2.0), keep_slot = KeepSlot(frame, 0, False, module),
                proj = "p",
            )
        assert left is None
        x, a, b = leaves()
        out, left = F.fp8_block_base_and_lora(
            x, view, counts, offsets, transpose_b, (a, b, 2.0), keep_slot = KeepSlot(frame, 0, True, module), proj = "p",
        )
        assert left is None and torch.equal(out, first)
        out.backward(gy)
        return out, (x.grad, a.grad, b.grad), launches["n"], F.FP8_FUSED_STATS["kept"] - kept

    out0, grads0, n0, kept0 = step(keep = False)
    out1, grads1, n1, kept1 = step(keep = True)
    assert (n0, kept0) == (3, 0) and (n1, kept1) == (2, 1)
    for got, want in zip(grads1, grads0):
        assert torch.equal(got, want)
    torch.testing.assert_close(out1.float(), out0.float(), rtol = 2e-2, atol = 2e-2 * out0.abs().max().item())


def test_sm80_software_decode_is_exact_for_every_finite_code():
    pytest.importorskip("triton")
    import subprocess, textwrap
    code = textwrap.dedent("""
        import torch
        from unsloth_zoo.temporary_patches import moe_fp8_grouped as F
        F._CAPABILITY[None] = (8, 0)
        w = torch.arange(256, dtype = torch.uint8).view(1, 256, 1).expand(1, 256, 128).contiguous().view(F._FP8_DTYPE)
        out = torch.empty(256, 128)
        F._launch(torch.eye(256), w, torch.ones(1, 2, 1), torch.tensor([256], dtype = torch.int32), out, False,
                  (128, 128), lambda k: k)
        ref = w.float()[0, :, 0]
        finite = ~ref.isnan()
        assert int(finite.sum()) == 254 and torch.equal(out[:, 0][finite], ref[finite]), (out[:, 0], ref)
        assert torch.equal(out[:, 1:], out[:, :1].expand(256, 127))
        print("SW_DECODE_OK")
    """)
    env = dict(os.environ, TRITON_INTERPRET = "1")
    env["PYTHONPATH"] = os.path.join(os.path.dirname(__file__), "..") + os.pathsep + env.get("PYTHONPATH", "")
    run = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True, timeout = 600)
    if "SW_DECODE_OK" not in run.stdout and "only 0-dimensional arrays can be converted to Python scalars" in run.stderr:
        # Triton 3.6's interpreter int()s 1-element array args, which NumPy 2.5 rejects; 3.8 runs it.
        pytest.skip("this Triton interpreter cannot index a scalar argument under this NumPy")
    assert "SW_DECODE_OK" in run.stdout, run.stdout[-2000:] + run.stderr[-4000:]


def test_sm80_gate_and_kill_switch(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_FP8_FUSED_SM80", raising = False)
    assert F._min_capability() == (8, 0)
    monkeypatch.setenv("UNSLOTH_MOE_FP8_FUSED_SM80", "0")
    assert F._min_capability() == (8, 9)


def test_rtx50_groups_row_tiles_of_large_stacks_only(monkeypatch):
    monkeypatch.setattr(F, "_capability", lambda device: (12, 0))
    large, small = (64, 4096, 2048), (60, 1040, 1000)
    for rows, (E, N, K), group in (
        (1024, large, 8), (64, large, 8), (63, large, 0), (4096, large, 8), (512, small, 0), (4096, small, 8),
    ):
        config = F._config(rows, E, N, K, 128, None)
        assert config[5] == group, (rows, E, N, K)
        # Tile sizes decide the rounding: grouping must not change them.
        assert config[:3] == ((32, 128, 128) if rows <= 32 * E else (64, 128, 64)), config
    monkeypatch.setattr(F, "_capability", lambda device: (9, 0))
    assert F._config(1024, *large, 128, None)[5] == 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks = needs_fused)])
@pytest.mark.parametrize("transpose_b", [True, False])
def test_lora_fold_is_one_op_in_a_compiled_graph(device, transpose_b):
    from torch._dynamo.utils import counters
    q, s = _quantize(8, 256, 384, device = device)
    counts = torch.tensor([5, 0, 19, 1, 0, 0, 40, 7], dtype = torch.int32, device = device)
    K, N = (384, 256) if transpose_b else (256, 384)
    g = torch.Generator(device = device).manual_seed(3)
    rand = lambda *shape: torch.randn(*shape, device = device, generator = g).to(torch.bfloat16)
    x, lora_in, lora_w = rand(72, K), rand(72, 16), rand(8, 16, N)

    def fn(t):
        return F._fold(t, q, s, counts, transpose_b, (128, 128), lora_in, lora_w, 0.5) * 2.0

    want = fn(x)
    torch._dynamo.reset()
    counters.clear()
    assert torch.equal(torch.compile(fn, fullgraph = True, backend = "aot_eager")(x), want)
    assert sum(counters["graph_break"].values()) == 0


def test_a_traced_lora_folds_only_where_it_is_asked_for(monkeypatch):
    lora = (torch.zeros(2, 8, 4), torch.zeros(2, 4, 6), 1.0)
    x = torch.zeros(3, 8)
    assert F._fold_lora(x, lora) is not None
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert F._fold_lora(x, lora) is None
    assert F._fold_lora(x, lora, traces = True) is not None
