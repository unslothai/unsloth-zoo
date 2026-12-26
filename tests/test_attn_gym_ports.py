# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Numerics run under TRITON_INTERPRET=1 in a subprocess; the TTIR check compiles for sm100 with no device."""

import json
import os
import subprocess
import sys

import pytest
import torch

import unsloth_zoo  # noqa: F401

triton = pytest.importorskip("triton")
# Check the version, not hasattr: unsloth_zoo's Triton stub (reports 3.0.0) answers any attribute.
TRITON_VERSION = tuple(int(x) for x in triton.__version__.split(".")[:2])
if TRITON_VERSION < (3, 5):
    pytest.skip("these vendored gather_attn checks need Triton >= 3.5", allow_module_level = True)
INTERPRETER_TOO_OLD = TRITON_VERSION < (3, 7)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import _ttir_address_width as address_width  # noqa: E402
import _attn_gym_compile_cases as compile_cases  # noqa: E402


def _interpret(case):
    if INTERPRETER_TOO_OLD:
        pytest.skip("interpreted gather_attn numerics need Triton >= 3.7")
    env = dict(os.environ, TRITON_INTERPRET = "1", OMP_NUM_THREADS = "4")
    proc = subprocess.run(
        [sys.executable, os.path.join(HERE, "_attn_gym_interpret_worker.py"), json.dumps(case)],
        env = env, capture_output = True, text = True, timeout = 900,
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    assert lines, f"worker produced no result (rc {proc.returncode}):\n{proc.stderr[-4000:]}"
    report = json.loads(lines[-1])
    if "skip" in report:
        pytest.skip(report["skip"])
    assert "error" not in report, report["error"]
    return report


def _assert_matches_oracle(report):
    for name, error in report["errors"].items():
        bound = max(2 * report["stock_errors"][name], 2e-2)
        assert error <= bound, (name, error, bound, report)


SHARED = {"_gather_attn_fwd_shared", "_gather_attn_bwd_dq_shared"}
GENERIC = {"_gather_attn_fwd", "_gather_attn_fwd_tma", "_gather_attn_bwd_dq"}


@pytest.mark.parametrize("heads, head_dim, rope, window", [
    (12, 64, 32, 8),
    (4, 128, 64, 0),
    (1, 512, 64, 8),
])
def test_paired_rope_fewer_than_16_heads(heads, head_dim, rope, window):
    report = _interpret(dict(heads = heads, head_dim = head_dim, rope = rope, window = window))
    _assert_matches_oracle(report)
    assert SHARED <= set(report["kernels"]) and not GENERIC & set(report["kernels"]), report["kernels"]


@pytest.mark.parametrize("heads, head_dim", [(8, 64), (4, 512), (1, 128)])
def test_bare_fewer_than_16_heads_stay_on_shared_schedule(heads, head_dim):
    report = _interpret(dict(heads = heads, head_dim = head_dim, window = 8))
    _assert_matches_oracle(report)
    assert SHARED <= set(report["kernels"]) and not GENERIC & set(report["kernels"]), report["kernels"]


@pytest.mark.parametrize("heads, head_dim, rope, window", [
    (16, 64, 32, 8),
    (12, 64, 32, 0),
    (2, 512, 64, 8),     # D = 512 takes the per-head output-owned kernel
])
def test_paired_rope_deterministic_backward(heads, head_dim, rope, window):
    report = _interpret(dict(heads = heads, head_dim = head_dim, rope = rope, window = window, deterministic = True))
    _assert_matches_oracle(report)
    assert report["bitwise_repeat"], report
    assert "_gather_attn_bwd_dsparse_kv" in report["kernels"], report["kernels"]
    assert "_gather_attn_bwd_dsparse_kv_shared_atomic" not in report["kernels"], report["kernels"]


@pytest.mark.parametrize("heads, rope, deterministic", [(16, 0, False), (8, 32, False), (16, 0, True)])
def test_forced_int64_specialization_matches_oracle(heads, rope, deterministic):
    report = _interpret(dict(heads = heads, head_dim = 64, rope = rope, window = 8, int64 = True,
                             deterministic = deterministic))
    _assert_matches_oracle(report)


def test_ttir_checker_flags_narrow_products():
    import triton.language as tl

    @triton.jit
    def runtime_stride(x_ptr, s, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * s + tl.arange(0, BLOCK)
        tl.store(x_ptr + offs, 1.0)

    @triton.jit
    def grid_x_tile(x_ptr, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(x_ptr + offs, 1.0)

    @triton.jit
    def loaded_index(x_ptr, idx_ptr, BLOCK: tl.constexpr):
        r = tl.arange(0, BLOCK)
        tl.store(x_ptr + tl.load(idx_ptr + r) * 512 + r, 1.0)

    @triton.jit
    def branch_stride(x_ptr, s, flag, BLOCK: tl.constexpr):
        # Sibling regions reuse SSA names; both wrapping products must still be found.
        if flag > 0:
            tl.store(x_ptr + tl.program_id(0) * s + tl.arange(0, BLOCK), 1.0)
        else:
            tl.store(x_ptr + (tl.program_id(0) + 1) * s + tl.arange(0, BLOCK), 2.0)

    @triton.jit
    def safe(x_ptr, s, BLOCK: tl.constexpr):
        offs = tl.program_id(1).to(tl.int64) * s + tl.arange(0, BLOCK)
        for i in tl.range(0, 4):
            tl.store(x_ptr + offs + i * BLOCK, 1.0)
        tl.store(x_ptr + tl.program_id(2) * 128 + tl.arange(0, BLOCK), 2.0)  # grid Z < 65536

    x = torch.zeros(4096)
    with address_width.compile_only() as compiled:
        runtime_stride[(1,)](x, 5, BLOCK = 128)
        grid_x_tile[(1,)](x, BLOCK = 128)
        loaded_index[(1,)](x, torch.zeros(128, dtype = torch.int32), BLOCK = 128)
        branch_stride[(1,)](x, 5, 3, BLOCK = 128)
        safe[(1,)](x, 5, BLOCK = 128)
    for name in ("runtime_stride", "grid_x_tile", "loaded_index"):
        assert address_width.narrow_products(compiled[name][0]), name
    assert len(address_width.narrow_products(compiled["branch_stride"][0])) == 2
    assert address_width.narrow_products(compiled["safe"][0]) == []


def test_int64_specializations_have_no_narrow_products():
    with address_width.compile_only() as compiled, compile_cases.forced_int64():
        for case in compile_cases.CASES:
            compile_cases.run_case(*case)
    kernels = {name: ttirs for name, ttirs in compiled.items() if name != "__grids__"}
    assert set(kernels) >= {
        "_gather_attn_fwd", "_gather_attn_fwd_shared", "_gather_attn_fwd_tma",
        "_gather_attn_bwd_dq", "_gather_attn_bwd_dq_shared", "_gather_attn_bwd_dlocal_kv",
        "_gather_attn_bwd_dlocal_kv_tma", "_gather_attn_bwd_dsparse_kv", "_gather_attn_bwd_dsparse_kv_shared",
        "_gather_attn_bwd_dsparse_kv_shared_atomic", "_index_query_map_keys",
    }, sorted(kernels)
    found = {}
    for name, ttirs in kernels.items():
        for ttir in ttirs:
            for text, interval in address_width.narrow_products(ttir):
                found.setdefault(name, []).append((text, interval))
    assert not found, found


@pytest.mark.parametrize("heads, head_dim, dtype", [
    (16, 64, torch.float32),
    (8, 512, torch.bfloat16),   # Shared schedule at D=512: deterministic backward puts batch * heads on grid Y.
    (1, 64, torch.bfloat16),
])
def test_grid_yz_split(heads, head_dim, dtype, monkeypatch):
    batch = 65535 // heads + 2
    seq, topk = 2, 16
    g = torch.Generator().manual_seed(0)
    query = torch.randn(batch, heads, seq, head_dim, generator = g).to(dtype).requires_grad_()
    sparse = torch.randn(batch, 1, seq, head_dim, generator = g).to(dtype).requires_grad_()
    indices = torch.randint(-1, seq, (batch, seq, topk), generator = g, dtype = torch.int32)
    sink = torch.zeros(heads, requires_grad = True)
    monkeypatch.setenv("UNSLOTH_ATTN_GYM_AUTOTUNE", "0")
    with address_width.compile_only() as compiled, compile_cases.cpu_ops():
        out = compile_cases.fused_gather_attn(query, None, sparse, indices, sink, sliding_window_size = 0,
                                              scale = head_dim ** -0.5)
        out.float().sum().backward()
    grids = compiled["__grids__"]
    forward_launches = [name for name, _ in grids if name.startswith("_gather_attn_fwd")]
    assert len(forward_launches) == 2, forward_launches
    too_big = [(name, grid) for name, grid in grids if grid[1] > 65535 or grid[2] > 65535]
    assert not too_big, too_big[:4]
    assert out.shape == (batch, heads, seq, head_dim)
    assert query.grad.shape == query.shape and sparse.grad.shape == sparse.shape and sink.grad.shape == sink.shape


def test_more_heads_than_grid_limit_is_rejected():
    from unsloth_zoo._vendored.attn_gym.sparse.gather_attn.impl import gather_attn

    query = torch.zeros(1, 65536, 1, 16, dtype = torch.bfloat16)
    sparse = torch.zeros(1, 1, 1, 16, dtype = torch.bfloat16)
    with pytest.raises(ValueError, match = "65535 query heads"):
        gather_attn(query, None, sparse, torch.zeros(1, 1, 1, dtype = torch.int32), None, None, None, 0, True,
                    scale = 0.25, backend = "triton")


def test_zoo_gather_call_passes_heads_unpadded(monkeypatch):
    from unsloth_zoo import sparse_attention as sa

    seen = []

    def fake_gather(q, local, sparse, idxs, sink, *, sliding_window_size, scale):
        seen.append((tuple(q.shape), tuple(sink.shape)))
        return torch.zeros_like(q)

    monkeypatch.setattr(sa, "_gather_fn", lambda: fake_gather)
    q = torch.randn(2, 5, 4, 64, dtype = torch.bfloat16)
    kv = torch.randn(2, 7, 64, dtype = torch.bfloat16)
    idxs = torch.randint(-1, 7, (2, 5, 3), dtype = torch.int32)
    out = sa._sparse_attn_gather(q, kv, torch.zeros(4), idxs, 0.125)
    assert seen == [((2, 4, 5, 64), (4,))]
    assert out.shape == q.shape and out.is_contiguous()


def test_deterministic_mode_pins_the_first_config(monkeypatch):
    """Deterministic algorithms pin the first tile config, since timing picks can change accumulation order."""
    import triton.testing
    from unsloth_zoo._vendored.attn_gym._backends.triton import tune

    launched = []

    class Kernel:
        arg_names = ["x"]

        def __getitem__(self, grid):
            return lambda **kwargs: launched.append(kwargs["BLOCK"])

    configs = [triton.Config({"BLOCK": 16}), triton.Config({"BLOCK": 32})]
    tuner = tune.TritonTuner(Kernel(), configs, key = lambda args: ("k",))
    monkeypatch.setenv("UNSLOTH_ATTN_GYM_AUTOTUNE", "1")
    monkeypatch.setattr(triton.testing, "do_bench", lambda fn, **kw: (fn(), 2.0 if launched[-1] == 16 else 1.0)[1])
    with compile_cases.preserved_determinism():
        torch.use_deterministic_algorithms(True)
        tuner[(1,)](x = 0)
        assert launched == [16]
        torch.use_deterministic_algorithms(False)
        launched.clear()
        tuner[(1,)](x = 0)
        assert launched[-1] == 32


def test_zoo_gather_call_zero_heads(monkeypatch):
    from unsloth_zoo import sparse_attention as sa

    monkeypatch.setattr(sa, "_gather_fn", lambda: pytest.fail("gather_attn launched for zero heads"))
    q = torch.randn(1, 3, 0, 64, dtype = torch.bfloat16, requires_grad = True)
    kv = torch.randn(1, 5, 64, dtype = torch.bfloat16, requires_grad = True)
    out = sa._sparse_attn_gather(q, kv, None, torch.zeros(1, 3, 1, dtype = torch.int32), 0.125)
    out.float().sum().backward()
    assert out.shape == q.shape and torch.equal(kv.grad, torch.zeros_like(kv))


def test_wide_selection_avoids_atomic_grid_z(monkeypatch):
    """Head tiles x selection tiles can pass 65535 on atomic grid Z for very wide top-k."""
    heads, head_dim, seq, topk = 1, 64, 2, 16 * 65536
    g = torch.Generator().manual_seed(0)
    query = torch.randn(1, heads, seq, head_dim, generator = g).bfloat16().requires_grad_()
    sparse = torch.randn(1, 1, 64, head_dim, generator = g).bfloat16().requires_grad_()
    indices = torch.full((1, seq, topk), -1, dtype = torch.int32)
    indices[..., :8] = torch.arange(8, dtype = torch.int32)
    monkeypatch.setenv("UNSLOTH_ATTN_GYM_AUTOTUNE", "0")
    with address_width.compile_only() as compiled, compile_cases.cpu_ops():
        out = compile_cases.fused_gather_attn(query, None, sparse, indices, None, sliding_window_size = 0,
                                              scale = head_dim ** -0.5)
        out.float().sum().backward()
    grids = compiled["__grids__"]
    names = {name for name, _ in grids}
    assert "_gather_attn_bwd_dsparse_kv_shared_atomic" not in names, names
    assert "_gather_attn_bwd_dsparse_kv_shared" in names, names
    assert not [(name, grid) for name, grid in grids if grid[1] > 65535 or grid[2] > 65535]


def test_head_chunks_compile_few_specializations(monkeypatch):
    """H is a constexpr in the chunked kernel, so head chunks are powers of two to share compiles."""
    from unsloth_zoo._vendored.attn_gym.sparse.gather_attn.impl.triton import backward

    heads, head_dim, rope = 16, 64, 32

    def row_bytes(seq):
        return seq * (head_dim + rope) * 4

    monkeypatch.setattr(backward, "_PARTIALS_BUDGET", 64 * 1024)
    monkeypatch.setenv("UNSLOTH_ATTN_GYM_AUTOTUNE", "0")
    seqs = list(range(12, 120, 3))
    g = torch.Generator().manual_seed(0)
    with address_width.compile_only() as compiled, compile_cases.cpu_ops(), compile_cases.preserved_determinism():
        torch.use_deterministic_algorithms(True)
        for seq in seqs:
            query = torch.randn(1, heads, 4, head_dim, generator = g).bfloat16()
            query_rope = torch.randn(1, heads, 4, rope, generator = g).bfloat16()
            sparse = torch.randn(1, 1, seq, head_dim, generator = g).bfloat16().expand(1, heads, seq, head_dim)
            sparse_rope = torch.randn(1, 1, seq, rope, generator = g).bfloat16().expand(1, heads, seq, rope)
            indices = torch.randint(0, seq, (1, 4, 16), generator = g, dtype = torch.int32)
            backward._launch_backward(
                query, sparse, None, indices, None, None, torch.zeros(heads), None, None,
                torch.randn_like(query), torch.zeros(1, heads, 4), torch.randn_like(query), 0, True, 0.125,
                query_rope = query_rope, sparse_rope = sparse_rope, local_rope = None,
            )
    launches = [grid for name, grid in compiled["__grids__"] if name == "_gather_attn_bwd_dsparse_kv"]
    head_counts = {grid[1] for grid in launches}   # grid (sparse rows, batch * H), batch 1
    assert min(head_counts) < heads, head_counts
    assert head_counts <= {1, 2, 4, 8, 16}, sorted(head_counts)
    for seq, h, _ in launches:
        assert h == heads or h * row_bytes(seq) <= backward._PARTIALS_BUDGET, (seq, h)


def test_head_chunk_is_a_power_of_two_within_budget():
    from unsloth_zoo._vendored.attn_gym.sparse.gather_attn.impl.triton import backward

    budget = backward._PARTIALS_BUDGET
    for heads in (12, 64, 96, 128):
        seen = set()
        for seq in range(1024, 65537, 256):
            row_bytes = seq * (512 + 64) * 4   # DeepSeek-V4 width 512 + RoPE 64, FP32 partials
            chunk = backward._head_chunk(heads, row_bytes)
            assert 1 <= chunk <= heads
            assert chunk == heads or (chunk & (chunk - 1) == 0 and chunk * row_bytes <= budget), (heads, seq, chunk)
            seen.update({chunk, heads % chunk} - {0})
        assert len(seen) <= 2 * heads.bit_length(), (heads, sorted(seen))
        if heads == 96:
            assert seen <= {1, 2, 4, 8, 16, 32, 64, 96}, sorted(seen)


@pytest.mark.parametrize("layout", ["single_head", "zero_width_rope", "expanded_kv"])
def test_shared_forward_without_grad_is_not_split(layout, monkeypatch):
    import types

    heads, head_dim, seq, topk = 8, 64, 2, 16
    batch = 65535 // heads + 2
    g = torch.Generator().manual_seed(0)
    query = torch.randn(batch, heads, seq, head_dim, generator = g).bfloat16()
    sparse = torch.randn(batch, 1, seq, head_dim, generator = g).bfloat16()
    if layout == "expanded_kv":
        sparse = sparse.expand(batch, heads, seq, head_dim)
    elif layout == "zero_width_rope":
        query, sparse = (types.SimpleNamespace(latent = t, rope = t.new_empty(*t.shape[:-1], 0)) for t in (query, sparse))
    indices = torch.randint(-1, seq, (batch, seq, topk), generator = g, dtype = torch.int32)
    monkeypatch.setenv("UNSLOTH_ATTN_GYM_AUTOTUNE", "0")
    with torch.no_grad(), address_width.compile_only() as compiled, compile_cases.cpu_ops():
        out = compile_cases.fused_gather_attn(query, None, sparse, indices, torch.zeros(heads),
                                              sliding_window_size = 0, scale = head_dim ** -0.5)
    launches = [grid for name, grid in compiled["__grids__"] if name.startswith("_gather_attn_fwd")]
    assert len(launches) == 1 and launches[0][1] == batch, launches
    assert out.shape == (batch, heads, seq, head_dim)


def test_bare_shared_training_without_window_is_not_split(monkeypatch):
    heads, head_dim, seq, topk = 8, 64, 2, 16
    batch = 65535 // heads + 2
    g = torch.Generator().manual_seed(0)
    query = torch.randn(batch, heads, seq, head_dim, generator = g).bfloat16().requires_grad_()
    sparse = torch.randn(batch, 1, seq, head_dim, generator = g).bfloat16().requires_grad_()
    indices = torch.randint(-1, seq, (batch, seq, topk), generator = g, dtype = torch.int32)
    monkeypatch.setenv("UNSLOTH_ATTN_GYM_AUTOTUNE", "0")
    with address_width.compile_only() as compiled, compile_cases.cpu_ops():
        out = compile_cases.fused_gather_attn(query, None, sparse, indices, torch.zeros(heads),
                                              sliding_window_size = 0, scale = head_dim ** -0.5)
        out.float().sum().backward()
    grids = compiled["__grids__"]
    assert len([name for name, _ in grids if name.startswith("_gather_attn_fwd")]) == 1
    assert not [(name, grid) for name, grid in grids if grid[1] > 65535 or grid[2] > 65535]


@pytest.mark.parametrize("major, heads, expected", [(10, 4, True), (11, 1, True), (12, 4, False), (12, 16, True)])
def test_small_head_shared_schedule_capabilities(major, heads, expected, monkeypatch):
    """SM12x shared memory fits no D=512 config."""
    from unsloth_zoo._vendored.attn_gym.sparse.gather_attn.impl.triton.primitives import can_use_shared_kv_schedule

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (major, 0))
    query = torch.zeros(1, heads, 2, 512, dtype = torch.bfloat16)
    sparse = torch.zeros(1, 1, 2, 512, dtype = torch.bfloat16)
    assert can_use_shared_kv_schedule(query, sparse, None, 0) is expected


def test_compile_only_ignores_and_keeps_an_earlier_device_cache():
    import triton.language as tl

    @triton.jit
    def store_ones(x_ptr, BLOCK: tl.constexpr):
        tl.store(x_ptr + tl.arange(0, BLOCK), 1.0)

    x = torch.zeros(128)
    with address_width.compile_only(capability = 80):
        store_ones[(1,)](x, BLOCK = 128)
        earlier = store_ones.device_caches[0]
    assert earlier[2].arch == 80
    kernels_before = dict(earlier[0])
    store_ones.device_caches[0] = earlier

    with address_width.compile_only(capability = 100) as compiled:
        store_ones[(1,)](x, BLOCK = 64)
        inside = store_ones.device_caches[0]
        assert inside is not earlier
        assert inside[2].arch == 100
    assert compiled["store_ones"]
    assert store_ones.device_caches[0] is earlier
    assert dict(earlier[0]) == kernels_before
