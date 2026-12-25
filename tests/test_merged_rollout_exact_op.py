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

"""The reused host store of the exact fold, and folds that fail part way.

The host store comes from an arena that grows in place and allocates nothing once a repeated fold / unfold loop is
warm. Without CUDA the kernel runs under TRITON_INTERPRET=1 in a subprocess (test_cpu_interpreter_ops)."""

import gc
import os
import subprocess
import sys
from unittest import mock

import pytest
import torch

from unsloth_zoo import merged_rollout_exact as ex


def _bits(t):
    return t.view(torch.int16)


def _cuda():
    return torch.cuda.is_available() and ex.triton is not None


def _case(device, n, k, rank = 4, seed = 0, dtype = torch.float16):
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(n, k, generator = g) * 0.02).to(dtype).to(device)
    A = torch.randn(rank, k, generator = g).to(dtype).to(device)
    B = torch.randn(n, rank, generator = g).to(dtype).to(device)
    return W, A, B


def _lists(device, count, seed, scale = 1e-3, rows = 32):
    """ws, As, Bs * scale for `count` weights of rows, 2 * rows, ... rows, plus copies of the weights."""
    cases = [_case(device, rows * (i + 1), 256, seed = seed + i) for i in range(count)]
    ws, As, Bs = [c[0] for c in cases], [c[1] for c in cases], [c[2] * scale for c in cases]
    return ws, As, Bs, [w.clone() for w in ws]


def _restored(ws, before):
    for w, w0 in zip(ws, before):
        assert torch.equal(_bits(w), _bits(w0))


def _fresh_arenas(device):
    # Leased until gc.collect() frees the traceback cycle, or clear() keeps the old chunk.
    gc.collect()
    for arena in ex._ARENAS.values():
        arena.clear()
    return "pageable" if device == "cpu" else "pinned"


def _targets(ws, As, Bs, scale):
    return [ex.ExactFoldTarget(W.unsqueeze(0), A.unsqueeze(0), B.unsqueeze(0), scale) for W, A, B in zip(ws, As, Bs)]


def run_arena_growth(device):
    kind = _fresh_arenas(device)
    with mock.patch.object(ex, "_ARENA_MIN_BYTES", 64):
        # Growing stores with several live at once: every fold gets room, live stores never move, all restore.
        ws, As, Bs, before = _lists(device, 4, seed = 10, scale = 1)
        targets = _targets(ws, As, Bs, 3.0)
        for t in targets:
            ex.exact_fold([t])
        stats = ex.host_arena_stats()[kind]
        assert stats["live"] == 4 and stats["chunks"] >= 2, stats
        ex.exact_unfold(targets)
        _restored(ws, before)
        stats = ex.host_arena_stats()[kind]
        assert stats["live"] == 0 and stats["chunks"] == 1, stats


def run_arena_reuse(device):
    kind = _fresh_arenas(device)
    ws, As, Bs = zip(*(_case(device, 64, 256, seed = 20 + i) for i in range(3)))
    before = [W.clone() for W in ws]
    allocations = []
    for cycle in range(5):
        targets = _targets(ws, As, Bs, 1.0 + cycle)
        ex.exact_fold(targets)
        ex.exact_unfold(targets)
        allocations.append(ex.host_arena_stats()[kind]["allocations"])
    _restored(ws, before)
    # Warm after the first cycle: no host allocation in cycles 2 to 5.
    assert allocations[1:] == [allocations[0]] * 4, allocations


def run_arena_outlives_inference_mode(device):
    # A first cycle under inference_mode must not leave inference tensors in the arena for later cycles.
    _fresh_arenas(device)
    ws, As, Bs = zip(*(_case(device, 64, 256, seed = 25 + i) for i in range(2)))
    before = [W.clone() for W in ws]
    for mode in (True, False):
        with torch.inference_mode(mode):
            targets = _targets(ws, As, Bs, 2.0)
            ex.exact_fold(targets)
            ex.exact_unfold(targets)
    _restored(ws, before)


def test_failed_coalesce_leaves_a_consistent_arena():
    # A refused allocation while merging chunks must not leave stale cursors that hand out the same memory twice.
    arena = ex._HostArena(False)
    with mock.patch.object(ex, "_ARENA_MIN_BYTES", 64):
        leases = [arena.take(64), arena.take(64)]
        assert len(arena.chunks) == 2
        with mock.patch.object(arena, "_new", side_effect = RuntimeError("refused")):
            for lease in leases[:-1]:
                lease.release()
            with pytest.raises(RuntimeError, match = "refused"):
                leases[-1].release()
        assert len(arena.chunks) == len(arena.used)
        a, b = arena.take(64), arena.take(64)
        assert a.buffer.data_ptr() != b.buffer.data_ptr()


def run_hip_escapes_per_target(device):
    # ROCm restores each target's escapes on its own (one launch cannot address other allocations there).
    ws, As, Bs, before = _lists(device, 3, seed = 95, scale = 1)
    with mock.patch.object(torch.version, "hip", "7.0"), mock.patch.object(ex, "_escape_slice", wraps = ex._escape_slice) as per:
        targets = _targets(ws, As, Bs, 0.5)
        ex.exact_fold(targets)
        ex.exact_unfold(targets)
    _restored(ws, before)
    assert per.call_count > 0


def _host_ops(fn):
    # aten calls made by fn outside the kernel launches (the interpreter's own tensor traffic is not counted).
    from torch.utils._python_dispatch import TorchDispatchMode
    state = {"ops": 0, "in_kernel": 0}

    class Count(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            if not state["in_kernel"]: state["ops"] += 1
            return func(*args, **(kwargs or {}))

    kernel = ex._exact_merge_kernel

    class Launcher:
        def __getitem__(self, grid):
            def run(*args, **kwargs):
                state["in_kernel"] += 1
                try:
                    return kernel[grid](*args, **kwargs)
                finally:
                    state["in_kernel"] -= 1
            return run

    ex._exact_merge_kernel = Launcher()
    try:
        with Count():
            fn()
    finally:
        ex._exact_merge_kernel = kernel
    return state["ops"]


def run_batched_store(device):
    # One exact_fold call shares one store: the host work of a fold must not grow with the number of weights.
    kind = _fresh_arenas(device)
    # Leases other checks left live are not this check's.
    live = ex.host_arena_stats()[kind]["live"]
    cases = []
    for i in range(6):
        dtype = torch.float16 if i % 2 else torch.bfloat16
        W, A, B = _case(device, 32 * (1 + i % 3), 128 * (1 + i % 2), seed = 40 + i, dtype = dtype)
        W[0, :8] = 2.0**-20   # tiny weights under a large delta: escapes in some targets, at varying offsets
        cases.append((W, A, B * (1.0, 1e-4, 1e-5)[i % 3]))
    before = [W.clone() for W, _, _ in cases]

    def targets_of(cs):
        return _targets(*zip(*cs), 0.5)

    ops = {}
    for n in (2, 6):
        ts = targets_of(cases[:n])
        ex.exact_fold(ts)   # warm-up
        ex.exact_unfold(ts)
        ts = targets_of(cases[:n])
        ops[n] = _host_ops(lambda ts = ts: ex.exact_fold(ts))
        if n == 6:
            # Both store forms in one call: the small adapters indexed, the large ones on the stream.
            assert set(ts[0].store.indexed) == {True, False}, ts[0].store.indexed
            assert ex.host_arena_stats()[kind]["live"] == live + 1, ex.host_arena_stats()
            assert sum(t.host_idx.numel() for t in ts) > 0 and sum(t.host_words.numel() for t in ts) > 0
            # Unfold in two parts: the store is shared, so it must stay readable (and leased) until the last target.
            ex.exact_unfold(ts[2:5])
            assert ex.host_arena_stats()[kind]["live"] == live + 1
            _restored([c[0] for c in cases[2:5]], before[2:5])
        ex.exact_unfold(ts)
        if n == 6:
            assert ex.host_arena_stats()[kind]["live"] == live
        _restored([c[0] for c in cases[:n]], before[:n])
    assert ops[6] == ops[2], ops
    # Folded targets dropped without an unfold (an aborted rollout) give their shared lease back at once.
    ts = targets_of([(W.clone(), A, B) for W, A, B in cases[:3]])
    ex.exact_fold(ts)
    assert ex.host_arena_stats()[kind]["live"] == live + 1
    if device == "cuda":
        # Offloaded on a side stream: the dropped lease waits for that copy before its slice can be handed out again.
        stream = torch.cuda.Stream()
        ts = targets_of([(W.clone(), A, B) for W, A, B in cases[:3]])
        ex.exact_fold(ts, stream = stream)
        store = ts[0].store
        assert store.lease.pending is store.ready is not None
        del store
    del ts
    assert ex.host_arena_stats()[kind]["live"] == live


@pytest.mark.skipif(not _cuda(), reason = "needs CUDA + Triton")
@pytest.mark.parametrize("how", ["refused", "disabled"])
def test_ops_fold_exactly_without_pinned_memory(monkeypatch, how):
    # Pinning refused (WSL2) or disabled: stores and escape tables fall back to pageable memory, still exact.
    if how == "disabled":
        monkeypatch.setenv("UNSLOTH_DISABLE_PINNED_MEMORY", "1")
    else:
        def refuse(*args, **kwargs):
            raise RuntimeError("pinned memory refused")

        monkeypatch.setattr(torch.Tensor, "pin_memory", refuse)
        # A fresh pool: a pinned chunk left by an earlier test would be reused.
        monkeypatch.setitem(ex._ARENAS, True, ex._HostArena(True))
        monkeypatch.setattr(ex._ARENAS[True], "_new", lambda nbytes: refuse())
    ws, As, Bs, before = _lists("cuda", 2, seed = 90, rows = 64)
    stream = torch.cuda.Stream()
    targets = _targets(ws, As, Bs, 0.5)
    ex.exact_fold(targets, stream = stream)
    assert not targets[0].store.host.is_pinned()
    ex.exact_unfold(targets, stream = stream)
    torch.cuda.synchronize()
    _restored(ws, before)


def test_dropped_lease_waits_for_its_pending_copy():
    # A lease dropped before its unfold waits for its pending copy, and frees the slice even if that wait raises.
    arena = ex._HostArena(False)
    order = []

    class Event:
        def __init__(self, fail = False):
            self.fail = fail

        def synchronize(self):
            order.append(("sync", arena.live))
            if self.fail:
                raise RuntimeError("copy failed")

    lease = arena.take(100)
    lease.pending = Event()
    del lease
    assert order == [("sync", 1)] and arena.live == 0
    lease = arena.take(100)
    lease.pending = Event(fail = True)
    with pytest.raises(RuntimeError):
        lease.release()
    assert arena.live == 0 and lease.pending is None


def run_empty_tiles(device):
    # Rows 96.. (B = 0) take the fast path; rows 32..95 keep a stream for exponent crossings.
    def variants():
        caches = getattr(ex._exact_merge_kernel, "device_caches", None) or {}
        return {key: set(kernels[0]) for key, kernels in caches.items()}

    # Other tests in the process may have compiled variants for other shapes already: count only this run's.
    seen = variants()
    g = torch.Generator().manual_seed(7)
    for dtype in (torch.float16, torch.bfloat16):
        W = (torch.randn(160, 512, generator = g) * 0.02).to(dtype).to(device)
        W[5, :7] = torch.tensor([0.0, -0.0, 6e-8, -6e-8, 1e-3, 60000.0, -1e-6]).to(dtype)
        A = (torch.randn(4, 512, generator = g) * 0.05).to(device)
        B = (torch.randn(160, 4, generator = g) * 0.0002).to(device)
        B[:32] *= 300
        B[96:] = 0
        W0 = W.clone()
        t = ex.ExactFoldTarget(W.unsqueeze(0), A.unsqueeze(0), B.unsqueeze(0), 0.5)
        ex.exact_fold([t])
        wcnt = t.host_wcnt.to(torch.int64)
        assert (wcnt == 0).any() and (wcnt > 0).any(), wcnt
        assert not torch.equal(_bits(W), _bits(W0))
        ex.exact_unfold([t])
        assert torch.equal(_bits(W), _bits(W0)), dtype
    if device == "cuda":
        for key, kernels in variants().items():
            # One compiled variant per pass (count / fold / unfold) and weight dtype: fp16 and bf16 here.
            new = kernels - seen.get(key, set())
            assert len(new) <= 6, len(new)


def run_fold_failure_can_be_undone(device):
    # A fold that raises after changing the weights (offload fails) is undone bit for bit from the store on the device.
    ws, As, Bs, before = _lists(device, 2, seed = 70)
    targets = _targets(ws, As, Bs, 0.5)
    with mock.patch.object(ex, "_offload", side_effect = RuntimeError("offload failed")):
        with pytest.raises(RuntimeError, match = "offload failed"):
            ex.exact_fold(targets)
    assert all(t.folded for t in targets)
    ex.exact_unfold(targets)
    _restored(ws, before)
    targets = _targets(ws, As, Bs, 0.5)
    ex.exact_fold(targets)
    ex.exact_unfold(targets)
    _restored(ws, before)


def run_unfold_failure_can_be_retried(device):
    # An unfold that raises before restoring (launch OOM) leaves the targets folded; a retry restores bit for bit.
    ws, As, Bs, before = _lists(device, 2, seed = 75)
    targets = _targets(ws, As, Bs, 0.5)
    ex.exact_fold(targets)
    with mock.patch.object(ex, "_launch", side_effect = RuntimeError("out of memory")):
        with pytest.raises(RuntimeError, match = "out of memory"):
            ex.exact_unfold(targets)
    assert all(t.folded and not t.restoring for t in targets)
    ex.exact_unfold(targets)
    _restored(ws, before)


def run_partial_unfold_is_not_retried(device):
    # A failed unfold after inverse kernels ran refuses a retry, which would subtract twice.
    ws, As, Bs, before = _lists(device, 2, seed = 80)
    targets = _targets(ws, As, Bs, 0.5)
    ex.exact_fold(targets)
    # CUDA writes one escape table; ROCm writes per-target slices: fail whichever writer runs.
    oom = torch.OutOfMemoryError("out of memory")
    with mock.patch.object(ex, "_write_escape_table", side_effect = oom), mock.patch.object(ex, "_write_escape_slice", side_effect = oom):
        with pytest.raises(torch.OutOfMemoryError):
            ex.exact_unfold(targets)
    after = [_bits(w).clone() for w in ws]
    with pytest.raises(RuntimeError, match = "cannot retry"):
        ex.exact_unfold(targets)
    assert all(torch.equal(_bits(w), a) for w, a in zip(ws, after))


def run_all(device):
    run_empty_tiles(device)
    run_partial_unfold_is_not_retried(device)
    run_fold_failure_can_be_undone(device)
    run_unfold_failure_can_be_retried(device)
    run_arena_growth(device)
    run_arena_reuse(device)
    run_arena_outlives_inference_mode(device)
    run_hip_escapes_per_target(device)
    run_batched_store(device)


@pytest.mark.skipif(not _cuda(), reason = "needs CUDA + Triton")
def test_ops_on_cuda():
    run_all("cuda")


@pytest.mark.skipif(_cuda() or ex.triton is None, reason = "CUDA runs the checks directly; this is the CPU interpreter")
def test_cpu_interpreter_ops():
    root = os.path.dirname(os.path.dirname(os.path.abspath(ex.__file__)))
    path = os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH", "")) if p)
    env = dict(os.environ, TRITON_INTERPRET = "1", CUDA_VISIBLE_DEVICES = "", PYTHONPATH = path)
    result = subprocess.run([sys.executable, __file__], env = env, capture_output = True, text = True, timeout = 1800)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "OPS OK" in result.stdout


if __name__ == "__main__":
    assert os.environ.get("TRITON_INTERPRET") == "1", "run under TRITON_INTERPRET=1"
    run_all("cpu")
    print("OPS OK")
