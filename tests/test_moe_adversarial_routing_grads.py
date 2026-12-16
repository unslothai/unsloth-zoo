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

import zlib

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from unsloth_zoo.temporary_patches import moe_utils as MU

CUDA = torch.cuda.is_available()


def _cuda_dtype():
    try:
        native = torch.cuda.is_bf16_supported(including_emulation = False)
    except TypeError:
        native = torch.cuda.is_bf16_supported()
    return torch.bfloat16 if native else torch.float16


E, H, I, R, SCALE = 6, 32, 24, 4, 2.0
ALPHA, LIMIT = 1.702, 7.0
_ENV = (
    "UNSLOTH_MOE_GROUPED_TRITON", "UNSLOTH_DISABLE_MOE_TRITON", "UNSLOTH_MOE_RECOMPUTE", "UNSLOTH_MOE_LORA_FOLD",
    "UNSLOTH_MOE_SELECTIVE_DEQUANT", "UNSLOTH_MOE_GATEGRAD", "UNSLOTH_MOE_BACKEND",
)


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising = False)
    MU._TRITON_GROUPED_MM_POLICY.clear()
    try:
        from unsloth_zoo.temporary_patches import moe_lora_fold as LF
        for key in LF.LORA_FOLD_STATS:
            LF.LORA_FOLD_STATS[key] = 0
    except ImportError:
        pass
    yield
    MU._TRITON_GROUPED_MM_POLICY.clear()


class Qwen3Experts(nn.Module):
    def __init__(self, device, dtype, trainable, seed = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.num_experts = E
        self.gate_up_proj = nn.Parameter(
            (torch.randn(E, 2 * I, H, generator = g) * H ** -0.5).to(device, dtype), requires_grad = trainable)
        self.down_proj = nn.Parameter(
            (torch.randn(E, H, I, generator = g) * I ** -0.5).to(device, dtype), requires_grad = trainable)
        self.act_fn = nn.SiLU()


class GptOssExperts(nn.Module):
    def __init__(self, device, dtype, trainable, seed = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.num_experts, self.hidden_size, self.expert_dim = E, H, I
        self.alpha, self.limit = ALPHA, LIMIT
        p = lambda *s, scale: nn.Parameter(
            (torch.randn(*s, generator = g) * scale).to(device, dtype), requires_grad = trainable)
        self.gate_up_proj = p(E, H, 2 * I, scale = H ** -0.5)
        self.gate_up_proj_bias = p(E, 2 * I, scale = 0.1)
        self.down_proj = p(E, I, H, scale = I ** -0.5)
        self.down_proj_bias = p(E, H, scale = 0.1)
        self._unsloth_grouped_mm_format = True


def _expert_fp64(gptoss, p, e, h, lora):
    """One expert on fp64 rows h: HF eager semantics per layout, plus the expert LoRA."""
    mm1 = h @ (p["gate_up_proj"][e] if gptoss else p["gate_up_proj"][e].t())
    if lora is not None:
        mm1 = mm1 + SCALE * (h @ lora[0][e]) @ lora[1][e]
    if gptoss:
        mm1 = mm1 + p["gate_up_proj_bias"][e]
        gate, up = mm1[..., ::2].clamp(max = LIMIT), mm1[..., 1::2].clamp(min = -LIMIT, max = LIMIT)
        act = (up + 1) * (gate * torch.sigmoid(gate * ALPHA))
    else:
        gate, up = mm1.chunk(2, dim = -1)
        act = F.silu(gate) * up
    y = act @ (p["down_proj"][e] if gptoss else p["down_proj"][e].t())
    if lora is not None:
        y = y + SCALE * (act @ lora[2][e]) @ lora[3][e]
    if gptoss:
        y = y + p["down_proj_bias"][e]
    return y


def _oracle(mod, x0, idx, w0, lora0, gy):
    """fp64 per-token reference over exactly the forward's selected experts."""
    gptoss = isinstance(mod, GptOssExperts)
    x = x0.detach().cpu().double().requires_grad_(True)
    w = w0.detach().cpu().double().requires_grad_(True)
    names = [n for n, _ in _stacks(mod)]
    p = {n: getattr(mod, n).detach().cpu().double().requires_grad_(lora0 is None) for n in names}
    lora = None if lora0 is None else [t.detach().cpu().double().requires_grad_(True) for t in lora0]
    rows = []
    for t in range(x.shape[0]):
        y = torch.zeros(x.shape[1], dtype = torch.float64)
        for j in range(idx.shape[1]):
            e = int(idx[t, j])
            y = y + w[t, j] * _expert_fp64(gptoss, p, e, x[t : t + 1], lora)[0]
        rows.append(y)
    out = torch.stack(rows)
    (out * gy.double()).sum().backward()
    grads = [p[n].grad for n in names] if lora0 is None else [t.grad for t in lora]
    return out.detach(), x.grad, w.grad, grads


def _stacks(mod):
    names = ["gate_up_proj", "down_proj"]
    if isinstance(mod, GptOssExperts):
        names += ["gate_up_proj_bias", "down_proj_bias"]
    return [(n, getattr(mod, n)) for n in names]


def _renorm_topk(logits, k):
    w, idx = torch.topk(torch.softmax(logits.double(), -1), k, -1)
    return idx, (w / w.sum(-1, keepdim = True)).float()


def _routing(name, T, g):
    if name == "tied_logits":
        logits = torch.randint(0, 2, (T, E), generator = g).float()
        logits[: T // 2] = 0.0
        return _renorm_topk(logits, 2)
    if name == "all_one_expert":
        return torch.full((T, 1), 2, dtype = torch.long), torch.ones(T, 1)
    if name == "two_experts_reversed_equal_scores":
        idx = torch.tensor([[4, 1]]).repeat(T, 1)
        return idx, torch.full((T, 2), 0.5)
    if name == "mostly_empty":
        pool = torch.tensor([0, 3, 5])
        a = pool[torch.randint(0, 3, (T,), generator = g)]
        b = pool[(torch.randint(1, 3, (T,), generator = g) + torch.searchsorted(pool, a)) % 3]
        w = torch.rand(T, 2, generator = g) + 0.1
        return torch.stack([a, b], 1), w / w.sum(-1, keepdim = True)
    if name == "skewed_k3":
        logits = torch.randn(T, E, generator = g)
        logits[:, 1] += 3.0
        logits[:, 4] -= 50.0
        return _renorm_topk(logits, 3)
    if name == "int32_ids":
        logits = torch.randn(T, E, generator = g)
        idx, w = _renorm_topk(logits, 2)
        return idx.to(torch.int32), w
    if name == "single_token":
        return torch.tensor([[5, 0]]), torch.tensor([[0.5, 0.5]])
    if name == "k_equals_E":
        return _renorm_topk(torch.randn(T, E, generator = g), E)
    raise KeyError(name)


ROUTINGS = [
    "tied_logits", "all_one_expert", "two_experts_reversed_equal_scores", "mostly_empty", "skewed_k3",
    "int32_ids", "single_token", "k_equals_E",
]


def _grouped_on_cpu(monkeypatch):
    # No torch._grouped_mm verdict on CPU: run forward_native_grouped_mm over its per-group fallback (_ManualGroupedMM).
    monkeypatch.setattr(MU, "_GROUPED_MM_RUNTIME_LATCHED", [True])


BACKENDS = {
    "loop": (lambda: MU.forward_native_moe_loop, {}, True, True, None),
    "grouped": (lambda: MU.forward_native_grouped_mm, {"UNSLOTH_MOE_GROUPED_TRITON": "0"}, True, True, "cpu_latch"),
    "grouped_recompute": (lambda: MU.forward_native_grouped_mm,
                          {"UNSLOTH_MOE_GROUPED_TRITON": "0", "UNSLOTH_MOE_RECOMPUTE": "1"}, True, True, "cpu_latch"),
    "grouped_pinned": (lambda: MU.forward_native_grouped_mm,
                       {"UNSLOTH_MOE_GROUPED_TRITON": "0", "UNSLOTH_MOE_RECOMPUTE": "0"}, True, True, "cpu_latch"),
    "grouped_gategrad": (lambda: MU.forward_native_grouped_mm,
                         {"UNSLOTH_MOE_GROUPED_TRITON": "0", "UNSLOTH_MOE_GATEGRAD": "1"}, True, True, "cpu_latch"),
    "grouped_det_gather": (lambda: MU.forward_native_grouped_mm, {"UNSLOTH_MOE_GROUPED_TRITON": "0"}, True, True,
                           "det_gather"),
    "grouped_triton": (lambda: MU.forward_native_grouped_mm,
                       {"UNSLOTH_MOE_GROUPED_TRITON": "1", "UNSLOTH_MOE_LORA_FOLD": "0"}, False, True,
                       "triton"),
    "grouped_triton_fold": (lambda: MU.forward_native_grouped_mm,
                            {"UNSLOTH_MOE_GROUPED_TRITON": "1", "UNSLOTH_MOE_LORA_FOLD": "1"}, False, True, "triton"),
    "unsloth_triton": (lambda: MU.forward_triton_grouped_gemm, {}, False, True, "big_dims"),
}


def _params(device):
    out = []
    for backend, (_, _, cpu_ok, cuda_ok, _) in BACKENDS.items():
        if (device == "cpu" and not cpu_ok) or (device == "cuda" and not cuda_ok):
            continue
        for layout in ("qwen3", "gptoss"):
            for mode in ("full", "lora"):
                if layout == "gptoss" and backend == "unsloth_triton":
                    continue   # interleaved gate_up never takes the Triton grouped GEMM
                if mode == "full" and backend in ("grouped_triton_fold",):
                    continue
                for routing in ROUTINGS:
                    out.append(pytest.param(backend, layout, mode, routing, id = f"{backend}-{layout}-{mode}-{routing}"))
    return out


def _setup(device, monkeypatch, backend):
    fwd, env, _, _, extra = BACKENDS[backend]
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    MU._TRITON_GROUPED_MM_POLICY.clear()
    if extra == "cpu_latch" and device == "cpu":
        _grouped_on_cpu(monkeypatch)
    if backend == "grouped_recompute":
        # _base_is_recomputable also needs torch._grouped_mm (absent on CPU and T4); waive only that check, and
        # count the recompute backward so a silent fallback to the pinned path fails.
        plain_recomputable, plain_backward = MU._base_is_recomputable, MU._GroupedMMRecompute.backward

        def recomputable(source):
            with monkeypatch.context() as m:
                m.setattr(MU, "_check_torch_grouped_mm_supported", lambda *a, **k: True)
                return plain_recomputable(source)

        def backward(ctx, grad_output):
            ENGAGED["recompute"] = ENGAGED.get("recompute", 0) + 1
            return plain_backward(ctx, grad_output)
        monkeypatch.setattr(MU, "_base_is_recomputable", recomputable)
        monkeypatch.setattr(MU._GroupedMMRecompute, "backward", staticmethod(backward))
    if extra == "det_gather":
        # gather_routed_rows takes _RoutedRowGather only under torch.compile; force it eagerly so its backward runs.
        plain = MU.gather_routed_rows

        def gather(hidden_states, sorted_indices, top_k):
            if hidden_states.requires_grad and sorted_indices.numel() == hidden_states.shape[0] * top_k:
                ENGAGED["det_gather"] = ENGAGED.get("det_gather", 0) + 1
                return MU._RoutedRowGather.apply(hidden_states, sorted_indices, top_k)
            return plain(hidden_states, sorted_indices, top_k)
        monkeypatch.setattr(MU, "gather_routed_rows", gather)
        if device == "cpu":
            _grouped_on_cpu(monkeypatch)
    if extra == "triton":
        from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG
        if MG.triton is None or not MG.triton_grouped_available(torch.device("cuda")):
            pytest.skip("Triton grouped GEMM unavailable")
    return _engaged(monkeypatch, backend, fwd())


ENGAGED = {}


def _engaged(monkeypatch, backend, fwd):
    """Counts calls into the named kernel, so a path that silently declines is not reported as run."""
    ENGAGED.clear()

    def count(module, name, key):
        inner = getattr(module, name)

        def wrapped(*args, **kwargs):
            ENGAGED[key] = ENGAGED.get(key, 0) + 1
            return inner(*args, **kwargs)
        monkeypatch.setattr(module, name, wrapped)

    if backend.startswith("grouped_triton"):
        count(MU, "_triton_grouped_mm", "triton")
    if backend == "unsloth_triton":
        interface = pytest.importorskip("unsloth.kernels.moe.grouped_gemm.interface", reason = "needs unsloth installed")
        count(interface, "grouped_gemm", "triton")
    return fwd


def _require_engaged(backend, mode = "lora"):
    if backend == "grouped_recompute" and mode == "lora":
        assert ENGAGED.get("recompute"), "the frozen-base recompute backward never ran"
    if backend == "grouped_det_gather":
        assert ENGAGED.get("det_gather"), "the fixed-order routed row gather never ran"
    if backend.startswith("grouped_triton") or backend == "unsloth_triton":
        if not ENGAGED.get("triton"):
            pytest.skip(f"{backend}: the Triton kernel declined on this card (not run)")
    if backend == "grouped_triton":
        # The fold defaults on, so this case pins it off to keep the separated LoRA backward covered.
        from unsloth_zoo.temporary_patches import moe_lora_fold as LF
        assert not (LF.LORA_FOLD_STATS.get("fold") or LF.LORA_FOLD_STATS.get("accumulate")), LF.LORA_FOLD_STATS
    if backend == "grouped_triton_fold":
        from unsloth_zoo.temporary_patches import moe_lora_fold as LF
        if not (LF.LORA_FOLD_STATS.get("fold") or LF.LORA_FOLD_STATS.get("accumulate")):
            pytest.skip("the LoRA fold declined on this card (not run)")


def _run(fwd, mod, x0, idx, w0, lora0, gy, dtype):
    x = x0.detach().to(dtype).requires_grad_(True)
    w = w0.detach().to(dtype).requires_grad_(True)
    for _, p in _stacks(mod):
        p.grad = None
    if lora0 is not None:
        lora = [p.detach().clone().requires_grad_(True) for p in lora0]
        setattr(mod, MU.moe_lora_stash_name("gate_up_proj"), (lora[0], lora[1], SCALE))
        setattr(mod, MU.moe_lora_stash_name("down_proj"), (lora[2], lora[3], SCALE))
    y = fwd(mod, x, idx, w)
    for name in ("gate_up_proj", "down_proj"):
        mod.__dict__.pop(MU.moe_lora_stash_name(name), None)
    (y.float() * gy.to(y.device).float()).sum().backward()
    grads = [p.grad for _, p in _stacks(mod)] if lora0 is None else [p.grad for p in lora]
    return y.detach(), x.grad, w.grad, grads


def _rel(a, ref):
    a, ref = a.detach().double().cpu(), ref.detach().double().cpu()
    return ((a - ref).norm() / ref.norm().clamp_min(1e-30)).item()


def _check(device, monkeypatch, backend, layout, mode, routing, dtype, tol):
    fwd = _setup(device, monkeypatch, backend)
    # crc32, not hash(): str hashing is salted per process, so hash() would change the data every run.
    g = torch.Generator().manual_seed(zlib.crc32(f"{layout}/{mode}/{routing}".encode()) % 1000)
    global H, I
    dims = (H, I)
    if BACKENDS[backend][4] == "big_dims":
        # The Triton grouped GEMM tiles need hidden / intermediate sizes of at least one tile.
        H, I = 128, 64
    try:
        T = 1 if routing == "single_token" else 37
        Cls = Qwen3Experts if layout == "qwen3" else GptOssExperts
        mod = Cls(device, dtype, trainable = mode == "full")
        x0 = torch.randn(T, H, generator = g)
        idx, w0 = _routing(routing, T, g)
        lora0 = None
        if mode == "lora":
            din_gu, dout_gu = H, 2 * I
            lora0 = [
                torch.randn(E, din_gu, R, generator = g) * din_gu ** -0.5,
                torch.randn(E, R, dout_gu, generator = g) * 0.5,
                torch.randn(E, I, R, generator = g) * I ** -0.5,
                torch.randn(E, R, H, generator = g) * 0.5,
            ]
        gy = torch.randn(T, H, generator = g)
        # The oracle reads the module's own (rounded) weights, so only the kernel's arithmetic differs.
        ref = _oracle(mod, x0.to(dtype), idx, w0.to(dtype), lora0, gy)
        got = _run(fwd, mod, x0.to(device), idx.to(device), w0.to(device),
                   None if lora0 is None else [p.to(device) for p in lora0], gy, dtype)
    finally:
        H, I = dims
    _require_engaged(backend, mode)
    names = ["out", "dX", "d_routing_weights"]
    for name, a, b in zip(names, got[:3], ref[:3]):
        assert a is not None, name
        err = _rel(a, b)
        assert err < tol, f"{backend}/{layout}/{mode}/{routing}: {name} rel err {err:.3e} >= {tol}"
    selected = torch.zeros(E, dtype = torch.bool)
    selected[idx.reshape(-1).long().unique()] = True
    stack_names = [n for n, _ in _stacks(mod)] if mode == "full" else ["A_gate_up", "B_gate_up", "A_down", "B_down"]
    for name, a, b in zip(stack_names, got[3], ref[3]):
        assert a is not None, name
        a = a.detach().double().cpu()
        err = _rel(a, b)
        assert err < tol, f"{backend}/{layout}/{mode}/{routing}: d{name} rel err {err:.3e} >= {tol}"
        per_expert = a.reshape(E, -1).abs().amax(-1)
        assert torch.all(per_expert[~selected] == 0), f"d{name}: unselected experts got {per_expert[~selected]}"
        assert torch.all(per_expert[selected] > 0), f"d{name}: selected experts got {per_expert[selected]}"


@pytest.mark.parametrize("backend, layout, mode, routing", _params("cpu"))
def test_cpu_backward_matches_forward_routing(monkeypatch, backend, layout, mode, routing):
    _check("cpu", monkeypatch, backend, layout, mode, routing, torch.float32, 2e-5)


@pytest.mark.skipif(not CUDA, reason = "needs CUDA")
@pytest.mark.parametrize("backend, layout, mode, routing", _params("cuda"))
def test_cuda_backward_matches_forward_routing(monkeypatch, backend, layout, mode, routing):
    if backend == "grouped" or backend.startswith("grouped_"):
        if backend in ("grouped", "grouped_recompute", "grouped_pinned", "grouped_gategrad", "grouped_det_gather") \
                and not MU._check_torch_grouped_mm_supported():
            monkeypatch.setattr(MU, "_GROUPED_MM_RUNTIME_LATCHED", [True])
    _check("cuda", monkeypatch, backend, layout, mode, routing, _cuda_dtype(), 3e-2)


@pytest.mark.skipif(not CUDA, reason = "needs CUDA")
@pytest.mark.parametrize("pattern", ["all_one", "two_hot", "ties_random", "empty_tail"])
@pytest.mark.parametrize("rows", [7, 4096, 70000])
def test_cuda_routing_sort_matches_stable_argsort(pattern, rows):
    from unsloth_zoo.temporary_patches import moe_routing_triton as RT
    g = torch.Generator().manual_seed(rows)
    k, n_exp = 4, 64
    if pattern == "all_one":
        idx = torch.full((rows, k), 7)
    elif pattern == "two_hot":
        idx = torch.tensor([[3, 9, 3, 9]]).repeat(rows, 1)
    elif pattern == "ties_random":
        idx = torch.randint(0, 3, (rows, k), generator = g)
    else:
        idx = torch.randint(0, n_exp // 2, (rows, k), generator = g)
    idx = idx.cuda()
    if not RT.triton_routing_available(idx.device):
        pytest.skip("Triton routing sort unavailable")
    got = RT._launch(idx, n_exp)
    ref = RT.torch_moe_routing_sort(idx, n_exp)
    for a, b in zip(got, ref):
        assert torch.equal(a, b)


# Residual step per visit: keeps three gated visits inside the fp16 range.
LOOP_STEP = 0.25


def _looped_case(device, monkeypatch, backend, checkpointed, dtype, tol):
    fwd = _setup(device, monkeypatch, backend)
    g = torch.Generator().manual_seed(11)
    T = 29
    mod = Qwen3Experts(device, dtype, trainable = False)
    lora0 = [
        torch.randn(E, H, R, generator = g) * H ** -0.5, torch.randn(E, R, 2 * I, generator = g) * 0.1,
        torch.randn(E, I, R, generator = g) * I ** -0.5, torch.randn(E, R, H, generator = g) * 0.1,
    ]
    routes = [_routing("tied_logits", T, g), _routing("mostly_empty", T, g), _routing("all_one_expert", T, g)]
    x0 = torch.randn(T, H, generator = g)
    gy = torch.randn(T, H, generator = g)

    p = {n: getattr(mod, n).detach().cpu().double() for n in ("gate_up_proj", "down_proj")}
    lo = [t.double().requires_grad_(True) for t in lora0]
    x = x0.to(dtype).double().requires_grad_(True)
    ws = [w.to(dtype).double().requires_grad_(True) for _, w in routes]
    h = x
    for (idx, _), w in zip(routes, ws):
        rows = []
        for t in range(T):
            y = torch.zeros(H, dtype = torch.float64)
            for j in range(idx.shape[1]):
                y = y + w[t, j] * _expert_fp64(False, p, int(idx[t, j]), h[t : t + 1], lo)[0]
            rows.append(y)
        h = h + LOOP_STEP * torch.stack(rows)
    (h * gy.double()).sum().backward()
    ref = [h.detach(), x.grad, *[w.grad for w in ws], *[t.grad for t in lo]]

    lora = [t.to(device).requires_grad_(True) for t in lora0]
    xg = x0.to(device, dtype).requires_grad_(True)
    wg = [w.to(device, dtype).requires_grad_(True) for _, w in routes]

    def visit(h, idx, w):
        setattr(mod, MU.moe_lora_stash_name("gate_up_proj"), (lora[0], lora[1], SCALE))
        setattr(mod, MU.moe_lora_stash_name("down_proj"), (lora[2], lora[3], SCALE))
        return h + LOOP_STEP * fwd(mod, h, idx, w)

    h = xg
    for (idx, _), w in zip(routes, wg):
        if checkpointed:
            h = torch.utils.checkpoint.checkpoint(visit, h, idx.to(device), w, use_reentrant = False)
        else:
            h = visit(h, idx.to(device), w)
    (h.float() * gy.to(device).float()).sum().backward()
    got = [h.detach(), xg.grad, *[w.grad for w in wg], *[t.grad for t in lora]]
    _require_engaged(backend)
    names = ["out", "dX", "dw_visit0", "dw_visit1", "dw_visit2", "dA_gate_up", "dB_gate_up", "dA_down", "dB_down"]
    for name, a, b in zip(names, got, ref):
        err = _rel(a, b)
        assert err < tol, f"looped {backend} ckpt={checkpointed}: {name} rel err {err:.3e} >= {tol}"


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("backend", [b for b, v in BACKENDS.items() if v[2] and b in ("loop", "grouped", "grouped_recompute")])
def test_cpu_looped_visits_keep_their_own_routing(monkeypatch, backend, checkpointed):
    _looped_case("cpu", monkeypatch, backend, checkpointed, torch.float32, 2e-5)


@pytest.mark.skipif(not CUDA, reason = "needs CUDA")
@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("backend", ["loop", "grouped", "grouped_recompute", "grouped_triton", "grouped_triton_fold"])
def test_cuda_looped_visits_keep_their_own_routing(monkeypatch, backend, checkpointed):
    if backend in ("grouped", "grouped_recompute") and not MU._check_torch_grouped_mm_supported():
        monkeypatch.setattr(MU, "_GROUPED_MM_RUNTIME_LATCHED", [True])
    _looped_case("cuda", monkeypatch, backend, checkpointed, _cuda_dtype(), 3e-2)
