# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib
import importlib.util
import math
import os

import pytest
import torch
import torch.nn.functional as F


def _load(name):
    try:
        return importlib.import_module(f"unsloth_zoo.speculative.{name}")
    except ImportError:
        path = os.path.join(os.path.dirname(__file__), os.pardir, "unsloth_zoo", "speculative", f"{name}.py")
        spec = importlib.util.spec_from_file_location(f"_speculative_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


losses = _load("losses")


def _reference(hidden, weight, labels, loss_type, teacher_hidden = None, ignore_index = -100, lk_eta = 3.0):
    valid = labels != ignore_index
    logits = hidden[valid] @ weight.T
    y = labels[valid]
    if loss_type == "ce":
        return F.cross_entropy(logits, y, reduction = "sum")
    with torch.no_grad():
        p = torch.softmax(teacher_hidden[valid] @ weight.T, -1)
    q = torch.softmax(logits, -1)
    kl = (p * (p.log() - q.log())).sum(-1)
    tv = 0.5 * (p - q).abs().sum(-1)
    if loss_type == "kl_div":
        return kl.sum()
    if loss_type == "tv":
        return tv.sum()
    lam = torch.exp(-lk_eta * torch.minimum(p, q).sum(-1)).detach()
    return (lam * kl + (1 - lam) * tv).sum()


def test_step_weights():
    w = losses.fastmtp_step_weights(0.6, 3)
    assert sum(w) == pytest.approx(1.0)
    assert w == pytest.approx([1 / 1.96, 0.6 / 1.96, 0.36 / 1.96])
    assert losses.fastmtp_step_weights(0.6, 1) == [1.0]
    with pytest.raises(ValueError):
        losses.fastmtp_step_weights(0.6, 0)


def test_closed_form_values():
    # V = 2: draft logits [0, 0] -> q = [.5, .5]; teacher logits [log 3, 0] -> p = [.75, .25].
    weight = torch.eye(2, dtype = torch.float64)
    hidden = torch.zeros(1, 2, dtype = torch.float64)
    teacher = torch.tensor([[math.log(3.0), 0.0]], dtype = torch.float64)
    labels = torch.tensor([0])
    ce, n, _ = losses.chunked_lm_loss(hidden, weight, labels, "ce")
    assert n == 1 and ce.item() == pytest.approx(math.log(2))
    kl, _, _ = losses.chunked_lm_loss(hidden, weight, labels, "kl_div", teacher_hidden = teacher)
    assert kl.item() == pytest.approx(0.75 * math.log(1.5) + 0.25 * math.log(0.5))
    tv, _, _ = losses.chunked_lm_loss(hidden, weight, labels, "tv", teacher_hidden = teacher)
    assert tv.item() == pytest.approx(0.25)
    lk, _, _ = losses.chunked_lm_loss(hidden, weight, labels, "lk_hybrid", teacher_hidden = teacher, lk_eta = 3.0)
    lam = math.exp(-3.0 * 0.75)
    assert lk.item() == pytest.approx(lam * kl.item() + (1 - lam) * 0.25)


@pytest.mark.parametrize("loss_type", losses.LOSS_TYPES)
@pytest.mark.parametrize("chunk_size", [1, 3, 7, 64])
def test_matches_unchunked_reference(loss_type, chunk_size):
    torch.manual_seed(0)
    N, H, V = 11, 5, 13
    weight = torch.randn(V, H, dtype = torch.float64)
    hidden = torch.randn(N, H, dtype = torch.float64, requires_grad = True)
    teacher = torch.randn(N, H, dtype = torch.float64)
    labels = torch.randint(0, V, (N,))
    labels[[2, 5, 9]] = -100
    got, n, n_correct = losses.chunked_lm_loss(
        hidden, weight, labels, loss_type, teacher_hidden = teacher, chunk_size = chunk_size,
    )
    (g_got,) = torch.autograd.grad(got, hidden)
    ref = _reference(hidden, weight, labels, loss_type, teacher_hidden = teacher)
    (g_ref,) = torch.autograd.grad(ref, hidden)
    assert n == 8
    assert torch.allclose(got, ref, atol = 1e-10)
    assert torch.allclose(g_got, g_ref, atol = 1e-10)
    assert g_got[[2, 5, 9]].abs().sum() == 0
    valid = labels != -100
    assert n_correct == int(((hidden[valid] @ weight.T).argmax(-1) == labels[valid]).sum())


def test_frozen_head_still_passes_grad_and_bf16_upcast():
    torch.manual_seed(0)
    weight = torch.randn(17, 8, dtype = torch.bfloat16)
    hidden = torch.randn(6, 8, dtype = torch.bfloat16, requires_grad = True)
    labels = torch.randint(0, 17, (6,))
    loss, n, _ = losses.chunked_lm_loss(hidden, weight, labels, "ce", chunk_size = 4)
    assert loss.dtype == torch.float32
    loss.backward()
    assert weight.grad is None and hidden.grad is not None and hidden.grad.abs().sum() > 0


def test_all_ignored_is_zero_and_backward_safe():
    hidden = torch.randn(4, 3, requires_grad = True)
    loss, n, n_correct = losses.chunked_lm_loss(hidden, torch.randn(5, 3), torch.full((4,), -100))
    assert n == 0 and n_correct == 0 and loss.item() == 0.0
    loss.backward()
    assert hidden.grad.abs().sum() == 0


@pytest.mark.parametrize("loss_type", ["tv", "lk_hybrid", "kl_div"])
def test_teacher_loss_chunk_respects_vocab_tensor_budget(loss_type, monkeypatch):
    from torch.multiprocessing.reductions import StorageWeakRef
    from torch.utils._python_dispatch import TorchDispatchMode

    rows, dim, vocab = 9, 7, 37
    # A full chunk and a tail exercise checkpoint replay. Count live storage
    # to avoid double-counting detached views and allocator caches.
    nbytes = rows * vocab * 4
    monkeypatch.setattr(losses, "LOGITS_BUDGET_BYTES", 6 * nbytes)

    class Watch(TorchDispatchMode):
        def __init__(self):
            self.live = {}
            self.peak = 0

        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.shape == (rows, vocab):
                storage = out.untyped_storage()
                if storage.nbytes() == nbytes:
                    self.live = {ptr: ref for ptr, ref in self.live.items() if not ref.expired()}
                    self.live[storage.data_ptr()] = StorageWeakRef(storage)
                self.peak = max(self.peak, len(self.live))
            return out

    hidden = torch.randn(rows + 1, dim, dtype = torch.float32, device = "cpu", requires_grad = True)
    weight = torch.randn(vocab, dim, dtype = hidden.dtype, device = hidden.device)
    labels = torch.arange(rows + 1, device = hidden.device)
    teacher = torch.randn_like(hidden)
    with Watch() as watch:
        loss, n, _ = losses.chunked_lm_loss(hidden, weight, labels, loss_type, teacher_hidden = teacher)
        loss.backward()
    assert n == rows + 1
    assert 0 < watch.peak <= 6


def test_lk_hybrid_lambda_is_stop_grad():
    # With lam detached, d(lk)/dh = lam * dKL + (1 - lam) * dTV exactly.
    torch.manual_seed(1)
    weight = torch.randn(9, 4, dtype = torch.float64)
    hidden = torch.randn(3, 4, dtype = torch.float64, requires_grad = True)
    teacher = torch.randn(3, 4, dtype = torch.float64)
    labels = torch.zeros(3, dtype = torch.long)
    with torch.no_grad():
        p = torch.softmax(teacher @ weight.T, -1)
        q = torch.softmax(hidden @ weight.T, -1)
        lam = torch.exp(-3.0 * torch.minimum(p, q).sum(-1))
    def kl_rows(h):
        return (p * (p.log() - torch.log_softmax(h @ weight.T, -1))).sum(-1)
    def tv_rows(h):
        return 0.5 * (p - torch.softmax(h @ weight.T, -1)).abs().sum(-1)
    (g_expected,) = torch.autograd.grad((lam * kl_rows(hidden) + (1 - lam) * tv_rows(hidden)).sum(), hidden)
    lk, _, _ = losses.chunked_lm_loss(hidden, weight, labels, "lk_hybrid", teacher_hidden = teacher, chunk_size = 2)
    (g_got,) = torch.autograd.grad(lk, hidden)
    assert torch.allclose(g_got, g_expected, atol = 1e-10)


def _saved_bytes(fn):
    saved = []
    def pack(tensor):
        saved.append(tensor.numel() * tensor.element_size())
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        out = fn()
    return sum(saved), out


@pytest.mark.parametrize("train_head", [False, True])
def test_saved_activations_scale_with_chunk_not_rows(monkeypatch, train_head):
    torch.manual_seed(0)
    N, H, V = 256, 2, 4096
    weight = torch.randn(V, H)
    labels = torch.randint(0, V, (N,))
    weight.requires_grad_(train_head)
    full_logits_bytes = N * V * 4
    hidden = torch.randn(N, H, requires_grad = True)
    linear = F.linear
    calls = []
    def counted(x, w, *args, **kwargs):
        calls.append(x.shape[0])
        return linear(x, w, *args, **kwargs)
    monkeypatch.setattr(F, "linear", counted)
    ckpt_bytes, (loss, _, _) = _saved_bytes(lambda: losses.chunked_lm_loss(hidden, weight, labels, "ce", chunk_size = 32))
    loss.backward()
    grad_ckpt = hidden.grad.clone()
    if not train_head:
        assert sum(calls) == N
    hidden.grad = None
    plain_bytes, loss = _saved_bytes(lambda: F.cross_entropy(hidden @ weight.T, labels, reduction = "sum"))
    loss.backward()
    assert plain_bytes >= full_logits_bytes
    assert ckpt_bytes < full_logits_bytes / 4
    # fp64 oracle: the dense fp32 matmul sums in another order, so it is not a bitwise reference.
    h64 = hidden.detach().double().requires_grad_()
    F.cross_entropy(h64 @ weight.detach().double().T, labels, reduction = "sum").backward()
    assert torch.allclose(grad_ckpt.double(), h64.grad, rtol = 1e-4, atol = 1e-5)


def test_frozen_fp32_ce_matches_fp64():
    torch.manual_seed(0)
    N, H, V = 21, 8, 64
    weight = torch.randn(V, H)
    labels = torch.randint(0, V, (N,))
    labels[3] = -100
    hidden = torch.randn(N, H, requires_grad = True)
    loss, n, n_correct = losses.chunked_lm_loss(hidden, weight, labels, "ce", chunk_size = 6)
    (g,) = torch.autograd.grad(0.37 * loss, hidden, create_graph = True)
    (gg,) = torch.autograd.grad((g * g).sum(), hidden)
    h64 = hidden.detach().double().requires_grad_()
    logits = h64 @ weight.double().T
    ref = F.cross_entropy(logits, labels, reduction = "sum")
    (g64,) = torch.autograd.grad(0.37 * ref, h64, create_graph = True)
    (gg64,) = torch.autograd.grad((g64 * g64).sum(), h64)
    valid = labels != -100
    assert n == int(valid.sum())
    assert n_correct == int((logits.argmax(-1) == labels)[valid].sum())
    assert torch.allclose(loss.double(), ref, rtol = 1e-5)
    assert torch.allclose(g.double(), g64, rtol = 1e-4, atol = 1e-6)
    assert torch.allclose(gg.double(), gg64, rtol = 1e-4, atol = 1e-6)


def test_frozen_fp32_ce_forward_ad_and_trace():
    torch.manual_seed(0)
    hidden = torch.randn(5, 4, requires_grad = True)
    weight = torch.randn(7, 4)
    labels = torch.randint(0, 7, (5,))
    tangent = torch.randn(5, 4)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(hidden, tangent)
        loss, _, _ = losses.chunked_lm_loss(dual, weight, labels)
        jvp = torch.autograd.forward_ad.unpack_dual(loss).tangent
    (g,) = torch.autograd.grad(F.cross_entropy(hidden @ weight.T, labels, reduction = "sum"), hidden)
    assert torch.allclose(jvp, (g * tangent).sum(), rtol = 1e-4, atol = 1e-6)
    if hasattr(torch.jit, "trace"):  # removed in torch 2.16
        traced = torch.jit.trace(lambda x, w, y: losses.chunked_lm_loss(x, w, y)[0], (hidden, weight, labels))
        assert torch.allclose(traced(hidden, weight, labels), losses.chunked_lm_loss(hidden, weight, labels)[0])


@pytest.mark.parametrize("loss_type", ["ce", "kl_div", "tv", "lk_hybrid"])
def test_forward_ad_skips_checkpoint_and_matches_reverse(loss_type, monkeypatch):
    """Forward AD on hidden and the head never enters the checkpoint (no jvp on torch 2.10) and the teacher stays constant."""
    torch.manual_seed(0)
    hidden = torch.randn(9, 4, dtype = torch.float64, requires_grad = True)
    weight = torch.randn(7, 4, dtype = torch.float64, requires_grad = True)
    teacher = torch.randn(9, 4, dtype = torch.float64)
    labels = torch.randint(0, 7, (9,))
    th, tw = torch.randn_like(hidden), torch.randn_like(weight)
    kw = dict(teacher_hidden = teacher) if loss_type != "ce" else {}
    loss, _, _ = losses.chunked_lm_loss(hidden, weight, labels, loss_type, chunk_size = 4, **kw)
    gh, gw = torch.autograd.grad(loss, (hidden, weight))
    def _no_checkpoint():
        raise AssertionError("forward AD must not use the checkpoint")
    monkeypatch.setattr(losses, "_checkpoint", _no_checkpoint)
    with torch.autograd.forward_ad.dual_level():
        dual_h = torch.autograd.forward_ad.make_dual(hidden, th)
        dual_w = torch.autograd.forward_ad.make_dual(weight, tw)
        out, _, _ = losses.chunked_lm_loss(dual_h, dual_w, labels, loss_type, chunk_size = 4, **kw)
        jvp = torch.autograd.forward_ad.unpack_dual(out).tangent
    assert torch.allclose(jvp, (gh * th).sum() + (gw * tw).sum(), rtol = 1e-8, atol = 1e-10)


def test_errors():
    h, w, y = torch.randn(2, 3), torch.randn(4, 3), torch.zeros(2, dtype = torch.long)
    with pytest.raises(ValueError):
        losses.chunked_lm_loss(h, w, y, "bogus")
    with pytest.raises(ValueError):
        losses.chunked_lm_loss(h, w, y, "kl_div")
    with pytest.raises(ValueError):
        losses.chunked_lm_loss(h, w, torch.zeros(3, dtype = torch.long))


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU to split the target over devices")
@pytest.mark.parametrize("loss_type", ["ce", "kl_div"])
def test_target_lm_head_on_another_device(loss_type):
    """A sharded target keeps its lm_head on another device than the head's rows."""
    torch.manual_seed(0)
    hidden = torch.randn(9, 8, device = "cuda", requires_grad = True)
    weight = torch.randn(11, 8)
    teacher = torch.randn(9, 8)
    labels = torch.randint(0, 11, (9,), device = "cuda")
    kw = dict(teacher_hidden = teacher) if loss_type != "ce" else {}
    out, _, _ = losses.chunked_lm_loss(hidden, weight, labels, loss_type, chunk_size = 4, **kw)
    ref = _reference(hidden.detach().cpu(), weight, labels.cpu(), loss_type, teacher_hidden = teacher)
    assert out.device.type == "cuda" and torch.allclose(out.cpu(), ref, atol = 1e-4)
