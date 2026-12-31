# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Training expert LoRA on a packed GGUF: the grouped product keeps a view of LoRA A, not a second copy of it."""

import os
import types

import pytest
import torch
from torch.utils.checkpoint import checkpoint

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import moe_utils as mu  # noqa: E402

E, M, N = 4, 53, 128
ENDS = [12, 12, 51, 53]  # one expert without rows


def _groups():
    return enumerate(zip([0] + ENDS, ENDS))


def _mm(x, w, offsets):
    return torch.cat([x[i:j] @ w[e] for e, (i, j) in _groups()])


def _wgrad(x, g, offsets):
    return torch.stack([x[i:j].T @ g[i:j] for _, (i, j) in _groups()])


def _wrapper(kind, training = True):
    param = types.SimpleNamespace(packed_format = kind, requires_grad = False)
    base = types.SimpleNamespace(_parameters = {"gate_up_proj": param})
    return types.SimpleNamespace(training = training, parameter_name = "gate_up_proj", get_base_layer = lambda: base)


@pytest.fixture(autouse = True)
def _not_rocm(monkeypatch):
    monkeypatch.setattr(mu, "is_rocm_torch", lambda *args: False)


@pytest.fixture
def kernels(monkeypatch):
    monkeypatch.setattr(mu, "_triton_grouped_mm_wanted", lambda x, w: True)
    monkeypatch.setattr(mu, "_grouped_mm_triton_impl", _mm)
    monkeypatch.setattr(mu, "_grouped_mm_triton_wgrad_impl", _wgrad)


def _delta(wrapper, x, a, b):
    lora = mu.extract_moe_lora_weights_for_grouped_mm(
        wrapper, a, b, 0.5, E, input_dim = a.shape[1], output_dim = b.shape[0],
    )
    return mu._separated_lora_delta(x, lora[:3], torch.tensor(ENDS, dtype = torch.int32))


def _train(wrapper, K, r, dtype):
    """The delta, its gradients, and whether the saved first factor is LoRA A's own memory."""
    g = torch.Generator().manual_seed(1)
    # Small dyadic numbers: every order of the sums gives the same bits.
    x, a, b = (
        torch.randint(-3, 4, shape, generator = g).to(dtype).div(4).requires_grad_()
        for shape in ((M, K), (E * r, K), (N, r * E))
    )
    grad, own = torch.randint(-2, 3, (M, N), generator = g).to(dtype), []

    def pack(t):
        if t.numel() == a.numel() and t.shape[0] == E:
            own.append(t.untyped_storage().data_ptr() == a.untyped_storage().data_ptr())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = _delta(wrapper, x, a, b)
    return [out.detach(), *torch.autograd.grad(out, [x, a, b], grad)], own


@pytest.mark.parametrize("K,r", [(256, 8), (512, 16), (256, 32), (512, 64)])
def test_a_packed_gguf_saves_no_second_lora_a(kernels, K, r):
    got, own = _train(_wrapper("gguf"), K, r, torch.bfloat16)
    want, copied = _train(_wrapper(None), K, r, torch.bfloat16)
    assert own == [True] and copied == [False]
    for a, b in zip(got, want):
        assert torch.equal(a, b) and a.stride() == b.stride()


@pytest.mark.parametrize(
    "kind,r,dtype", [("gguf", 16, torch.float32), ("gguf", 12, torch.bfloat16), ("nf4", 16, torch.bfloat16)],
)
def test_other_factors_are_copied_as_before(kernels, kind, r, dtype):
    _, own = _train(_wrapper(kind), 256, r, dtype)
    assert not any(own)


@pytest.mark.parametrize("r", range(8, 65, 8))
def test_rocm_keeps_the_copy_at_every_rank(monkeypatch, kernels, r):
    monkeypatch.setattr(mu, "is_rocm_torch", lambda *args: True)
    _, own = _train(_wrapper("gguf"), 256, r, torch.bfloat16)
    assert own == [False]


def test_only_a_training_forward_gets_the_view():
    a = torch.zeros(E * 16, 256, dtype = torch.bfloat16)
    assert mu._gguf_lora_a_view(_wrapper("gguf"), a, 16)
    assert not mu._gguf_lora_a_view(_wrapper("gguf", training = False), a, 16)
    assert not mu._gguf_lora_a_view(None, a, 16)
    with torch.no_grad():
        assert not mu._gguf_lora_a_view(_wrapper("gguf"), a, 16)


def test_a_kernel_that_does_not_run_gets_the_usual_copy(monkeypatch):
    monkeypatch.setattr(mu, "_triton_grouped_mm_wanted", lambda x, w: False)
    seen = []
    monkeypatch.setattr(mu, "_grouped_mm_with_backward_fix", lambda x, w, o: seen.append(w.is_contiguous()) or _mm(x, w, o))
    _train(_wrapper("gguf"), 256, 16, torch.bfloat16)
    assert seen and all(seen)


def test_changing_lora_a_before_the_backward_raises(kernels):
    x, a, b = (torch.ones(shape, dtype = torch.bfloat16, requires_grad = True) for shape in ((M, 256), (E * 16, 256), (N, 16 * E)))
    out = _delta(_wrapper("gguf"), x, a, b)
    with torch.no_grad():
        a.add_(1)
    with pytest.raises(RuntimeError, match = "modified by an inplace operation"):
        out.sum().backward()


@pytest.mark.parametrize("checkpointed", [False, True])
def test_every_layer_of_a_chain_reads_the_view(monkeypatch, kernels, checkpointed):
    layers, strided = 4, []

    def mm(x, w, offsets):
        if torch._C._current_graph_task_id() == -1:
            strided.append(not w.is_contiguous())
        return _mm(x, w, offsets)

    monkeypatch.setattr(mu, "_grouped_mm_triton_impl", mm)
    g = torch.Generator().manual_seed(2)
    widths = [(256, N), (N, 256)] * (layers // 2)
    start = [
        [torch.randn(E * 16, K, generator = g).bfloat16(), torch.randn(out, 16 * E, generator = g).bfloat16()] for K, out in widths
    ]
    rows = torch.randn(M, 256, generator = g).bfloat16()

    def run(kind):
        loras = [[t.clone().requires_grad_() for t in pair] for pair in start]
        x = h = rows.clone().requires_grad_()
        for a, b in loras:
            args = (_wrapper(kind), h, a, b)
            h = (checkpoint(_delta, *args, use_reentrant = False) if checkpointed else _delta(*args)) / 64
        h.sum().backward()
        return [x.grad, *(t.grad for pair in loras for t in pair)]

    got = run("gguf")
    assert strided == [True, False] * layers
    strided.clear()
    want = run(None)
    assert not any(strided)
    for one, other in zip(got, want):
        assert torch.isfinite(one).all() and torch.allclose(one, other, rtol = 0.05, atol = 0.05 * other.abs().max().item())
