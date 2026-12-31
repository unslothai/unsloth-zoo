# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

from unsloth_zoo.cpu.ops import cpu_chunked_log_probs

V, H, N = 300, 16, 12
NEG = float("-inf")


def _inputs(head_grad):
    g = torch.Generator().manual_seed(0)
    hidden = torch.randn(N, H, generator = g, dtype = torch.float64)
    weight = torch.randn(V, H, generator = g, dtype = torch.float64) / 2
    bias = torch.randn(V, generator = g, dtype = torch.float64) / 4
    bias[40:200] = NEG
    bias[torch.arange(3, V, 17)] = NEG
    targets = torch.randint(0, V, (N,), generator = g)
    targets[torch.isneginf(bias[targets])] = 250
    targets[1] = 3  # ... except one masked target
    hidden, weight, bias = hidden.float(), weight.float(), bias.float()
    hidden.requires_grad_(True)
    weight.requires_grad_(head_grad)
    bias.requires_grad_(head_grad)
    return hidden, weight, bias, targets


def _oracle(hidden, weight, bias, targets, temperature):
    keep = ~torch.isneginf(bias)
    h = hidden.detach().double().requires_grad_(True)
    z = (h @ weight.detach().double()[keep].t() + bias.detach().double()[keep]) / temperature
    log_p = torch.log_softmax(z, -1)
    entropy = -(log_p.exp() * log_p).sum(-1)
    (entropy.sum()).backward()
    return entropy.detach(), h.grad


@pytest.mark.parametrize("head_grad", [False, True])
def test_masked_vocab_rows_give_finite_entropy_and_grad(head_grad):
    temperature = 0.7
    hidden, weight, bias, targets = _inputs(head_grad)
    log_probs, entropy, *_ = cpu_chunked_log_probs(hidden, weight, bias, targets, temperature, None,
                                                   outputs = ("entropy",))
    assert torch.isfinite(entropy).all(), entropy
    assert torch.isneginf(log_probs[1]) and torch.isfinite(log_probs[torch.arange(N) != 1]).all()
    ref_entropy, ref_grad = _oracle(hidden, weight, bias, targets, temperature)
    torch.testing.assert_close(entropy.detach().double(), ref_entropy, rtol = 1e-5, atol = 1e-5)
    entropy.sum().backward()
    assert torch.isfinite(hidden.grad).all()
    torch.testing.assert_close(hidden.grad.double(), ref_grad, rtol = 1e-4, atol = 1e-5)
    if head_grad:
        assert torch.isfinite(weight.grad).all()
        assert (weight.grad[torch.isneginf(bias)] == 0).all()


@pytest.mark.parametrize("head_grad", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("mask_value", [-1e9, NEG])
def test_entropy_is_independent_of_target_with_masked_logits(head_grad, compiled, mask_value):
    g = torch.Generator().manual_seed(2026)
    hidden = torch.randn(1, 8, generator = g).repeat(5, 1).requires_grad_()
    weight = (torch.randn(17, 8, generator = g) / 4).requires_grad_(head_grad)
    bias = torch.zeros(17)
    bias[0] = mask_value
    bias.requires_grad_(head_grad)
    targets = torch.tensor([0, 1, 2, 3, 0])
    score = torch.compile(cpu_chunked_log_probs, backend = "aot_eager", fullgraph = True) if compiled else cpu_chunked_log_probs
    lp, entropy, *_ = score(hidden, weight, bias, targets, 1.0, None, outputs = ("entropy",), rows = 2)
    ref_lp = torch.log_softmax(hidden.double() @ weight.double().t() + bias.double(), dim = -1)
    ref_entropy = -(ref_lp.exp() * ref_lp.masked_fill(ref_lp.isneginf(), 0.0)).sum(-1)
    torch.testing.assert_close(lp, ref_lp.gather(1, targets[:, None]).squeeze(1).float())
    torch.testing.assert_close(entropy, ref_entropy.float())
    params = (hidden, weight, bias) if head_grad else (hidden,)
    torch.testing.assert_close(torch.autograd.grad(2.0 * entropy.sum(), params),
                               torch.autograd.grad(2.0 * ref_entropy.sum(), params))


def test_only_unmasked_target_has_zero_entropy_gradient():
    hidden = torch.ones(2, 4, requires_grad = True)
    weight = torch.ones(5, 4, requires_grad = True)
    bias = torch.tensor([NEG, NEG, 0.0, NEG, NEG], requires_grad = True)
    targets = torch.tensor([2, 2])
    lp, entropy, *_ = cpu_chunked_log_probs(hidden, weight, bias, targets, 1.0, None, outputs = ("entropy",))
    torch.testing.assert_close(lp, torch.zeros_like(lp))
    torch.testing.assert_close(entropy, torch.zeros_like(entropy))
    (lp + 1000.0 * entropy).sum().backward()
    for param in (hidden, weight, bias):
        torch.testing.assert_close(param.grad, torch.zeros_like(param))


def test_entropy_request_keeps_trainable_head_log_probs_bitwise():
    g = torch.Generator().manual_seed(7)
    hidden = torch.randn(40, 16, generator = g).requires_grad_()
    weight = torch.randn(500, 16, generator = g).requires_grad_()
    targets = torch.randint(0, 500, (40,), generator = g)
    plain, with_entropy = (cpu_chunked_log_probs(hidden, weight, None, targets, 0.7, None, 30.0, 1.0, outputs, rows = 7)[0]
                           for outputs in ((), ("entropy",)))
    assert torch.equal(plain, with_entropy)


@pytest.mark.parametrize("head_grad", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_entropy_survives_a_large_offset_shared_by_all_logits(head_grad, compiled):
    hidden = torch.ones(2, 1, requires_grad = True)
    weight = torch.zeros(4, 1, requires_grad = head_grad)
    bias = torch.tensor([1e8, 1e8, 1e8, 0.0], requires_grad = head_grad)
    targets = torch.tensor([0, 3])
    score = torch.compile(cpu_chunked_log_probs, backend = "aot_eager", fullgraph = True) if compiled else cpu_chunked_log_probs
    entropy = score(hidden, weight, bias, targets, 1.0, None, outputs = ("entropy",), rows = 2)[1]
    torch.testing.assert_close(entropy, torch.full((2,), 3.0).log())
    for grad in torch.autograd.grad(entropy.sum(), (hidden, weight, bias) if head_grad else (hidden,)):
        torch.testing.assert_close(grad, torch.zeros_like(grad), atol = 1e-6, rtol = 0.0)


@pytest.mark.parametrize("head_grad", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_entropy_grad_ignores_an_offset_shared_by_all_logits(head_grad, compiled):
    g = torch.Generator().manual_seed(3)
    hidden = torch.randint(-3, 4, (6, 8), generator = g).float().requires_grad_()
    weight = (torch.randint(-4, 5, (50, 8), generator = g) / 8).requires_grad_(head_grad)
    targets = torch.randint(0, 50, (6,), generator = g)
    score = torch.compile(cpu_chunked_log_probs, backend = "aot_eager", fullgraph = True) if compiled else cpu_chunked_log_probs
    results = []
    for offset in (0.0, 2.0 ** 20):  # logits are multiples of 1/8: both offsets are exact in fp32
        entropy = score(hidden, weight, torch.full((50,), offset), targets, 1.0, None, outputs = ("entropy",), rows = 4)[1]
        grads = torch.autograd.grad(entropy.sum(), (hidden, weight) if head_grad else (hidden,))
        results.append((entropy.detach(), *grads))
    assert results[0][1].abs().max() > 0.01
    torch.testing.assert_close(results[1], results[0], atol = 1e-5, rtol = 1e-5)
