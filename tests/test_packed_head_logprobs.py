# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

import unsloth_zoo.fused_losses.packed_head as packed_head
from unsloth_zoo.fused_losses.fused_linear import fused_linear_logprobs

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
V, H = 1000, 32


class PackedHead(torch.nn.Module):
    _unsloth_packed_lm_head = True

    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table)
        self.out_features, self.in_features = table.shape
        self.most_rows = self.decoded_rows = 0

    def unsloth_decode_rows(self, start, stop, dtype = None):
        self.most_rows = max(self.most_rows, stop - start)
        self.decoded_rows += stop - start
        return self.table[start:stop].to(dtype or self.table.dtype)

    def unsloth_gather_rows(self, index, dtype = None):
        return self.table.index_select(0, index).to(dtype or self.table.dtype)

    def unsloth_weight_meta(self):
        return torch.empty((0,), dtype = self.table.dtype, device = self.table.device)


def _inputs(device, dtype = torch.float32, rows = (3, 9), spread = 2.0, V = V, H = H):
    g = torch.Generator().manual_seed(0)
    table = (torch.randn(V, H, generator = g) * 0.3).to(device, dtype)
    hidden = (torch.randn(*rows, H, generator = g) * spread).to(device, dtype)
    return PackedHead(table), hidden, torch.randint(0, V, rows, generator = g).to(device)


def _reference(hidden, table, targets, temperature = 1.0, multiply = 0.0, divide = 0.0, softcap = 0.0):
    z = hidden @ table.double().t()
    z = z * (multiply or 1.0) / (divide or 1.0)
    if softcap:
        z = torch.tanh(z / softcap) * softcap
    p = torch.log_softmax(z / temperature, -1)
    return p.gather(-1, targets.unsqueeze(-1)).squeeze(-1), -(p.exp() * p).sum(-1)


OPTIONS = [
    {},
    {"temperature": 0.7},
    {"logit_scale_multiply": 0.6, "temperature": 1.3},
    {"logit_scale_divide": 1.7},
    {"logit_softcapping": 3.0, "temperature": 0.9},
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk", [1, 77, 0])
@pytest.mark.parametrize("options", OPTIONS)
def test_values_entropies_and_gradients_match_float64(monkeypatch, device, chunk, options):
    monkeypatch.setattr(packed_head, "_VOCAB_CHUNK", chunk)
    head, hidden, targets = _inputs(device)
    hidden.requires_grad_()
    weight = packed_head.PackedHeadWeight(head)
    logps, entropy = fused_linear_logprobs(
        hidden, weight, targets, return_entropy = True, entropy_requires_grad = False, **options
    )
    push = torch.randn(targets.shape, generator = torch.Generator().manual_seed(1)).to(device)
    (logps * push).sum().backward()
    assert head.decoded_rows == V and head.most_rows == (chunk or V) and weight._dense is None
    exact = hidden.detach().double().requires_grad_()
    names = {k.removeprefix("logit_").replace("scale_", "").replace("softcapping", "softcap"): v for k, v in options.items()}
    want, want_entropy = _reference(exact, head.table, targets, **names)
    (want * push).sum().backward()
    assert not entropy.requires_grad
    torch.testing.assert_close(logps.double(), want, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(entropy.double(), want_entropy, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(hidden.grad.double(), exact.grad, rtol = 1e-4, atol = 1e-6)
    with torch.no_grad():
        again = fused_linear_logprobs(hidden, weight, targets, **options)
    assert torch.equal(again, logps)  # an old policy scored without gradients starts at a ratio of exactly 1


@pytest.mark.parametrize("device", DEVICES)
def test_a_token_near_probability_one_keeps_its_small_log_probability(device):
    head, hidden, targets = _inputs(device, spread = 0.0)
    head.table.zero_()
    head.table[:, 0] = -1.0
    head.table[7, 0] = 1.0
    hidden = hidden.clone()
    hidden[..., 0] = 14.0
    hidden.requires_grad_()
    targets = torch.full_like(targets, 7)
    logps = fused_linear_logprobs(hidden, packed_head.PackedHeadWeight(head), targets)
    logps.sum().backward()
    exact = hidden.detach().double().requires_grad_()
    want, _ = _reference(exact, head.table, targets)
    want.sum().backward()
    assert -1e-8 < float(want.min().detach()) < 0
    torch.testing.assert_close(logps.double(), want, rtol = 1e-5, atol = 0)
    torch.testing.assert_close(hidden.grad.double(), exact.grad, rtol = 1e-5, atol = 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "16-bit products on a card")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("size", [(V, H), (60000, 2048)])
def test_16_bit_gradients_are_as_close_as_with_the_decoded_matrix(monkeypatch, dtype, tiled, size):
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("no bfloat16 on this card")
    if tiled:
        monkeypatch.setattr(packed_head, "_ROW_TILE_BYTES", 128 * size[1])
    # The large head is as spread out as a trained one: logits of about 10, not of 100.
    head, hidden, targets = _inputs("cuda", dtype, rows = (4, 64), spread = 2.0 if size[1] == H else 0.7, V = size[0], H = size[1])
    push = torch.randn(targets.shape, generator = torch.Generator().manual_seed(1)).cuda()
    exact = hidden.double().requires_grad_()
    want, _ = _reference(exact, head.table, targets)
    (want * push).sum().backward()
    errors = []
    for weight in (packed_head.PackedHeadWeight(head), head.table):
        x = hidden.clone().requires_grad_()
        logps = fused_linear_logprobs(x, weight, targets)
        (logps * push).sum().backward()
        errors.append((float((logps.double() - want).abs().max()), float((x.grad.double() - exact.grad).norm() / exact.grad.norm())))
    print("ERRORS", dtype, tiled, size, "packed", errors[0], "decoded", errors[1])
    assert errors[0][0] <= 1.5 * errors[1][0] + 1e-6 and errors[0][1] <= 1.5 * errors[1][1] + 1e-6, errors


def test_other_operators_decode_the_matrix_once():
    head, hidden, targets = _inputs("cpu")
    weight = packed_head.PackedHeadWeight(head)
    assert weight.shape == (V, H) and weight.dtype == torch.float32 and not weight.requires_grad
    assert weight.detach() is weight and head.decoded_rows == 0
    torch.testing.assert_close(hidden @ weight.t(), hidden @ head.table.t())
    torch.testing.assert_close(torch.nn.functional.linear(hidden, weight), hidden @ head.table.t())
    assert head.decoded_rows == V
    x = hidden.clone().requires_grad_()
    # An entropy bonus needs the entropy's gradient, which the chunked pass does not build.
    logps, entropy = fused_linear_logprobs(x, weight, targets, return_entropy = True)
    assert entropy.requires_grad and head.decoded_rows == V
    want, want_entropy = _reference(hidden.double(), head.table, targets)
    torch.testing.assert_close(logps.double(), want, rtol = 1e-5, atol = 1e-5)
    torch.testing.assert_close(entropy.double(), want_entropy, rtol = 1e-5, atol = 1e-5)


def test_the_switch_scores_with_the_decoded_matrix(monkeypatch):
    monkeypatch.setattr(packed_head, "_LOGPROBS", False)
    head, hidden, targets = _inputs("cpu")
    weight = packed_head.PackedHeadWeight(head)
    fused_linear_logprobs(hidden, weight, targets)
    assert weight._dense is not None


def test_no_rows():
    head, hidden, targets = _inputs("cpu", rows = (0, 4))
    x = hidden.requires_grad_()
    logps, entropy = fused_linear_logprobs(x, packed_head.PackedHeadWeight(head), targets, return_entropy = True,
                                           entropy_requires_grad = False)
    logps.sum().backward()
    assert logps.shape == entropy.shape == (0, 4) and x.grad.shape == (0, 4, H)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk", [77, 0])
def test_targets_outside_the_vocabulary_score_zero_as_with_the_decoded_matrix(monkeypatch, device, chunk):
    monkeypatch.setattr(packed_head, "_VOCAB_CHUNK", chunk)
    head, hidden, targets = _inputs(device)
    targets[0, :4] = torch.tensor([-1, -100, V, V + 7])
    weight = packed_head.PackedHeadWeight(head)
    results = []
    for w in (weight, head.table):
        x = hidden.clone().requires_grad_()
        logps, entropy = fused_linear_logprobs(x, w, targets, return_entropy = True, entropy_requires_grad = False)
        logps.sum().backward()
        assert not logps[0, :4].any() and not entropy[0, :4].any() and not x.grad[0, :4].any()
        assert logps[0, 4:].all() and x.grad[0, 4:].any(-1).all()
        results.append((logps, entropy, x.grad))
    assert weight._dense is None
    for packed, decoded in zip(*results):
        torch.testing.assert_close(packed, decoded, rtol = 1e-4, atol = 1e-5)


@pytest.mark.parametrize("mini_batch", [1, 3])
def test_the_grpo_loss_scores_a_packed_head_without_decoding_it(monkeypatch, mini_batch):
    import test_grpo_fused_route as route

    class Head(PackedHead):
        weight = property(lambda self: self.table)

        def __init__(self, table):
            super().__init__(table)
            self.weights = []

        def unsloth_scoring_weight(self):
            self.weights.append(packed_head.PackedHeadWeight(self))
            return self.weights[-1]

    heads = []

    class Model(route._Model):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.head = Head(self.head.weight.detach().clone())
            heads.append(self.head)

    old = route._side_inputs()[0]
    want, want_grads, _ = route._run(True, monkeypatch, old = old, mini_batch = mini_batch, without_entropy = False)
    monkeypatch.setattr(route, "_Model", Model)
    before = packed_head.PACKED_HEAD_LOGPROB_STATS["packed"]
    got, grads, _ = route._run(True, monkeypatch, old = old, mini_batch = mini_batch, without_entropy = False)
    assert packed_head.PACKED_HEAD_LOGPROB_STATS["packed"] - before == mini_batch
    assert heads[0].weights and all(weight._dense is None for weight in heads[0].weights)
    torch.testing.assert_close(got[0], want[0])
    assert grads.keys() == want_grads.keys() and grads
    for name in grads:
        torch.testing.assert_close(grads[name], want_grads[name], rtol = 1e-4, atol = 1e-6)
