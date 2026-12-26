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

"""Memory and gradient contracts for the eager GRPO raw-logits scorer."""
import inspect

import pytest
import torch

from unsloth_zoo.rl_replacements import chunked_selective_log_softmax

# Test eager execution even when the default decorator enables Inductor.
score = inspect.unwrap(chunked_selective_log_softmax)


def _reference(logits, index, temperature):
    logps = torch.log_softmax(logits.double() / temperature, dim = -1)
    return logps.gather(-1, index.long().unsqueeze(-1)).squeeze(-1).float()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("temperature, chunks", [(1.0, 1), (0.7, 4), (1.5, 32)])
def test_weighted_gradients_on_completion_slices(dtype, temperature, chunks):
    gen = torch.Generator().manual_seed(8)
    # Strided completion slice; the first two tokens belong to the prompt.
    x = torch.randn(2, 7, 37, dtype = dtype, generator = gen, requires_grad = True)
    original = x.detach().clone()
    with torch.inference_mode():
        ids = torch.randint(37, (2, 5), dtype = torch.int32, generator = gen)
    weights = torch.randn(2, 5, generator = gen)
    weights[0, 2] = 0
    actual = score(x[:, 2:], ids, temperature, chunks)
    expected = _reference(x[:, 2:], ids, temperature)
    torch.testing.assert_close(actual, expected)
    dx, = torch.autograd.grad(actual, x, weights)
    ref, = torch.autograd.grad(expected, x, weights)
    torch.testing.assert_close(dx, ref)
    assert torch.equal(x, original)


@pytest.mark.parametrize("prompt", [0, 32])
def test_saved_storage_excludes_vocab_scratch_and_prompt(prompt):
    # A single completion is contiguous even when it aliases a much larger allocation.
    rows, vocab = 11, 257
    x = torch.randn(1, prompt + rows, vocab, dtype = torch.bfloat16, requires_grad = True)
    ids = torch.arange(rows).unsqueeze(0)
    saved = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        saved[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        result = score(x[:, prompt:], ids, temperature = 0.7, chunks = 4)
    # At most the completion logits and O(rows) metadata, not one fp32 tile
    # and a target mask per chunk. An owning input need not be copied at all.
    if prompt:
        assert x.data_ptr() not in saved
        budget = rows * vocab * x.element_size()
    else:
        saved.pop(x.data_ptr(), None)
        budget = 0
    assert sum(saved.values()) <= budget + 32 * rows
    result.sum().backward()
    assert x.grad[:, :prompt].count_nonzero() == 0


def test_confident_and_single_supported_tokens():
    x = torch.tensor([[[30.0, 0.0, -torch.inf], [-torch.inf, 2.0, -torch.inf]]], requires_grad = True)
    logps = score(x, torch.tensor([[0, 1]]))
    logps.sum().backward()
    # log_softmax in fp32 would round the first target to zero, losing its gradient.
    tail = torch.tensor(-30.0).exp()
    torch.testing.assert_close(logps[0, 0], -tail, atol = 0, rtol = 1e-6)
    torch.testing.assert_close(x.grad[0, 0], torch.stack([tail, -tail, tail * 0]), atol = 0, rtol = 1e-6)
    assert logps[0, 1] == 0 and x.grad[0, 1].count_nonzero() == 0


def test_hessian_vector_product():
    gen = torch.Generator().manual_seed(13)
    x = torch.randn(1, 7, 17, generator = gen, requires_grad = True)
    ids = torch.randint(17, (1, 7), generator = gen)
    direction = torch.randn(x.shape, generator = gen)

    def hvp(logps):
        grad, = torch.autograd.grad(logps.sum(), x, create_graph = True)
        return torch.autograd.grad(grad, x, direction)[0]

    torch.testing.assert_close(hvp(score(x, ids, 0.7)), hvp(_reference(x, ids, 0.7)))


def test_tensor_temperature_keeps_its_gradient():
    x = torch.tensor([[[0.1, 0.2, 0.8]]], requires_grad = True)
    ids = torch.tensor([[1]])
    temperature = torch.tensor(0.7, requires_grad = True)
    actual = torch.autograd.grad(score(x, ids, temperature).sum(), (x, temperature))
    expected = torch.autograd.grad(_reference(x, ids, temperature).sum(), (x, temperature))
    torch.testing.assert_close(actual, expected)


def test_rows_per_chunk_caps_forward_and_backward(monkeypatch):
    # Track the shape of the actual normalizer and the reconstructed probabilities.
    monkeypatch.setenv("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", "3")
    rows = {"forward": [], "backward": []}
    logsumexp, exp_ = torch.logsumexp, torch.Tensor.exp_

    def normalize(x, *args, **kwargs):
        rows["forward"].append(x.shape[0])
        return logsumexp(x, *args, **kwargs)

    def exponentiate(x):
        rows["backward"].append(x.shape[0])
        return exp_(x)

    monkeypatch.setattr(torch, "logsumexp", normalize)
    monkeypatch.setattr(torch.Tensor, "exp_", exponentiate)
    x = torch.randn(1, 11, 19, requires_grad = True)
    score(x, torch.arange(11).unsqueeze(0), chunks = 1).sum().backward()
    for sizes in rows.values():
        assert sum(sizes) == 11 and max(sizes) <= 3


def test_forward_ad_and_func_grad():
    # These transforms require the native differentiable implementation.
    x = torch.tensor([[[0.3, 1.7, -0.4]]], requires_grad = True)
    ids = torch.tensor([[2]])
    direction = torch.tensor([[[1.0, 0.5, -2.0]]])
    ref, = torch.autograd.grad(_reference(x, ids, 1.0).sum(), x)
    torch.testing.assert_close(torch.func.grad(lambda z: score(z, ids).sum())(x), ref)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, direction)
        tangent = torch.autograd.forward_ad.unpack_dual(score(dual, ids)).tangent
        torch.testing.assert_close(tangent, (direction * ref).sum(-1))
