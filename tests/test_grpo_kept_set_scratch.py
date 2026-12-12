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

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

import unsloth_zoo.rl_replacements as rr

ROWS, VOCAB = 8, 512


def _logits(seed = 0):
    g = torch.Generator().manual_seed(seed)
    z = ((torch.randn(ROWS, VOCAB, generator = g) * 6).round() / 2)  # exact ties at every cutoff
    z[0] = 1.5
    z[1, : VOCAB // 2] = float("-inf")
    z[2] = float("-inf")
    z[3, 5] = float("nan")
    z[4, : VOCAB - 3] = float("-inf")
    z[5] = z[5].clamp(max = -1.0)
    return z


def _reference_keep(z, index, top_k, top_p, min_p, triton_sampler):
    index = index.unsqueeze(-1)
    selected = torch.gather(z, -1, index)
    keep = rr._truncated_support_mask_impl(z, top_k, top_p, min_p, triton_sampler)
    selected_kept = torch.gather(keep, -1, index)
    smallest = z.masked_fill(~keep, float("inf")).amin(dim = -1, keepdim = True)
    tied = (~selected_kept) & (selected == smallest)
    boundary = (keep & (z == smallest)).to(torch.int32).argmax(dim = -1, keepdim = True)
    keep = keep.scatter(-1, boundary, torch.gather(keep, -1, boundary) & ~tied)
    return keep.scatter(-1, index, torch.ones_like(selected_kept))


class _FullVocab4Byte(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        inputs = {t.untyped_storage().data_ptr() for t in tree_flatten((args, kwargs))[0] if isinstance(t, torch.Tensor)}
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor) and tuple(t.shape) == (ROWS, VOCAB) and t.element_size() == 4:
                ptr = t.untyped_storage().data_ptr()
                if ptr not in inputs:
                    self.count += 1
        return out


@pytest.mark.parametrize("triton_sampler", [False, True])
@pytest.mark.parametrize("top_k", [1, 20, 64])
@pytest.mark.parametrize("top_p", [1.0, 0.9])
@pytest.mark.parametrize("min_p", [0.0, 0.05])
def test_kept_set_and_logp_unchanged(triton_sampler, top_k, top_p, min_p):
    z = _logits(top_k)
    index = torch.randint(0, VOCAB, (ROWS,), generator = torch.Generator().manual_seed(1))
    expected = _reference_keep(z.clone(), index, top_k, top_p, min_p, triton_sampler)
    keep = rr._truncated_support_keep(z, index, top_k, top_p, min_p, triton_sampler)
    assert torch.equal(keep, expected)
    before = z.clone()
    logp, lse, kept = rr._kept_set_chunk_forward(z, index, (top_k, top_p, min_p, triton_sampler, None))
    assert torch.equal(z.nan_to_num(9.0), before.nan_to_num(9.0))
    assert torch.equal(kept, expected)
    z64 = z.double().masked_fill(~kept, float("-inf"))
    ref = z64.gather(1, index[:, None]).squeeze(1) - torch.logsumexp(z64, dim = -1)
    finite = ref.isfinite()
    torch.testing.assert_close(logp.double()[finite], ref[finite], rtol = 0, atol = 1e-5)
    assert torch.equal(lse[finite], (z.gather(1, index[:, None]).squeeze(1) - logp)[finite])


@pytest.mark.parametrize("triton_sampler, budget", [(False, 2), (True, 4)])
def test_top_k_mask_and_boundary_skip_full_vocab_copies(monkeypatch, triton_sampler, budget):
    # Eager so the mask's ops are visible. Budget: boundary min's masked copy, plus Triton's row-min copy and tie rank.
    monkeypatch.setattr(rr, "_truncated_support_mask", rr._truncated_support_mask_impl)
    z = _logits(3)
    index = torch.randint(0, VOCAB, (ROWS,), generator = torch.Generator().manual_seed(2))
    mode = _FullVocab4Byte()
    with mode:
        rr._truncated_support_keep(z, index, 64, 1.0, 0.0, triton_sampler)
    assert mode.count <= budget, mode.count


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "allocator peak needs CUDA")
def test_kept_set_forward_peak_cuda():
    rows, vocab = 256, 32768
    torch.manual_seed(0)
    z = torch.randn(rows, vocab, device = "cuda") * 3
    index = torch.randint(0, vocab, (rows,), device = "cuda")
    rr._kept_set_chunk_forward(z, index, (64, 1.0, 0.0, True, None))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    rr._kept_set_chunk_forward(z, index, (64, 1.0, 0.0, True, None))
    torch.cuda.synchronize()
    per_logit = (torch.cuda.max_memory_allocated() - start) / z.numel()
    # T4 measured ~7 bytes per logit now, ~11 before; the bound sits between.
    assert per_logit < 9.0, per_logit
