# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""vLLM adds a LoRA onto a layer output that is already rounded to bfloat16, and rounds again: an update under half a
step of the output is lost. add_by_chance sums in float32 and rounds up or down by chance, so it arrives on average.
The draw depends only on the two values and the column: the same tokens give the same output in every batch."""

import torch

try:
    import triton
    import triton.language as tl
except Exception:
    triton = tl = None

__all__ = ["add_by_chance"]

_FAILED = set()  # devices whose kernel failed once: vLLM's own add serves them

if triton is not None:
    @triton.jit(do_not_specialize = ["M"])
    def _add_by_chance_kernel(
        out_ptr, term_ptr, mapping_ptr,
        M, N, stride_om, stride_tm,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,  # rows (tokens) / columns (out features) of a tile
    ):
        rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        served = tl.load(mapping_ptr + rm, mask = rm < M, other = -1) >= 0
        mask = served[:, None] & (rn[None, :] < N)
        rm64 = rm.to(tl.int64)
        out_ptrs = out_ptr + rm64[:, None] * stride_om + rn[None, :]
        out = tl.load(out_ptrs, mask = mask, other = 0.0).to(tl.float32)
        term = tl.load(term_ptr + rm64[:, None] * stride_tm + rn[None, :], mask = mask, other = 0.0).to(tl.float32)
        # Both hold 16 bits: one word names the pair.
        x = out.to(tl.uint32, bitcast = True) | (term.to(tl.uint32, bitcast = True) >> 16)
        x = (x ^ (x >> 16)).to(tl.int32) * -2048144789 + (rn[None, :] + 1) * -1640531527
        x = (x.to(tl.uint32) ^ (x.to(tl.uint32) >> 13)).to(tl.int32) * -1028477387
        x = x.to(tl.uint32) ^ (x.to(tl.uint32) >> 16)
        # 16 random bits below the bfloat16 mantissa, then truncated. A sum that bfloat16 holds has zeros there: no change.
        total = (out + term).to(tl.uint32, bitcast = True)
        total = (total + (x & 0xFFFF)) & 0xFFFF0000
        tl.store(out_ptrs, total.to(tl.float32, bitcast = True).to(out_ptr.dtype.element_ty), mask = mask)


def _add_reference(out, term, served):
    """The same in torch, for tests and for devices without Triton."""
    word = 0xFFFFFFFF
    bits = lambda t: t.float().view(torch.int32).to(torch.int64) & word
    signed = lambda t: torch.where(t >= 1 << 31, t - (1 << 32), t)
    columns = torch.arange(1, out.shape[1] + 1, device = out.device)[None]
    x = bits(out) | (bits(term) >> 16)
    x = ((x ^ (x >> 16)) * 2246822507 + columns * 2654435769) & word
    x = ((x ^ (x >> 13)) * 3266489909) & word
    x = x ^ (x >> 16)
    total = ((bits(out.float() + term.float()) + (x & 0xFFFF)) & word) & 0xFFFF0000
    total = signed(total).to(torch.int32).view(torch.float32).to(out.dtype)
    return torch.where(served[:, None], total, out)
pass


def add_by_chance(out, write_term, mapping):
    """out [M, N] += term, in place. write_term(t) fills a [M, N] buffer with the LoRA's own output for the rows that a
    LoRA serves (mapping >= 0). False: not done, `out` is untouched."""
    if out.dtype is not torch.bfloat16 or out.dim() != 2 or out.stride(1) != 1 or str(out.device) in _FAILED: return False
    term = torch.empty(out.shape, dtype = out.dtype, device = out.device)
    write_term(term)
    if triton is None or not out.is_cuda:
        out.copy_(_add_reference(out, term, mapping >= 0))
        return True
    M, N = out.shape
    BLOCK_M, BLOCK_N = (32, 128) if M > 32 else (max(1, triton.next_power_of_2(M)), 256)
    try:
        with torch.cuda.device(out.device):
            _add_by_chance_kernel[(triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))](
                out, term, mapping, M, N, out.stride(0), term.stride(0), BLOCK_M = BLOCK_M, BLOCK_N = BLOCK_N,
                num_warps = 4,
            )
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as error:
        # A launch refuses before it writes, so the caller can still add in vLLM's way.
        _FAILED.add(str(out.device))
        print(f"Unsloth: the exact LoRA add for vLLM failed ({error!r}); vLLM's own add is used.")
        return False
    return True
pass
