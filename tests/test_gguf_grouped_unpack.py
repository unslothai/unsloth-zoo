# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import pytest
import torch

from unsloth_zoo.gguf_kernels import ops
from unsloth_zoo.gguf_kernels.formats import GGMLType as T
from unsloth_zoo.gguf_kernels.reference import dequantize_reference
from unsloth_zoo.gguf_kernels.testing import random_packed

FORWARD, BACKWARD = True, False


@pytest.mark.parametrize("arch,ggml_type,trans_b,tile,want", [
    ((8, 6), T.Q4_K, FORWARD, 16, (True, 0)),
    ((8, 6), T.Q4_K, BACKWARD, 32, (True, 0)),
    ((8, 6), T.Q4_K, FORWARD, 64, (False, 0)),
    ((7, 5), T.Q4_K, FORWARD, 16, (False, 0)),
    ((8, 9), T.Q5_K, FORWARD, 32, (True, 0)),
    ((12, 0), T.Q5_K, BACKWARD, 64, (False, 0)),
    ((8, 6), T.IQ2_XXS, FORWARD, 32, (False, 1)),
    ((8, 0), T.IQ2_XXS, BACKWARD, 32, (False, 0)),
    ((8, 6), T.IQ3_XXS, FORWARD, 16, (False, 1)),
    ((8, 6), T.IQ3_XXS, FORWARD, 32, (False, 2)),
    ((8, 6), T.IQ3_XXS, FORWARD, 128, (False, 0)),
    ((8, 6), T.IQ3_XXS, BACKWARD, 128, (False, 1)),
    ((12, 0), T.IQ3_XXS, FORWARD, 32, (False, 2)),
    ((12, 0), T.IQ4_XS, BACKWARD, 32, (False, 0)),
    ((8, 6), T.IQ1_S, FORWARD, 64, (False, 1)),
    ((8, 6), T.IQ1_S, FORWARD, 128, (False, 0)),
    ((8, 9), T.IQ1_M, FORWARD, 16, (False, 0)),
    ((8, 9), T.IQ1_M, FORWARD, 32, (False, 1)),
    ((8, 9), T.IQ1_M, BACKWARD, 32, (False, 0)),
    ((12, 0), T.IQ1_M, BACKWARD, 64, (False, 1)),
    ((8, 6), T.IQ3_S, FORWARD, 64, (False, 1)),
    ((12, 0), T.IQ3_S, FORWARD, 16, (False, 0)),
    ((8, 9), T.IQ3_S, BACKWARD, 64, (False, 1)),
    ((8, 0), T.IQ3_S, FORWARD, 32, (False, 0)),
    ((8, 9), T.IQ2_S, BACKWARD, 16, (False, 0)),
    ((8, 9), T.IQ2_XS, FORWARD, 16, (False, 1)),
])
def test_only_where_it_measured_faster(monkeypatch, arch, ggml_type, trans_b, tile, want):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: arch)
    monkeypatch.setattr(ops, "_PAIR_Q4_K", True)
    monkeypatch.setattr(ops, "_PAIR_Q5_K", True)
    monkeypatch.setattr(ops, "_IQ_GROUPS", True)
    device = torch.device("cuda", 0)
    assert ops._unpack_variant(ggml_type, True, trans_b, tile, device) == want
    assert ops._unpack_variant(ggml_type, False, trans_b, tile, device) == (False, 0)
    monkeypatch.setattr(ops, "_PAIR_Q4_K", False)
    monkeypatch.setattr(ops, "_PAIR_Q5_K", False)
    monkeypatch.setattr(ops, "_IQ_GROUPS", False)
    assert ops._unpack_variant(ggml_type, True, trans_b, tile, device) == (False, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids = ["bf16", "fp16"])
@pytest.mark.parametrize("trans_b", [FORWARD, BACKWARD], ids = ["fwd", "dx"])
@pytest.mark.parametrize("per_expert", [3, 16, 32, 100])
@pytest.mark.parametrize("ggml_type,pair,groups", [
    (T.Q4_K, True, 0), (T.Q5_K, True, 0), (T.IQ1_S, False, 1), (T.IQ1_M, False, 1), (T.IQ2_XXS, False, 1), (T.IQ2_XS, False, 1), (T.IQ2_S, False, 1),
    (T.IQ3_XXS, False, 1), (T.IQ3_XXS, False, 2), (T.IQ3_S, False, 1),
], ids = ["q4_k", "q5_k", "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_xxs_words", "iq3_s"])
def test_same_bits_as_the_general_decoder(monkeypatch, ggml_type, pair, groups, per_expert, trans_b, dtype):
    if not (ops._PAIR_Q4_K and ops._IQ_GROUPS and ops._tensor_core_dot(0)):
        pytest.skip(reason = "needs Triton 3.8 and tensor cores")
    E, N, K = 6, 512, 768
    packed = random_packed(ggml_type, E * N, K, seed = 3, special = False).reshape(E, N, -1).cuda()
    counts = torch.tensor([per_expert, 0, 2 * per_expert, 1, per_expert, per_expert - 1], dtype = torch.int32, device = "cuda")
    M = int(counts.sum())
    inner, outer = (K, N) if trans_b else (N, K)
    x = torch.randn(M, inner, device = "cuda", dtype = dtype) * 0.1
    tile = 16 if per_expert <= 16 else (32 if per_expert <= 32 else 128)
    got = {}
    for on in (True, False):
        monkeypatch.setattr(ops, "_unpack_variant", lambda *a, on = on: (pair, groups) if on else (False, 0))
        out = torch.full((M, outer), float("nan"), device = "cuda", dtype = dtype)
        ops._mm_launch_tile(x, packed, ggml_type, out, None, counts, M, outer, inner, E, N, trans_b, True, tile)
        got[on] = out
    assert torch.isfinite(got[True]).all() and got[True].abs().max() > 0
    assert torch.equal(got[True], got[False])


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids = ["bf16", "fp16"])
@pytest.mark.parametrize("trans_b", [FORWARD, BACKWARD], ids = ["fwd", "dx"])
@pytest.mark.parametrize("mode", [1, 2])
def test_mxfp4_words_are_as_exact_as_its_bytes(monkeypatch, mode, trans_b, dtype):
    if not (ops._MXFP4_WORDS and ops._tensor_core_dot(0)):
        pytest.skip(reason = "needs Triton 3.8 and tensor cores")
    E, N, K = 6, 512, 768
    packed = random_packed(T.MXFP4, E * N, K, seed = 3, special = False).reshape(E, N, -1).cuda()
    dense = dequantize_reference(packed.cpu(), T.MXFP4, (E, N, K)).double().cuda()
    counts = torch.tensor([40, 0, 90, 1, 64, 13], dtype = torch.int32, device = "cuda")
    M = int(counts.sum())
    inner, outer = (K, N) if trans_b else (N, K)
    x = torch.randn(M, inner, device = "cuda", dtype = dtype) * 0.1
    w = dense[torch.arange(E, device = "cuda").repeat_interleave(counts)]
    want = torch.einsum("mk,mnk->mn" if trans_b else "mn,mnk->mk", x.double(), w)
    monkeypatch.setattr(ops, "_reads_words", lambda *a: False)  # the tile below names the reader
    error = {}
    for unpacker in (mode, mode + 2):
        out = torch.full((M, outer), float("nan"), device = "cuda", dtype = dtype)
        tile = (64, 128, 64, 4, unpacker)
        ops._mm_launch_tile(x, packed, T.MXFP4, out, None, counts, M, outer, inner, E, N, trans_b, True, 64, None, tile)
        error[unpacker] = ((out.double() - want).norm() / want.norm()).item()
    assert error[mode + 2] <= 1.01 * error[mode] < 0.02, error
