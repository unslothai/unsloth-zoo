# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Grouped GGUF experts: the Q4_K / IQ2_XXS / IQ3_XXS tiles that read each field once give the same bits."""

import pytest
import torch

from unsloth_zoo.gguf_kernels import ops
from unsloth_zoo.gguf_kernels.formats import GGMLType as T
from unsloth_zoo.gguf_kernels.testing import random_packed

FORWARD, BACKWARD = True, False


@pytest.mark.parametrize("arch,ggml_type,trans_b,tile,want", [
    ((8, 6), T.Q4_K, FORWARD, 16, (True, False)),
    ((8, 6), T.Q4_K, BACKWARD, 32, (True, False)),
    ((8, 6), T.Q4_K, FORWARD, 64, (False, False)),
    ((8, 6), T.IQ2_XXS, FORWARD, 32, (False, True)),
    ((8, 6), T.IQ3_XXS, FORWARD, 32, (False, False)),
    ((8, 6), T.IQ3_XXS, BACKWARD, 128, (False, True)),
    ((12, 0), T.IQ3_XXS, FORWARD, 32, (False, True)),
    ((12, 0), T.IQ4_XS, BACKWARD, 32, (False, False)),
    ((8, 0), T.IQ2_XXS, BACKWARD, 32, (False, False)),
    ((7, 5), T.Q4_K, FORWARD, 16, (False, False)),
])
def test_only_where_it_measured_faster(monkeypatch, arch, ggml_type, trans_b, tile, want):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: arch)
    monkeypatch.setattr(ops, "_PAIR_Q4_K", True)
    monkeypatch.setattr(ops, "_IQ_GROUPS", True)
    device = torch.device("cuda", 0)
    assert ops._unpack_variant(ggml_type, True, trans_b, tile, device) == want
    assert ops._unpack_variant(ggml_type, False, trans_b, tile, device) == (False, False)
    monkeypatch.setattr(ops, "_PAIR_Q4_K", False)
    monkeypatch.setattr(ops, "_IQ_GROUPS", False)
    assert ops._unpack_variant(ggml_type, True, trans_b, tile, device) == (False, False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids = ["bf16", "fp16"])
@pytest.mark.parametrize("trans_b", [FORWARD, BACKWARD], ids = ["fwd", "dx"])
@pytest.mark.parametrize("per_expert", [3, 16, 32, 100])
@pytest.mark.parametrize("ggml_type", [T.Q4_K, T.IQ2_XXS, T.IQ3_XXS], ids = ["q4_k", "iq2_xxs", "iq3_xxs"])
def test_same_bits_as_the_general_decoder(monkeypatch, ggml_type, per_expert, trans_b, dtype):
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
        pair, iq = on and ggml_type == T.Q4_K, on and ggml_type != T.Q4_K
        monkeypatch.setattr(ops, "_unpack_variant", lambda *a, pair = pair, iq = iq: (pair, iq))
        out = torch.full((M, outer), float("nan"), device = "cuda", dtype = dtype)
        ops._mm_launch_tile(x, packed, ggml_type, out, None, counts, M, outer, inner, E, N, trans_b, True, tile)
        got[on] = out
    assert torch.isfinite(got[True]).all() and got[True].abs().max() > 0
    assert torch.equal(got[True], got[False])
