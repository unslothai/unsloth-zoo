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

"""Test helper: drive every launch path of the vendored gather_attn Triton forward and backward on CPU
tensors under ``_ttir_address_width.compile_only`` so each launched kernel is compiled (never run)."""

from __future__ import annotations

import contextlib
import os

import torch

from unsloth_zoo._vendored.attn_gym._backends.triton import utils
from unsloth_zoo._vendored.attn_gym.sparse.gather_attn.impl.triton import (
    backward,
    forward,
    primitives,
    shared_backward,
)

# (heads, head_dim, window, rope_dim, packed, dtype, tma, deterministic)
CASES = [
    (16, 512, 0, 0, False, torch.bfloat16, False, False),
    (16, 512, 0, 0, False, torch.bfloat16, False, True),
    (16, 512, 64, 0, True, torch.bfloat16, False, False),
    (16, 128, 64, 0, True, torch.bfloat16, True, False),
    (16, 128, 64, 0, False, torch.bfloat16, False, True),
    (16, 512, 64, 64, True, torch.bfloat16, False, False),
    (16, 128, 64, 64, False, torch.bfloat16, False, False),
    (8, 128, 64, 0, True, torch.bfloat16, True, False),
    (8, 128, 64, 0, False, torch.float32, False, False),
    (8, 512, 0, 0, False, torch.float16, False, True),
    (16, 128, 64, 0, False, torch.float32, True, False),
    # Paired deterministic backward and fewer than 16 heads on the shared schedule.
    (12, 512, 64, 64, True, torch.bfloat16, False, True),
    (12, 128, 0, 32, False, torch.bfloat16, False, True),
    (4, 128, 64, 32, True, torch.bfloat16, False, False),
    (8, 128, 0, 0, False, torch.bfloat16, False, True),
]


@contextlib.contextmanager
def cpu_ops():
    """Route the gather_attn custom ops' CPU dispatch to their CUDA implementations and make
    torch.cuda.device a no-op, so the fused path can run (interpreted) or compile on CPU tensors."""
    from unsloth_zoo._vendored.attn_gym.sparse.gather_attn.impl import ops

    lib = torch.library.Library("unsloth_attn_gym", "IMPL")
    lib.impl("_gather_attn_fwd", ops._gather_attn_fwd_cuda, "CPU")
    lib.impl("_gather_attn_bwd", ops._gather_attn_bwd_cuda, "CPU")
    saved = torch.cuda.device
    torch.cuda.device = lambda *a, **k: contextlib.nullcontext()
    try:
        yield
    finally:
        torch.cuda.device = saved
        lib._destroy()


def fused_gather_attn(query, local_kv, sparse_kv, kv_indices, attention_sink, *, sliding_window_size, scale,
                      cu_seqlens = None, cu_seqlens_k = None):
    """The public fused path minus its CUDA-device check: split pairs, then the Triton autograd op."""
    from unsloth_zoo._vendored.attn_gym.sparse.gather_attn.impl import gather_attn

    def split(value):
        if value is None:
            return None, None
        return (value.latent, value.rope) if hasattr(value, "latent") else (value, None)

    q, q_rope = split(query)
    local, local_rope = split(local_kv)
    sparse, sparse_rope = split(sparse_kv)
    output, _ = gather_attn(
        q, local, sparse, kv_indices, attention_sink, cu_seqlens, cu_seqlens_k, sliding_window_size,
        sparse.shape[1] == 1, scale = scale, backend = "triton",
        query_rope = q_rope, sparse_rope = sparse_rope, local_rope = local_rope,
    )
    return output


@contextlib.contextmanager
def preserved_determinism():
    """Restore the deterministic flag, warn_only and Inductor's own deterministic setting."""
    import torch._inductor.config as inductor_config

    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    inductor = getattr(inductor_config, "deterministic", None)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only = previous[1])
        if inductor is not None:
            inductor_config.deterministic = inductor


@contextlib.contextmanager
def forced_int64(enabled = True):
    """Make every launch pick its USE_INT64_OFFSETS specialization."""
    names = []
    for module in (utils, primitives, forward, backward, shared_backward):
        for attr in ("requires_int64_offsets",):
            if hasattr(module, attr):
                names.append((module, attr, getattr(module, attr)))
    force = getattr(utils, "force_int64_offsets", None)
    try:
        if enabled:
            for module, attr, _ in names:
                setattr(module, attr, lambda *a, **k: True)
            if force is not None:
                utils.force_int64_offsets = True
        yield
    finally:
        for module, attr, value in names:
            setattr(module, attr, value)
        if force is not None:
            utils.force_int64_offsets = force


def run_case(heads, head_dim, window, rope_dim, packed, dtype, tma, deterministic, seq = 64, topk = 16):
    g = torch.Generator().manual_seed(0)
    batch = 1
    query = torch.randn(batch, heads, seq, head_dim, generator = g).to(dtype)
    pool = torch.randn(batch, 1, seq, head_dim, generator = g).to(dtype)
    sparse_kv = pool.expand(-1, heads, -1, -1)
    local_kv = sparse_kv if window else None
    kv_indices = torch.randint(-1, seq, (batch, seq, topk), generator = g, dtype = torch.int32)
    sink = torch.zeros(heads, dtype = torch.float32)
    cu = torch.tensor([0, seq // 2, seq], dtype = torch.int32) if packed else None
    rope = {}
    if rope_dim:
        query_rope = torch.randn(batch, heads, seq, rope_dim, generator = g).to(dtype)
        sparse_rope = torch.randn(batch, 1, seq, rope_dim, generator = g).to(dtype).expand(-1, heads, -1, -1)
        rope = dict(query_rope = query_rope, sparse_rope = sparse_rope, local_rope = sparse_rope if window else None)
    old_tma = (forward.can_use_tma, backward.can_use_tma)
    forward.can_use_tma = backward.can_use_tma = (lambda t: tma)
    old_env = os.environ.get("UNSLOTH_ATTN_GYM_AUTOTUNE")
    os.environ["UNSLOTH_ATTN_GYM_AUTOTUNE"] = "0"
    try:
        output, lse = forward._launch_forward(
            query, sparse_kv, local_kv, kv_indices, sink, cu, cu, window, head_dim ** -0.5, **rope,
        )
        selected, offsets = backward._build_index_query_map(kv_indices, seq, cu, cu)
        with preserved_determinism():
            torch.use_deterministic_algorithms(deterministic, warn_only = True)
            backward._launch_backward(
                query, sparse_kv, local_kv, kv_indices, selected, offsets, sink, cu, cu,
                output, lse, torch.randn_like(output), window, True, head_dim ** -0.5, **rope,
            )
    finally:
        forward.can_use_tma, backward.can_use_tma = old_tma
        if old_env is None:
            os.environ.pop("UNSLOTH_ATTN_GYM_AUTOTUNE", None)
        else:
            os.environ["UNSLOTH_ATTN_GYM_AUTOTUNE"] = old_env
