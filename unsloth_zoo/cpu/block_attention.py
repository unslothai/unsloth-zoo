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
"""Causal training attention on the CPU from cache-sized blocks of batched matmuls.

Same arithmetic as torch's float32 CPU attention kernel: scores, softmax and all gradients in float32, probabilities
recomputed in backward. Here the matmuls are torch.bmm calls over a few heads and 64 or 128 query rows, so the scores
stay in the cache. Forward + backward of one layer, 2 x 512 tokens, torch's kernel (what training used) against this:

    Arm Neoverse N2, Linux            Qwen3-0.6B 108 / 78 ms    Llama 3.2 1B 122 / 88 ms
    AVX2 (EPYC 7763), Linux           106 / 82                  121 / 93
    AVX2 (EPYC 7763), Windows         118 / 89                  159 / 100
    Zen 4 (EPYC 9V74), Windows, bf16  117 / 80                  183 / 89
    Zen 5 (EPYC 9V45), Windows, bf16  86 / 63                   120 / 70

No clear gain, or a loss, with AVX-512 or AMX on Linux, on Windows on Arm, below about 200 and from about 1000 tokens.
"""
import functools
import os
import platform

import torch
from torch.autograd.function import once_differentiable

ENGAGED = [0]
# Query rows per block and bytes of scores per block of heads.
ROWS, SCORE_BYTES = (128, 16 << 20) if platform.machine().lower() in ("aarch64", "arm64") else (64, 2 << 20)
MIN_LENGTH, MAX_LENGTH = 192, 768


class _Blocks:
    """Scratch buffers and the walk over (batch row, head group, query rows)."""

    def __init__(self, q, k, mask, scale, buffers):
        self.B, self.H, self.L, _ = q.shape
        self.repeats = self.H // k.shape[1]
        self.mask, self.scale = mask, scale
        self.rows = min(ROWS, self.L)
        self.heads = max(1, min(self.H, SCORE_BYTES // (4 * self.rows * self.L)))
        self.scratch = [torch.empty(self.heads * self.rows * self.L) for _ in range(buffers)]
        self.hidden = torch.ones(self.rows, self.rows, dtype = torch.bool).triu_(1)
        self.owner = torch.arange(self.H) // self.repeats

    def groups(self):
        for b in range(self.B):
            for h in range(0, self.H, self.heads):
                yield b, slice(h, min(self.H, h + self.heads))

    def steps(self):
        for start in range(0, self.L, self.rows):
            yield start, min(self.L, start + self.rows)

    def shared(self, x, b, heads):
        """Key / value heads of a group of query heads, contiguous."""
        x = x[b, heads] if self.repeats == 1 else x[b].index_select(0, self.owner[heads])
        return x.float()

    def buffer(self, i, shape):
        return self.scratch[i][:shape[0] * shape[1] * shape[2]].view(shape)

    def probabilities(self, q, k, b, start, stop):
        shape = (q.shape[0], stop - start, stop)
        scores, out = self.buffer(0, shape), self.buffer(1, shape)
        torch.bmm(q[:, start:stop], k[:, :stop].transpose(1, 2), out = scores).mul_(self.scale)
        if self.mask is None:
            n = stop - start
            scores[:, :, start:].masked_fill_(self.hidden[:n, :n], float("-inf"))
        else:
            scores.masked_fill_(~self.mask[b if self.mask.shape[0] > 1 else 0, 0, start:stop, :stop], float("-inf"))
        return torch.softmax(scores, -1, out = out)


class _BlockAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, mask, scale, out_dtype):
        ctx.save_for_backward(query, key, value)
        ctx.args = (mask, scale)
        blocks = _Blocks(query, key, mask, scale, 2)
        out = torch.empty(query.shape, dtype = out_dtype)
        for b, heads in blocks.groups():
            q, k, v = query[b, heads].float(), blocks.shared(key, b, heads), blocks.shared(value, b, heads)
            for start, stop in blocks.steps():
                out[b, heads, start:stop] = torch.bmm(blocks.probabilities(q, k, b, start, stop), v[:, :stop])
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        query, key, value = ctx.saved_tensors
        blocks = _Blocks(query, key, *ctx.args, 3)
        dq, dk, dv = torch.empty(query.shape), torch.zeros(key.shape), torch.zeros(value.shape)
        for b, heads in blocks.groups():
            q, k, v = query[b, heads].float(), blocks.shared(key, b, heads), blocks.shared(value, b, heads)
            g, owner = grad[b, heads].float(), blocks.owner[heads]
            gk, gv = torch.zeros(k.shape), torch.zeros(v.shape)
            for start, stop in blocks.steps():
                rows = g[:, start:stop]
                p = blocks.probabilities(q, k, b, start, stop)
                dp, dz = blocks.buffer(0, p.shape), blocks.buffer(2, p.shape)
                gv[:, :stop] += torch.bmm(p.transpose(1, 2), rows)
                torch.bmm(rows, v[:, :stop].transpose(1, 2), out = dp)
                torch.mul(dp, p, out = dz)  # softmax backward: p * (dp - sum(p * dp))
                dz.addcmul_(p, dz.sum(-1, keepdim = True), value = -1).mul_(blocks.scale)
                dq[b, heads, start:stop] = torch.bmm(dz, k[:, :stop])
                gk[:, :stop] += torch.bmm(dz.transpose(1, 2), q[:, start:stop])
            dk[b].index_add_(0, owner, gk)
            dv[b].index_add_(0, owner, gv)
        return dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype), None, None, None


def block_attention(query, key, value, mask = None, scale = None, out_dtype = None):
    """Causal attention of (batch, heads, length, width) query and (batch, heads / n, length, width) key / value.
    `mask` is None or a (batch or 1, 1, length, length) bool mask within the causal triangle, True = visible, with at
    least one visible key per query."""
    ENGAGED[0] += 1
    if scale is None:
        scale = query.shape[-1] ** -0.5
    return _BlockAttention.apply(query, key, value, mask, scale, out_dtype or query.dtype)


def _setting():
    return os.environ.get("UNSLOTH_CPU_BLOCK_ATTENTION", "").strip().lower()


def block_attention_pays():
    """Where it was measured faster (see above): Linux on Arm, x86 without AVX-512, and Windows on x86 with bf16 but no
    AMX. UNSLOTH_CPU_BLOCK_ATTENTION=0 / 1 turns it off / on anywhere."""
    if _setting() in ("0", "false", "no", "off"):
        return False
    if _setting() in ("1", "true", "yes", "on"):
        return True
    system, machine = platform.system(), platform.machine().lower()
    if machine in ("aarch64", "arm64"):
        return system == "Linux"
    if machine not in ("x86_64", "amd64") or system not in ("Linux", "Windows"):
        return False
    try:
        capability = torch.backends.cpu.get_cpu_capability()
        if capability == "AVX2" or system == "Linux":
            return capability == "AVX2"
        from .runtime import cpu_bf16_supported
        return cpu_bf16_supported() and not torch.cpu._is_amx_tile_supported()
    except Exception:
        return False


def _causal_bool_mask(mask, batch, length):
    """A (batch or 1, 1, length, length) bool mask that shows no future key and leaves no query without a key. The
    verdict is kept on the mask like the other verdicts of ops.py: the layers of one forward share the mask."""
    from .ops import _CAUSAL_PAD_EPOCH
    if not (isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and mask.dim() == 4
            and mask.device.type == "cpu" and mask.shape[0] in (1, batch) and mask.shape[1] == 1
            and mask.shape[-2] == mask.shape[-1] == length):
        return False
    stamp = None if mask.is_inference() else getattr(mask, "_unsloth_block_causal", None)
    if stamp is not None and stamp[0] == _CAUSAL_PAD_EPOCH[0]:
        return stamp[1]
    ok = bool(mask.any(-1).all()) and not any(bool(row[0].triu(1).any()) for row in mask)
    if not mask.is_inference():
        try:
            mask._unsloth_block_causal = (_CAUSAL_PAD_EPOCH[0], ok)
        except Exception:
            pass
    return ok


def _takes(module, query, key, value, mask, args, kwargs):
    if torch.compiler.is_compiling() or args or not all(
            type(x) is torch.Tensor and x.device.type == "cpu" and x.dim() == 4 for x in (query, key, value)):
        return False
    batch, heads, length, width = query.shape
    if not MIN_LENGTH <= length <= MAX_LENGTH or length != key.shape[2] or key.shape != value.shape or key.shape[0] != batch \
            or key.shape[3] != width or heads % key.shape[1]:
        return False
    if {query.dtype, key.dtype, value.dtype} - {torch.bfloat16, torch.float32}:
        return False
    if kwargs.get("dropout", 0.0) or any(kwargs.get(name) is not None for name in ("cache", "position_bias", "softcap")) \
            or kwargs.get("output_attentions"):
        return False
    causal = kwargs.get("is_causal")
    if mask is None:
        return bool(getattr(module, "is_causal", True) if causal is None else causal)
    return _causal_bool_mask(mask, batch, length)


def patch_cpu_block_attention():
    """Full-sequence causal attention (training, and the no-grad reference forwards compared with it) through
    block_attention; everything else goes to the function that was registered before."""
    if not block_attention_pays():
        return False
    try:
        from transformers.integrations import sdpa_attention
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    except Exception:
        return False
    if getattr(original, "_unsloth_cpu_block", False):
        return True

    @functools.wraps(original)
    def sdpa_attention_forward(module, query, key, value, attention_mask, *args, **kwargs):
        if not _takes(module, query, key, value, attention_mask, args, kwargs):
            return original(module, query, key, value, attention_mask, *args, **kwargs)
        from .ops import _cpu_autocast_state
        autocast, dtype = _cpu_autocast_state()  # torch's kernel returns the autocast dtype
        with torch.autocast("cpu", enabled = False):
            out = block_attention(query, key, value, attention_mask, kwargs.get("scaling"),
                                  dtype if autocast else query.dtype)
        return out.transpose(1, 2).contiguous(), None

    sdpa_attention_forward._unsloth_cpu_block = True
    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa_attention_forward
    if getattr(sdpa_attention, "sdpa_attention_forward", None) is original:
        sdpa_attention.sdpa_attention_forward = sdpa_attention_forward
    return True
