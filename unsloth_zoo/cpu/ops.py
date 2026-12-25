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

"""Pure-torch CPU replacements. No Triton, no CUDA."""

__all__ = [
    "chunked_linear_cross_entropy",
    "patch_chunked_causal_lm_loss",
]

import functools
import importlib
import inspect
import math
import os
import sys
import types
import weakref

import torch
import torch.nn.functional as F


def _cpu_fp16_autocast():
    try:
        return torch.is_autocast_enabled("cpu") and torch.get_autocast_dtype("cpu") == torch.float16
    except TypeError:
        # Older torch: the device-less CPU autocast API.
        return torch.is_autocast_cpu_enabled() and torch.get_autocast_cpu_dtype() == torch.float16


def _cpu_autocast_state():
    try:
        return torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu")
    except TypeError:
        return torch.is_autocast_cpu_enabled(), torch.get_autocast_cpu_dtype()


def _softmax_without_collapse(z, y, keep_logits = False, out = None):
    """Returns softmax(z) with target column zeroed, log p_t and shifted z_t, shifting z in place; sums other classes
    apart from exp(0)=1, else p_t rounds to 1 past a ~16.6 lead (softmax collapse, arXiv 2610.31642)."""
    z.sub_(z.amax(-1, keepdim = True))
    target = z.gather(-1, y)
    p = torch.exp(z, out = out) if keep_logits else z.exp_()
    others = p.scatter_(-1, y, 0.0).sum(-1, keepdim = True)
    log_p_target = -F.softplus(torch.log(others) - target)
    p.div_(others + torch.exp(target))
    return p, log_p_target, target


def _chunked_ce_forward_impl(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor,
                        chunk_rows: int, ignore_index: int, need_hidden_grad: bool,
                        need_weight_grad: bool, exact: bool, amp: bool,
                        amp_dtype: torch.dtype, softcap: float = 0.0,
                        logit_scale: float = 1.0,
                        head_grad_scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Opaque to Dynamo/AOT: the runtime loop keeps logits bounded without specialising symbolic rows.
    # Compiled graphs run with autocast off, so the caller's CPU autocast is passed in and restored here.
    bf16_grad = need_weight_grad and _bf16_head_grad(weight, hidden, exact, amp and amp_dtype == torch.bfloat16)
    with torch.autocast("cpu", dtype = amp_dtype, enabled = amp):
        valid = labels != ignore_index
        if bool(valid.all()):
            return _chunked_ce_forward_loop(
                hidden, weight, labels, chunk_rows, ignore_index, need_hidden_grad, need_weight_grad, exact,
                amp_dtype if amp else None, softcap, logit_scale, head_grad_scale, bf16_grad,
            )
        # Ignored rows skip the LM head GEMMs (compiled calls too: this op is opaque); their hidden grads are zero.
        keep = valid.nonzero().squeeze(-1)
        total, grad_hidden, grad_weight = _chunked_ce_forward_loop(
            hidden.index_select(0, keep), weight, labels.index_select(0, keep), chunk_rows, ignore_index,
            need_hidden_grad, need_weight_grad, exact, amp_dtype if amp else None, softcap, logit_scale,
            head_grad_scale, bf16_grad,
        )
        if need_hidden_grad:
            grad_hidden = grad_hidden.new_zeros(hidden.shape).index_copy_(0, keep, grad_hidden)
        return total, grad_hidden, grad_weight


def _native_bf16_gemm():
    """Emulated bf16 GEMMs are far slower than fp32 (EPYC 7763: 4.4 s vs 0.14 s for a 48-row head gradient)."""
    if os.environ.get("UNSLOTH_CPU_HEAD_BF16", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    from .runtime import cpu_bf16_supported
    return cpu_bf16_supported()


def _bf16_head_grad(weight, hidden, exact, bf16_autocast = False):
    """bf16 weights with bf16 hidden states (bf16 full finetuning): the head gradient is formed by bf16 GEMMs, which
    accumulate in fp32 inside, as autograd forms every other bf16 layer's weight gradient. The fp32 path is an fp32
    GEMM into a [V, H] fp32 buffer (622 MB for a 151k vocab) that backward then casts to bf16 anyway: fp32 GEMMs are
    2-4x slower than bf16 ones on CPUs with native bf16 (only there: see _native_bf16_gemm). One GEMM over all rows, so the gradient is rounded once: up
    to H rows, whose bf16 logit gradients [rows, V] take no more memory than the fp32 path's buffer; more rows keep
    the fp32 path. Decided on the call's rows before ignored ones are dropped, so the fake op agrees.

    float32 masters under bf16 autocast take the same bf16 GEMM, as autocast does for other layers.
    Kill switches: UNSLOTH_CPU_HEAD_GRAD_FP32=1 (both cases), UNSLOTH_CPU_HEAD_GRAD_BF16_AUTOCAST=0 (float32 weights)."""
    if exact or hidden.shape[0] > weight.shape[1] or os.environ.get("UNSLOTH_CPU_HEAD_GRAD_FP32", "0") == "1":
        return False
    if weight.dtype == torch.bfloat16 and hidden.dtype == torch.bfloat16:
        return _native_bf16_gemm()
    if (bf16_autocast and weight.dtype == torch.float32 and hidden.dtype in (torch.float32, torch.bfloat16)
            and os.environ.get("UNSLOTH_CPU_HEAD_GRAD_BF16_AUTOCAST", "1") != "0"):
        return _native_bf16_gemm()
    return False


def _chunked_ce_forward_loop(hidden, weight, labels, chunk_rows, ignore_index, need_hidden_grad,
                             need_weight_grad, exact, amp_dtype = None, softcap = 0.0, logit_scale = 1.0,
                             head_grad_scale = 1.0, bf16_grad = False):
    """CE over softcap * tanh(hidden @ W.T * logit_scale / softcap) (no tanh if softcap is 0). head_grad_scale (bf16
    head gradients only) is applied in fp32 before the bf16 rounding, so backward need not scale a bf16 buffer."""
    rows = hidden.shape[0]
    # A detached head misses autocast's cast cache, so cast it once instead of per chunk.
    mm_weight = weight
    if amp_dtype is not None and weight.is_floating_point() and weight.dtype not in (amp_dtype, torch.float64):
        mm_weight = weight.to(amp_dtype)
    grad_dtype = torch.float32 if exact else hidden.dtype
    grad_hidden = torch.empty(hidden.shape, dtype = grad_dtype) if need_hidden_grad else torch.empty(0)
    # The head gradient is [V, H] fp32 (622 MB for a 151k vocab): the first chunk's product becomes the buffer, so
    # it is never zero filled first; later chunks add into it in place. bf16_grad: each chunk's bf16 logit gradient
    # is kept, and one bf16 GEMM over all rows forms the head gradient after the loop.
    lows = []
    grad_weight = None
    total = torch.zeros((), dtype = torch.float32)
    amp_on, amp_now = _cpu_autocast_state()
    bf16_amp = amp_on and amp_now == torch.bfloat16
    emulated = (need_hidden_grad and not exact and (bf16_amp or hidden.dtype == mm_weight.dtype == torch.bfloat16)
                and not _native_bf16_gemm())
    fp_dtypes = (torch.bfloat16, torch.float32)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        y = labels[start:end]
        valid = y != ignore_index
        # Zero ignored rows first: fp16 can overflow to inf in the projection, and NaN * 0 stays NaN.
        h = torch.where(valid.unsqueeze(-1), hidden[start:end], hidden.new_zeros(()))
        logits = (h @ mm_weight.t()).float()
        if logit_scale != 1.0:
            logits.mul_(logit_scale)
        slope = None
        if softcap > 0:
            logits.div_(softcap).tanh_()
            if need_hidden_grad or need_weight_grad:
                slope = logits.square().neg_().add_(1)
            logits.mul_(softcap)
        safe_y = torch.where(valid, y, torch.zeros_like(y)).unsqueeze(-1)
        logits, log_p_target, _ = _softmax_without_collapse(logits, safe_y)
        total -= (log_p_target.squeeze(-1) * valid).sum()
        if need_hidden_grad or need_weight_grad:
            # softmax - onehot on valid rows; p_t - 1 = expm1(log p_t).
            logits.scatter_(-1, safe_y, torch.expm1(log_p_target))
            logits.mul_(valid.unsqueeze(-1))
            if slope is not None:
                logits.mul_(slope)
                del slope
            if logit_scale != 1.0:
                logits.mul_(logit_scale)
            # bf16_grad: round logits to bf16 as autocast does, so dh is unchanged.
            low = logits.to(torch.bfloat16 if bf16_grad else h.dtype) if not exact and (need_hidden_grad or bf16_grad) \
                else None
            if need_hidden_grad:
                if exact:
                    with torch.autocast("cpu", enabled = False):
                        grad_hidden[start:end] = logits @ weight.float()
                elif emulated and low.dtype in fp_dtypes and mm_weight.dtype in fp_dtypes:
                    _low_head_mm(low, mm_weight, grad_hidden[start:end])
                else:
                    grad_hidden[start:end] = low @ mm_weight
            if bf16_grad:
                lows.append(low if head_grad_scale == 1.0 else (logits * head_grad_scale).to(torch.bfloat16))
            elif need_weight_grad:
                if grad_weight is None:
                    grad_weight = torch.empty(weight.shape, dtype = torch.float32)
                    with torch.autocast("cpu", enabled = False):
                        torch.mm(logits.t(), h.float(), out = grad_weight)
                else:
                    grad_weight.addmm_(logits.t(), h.float())
        # Free logits before the next projection, else two chunks' logits coexist beside the head copy.
        del logits
        low = None
    if bf16_grad and lows:
        # Every row here is a valid one (the caller dropped ignored rows), so hidden needs no zeroing.
        low_all = lows[0] if len(lows) == 1 else torch.cat(lows)
        del lows
        with torch.autocast("cpu", enabled = False):
            grad_weight = torch.mm(low_all.t(), hidden.to(low_all.dtype))
        del low_all
    if not need_weight_grad:
        grad_weight = torch.empty(0)
    elif grad_weight is None:  # no rows
        grad_weight = torch.zeros(weight.shape, dtype = torch.bfloat16 if bf16_grad else torch.float32)
    return total, grad_hidden, grad_weight


_chunked_ce_forward = torch.library.custom_op(
    "unsloth_zoo::cpu_chunked_ce_forward", _chunked_ce_forward_impl, mutates_args = (),
)


@_chunked_ce_forward.register_fake
def _chunked_ce_forward_fake(hidden, weight, labels, chunk_rows, ignore_index,
                             need_hidden_grad, need_weight_grad, exact, amp, amp_dtype, softcap = 0.0,
                             logit_scale = 1.0, head_grad_scale = 1.0):
    grad_dtype = torch.float32 if exact else hidden.dtype
    return (
        torch.empty((), dtype = torch.float32),
        torch.empty(hidden.shape, dtype = grad_dtype) if need_hidden_grad else torch.empty(0),
        torch.empty(weight.shape, dtype = torch.bfloat16
                    if _bf16_head_grad(weight, hidden, exact, amp and amp_dtype == torch.bfloat16) else torch.float32)
        if need_weight_grad else torch.empty(0),
    )


# torch 2.8+: whether this backward pass keeps the graph (retain_graph); older torch scales out of place.
_KEEP_GRAPH = getattr(torch._C._autograd, "_get_current_graph_task_keep_graph", None)
_TOP_SAVED_HOOKS = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)


def _owned_ptr(buffer):
    """The forward's head-gradient address, or None under compile / a saved-tensor hook (which may hand back a
    shared or substituted buffer that must not be scaled in place)."""
    if torch.compiler.is_compiling():
        return None
    try:
        if _TOP_SAVED_HOOKS is not None and _TOP_SAVED_HOOKS(True) is not None:
            return None
        return buffer.data_ptr()
    except (RuntimeError, TypeError):  # fake / functional tensors have no storage
        return None


def _scale_in_place_ok(owned, buffer):
    """In place only in an eager backward that frees the graph (a retained graph runs backward again on the same
    buffer), without create_graph, on the exact buffer forward made."""
    if owned is None or _KEEP_GRAPH is None or torch.compiler.is_compiling() or torch.is_grad_enabled():
        return False
    if os.environ.get("UNSLOTH_CPU_HEAD_GRAD_REUSE", "1") == "0":
        return False
    if type(buffer) is not torch.Tensor or buffer.requires_grad or not buffer.is_contiguous():
        return False
    try:
        if buffer.data_ptr() != owned or _KEEP_GRAPH():
            return False
    except RuntimeError:  # not inside a backward pass
        return False
    return True


_GRAPH_TASK_ID = getattr(torch._C, "_current_graph_task_id", None)
_WILL_EXECUTE = getattr(torch._C, "_will_engine_execute_node", None)


def _will_execute(node):
    try:
        return node is not None and bool(_WILL_EXECUTE(node))
    except (RuntimeError, TypeError):
        return False


class _TiedHeadGradLink:
    """Moves the chunked CE's head gradient to the tied embedding's backward in the same pass. The CE then returns
    no weight gradient and the embedding returns the head gradient with its own rows added, so whatever else reaches
    the shared weight (a second forward, a regulariser) still accumulates through autograd as usual."""

    __slots__ = ("weight", "node", "grad", "task")

    def __init__(self, weight):
        self.weight, self.node, self.grad, self.task = weight, None, None, None

    def offer(self, grad):
        self.grad, self.task = grad, _GRAPH_TASK_ID()

    def claim(self):
        grad, self.grad = self.grad, None  # never keep a reference: autograd adopts the buffer only if it is the last
        if grad is None or self.task != _GRAPH_TASK_ID():
            return None
        return grad


def _summed_rows(grad, inverse, count):
    """The gradient rows of `count` distinct tokens. torch adds in the gradient's own dtype, and a bfloat16 sum stops
    growing after some hundred equal terms."""
    wide = grad.float() if grad.dtype in (torch.bfloat16, torch.float16) else grad
    return torch.ops.aten.embedding_dense_backward(wide, inverse, count, -1, False)


def _embedding_gradient(grad, input_ids, num_weights, padding_idx):
    if grad.dtype not in (torch.bfloat16, torch.float16):
        return torch.ops.aten.embedding_dense_backward(grad, input_ids, num_weights, padding_idx, False)
    ids = input_ids.reshape(-1)
    grad = grad.reshape(ids.numel(), grad.shape[-1])
    if padding_idx >= 0:
        keep = ids != padding_idx
        ids, grad = ids[keep], grad[keep]
    rows, inverse = torch.unique(ids, return_inverse = True)
    out = grad.new_zeros((num_weights, grad.shape[1]))
    out[rows] = _summed_rows(grad, inverse, rows.numel()).to(out.dtype)
    return out


class _Float32SummedEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_ids, weight, padding_idx):
        ctx.save_for_backward(input_ids)
        ctx.num_weights, ctx.padding_idx = weight.shape[0], padding_idx
        return torch.embedding(weight, input_ids)

    @staticmethod
    def backward(ctx, grad_output):
        input_ids, = ctx.saved_tensors
        return None, _embedding_gradient(grad_output, input_ids, ctx.num_weights, ctx.padding_idx), None


def _replace(name, patch):
    """Puts `patch` in place of torch.<name>, which F.<name> calls. F.<name> itself stays torch's own function: torchao's
    tensors look it up, and TorchScript compiles it."""
    patch._unsloth_float32_sum = True
    torch.jit._builtins._register_builtin(patch, f"aten::{name}")
    setattr(torch, name, patch)


def sum_embedding_gradients_in_float32():
    """Patches torch.embedding, which scaled embeddings (Gemma) and direct callers of F.embedding go through as well.
    Idempotent."""
    original = torch.embedding
    if hasattr(original, "_unsloth_float32_sum"):
        return

    @functools.wraps(original)
    def embedding(weight, indices, padding_idx = -1, scale_grad_by_freq = False, sparse = False):
        # Exact types: a DTensor or a fake tensor keeps torch's own backward.
        if type(weight) not in (torch.nn.Parameter, torch.Tensor) or weight.device.type != "cpu" \
                or weight.dtype not in (torch.bfloat16, torch.float16) or not weight.requires_grad \
                or not torch.is_grad_enabled() or scale_grad_by_freq or sparse or torch.compiler.is_compiling() \
                or torch.jit.is_tracing() or torch._C._are_functorch_transforms_active():
            return original(weight, indices, padding_idx, scale_grad_by_freq, sparse)
        return _Float32SummedEmbedding.apply(indices, weight, padding_idx)

    _replace("embedding", embedding)


class _Float32SummedLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, shape, weight, bias, eps):
        output, mean, rstd = torch.native_layer_norm(input, shape, weight, bias, eps)
        ctx.save_for_backward(input, weight, bias, mean, rstd)
        ctx.shape, ctx.eps = shape, eps
        return output

    @staticmethod
    def backward(ctx, grad):
        input, weight, bias, mean, rstd = ctx.saved_tensors
        need_input, _, *need = ctx.needs_input_grad[:4]
        backward = torch.ops.aten.native_layer_norm_backward
        input_grad = backward(grad, input, ctx.shape, mean, rstd, weight, bias, [need_input, False, False])[0]
        # Weight and bias in float32, a few MB of rows at a time.
        rows, params = max(1, 2**21 // math.prod(ctx.shape)), [None if p is None else p.float() for p in (weight, bias)]
        sums = [0, 0]
        for g, x in zip(*(t.reshape(-1, *ctx.shape).split(rows) for t in (grad, input))):
            x = x.float()
            _, mean, rstd = torch.native_layer_norm(x, ctx.shape, None, None, ctx.eps)  # the saved ones are rounded
            parts = backward(g.float(), x, ctx.shape, mean, rstd, *params, [False, *need])[1:]
            sums = [total + part if needed else None for total, part, needed in zip(sums, parts, need)]
        return input_grad, None, *(None if s is None else s.to(p.dtype) for s, p in zip(sums, (weight, bias))), None


def sum_layer_norm_gradients_in_float32():
    """Patches torch.layer_norm. torch's CPU kernel adds up the weight and bias gradients in the input's own dtype, one sum
    per thread, and a bfloat16 sum stops growing after some hundred similar rows. Idempotent."""
    original = torch.layer_norm
    if hasattr(original, "_unsloth_float32_sum"):
        return

    @functools.wraps(original)
    def layer_norm(input, normalized_shape, weight = None, bias = None, eps = 1e-5, cudnn_enable = True):
        params = [p for p in (weight, bias) if p is not None]
        # Exact types, checked first: a DTensor, a fake tensor or an FX proxy keeps torch's own function.
        if type(input) is not torch.Tensor or any(type(p) not in (torch.nn.Parameter, torch.Tensor) for p in params) \
                or input.device.type != "cpu" or input.dtype not in (torch.bfloat16, torch.float16) \
                or not any(p.requires_grad for p in params) or not torch.is_grad_enabled() \
                or torch.compiler.is_compiling() or torch.jit.is_tracing() \
                or torch._C._are_functorch_transforms_active() or not input.numel():
            return original(input, normalized_shape, weight, bias, eps, cudnn_enable)
        return _Float32SummedLayerNorm.apply(input, tuple(normalized_shape), weight, bias, eps)

    _replace("layer_norm", layer_norm)


class _TiedEmbedding(torch.autograd.Function):
    """F.embedding that returns the tied head gradient plus its rows when the chunked CE handed it over."""

    @staticmethod
    def forward(ctx, input_ids, weight, padding_idx, link):
        ctx.save_for_backward(input_ids)
        ctx.num_weights, ctx.padding_idx, ctx.link = weight.shape[0], padding_idx, link
        return F.embedding(input_ids, weight, padding_idx)

    @staticmethod
    def backward(ctx, grad_output):
        input_ids, = ctx.saved_tensors
        padding_idx = -1 if ctx.padding_idx is None else ctx.padding_idx
        head_grad = ctx.link.claim()
        if head_grad is None:
            if not ctx.needs_input_grad[1]:
                return None, None, None, None
            return None, _embedding_gradient(grad_output, input_ids, ctx.num_weights, padding_idx), None, None
        ids = input_ids.reshape(-1)
        grad = grad_output.reshape(ids.numel(), -1)
        if padding_idx >= 0:
            keep = ids != padding_idx
            ids, grad = ids[keep], grad[keep]
        # Each distinct token's row is summed as in the dense gradient (_embedding_gradient) and then added once: bitwise
        # what autograd's head grad + embedding grad gives, without the [V, H] zeros.
        rows, inverse = torch.unique(ids, return_inverse = True)
        summed = _summed_rows(grad, inverse, rows.numel())
        head_grad.index_add_(0, rows, summed.to(head_grad.dtype))
        return None, head_grad, None, None


def _tied_embedding_link(model, head_weight, input_ids, inputs_embeds):
    """A link when the training forward can fold the tied input embedding's gradient into the head gradient, else
    None: eager only, a plain nn.Embedding sharing the trainable leaf head weight, no hooks beyond transformers'
    enable_input_require_grads (a no-op here: the output already requires grad)."""
    if os.environ.get("UNSLOTH_CPU_HEAD_GRAD_REUSE", "1") == "0" or None in (_GRAPH_TASK_ID, _KEEP_GRAPH, _WILL_EXECUTE):
        return None
    if input_ids is None or inputs_embeds is not None or torch.compiler.is_compiling() or not torch.is_grad_enabled():
        return None
    if head_weight is None or not head_weight.requires_grad or not head_weight.is_leaf or head_weight.is_sparse:
        return None
    # Composite (vision) models need input_ids, e.g. Qwen3.5 M-RoPE positions come from input_ids + image_grid_thw.
    config = getattr(model, "config", None)
    if config is not None and getattr(config, "get_text_config", lambda: config)() is not config:
        return None
    embed =model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if type(embed) is not torch.nn.Embedding or embed.weight is not head_weight or "forward" in vars(embed):
        return None
    if embed.max_norm is not None or embed.scale_grad_by_freq or embed.sparse or input_ids.dtype not in (torch.long, torch.int):
        return None
    if embed._forward_pre_hooks or embed._backward_hooks or getattr(embed, "_backward_pre_hooks", None):
        return None
    if any(getattr(hook, "__name__", "") != "make_inputs_require_grads" for hook in embed._forward_hooks.values()):
        return None
    if torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks:
        return None
    return _TiedHeadGradLink(head_weight)


class _ChunkedLinearCrossEntropy(torch.autograd.Function):
    """Sums CE(hidden @ weight.T, labels) / divisor; grads are formed per chunk in forward, so peak extra memory
    is one (chunk, vocab) fp32 block in both eager and compiled calls."""

    @staticmethod
    def forward(ctx, hidden, weight, labels, divisor, chunk_rows, ignore_index, softcap = 0.0, logit_scale = 1.0,
                head_grad_link = None):
        need_hidden_grad = hidden.requires_grad
        need_weight_grad = weight.requires_grad
        # fp16 cannot hold these gradients before GradScaler multiplies them: keep them fp32 until backward.
        exact = hidden.dtype == torch.float16 or _cpu_fp16_autocast()
        # The surrounding autograd.Function supplies backward; these are precomputed, non-differentiable buffers.
        compute = _chunked_ce_forward if torch.compiler.is_compiling() else _chunked_ce_forward_impl
        amp, amp_dtype = _cpu_autocast_state()
        # bf16 head gradients: divide by the divisor before their bf16 rounding (eager knows it), so backward scales
        # by grad_output alone, which is 1 for a plain backward(): one rounding, as the fp32 path's cast.
        head_grad_scale, ctx.weight_prescaled = 1.0, False
        if need_weight_grad and not torch.compiler.is_compiling() and \
                _bf16_head_grad(weight, hidden, exact, amp and amp_dtype == torch.bfloat16):
            d = float(divisor)
            if math.isfinite(d) and d != 0:
                head_grad_scale, ctx.weight_prescaled = 1.0 / d, True
        total, grad_hidden, grad_weight = compute(
            hidden.detach(), weight.detach(), labels, chunk_rows, ignore_index,
            need_hidden_grad, need_weight_grad, exact, amp, amp_dtype, float(softcap), float(logit_scale),
            head_grad_scale,
        )
        saved = (grad_hidden, grad_weight)
        # num_items_in_batch == 0 (a fully masked accumulation group): a finite 0, as TRL's clamped divisor gives.
        if torch.is_tensor(divisor):
            # Keep tensor counts as tensors: .item() breaks fullgraph tracing.
            loss = total / torch.where(divisor == 0, torch.ones_like(divisor), divisor)
            ctx.divisor = None
            saved = saved + (divisor,)
        else:
            loss = total / (1.0 if divisor == 0 else divisor)
            ctx.divisor = divisor
        ctx.save_for_backward(*saved)
        ctx.owned_weight_grad = _owned_ptr(grad_weight) if need_weight_grad else None
        ctx.head_grad_link = head_grad_link if head_grad_link is not None and head_grad_link.weight is weight else None
        ctx.embed_node = None
        if head_grad_link is not None:
            # The embedding's node lives on this ctx, not on the link the embedding holds (that would be a cycle).
            ctx.embed_node, head_grad_link.node = head_grad_link.node, None
        ctx.has_hidden = need_hidden_grad
        ctx.has_weight = need_weight_grad
        ctx.weight_dtype = weight.dtype
        ctx.hidden_dtype = hidden.dtype
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        grad_hidden, grad_weight = ctx.saved_tensors[:2]
        # All labels ignored: NaN loss like mean CE, zero grad; num_items_in_batch == 0 too.
        if ctx.divisor is None:
            divisor = ctx.saved_tensors[2]
            empty = torch.isnan(divisor) | (divisor == 0)
            scale = torch.where(empty, torch.zeros_like(grad_output),
                                grad_output / torch.where(empty, torch.ones_like(divisor), divisor))
        else:
            empty = math.isnan(ctx.divisor) or ctx.divisor == 0
            scale = torch.zeros_like(grad_output) if empty else grad_output / ctx.divisor
        dh = (grad_hidden * scale.to(grad_hidden.dtype)).to(ctx.hidden_dtype) if ctx.has_hidden else None
        dw = None
        if ctx.has_weight:
            # A bf16 head gradient formed already divided by the divisor: only grad_output is left to apply.
            wscale = grad_output if ctx.weight_prescaled else scale
            # Widen before scaling: scaling the bf16 buffer would round a second time.
            owned = _scale_in_place_ok(ctx.owned_weight_grad, grad_weight)
            if grad_weight.dtype.itemsize < ctx.weight_dtype.itemsize:
                grad_weight = grad_weight.to(ctx.weight_dtype)
            if owned:
                # Scale the op's own [V, H] buffer in place (bitwise equal to the product) and hand it on, so it is
                # adopted as .grad instead of a fresh 622 MB copy; a unit scale (plain backward()) skips the pass.
                if not bool(wscale == 1):
                    grad_weight.mul_(wscale)
                dw = grad_weight.to(ctx.weight_dtype)
                # Hand the gradient to the tied embedding only if its backward runs in this pass (it is reachable and
                # needed); it then returns head + embedding rows as one gradient.
                if ctx.head_grad_link is not None and _will_execute(ctx.embed_node):
                    ctx.head_grad_link.offer(dw)
                    dw = None
            else:
                dw = (grad_weight * wscale).to(ctx.weight_dtype)
        return dh, dw, None, None, None, None, None, None, None


_LOGPROB_OUTPUTS = ("entropy", "log_sum_sq_probs", "mean_logits", "is_top1")


_HEAD_METRICS = {
    "log_sum_sq_probs": lambda z, y: torch.logsumexp(2 * torch.log_softmax(z, dim = -1), dim = -1),
    "mean_logits": lambda z, y: z.mean(-1),
    "is_top1": lambda z, y: z.argmax(-1) == y,
}


def _logprob_piece(hidden, weight, bias, targets, inv_t, softcap, logit_scale, want_entropy, metrics = None):
    logits = (hidden @ weight.t()).float()
    if bias is not None:
        logits = logits + bias.float()
    logits = logits * logit_scale
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    logits = logits * inv_t
    if metrics is not None and not metrics["done"]:
        # Checkpoint recompute re-enters here; record only on the first call.
        with torch.no_grad():
            z = logits.detach()
            for name, values in metrics["parts"].items():
                values.append(_HEAD_METRICS[name](z, targets))
        metrics["done"] = True
    y = targets.unsqueeze(-1)
    target = logits.gather(-1, y).squeeze(-1)
    # Softplus form: keeps 1 - p_t past a ~16.6 lead (softmax collapse).
    log_others = torch.logsumexp(logits.scatter(-1, y, float("-inf")), dim = -1)
    log_probs = -F.softplus(log_others - target)
    log_z = target - log_probs
    if not want_entropy:
        return log_probs, log_z
    # A -inf logit has p = 0: clamped to the lowest finite value, p * z and its gradient are 0, not NaN.
    log_z = torch.where(target == float("-inf"), log_others, log_z)
    clamped = logits.clamp_min(torch.finfo(logits.dtype).min)
    entropy = log_z - (torch.softmax(logits, dim = -1) * clamped).sum(-1)
    return log_probs, entropy


def _transformed_logits(hidden, weight, bias, inv_t, softcap, logit_scale):
    """fp32 (hidden @ W.T + bias) * scale, soft-capped, / temperature, and d(final)/d(raw) (a scalar without a cap)."""
    logits = (hidden @ weight.t()).float()
    if bias is not None:
        logits = logits + bias.float()
    logits = logits * logit_scale
    slope = logit_scale * inv_t
    if softcap is not None:
        capped = torch.tanh(logits / softcap)
        slope = (1 - capped * capped) * slope
        logits = capped * softcap
    return logits * inv_t, slope


def _transformed_logits_into(hidden, weight, bias, inv_t, softcap, logit_scale, out, low = None,
                             need_slope = True, slope_out = None):
    """In-place _transformed_logits into `out`, bitwise equal to it; a softcap slope goes into `slope_out` if given."""
    m = hidden.shape[0]
    z = out[:m]
    if low is not None:
        torch.mm(hidden, weight.t(), out = low[:m])
        z.copy_(low[:m])
    else:
        torch.mm(hidden, weight.t(), out = z)
    if bias is not None:
        z.add_(bias)
    if logit_scale != 1.0:
        z.mul_(logit_scale)
    slope = logit_scale * inv_t
    if softcap is not None:
        capped = z.div_(softcap).tanh_()
        if need_slope and slope_out is None:
            slope = (1 - capped * capped) * slope
        elif need_slope:
            slope = torch.mul(capped, capped, out = slope_out[:m]).neg_().add_(1).mul_(slope)
        z.mul_(softcap)
    if inv_t != 1.0:
        z.mul_(inv_t)
    return z, slope


def _chunk_buffers(hidden, weight, rows):
    vocab = weight.shape[0]
    device = hidden.device
    low = torch.empty(rows, vocab, dtype = hidden.dtype, device = device) if hidden.dtype != torch.float32 else None
    return torch.empty(rows, vocab, dtype = torch.float32, device = device), low


_FP32_HEAD_BLOCK_ELEMENTS = 16 * 1024 * 1024


def _low_head_mm(low, weight, out):
    """out = low @ weight as the bf16 GEMM does, via fp32 GEMMs over vocab blocks: emulated bf16 GEMMs are very slow."""
    vocab, hdim = weight.shape
    block = max(1, _FP32_HEAD_BLOCK_ELEMENTS // max(1, hdim))
    acc = None
    with torch.autocast("cpu", enabled = False):  # autocast would cast the fp32 GEMMs back to bf16
        for v in range(0, vocab, block):
            part = low[:, v:v + block].to(torch.bfloat16).float()
            head = weight[v:v + block].to(torch.bfloat16).float()
            acc = torch.mm(part, head) if acc is None else acc.addmm_(part, head)
            del part, head
    return out.copy_(acc.bfloat16()) if acc is not None else out.zero_()


class _ChunkedLogProbs(torch.autograd.Function):
    """One vocabulary pass per row chunk; d(log_prob)/d(hidden) is per row, so backward only rescales."""

    @staticmethod
    def forward(ctx, hidden, weight, bias, targets, inv_t, softcap, logit_scale, rows, outputs, need_grad):
        ctx.set_materialize_grads(False)
        n = hidden.shape[0]
        exact = hidden.dtype == torch.float16  # fp16 gradients overflow before GradScaler: keep them fp32
        grad_lp = torch.empty(hidden.shape, dtype = torch.float32 if exact else hidden.dtype) if need_grad else None
        new = lambda name, dtype = torch.float32: torch.empty(n, dtype = dtype) if name in outputs else None  # noqa: E731
        log_probs, sq, mean = new("log_probs"), new("log_sum_sq_probs"), new("mean_logits")
        entropy = new("entropy") if "entropy" in outputs else new("detached_entropy")
        top1 = new("is_top1", torch.bool)
        rowdot = lambda x, y: torch.einsum("ij,ij->i", x, y)  # noqa: E731
        # Reused buffers: per-chunk [rows, V] allocations cost page faults.
        z_buffer, low = _chunk_buffers(hidden, weight, min(rows, n))
        p_buffer = torch.empty_like(z_buffer) if entropy is not None else None
        slope_buffer = torch.empty_like(z_buffer) if need_grad and softcap is not None else None
        bias32 = bias.float() if bias is not None else None
        # Under compile keep one bf16 GEMM: the capability probe reads /proc/cpuinfo, which Dynamo cannot trace.
        native = (low is None or low.dtype != torch.bfloat16 or exact or not need_grad or hidden.device.type != "cpu"
                  or torch.compiler.is_compiling() or _native_bf16_gemm())
        for start in range(0, n, rows):
            end = min(start + rows, n)
            y = targets[start:end].unsqueeze(-1)
            z, slope = _transformed_logits_into(hidden[start:end], weight, bias32, inv_t, softcap, logit_scale,
                                                z_buffer, low, need_slope = need_grad, slope_out = slope_buffer)
            if mean is not None:
                mean[start:end] = z.mean(-1)
            if top1 is not None:
                top1[start:end] = z.argmax(-1) == targets[start:end]
            p, log_p, target = _softmax_without_collapse(z, y, keep_logits = entropy is not None,
                                                         out = p_buffer[:end - start] if p_buffer is not None else None)
            log_probs[start:end] = log_p.squeeze(-1)
            p_target = torch.exp(log_p).squeeze(-1)  # p's target column is zero
            if entropy is not None:
                # H = log(total) - sum p * z, the target term apart; clamped -inf logits (p = 0) add 0, not NaN.
                z.clamp_min_(torch.finfo(z.dtype).min)
                ent = (target - log_p).squeeze(-1) - rowdot(p, z) - p_target * target.squeeze(-1)
                masked = torch.isneginf(target.squeeze(-1))
                if torch.compiler.is_compiling():  # no data-dependent branch (fullgraph)
                    ent = torch.where(masked, torch.logsumexp(z, -1) - rowdot(p, z), ent)
                elif bool(masked.any()):
                    ent[masked] = torch.logsumexp(z[masked], -1) - rowdot(p[masked], z[masked])
                entropy[start:end] = ent
            if sq is not None:
                sq[start:end] = torch.log(rowdot(p, p) + p_target * p_target)
            if need_grad:
                p.neg_().scatter_(-1, y, -torch.expm1(log_p))
                if not (isinstance(slope, float) and slope == 1.0):
                    p.mul_(slope)
                if exact:
                    with torch.autocast("cpu", enabled = False):
                        grad_lp[start:end] = p @ weight.float()
                elif grad_lp.device != p.device:
                    grad_lp[start:end] = p.to(weight.dtype) @ weight
                elif low is not None:
                    low[:end - start].copy_(p)
                    if native:
                        torch.mm(low[:end - start], weight, out = grad_lp[start:end])
                    else:
                        _low_head_mm(low[:end - start], weight, grad_lp[start:end])
                else:
                    torch.mm(p, weight, out = grad_lp[start:end])
        ctx.save_for_backward(hidden, weight, bias, targets, grad_lp)
        ctx.args = (inv_t, softcap, logit_scale, rows)
        result = (log_probs, entropy, sq, mean, top1)
        # "detached_entropy": a static flag, so compile (which traces backward with every grad) skips its data-dependent branch.
        ctx.entropy_grad = "detached_entropy" not in outputs
        no_grad = [] if ctx.entropy_grad else [entropy]
        ctx.mark_non_differentiable(*[x for x in no_grad + list(result[2:]) if x is not None])
        return result

    @staticmethod
    def backward(ctx, d_log_probs, d_entropy, *unused):
        hidden, weight, bias, targets, grad_lp = ctx.saved_tensors
        if grad_lp is None or (d_log_probs is None and d_entropy is None):
            return (None,) * 10
        dh = torch.zeros(hidden.shape, dtype = grad_lp.dtype)
        if d_log_probs is not None:
            dh += grad_lp * d_log_probs.to(grad_lp.dtype).unsqueeze(-1)
        if d_entropy is not None and ctx.entropy_grad and bool(torch.any(d_entropy != 0)):
            # Entropy is only a metric in TRL SFT: recompute dH/dz = -p (z - E_p[z]) when it gets a gradient.
            inv_t, softcap, logit_scale, rows = ctx.args
            for start in range(0, hidden.shape[0], rows):
                end = min(start + rows, hidden.shape[0])
                z, slope = _transformed_logits(hidden[start:end], weight, bias, inv_t, softcap, logit_scale)
                p = torch.softmax(z, dim = -1)
                z.clamp_min_(torch.finfo(z.dtype).min)
                g = -p * (z - (p * z).sum(-1, keepdim = True)) * slope
                g = g * d_entropy[start:end].float().unsqueeze(-1)
                dh[start:end] += (g @ weight.float()).to(dh.dtype)
        return (dh.to(hidden.dtype),) + (None,) * 9


def _checkpointed_log_probs(hidden, weight, bias, targets, inv_t, softcap, logit_scale, rows, outputs):
    """Trainable LM head / bias: row chunks under activation checkpointing, so autograd forms every gradient."""
    from unsloth_zoo.gradient_checkpointing import _torch_checkpoint
    checkpoint = _torch_checkpoint()
    want_entropy = "entropy" in outputs
    grad = torch.is_grad_enabled() and (hidden.requires_grad or weight.requires_grad)
    names = [name for name in _HEAD_METRICS if name in outputs]
    one_pass = bool(names) and os.environ.get("UNSLOTH_CPU_HEAD_ONE_PASS", "1") != "0"
    parts = {name: [] for name in names}
    log_probs, entropy = [], []
    for start in range(0, hidden.shape[0], rows):
        sink = {"parts": parts, "done": False} if one_pass else None
        args = (hidden[start:start + rows], weight, bias, targets[start:start + rows], inv_t,
                softcap, logit_scale, want_entropy, sink)
        lp, ent = checkpoint(_logprob_piece, *args, use_reentrant = False) if grad else _logprob_piece(*args)
        log_probs.append(lp)
        entropy.append(ent)
    log_probs = torch.cat(log_probs)
    entropy = torch.cat(entropy) if want_entropy else None
    extras = {name: torch.cat(values) for name, values in parts.items()} if one_pass else {}
    metrics = {name: _HEAD_METRICS[name] for name in names} if not one_pass else {}
    if metrics:
        # Metrics only (TRL marks them non-differentiable): one more pass without autograd.
        with torch.no_grad():
            parts = {name: [] for name in metrics}
            for start in range(0, hidden.shape[0], rows):
                z, _ = _transformed_logits(hidden[start:start + rows], weight, bias, inv_t, softcap, logit_scale)
                for name, metric in metrics.items():
                    parts[name].append(metric(z, targets[start:start + rows]))
            extras = {name: torch.cat(values) for name, values in parts.items()}
    return log_probs, entropy, extras.get("log_sum_sq_probs"), extras.get("mean_logits"), extras.get("is_top1")


_SFT_SCORING_MIN_ROWS = 512


def sft_scoring_rows(vocab):
    """Rows per chunk for legacy TRL SFT metrics; floored at 512, since the 64 MB default (~110 rows at 152K vocab) ran slower than TRL's dense scoring."""
    env = os.environ.get("UNSLOTH_CPU_CE_CHUNK_ELEMENTS")
    if env is not None:
        return max(1, int(env) // max(1, vocab))
    return max(_SFT_SCORING_MIN_ROWS, 16 * 1024 * 1024 // max(1, vocab))


# Frozen-head chunks stay large: each chunk re-streams the whole [V, H] head, and small GEMMs run far below peak.
_SCORE_MIN_ROWS = 256
_SCORE_CHUNK_ELEMENTS = 64 * 1024 * 1024


def _scored_log_probs(hidden, weight, bias, targets, inv_t, softcap, logit_scale, rows, outputs):
    """No-grad log p(targets) (+ mean logits / top-1) in reused row chunks, for reference / old-policy scoring."""
    n = hidden.shape[0]
    rows = min(rows, n)
    z_buffer, low = _chunk_buffers(hidden, weight, rows)
    log_probs = torch.empty(n, dtype = torch.float32)
    mean = torch.empty(n, dtype = torch.float32) if "mean_logits" in outputs else None
    top1 = torch.empty(n, dtype = torch.bool) if "is_top1" in outputs else None
    bias = bias.float() if bias is not None else None
    for start in range(0, n, rows):
        end = min(start + rows, n)
        z, _ = _transformed_logits_into(hidden[start:end], weight, bias, inv_t, softcap, logit_scale, z_buffer, low,
                                        need_slope = False)
        if mean is not None:
            mean[start:end] = z.mean(-1)
        if top1 is not None:
            top1[start:end] = z.argmax(-1) == targets[start:end]
        # log p_t = -softplus(logsumexp(others) - z_t), not z_t - logsumexp(all): that rounds a p_t near 1 to
        # log p_t = 0 (softmax collapse), as _softmax_without_collapse avoids on the gradient path.
        y = targets[start:end].unsqueeze(-1)
        target = z.gather(-1, y).squeeze(-1)
        top, arg = z.scatter_(-1, y, float("-inf")).max(-1)
        torch._log_softmax(z, -1, False, out = z)
        others = top - z.gather(-1, arg.unsqueeze(-1)).squeeze(-1)
        others = torch.where(torch.isneginf(top), top, others)
        log_probs[start:end] = -F.softplus(others - target)
    return log_probs, None, None, mean, top1


def cpu_chunked_log_probs(hidden, weight, bias, targets, temperature, chunk_size,
                          final_logit_softcapping = None, logit_scale = 1.0, outputs = _LOGPROB_OUTPUTS, rows = None):
    """Torch twin of TRL 1.x's Triton fused-LM-head `ChunkedLogProbFunction`, in row chunks (no [N, V] logits)."""
    if torch.is_autocast_enabled(hidden.device.type):
        dtype = torch.get_autocast_dtype(hidden.device.type)
        hidden, weight = hidden.to(dtype), weight.to(dtype)
        bias = bias.to(dtype) if bias is not None else None
    elif weight.dtype != hidden.dtype or (bias is not None and bias.dtype != hidden.dtype):
        # Autocast off (fp32 trainable lm_head, bf16=False eval): compute in hidden's dtype, as TRL's kernel does.
        # `.to` is differentiable, so a trainable head still gets its gradient in its own dtype.
        weight = weight.to(hidden.dtype)
        bias = bias.to(hidden.dtype) if bias is not None else None
    if hidden.shape[0] == 0:
        logits = hidden @ weight.t() if bias is None else hidden @ weight.t() + bias
        empty = logits.float().sum(-1) * 0  # every head parameter gets a zero grad, as with labelled rows
        pick = lambda name, value: value if name in outputs or (name == "entropy" and "detached_entropy" in outputs) else None  # noqa: E731
        return (empty, pick("entropy", empty), pick("log_sum_sq_probs", empty.detach()),
                pick("mean_logits", empty.detach()), pick("is_top1", empty.detach().bool()))
    inv_t = 1.0 / temperature
    head_grad = torch.is_grad_enabled() and (weight.requires_grad or (bias is not None and bias.requires_grad))
    if not rows:
        vocab = max(1, weight.shape[0])
        rows = max(1, int(os.environ.get("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", 16 * 1024 * 1024)) // vocab)
        if not head_grad and "UNSLOTH_CPU_CE_CHUNK_ELEMENTS" not in os.environ:
            rows = max(rows, _SCORE_MIN_ROWS, _SCORE_CHUNK_ELEMENTS // vocab)
    if head_grad and "detached_entropy" in outputs:
        outputs = tuple("entropy" if name == "detached_entropy" else name for name in outputs)
    if head_grad:
        result = _checkpointed_log_probs(hidden, weight, bias, targets, inv_t, final_logit_softcapping,
                                         logit_scale, rows, outputs)
    elif not (torch.is_grad_enabled() and hidden.requires_grad) and not ({"entropy", "detached_entropy", "log_sum_sq_probs"} & set(outputs)):
        with torch.autocast(hidden.device.type, enabled = False):
            result = _scored_log_probs(hidden.detach(), weight.detach(), bias.detach() if bias is not None else None,
                                       targets, inv_t, final_logit_softcapping, logit_scale, rows, outputs)
    else:
        with torch.autocast(hidden.device.type, enabled = False):
            result = _ChunkedLogProbs.apply(
                hidden, weight.detach(), bias.detach() if bias is not None else None, targets, inv_t,
                final_logit_softcapping, logit_scale, rows, ("log_probs", *outputs),
                torch.is_grad_enabled() and hidden.requires_grad,
            )
    names = ("log_probs", "entropy", "log_sum_sq_probs", "mean_logits", "is_top1")
    outputs = set(outputs) | ({"entropy"} if "detached_entropy" in outputs else set())
    return tuple(value if name == "log_probs" or name in outputs else None for name, value in zip(names, result))


_TRL_LOGPROB_ARGS = ("hidden", "weight", "bias", "targets", "temperature", "chunk_size",
                     "final_logit_softcapping", "logit_scale", "outputs")
# Appended args -> extra outputs (TRL 1.17); vocab_size adds none.
_TRL_LOGPROB_EXTRA_ARGS = {"support_ids": 0, "score_ids": 1, "vocab_size": 0}


def _trl_logprob_contract(kernel):
    """(argument names after ctx, output count, known)."""
    try:
        names = tuple(inspect.signature(kernel.forward).parameters)[1:]
    except (AttributeError, TypeError, ValueError):
        return _TRL_LOGPROB_ARGS, 5, True  # No kernel (Triton missing) or no readable forward: the 1.x contract.
    head, extra = names[:len(_TRL_LOGPROB_ARGS)], names[len(_TRL_LOGPROB_ARGS):]
    known = head == _TRL_LOGPROB_ARGS and all(name in _TRL_LOGPROB_EXTRA_ARGS for name in extra)
    return names, 5 + sum(_TRL_LOGPROB_EXTRA_ARGS.get(name, 0) for name in extra), known


def _score_labelled_rows_only(trl_utils):
    """TRL >= 1.18 scores only labelled rows on Triton devices and every row elsewhere (fixed tile shapes for Neuron);
    CPU / MPS have no tile shapes, so score only labelled rows there too. Only trainer-side copies of `_use_triton`
    (fused head, DistillationTrainer's divergence loss) are wrapped: TRL's kernels keep their Triton-or-torch choice."""
    original = getattr(trl_utils, "_use_triton", None)
    while getattr(original, "_unsloth_cpu_compact", False):
        original = original.__wrapped__
    if original is None or os.environ.get("UNSLOTH_CPU_COMPACT_HEAD_ROWS", "1") == "0":
        return

    @functools.wraps(original)
    def _use_triton(device):
        return getattr(device, "type", None) in ("cpu", "mps") or original(device)

    _use_triton._unsloth_cpu_compact = True
    modules = [trl_utils]
    try:
        modules.append(importlib.import_module("trl.trainer.distillation_trainer"))  # binds its own copy on import
    except Exception:
        pass
    modules += [module for name, module in list(sys.modules.items())
                if module is not None and name.startswith(("trl.trainer.", "trl.experimental."))]
    for module in modules:
        if getattr(module, "_use_triton", None) is original:
            module._use_triton = _use_triton


def patch_trl_fused_lm_head():
    """TRL 1.x SFTTrainer always computes loss through a fused LM head whose Triton kernel is None without Triton, so
    CPU training and evaluate() fail; keep it on CUDA/XPU, route other devices to cpu_chunked_log_probs. Idempotent.
    Id-set calls or an unknown contract stay on TRL's kernel."""
    try:
        from trl.trainer import utils as trl_utils
    except Exception:
        return False
    if not hasattr(trl_utils, "_ChunkedLogProbFunction"):
        return False  # TRL without the fused head: nothing to route.
    kernel = trl_utils._ChunkedLogProbFunction
    _score_labelled_rows_only(trl_utils)
    if getattr(kernel, "_unsloth_cpu_dispatch", False):
        return True
    names, n_outputs, known = _trl_logprob_contract(kernel)
    # No kernel to read: bind trailing positionals by TRL's known order, so a vocab_size bound is never dropped.
    bind_names = names[1:] if kernel is not None else (_TRL_LOGPROB_ARGS + tuple(_TRL_LOGPROB_EXTRA_ARGS))[1:]
    kernel_only = tuple(name for name in _TRL_LOGPROB_EXTRA_ARGS if name != "vocab_size")

    class _DeviceDispatch:
        _unsloth_cpu_dispatch = True
        _kernel = kernel

        @staticmethod
        def apply(hidden, *args, **kwargs):
            if kernel is not None and (hidden.device.type in ("cuda", "xpu") or not known):
                return kernel.apply(hidden, *args, **kwargs)
            bound = dict(zip(bind_names, args))
            bound.update(kwargs)
            if kernel is not None and any(bound.get(name) is not None for name in kernel_only):
                return kernel.apply(hidden, *args, **kwargs)
            call_args = args[:len(_TRL_LOGPROB_ARGS) - 1]
            call_kwargs = {k: v for k, v in kwargs.items() if k in _TRL_LOGPROB_ARGS}
            vocab_size = bound.get("vocab_size")
            if vocab_size is not None:
                weight, bias = bound["weight"], bound.get("bias")
                bound_args = {"weight": weight[:vocab_size], "bias": bias[:vocab_size] if bias is not None else None}
                call_args = tuple(bound_args.get(name, value) for name, value in zip(bind_names, call_args))
                call_kwargs = {k: bound_args.get(k, v) for k, v in call_kwargs.items()}
            result = cpu_chunked_log_probs(hidden, *call_args, **call_kwargs)
            if isinstance(result, tuple) and len(result) < n_outputs:
                result = result + (None,) * (n_outputs - len(result))
            return result

    trl_utils._ChunkedLogProbFunction = _DeviceDispatch
    return True


_SDPA_THREADS = [1]  # torch.get_num_threads() breaks the graph under torch.compile: compiled layers read this copy


def _gqa_backward_starves(key):
    """torch's CPU attention backward splits by batch x key heads: when those are too few for the threads, repeating K/V is faster."""
    if not (key.requires_grad and torch.is_grad_enabled()):
        return False
    if os.environ.get("UNSLOTH_CPU_SDPA_REPEAT_KV", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if not torch.compiler.is_compiling():
        _SDPA_THREADS[0] = torch.get_num_threads()
    tasks = key.shape[0] * key.shape[1]
    # Measured: repeating loses from three tasks per four threads, and for one task, whose GEMMs are threaded instead.
    return tasks > 1 and 2 * tasks <= _SDPA_THREADS[0]


def patch_cpu_sdpa_gqa():
    """CPU SDPA takes enable_gqa masks (torch >= 2.5) to skip K/V repeats; CUDA rejects them."""
    try:
        from transformers.integrations import sdpa_attention
    except Exception:
        return False
    original = getattr(sdpa_attention, "use_gqa_in_sdpa", None)
    if original is None:
        return False
    _SDPA_THREADS[0] = torch.get_num_threads()
    if getattr(original, "_unsloth_cpu", False):
        return True
    from packaging.version import Version
    torch_version = Version(torch.__version__.split("+")[0])
    if torch_version < Version("2.5.0"):
        return False
    # Before torch 2.9 shared heads take the math kernel: repeating would round differently from the no-grad reference.
    can_repeat = torch_version >= Version("2.9.0")

    @functools.wraps(original)
    def use_gqa_in_sdpa(attention_mask, key, *args, **kwargs):
        if (can_repeat and torch.is_grad_enabled() and isinstance(key, torch.Tensor) and key.requires_grad and key.device.type == "cpu"
                and key.dim() == 4 and os.environ.get("TRANSFORMERS_SDPA_FORCE_GQA", "0") != "1" and _gqa_backward_starves(key)):
            return False
        if original(attention_mask, key, *args, **kwargs):
            return True
        value = args[0] if args else kwargs.get("value", key)
        return (
            isinstance(key, torch.Tensor) and not isinstance(key, torch.fx.Proxy) and key.device.type == "cpu"
            and isinstance(value, torch.Tensor) and key.shape[-1] == value.shape[-1]
        )

    use_gqa_in_sdpa._unsloth_cpu = True
    sdpa_attention.use_gqa_in_sdpa = use_gqa_in_sdpa
    return True


SDPA_FP32_ENGAGED = [0]
SDPA_FP32_AUTOCAST_ENGAGED = [0]


def _sdpa_fp32_under_autocast():
    setting = os.environ.get("UNSLOTH_CPU_SDPA_FP32_AUTOCAST", "1").strip().lower()
    return setting not in ("0", "false", "no", "off")


def _bf16_sdpa_in_fp32_pays():
    """Arm CPUs: torch's bf16 CPU flash attention backward is far slower than the fp32 one. On a Linux aarch64
    Neoverse N2 (Cobalt 100, 4 threads) a Qwen3-0.6B-shaped forward + backward took 142 ms in bf16 against 7.9 ms
    in fp32 at 128 tokens, and 5.4 s against 0.27 s at 1024; bf16 SFT / DPO / full FT steps were 23-36% faster with
    attention in fp32, and a 512-token SFT step 10.6x. On x86 with native bf16 (EPYC 9V45 / 9V74) the bf16 kernel is
    the faster one (161 against 257 ms at 1024 tokens) and fp32 made that SFT step 2-11% slower, so x86 keeps it.
    UNSLOTH_CPU_SDPA_FP32=0 / 1 turns it off / on anywhere."""
    setting = os.environ.get("UNSLOTH_CPU_SDPA_FP32", "").strip().lower()
    if setting in ("0", "false", "no", "off"):
        return False
    if setting in ("1", "true", "yes", "on"):
        return True
    import platform
    return platform.machine().lower() in ("aarch64", "arm64")


def _bf16_to_fp32(value):
    return value.float() if isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16 else value


def _fp32_decode_pays():
    """Linux aarch64: the bf16 flash kernel is also the slow one for cached decode. On a Neoverse N2 (Cobalt 100,
    4 threads) one Qwen3-0.6B decode call (16 query heads, 8 KV heads) took 1.0 ms in bf16 against 0.21 ms with the
    cache upcast to fp32 at 2 x 16 cached tokens, 2.8 against 0.53 ms at 8 x 256 and 8.1 against 2.1 ms at 8 x 1024.
    Not on macOS (an M1 runs bf16 decode faster from 8 x 256 cached tokens: 3.0 against 4.0 ms) or x86 (slower from
    8 x 1024: 17.5 against 25.5 ms on an EPYC 7763). UNSLOTH_CPU_SDPA_FP32_DECODE=0 / 1 turns it off / on anywhere."""
    setting = os.environ.get("UNSLOTH_CPU_SDPA_FP32_DECODE", "").strip().lower()
    if setting in ("0", "false", "no", "off"):
        return False
    if setting in ("1", "true", "yes", "on"):
        return True
    import platform
    return platform.system() == "Linux" and platform.machine().lower() == "aarch64"


def _fp32_attention_call(module, query, key, kwargs):
    """A call that needs a gradient, or one a no-grad reference forward makes the same way: full-sequence
    attention, or non-causal attention (encoder self-attention, cross-attention). Causal self-attention with fewer
    queries than keys (a decode step against a KV cache) takes it on Linux aarch64 (_fp32_decode_pays)."""
    if query.requires_grad and torch.is_grad_enabled():
        return True
    if query.shape[-2] == key.shape[-2]:
        return True
    causal = kwargs.get("is_causal", None)
    if causal is None:
        causal = getattr(module, "is_causal", True)
    return not causal or _fp32_decode_pays()


def patch_cpu_bf16_sdpa_fp32():
    """bf16 attention on CPU computed by the fp32 SDPA kernel: bf16 query / key / value (and a floating mask) are
    upcast exactly, the output is rounded back to bf16 and gradients flow back through the casts in bf16. Taken by
    every call whose query needs a gradient and by the no-grad calls a reference forward makes (full-sequence and
    non-causal attention), so no-grad reference / old-policy forwards of DPO and GRPO see the same attention as the
    policy forward they are compared with. Decode steps against a KV cache take it too on Linux aarch64, where the
    upcast of the cache per call is still faster than the bf16 kernel. float32 calls under bf16 autocast take it too,
    returning bf16 (UNSLOTH_CPU_SDPA_FP32_AUTOCAST=0 turns that off)."""
    if not _bf16_sdpa_in_fp32_pays():
        return False
    try:
        from transformers.integrations import sdpa_attention
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    except Exception:
        return False
    if getattr(original, "_unsloth_cpu_fp32", False):
        return True

    @functools.wraps(original)
    def sdpa_attention_forward(module, query, key, value, attention_mask, *args, **kwargs):
        if not (isinstance(query, torch.Tensor) and isinstance(key, torch.Tensor) and query.device.type == "cpu"):
            return original(module, query, key, value, attention_mask, *args, **kwargs)
        # Under bf16 autocast, RoPE's float32 cos / sin leave q / k in float32, where autocast would use the bf16 kernel.
        autocast_bf16 = (query.dtype == torch.float32 and isinstance(value, torch.Tensor)
                         and value.dtype in (torch.float32, torch.bfloat16) and _sdpa_fp32_under_autocast()
                         and _cpu_autocast_state() == (True, torch.bfloat16))
        if not ((query.dtype == torch.bfloat16 or autocast_bf16) and _fp32_attention_call(module, query, key, kwargs)):
            return original(module, query, key, value, attention_mask, *args, **kwargs)
        if kwargs.get("cache", None) is not None:  # a paged cache would be written with fp32 keys / values
            return original(module, query, key, value, attention_mask, *args, **kwargs)
        if not torch.compiler.is_compiling():
            SDPA_FP32_ENGAGED[0] += 1
            SDPA_FP32_AUTOCAST_ENGAGED[0] += autocast_bf16
        if isinstance(attention_mask, torch.Tensor) and attention_mask.is_floating_point():
            attention_mask = attention_mask.float()
        # Other bf16 tensors (T5's position_bias) join the mask or the scores, so they are upcast too.
        args = tuple(_bf16_to_fp32(arg) for arg in args)
        kwargs = {name: _bf16_to_fp32(arg) for name, arg in kwargs.items()}
        with torch.autocast("cpu", enabled = False):
            output, weights = original(module, query.float(), key.float(), value.float(), attention_mask,
                                       *args, **kwargs)
        return output.to(torch.bfloat16 if autocast_bf16 else query.dtype), weights

    sdpa_attention_forward._unsloth_cpu_fp32 = True
    # The registry's local entry wins over its global one (patch_sdpa_bool_causal_mask writes it too); a patch
    # installed later wraps the module attribute, so it chains to this one.
    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa_attention_forward
    if getattr(sdpa_attention, "sdpa_attention_forward", None) is original:
        sdpa_attention.sdpa_attention_forward = sdpa_attention_forward
    return True


SDPA_CAUSAL_PAD_ENGAGED = [0]
# Key blocks (512) above the diagonal are skipped only under is_causal: from 513 keys there is one to skip.
_CAUSAL_PAD_MIN_KEYS = 513
# Verdict stamped on the mask (one per forward, shared by its layers); stale after an optimizer step or
# invalidate_causal_pad_verdicts(), never keyed on _version / identity.
_CAUSAL_PAD_EPOCH = [0]
_CAUSAL_PAD_STEP_HOOK = []


def invalidate_causal_pad_verdicts(*args, **kwargs):
    """Recheck every stamped mask on its next use (after editing a mask in place)."""
    _CAUSAL_PAD_EPOCH[0] += 1


# Registered as a global step post hook: a pure counter, so Unsloth's Muon distributed_ns may still split.
invalidate_causal_pad_verdicts._unsloth_step_observer = True


def _causal_pad_wanted():
    return os.environ.get("UNSLOTH_CPU_SDPA_CAUSAL_PAD", "1").strip().lower() not in ("0", "false", "no", "off")


# Masks above _MASK_FULL_CHECK_ELEMENTS (batch x q x k) are checked in query-row stripes of ~_MASK_CHECK_ELEMENTS.
_MASK_FULL_CHECK_ELEMENTS = 1 << 26
_MASK_CHECK_ELEMENTS = 1 << 22


def _is_causal_right_pad_mask(mask, q_len, k_len):
    """Right-padded causal mask? is_causal matches on real rows; padded rows differ, so they must carry no loss."""
    # Keep above the length checks: under torch.compile they would guard (and specialize) dynamic lengths.
    if torch.compiler.is_compiling():
        return False
    if not (isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and mask.dim() == 4 and mask.device.type == "cpu"
            and q_len == k_len and k_len >= _CAUSAL_PAD_MIN_KEYS and mask.shape[1] == 1
            and mask.shape[-2] == q_len and mask.shape[-1] == k_len) or isinstance(mask, torch.fx.Proxy):
        return False
    # Inference tensors are always rechecked.
    cache = not mask.is_inference()
    stamp = getattr(mask, "_unsloth_causal_pad", None) if cache else None
    if stamp is not None and stamp[0] == _CAUSAL_PAD_EPOCH[0]:
        return stamp[1]
    valid = mask[:, 0, -1, :]  # last query row sees every non-padding key
    lengths = valid.sum(-1)
    ok = bool((lengths > 0).all()) and torch.equal(valid, torch.arange(k_len) < lengths[:, None])
    if ok and mask.shape[0] * q_len * k_len <= _MASK_FULL_CHECK_ELEMENTS:
        causal = torch.ones(q_len, k_len, dtype = torch.bool).tril_()
        ok = torch.equal(mask[:, 0], causal[None] & valid[:, None, :])
    elif ok:
        positions = torch.arange(k_len, device = mask.device)
        rows = max(1, _MASK_CHECK_ELEMENTS // max(1, k_len * mask.shape[0]))
        for i in range(0, q_len, rows):
            causal = positions[i : i + rows, None] >= positions[None, :]
            if not torch.equal(mask[:, 0, i : i + rows], causal[None] & valid[:, None, :]):
                ok = False
                break
    if cache:
        try:
            mask._unsloth_causal_pad = (_CAUSAL_PAD_EPOCH[0], ok)
        except Exception:
            pass
    return ok


def patch_cpu_sdpa_causal_right_pad():
    """Run right-padded full-sequence CPU attention as is_causal; UNSLOTH_CPU_SDPA_CAUSAL_PAD=0 disables it."""
    if not _causal_pad_wanted():
        return False
    try:
        from transformers.integrations import sdpa_attention
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    except Exception:
        return False
    if getattr(original, "_unsloth_cpu_causal_pad", False):
        return True

    @functools.wraps(original)
    def sdpa_attention_forward(module, query, key, value, attention_mask, *args, **kwargs):
        if (isinstance(query, torch.Tensor) and isinstance(key, torch.Tensor) and query.device.type == "cpu"
                and not args and kwargs.get("is_causal", None) in (None, True) and getattr(module, "is_causal", True)
                and kwargs.get("position_bias", None) is None and not kwargs.get("dropout", 0.0)
                and _is_causal_right_pad_mask(attention_mask, query.shape[-2], key.shape[-2])):
            SDPA_CAUSAL_PAD_ENGAGED[0] += 1
            attention_mask = None  # transformers then passes is_causal = True (q_length > 1, module.is_causal)
        return original(module, query, key, value, attention_mask, *args, **kwargs)

    sdpa_attention_forward._unsloth_cpu_causal_pad = True
    if not _CAUSAL_PAD_STEP_HOOK:
        try:
            from torch.optim.optimizer import register_optimizer_step_post_hook
            _CAUSAL_PAD_STEP_HOOK.append(register_optimizer_step_post_hook(invalidate_causal_pad_verdicts))
        except Exception:
            pass
    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa_attention_forward
    if getattr(sdpa_attention, "sdpa_attention_forward", None) is original:
        sdpa_attention.sdpa_attention_forward = sdpa_attention_forward
    return True


SDPA_PACKED_ENGAGED = [0]


def _packed_wanted():
    return os.environ.get("UNSLOTH_CPU_SDPA_PACKED", "1").strip().lower() not in ("0", "false", "no", "off")


def _packed_causal_segments(mask, q_len, k_len):
    """Per-row document lengths for an exact block-diagonal causal mask with >= 2 blocks in some row, else None."""
    if torch.compiler.is_compiling():
        return None
    if not (isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and mask.dim() == 4 and mask.device.type == "cpu"
            and q_len == k_len and q_len > 1 and mask.shape[1] == 1
            and mask.shape[-2] == q_len and mask.shape[-1] == k_len) or isinstance(mask, torch.fx.Proxy):
        return None
    cache = not mask.is_inference()
    stamp = getattr(mask, "_unsloth_packed_segments", None) if cache else None
    if stamp is not None and stamp[0] == _CAUSAL_PAD_EPOCH[0]:
        return stamp[1]
    segments = []
    positions = torch.arange(q_len)
    causal = None
    whole = mask.shape[0] * q_len * k_len <= _MASK_FULL_CHECK_ELEMENTS
    rows = max(1, _MASK_CHECK_ELEMENTS // k_len)
    for row in mask[:, 0]:
        if whole:
            # Document starts where the first visible key is the position itself; the equality below rejects anything
            # else.
            first = row.to(torch.uint8).argmax(-1)
            starts = first == positions
            if not bool(starts[0]):
                segments = None
                break
            seg = starts.cumsum(0)
            if causal is None:
                causal = torch.ones(q_len, k_len, dtype = torch.bool).tril_()
            if not torch.equal(row, (seg[:, None] == seg[None, :]) & causal):
                segments = None
                break
        else:
            # Proposed starts (preceding key hidden); the stripe loop validates every entry.
            starts = torch.cat((row[0, :1], ~row.diagonal(offset = -1)))
            if not bool(starts[0]):
                segments = None
                break
            seg = starts.cumsum(0)
            for i in range(0, q_len, rows):
                expected = seg[i : i + rows, None] == seg[None, :]
                expected.logical_and_(positions[i : i + rows, None] >= positions[None, :])
                if not torch.equal(row[i : i + rows], expected):
                    segments = None
                    break
            if segments is None:
                break
        bounds = starts.nonzero().squeeze(-1).tolist() + [q_len]
        segments.append([b - a for a, b in zip(bounds[:-1], bounds[1:])])
    if segments is not None and max(len(x) for x in segments) < 2:
        segments = None
    if cache:
        try:
            mask._unsloth_packed_segments = (_CAUSAL_PAD_EPOCH[0], segments)
        except Exception:
            pass
    return segments


# Round attended lengths to this: CPU flash attention is ~3x slower off multiples of 32; new lengths grow the heap.
_PACKED_LENGTH_MULTIPLE = 64


def _packed_spans(lengths, multiple = None):
    """[start, end, n_docs] per call: short docs merge up to multiple (per-doc calls cost more than the masked row)."""
    multiple = multiple or _PACKED_LENGTH_MULTIPLE
    spans, pos = [], 0
    for n in lengths:
        last = spans[-1] if spans else None
        if n < multiple and last is not None and last[1] - last[0] < multiple:
            last[1] += n
            last[2] += 1
        else:
            spans.append([pos, pos + n, 1])
        pos += n
    return spans


def _packed_qkv_views(tensors, ranges):
    # Per-span slices each zero a whole packed row in backward; split disjoint (rounded spans may overlap) ones together.
    if len(ranges) <= 2 or not torch.is_grad_enabled():
        return [tuple(x[:, :, start:stop] for x in tensors) for start, stop in ranges]
    groups = []
    for i, (start, stop) in enumerate(ranges):
        for group in groups:
            if group[-1][2] <= start:
                break
        else:
            group = []
            groups.append(group)
        group.append((i, start, stop))

    views = [None] * len(ranges)
    for group in groups:
        if len(group) == 1:
            i, start, stop = group[0]
            views[i] = tuple(x[:, :, start:stop] for x in tensors)
            continue
        sizes = []
        pos = 0
        for _, start, stop in group:
            sizes.extend((start - pos, stop - start))
            pos = stop
        sizes.append(tensors[0].shape[2] - pos)
        pieces = [x.split(sizes, dim = 2)[1::2] for x in tensors]
        for (i, _, _), qkv in zip(group, zip(*pieces)):
            views[i] = qkv
    return views


def _packed_documents_attention(original, module, query, key, value, mask, plans, kwargs):
    """Per-span attention; a rounded-up one-doc span's extra trailing keys are causally hidden from its real queries."""
    q_len = query.shape[-2]
    multiple = _PACKED_LENGTH_MULTIPLE
    rows = []
    for b, spans in enumerate(plans):
        q, k, v = (x[b:b + 1] for x in (query, key, value))
        ranges = []
        for start, end, docs in spans:
            stop = start + -(-(end - start) // multiple) * multiple
            ranges.append((start, end if docs > 1 and stop > q_len else stop))
        reach = max(stop for _, stop in ranges)
        if reach > q_len:
            q, k, v = (F.pad(x, (0, 0, 0, reach - q_len)) for x in (q, k, v))
        views = _packed_qkv_views((q, k, v), ranges)
        outs = []
        for (start, end, docs), (_, stop), qkv in zip(spans, ranges, views):
            block = None if docs == 1 else mask[b:b + 1, :, start:stop, start:stop]
            out = original(module, *qkv, block, **kwargs)[0]
            outs.append(out[:, :end - start])
        rows.append(torch.cat(outs, dim = 1))
    return rows[0] if len(rows) == 1 else torch.cat(rows, dim = 0)


def patch_cpu_sdpa_packed_documents():
    """Per-document is_causal for packed rows: CPU flash computes every block of a block-diagonal mask, masked or not."""
    if not _packed_wanted():
        return False
    try:
        from transformers.integrations import sdpa_attention
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    except Exception:
        return False
    if getattr(original, "_unsloth_cpu_packed", False):
        return True

    @functools.wraps(original)
    def sdpa_attention_forward(module, query, key, value, attention_mask, *args, **kwargs):
        segments = None
        if (isinstance(query, torch.Tensor) and isinstance(key, torch.Tensor) and isinstance(value, torch.Tensor)
                and query.device.type == "cpu" and not args and kwargs.get("is_causal", None) in (None, True)
                and getattr(module, "is_causal", True) and kwargs.get("position_bias", None) is None
                and kwargs.get("cache", None) is None and not kwargs.get("dropout", 0.0)
                and query.shape[0] == key.shape[0] == value.shape[0]):
            segments = _packed_causal_segments(attention_mask, query.shape[-2], key.shape[-2])
        plans = None
        if segments is not None and len(segments) == query.shape[0]:  # a broadcast mask row would drop batch rows
            plans = [_packed_spans(lengths) for lengths in segments]
            if all(len(spans) == 1 for spans in plans):
                plans = None
        if plans is None:
            return original(module, query, key, value, attention_mask, *args, **kwargs)
        SDPA_PACKED_ENGAGED[0] += 1
        return _packed_documents_attention(original, module, query, key, value, attention_mask, plans, kwargs), None

    sdpa_attention_forward._unsloth_cpu_packed = True
    if not _CAUSAL_PAD_STEP_HOOK:
        try:
            from torch.optim.optimizer import register_optimizer_step_post_hook
            _CAUSAL_PAD_STEP_HOOK.append(register_optimizer_step_post_hook(invalidate_causal_pad_verdicts))
        except Exception:
            pass
    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa_attention_forward
    if getattr(sdpa_attention, "sdpa_attention_forward", None) is original:
        sdpa_attention.sdpa_attention_forward = sdpa_attention_forward
    return True


COMPILED_CAUSAL_PAD_ENGAGED = [0]


def _right_padded_rows(mask):
    """[batch, length] mask keeps a non-empty prefix of every row."""
    if not (isinstance(mask, torch.Tensor) and mask.dim() == 2 and mask.device.type == "cpu"
            and mask.shape[-1] >= _CAUSAL_PAD_MIN_KEYS) or mask.is_floating_point():
        return False
    valid = mask.bool()
    lengths = valid.sum(-1)
    return bool((lengths > 0).all()) and torch.equal(valid, torch.arange(mask.shape[-1]) < lengths[:, None])


def _full_causal_sdpa(config):
    if config is None or getattr(config, "_attn_implementation", None) != "sdpa" or not getattr(config, "is_causal", True):
        return False
    layer_types = getattr(config, "layer_types", None)
    if layer_types is not None:
        return all(kind == "full_attention" for kind in layer_types)
    return not (getattr(config, "sliding_window", None) and getattr(config, "use_sliding_window", True))


def drop_right_pad_mask_before_compiled_layers(decoder):
    """Compiled layers skip the per-call right-pad check (it would guard dynamic lengths), so the eager decoder drops
    a right-padded training mask once per forward: is_causal, padded rows carry no loss. UNSLOTH_CPU_SDPA_CAUSAL_PAD=0 disables."""
    if not _causal_pad_wanted() or not isinstance(decoder, torch.nn.Module) or \
            getattr(decoder, "_unsloth_compiled_causal_pad", None) is not None:
        return False
    # A bidirectional layer would attend padding keys once the mask is gone.
    if any(getattr(module, "is_causal", True) is False for module in decoder.modules()):
        return False
    config = getattr(decoder, "config", None)

    def hook(module, args, kwargs):
        if args or not module.training or not torch.is_grad_enabled() or torch.compiler.is_compiling():
            return None
        mask = kwargs.get("attention_mask", None)
        if mask is None or isinstance(mask, dict) or kwargs.get("use_cache") or \
                any(kwargs.get(name, None) is not None for name in ("past_key_values", "cache_position", "token_type_ids")):
            return None
        if not _full_causal_sdpa(config) or not _right_padded_rows(mask):
            return None
        position_ids = kwargs.get("position_ids", None)
        if position_ids is not None and not torch.equal(
                position_ids, torch.arange(mask.shape[-1], device = position_ids.device).expand_as(position_ids)):
            return None
        COMPILED_CAUSAL_PAD_ENGAGED[0] += 1
        kwargs["attention_mask"] = None
        return args, kwargs

    decoder._unsloth_compiled_causal_pad = decoder.register_forward_pre_hook(hook, with_kwargs = True)
    return True


# torch's CPU 2-norm of one float32 tensor sums every square into float32 partials: on a 151936 x 1024 embedding
# gradient it is 2% off the float64 norm (6e-5 at 3072 x 1024) and runs at ~10 GB/s. One float32 norm per row (a
# row is at most a few thousand elements) combined in float64 is accurate to 1e-9 and reads the gradient faster.
_ROWWISE_NORM_MIN_NUMEL = 1 << 20


def _rowwise_eligible(grad):
    return (
        isinstance(grad, torch.Tensor) and grad.device.type == "cpu" and grad.dtype == torch.float32
        and grad.layout == torch.strided and grad.dim() >= 2 and grad.numel() >= _ROWWISE_NORM_MIN_NUMEL
        and type(grad) is torch.Tensor
    )


def patch_cpu_grad_total_norm():
    """clip_grad_norm_ (Trainer's max_grad_norm, via accelerate) computes the total 2-norm with one torch norm per
    gradient. For large float32 CPU gradients that norm is inexact (2% on Qwen3-0.6B's embedding) and slow (22% of a
    full finetuning step). Those gradients get row-wise float32 norms combined in float64; every other tensor, device,
    dtype and norm type keeps torch's own norm; the result keeps torch's dtype and non-finite check."""
    try:
        from torch.nn.utils import clip_grad
    except Exception:
        return False
    original = getattr(clip_grad, "_get_total_norm", None)
    if original is None:
        return False
    if getattr(original, "_unsloth_cpu", False):
        _patch_public_total_norm(original._unsloth_original, original)
        return True

    @functools.wraps(original)
    def _get_total_norm(tensors, norm_type = 2.0, error_if_nonfinite = False, foreach = None, *args, **kwargs):
        if args or kwargs:
            return original(tensors, norm_type, error_if_nonfinite, foreach, *args, **kwargs)
        if isinstance(tensors, torch.Tensor):
            tensors = [tensors]
        tensors = list(tensors)
        try:
            two = float(norm_type) == 2.0
        except (TypeError, ValueError):
            two = False
        if not two or foreach or not any(_rowwise_eligible(t) for t in tensors) or \
                any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.is_complex() for t in tensors):
            return original(tensors, norm_type, error_if_nonfinite, foreach)
        with torch.no_grad():
            return _rowwise_total_norm(tensors, norm_type, error_if_nonfinite)

    _get_total_norm._unsloth_cpu = True
    _get_total_norm._unsloth_original = original
    clip_grad._get_total_norm = _get_total_norm
    _patch_public_total_norm(original, _get_total_norm)
    return True


def _patch_public_total_norm(original, patched):
    """torch.nn.utils.get_total_norm is bound to the same object at import; accelerate >= 1.16 clips through it."""
    import torch.nn.utils as nn_utils
    if getattr(nn_utils, "get_total_norm", None) is original:
        nn_utils.get_total_norm = patched


def _square_sum_float64(norms):
    """Sum of squares of a list of norms in float64, in a constant number of ops (one cat, one cast, one dot)."""
    if len({n.dtype for n in norms}) > 1:
        norms = [n.double() for n in norms]
    flat = torch.cat([n.reshape(-1) for n in norms]).double()
    return torch.dot(flat, flat)


def _rowwise_total_norm(tensors, norm_type, error_if_nonfinite):
    # One norm op per tensor, as torch's own path: row norms for the large float32 ones, a plain norm for the rest.
    rows, others = [], []
    for t in tensors:
        if _rowwise_eligible(t):
            rows.append(torch.linalg.vector_norm(t.reshape(-1, t.shape[-1]), 2.0, dim = -1))
        else:
            others.append(torch.linalg.vector_norm(t, 2.0))
    square = _square_sum_float64(rows + others)
    # torch promotes the per-tensor norm dtypes; for the real tensors that reach here they equal the inputs' dtypes.
    dtype = functools.reduce(torch.promote_types, (n.dtype for n in rows + others))
    total_norm = square.sqrt().to(dtype)
    if error_if_nonfinite and torch.logical_or(total_norm.isnan(), total_norm.isinf()):
        raise RuntimeError(
            f"The total norm of order {norm_type} for gradients from `parameters` is non-finite, so it cannot be "
            "clipped. To disable this error and scale the gradients by the non-finite norm anyway, set "
            "`error_if_nonfinite=False`"
        )
    return total_norm


def _lora_input_cast_is_undone(layer, x, dtype):
    """True when lora_A would only cast x back: a bf16 / fp16 CPU input, fp32 adapters, CPU autocast in x's dtype,
    and one vanilla adapter behind an identity dropout (DoRA and friends read the fp32 input themselves; several
    active adapters share PEFT's fp32 copy, so their input grads are summed in fp32)."""
    if not isinstance(x, torch.Tensor) or dtype != torch.float32 or x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if x.device.type != "cpu" or not torch.is_autocast_enabled("cpu") or torch.get_autocast_dtype("cpu") != x.dtype:
        return False
    variants = getattr(layer, "lora_variant", None) or {}
    dropouts = getattr(layer, "lora_dropout", None)
    lora_A = getattr(layer, "lora_A", None)
    if dropouts is None or lora_A is None:
        return False
    active = [adapter for adapter in layer.active_adapters if adapter in lora_A]
    if len(active) != 1:
        return False
    adapter = active[0]
    return adapter not in variants and type(lora_A[adapter]) is torch.nn.Linear and \
        type(dropouts[adapter]) is torch.nn.Identity


def patch_peft_lora_autocast_input():
    """Skip PEFT's fp32 LoRA input upcast that CPU autocast casts back exactly (extra copies)."""
    try:
        from peft.tuners.lora.layer import Linear as LoraLinear
    except Exception:
        return False
    original = getattr(LoraLinear, "_cast_input_dtype", None)
    if original is None:
        return False
    if getattr(original, "_unsloth_cpu", False):
        return True

    @functools.wraps(original)
    def _cast_input_dtype(self, x, dtype):
        if _lora_input_cast_is_undone(self, x, dtype):
            return x
        return original(self, x, dtype)

    _cast_input_dtype._unsloth_cpu = True
    LoraLinear._cast_input_dtype = _cast_input_dtype
    return True


_RANK_SCALING_MIN_ROWS = 32


def _rank_side_scaling(layer, x, args, kwargs):
    """Power-of-two scales keep bits exact."""
    if not isinstance(x, torch.Tensor) or x.device.type != "cpu" or args or kwargs:
        return None
    # Compiled: keep PEFT's graph (Inductor fuses the multiply; moving it was +2.4% per step, Qwen3-0.6B, 4 threads).
    # Must precede the row cutoff, which would otherwise trace as a shape guard.
    if torch.compiler.is_compiling():
        return None
    # Below 32 rows the check costs more than the multiply it saves (net +2-27 us per call).
    if x.dim() == 0 or x.numel() < _RANK_SCALING_MIN_ROWS * x.shape[-1]:
        return None
    if getattr(layer, "disable_adapters", True) or getattr(layer, "merged", True):
        return None
    lora_A, lora_B = getattr(layer, "lora_A", None), getattr(layer, "lora_B", None)
    dropouts, scalings = getattr(layer, "lora_dropout", None), getattr(layer, "scaling", None)
    variants = getattr(layer, "lora_variant", None)
    if lora_A is None or lora_B is None or dropouts is None or not isinstance(scalings, dict) or variants is None:
        return None
    plan = []
    for adapter in layer.active_adapters:
        if adapter not in lora_A:
            continue
        if adapter in variants or adapter not in lora_B or adapter not in dropouts:
            return None
        A, B, scaling = lora_A[adapter], lora_B[adapter], scalings.get(adapter)
        if type(A) is not torch.nn.Linear or type(B) is not torch.nn.Linear or B.bias is not None:
            return None
        if type(scaling) not in (int, float) or not math.isfinite(scaling) or scaling <= 0 or \
                math.frexp(scaling)[0] != 0.5:
            return None
        plan.append((adapter, float(scaling)))
    return plan


def patch_peft_lora_rank_side_scaling():
    try:
        from peft.tuners.lora.layer import Linear as LoraLinear
    except Exception:
        return False
    original = LoraLinear.forward
    if getattr(original, "_unsloth_cpu", False):
        return True

    @functools.wraps(original)
    def forward(self, x, *args, **kwargs):
        plan = _rank_side_scaling(self, x, args, kwargs)
        if plan is None:
            return original(self, x, *args, **kwargs)
        result = self.base_layer(x)
        result_dtype = result.dtype
        for adapter, scaling in plan:
            lora_A = self.lora_A[adapter]
            x = self._cast_input_dtype(x, lora_A.weight.dtype)
            hidden = lora_A(self.lora_dropout[adapter](x))
            B = self.lora_B[adapter]
            # No hook can keep or swap B's output, so its fresh product takes the base output in place (decided before B runs).
            hooks = torch.nn.modules.module
            private = (
                type(hidden) is torch.Tensor and _plain_head_weight(B) is not None
                and not (hooks._global_forward_hooks or hooks._global_forward_pre_hooks
                         or hooks._global_backward_hooks or getattr(hooks, "_global_backward_pre_hooks", None))
            )
            if scaling == 1.0:
                delta = B(hidden)
            elif hidden.dtype == torch.float16:
                # fp16 range: a scaled hidden can overflow where PEFT's scaled output does not.
                delta = B(hidden) * scaling
            else:
                delta = B(hidden * scaling)
            if (private and type(delta) is type(result) is torch.Tensor and delta._base is None
                    and torch.promote_types(delta.dtype, result.dtype) == delta.dtype and delta.shape == result.shape):
                # Same bits: fp addition commutes, and a 16-bit base output is promoted to B's dtype either way.
                result = delta.add_(result)
            else:
                result = result + delta
            del delta
        return result.to(result_dtype)

    forward._unsloth_cpu = True
    forward._unsloth_original = original
    LoraLinear.forward = forward
    return True


class _Bf16StoredLinearFunction(torch.autograd.Function):
    """F.linear with a frozen bf16 weight upcast per call; saves the bf16 weight, backward is dX = dY @ W."""

    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(weight)
        return F.linear(x, weight.to(x.dtype), bias)

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        return grad @ weight.to(grad.dtype), None, None


class Bf16StoredLinear(torch.nn.Linear):
    """nn.Linear whose frozen weight stays in bf16 while activations, LoRA and the matmul are fp32."""

    def forward(self, x):
        trainable = self.weight.requires_grad or (self.bias is not None and self.bias.requires_grad)
        if self.weight.dtype == x.dtype or (trainable and torch.is_grad_enabled()):
            # Trainable weight / bias (LoRA bias="all") or an upcast copy (merged fp32): plain autograd.
            return F.linear(x, self.weight.to(x.dtype), self.bias)
        return _Bf16StoredLinearFunction.apply(x, self.weight, self.bias)


# Only projections always called as modules: Mamba dt_proj, Nemotron-H out_proj, MLA read .weight directly.
_BF16_STORED_PROJECTIONS = frozenset((
    "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "gate_proj", "up_proj", "down_proj", "gate_up_proj",
    "in_proj_qkv", "in_proj_z",
))


_BF16_TABLE_MIN_NUMEL = 1 << 28


@functools.cache
def _bf16_table_class(base):
    class Bf16StoredTable(base):
        """Frozen bf16 weight, fp32 output: base's forward runs in fp32 on the batch's rows, so Gemma's scale rounds as in fp32."""
        _unsloth_bf16_table = True

        def forward(self, input_ids, *args, **kwargs):
            weight = self.weight
            if weight.dtype != torch.bfloat16 or weight.requires_grad or not isinstance(input_ids, torch.Tensor):
                return super().forward(input_ids, *args, **kwargs)
            ids, index = torch.unique(input_ids, return_inverse = True)
            # A view of self, so self's hooks run once; padding_idx indexes the whole table, not these rows.
            rows = object.__new__(base)
            rows.__dict__ = {**self.__dict__, "padding_idx": None,
                             "_parameters": {**self._parameters, "weight": weight.index_select(0, ids).float()}}
            return base.forward(rows, index, *args, **kwargs)

    Bf16StoredTable.__name__, Bf16StoredTable.__qualname__ = base.__name__, base.__qualname__
    Bf16StoredTable.__module__ = base.__module__
    return Bf16StoredTable


def bf16_tables_wanted():
    return os.environ.get("UNSLOTH_CPU_BF16_TABLES", "").strip().lower() not in ("0", "false", "no", "off")


def map_tables_from_cache(model, resolve):
    """Maps kept tables copy-on-write from the cached checkpoint, so Windows holds no private RAM copy of them."""
    import json
    import mmap
    import struct
    tables = {name: module for name, module in model.named_modules()
              if getattr(module, "_unsloth_bf16_table", False) and module.weight.dtype == torch.bfloat16
              and not module.weight.requires_grad}
    if not tables:
        return 0
    index = resolve("model.safetensors.index.json")
    if index is not None:
        with open(index, encoding = "utf-8") as f:
            files = {key: resolve(name) for key, name in json.load(f)["weight_map"].items()}
    else:
        files = None
    headers, mapped = {}, 0

    def header(path):
        if path not in headers:
            with open(path, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                headers[path] = (8 + size, json.loads(f.read(size)))
        return headers[path]
    single = resolve("model.safetensors") if files is None else None
    if files is None:
        files = {} if single is None else {key: single for key in header(single)[1] if key != "__metadata__"}
    for name, module in tables.items():
        leaf = name.rsplit(".", 1)[-1] + ".weight"
        keys = [key for key in files if key == leaf or key.endswith("." + leaf)]
        if len(keys) != 1 or files[keys[0]] is None:
            continue
        path, weight = files[keys[0]], module.weight
        start, entries = header(path)
        entry = entries[keys[0]]
        if entry["dtype"] != "BF16" or list(entry["shape"]) != list(weight.shape):
            continue
        begin = start + entry["data_offsets"][0]
        base = begin // mmap.ALLOCATIONGRANULARITY * mmap.ALLOCATIONGRANULARITY
        with open(path, "rb") as f:
            view = mmap.mmap(f.fileno(), begin - base + 2 * weight.numel(), access = mmap.ACCESS_COPY, offset = base)
        table = torch.frombuffer(view, dtype = torch.bfloat16, count = weight.numel(), offset = begin - base).view(weight.shape)
        rows = torch.linspace(0, weight.shape[0] - 1, 64).long()
        if torch.equal(table[rows].view(torch.int16), weight.detach()[rows].view(torch.int16)):
            weight.data = table
            _MAPPED_TABLES[module] = os.path.realpath(path)
            mapped += 1
    return mapped


_MAPPED_TABLES = weakref.WeakKeyDictionary()


def release_mapped_tables(folder):
    """Windows refuses to replace a mapped file, so this copies the tables mapped from a file in ``folder`` into RAM first."""
    released = 0
    for module, path in list(_MAPPED_TABLES.items()):
        try:
            inside = os.path.samefile(folder, os.path.dirname(path)) or any(
                os.path.realpath(entry.path) == path for entry in os.scandir(folder) if entry.is_symlink())
        except (OSError, TypeError):
            continue
        if inside:
            module.weight.data = module.weight.data.clone()
            del _MAPPED_TABLES[module]
            released += 1
    return released


def widen_trainable_tables(model):
    widened = 0
    for module in model.modules():
        weight = module._parameters.get("weight", None) if getattr(module, "_unsloth_bf16_table", False) else None
        if weight is not None and weight.requires_grad and weight.dtype == torch.bfloat16:
            weight.data = weight.data.float()
            widened += 1
    return widened


def keep_tables_in_bf16(model):
    """Keeps large frozen embedding tables (not token embeddings or the LM head) in bf16; returns their weights' ids."""
    if not bf16_tables_wanted():
        return set()
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    try:  # its dtype is what transformers reports as the model's
        inputs = model.get_input_embeddings()
    except Exception:
        inputs = None
    skipped = {id(getattr(m, "weight", None)) for m in (head, inputs)}
    kept = set()
    for module in model.modules():
        weight = module._parameters.get("weight", None) if isinstance(module, torch.nn.Embedding) else None
        if weight is None or id(weight) in skipped or weight.dtype != torch.bfloat16 or weight.device.type != "cpu" \
                or weight.numel() < _BF16_TABLE_MIN_NUMEL or module.max_norm is not None or "forward" in module.__dict__:
            continue
        module.__class__ = _bf16_table_class(type(module))
        weight.requires_grad_(False)
        kept.add(id(weight))
    return kept


def store_frozen_linears_in_bf16(model):
    """fp32 training of a bf16 checkpoint: frozen attention / MLP projections stay bf16 (lossless), the rest fp32."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    stored = set()
    for name, module in model.named_modules():
        if type(module) is torch.nn.Linear and module is not head and module.weight.dtype == torch.bfloat16 \
                and name.rsplit(".", 1)[-1] in _BF16_STORED_PROJECTIONS:
            module.__class__ = Bf16StoredLinear
            stored.add(id(module.weight))
    tables = keep_tables_in_bf16(model)
    for param in model.parameters():
        if id(param) not in stored and id(param) not in tables and param.dtype == torch.bfloat16:
            param.data = param.data.float()
    for buffer in model.buffers():
        if buffer.dtype == torch.bfloat16:
            buffer.data = buffer.data.float()
    return len(stored)


def set_bf16_stored_dtype(model, dtype, frozen_only = False):
    """Bf16StoredLinear to dtype (lossless); frozen upcasts revert; modules_to_save kept exact. frozen_only: upcast
    frozen weights only, so a trainable one (modules_to_save) keeps its dtype and its optimizer state's."""
    moved = 0
    # modules_to_save copies keep bf16 even while inactive (disable_adapter clears their requires_grad).
    saved = set()
    if frozen_only:
        for owner in model.modules():
            copies = getattr(owner, "modules_to_save", None)
            if isinstance(copies, torch.nn.ModuleDict):
                saved.update(id(m) for m in copies.modules())
    for module in model.modules():
        if not isinstance(module, Bf16StoredLinear):
            continue  # before its weight is read: a packed GGUF layer unpacks for that
        weight = module.weight
        if weight is None or weight.dtype == dtype:
            continue
        if dtype == torch.bfloat16:
            if not getattr(module, "_unsloth_upcast", False) or weight.requires_grad:
                continue
            module._unsloth_upcast = False
        elif weight.dtype == torch.bfloat16 and not (frozen_only and (weight.requires_grad or id(module) in saved)):
            module._unsloth_upcast = True
        else:
            continue
        weight.data = weight.data.to(dtype)
        moved += 1
    return moved


def cpu_causal_conv1d(hidden_states, weight, bias = None, activation = None, **kwargs):
    """Causal depthwise conv1d as K shifted multiply-adds: transformers' grouped F.conv1d fallback is slow without oneDNN."""
    x = hidden_states.to(weight.dtype)
    kernel, length = weight.shape[-1], x.shape[-1]
    padded = F.pad(x, (kernel - 1, 0))
    out = padded[..., :length] * weight[:, :1]
    for j in range(1, kernel):
        out = out.addcmul(padded[..., j:j + length], weight[:, j:j + 1])
    if bias is not None:
        out = out + bias[:, None]
    if activation is not None:
        from transformers.activations import ACT2FN
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def patch_weight_converter_kwargs():
    """The CPU twin of patch_transformers_weight_converter_kwargs: drops the arguments only peft 0.19 passes."""
    try:
        from transformers.core_model_loading import WeightConverter
    except ImportError:
        return
    original = WeightConverter.__init__
    if getattr(original, "_unsloth_kwargs_patched", False):
        return
    known = set(inspect.signature(original).parameters)

    @functools.wraps(original)
    def init(self, *args, **kwargs):
        return original(self, *args, **{k: v for k, v in kwargs.items() if k in known})

    init._unsloth_kwargs_patched = True
    WeightConverter.__init__ = init


def patch_cpu_router_aux_ga(model):
    """Weight the MoE router aux loss a stock transformers forward adds in full (router_aux_loss_coef x aux_loss)
    by each micro-batch's token share, local / num_items_in_batch, as zoo's GPU forwards do
    (fused_losses/aux_loss.py). Unweighted, every one of G accumulated micro-batches carried the whole term, so
    gradient accumulation trained with G times the coefficient of one batch of the same rows. Per instance; only
    forwards whose source adds exactly that term (zoo's own rewriter recognises it). Returns True when installed."""
    if os.environ.get("UNSLOTH_CPU_ROUTER_AUX_GA", "1") == "0":
        return False
    # JetMoE calls the same load-balancing coefficient aux_loss_coef.
    target = next((m for m in model.modules() if "router_aux_loss_coef" in vars(m) or "aux_loss_coef" in vars(m)), None)
    if target is None or vars(target).get("_unsloth_cpu_router_aux_ga", False):
        return False
    # Only for a model with a router: the fused_losses package imports temporary_patches, which a dense CPU load
    # (every load calls this) must not. Absolute, as transformers' remote-code save resolves relative imports.
    from unsloth_zoo.fused_losses.aux_loss import rewrite_aux_loss_ga, unsloth_ga_scale_aux_loss
    class_forward = type(target).forward
    try:
        source = inspect.getsource(inspect.unwrap(class_forward))
    except (OSError, TypeError):
        return False
    if rewrite_aux_loss_ga(source) == source:
        return False

    def forward(self, *args, **kwargs):
        out = class_forward(self, *args, **kwargs)
        labels = kwargs.get("labels")
        n_items = kwargs.get("num_items_in_batch")
        aux = getattr(out, "aux_loss", None)
        coef = getattr(self, "router_aux_loss_coef", getattr(self, "aux_loss_coef", None))
        if getattr(out, "loss", None) is None or aux is None or labels is None or n_items is None or not coef:
            return out
        weighted = unsloth_ga_scale_aux_loss(aux, labels, kwargs.get("attention_mask"), kwargs, n_items, model = self)
        out.loss = out.loss + (coef * (weighted - aux)).to(device = out.loss.device, dtype = out.loss.dtype)
        return out

    forward.__wrapped__ = class_forward
    # A deepcopy (TRL reference models) rebinds the method to the copy.
    target.forward = types.MethodType(forward, target)
    target._unsloth_cpu_router_aux_ga = True
    return True


def patch_causal_conv1d_fallback(model):
    """Without oneDNN (macOS wheels), routes modeling modules' causal_conv1d_fn to cpu_causal_conv1d when a probe agrees; with oneDNN the grouped conv is faster."""
    import inspect
    import sys
    if torch.backends.mkldnn.is_available():
        return 0
    patched = 0
    for name in {type(module).__module__ for module in model.modules()}:
        module = sys.modules.get(name)
        fn = getattr(module, "causal_conv1d_fn", None)
        if fn is None or fn is cpu_causal_conv1d:
            continue
        try:
            params = list(inspect.signature(fn).parameters)[:4]
            if params != ["hidden_states", "weight", "bias", "activation"]:
                continue
            gen = torch.Generator().manual_seed(0)
            x, w, b = (torch.randn(shape, generator = gen) for shape in ((2, 8, 11), (8, 4), (8,)))
            if not torch.allclose(fn(x, w, b, activation = "silu"), cpu_causal_conv1d(x, w, b, activation = "silu"),
                                  rtol = 1e-5, atol = 1e-6):
                continue
        except Exception:
            continue
        module.causal_conv1d_fn = cpu_causal_conv1d
        patched += 1
    return patched


# Default chunks are ~64 MB of fp32 logits. fp32 head GEMMs (no native bf16) and MoE heads take at least this many
# rows: every chunk pays two head GEMMs that stream the whole [V, H] head, and ~110-row chunks (151k vocab) made fp32
# head + CE up to 47% slower than the unchunked loss on AVX2-only CPUs, while 1024 rows was faster than both. bf16 head
# GEMMs keep the small chunks: 1024 rows was no faster there (EPYC 9B45, AVX512-BF16) and held ~1.2 GB more logits.
_CE_MIN_ROWS = 1024


def _ce_chunk_rows(vocab, min_rows = _CE_MIN_ROWS):
    """Rows per CE chunk: an explicit UNSLOTH_CPU_CE_CHUNK_ELEMENTS keeps its exact rows (at least 16)."""
    elements = os.environ.get("UNSLOTH_CPU_CE_CHUNK_ELEMENTS")
    if elements is not None:
        return max(16, int(elements) // max(1, vocab))
    return max(min_rows, 16 * 1024 * 1024 // max(1, vocab))


def _fp32_head_gemm(hidden, weight):
    amp, amp_dtype = _cpu_autocast_state()
    if amp and amp_dtype in (torch.bfloat16, torch.float16):
        return False
    return hidden.dtype == torch.float32 and weight.dtype == torch.float32


def chunked_linear_cross_entropy(hidden, weight, labels, num_items_in_batch = None,
                                 ignore_index = -100, shift_labels = None, chunk_rows = None,
                                 softcap = None, logit_scale = 1.0, head_grad_link = None):
    """Causal-LM loss with the same shift and normalisation as transformers' ForCausalLMLoss."""
    if shift_labels is None:
        labels = F.pad(labels, (0, 1), value = ignore_index)
        shift_labels = labels[..., 1:]
    hidden = hidden.reshape(-1, hidden.shape[-1])
    shift_labels = shift_labels.reshape(-1).to(hidden.device)
    if num_items_in_batch is None:
        count = (shift_labels != ignore_index).sum().to(torch.float32)
        # Matches F.cross_entropy(reduction="mean"): NaN when every label is ignored.
        divisor = torch.where(count == 0, torch.full_like(count, float("nan")), count)
    elif torch.is_tensor(num_items_in_batch):
        divisor = num_items_in_batch.detach().to(device = hidden.device, dtype = torch.float32).reshape(())
    elif torch.compiler.is_compiling():
        # A Python count becomes symbolic once it changes between steps; float()/math.isnan on it cannot be traced.
        divisor = torch.full((), num_items_in_batch, dtype = torch.float32, device = hidden.device)
    else:
        divisor = float(num_items_in_batch)
    # Skip ignored rows' LM head work here in eager; compiled calls drop them inside the opaque forward op.
    if not torch.compiler.is_compiling():
        valid = shift_labels != ignore_index
        if bool(valid.any()) and not bool(valid.all()):
            rows = valid.nonzero().squeeze(-1)
            hidden, shift_labels = hidden.index_select(0, rows), shift_labels.index_select(0, rows)
    if chunk_rows is None:
        chunk_rows = _ce_chunk_rows(weight.shape[0], _CE_MIN_ROWS if _fp32_head_gemm(hidden, weight) else 16)
    return _ChunkedLinearCrossEntropy.apply(
        hidden, weight, shift_labels, divisor, chunk_rows, ignore_index, float(softcap or 0.0), float(logit_scale),
        head_grad_link,
    )


# Model types whose causal-LM loss is plain CE over lm_head(hidden); others (soft caps, logit scales, z-loss, router losses) keep their own forward.
# qwen3_5_text also covers the composite Qwen3_5ForConditionalGeneration (and lfm2 LFM2-VL): both forwards are
# lm_head(self.model(...)) into the stock causal-LM loss, with no transform of the logits.
_CHUNKED_CE_MODEL_TYPES = frozenset((
    "llama", "mistral", "qwen2", "qwen3", "qwen3_5_text", "phi3", "gemma", "olmo2", "olmo3", "smollm3", "lfm2",
))


def _plain_lm_head(model):
    """Only models whose logits are exactly lm_head(hidden): no softcap, scale or bias."""
    config = getattr(model, "config", None)
    text_config = getattr(config, "get_text_config", lambda: config)()
    if getattr(text_config, "model_type", None) not in _CHUNKED_CE_MODEL_TYPES:
        return False
    for name in ("final_logit_softcapping", "logits_soft_cap", "logit_scale", "logits_scaling", "output_multiplier_scale"):
        value = getattr(text_config, name, None)
        if value not in (None, 1, 1.0):
            return False
    # MoE heads add a router load-balancing loss inside their own forward.
    if getattr(text_config, "output_router_logits", False) or getattr(text_config, "num_experts", None) \
            or getattr(text_config, "num_local_experts", None) or getattr(text_config, "n_routed_experts", None):
        return False
    return _plain_head_and_inner(model)


def _plain_head_and_inner(model):
    lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if not isinstance(lm_head, torch.nn.Linear) or lm_head.bias is not None:
        return False
    return _inner_model_name(model) is not None


def _inner_model_name(model):
    """base_model_prefix, else `model` (transformers 4.x Gemma 3 text declares `language_model`)."""
    for name in (getattr(model, "base_model_prefix", "model"), "model"):
        if isinstance(getattr(model, name, None), torch.nn.Module):
            return name
    return None


# Causal LMs whose forward transforms lm_head(hidden) before the same CE: class -> (model_type, knob, how).
_CHUNKED_CE_TRANSFORMED = {
    "Gemma2ForCausalLM": ("gemma2", "final_logit_softcapping", "softcap"),
    "Gemma3ForCausalLM": ("gemma3_text", "final_logit_softcapping", "softcap"),
    "CohereForCausalLM": ("cohere", "logit_scale", "multiply"),
    "Cohere2ForCausalLM": ("cohere2", "logit_scale", "multiply"),
    "GraniteForCausalLM": ("granite", "logits_scaling", "divide"),
}
_LOGIT_KNOBS = ("final_logit_softcapping", "logits_soft_cap", "logit_scale", "logits_scaling", "output_multiplier_scale")


def _lm_head_transform(model):
    """(softcap, logit_scale) of the logits the model's forward feeds its CE, or None when chunked CE cannot match."""
    if _plain_lm_head(model):
        return None, 1.0
    if type(model).__name__ not in _CHUNKED_CE_TRANSFORMED or not _plain_head_and_inner(model):
        return None
    return _config_transform(model)


def _config_transform(model):
    """The transform read from the config as the forward reads it on every call; None if chunked CE cannot match."""
    config = getattr(model, "config", None)
    model_type, knob, how = _CHUNKED_CE_TRANSFORMED[type(model).__name__]
    # Top-level config only: a composite (vision) config keeps its own forward.
    if getattr(config, "model_type", None) != model_type:
        return None
    for name in _LOGIT_KNOBS:
        if name != knob and getattr(config, name, None) not in (None, 1, 1.0):
            return None
    if getattr(config, "output_router_logits", False) or getattr(config, "num_experts", None) \
            or getattr(config, "num_local_experts", None) or getattr(config, "n_routed_experts", None):
        return None
    value = getattr(config, knob, None)
    if how == "multiply":
        value = getattr(model, "logit_scale", value)  # Cohere's forward reads self.logit_scale
    if value is None and how == "softcap":
        return None, 1.0
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return None
    value = float(value)
    if how == "softcap":
        return value, 1.0
    return None, (value if how == "multiply" else 1.0 / value)


def _plain_head_weight(head):
    """The weight that alone produces this head's logits, or None (e.g. a LoRA-wrapped lm_head)."""
    if not isinstance(head, torch.nn.Module) or "forward" in vars(head) or any(
        getattr(head, name, None) for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    ):
        return None  # hooks / an instance forward (user code, DeepSpeed ZeRO-3 gathers) act on the module call
    if type(head) is torch.nn.Linear and head.bias is None:
        return head.weight
    if type(head).__name__ == "ModulesToSaveWrapper":
        original = getattr(head, "original_module", None)
        if getattr(head, "disable_adapters", False):
            return _plain_head_weight(original)  # PEFT's disable_adapter(): the wrapper runs the base head
        adapter = getattr(head, "active_adapter", None)
        adapter = adapter[0] if isinstance(adapter, (list, tuple)) else adapter
        copies = getattr(head, "modules_to_save", None)
        active = copies[adapter] if copies is not None and adapter in copies else None
        return _plain_head_weight(active if active is not None else original)
    return None


def _packed_head(head):
    """The packed head, or None if it is unpacked or has hooks / an instance forward (the chunked path would skip them)."""
    if not isinstance(head, torch.nn.Module) or "forward" in vars(head) or any(
        getattr(head, name, None) for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    ):
        return None
    if not getattr(head, "_unsloth_packed_lm_head", False):
        return None  # before the import below, which loads the GPU patch modules
    try:
        from unsloth_zoo.fused_losses.packed_head import packed_lm_head
    except Exception:
        return None
    return packed_lm_head(head)


def _packed_head_cross_entropy(head, hidden, labels, num_items_in_batch = None, ignore_index = -100, shift_labels = None,
                               softcap = None, logit_scale = 1.0, scaling = None):
    from unsloth_zoo.fused_losses.packed_head import packed_head_ce_loss
    kwargs = {"ignore_index": ignore_index}
    if softcap:
        kwargs["logit_softcapping"] = float(softcap)
    if float(logit_scale) != 1.0:
        kwargs["logit_scale_multiply"] = float(logit_scale)
    targets, shift = (labels, True) if shift_labels is None else (shift_labels, False)
    return packed_head_ce_loss(head, hidden, targets, n_items = num_items_in_batch, shift_labels = shift, kwargs = kwargs,
                               scaling = scaling)


@functools.lru_cache(maxsize = None)
def _forward_takes_index_logits_to_keep(cls):
    """True when cls.forward slices with transformers' `slice(-k, None) if isinstance(logits_to_keep, int) else
    logits_to_keep`, or (newer transformers, after 5.18) hands it to `slice_logits_to_keep`, which indexes with a
    1D tensor the same way; i.e. it also takes a tensor of positions."""
    try:
        source = inspect.getsource(cls.forward)
    except (OSError, TypeError):
        return False
    if "slice_logits_to_keep(hidden_states, logits_to_keep)" in source:
        return True
    return "isinstance(logits_to_keep, int)" in source and "slice(-logits_to_keep, None)" in source


def _logits_to_keep_as_index(model, input_ids, inputs_embeds, logits_to_keep):
    """Int logits_to_keep is a strided view torch < 2.14 won't fold into one GEMM for bf16/fp16
    heads (matmul copies head per row); an index tensor avoids it, bit-identical; fp32 folds."""
    if not isinstance(logits_to_keep, int) or isinstance(logits_to_keep, bool) or logits_to_keep <= 0:
        return logits_to_keep
    tokens = input_ids if input_ids is not None else inputs_embeds
    if tokens is None or tokens.dim() < 2 or tokens.shape[1] <= logits_to_keep:
        return logits_to_keep  # decode steps (one new token) and nothing-to-slice calls stop here
    head = model.get_output_embeddings()
    if _packed_head(head) is not None:
        return logits_to_keep  # reading .weight below would decode a packed head whole
    weight = getattr(head, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype not in (torch.bfloat16, torch.float16) \
            or weight.device.type != "cpu" or not _forward_takes_index_logits_to_keep(type(model)):
        return logits_to_keep
    length = tokens.shape[1]
    return torch.arange(length - logits_to_keep, length, device = tokens.device)


def _vocab_parallel_ce(head, eligible = lambda: True):
    """unsloth's vocab-parallel CE for a vocab-sharded lm_head, else None: the head's own forward all-gathers the logits.
    eligible() is this rank's say on the batch; every tp rank must agree before either path enters its collectives."""
    tp_native = sys.modules.get("unsloth.models.tp_native")
    active = getattr(tp_native, "vocab_parallel_active", None)
    if active is None or not getattr(head, "_unsloth_vocab_parallel", False) or not active(head):
        return None
    loss = tp_native.vocab_parallel_cross_entropy
    try:
        keeps = "recompute" in inspect.signature(loss).parameters
    except (TypeError, ValueError):
        keeps = False
    if not keeps:
        # Recomputing the projection in backward is slower on CPU than the gathered stock loss.
        return None
    forward = vars(head).get("forward", None)
    ok = getattr(forward, "__func__", None) is getattr(tp_native, "_vocab_head_forward", None) and not any(
        getattr(head, name, None) for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
    ) and bool(eligible())  # a forward or hook layered over the head acts on the module call, which this path skips
    group = vars(head).get("_unsloth_tp_group", None)
    if group is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
        # A hook on one rank only would otherwise send that rank to the logits gather and the rest to the CE reduce.
        flag = torch.tensor([int(ok)], dtype = torch.int32)
        torch.distributed.all_reduce(flag, op = torch.distributed.ReduceOp.MIN, group = group)
        ok = bool(flag.item())
    return functools.partial(loss, recompute = False) if ok else None


def chunked_ce_head_ready(model):
    """Whether the patched forward's chunked CE can run on this model's current head (else it returns full logits)."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if _plain_head_weight(head) is None and _packed_head(head) is None:
        return False
    return _lm_head_transform(model) is not None


_MOE_CE_HEADS = {
    "mixtral": "MixtralForCausalLM",
    "olmoe": "OlmoeForCausalLM",
    "qwen2_moe": "Qwen2MoeForCausalLM",
    "qwen3_moe": "Qwen3MoeForCausalLM",
}


def patch_chunked_causal_lm_loss(model):
    """Routes training forwards with labels through chunked_linear_cross_entropy, per instance; logits come back None,
    so unsloth_zoo.cpu.trainer makes TRL skip logits-only metrics. Returns True when installed."""
    if os.environ.get("UNSLOTH_CPU_CHUNKED_CE", "1") == "0":
        return False
    kind = getattr(getattr(model, "config", None), "model_type", None)
    moe = (type(model).__name__ == _MOE_CE_HEADS.get(kind)
           and type(model).__module__ == f"transformers.models.{kind}.modeling_{kind}")
    if moe:
        if getattr(model.config, "output_router_logits", False) or not _plain_head_and_inner(model):
            return False
    elif _lm_head_transform(model) is None:
        return False
    if getattr(model, "_unsloth_cpu_chunked_ce", False) or vars(model).get("_unsloth_cpu_moe_ce"):
        return True
    transformed = not moe and not _plain_lm_head(model)
    from transformers.modeling_outputs import CausalLMOutputWithPast

    original_forward = model.forward
    # Call class forward on self: deepcopy rebinds the outer method, else source weights run.
    original_func = original_forward.__func__ if getattr(original_forward, "__self__", None) is model else None
    inner_name = _inner_model_name(model)
    try:
        params = inspect.signature(original_forward).parameters
    except (TypeError, ValueError):
        params = {}
    cache_kwarg = "cache" if "cache" in params else "past_key_values"
    output_cache_field = "cache" if "cache" in getattr(CausalLMOutputWithPast, "__dataclass_fields__", {}) \
        else "past_key_values"

    def forward(self, input_ids = None, attention_mask = None, position_ids = None,
                past_key_values = None, inputs_embeds = None, labels = None, use_cache = None,
                logits_to_keep = 0, **kwargs):
        cache = kwargs.pop("cache", None)
        if past_key_values is None:
            past_key_values = cache
        shift_labels = kwargs.pop("shift_labels", None)
        head = self.get_output_embeddings()
        head_weight = _plain_head_weight(head)
        packed_head = _packed_head(head) if head_weight is None else None
        # Re-read per call: a cap or scale changed after patching must not train on the old one.
        transform = _config_transform(self) if transformed else (None, 1.0)
        if transform is None:
            head_weight = packed_head = None
        softcap, logit_scale = transform or (None, 1.0)
        sft_targets = vars(self).get("_unsloth_cpu_sft_targets", None)
        logps_targets = sft_targets if sft_targets is not None else vars(self).get("_unsloth_cpu_logps_targets", None)
        if logps_targets is not None and head_weight is not None and labels is None and shift_labels is None:
            # Head runs in forward so DDP / FSDP see a trainable lm_head as used (trainer.py).
            kwargs.pop("return_dict", None)
            outputs = getattr(self, inner_name)(
                input_ids = input_ids, attention_mask = attention_mask, position_ids = position_ids,
                **{cache_kwarg: past_key_values}, inputs_embeds = inputs_embeds, use_cache = use_cache, **kwargs,
            )
            hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
            batch_size, length = logps_targets.shape
            rollout = vars(self).get("_unsloth_cpu_logps_rollout", None)
            if rollout is not None:
                # GRPO: the last `length` input tokens, each scored by the position before it.
                temperature, entropy = rollout
                hidden = hidden[:, -length - 1:-1].to(head_weight.dtype)
                log_probs, ent, _, _, _ = cpu_chunked_log_probs(
                    hidden.reshape(batch_size * length, hidden.shape[-1]), head_weight, None, logps_targets.reshape(-1),
                    temperature, None, final_logit_softcapping = softcap, logit_scale = logit_scale,
                    outputs = ("detached_entropy",) if entropy else (),
                )
                result = {"log_probs": log_probs.view(batch_size, length)}
                if ent is not None:
                    result["entropy"] = ent.detach().view(batch_size, length)
                return result
            # targets[:, t] is scored by position t: L - 1 targets (ORPO) drop the last position, L (DPO / KTO) keep it.
            hidden = hidden[:, :length].to(head_weight.dtype)
            wanted = ("mean_logits", "log_sum_sq_probs") if vars(self).get("_unsloth_cpu_logps_sq", False) else ("mean_logits",)
            # Compiled: a data-dependent row count breaks the graph (fullgraph raises), so score every row.
            keep = None if torch.compiler.is_compiling() else vars(self).get("_unsloth_cpu_logps_mask", None)
            if sft_targets is not None:
                # Legacy TRL SFT metrics (trainer._cpu_sft_token_metrics): entropy covers every position.
                wanted, keep = ("entropy", "is_top1"), None
            if keep is not None and keep.shape != logps_targets.shape:
                keep = None
            log_probs, entropy, sq, mean_logits, correct = cpu_chunked_log_probs(
                hidden[keep] if keep is not None else hidden.reshape(batch_size * length, hidden.shape[-1]),
                head_weight, None, logps_targets[keep] if keep is not None else logps_targets.reshape(-1), 1.0, None,
                final_logit_softcapping = softcap, logit_scale = logit_scale, outputs = wanted,
                rows = sft_scoring_rows(head_weight.shape[0]) if sft_targets is not None else None,
            )
            if keep is not None:
                restore = lambda values: values.new_zeros(keep.shape).masked_scatter(keep, values)  # noqa: E731
                log_probs, mean_logits = restore(log_probs), restore(mean_logits)
                sq = restore(sq) if sq is not None else None
            if sft_targets is not None:
                return {"log_probs": log_probs.view_as(sft_targets), "entropy": entropy.detach().view_as(sft_targets),
                        "correct": correct.view_as(sft_targets)}
            result = {"log_probs": log_probs.view(batch_size, length), "mean_logits": mean_logits.view(batch_size, length)}
            if sq is not None:
                result["log_sum_sq_probs"] = sq.view(batch_size, length)
            return result
        vocab_ce = None
        if head_weight is None and packed_head is None and transform is not None and torch.is_grad_enabled() \
                and getattr(self, "_unsloth_cpu_chunked_ce_active", False) and not torch.compiler.is_compiling():
            def eligible():
                # The stock forward selects logits_to_keep positions; this path scores every position.
                if kwargs.get("ignore_index", -100) != -100 or not isinstance(logits_to_keep, int) or logits_to_keep != 0:
                    return False
                given = shift_labels if shift_labels is not None else labels
                tokens = input_ids if input_ids is not None else inputs_embeds
                if given is None or tokens is None or given.shape[-1] != tokens.shape[1]:
                    return False
                # No supervised target: keep the stock loss (NaN mean, as chunked CE and transformers return).
                return bool((given if shift_labels is not None else given[..., 1:]).ne(-100).any())
            vocab_ce = _vocab_parallel_ce(head, eligible)
        if (labels is None and shift_labels is None) or not torch.is_grad_enabled() \
                or not getattr(self, "_unsloth_cpu_chunked_ce_active", False) \
                or (head_weight is None and packed_head is None and vocab_ce is None):
            if shift_labels is not None:
                kwargs["shift_labels"] = shift_labels
            logits_to_keep = _logits_to_keep_as_index(self, input_ids, inputs_embeds, logits_to_keep)
            call = functools.partial(original_func, self) if original_func is not None else original_forward
            return call(
                input_ids = input_ids, attention_mask = attention_mask, position_ids = position_ids,
                **{cache_kwarg: past_key_values}, inputs_embeds = inputs_embeds, labels = labels,
                use_cache = use_cache, logits_to_keep = logits_to_keep, **kwargs,
            )
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        ignore_index = kwargs.pop("ignore_index", -100)
        kwargs.pop("return_dict", None)
        # Full fine-tuning with tied embeddings: the embedding's gradient rows go into the head gradient buffer.
        link = _tied_embedding_link(self, head_weight, input_ids, inputs_embeds) if head_weight is not None else None
        if link is not None:
            embed = self.get_input_embeddings()
            inputs_embeds, input_ids = _TiedEmbedding.apply(input_ids, head_weight, embed.padding_idx, link), None
            link.node = inputs_embeds.grad_fn
        outputs = getattr(self, inner_name)(
            input_ids = input_ids, attention_mask = attention_mask, position_ids = position_ids,
            **{cache_kwarg: past_key_values}, inputs_embeds = inputs_embeds, use_cache = use_cache,
            **kwargs,
        )
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        if vocab_ce is not None:
            loss = vocab_ce(
                head, hidden, labels if shift_labels is None else shift_labels, n_items = num_items_in_batch,
                logit_softcapping = softcap or 0, logit_scale_multiply = logit_scale if logit_scale != 1.0 else 0,
                shift = shift_labels is None,
            )
        elif packed_head is not None:
            loss = _packed_head_cross_entropy(
                packed_head, hidden, labels, num_items_in_batch = num_items_in_batch, ignore_index = ignore_index,
                shift_labels = shift_labels, softcap = softcap, logit_scale = logit_scale,
                # fp16 GradScaler: the loss stores fp16 gradients in forward, so it must scale them before the cast.
                scaling = vars(self).get("_unsloth_cpu_grad_scaler", None),
            )
        else:
            loss = chunked_linear_cross_entropy(
                hidden, head_weight, labels,
                num_items_in_batch = num_items_in_batch, shift_labels = shift_labels, ignore_index = ignore_index,
                softcap = softcap, logit_scale = logit_scale, head_grad_link = link,
                chunk_rows = _ce_chunk_rows(head_weight.shape[0]) if moe else vars(self).get("_unsloth_cpu_ce_chunk_rows"),
            )
        return CausalLMOutputWithPast(
            loss = loss, logits = None,
            **{output_cache_field: outputs.get("cache", outputs.get("past_key_values")) if hasattr(outputs, "get")
               else getattr(outputs, "past_key_values", None)},
            hidden_states = getattr(outputs, "hidden_states", None),
            attentions = getattr(outputs, "attentions", None),
        )

    if moe:
        if original_func is None:
            return False

        # Non-SFT, positional-arg and router-logit calls take the stock forward. Do not opt this head into preference scoring or auto-GC.
        @functools.wraps(original_func)
        def moe_forward(self, *args, **kwargs):
            if (not args and getattr(self, "_unsloth_cpu_chunked_ce_active", False)
                    and not kwargs.get("output_router_logits") and not self.config.output_router_logits):
                return forward(self, **kwargs)
            return original_func(self, *args, **kwargs)

        model.forward = types.MethodType(moe_forward, model)
        model._unsloth_cpu_moe_ce = True
        return True

    model.forward = types.MethodType(forward, model)
    model._unsloth_cpu_chunked_ce = True
    return True
