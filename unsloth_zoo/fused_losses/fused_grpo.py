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

"""GRPO gradient in forward: sum_i w_i*l(logp_i) + e_i*H_i; no logits recompute (trainable head 4 to
3 GEMMs; frozen, entropy grad 3 to 2); GSPO/VESPO/off-policy/top-entropy keep log-prob op."""

import math
import os
from typing import Optional

import torch

from . import fused_linear as fl

__all__ = ["fused_linear_grpo_loss", "grpo_token_weights", "grpo_loss_token_weights", "GRPO_FWD_GRAD"]

GRPO_FWD_GRAD = os.environ.get("UNSLOTH_FUSED_LINEAR_GRPO_FWD_GRAD", "1") != "0"
# Half head grad sums in fp32 over chunks like fused_linear_logprobs; "0" trades it for memory.
GRPO_FP32_HEAD_GRAD = os.environ.get("UNSLOTH_FUSED_LINEAR_GRPO_FP32_HEAD_GRAD", "1") != "0"
_OP = "fused_linear_grpo_v1"
# 0: clipped surrogate (grpo, bnpo, dr_grpo, dapo, luspo), 1: cispo, 2: sapo.
_KIND = {"grpo": 0, "bnpo": 0, "dr_grpo": 0, "dapo": 0, "luspo": 0, "cispo": 1, "sapo": 2}


def _token_terms(lp, adv, old, ref, isr, kind, eps_low, eps_high, delta, beta, sapo_pos, sapo_neg, bias_kl):
    """Per-token loss l and dl/dlogp, as TRL builds them (gradients follow torch.clamp / torch.minimum backward).
    old None is on-policy: exp(lp - lp.detach()), a ratio of 1 whose derivative is 1."""
    log_r = lp - (old if old is not None else lp.detach())
    # As in grpo_compute_loss, stop at the last fp32 input with finite exp.
    # The hand-written backward must also stop the ratio derivative beyond it.
    if old is not None and log_r.dtype == torch.float32:
        limit = 88.72283172607422
        r = torch.exp(log_r.clamp_max(limit))
        dr = torch.where(log_r <= limit, r, 0.0)
    else:
        r = dr = torch.exp(log_r)
    if kind == 0:
        r1, d1 = r, dr
        if delta < math.inf:  # None (no upper clip) arrives as inf
            r1, d1 = torch.clamp(r, max = delta), dr * (r <= delta)
        lo, hi = 1.0 - eps_low, 1.0 + eps_high
        r2, d2 = torch.clamp(r, lo, hi), dr * ((r >= lo) & (r <= hi))
        t1, t2 = r1 * adv, r2 * adv
        # torch.minimum: ties send half the gradient to each side.
        s1 = (t1 < t2).to(lp.dtype) + 0.5 * (t1 == t2).to(lp.dtype)
        loss = -torch.minimum(t1, t2)
        grad = -adv * (s1 * d1 + (1.0 - s1) * d2)
    elif kind == 1:
        c = torch.clamp(r, max = eps_high).detach()  # a stop-gradient weight, as grpo_compute_loss
        loss = -c * adv * lp
        grad = -c * adv
    else:
        tau = torch.where(adv > 0, torch.full_like(adv, sapo_pos), torch.full_like(adv, sapo_neg))
        s = torch.sigmoid(tau * (r - 1.0))
        loss = -s * 4.0 / tau * adv
        grad = -4.0 * adv * s * (1.0 - s) * dr
    if isr is not None:
        loss, grad = loss * isr, grad * isr
    if beta != 0.0:
        # Unsloth's k3 (grpo_compute_loss): log ratio clamped to [-20, 20] for expm1, the term to [-10, 10] after the
        # bias correction; a clamped side passes no gradient, as torch.clamp's backward.
        d = ref - lp
        live = (d >= -20.0) & (d <= 20.0)
        d = torch.clamp(d, -20.0, 20.0)
        kl = torch.expm1(d) - d
        dkl = torch.where(live, -torch.expm1(d), torch.zeros_like(d))
        if bias_kl:
            kl, dkl = kl * r, dkl * r + kl * dr
        dkl = torch.where((kl >= -10.0) & (kl <= 10.0), dkl, torch.zeros_like(dkl))
        kl = torch.clamp(kl, -10.0, 10.0)
        loss, grad = loss + beta * kl, grad + beta * dkl
    return loss, grad


def grpo_loss_token_weights(mask, loss_kwargs):
    """Per-token weights w: sum(w * loss) equals grpo_compute_loss's normalised loss for these kwargs."""
    m = mask.to(torch.float32)
    B = m.shape[0]
    loss_type = loss_kwargs.get("loss_type", "grpo")
    ga = loss_kwargs.get("current_gradient_accumulation_steps", 1)
    steps_per_generation = loss_kwargs.get("steps_per_generation", None)
    num_processes = loss_kwargs.get("num_processes", 1)
    sample_weight = loss_kwargs.get("sample_weight", None)
    if sample_weight is not None:
        normalizer = 1.0 / num_processes
        if steps_per_generation:
            normalizer = normalizer * ga / steps_per_generation
        return m * sample_weight.to(device = m.device, dtype = torch.float32).unsqueeze(-1) / normalizer
    if loss_type in ("grpo", "sapo"):
        return m / m.sum(-1, keepdim = True).clamp(min = 1.0) / B / ga
    if loss_type == "bnpo":
        return m / m.sum().clamp(min = 1.0) / ga
    if loss_type == "dr_grpo":
        return m / (B * loss_kwargs.get("max_completion_length", 8192)) / ga
    if loss_type in ("cispo", "dapo"):
        num_items_in_batch = loss_kwargs.get("num_items_in_batch", None)
        if torch.is_tensor(num_items_in_batch):
            normalizer = num_items_in_batch.to(m.device).clamp(min = 1.0) / num_processes
        else:
            normalizer = max(float(num_items_in_batch), 1.0) / num_processes
        if steps_per_generation:
            normalizer = normalizer * ga / steps_per_generation
        return m / normalizer
    if loss_type == "luspo":
        return m / B / ga
    raise ValueError(f"Unsloth: GRPO loss type {loss_type} has no forward gradient.")


def grpo_token_weights(mask, loss_type, *, num_items_in_batch = None, max_completion_length = None,
                       gradient_accumulation_steps = 1, steps_per_generation = None, num_processes = 1,
                       entropy_coef = 0.0, training = True):
    """(w, e): per-token weights of the policy loss and the entropy term for a [B, T] completion mask (TRL 1.15;
    steps_per_generation defaults to gradient_accumulation_steps as in GRPOConfig)."""
    if steps_per_generation is None:
        steps_per_generation = gradient_accumulation_steps
    kw = dict(loss_type = loss_type, num_items_in_batch = num_items_in_batch, num_processes = num_processes,
              current_gradient_accumulation_steps = gradient_accumulation_steps,
              steps_per_generation = steps_per_generation)
    if max_completion_length is not None:
        kw["max_completion_length"] = max_completion_length
    w = grpo_loss_token_weights(mask, kw)
    return w, _entropy_token_weights(mask, entropy_coef, gradient_accumulation_steps, training)


def _entropy_token_weights(mask, entropy_coef, gradient_accumulation_steps, training):
    m = mask.to(torch.float32)
    ga = float(gradient_accumulation_steps) if training else 1.0
    return -float(entropy_coef) * m / m.sum().clamp(min = 1.0) / ga if entropy_coef else torch.zeros_like(m)


fl.CALLS.setdefault("grpo_fwd_grad", 0)


def _grpo_impl(hidden, weight, bias, targets, mask, adv, old, ref, isr, w_tok, e_tok, scaling, kind, eps_low, eps_high,
               delta, beta, sapo_pos, sapo_neg, bias_kl, temperature, mul, div, cap, compute_dtype, need_h, need_w,
               need_b, rows, fp32_head_grad):
    device = weight.device
    N, H = hidden.shape
    V = weight.shape[0]
    targets = targets.contiguous()
    idx, n_keep = fl._keep_index(targets, mask, V, None)
    f32 = dict(device = device, dtype = torch.float32)
    acc = torch.float64 if device.type in ("cuda", "cpu") else torch.float32
    logps = torch.zeros(N, **f32)
    # An empty e_tok: the caller declined entropy (no bonus, metric unread), so the kernels skip its sums and grad.
    want_ent = e_tok.numel() > 0
    ent = torch.zeros(N, **f32)
    grad_h = torch.zeros((N, H), device = device, dtype = hidden.dtype) if need_h else hidden.new_empty(0)
    acc_w = None
    if need_w:
        acc_w = torch.zeros(weight.shape, device = device,
                            dtype = torch.float32 if fp32_head_grad and weight.dtype in fl._HALF else weight.dtype)
    acc_b = torch.zeros(V, **f32) if need_b else None
    loss = torch.zeros((), device = device, dtype = acc)
    inv_t, scale, cap = fl._scalars(temperature, mul, div, cap)
    grad = need_h or need_w or need_b
    has_old, has_ref, has_isr = old.numel() > 0, ref.numel() > 0, isr.numel() > 0
    if n_keep > 0:
        fp32_logits, exact_mode = fl._logits_mode(device, compute_dtype)
        if compute_dtype not in fl._HALF:
            fp32_logits, exact_mode = False, False
        R = min(fl._chunk_rows(rows, n_keep, H, V, fl._bytes_per_logit(fp32_logits, compute_dtype), device), n_keep)
        buf = fl._Buffers(R, V, device, fp32_logits, compute_dtype)
        w = weight.to(compute_dtype)
        s = scaling.to(**f32).reshape(())
        full = n_keep == N
        with torch.autocast(device.type, enabled = False):
            for a in range(0, n_keep, R):
                b = min(a + R, n_keep)
                n = b - a
                pick = (lambda x: x[a:b]) if full else (lambda x: x.index_select(0, idx[a:b]))
                h = fl._rows_of(hidden, idx, a, b, n_keep, N).to(compute_dtype)
                t = pick(targets)
                x = fl._project(h, w, buf, n, fp32_logits)
                exact = fl._exact_target(h, w, bias, t) if exact_mode else None
                st, _ = fl._row_forward(device, x, None, t, bias, exact, None, (inv_t, scale, cap, 1.0, 0.0),
                                        (want_ent, False, False, False), False)
                lp, en = st["logp"], st.get("ent")
                ell, dl = _token_terms(lp, pick(adv), pick(old) if has_old else None, pick(ref) if has_ref else None,
                                       pick(isr) if has_isr else None, kind, eps_low, eps_high, delta, beta,
                                       sapo_pos, sapo_neg, bias_kl)
                wt = pick(w_tok)
                et = pick(e_tok) if want_ent else None
                if want_ent:
                    loss += (ell.to(acc) * wt.to(acc)).sum() + (en.to(acc) * et.to(acc)).sum()
                else:
                    loss += (ell.to(acc) * wt.to(acc)).sum()
                if full:
                    logps[a:b].copy_(lp)
                    if want_ent:
                        ent[a:b].copy_(en)
                else:
                    logps.index_copy_(0, idx[a:b], lp)
                    if want_ent:
                        ent.index_copy_(0, idx[a:b], en)
                if not grad:
                    continue
                # dz = g * d logp / dz + ge * d H / dz, written over the chunk's own logits (no recompute).
                dz = fl._row_backward(device, x, buf.grad_view(n, compute_dtype), t, bias, st["lse"], st["lpt"], en,
                                      (dl * wt * s).contiguous(), (et * s).contiguous() if want_ent else None,
                                      (inv_t, scale, cap), 0, V)
                if need_h:
                    gh = fl._dz_w(dz, w)
                    if full:
                        grad_h[a:b].copy_(gh)
                    else:
                        grad_h.index_copy_(0, idx[a:b], gh.to(grad_h.dtype))
                if need_w:
                    fl._dz_t_h(acc_w, dz, h)
                if need_b:
                    acc_b += dz.sum(0, dtype = torch.float32)
    grad_w = acc_w.to(weight.dtype) if need_w else hidden.new_empty(0)
    grad_b = acc_b.to(bias.dtype) if need_b else hidden.new_empty(0)
    return loss.float(), logps, ent, grad_h, grad_w, grad_b


_OPS = fl._OPS
if "grpo_impl" not in _OPS:
    from torch.library import custom_op

    @custom_op(f"unsloth_zoo::{_OP}", mutates_args = ())
    def _grpo_op(
        hidden: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], targets: torch.Tensor,
        mask: Optional[torch.Tensor], adv: torch.Tensor, old: torch.Tensor, ref: torch.Tensor, isr: torch.Tensor,
        w_tok: torch.Tensor, e_tok: torch.Tensor, scaling: torch.Tensor, kind: int, eps_low: float, eps_high: float,
        delta: float, beta: float, sapo_pos: float, sapo_neg: float, bias_kl: bool, temperature: float, mul: float,
        div: float, cap: float, compute_dtype: torch.dtype, need_h: bool, need_w: bool, need_b: bool, rows: int,
        fp32_head_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fl.CALLS["grpo_fwd_grad"] += 1
        return _OPS["grpo_impl"](hidden, weight, bias, targets, mask, adv, old, ref, isr, w_tok, e_tok, scaling, kind,
                                 eps_low, eps_high, delta, beta, sapo_pos, sapo_neg, bias_kl, temperature, mul, div,
                                 cap, compute_dtype, need_h, need_w, need_b, rows, fp32_head_grad)

    @_grpo_op.register_fake
    def _grpo_fake(hidden, weight, bias, targets, mask, adv, old, ref, isr, w_tok, e_tok, scaling, kind, eps_low,
                   eps_high, delta, beta, sapo_pos, sapo_neg, bias_kl, temperature, mul, div, cap, compute_dtype,
                   need_h, need_w, need_b, rows, fp32_head_grad):
        N = hidden.shape[0]
        f32 = dict(device = weight.device, dtype = torch.float32)
        return (
            torch.empty((), **f32), torch.empty(N, **f32), torch.empty(N, **f32),
            hidden.new_empty(hidden.shape) if need_h else hidden.new_empty(0),
            weight.new_empty(weight.shape) if need_w else hidden.new_empty(0),
            bias.new_empty(bias.shape) if need_b else hidden.new_empty(0),
        )

    def _grpo_setup(ctx, inputs, output):
        loss, logps, ent, grad_h, grad_w, grad_b = output
        ctx.mark_non_differentiable(logps, ent, grad_h, grad_w, grad_b)
        ctx.set_materialize_grads(False)
        ctx.need = inputs[25:28]
        ctx.save_for_backward(grad_h, grad_w, grad_b, inputs[11])
        ctx.owned = fl._owned_ptrs((grad_h, grad_w, grad_b))

    def _grpo_backward(ctx, grad_loss, *_):
        if grad_loss is None:
            return (None,) * 30
        grad_h, grad_w, grad_b, scaling = ctx.saved_tensors
        acc = torch.float64 if grad_loss.device.type in ("cuda", "cpu") else torch.float32
        s = grad_loss.to(acc) / scaling.to(acc)
        need_h, need_w, need_b = ctx.need
        scale = fl._stored_grad_scaler(s, (grad_h, grad_w, grad_b), ctx)
        return (scale(grad_h) if need_h else None, scale(grad_w) if need_w else None,
                scale(grad_b) if need_b else None) + (None,) * 27

    _grpo_op.register_autograd(_grpo_backward, setup_context = _grpo_setup)
_OPS["grpo_impl"] = fl._guarded(_grpo_impl)


def fused_linear_grpo_loss(
    hidden, weight, targets, *,
    mask, advantages, old_logps,
    loss_type = "grpo",
    bias = None,
    ref_logps = None, beta = 0.0, use_bias_correction_kl = False,
    epsilon_low = 0.2, epsilon_high = 0.2, delta = None,
    sapo_temperature_pos = 1.0, sapo_temperature_neg = 1.05,
    importance_sampling_ratio = None,
    entropy_coef = 0.0,
    num_items_in_batch = None, max_completion_length = None,
    gradient_accumulation_steps = 1, steps_per_generation = None, num_processes = 1, training = True,
    temperature = 1.0,
    logit_scale_multiply = 0.0, logit_scale_divide = 0.0, logit_softcapping = 0.0,
    scaling = None,
    rows_per_chunk = None,
    fp32_head_grad = None,
    token_weights = None, entropy_weights = None,
    return_entropy = True,
):
    """TRL GRPO loss on hidden [B, T, H]; logps/entropy are metrics, the loss carries the gradient;
    UNSLOTH_FUSED_LINEAR_GRPO_FWD_GRAD=0 builds it from fused_linear_logprobs plus torch.
    return_entropy=False with no entropy term (entropy_coef 0, entropy_weights None) and temperature 1 skips the
    entropy work and returns None for it; loss, logps and gradients are unchanged. Other temperatures keep it: the
    entropy-free kernel contracts x * inv_t into an FMA differently, moving logps by 1 ulp."""
    if loss_type not in _KIND:
        raise ValueError(f"Unsloth: GRPO loss type {loss_type} has no forward gradient.")
    device = weight.device
    B, T = mask.shape
    adv = advantages.to(device = device, dtype = torch.float32)
    adv = (adv.reshape(B, 1) if adv.numel() == B else adv.reshape(B, T)).expand(B, T)
    skip_ent = not return_entropy and entropy_weights is None and not entropy_coef and float(temperature) == 1.0
    w_tok, e_tok = grpo_token_weights(mask.to(device), loss_type, num_items_in_batch = num_items_in_batch,
                                      max_completion_length = max_completion_length,
                                      gradient_accumulation_steps = gradient_accumulation_steps,
                                      steps_per_generation = steps_per_generation, num_processes = num_processes,
                                      entropy_coef = entropy_coef, training = training) \
        if token_weights is None else (None, None)
    if token_weights is not None:
        w_tok = token_weights.to(device = device, dtype = torch.float32).reshape(B, T)
    if skip_ent:
        e_tok = None
    elif entropy_weights is not None:
        e_tok = entropy_weights.to(device = device, dtype = torch.float32).reshape(B, T)
    elif e_tok is None:
        # Given policy weights: only the entropy term is missing, so the policy normaliser is not rebuilt.
        e_tok = _entropy_token_weights(mask.to(device), entropy_coef, gradient_accumulation_steps, training)
    old = old_logps.to(device = device, dtype = torch.float32).reshape(B, T) if old_logps is not None else None
    ref = ref_logps.to(device = device, dtype = torch.float32).reshape(B, T) if beta != 0.0 else None
    isr = None
    if importance_sampling_ratio is not None:
        isr = importance_sampling_ratio.to(device = device, dtype = torch.float32)
        isr = (isr.reshape(B, 1) if isr.numel() == B else isr.reshape(B, T)).expand(B, T)
    kind = _KIND[loss_type]
    args = (float(epsilon_low), float(epsilon_high), float(delta) if delta is not None else math.inf, float(beta), float(sapo_temperature_pos),
            float(sapo_temperature_neg), bool(use_bias_correction_kl))
    if not GRPO_FWD_GRAD:
        lp, en = fl.fused_linear_logprobs(hidden, weight, targets, bias = bias, temperature = temperature,
                                          logit_scale_multiply = logit_scale_multiply,
                                          logit_scale_divide = logit_scale_divide,
                                          logit_softcapping = logit_softcapping, return_entropy = True,
                                          entropy_requires_grad = bool(entropy_coef) or entropy_weights is not None,
                                          rows_per_chunk = rows_per_chunk) if not skip_ent else \
            (fl.fused_linear_logprobs(hidden, weight, targets, bias = bias, temperature = temperature,
                                      logit_scale_multiply = logit_scale_multiply,
                                      logit_scale_divide = logit_scale_divide, logit_softcapping = logit_softcapping,
                                      rows_per_chunk = rows_per_chunk), None)
        lp = lp.reshape(B, T).float()
        en = en.reshape(B, T).float() if en is not None else None
        # Zero masked tokens first so an overflowed exp on padding cannot make the loss NaN.
        live = mask.to(device = device, dtype = torch.bool).reshape(B, T)
        z = lambda x: torch.where(live, x, torch.zeros_like(x)) if x is not None else None  # noqa: E731
        ell, _ = _token_terms(z(lp), adv, z(old), z(ref), z(isr), kind, *args)
        if skip_ent:
            return (ell * w_tok).sum(), lp.detach(), None
        loss = (ell * w_tok).sum() + (en * e_tok).sum()
        return loss, lp.detach(), en.detach()
    f32 = dict(device = device, dtype = torch.float32)
    if scaling is None:
        scaling = torch.ones((), **f32)
    else:
        scaling = torch.as_tensor(scaling).to(**f32).reshape(())
        scaling = torch.where(scaling == 0, torch.ones_like(scaling), scaling)
    grad_on = torch.is_grad_enabled()
    need_h = grad_on and hidden.requires_grad
    need_w = grad_on and weight.requires_grad
    need_b = grad_on and bias is not None and bias.requires_grad
    bias2 = fl._head_bias(bias, weight)
    empty = torch.empty(0, **f32)
    flat = lambda x: x.reshape(-1).contiguous() if x is not None else empty  # noqa: E731
    loss, lp, en, _, _, _ = getattr(torch.ops.unsloth_zoo, _OP)(
        hidden.reshape(-1, hidden.shape[-1]).to(device), weight, bias2, targets.reshape(-1).to(device),
        mask.reshape(-1).to(device = device, dtype = torch.bool), flat(adv), flat(old), flat(ref), flat(isr),
        flat(w_tok), flat(e_tok), scaling, kind, *args, float(temperature), float(logit_scale_multiply or 0.0),
        float(logit_scale_divide or 0.0), float(logit_softcapping or 0.0), fl._compute_dtype(hidden, weight),
        need_h, need_w, need_b, int(rows_per_chunk or 0),
        GRPO_FP32_HEAD_GRAD if fp32_head_grad is None else bool(fp32_head_grad),
    )
    return loss, lp.reshape(B, T), (None if skip_ent else en.reshape(B, T))
