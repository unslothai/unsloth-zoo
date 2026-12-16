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

"""HF-call-convention adapter for unsloth_fused_ce_loss.

The fused kernel takes hidden_states + lm_head.weight directly, skipping the
lm_head matmul and fp32 logits materialisation the HF template does before
`self.loss_function(...)`. `EMPTY_LOGITS` is the 0-element sentinel for the
`logits=` return field.
"""

from __future__ import annotations

__all__ = [
    "EMPTY_LOGITS",
    "lm_head_fake_quantize",
    "lm_head_input",
    "lm_head_needs_module_forward",
    "lm_head_weight_meta",
    "unsloth_fused_lm_head_loss",
]

import inspect
import sys

import torch

from . import cross_entropy_loss as _ce
from .cross_entropy_loss import lm_head_needs_module_forward, unsloth_fsdp_unshard, unsloth_fused_ce_loss
from .packed_head import lm_head_weight_meta, packed_lm_head


EMPTY_LOGITS = torch.empty(0)

# Kwargs the fused CE reads; extras (HF output_attentions / output_hidden_states) make _use_chunked_ce refuse the kernel.
_KERNEL_KWARGS = frozenset(_ce._FUSED_LINEAR_CE_KWARGS) | frozenset(("n_chunks",)) | frozenset(
    inspect.signature(_ce.unsloth_fused_ce_loss).parameters
) - frozenset(("trainer", "hidden_states", "lm_head_weight", "lm_head_bias", "labels", "n_items", "shift_labels",
               "lm_head_module", "kwargs"))


def lm_head_on_old_cuda_arch(weight):
    """Replaced by unsloth_zoo.compiler.lm_head_on_old_cuda_arch, which owns the pre-Turing card set."""
    return False


def lm_head_input(hidden_states, lm_head):
    """The logits head input in the head's floating dtype. Gemma 3 on float16 GPUs ends its decoder in a
    float16 RMSNorm while a full finetune keeps lm_head in float32, so a plain forward outside autocast raised
    `expected mat1 and mat2 to have the same dtype`. Under autocast F.linear recasts both operands itself, so the
    input passes as is there (a cast first would add a copy and could round twice); other heads pass as is."""
    # The module that runs: a ModulesToSaveWrapper's active saved copy (upcast apart from original_module), else the
    # resident base weight, since a TrainableTokensWrapper's .weight builds the merged [V, H] weight and a packed head
    # decodes on .weight (it casts in its own forward).
    base = _active_saved_module(lm_head)
    if base is None:
        base = getattr(lm_head, "original_module", None)
    base = lm_head if base is None else base
    while getattr(base, "base_layer", None) is not None:
        base = base.base_layer
    weight = None if packed_lm_head(base) is not None else getattr(base, "weight", None)
    if (
        weight is None
        or not isinstance(hidden_states, torch.Tensor)
        or type(weight) not in (torch.Tensor, torch.nn.Parameter)
        or hidden_states.dtype == weight.dtype
        or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not hidden_states.is_floating_point()
        or _autocast_enabled(hidden_states.device.type)
    ):
        return hidden_states
    return hidden_states.to(weight.dtype)


def _active_saved_module(lm_head):
    saved = getattr(lm_head, "modules_to_save", None)
    if not isinstance(saved, torch.nn.ModuleDict) or getattr(lm_head, "disable_adapters", False):
        return None
    active = getattr(lm_head, "active_adapters", None) or ()
    for name in [active] if isinstance(active, str) else active:
        if name in saved:
            return saved[name]
    return None


def _autocast_enabled(device_type):
    try:
        return torch.is_autocast_enabled(device_type)
    except (TypeError, RuntimeError):  # torch < 2.4 has no device argument; meta and other devices refuse it
        return torch.is_autocast_enabled() if device_type == "cuda" else False


def lm_head_fake_quantize(lm_head, hidden_states):
    """(hidden_states, weight) after the TorchAO QAT QDQ that lm_head.forward() applies and fused CE skips.
    A head the loss scores through its own forward (lm_head_needs_module_forward) gets raw activations and None."""
    if type(lm_head) is torch.nn.Linear:
        return hidden_states, lm_head.weight
    if lm_head_needs_module_forward(lm_head):
        # Module heads fake-quantize; .weight would build a merged [V, H] weight for nothing.
        return hidden_states, None
    weight = lm_head.weight
    activation_fake_quantizer = getattr(lm_head, "activation_fake_quantizer", None)
    if activation_fake_quantizer is not None:
        hidden_states = activation_fake_quantizer(hidden_states)
    weight_fake_quantizer = getattr(lm_head, "weight_fake_quantizer", None)
    if weight_fake_quantizer is not None:
        weight = weight_fake_quantizer(weight)
    return hidden_states, weight


def _vocab_parallel_loss(lm_head, hidden_states, target, n_items, do_shift, kwargs):
    """Vocab-parallel lm_head uses its own CE: the fused kernel would read a DTensor shard as the whole head."""
    if not getattr(lm_head, "_unsloth_vocab_parallel", False):
        return None
    tp_native = sys.modules.get("unsloth.models.tp_native")
    active = getattr(tp_native, "vocab_parallel_active", None)
    if active is None or not active(lm_head):
        return None
    if kwargs.get("logits_bias", None) is not None:
        raise NotImplementedError("Unsloth: a vocab-parallel lm_head cannot add logits_bias; leave it replicated.")
    loss = tp_native.vocab_parallel_cross_entropy(
        lm_head,
        hidden_states,
        target,
        n_items = n_items,
        logit_softcapping = kwargs.get("logit_softcapping", None) or 0,
        logit_scale_multiply = kwargs.get("logit_scale_multiply", None) or 0,
        logit_scale_divide = kwargs.get("logit_scale_divide", None) or 0,
        shift = do_shift,
    )
    return loss.clone() if isinstance(loss, torch.Tensor) else loss


def unsloth_fused_lm_head_loss(
    hidden_states,
    lm_head,
    labels,
    vocab_size=None,
    **kwargs,
):
    """Replacement for the canonical `self.loss_function(logits=..., labels=...,
    vocab_size=..., **kwargs)` call site, routing through the chunked fused CE
    kernel without materialising fp32 logits.

    Args:
        hidden_states: tensor that was about to be fed into `self.lm_head`.
        lm_head: the lm_head Linear module; weight + bias pulled off it.
        labels: integer label tensor.
        vocab_size: ignored; kernel reads it from `lm_head.weight.shape[0]`.
        **kwargs: forwarded to the kernel. `num_items_in_batch` is renamed to
            `n_items`; also accepts `logit_scale_multiply`, `logit_scale_divide`,
            `logit_softcapping`, `logits_bias` (an extra vocab bias added after the
            head), plus extras the original loss_function ignored.
    """
    n_items = kwargs.pop("num_items_in_batch", None)
    if n_items is None:
        n_items = kwargs.pop("n_items", None)
    else:
        kwargs.pop("n_items", None)
    # vocab_size is read from lm_head_weight.shape[0]; drop the keyword.
    kwargs.pop("vocab_size", None)
    # Caller may pass a pre-shifted target (e.g. trl padding_free + packing
    # gives shift_labels=<tensor>); route it through with shift_labels=False.
    shift_labels_kw = kwargs.pop("shift_labels", None)
    pre_shifted_tensor = (
        shift_labels_kw is not None and not isinstance(shift_labels_kw, bool)
    )
    if pre_shifted_tensor:
        target = shift_labels_kw
        do_shift = False
    elif shift_labels_kw is False:
        target = labels
        do_shift = False
    else:
        target = labels
        do_shift = True

    vocab_parallel = _vocab_parallel_loss(lm_head, hidden_states, target, n_items, do_shift, kwargs)
    if vocab_parallel is not None:
        return vocab_parallel

    # fp16: grads are computed in the forward and underflow without the loss scale (#3529).
    accelerator_scaler = kwargs.pop("accelerator_scaler", None)
    if kwargs.get("scaling", None) is None and accelerator_scaler is not None:
        kwargs["scaling"] = accelerator_scaler

    kwargs = {k: v for k, v in kwargs.items() if k in _KERNEL_KWARGS}

    unsloth_fsdp_unshard(lm_head)
    # A head on a pre-Turing card skips Inductor. Asked after unshard: FSDP2 CPUOffloadPolicy keeps
    # the shard on CPU until then.
    if kwargs.get("torch_compile", True) and lm_head_on_old_cuda_arch(lm_head_weight_meta(lm_head)):
        kwargs["torch_compile"] = False
    hidden_states, weight = lm_head_fake_quantize(lm_head, hidden_states)
    loss = unsloth_fused_ce_loss(
        trainer        = None,
        hidden_states  = hidden_states,
        lm_head_weight = weight,
        lm_head_bias   = getattr(lm_head, "bias", None),
        labels         = target,
        n_items        = n_items,
        shift_labels   = do_shift,
        lm_head_module = lm_head,
        **kwargs,
    )
    # The autograd.Function output is a view; MoE forwards then do an in-place
    # loss += aux_loss, which autograd rejects. Return a non-view tensor.
    if isinstance(loss, torch.Tensor):
        loss = loss.clone()
    return loss
