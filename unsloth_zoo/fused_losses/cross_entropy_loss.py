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

__all__ = [
    "unsloth_fused_ce_loss",
    "apply_autograd_function",
    "compute_fused_ce_loss",
    "unsloth_count_aware_cross_entropy",
    "unsloth_loss_count_kwargs",
    "unsloth_fsdp_unshard",
    "unsloth_zero3_partitioned",
    "unsloth_zero3_gathered",
    "unsloth_label_smoothing_override",
    "lm_head_needs_module_forward",
    "trainable_tokens_head_parts",
]

import torch
from typing import Optional, Tuple, Callable, Dict
import inspect
import weakref
import functools
import math
import os
import sys
import contextlib
import threading
from unsloth_zoo.temporary_patches.common import UNSLOTH_ENABLE_LOGGING, UNSLOTH_COMPILE_DISABLE, torch_compile_options, logger
from unsloth_zoo.temporary_patches.common import CHUNK_ALIGN_ROWS, chunk_row_bounds
from unsloth_zoo.device_type import DEVICE_TYPE
from unsloth_zoo.fused_losses import chunked_logprob as _chunked_logprob
from unsloth_zoo.fused_losses.stable_softmax import smoothed_nll, cross_entropy_rows
from unsloth_zoo.fused_losses.packed_head import (
    lm_head_weight_meta, packed_head_ce_loss, packed_head_supports, packed_lm_head, _scale_grad,
)
        

# Not F.linear: ZeRO-3 patches it process wide, giving a zero lm_head grad under compile + grad_and_value.
_aten_linear = torch._C._nn.linear
TARGET_GB = os.environ.get("UNSLOTH_CE_LOSS_TARGET_GB", None)
N_CHUNKS = os.environ.get("UNSLOTH_CE_LOSS_N_CHUNKS", None)
# Opt-in: accumulate a trainable lm_head weight grad across chunks in float32 (one extra fp32 copy of the head); the bias grad is always float32.
FP32_HEAD_GRAD = os.environ.get("UNSLOTH_CE_FP32_HEAD_GRAD", "0") == "1"
_HALF_DTYPES = (torch.float16, torch.bfloat16)

# Register grad_and_value_impl in trace_rules: grad_impl alone can raise GB0149 (functorch).
try:
    from torch._dynamo.trace_rules import manual_torch_name_rule_map as _trace_map
    from torch._dynamo.variables.higher_order_ops import FunctorchHigherOrderVariable as _FHOV
    _key = "torch._functorch.eager_transforms.grad_and_value_impl"
    if _key not in _trace_map:
        _trace_map[_key] = _FHOV
        torch._dynamo.trace_rules.get_torch_obj_rule_map.cache_clear()
except Exception:
    pass

# Module-level flag: None = untested, True = works, False = skip compile.
_FUSED_CE_COMPILE_DISABLED = os.environ.get("UNSLOTH_FUSED_CE_COMPILE_DISABLE", "0") == "1"
_FUSED_CE_COMPILE_SUPPORTED = None if not _FUSED_CE_COMPILE_DISABLED else False


def _is_out_of_memory(error):
    # BackendCompilerFailed / InductorError keep an OOM raised while compiling as inner_exception.
    return isinstance(error, torch.OutOfMemoryError) or isinstance(
        getattr(error, "inner_exception", None), torch.OutOfMemoryError
    )

@functools.cache
def _get_mapping(autograd):
    parameters = inspect.signature(getattr(autograd, "forward")).parameters
    parameters = dict(parameters)
    parameters.pop("ctx", None)
    return tuple(parameters.keys()), tuple([x.default for x in parameters.values()])
pass

def _nonzero_count(n_items):
    """0 -> 1 so an all-masked batch gives loss 0, not 0 / 0."""
    if torch.is_tensor(n_items):
        return torch.where(n_items == 0, torch.ones_like(n_items), n_items)
    return n_items if n_items != 0 else 1
pass

@torch.compiler.disable
def _fsdp_unshard(module):
    module.unshard()
pass

def unsloth_fsdp_unshard(module):
    # All Unsloth Zoo code licensed under LGPLv3
    """All-gather an FSDP2-sharded module (lm_head) whose weight the fused losses read without calling it.

    FSDP2 unshards in the module's pre-forward hook, which never fires here; accelerate shards an
    untied lm_head in its own group, so the weight would reach the matmul as a DTensor (unsloth-zoo#1751).
    Traceable unless an FSDP2 unit is found, so compiled non-FSDP forwards keep one graph.
    """
    if module is None or not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return
    # fully_shard lives here, so no FSDP2 unit can exist before this module was imported.
    FSDPModule = getattr(sys.modules.get("torch.distributed.fsdp"), "FSDPModule", None)
    if FSDPModule is None:
        return
    for submodule in module.modules():
        if isinstance(submodule, FSDPModule):
            # No-op once unsharded; post-backward reshards it and reduce-scatters its gradient.
            _fsdp_unshard(submodule)
pass

def unsloth_zero3_partitioned(tensor):
    # All Unsloth Zoo code licensed under LGPLv3
    """True for a DeepSpeed ZeRO-3 parameter that may be a released placeholder outside its module's forward."""
    if tensor is None or not hasattr(tensor, "ds_id") or not hasattr(tensor, "ds_status"):
        return False
    if not getattr(tensor, "ds_persist", False):
        return True
    # Persistent params can still be released (cache partitioning).
    status = getattr(tensor.ds_status, "name", tensor.ds_status)
    return status != "AVAILABLE"
pass

def unsloth_zero3_gathered(tensor):
    # All Unsloth Zoo code licensed under LGPLv3
    """Detached gathered copy of a ZeRO-3 param (collective: all ranks call it); no grad, so trainable heads are refused."""
    if not unsloth_zero3_partitioned(tensor):
        return tensor
    if tensor.requires_grad and torch.is_grad_enabled():
        raise NotImplementedError(
            "Unsloth: the output head (lm_head) is trainable under DeepSpeed ZeRO-3, and the GRPO "
            "scoring head reads it outside the model forward, so its gradient cannot reach ZeRO-3. "
            "Freeze lm_head (do not list it in modules_to_save), or use ZeRO-2 / FSDP2."
        )
    import deepspeed
    with deepspeed.zero.GatheredParameters([tensor], modifier_rank = None):
        return tensor.data.detach().clone()
pass

def apply_autograd_function(autograd, mapping):
    parameters, defaults = _get_mapping(autograd)
    return getattr(autograd, "apply")(*(
        mapping.get(old_key, default) \
        for old_key, default in zip(parameters, defaults)
    ))
pass

def compute_fused_ce_loss(
    hidden_states  : torch.Tensor,
    lm_head_weight : torch.Tensor,
    lm_head_bias   : Optional[torch.Tensor],
    labels         : torch.Tensor,
    n_items        : Optional[torch.Tensor] = None,
    scaling        : Optional[float] = None,
    shift_labels   : bool = True,
    **kwargs,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor,],]:
    """
    Computes cross_entropy_loss(X @ W + b, labels)
    * shift_labels does hidden_states[..., :-1] and labels[..., 1:]
    * If n_items is not given, does mean(ce_loss), otherwise sum(ce_loss)/n_items
    * Allows scaling factor from mixed precision fp16, fp8
    * Upcasts to float32 and allows kwargs to have:
    1) logit_scale_multiply (X = X * logit_scale_multiply)
    2) logit_scale_divide   (X = X / logit_scale_divide)
    3) logit_softcapping    (X = tanh(X / logit_softcapping) * logit_softcapping)
    4) ignore_index         (passed to F.cross_entropy; defaults to -100)
    5) label_smoothing      (passed to F.cross_entropy; defaults to 0.0)
    6) logits_bias          (X = X + logits_bias, right after the head; no gradient)
    """
    ignore_index = int(kwargs.get("ignore_index", -100))
    device = lm_head_weight.device
    if shift_labels:
        _labels = torch.empty_like(labels, device = device)
        _labels[..., :-1] = labels[..., 1:]
        _labels[..., -1] = ignore_index
        labels = _labels
    pass

    logits = _aten_linear(
        hidden_states.to(dtype = lm_head_weight.dtype, device = device),
        lm_head_weight,
        lm_head_bias,
    )
    loss = _logits_ce_loss(logits, labels, n_items, kwargs)
    # Scale loss if needed for mixed precision training
    scaled_loss = loss * scaling if scaling is not None else loss
    # Must add .loss.detach otherwise autograd uses 2x VRAM
    return scaled_loss, (loss.detach(),)
pass


def _logits_ce_loss(logits, labels, n_items, kwargs):
    """compute_fused_ce_loss after the head projection: vocab bias, logit transforms in the logits' dtype, then a
    stable fp32 (smoothed) nll summed over labelled rows / n_items (else the labelled token count)."""
    ignore_index = int(kwargs.get("ignore_index", -100))
    # As fused_linear_cross_entropy: None is no smoothing, anything outside [0, 1] is rejected.
    label_smoothing = float(kwargs.get("label_smoothing", 0.0) or 0.0)
    if not 0.0 <= label_smoothing <= 1.0:
        raise ValueError(f"Unsloth: label_smoothing must be between 0.0 and 1.0, got {label_smoothing}.")
    device = logits.device
    # Extra vocab bias added after the head (Bart `final_logits_bias`), with the stock dtype promotion.
    logits_bias = kwargs.get("logits_bias", None)
    if logits_bias is not None:
        # Promote before the add: torch 2.7 inductor folds a bare add into a mixed dtype addmm under autocast.
        logits_bias = logits_bias.to(device = device)
        logits = logits.to(torch.promote_types(logits.dtype, logits_bias.dtype)) + logits_bias
    vocab_size = logits.shape[-1]

    logit_scale_multiply = kwargs.get("logit_scale_multiply", None)
    logit_scale_divide = kwargs.get("logit_scale_divide", None)
    logit_softcapping = kwargs.get("logit_softcapping", None)
    if logit_scale_multiply != 0 and logit_scale_multiply is not None:
        logits = logits * logit_scale_multiply
    if logit_scale_divide != 0 and logit_scale_divide is not None:
        logits = logits / logit_scale_divide
    if logit_softcapping != 0 and logit_softcapping is not None:
        logits = logits / logit_softcapping
        logits = torch.tanh(logits)
        logits = logits * logit_softcapping

    # sum / n_items, else sum / labelled tokens (the stock mean); not F.cross_entropy, which collapses.
    target = labels.view(-1).to(device).contiguous()
    keep = target != ignore_index
    nll = smoothed_nll(
        logits.view(-1, vocab_size).float().contiguous(),
        torch.where(keep, target, torch.zeros_like(target)),
        label_smoothing,
    )
    loss = torch.where(keep, nll, torch.zeros_like(nll)).sum()
    return loss / _nonzero_count(n_items if n_items is not None else (target != ignore_index).sum())
pass


# Per (token x vocab) element over the whole eager chain: bf16 logits + fp32 upcast + saved log_softmax + backward grad
# = 14 bytes, 16 under softcapping; logits alone = 4.
_CE_BYTES_PER_LOGIT = 16.0

# Cap the per-chunk target: on very large GPUs half the free pool rounds to a single chunk, materializing full float32 logits and dominating peak memory.
_CE_TARGET_GB_CAP = 4.0


def _free_target_gb(device = None):
    """Half the memory actually available on `device` (None = current device), capped.

    `_default_target_gb` already answers this for every backend the zoo supports, and it
    answers it for the reason this needed: it checks `is_available()` before asking a device
    how much memory it has, and budgets CPU, MPS and other unified-memory backends from host
    RAM. `DEVICE_TYPE` is legitimately "cpu" or "mlx", and on a torch built without CUDA
    `mem_get_info` does not return a number, it raises "Torch not compiled with CUDA enabled".
    That query sat under the ordinary forward, so a CPU or Apple Silicon run died inside a
    memory lookup rather than on anything it was computing.

    Reused rather than reimplemented: a second copy that measured something different would be
    the same bug again, one module over.
    """

    # Absolute import: relative imports break remote-code saves via dynamic_module_utils.
    from unsloth_zoo.memory_budget import _default_target_gb  # noqa: PLC0415  (avoids an import cycle)

    return min(_default_target_gb(device), _CE_TARGET_GB_CAP)


@functools.cache
def _measured_target_gb(device = None):
    # Read once per device: a per-call reading costs a host query and a graph break each forward.
    return _free_target_gb(device)


@functools.cache
def _get_chunk_multiplier(vocab_size, target_gb = None, fixed_gb = 0.0, device = None):
    """Chunk multiplier sized to fit target max memory usage."""
    if target_gb is None:
        target_gb = _measured_target_gb(device)
    pass

    # Prevent ZeroDivisionError when GPU memory is exhausted
    if target_gb <= 1e-9: # Use a small epsilon for float comparison
        raise RuntimeError("Unsloth: No or negligible GPU memory available for fused cross entropy.")

    # Unchunkable allocations share the budget; if they alone exceed the target no chunk count helps, so keep the full budget.
    if 0.0 < fixed_gb < target_gb:
        target_gb = target_gb - fixed_gb
    pass

    multiplier = (vocab_size * _CE_BYTES_PER_LOGIT / 1024 / 1024 / 1024) / (target_gb)
    multiplier = multiplier / 4 # Output only multiples of 4
    return multiplier
pass
_clear_chunk_multipliers = _get_chunk_multiplier.cache_clear
def _clear_chunk_budget_caches():
    _clear_chunk_multipliers()
    _measured_target_gb.cache_clear()
pass
_get_chunk_multiplier.cache_clear = _clear_chunk_budget_caches
_get_explicit_chunk_multiplier = _get_chunk_multiplier

def get_chunk_size(bsz, qlen, vocab_size, target_gb = None, fixed_gb = 0.0, device = None):
    """Number of chunks that fits the target max memory usage."""
    if target_gb is None:
        multiplier = _get_chunk_multiplier(vocab_size, None, fixed_gb, device)
    else:
        multiplier = _get_explicit_chunk_multiplier(vocab_size, target_gb, fixed_gb)
    n_splits = (bsz*qlen) * multiplier
    # n_splits * 4 == (chunk transient GiB) / target; round UP, since nearest rounding (round(0.5) gives 0) collapses a large transient into one uncapped chunk.
    exact = n_splits * 4
    if exact <= 1.0 + 1e-9:
        return 1
    n_chunks = math.ceil(exact / 4 - 1e-9) * 4
    return min(n_chunks, bsz*qlen)
pass

class UnslothFusedLoss(torch.autograd.Function):
    _scaling_zero_logged = False

    @staticmethod
    def forward(
        ctx,
        loss_function  : Callable,
        hidden_states  : torch.Tensor,
        lm_head_weight : torch.Tensor,
        lm_head_bias   : Optional[torch.Tensor],
        labels         : torch.Tensor,
        mask           : Optional[torch.Tensor] = None,
        n_items        : Optional[torch.Tensor] = None,
        scaling        : Optional[float] = None,
        shift_labels   : Optional[bool] = True,
        target_gb      : Optional[int] = None,
        torch_compile  : Optional[bool] = True,
        overwrite      : Optional[bool] = False,
        extra_kwargs   : Optional[Dict] = None,
        compute_gradients : bool = True,
    ):
        """
        Computes chunked fused loss_function(chunk(X) @ W + b, chunk(labels))
        * If n_items is not given, does mean(loss), otherwise sum(loss)/n_items
        * shift_labels does hidden_states[..., :-1] and labels[..., 1:]
        * Allows scaling factor from mixed precision fp16, fp8
        * target_gb specifies the max GB memory the fused loss can use - default detects VRAM left
        * overwrite allows hidden_states to be overwritten with gradients
        * Place extra args in extra_kwargs which will be passed to (loss_function)
        """
        device = lm_head_weight.device
        if extra_kwargs is None: extra_kwargs = {}
        # A float scale is value-guarded (recompile per GradScaler step); a 0-dim float32 tensor gives the same product.
        chunk_scaling = scaling
        if scaling is not None and not torch.is_tensor(scaling):
            chunk_scaling = torch.full((), float(scaling), dtype = torch.float32, device = device)
        # Thread ignore_index through label-shift and the inner CE call.
        ignore_index = int(extra_kwargs.get("ignore_index", -100))

        if shift_labels:
            _labels = torch.empty_like(labels, device = device)
            _labels[..., :-1] = labels[..., 1:]
            if mask is not None:
                mask = mask.to(device = device)
                _labels[..., :-1][mask[..., 1:] == 0] = ignore_index
            pass
            _labels[..., -1] = ignore_index
            _labels = _labels.view(-1)
            labels = _labels
        else:
            # Caller already shifted (e.g. trl padding_free passes shift_labels=<tensor>); flatten so chunking aligns with hidden_states.reshape(-1, hd).
            labels = labels.contiguous().view(-1).to(device = device)
        pass

        divisor = n_items if n_items is not None else (labels != ignore_index).sum()
        if not torch.is_tensor(divisor):
            # torch.full is a fill kernel; torch.tensor(..., device = cuda) is a blocking H2D copy.
            divisor = torch.full((), divisor, dtype = torch.float32, device = device)
        # Counteract DataParallel having multiple items since it does scatter & gather
        if divisor.numel() != 1: divisor = divisor.ravel()[0]
        divisor = _nonzero_count(divisor.to(dtype = torch.float32, device = device))
        lm_head_requires_grad = lm_head_weight is not None and lm_head_weight.requires_grad
        lm_head_bias_requires_grad = lm_head_bias is not None and lm_head_bias.requires_grad
        vocab_size = lm_head_weight.shape[0]

        grad_inputs = None
        if compute_gradients:
            # contiguous_format: empty_like would keep a transposed hidden view's strides and break grad_inputs.view(-1, hd).
            if overwrite and hidden_states.is_contiguous():
                grad_inputs = hidden_states
            else:
                overwrite = False
                grad_inputs = torch.empty_like(hidden_states, device = device, memory_format = torch.contiguous_format)
        # Summing per-chunk half precision grads in half rounds once per chunk; at 16 chunks the bias grad is 2-15x further from an fp64 oracle than unfused.
        grad_lm_head = torch.zeros_like(
            lm_head_weight, device = device,
            dtype = torch.float32 if FP32_HEAD_GRAD and lm_head_weight.dtype in _HALF_DTYPES else None,
        ) if compute_gradients and lm_head_requires_grad else None
        grad_lm_head_bias = torch.zeros_like(
            lm_head_bias, device = device,
            dtype = torch.float32 if lm_head_bias.dtype in _HALF_DTYPES else None,
        ) if compute_gradients and lm_head_bias_requires_grad else None

        bsz, qlen, hd = hidden_states.shape
        # 0-dim, not a [0] view: MoE forwards on transformers 4.x add their aux loss in place.
        accumulated_loss = torch.zeros((), device = device)
        if "n_chunks" in extra_kwargs:
            n_chunks = extra_kwargs.pop("n_chunks")
        else:
            # Memory no chunk count can shrink: under overwrite grad_inputs aliases hidden_states, and the head gradient counts twice (per chunk).
            fixed_bytes = 0
            if grad_inputs is not None and not overwrite:
                fixed_bytes += grad_inputs.numel() * grad_inputs.element_size()
            if grad_lm_head is not None:
                fixed_bytes += 2 * grad_lm_head.numel() * grad_lm_head.element_size()
            if grad_lm_head_bias is not None:
                fixed_bytes += 2 * grad_lm_head_bias.numel() * grad_lm_head_bias.element_size()
            n_chunks = get_chunk_size(
                bsz, qlen, vocab_size, target_gb = target_gb,
                fixed_gb = fixed_bytes / 1024 / 1024 / 1024,
                device = device,
            )
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Fused CE Loss [bsz={bsz}][qlen={qlen}][vocab_size={vocab_size}][n_chunks={n_chunks}]")
        bounds = chunk_row_bounds(bsz * qlen, n_chunks, align = CHUNK_ALIGN_ROWS)
        if bounds is not None:
            ranges = list(zip(bounds[:-1], bounds[1:]))
            _flat_states = hidden_states.reshape(-1, hd)
            __shift_labels = [labels[a:b]       for a, b in ranges]
            __shift_states = [_flat_states[a:b] for a, b in ranges]
            if compute_gradients:
                _flat_grads = grad_inputs.view(-1, hd)
                __grad_inputs = [_flat_grads[a:b] for a, b in ranges]
        else:
            __shift_labels = torch.chunk(labels,                     n_chunks, dim = 0)
            __shift_states = torch.chunk(hidden_states.reshape(-1, hd), n_chunks, dim = 0)
            if compute_gradients:
                __grad_inputs = torch.chunk(grad_inputs.view(-1, hd), n_chunks, dim = 0)
        if not compute_gradients:
            __grad_inputs = (None,) * len(__shift_states)

        def accumulate_chunk(
            n_chunks,
            grad_inputs_j,
            grad_lm_head,
            grad_lm_head_bias,
            hidden_states_j,
            lm_head_weight,
            lm_head_bias,
            labels_j,
            divisor = None,
            scaling = None,
            shift_labels = False,
            **kwargs,
        ):
            if not compute_gradients:
                chunk_loss, (unscaled_loss,) = loss_function(
                    hidden_states_j,
                    lm_head_weight,
                    lm_head_bias,
                    labels_j,
                    divisor,
                    scaling,
                    False,
                    **kwargs,
                )
            elif lm_head_requires_grad and lm_head_bias_requires_grad:
                (chunk_grad_input, chunk_grad_lm_head, chunk_grad_lm_head_bias,), \
                (chunk_loss, (unscaled_loss,)) = \
                torch.func.grad_and_value(
                    loss_function,
                    argnums = (0, 1, 2,),
                    has_aux = True,
                )(
                    hidden_states_j,
                    lm_head_weight,
                    lm_head_bias,
                    labels_j,
                    divisor,
                    scaling,
                    False, # Outer pre-shifted (or caller did); inner skips
                    **kwargs,
                )
                grad_lm_head.add_(chunk_grad_lm_head)
                grad_lm_head_bias.add_(chunk_grad_lm_head_bias)
            elif lm_head_requires_grad:
                (chunk_grad_input, chunk_grad_lm_head,), \
                (chunk_loss, (unscaled_loss,)) = torch.func.grad_and_value(
                    loss_function,
                    argnums = (0, 1,),
                    has_aux = True,
                )(
                    hidden_states_j,
                    lm_head_weight,
                    lm_head_bias,
                    labels_j,
                    divisor,
                    scaling,
                    False, # Outer pre-shifted (or caller did); inner skips
                    **kwargs,
                )
                grad_lm_head.add_(chunk_grad_lm_head)
            elif lm_head_bias_requires_grad:
                (chunk_grad_input, chunk_grad_lm_head_bias,), \
                (chunk_loss, (unscaled_loss,)) = torch.func.grad_and_value(
                    loss_function,
                    argnums = (0, 2,),
                    has_aux = True,
                )(
                    hidden_states_j,
                    lm_head_weight,
                    lm_head_bias,
                    labels_j,
                    divisor,
                    scaling,
                    False, # Outer pre-shifted (or caller did); inner skips
                    **kwargs,
                )
                grad_lm_head_bias.add_(chunk_grad_lm_head_bias)
            else:
                (chunk_grad_input,), \
                (chunk_loss, (unscaled_loss,)) = torch.func.grad_and_value(
                    loss_function,
                    argnums = (0,),
                    has_aux = True,
                )(
                    hidden_states_j,
                    lm_head_weight,
                    lm_head_bias,
                    labels_j,
                    divisor,
                    scaling,
                    False, # Outer pre-shifted (or caller did); inner skips
                    **kwargs,
                )
            pass
            accumulated_loss.add_(unscaled_loss)
            if compute_gradients:
                grad_inputs_j[:] = chunk_grad_input
        pass
        global _FUSED_CE_COMPILE_SUPPORTED
        uncompiled_accumulate_chunk = accumulate_chunk

        # UNSLOTH_COMPILE_DISABLE runs the same chunks eagerly; callers that pass no torch_compile default to True.
        if torch_compile and not UNSLOTH_COMPILE_DISABLE and _FUSED_CE_COMPILE_SUPPORTED is not False:
            try:
                accumulate_chunk = torch.compile(
                    accumulate_chunk,
                    dynamic = True,
                    fullgraph = True,
                    options = torch_compile_options,
                )
            except Exception:
                _FUSED_CE_COMPILE_SUPPORTED = False
                accumulate_chunk = uncompiled_accumulate_chunk

        if _FUSED_CE_COMPILE_SUPPORTED is None and torch_compile and \
            accumulate_chunk is not uncompiled_accumulate_chunk:

            _iter = iter(zip(__grad_inputs, __shift_states, __shift_labels))
            grad_inputs_j, hidden_states_j, labels_j = next(_iter)
            try:
                accumulate_chunk(
                    n_chunks = n_chunks,
                    grad_inputs_j = grad_inputs_j,
                    grad_lm_head = grad_lm_head,
                    grad_lm_head_bias = grad_lm_head_bias,
                    hidden_states_j = hidden_states_j,
                    lm_head_weight = lm_head_weight,
                    lm_head_bias = lm_head_bias,
                    labels_j = labels_j,
                    divisor = divisor,
                    scaling = chunk_scaling,
                    shift_labels = shift_labels,
                    **extra_kwargs,
                )
                # A loss-only graph does not prove the grad_and_value graph compiles.
                if compute_gradients: _FUSED_CE_COMPILE_SUPPORTED = True
                _probe_failed = None
            except Exception as _probe_error:
                # An OOM is transient: this call runs eager, the next probes again, no graphs dropped.
                _probe_failed = "oom" if _is_out_of_memory(_probe_error) else "error"
            if _probe_failed is not None:
                # Retried outside the except, so the failed attempt's traceback no longer pins its tensors.
                if _probe_failed == "error":
                    _FUSED_CE_COMPILE_SUPPORTED = False
                    torch._dynamo.reset()
                accumulated_loss.zero_()
                if grad_inputs is not None and not overwrite:
                    grad_inputs.zero_()
                if grad_lm_head is not None: grad_lm_head.zero_()
                if grad_lm_head_bias is not None: grad_lm_head_bias.zero_()
                accumulate_chunk = uncompiled_accumulate_chunk
                accumulate_chunk(
                    n_chunks = n_chunks,
                    grad_inputs_j = grad_inputs_j,
                    grad_lm_head = grad_lm_head,
                    grad_lm_head_bias = grad_lm_head_bias,
                    hidden_states_j = hidden_states_j,
                    lm_head_weight = lm_head_weight,
                    lm_head_bias = lm_head_bias,
                    labels_j = labels_j,
                    divisor = divisor,
                    scaling = chunk_scaling,
                    shift_labels = shift_labels,
                    **extra_kwargs,
                )
            for (grad_inputs_j, hidden_states_j, labels_j,) in _iter:
                accumulate_chunk(
                    n_chunks = n_chunks,
                    grad_inputs_j = grad_inputs_j,
                    grad_lm_head = grad_lm_head,
                    grad_lm_head_bias = grad_lm_head_bias,
                    hidden_states_j = hidden_states_j,
                    lm_head_weight = lm_head_weight,
                    lm_head_bias = lm_head_bias,
                    labels_j = labels_j,
                    divisor = divisor,
                    scaling = chunk_scaling,
                    shift_labels = shift_labels,
                    **extra_kwargs,
                )
        else:
            for (grad_inputs_j, hidden_states_j, labels_j,) in \
                zip(__grad_inputs, __shift_states, __shift_labels,):
                accumulate_chunk(
                    n_chunks = n_chunks,
                    grad_inputs_j = grad_inputs_j,
                    grad_lm_head = grad_lm_head,
                    grad_lm_head_bias = grad_lm_head_bias,
                    hidden_states_j = hidden_states_j,
                    lm_head_weight = lm_head_weight,
                    lm_head_bias = lm_head_bias,
                    labels_j = labels_j,
                    divisor = divisor,
                    scaling = chunk_scaling,
                    shift_labels = shift_labels,
                    **extra_kwargs,
                )
        pass
        if compute_gradients:
            if grad_lm_head is not None: grad_lm_head = grad_lm_head.to(lm_head_weight.dtype)
            if grad_lm_head_bias is not None: grad_lm_head_bias = grad_lm_head_bias.to(lm_head_bias.dtype)
            ctx.save_for_backward(grad_inputs, grad_lm_head, grad_lm_head_bias)
            ctx.scaling = scaling
        return accumulated_loss
    pass

    @staticmethod
    def backward(ctx, grad_output,):
        # DDP can scale grad_output by world size; normalize to expected scaling.
        scaling = ctx.scaling if ctx.scaling is not None else 1.0
        (grad_inputs, grad_lm_head, grad_lm_head_bias, ) = ctx.saved_tensors

        # Callers pass a float (GradScaler.get_scale()); a tensor scale costs one .item() sync.
        if torch.is_tensor(scaling):
            scaling = float(scaling.detach().item())

        # Scaling 0 zeroes grads (loss*scaling); unrecoverable, grad_output must be 0 or raise.
        if scaling == 0.0:
            if torch.is_tensor(grad_output):
                go_is_zero = bool(torch.all(grad_output == 0).item())
            else:
                go_is_zero = float(grad_output) == 0.0
            if not go_is_zero:
                raise RuntimeError(
                    "Fused CE loss: scaling=0 with non-zero grad_output. The "
                    "saved gradient was zeroed by scaling in the forward pass "
                    "and the unscaled gradient cannot be recovered. Likely a "
                    "misconfigured GradScaler."
                )
            if UNSLOTH_ENABLE_LOGGING and not UnslothFusedLoss._scaling_zero_logged:
                UnslothFusedLoss._scaling_zero_logged = True
                logger.info(
                    "Fused CE loss: scaling=0 with grad_output=0; returning zero "
                    "gradients. This message is logged once per process."
                )
            return (
                None, grad_inputs, grad_lm_head, grad_lm_head_bias,
                None, None, None, None, None, None, None, None, None, None,
            )

        if torch.is_tensor(grad_output):
            grad_scale = grad_output.detach().float().mean()
        else:
            grad_scale = torch.tensor(float(grad_output), device=grad_inputs.device, dtype=grad_inputs.dtype)

        scale_factor = grad_scale / scaling

        if UNSLOTH_ENABLE_LOGGING:
            if torch.is_tensor(grad_output):
                grad_scale_val = float(grad_scale.detach().cpu().item())
            else:
                grad_scale_val = float(grad_output)
            scale_factor_val = float(scale_factor.detach().cpu().item())
            if scale_factor_val == 1.0:
                torch._assert(
                    torch.all(grad_output == scaling),
                    f"Fused losses expect grad_output to be all {scaling}, but got {grad_output.ravel()[:10]}",
                )
            else:
                world_size = None
                try:
                    import torch.distributed as dist
                    if dist.is_available() and dist.is_initialized():
                        world_size = dist.get_world_size()
                except Exception:
                    world_size = None
                if world_size is not None:
                    logger.info(
                        f"Fused losses grad_output scaled by {scale_factor_val} (got {grad_scale_val}, expected {scaling} or {scaling * world_size})"
                    )
                else:
                    logger.info(
                        f"Fused losses grad_output scaled by {scale_factor_val} (got {grad_scale_val}, expected {scaling})"
                    )

        # Out-of-place mul: no version counter bump keeps retain_graph/double backward; <3 MB.
        grad_inputs = grad_inputs * scale_factor
        if grad_lm_head is not None: grad_lm_head = grad_lm_head * scale_factor
        if grad_lm_head_bias is not None: grad_lm_head_bias = grad_lm_head_bias * scale_factor

        return (None, grad_inputs, grad_lm_head, grad_lm_head_bias, None, None, None, None, None, None, None, None, None, None,)
pass

# Resolved at import: torch.compile ignores functools.cache; inspect.signature graph-breaks.
_FUSED_LOSS_PARAMETERS, _FUSED_LOSS_DEFAULTS = _get_mapping(UnslothFusedLoss)

# torch 2.11 alone traces UnslothFusedLoss into a graph that saves zero gradients (right loss, nothing trains).
_FUSED_LOSS_OPAQUE = torch.__version__.split("+")[0].split(".")[:2] == ["2", "11"]

@torch.compiler.disable
def _fused_loss_opaque(*args):
    return UnslothFusedLoss.apply(*args)

# UNSLOTH_CHUNKED_CE=0 keeps the torch.func path below for every call.
_CHUNKED_CE = os.environ.get("UNSLOTH_CHUNKED_CE", "1") != "0"
_CHUNKED_CE_KWARGS = frozenset(("ignore_index", "logit_scale_multiply", "logit_scale_divide", "logit_softcapping"))
# The fused linear kernel also implements these; UNSLOTH_FUSED_LINEAR=0 sends them back to the torch.func path.
_FUSED_LINEAR_CE_KWARGS = _CHUNKED_CE_KWARGS | frozenset(("label_smoothing", "logits_bias"))


def _use_chunked_ce(kwargs, target_gb):
    if not _CHUNKED_CE or target_gb is not None or TARGET_GB or N_CHUNKS:
        return False
    if _FUSED_CE_COMPILE_DISABLED:
        return False
    if _chunked_logprob._FUSED_LINEAR:
        return all(k in _FUSED_LINEAR_CE_KWARGS for k in kwargs)
    # Fused kernel: plain token CE only; fp32 head-gradient accumulation stays on the old path.
    if FP32_HEAD_GRAD:
        return False
    if float(kwargs.get("label_smoothing", 0.0) or 0.0) != 0.0:
        return False
    return all(k in _CHUNKED_CE_KWARGS or k == "label_smoothing" for k in kwargs)


def _scaler_scale(scaling):
    """GradScaler -> its scale as a device tensor (get_scale() is a host sync, and a graph break when compiled)."""
    if not hasattr(scaling, "get_scale"):
        return scaling
    # Attributes, not is_enabled() / get_scale(): dynamo skips torch.amp methods (graph break every step).
    enabled = getattr(scaling, "_enabled", None)
    if enabled is None and hasattr(scaling, "is_enabled"):
        enabled = scaling.is_enabled()
    if enabled is False:
        return None
    scale = getattr(scaling, "_scale", None)
    if torch.is_tensor(scale):
        return scale.detach().reshape(())
    # Step 0: scale not allocated yet.
    init = getattr(scaling, "_init_scale", None)
    return float(init) if init is not None else scaling.get_scale()


def _chunked_ce(hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels, kwargs):
    if not _chunked_logprob._FUSED_LINEAR:
        return _chunked_ce_opaque(
            hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels, kwargs,
        )
    return _chunked_ce_traced(
        hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels, kwargs,
    )


def _chunked_ce_traced(hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels,
                       kwargs):
    return _chunked_logprob.unsloth_chunked_ce_loss(
        hidden_states, lm_head_weight, lm_head_bias, labels, mask = mask, n_items = n_items,
        scaling = _scaler_scale(scaling), shift_labels = shift_labels,
        ignore_index = int(kwargs.get("ignore_index", -100)),
        logit_scale_multiply = kwargs.get("logit_scale_multiply", 0.0),
        logit_scale_divide = kwargs.get("logit_scale_divide", 0.0),
        logit_softcapping = kwargs.get("logit_softcapping", 0.0),
        label_smoothing = float(kwargs.get("label_smoothing", 0.0) or 0.0),
        logits_bias = kwargs.get("logits_bias", None),
        fp32_head_grad = FP32_HEAD_GRAD,
    )


@torch.compiler.disable
def _chunked_ce_opaque(hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels,
                       kwargs):
    return _chunked_ce_traced(
        hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels, kwargs,
    )


class _LabelSmoothingOverride:
    """Only `active` is read in traced code (no graph break when off); the rest behind torch.compiler.disable."""
    active = False
    epsilon = 0.0
    n_items = None
    engaged = 0
    owner = None  # thread that opened the block; fused CE calls on other threads are left alone

_LABEL_SMOOTHING = _LabelSmoothingOverride()


@contextlib.contextmanager
def unsloth_label_smoothing_override(epsilon, n_items):
    """Fused CE uses label_smoothing = epsilon, divided by `n_items` instead of the caller's. `engaged` counts
    applied calls (0 = caller should fall back). Not reentrant."""
    state = _LABEL_SMOOTHING
    if state.active:
        raise RuntimeError("Unsloth: unsloth_label_smoothing_override is not reentrant.")
    epsilon = float(epsilon)
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"Unsloth: label_smoothing must be between 0.0 and 1.0, got {epsilon}.")
    state.epsilon, state.n_items, state.engaged, state.owner = epsilon, n_items, 0, threading.get_ident()
    state.active = True
    try:
        yield state
    finally:
        state.active = False
        state.n_items = None
        state.owner = None


@torch.compiler.disable
def _apply_label_smoothing_override(n_items, kwargs):
    state = _LABEL_SMOOTHING
    if (
        not state.active
        or state.owner != threading.get_ident()
        or float(kwargs.get("label_smoothing", 0.0) or 0.0) != 0.0
    ):
        return n_items, kwargs
    state.engaged += 1
    return state.n_items, {**kwargs, "label_smoothing": state.epsilon}


def _adapter_containers_fully_merged(module):
    """True only when every adapter a PEFT tuner layer holds is merged into its base (forward == base_layer(x))."""
    merged = getattr(module, "merged_adapters", None) or ()
    found = False
    for layer_name in getattr(module, "adapter_layer_names", None) or ():
        container = module
        for part in layer_name.split("."):
            container = getattr(container, part, None)
        if container is None or not callable(getattr(container, "keys", None)):
            return False  # a layout this check does not know: assume live
        # Membership, not a set update: torch 2.4 Dynamo cannot trace set.update over dict keys.
        for name in container.keys():
            if name not in merged:
                return False
            found = True
    return found


def _lm_head_module_reason(lm_head):
    """Why lm_head.forward() is not `hidden @ lm_head.weight.T + bias` (a live PEFT adapter), else None.
    Conservative: anything ambiguous takes the head's own forward, which is always right, only slower."""
    for module in lm_head.modules():
        if module._forward_pre_hooks:  # torch 2.4 Dynamo cannot iterate an empty hook dict
            for hook in module._forward_pre_hooks.values():
                if getattr(getattr(hook, "func", hook), "__name__", "") == "_adapter_names_pre_forward_hook":
                    return "per-example adapter_names"
        if getattr(type(module), "adapter_layer_names", None) is None or not hasattr(module, "base_layer"):
            continue
        if getattr(module, "disable_adapters", False):
            # Merged+disabled: refused, PEFT unmerges first. Unmerged, base_layer(x) is scored.
            if getattr(module, "merged_adapters", None):
                return f"disabled {type(module).__name__}"
        elif not _adapter_containers_fully_merged(module):
            return type(module).__name__
        # Merged or disabled: the base layer's forward must be x @ weight.T + bias, for every tuner in the head.
        base = module
        while getattr(base, "base_layer", None) is not None:
            base = base.base_layer
        if type(base) is not torch.nn.Linear:
            return f"{type(base).__name__} under {type(module).__name__}"
        # The kernel reads getattr(lm_head, "bias"); a wrapper exposing only weight (TrainableTokensWrapper) hides it.
        if base.bias is not None and getattr(lm_head, "bias", None) is not base.bias:
            return f"a bias {type(lm_head).__name__} does not expose"
    return None


_WARNED_MODULE_HEADS = set()


def _warn_module_head(reason):
    if reason in _WARNED_MODULE_HEADS:
        return
    _WARNED_MODULE_HEADS.add(reason)
    print(
        f"Unsloth: the LM head has a live PEFT adapter ({reason}). The fused cross entropy reads only "
        "lm_head.weight, so the loss calls the head's own forward, chunk by chunk. modules_to_save on lm_head, "
        "or a merged adapter, keeps the fused loss."
    )


def quantized_head_weight(lm_head):
    if not isinstance(lm_head, torch.nn.Module):
        return False
    # torchao is imported by whoever quantized the head; never import it here.
    base_cls = getattr(sys.modules.get("torchao.utils"), "TorchAOBaseTensor", None)
    if base_cls is None:
        return False
    for module in lm_head.modules():
        if isinstance(module._parameters.get("weight", None), base_cls):
            return True
    return False


def _forward_quantized_head(lm_head):
    """True for torchao linears whose quantization runs inside forward() over plain nn.Parameter weights
    (Float8Linear, NVFP4FakeQuantizedLinear, MXFakeQuantizedLinear). Reads sys.modules only."""
    if not isinstance(lm_head, torch.nn.Module):
        return False
    classes = []
    for mod_name, attr_names in (
        ("torchao.float8.float8_linear", ("Float8Linear",)),
        ("torchao.prototype.qat", ("NVFP4FakeQuantizedLinear", "MXFakeQuantizedLinear")),
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for attr in attr_names:
            cls = getattr(mod, attr, None)
            if isinstance(cls, type):
                classes.append(cls)
    if not classes:
        return False
    targets = tuple(classes)
    for module in lm_head.modules():
        if isinstance(module, targets):
            return True
    return False


def lm_head_needs_module_forward(lm_head):
    # A packed head has no dense weight for the fused paths to read.
    if packed_lm_head(lm_head) is not None:
        return True
    if quantized_head_weight(lm_head):
        return True
    # Only a module can carry a PEFT tuner; a plain Linear, or a head object without submodules, has none.
    if lm_head is None or type(lm_head) is torch.nn.Linear or not isinstance(lm_head, torch.nn.Module):
        return False
    if _forward_quantized_head(lm_head):
        return True
    reason = _lm_head_module_reason(lm_head)
    if reason is None:
        return False
    # Printing inside a trace would break fullgraph capture; an eager call prints it.
    if not torch.compiler.is_compiling():
        _warn_module_head(reason)
    return True


_ASSERT_ASYNC_MSG = "msg" in torch.ops.aten._assert_async.overloads()


def _check_ce_targets(targets, vocab_size, ignore_index):
    """Reject a labelled target outside the vocabulary like F.cross_entropy and the fused kernel do; on GPU (and
    in a trace) a device-side assert, since a host read would sync every step."""
    bad = (targets != ignore_index) & ((targets < 0) | (targets >= vocab_size))
    if targets.is_cuda or torch.compiler.is_compiling():
        ok = torch.logical_not(bad.any())
        if _ASSERT_ASYNC_MSG:
            torch._assert_async(ok, f"Unsloth: cross entropy target out of bounds for a vocabulary of {vocab_size}")
        else:
            torch._assert_async(ok)
    elif bool(bad.any()):
        raise IndexError(f"Unsloth: cross entropy target {int(targets[bad][0])} is out of bounds for a vocabulary "
                         f"of {vocab_size} (ignore_index = {ignore_index}).")


# UNSLOTH_CHUNKED_MODULE_HEAD=0 runs a live adapter head over all rows at once (full float32 logits).
_CHUNKED_MODULE_HEAD = os.environ.get("UNSLOTH_CHUNKED_MODULE_HEAD", "1") != "0"
_MODULE_HEAD_ROWS = 0  # rows per chunk; 0 sizes it from the vocabulary like the chunked CE
_MODULE_HEAD_CHUNKED_CALLS = 0  # engagement count (tests)
# UNSLOTH_CHUNKED_DROPOUT_HEAD=0 runs a head with a live lora_dropout over all rows at once (full logits).
_CHUNKED_DROPOUT_HEAD = os.environ.get("UNSLOTH_CHUNKED_DROPOUT_HEAD", "1") != "0"
_MODULE_HEAD_DROPOUT_CHUNKED_CALLS = 0  # engagement count (tests)
# Trainable head tensors up to this many elements accumulate their per-chunk gradients in float32.
_MODULE_HEAD_FP32_ACCUM_NUMEL = 1 << 26
# UNSLOTH_TT_HEAD_CHUNKED_CE=0 scores a trainable_token_indices head through its own forward (merged [V, H] weight,
# all-rows logits, a dense merged-weight gradient) instead of the chunked base-weight path below.
_TT_HEAD_CHUNKED = os.environ.get("UNSLOTH_TT_HEAD_CHUNKED_CE", "1") != "0"
_TT_HEAD_CHUNKED_CALLS = 0  # engagement count (tests)


def _fp16_without_scaler(lm_head, hidden_states, scaling):
    """Float16 gradients with no loss scale: per-chunk sums (a bias gradient) underflow where one all-rows sum does
    not, so such a head keeps the all-rows forward. With a GradScaler the chunk losses are scaled first."""
    if not torch.is_grad_enabled():
        return False
    scale = _scaler_scale(scaling)
    if torch.is_tensor(scale) or (scale is not None and float(scale) > 1.0):
        return False
    if hidden_states.dtype == torch.float16:
        return True
    if any(p.dtype == torch.float16 for p in lm_head.parameters() if p.requires_grad):
        return True
    device_type = hidden_states.device.type
    if not _autocast_enabled(device_type):
        return False
    try:
        return torch.get_autocast_dtype(device_type) == torch.float16
    except AttributeError:  # torch < 2.4
        return device_type != "cpu" and torch.get_autocast_gpu_dtype() == torch.float16


_PER_EXAMPLE_HEAD_HOOKS = ("_adapter_names_pre_forward_hook", "_alora_offsets_pre_forward_hook")
# Row-wise PEFT LoRA variants (chunking is exact). Others are not: VeLoRA batch_average averages each call's
# rows, MonteCLoRA samples per call, Arrow routes per call, aLoRA indexes positions.
_ROWWISE_LORA_VARIANTS = frozenset((
    "DoraLinearVariant", "QALoraLinearVariant", "BdLoraLinearVariant", "MiCALinearVariant", "KasaLinearVariant",
))
# Output row depends only on its own input row, so zeroing ignored rows is safe; not VeLoRA (batch mean).
_ROW_INDEPENDENT_LORA_VARIANTS = _ROWWISE_LORA_VARIANTS | frozenset((
    "MontecloraLinearVariant", "ArrowLinearVariant", "ALoraLinearVariant",
))


def _lora_variants_rowwise(module, names = _ROWWISE_LORA_VARIANTS):
    variants = getattr(module, "lora_variant", None)
    if not variants or not callable(getattr(variants, "values", None)):
        return True
    for variant in variants.values():
        cls = variant if isinstance(variant, type) else type(variant)
        if cls.__name__ not in names or not cls.__module__.startswith("peft."):
            return False
    return True


def _module_head_chunkable(lm_head, base, hidden_states, n_targets, scaling):
    """True when lm_head(h)[rows] == lm_head(h[rows]) and one call per chunk changes nothing else."""
    # A trace keeps the traceable all-rows forward (no new graph break).
    if not _CHUNKED_MODULE_HEAD or torch.compiler.is_compiling():
        return False
    if type(base) is not torch.nn.Linear or hidden_states.shape[:-1].numel() != n_targets:
        return False
    if _fp16_without_scaler(lm_head, hidden_states, scaling):
        return False
    # Only PEFT LoRA is row-wise/deterministic; LoHa/LoKr draw per forward; FSDP1 hides params.
    if not type(lm_head).__module__.startswith("peft.tuners.lora"):
        return False
    # A quantized head's activation scale can read every row; a row subset would change it.
    if quantized_head_weight(lm_head):
        return False
    if getattr(lm_head, "_is_fsdp_managed_module", False) or next(lm_head.parameters(), None) is None:
        return False
    lora_dropouts = _lora_dropout_ids(lm_head)
    for module in lm_head.modules():
        if not _lora_variants_rowwise(module):
            return False
        # A LoRA input dropout gets one all-rows mask per loss call (_ChunkDropout); any other dropout's
        # mask, drawn per chunk, would not be the all-rows forward's mask.
        if isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.training and module.p > 0:
            if not (_CHUNKED_DROPOUT_HEAD and id(module) in lora_dropouts and type(module) is torch.nn.Dropout
                    and module.p < 1 and "forward" not in module.__dict__):
                return False
        for hook in module._forward_pre_hooks.values():
            # adapter_names / aLoRA offsets index the original batch and positions, not flattened row chunks
            if getattr(getattr(hook, "func", hook), "__name__", "") in _PER_EXAMPLE_HEAD_HOOKS:
                return False
    for param in lm_head.parameters():
        # FSDP2 / ZeRO-3 shards gather and reduce in the head's own hooks, once per forward.
        if hasattr(param, "ds_id") or type(param).__name__ == "DTensor":
            return False
        # A tensor hook would run on every chunk's autograd.grad and again on the returned gradient.
        if param.requires_grad and getattr(param, "_backward_hooks", None):
            return False
    return True


def _lora_dropout_ids(lm_head):
    """ids of the dropout modules PEFT LoRA layers apply to their input (lora_dropout[adapter](x))."""
    ids = set()
    for module in lm_head.modules():
        dropouts = getattr(module, "lora_dropout", None)
        if isinstance(dropouts, torch.nn.ModuleDict):
            ids.update(id(d) for d in dropouts.values())
    return ids


class _ChunkDropout:
    """Live nn.Dropout modules of a chunked LoRA head: one mask per module over all labelled rows, drawn before
    the chunk loop, so every row is dropped as one all-rows forward would drop it (a mask per chunk call would
    not be). Each chunk's call reads its rows of the mask; the modules' own forward is restored afterwards."""

    def __init__(self, lm_head, n_rows, width, device):
        self.start = 0
        self.modules = [
            m for m in lm_head.modules()
            if isinstance(m, torch.nn.modules.dropout._DropoutNd) and m.training and m.p > 0
        ]
        # Kept with probability 1 - p, as F.dropout; a bool per element.
        self.masks = [torch.rand((n_rows, width), device = device) >= m.p for m in self.modules]

    def _forward(self, mask, p):
        def forward(x):
            rows = mask[self.start:self.start + x.shape[0]].to(x.device)  # an Accelerate hook may move x
            if x.dim() != 2 or rows.shape != x.shape:
                raise RuntimeError(f"Unsloth: the LM head's lora_dropout saw a {tuple(x.shape)} input, not the "
                                   f"{tuple(rows.shape)} chunk rows. Set UNSLOTH_CHUNKED_DROPOUT_HEAD=0.")
            return torch.where(rows, x * (1.0 / (1.0 - p)), x.new_zeros(()))
        return forward

    def __enter__(self):
        global _MODULE_HEAD_DROPOUT_CHUNKED_CALLS
        if self.modules:
            _MODULE_HEAD_DROPOUT_CHUNKED_CALLS += 1
        for module, mask in zip(self.modules, self.masks):
            module.forward = self._forward(mask, float(module.p))
        return self

    def __exit__(self, *exc):
        for module in self.modules:
            module.__dict__.pop("forward", None)
        return False


def _module_head_chunks(hidden, lm_head, keep, targets, divisor, scale, rows, kwargs, params):
    """Chunk loop of _ModuleHeadChunkedCE: (loss, grad of hidden or None, per-param gradient or None)."""
    need_h = hidden.requires_grad
    need_grad = need_h or len(params) > 0
    grad_hidden = torch.zeros_like(hidden) if need_h else None
    accum = [None] * len(params)
    loss = None
    dropout = _ChunkDropout(lm_head, keep.numel(), hidden.shape[-1], hidden.device)
    with torch.enable_grad() if need_grad else contextlib.nullcontext(), dropout:
        for a in range(0, keep.numel(), rows):
            dropout.start = a
            index = keep[a:a + rows]
            h = hidden.detach().index_select(0, index).requires_grad_(need_h)
            logits = lm_head(h)
            logits = logits.reshape(-1, logits.shape[-1])
            if logits.shape[0] != index.shape[0]:
                raise ValueError(
                    f"Unsloth: the LM head produced {logits.shape[0]} rows for {index.shape[0]} target tokens."
                )
            chunk = _logits_ce_loss(logits, targets[a:a + rows].to(logits.device), divisor.to(logits.device), kwargs)
            del logits
            if need_grad:
                grads = torch.autograd.grad(chunk * scale.to(chunk.device), params + ((h,) if need_h else ()),
                                            allow_unused = True)
                for i, grad in enumerate(grads[:len(params)]):
                    if grad is None:
                        continue
                    if accum[i] is None:
                        fp32 = params[i].numel() <= _MODULE_HEAD_FP32_ACCUM_NUMEL
                        accum[i] = grad.to(torch.float32 if fp32 else grad.dtype)
                    else:
                        accum[i].add_(grad)
                if need_h:
                    grad_hidden.index_copy_(0, index, grads[-1].to(grad_hidden.dtype))
                del grads
            chunk = chunk.detach()
            loss = chunk if loss is None else loss + chunk.to(loss.device)
    if loss is None:  # no labelled row: as the all-rows path, a zero loss and zero gradients
        loss = torch.zeros((), device = hidden.device, dtype = torch.float32)
    return loss, grad_hidden, accum


class _ModuleHeadChunkedCE(torch.autograd.Function):
    """Sum of _logits_ce_loss(lm_head(h[rows])) over row chunks of the labelled rows, each chunk's gradients
    (hidden, every trainable head tensor) taken in forward: no full logits and no recompute in backward.
    `scale` (fp16 GradScaler) multiplies the chunk losses so half precision gradients do not underflow;
    backward divides it back out."""

    @staticmethod
    def forward(ctx, hidden, lm_head, keep, targets, divisor, scale, rows, kwargs, *params):
        loss, grad_hidden, accum = _module_head_chunks(hidden, lm_head, keep, targets, divisor, scale, rows, kwargs,
                                                       params)
        ctx.need_h = grad_hidden is not None
        ctx.dtypes = [p.dtype for p in params]
        # Unused tensors keep grad None (zeros would let weight decay move a parked adapter); no labelled row: zeros.
        if keep.numel() == 0:
            accum = [torch.zeros_like(p) for p in params]
        ctx.save_for_backward(scale, *(() if grad_hidden is None else (grad_hidden,)), *accum)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        scale, *saved = ctx.saved_tensors
        factor = grad_output.detach().float().reshape(()) / scale.to(grad_output.device)
        grad_hidden = None
        if ctx.need_h:
            grad_hidden = saved.pop(0)
            grad_hidden = _scale_grad(grad_hidden, factor, grad_hidden.dtype)
        grads = [None if g is None else _scale_grad(g, factor, dtype) for g, dtype in zip(saved, ctx.dtypes)]
        return (grad_hidden, None, None, None, None, None, None, None, *grads)



def _module_head_chunked_ce(lm_head, vocab_size, hidden_states, targets, n_items, scaling, kwargs):
    global _MODULE_HEAD_CHUNKED_CALLS
    _MODULE_HEAD_CHUNKED_CALLS += 1
    ignore_index = int(kwargs.get("ignore_index", -100))
    hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    targets = targets.to(hidden.device)
    _check_ce_targets(targets, vocab_size, ignore_index)
    # Only labelled rows enter the head: an ignored row adds 0 and gets a zero gradient, as on the all-rows path.
    keep = (targets != ignore_index).nonzero().reshape(-1)
    divisor = _chunked_logprob._ce_divisor(n_items, targets, ignore_index, hidden.device)
    rows = _MODULE_HEAD_ROWS or _chunked_logprob.chunked_logprob_rows(
        vocab_size, n_rows = keep.numel(), device = hidden.device,
    )
    args = (lm_head, keep, targets[keep], divisor)
    if not torch.is_grad_enabled():
        return _module_head_chunks(hidden.detach(), *args, divisor.new_ones(()), int(rows), kwargs, ())[0]
    params = tuple(p for p in lm_head.parameters() if p.requires_grad)
    scale = _scaler_scale(scaling)
    scale = torch.as_tensor(1.0 if scale is None else scale, dtype = torch.float32, device = hidden.device)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale).reshape(())
    if not params and not hidden.requires_grad:
        return _module_head_chunks(hidden, *args, scale, int(rows), kwargs, ())[0]
    return _ModuleHeadChunkedCE.apply(hidden, *args, scale, int(rows), kwargs, *params)


class _TrainableTokensHeadCE(torch.autograd.Function):
    """Chunked CE of an active TrainableTokensWrapper head, as UnslothChunkedCE scores a plain head, without the
    merged weight. PEFT's forward is F.linear(h, W.index_copy(0, rows, delta.to(W))): a [V, H] copy of the head per
    call, full logits, and in backward a dense [V, H] gradient of that copy of which only the trainable rows are
    kept. Here each chunk's logits are h @ W.T with the trainable columns overwritten by h @ delta.T; the gradient
    is taken in forward, for the hidden rows (the trainable columns through delta, the rest through W) and for the
    delta rows only. The frozen base weight gets none. `scaling` (fp16 GradScaler) multiplies the stored
    gradients; backward divides it back out."""

    @staticmethod
    def forward(ctx, hidden, delta, weight, index, targets, divisor, scaling, rows_per_chunk, mul, div, cap):
        lp = _chunked_logprob
        device = hidden.device
        if _autocast_enabled(device.type):
            compute_dtype = torch.get_autocast_dtype(device.type)
        else:
            compute_dtype = weight.dtype if weight.dtype in (torch.float16, torch.bfloat16, torch.float32) else hidden.dtype
        scalars = lp._device_scalars([1.0, mul, div, cap], device)
        flags = (mul != 0.0, div != 0.0, cap != 0.0)
        need_h, need_d = hidden.requires_grad, delta.requires_grad
        n = hidden.shape[0]
        divisor = divisor.to(device = device, dtype = torch.float32).reshape(())
        loss = torch.zeros((), device = device, dtype = torch.float32)
        grad_hidden = torch.empty_like(hidden) if need_h else None
        grad_delta = torch.zeros(delta.shape, device = delta.device, dtype = torch.float32) if need_d else None
        w = weight.to(compute_dtype)
        # As PEFT: delta.to(W) first, then whatever cast the projection applies.
        d = delta.detach().to(weight.dtype).to(compute_dtype)
        g_row = (-float(scaling) / divisor).expand(min(rows_per_chunk, max(n, 1)))
        with torch.autocast(device.type, enabled = False):
            for a in range(0, n, rows_per_chunk):
                b = min(a + rows_per_chunk, n)
                h = hidden[a:b].detach().to(compute_dtype)
                logits = lp._project(h, w, None, compute_dtype)
                logits.index_copy_(1, index, lp._project(h, d, None, compute_dtype).to(logits.dtype))
                logp, lse, _ = lp._run("fwd", lp._forward_stats, logits, targets[a:b], scalars, *flags, False)
                loss -= logp.sum()
                if need_h or need_d:
                    dz = lp._run("bwd", lp._logits_grad, logits, targets[a:b], lse, logp, g_row[: b - a], scalars,
                                 *flags, compute_dtype)
                    del logits
                    dz_rows = dz.index_select(1, index)
                    if need_d:
                        grad_delta.add_(lp._mm_fp32(dz_rows.t().contiguous(), h).float())
                    if need_h:
                        dz.index_fill_(1, index, 0)
                        g = lp._mm_fp32(dz, w).float()
                        g.add_(lp._mm_fp32(dz_rows, d).float())
                        grad_hidden[a:b] = g.to(grad_hidden.dtype)
                        del g
                    del dz, dz_rows
        if grad_delta is not None:
            grad_delta = grad_delta.to(delta.dtype)
        ctx.save_for_backward(*(x for x in (grad_hidden, grad_delta) if x is not None))
        ctx.has = (need_h, need_d)
        ctx.scaling = float(scaling)
        return loss / divisor

    @staticmethod
    def backward(ctx, grad_output):
        saved = iter(ctx.saved_tensors)
        scale = grad_output.detach().float().mean() / ctx.scaling
        grads = [next(saved) * scale if has else None for has in ctx.has]
        return grads[0], grads[1], None, None, None, None, None, None, None, None, None


def trainable_tokens_head_parts(lm_head):
    """(base weight, token rows, delta) of a TrainableTokensWrapper head whose forward is exactly
    F.linear(h, W.index_copy(0, rows, delta)) with a frozen W, else None: disabled or merged adapters, several
    active adapters, repeated rows, a bias, a non Linear / quantized / sharded base, hooks, or the opt-out."""
    if not _TT_HEAD_CHUNKED or not _CHUNKED_MODULE_HEAD or not isinstance(lm_head, torch.nn.Module):
        return None
    if type(lm_head).__name__ != "TrainableTokensWrapper" or not type(lm_head).__module__.startswith("peft."):
        return None
    adapter = lm_head._modules.get("token_adapter")
    if type(adapter).__name__ != "TrainableTokensLayer" or not type(adapter).__module__.startswith("peft."):
        return None
    if getattr(lm_head, "disable_adapters", True) or getattr(adapter, "disable_adapters", True):
        return None
    if getattr(adapter, "merged_adapters", None) or getattr(adapter, "merged", False):
        return None
    deltas = getattr(adapter, "trainable_tokens_delta", None)
    indices = getattr(adapter, "token_indices", None)
    if not callable(getattr(deltas, "keys", None)) or not isinstance(indices, dict):
        return None
    active = adapter.active_adapters
    active = [active] if isinstance(active, str) else list(active or ())
    active = [name for name in active if name in deltas]
    if len(active) != 1:
        return None
    base = adapter._modules.get("base_layer")
    if type(base) is not torch.nn.Linear or base.bias is not None:
        return None
    weight, delta = base.weight, deltas[active[0]]
    for tensor in (weight, delta):
        if type(tensor) not in (torch.Tensor, torch.nn.Parameter) or not tensor.is_floating_point():
            return None
        if hasattr(tensor, "ds_id") or tensor.device.type == "meta":
            return None
        # A tensor hook would run per chunk on autograd.grad, then again on the returned gradient.
        if tensor.requires_grad and getattr(tensor, "_backward_hooks", None):
            return None
    if weight.requires_grad or weight.dim() != 2 or delta.dim() != 2 or delta.shape[1] != weight.shape[1]:
        return None
    rows = indices.get(active[0])
    try:
        rows = [int(r) for r in rows]
    except (TypeError, ValueError):
        return None
    # A repeated row makes index_copy pick a writer nondeterministically; PEFT's own forward keeps it.
    if len(rows) != delta.shape[0] or len(set(rows)) != len(rows) or not rows:
        return None
    if min(rows) < -weight.shape[0] or max(rows) >= weight.shape[0]:
        return None
    for module in (lm_head, adapter, base):
        if (module._forward_hooks or module._forward_pre_hooks or "forward" in vars(module)
                or getattr(module, "_hf_hook", None) is not None or getattr(module, "_is_fsdp_managed_module", False)):
            return None
    index = torch.tensor([r % weight.shape[0] for r in rows], dtype = torch.long, device = weight.device)
    return weight, index, delta


def _trainable_tokens_head_ce(lm_head, hidden_states, targets, n_items, scaling, kwargs):
    """Chunked CE of a trainable_token_indices head from its frozen base weight and delta rows; None if the
    head or this call does not qualify (the caller then runs the head's own forward)."""
    global _TT_HEAD_CHUNKED_CALLS
    if torch.compiler.is_compiling() or hidden_states.shape[:-1].numel() != targets.numel():
        return None
    # Label smoothing and a logits bias keep the head's forward; the logit transforms are applied per chunk.
    if float(kwargs.get("label_smoothing", 0.0) or 0.0) != 0.0 or kwargs.get("logits_bias", None) is not None:
        return None
    if any(key not in _TT_HEAD_KWARGS for key in kwargs) or any(torch.is_tensor(v) for v in kwargs.values()):
        return None
    parts = trainable_tokens_head_parts(lm_head)
    if parts is None:
        return None
    weight, index, delta = parts
    if hidden_states.device != weight.device or delta.device != weight.device:
        return None
    # Float16 grads with no loss scale: per chunk sums underflow where one all-rows sum may not.
    if _fp16_without_scaler(torch.nn.ParameterList([delta]), hidden_states, scaling):
        return None
    ignore_index = int(kwargs.get("ignore_index", -100))
    hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    targets = targets.to(hidden.device)
    _check_ce_targets(targets, weight.shape[0], ignore_index)
    divisor = _chunked_logprob._ce_divisor(n_items, targets, ignore_index, hidden.device)
    # Only labelled rows are scored: an ignored row adds 0 and gets a zero gradient, as on the all-rows path.
    keep = (targets != ignore_index).nonzero().reshape(-1)
    hidden = hidden.index_select(0, keep)
    scale = _scaler_scale(scaling)
    scale = 1.0 if scale is None else float(scale)
    scale = 1.0 if scale == 0 else scale
    rows = _MODULE_HEAD_ROWS or _chunked_logprob.chunked_logprob_rows(
        weight.shape[0], n_rows = keep.numel(), device = hidden.device,
    )
    if not torch.is_grad_enabled():
        hidden, delta = hidden.detach(), delta.detach()
    _TT_HEAD_CHUNKED_CALLS += 1
    return _TrainableTokensHeadCE.apply(
        hidden, delta, weight.detach(), index, targets[keep], divisor, scale, int(rows),
        float(kwargs.get("logit_scale_multiply", 0.0) or 0.0), float(kwargs.get("logit_scale_divide", 0.0) or 0.0),
        float(kwargs.get("logit_softcapping", 0.0) or 0.0),
    )


_TT_HEAD_KWARGS = frozenset(("ignore_index", "logit_scale_multiply", "logit_scale_divide", "logit_softcapping",
                             "label_smoothing", "logits_bias", "n_chunks"))


_LOGIT_TRANSFORM_KEYS = ("label_smoothing", "logit_scale_multiply", "logit_scale_divide", "logit_softcapping")


def _packed_head_chunkable(lm_head, hidden_states, n_targets, scaling, kwargs):
    if not _CHUNKED_MODULE_HEAD or torch.compiler.is_compiling():
        return False
    if packed_lm_head(lm_head) is None or hidden_states.shape[:-1].numel() != n_targets:
        return False
    if ("forward" in vars(lm_head) or lm_head._forward_hooks or lm_head._forward_pre_hooks
            or lm_head._backward_hooks or lm_head._backward_pre_hooks):
        return False
    if getattr(lm_head, "_hf_hook", None) is not None or getattr(lm_head, "_is_fsdp_managed_module", False):
        return False
    if any(p.requires_grad or hasattr(p, "ds_id") or type(p).__name__ == "DTensor" for p in lm_head.parameters()):
        return False
    if _fp16_without_scaler(lm_head, hidden_states, scaling):
        return False
    # Chunks differentiate hidden rows only: a trainable or per-row bias needs the all-rows forward.
    bias = kwargs.get("logits_bias", None)
    if bias is not None:
        V = int(lm_head.out_features)
        if not torch.is_tensor(bias) or bias.requires_grad or tuple(bias.shape) not in ((V,), (1, V)):
            return False
    return not any(torch.is_tensor(v) for k, v in kwargs.items() if k != "logits_bias")


def _module_head_ce_loss(lm_head, hidden_states, labels, mask, n_items, shift_labels, kwargs, scaling = None):
    """unsloth_fused_ce_loss on lm_head(hidden_states): the chunked path's targets (shift, mask on shifted or
    pre-aligned labels) and compute_fused_ce_loss's reduction (_logits_ce_loss), on the head's own logits."""
    ignore_index = int(kwargs.get("ignore_index", -100))
    # Placement from the resident base weight: a TrainableTokensWrapper's .weight builds the merged [V, H] weight.
    base = getattr(lm_head, "original_module", None)
    base = lm_head if base is None else base
    while getattr(base, "base_layer", None) is not None:
        base = base.base_layer
    weight = lm_head_weight_meta(base) if packed_lm_head(base) is not None else getattr(base, "weight", None)
    if weight is not None:
        # Weight dtype if floating, outside autocast, not packed/8-bit (base dequantizes).
        dtype = hidden_states.dtype
        if (weight.is_floating_point() and weight.element_size() >= 2
                and type(weight) in (torch.Tensor, torch.nn.Parameter)
                and not _autocast_enabled(weight.device.type)):
            dtype = weight.dtype
        # An Accelerate hook places the input itself (the weight may be offloaded).
        device = hidden_states.device
        if getattr(lm_head, "_hf_hook", None) is None and weight.device.type != "meta":
            device = weight.device
        hidden_states = hidden_states.to(device = device, dtype = dtype)
    targets = _chunked_logprob._ce_targets(labels.to(torch.long), mask, shift_labels, ignore_index,
                                           hidden_states.device)
    rows = hidden_states.shape[:-1]
    loss = _trainable_tokens_head_ce(lm_head, hidden_states, targets, n_items, scaling, kwargs)
    if loss is not None:
        return loss
    if (_module_head_chunkable(lm_head, base, hidden_states, targets.numel(), scaling)
            or _packed_head_chunkable(lm_head, hidden_states, targets.numel(), scaling, kwargs)):
        return _module_head_chunked_ce(lm_head, base.out_features, hidden_states, targets, n_items, scaling, kwargs)
    if (type(base) is torch.nn.Linear and targets.numel() == rows.numel() and not quantized_head_weight(lm_head)
            and all(_lora_variants_rowwise(m, _ROW_INDEPENDENT_LORA_VARIANTS) for m in lm_head.modules())):
        # Row-wise head over a plain Linear: zero ignored inputs so a half precision overflow in
        # lora_A cannot reach backward as 0*inf; same shape keeps per-row adapter_names/dropout.
        hidden_states = hidden_states.masked_fill((targets == ignore_index).reshape(rows).unsqueeze(-1), 0)
    logits = lm_head(hidden_states)
    targets = targets.to(logits.device)
    logits = logits.reshape(-1, logits.shape[-1])
    if logits.shape[0] != targets.shape[0]:
        raise ValueError(
            f"Unsloth: the LM head produced {logits.shape[0]} rows for {targets.shape[0]} target tokens."
        )
    _check_ce_targets(targets, logits.shape[-1], ignore_index)
    # An ignored row never reaches the loss; zeroing it keeps a half precision overflow there out of backward.
    logits = logits.masked_fill((targets == ignore_index).unsqueeze(-1), 0)
    # One count (a DataParallel replica passes several) on the loss device: the head may sit on another GPU.
    n_items = _chunked_logprob._ce_divisor(n_items, targets, ignore_index, logits.device)
    if all(not kwargs.get(key, None) for key in _LOGIT_TRANSFORM_KEYS) and kwargs.get("logits_bias", None) is None:
        # Row-bounded float32 statistics: no float32 copy of the whole vocabulary tensor.
        nll = cross_entropy_rows(logits, targets, ignore_index = ignore_index)
        return nll.sum().float() / _nonzero_count(n_items)
    return _logits_ce_loss(logits, targets, n_items, kwargs)


def unsloth_fused_ce_loss(
    trainer,
    hidden_states  : torch.Tensor,
    lm_head_weight : torch.Tensor,
    lm_head_bias   : Optional[torch.Tensor],
    labels         : torch.Tensor,
    mask           : Optional[torch.Tensor] = None,
    n_items        : Optional[torch.Tensor] = None,
    scaling        : Optional[float] = None,
    target_gb      : Optional[int] = None,
    torch_compile  : Optional[bool] = True,
    overwrite      : Optional[bool] = False,
    shift_labels   : bool = True,
    lm_head_module : Optional[torch.nn.Module] = None,
    **kwargs,
):
    """
    Computes chunked fused cross_entropy_loss(chunk(X) @ W + b, chunk(labels))
    * If n_items is not given, does mean(ce_loss), otherwise sum(ce_loss)/n_items
    * shift_labels=True (default) shifts internally: hidden_states[..., :-1] and labels[..., 1:].
      Set False when caller already pre-shifted (e.g. trl padding_free).
    * Allows scaling factor from mixed precision fp16, fp8
    * target_gb specifies the max GB memory the fused loss can use - default detects VRAM left
    * lm_head_module: the head module; one with a live PEFT adapter is scored through its own forward
    * Upcasts to float32 and allows kwargs to have:
    1) logit_scale_multiply (X = X * logit_scale_multiply)
    2) logit_scale_divide   (X = X / logit_scale_divide)
    3) logit_softcapping    (X = tanh(X / logit_softcapping) * logit_softcapping)
    """
    scaler = trainer.accelerator.scaler if trainer is not None else None
    # Read the scale lazily (get_scale() syncs the host); it only multiplies saved forward grads (returned loss is
    # unscaled), so no-grad scoring skips GradScaler: torch.compile cannot trace get_scale() (fullgraph eval would
    # fail).
    if not torch.is_grad_enabled():
        scaler = None
        if hasattr(scaling, "get_scale"): scaling = None
    scaling = scaler if scaler is not None else scaling
    if _LABEL_SMOOTHING.active:
        n_items, kwargs = _apply_label_smoothing_override(n_items, kwargs)
    packed_head = packed_lm_head(lm_head_module)
    if packed_head is not None:
        if packed_head_supports(kwargs):
            return packed_head_ce_loss(packed_head, hidden_states, labels, mask, n_items, shift_labels,
                                       _scaler_scale(scaling), kwargs)
        return _module_head_ce_loss(packed_head, hidden_states, labels, mask, n_items, shift_labels, kwargs,
                                    scaling = scaling)
    # Live PEFT adapter on the head: use the module forward; lm_head_weight would drop it.
    if lm_head_needs_module_forward(lm_head_module):
        return _module_head_ce_loss(lm_head_module, hidden_states, labels, mask, n_items, shift_labels, kwargs,
                                    scaling = scaling)
    if TARGET_GB: target_gb = float(TARGET_GB)
    elif N_CHUNKS: kwargs["n_chunks"] = max(int(N_CHUNKS), 1)

    # Move hidden_states to lm_head's device (multi-GPU): torch.func.grad_and_value fails with
    # 'Cannot access storage of TensorWrapper'; autograd .to() returns grads to original device.
    device = lm_head_weight.device
    if hidden_states.device != device:
        hidden_states = hidden_states.to(device = device)

    # overwrite=True (gradient written into hidden_states) is a memory opt-in the old path implements.
    if not overwrite and _use_chunked_ce(kwargs, target_gb):
        return _chunked_ce(
            hidden_states, lm_head_weight, lm_head_bias, labels, mask, n_items, scaling, shift_labels, kwargs,
        )
    if hasattr(scaling, "get_scale"): scaling = scaling.get_scale()

    mapping = dict(
        loss_function = compute_fused_ce_loss,
        hidden_states = hidden_states,
        lm_head_weight = lm_head_weight,
        lm_head_bias = lm_head_bias,
        labels = labels,
        mask = mask,
        n_items = n_items,
        scaling = scaling,
        shift_labels = shift_labels,
        target_gb = target_gb,
        torch_compile = torch_compile,
        overwrite = overwrite,
        extra_kwargs = kwargs,
        # autograd.Function.forward disables grad mode even during training.
        compute_gradients = torch.is_grad_enabled(),
    )
    apply = _fused_loss_opaque if _FUSED_LOSS_OPAQUE else UnslothFusedLoss.apply
    return apply(*(
        mapping.get(key, default) \
        for key, default in zip(_FUSED_LOSS_PARAMETERS, _FUSED_LOSS_DEFAULTS)
    ))
pass


def _autocast_enabled(device_type):
    try:
        return torch.is_autocast_enabled(device_type)
    except TypeError:  # torch < 2.4 takes no device argument
        return torch.is_autocast_cpu_enabled() if device_type == "cpu" else torch.is_autocast_enabled()


def unsloth_count_aware_cross_entropy(
    logits,
    labels,
    n_items = None,
    *,
    shift = True,
    ignore_index = -100,
    mask = None,
    vocab_size = None,
):
    # All Unsloth Zoo code licensed under LGPLv3
    """Token CE as sum / n_items when the GA count is given, else the stock mean.

    Runs in the logits' own dtype as stock does (no fp32 copy); with a count the per-token losses are
    summed in fp32 so a half precision sum cannot overflow.
    """
    if shift:
        logits = logits[..., :-1, :]
        labels = labels[..., 1:]
    if mask is not None:
        keep = mask[:, -logits.shape[1]:].to(logits.device) != 0
        logits = logits[keep]
        labels = labels[keep.to(labels.device)]
    if vocab_size is None:
        vocab_size = logits.shape[-1]
    logits = logits.reshape(-1, vocab_size)
    labels = labels.reshape(-1).to(logits.device)
    # float32 per token losses without a float32 copy of the logits (stock rounds each to the logits' dtype).
    nll = cross_entropy_rows(logits, labels, ignore_index = ignore_index)
    if n_items is None:
        # Stock dtype (NaN if all ignored); autocast CE is fp32, so half overflows GradScaler.
        mean = nll.sum() / (labels != ignore_index).sum()
        return mean if _autocast_enabled(logits.device.type) else mean.to(logits.dtype)
    loss = nll.sum()
    if torch.is_tensor(n_items):
        # A DataParallel replica gets a one-element slice of the repeated count: keep the loss 0-dim.
        n_items = n_items.to(loss.device)
        if n_items.ndim > 0: n_items = n_items.reshape(-1)[0]
    return loss / _nonzero_count(n_items)
pass


_LOSS_TAKES_COUNT = weakref.WeakKeyDictionary()

def _loss_takes_count(loss_function):
    # All Unsloth Zoo code licensed under LGPLv3
    # Module.__call__ is (*args, **kwargs), so read forward; keyed on the function to hold no module alive.
    target = loss_function.forward if isinstance(loss_function, torch.nn.Module) else loss_function
    key = getattr(target, "__func__", target)
    try:
        return _LOSS_TAKES_COUNT[key]
    except (KeyError, TypeError):
        pass
    try:
        parameters = inspect.signature(target).parameters.values()
        takes = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            or (p.name == "num_items_in_batch" and p.kind != inspect.Parameter.POSITIONAL_ONLY)
            for p in parameters
        )
    except Exception:
        takes = False
    try:
        _LOSS_TAKES_COUNT[key] = takes
    except TypeError:
        pass
    return takes
pass


def unsloth_loss_count_kwargs(loss_function, n_items):
    # All Unsloth Zoo code licensed under LGPLv3
    """`{"num_items_in_batch": n_items}`, or {} without a count or for a loss that cannot take it."""
    if n_items is None or not _loss_takes_count(loss_function):
        return {}
    return {"num_items_in_batch": n_items}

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
