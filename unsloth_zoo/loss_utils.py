# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import torch
from .utils import Version
import os
import math
import functools
from collections.abc import Mapping
from typing import Optional
torch_nn_functional_cross_entropy = torch.nn.functional.cross_entropy
try:
    from triton import __version__ as triton_version
except ImportError:  # AMD Windows / CPU wheels ship no Triton
    triton_version = None
from . import DEVICE_TYPE
from unsloth_zoo.temporary_patches.common import UNSLOTH_ENABLE_LOGGING, UNSLOTH_COMPILE_DISABLE, torch_compile_options, logger
import inspect
import re

global HAS_CUT_CROSS_ENTROPY
global UNSLOTH_STUDIO_ENABLED
import importlib.util
if importlib.util.find_spec("unsloth_studio") is None:
    UNSLOTH_STUDIO_ENABLED = False
else:
    UNSLOTH_STUDIO_ENABLED = os.environ.get("UNSLOTH_STUDIO_DISABLED", "0") == "0"
pass

# triton 3.3.x aborts compiling cut_cross_entropy on sm_75 (T4): unsloth issue 2491, triton issue 6698.
_TRITON_CCE_BROKEN_ON_SM75 = ("3.3.0", "3.4.0")


def _triton_miscompiles_cce_on_sm75(major, minor, version = triton_version):
    if (major, minor) != (7, 5):
        return False
    low, high = _TRITON_CCE_BROKEN_ON_SM75
    try:
        installed = Version(version)
    except Exception:
        return False
    return Version(low) <= installed < Version(high)
pass


def _triton_miscompiles_cce_on_any_visible_device():
    """Checks all visible devices: device_map may put lm_head on any, and the LLVM abort cannot be caught."""
    affected = []
    try:
        count = torch.cuda.device_count()
    except Exception:
        return affected
    for index in range(count):
        try:
            device_major, device_minor = torch.cuda.get_device_capability(index)
        except Exception:
            continue
        # Passed explicitly: the default binds at definition time, so a patched triton_version would be ignored.
        if _triton_miscompiles_cce_on_sm75(device_major, device_minor, triton_version):
            affected.append((index, device_major, device_minor))
    return affected
pass


if DEVICE_TYPE == "cuda" and not torch.cuda.is_available():
    # UNSLOTH_ALLOW_CPU=1 keeps DEVICE_TYPE cuda on driverless hosts, where CCE cannot run.
    HAS_CUT_CROSS_ENTROPY = False
elif DEVICE_TYPE == "cuda":
    major, minor = torch.cuda.get_device_capability()
    _miscompiling_devices = _triton_miscompiles_cce_on_any_visible_device()
    if (Version(torch.__version__) >= Version("2.4.0")) and \
        (not ((major <= 7) and (minor < 5))) and \
        triton_version is not None and \
        (not (Version(triton_version) < Version("3.0.0"))) and \
        (not _miscompiling_devices):
        try:
            from cut_cross_entropy import linear_cross_entropy
            HAS_CUT_CROSS_ENTROPY = True
        except:
            HAS_CUT_CROSS_ENTROPY = False
    else:
        HAS_CUT_CROSS_ENTROPY = False
    pass
    if _miscompiling_devices:
        _affected = ", ".join(
            f"cuda:{index} (sm_{device_major}{device_minor})"
            for index, device_major, device_minor in _miscompiling_devices
        )
        logger.warning(
            f"Unsloth: triton=={triton_version} miscompiles the cut cross entropy "
            f"kernel for {_affected}, so it is disabled and "
            f"the standard loss is used instead, at a higher memory cost. torch 2.6.0, "
            f"which carries triton 3.2.0, restores it. torch 2.8.0 and later carry a "
            f"triton that compiles the kernel, but do NOT restore it here: unsloth_zoo "
            f"sets UNSLOTH_ENABLE_CCE=0 for torch 2.8 and above over a separate shared "
            f"memory failure, and both compiled branches require that flag as well as "
            f"HAS_CUT_CROSS_ENTROPY. Leaving it enabled aborts the process with "
            f"'LLVM ERROR: Unsupported rounding mode for conversion'."
        )
    pass
elif DEVICE_TYPE == "hip":
    try:
        from cut_cross_entropy import linear_cross_entropy
        HAS_CUT_CROSS_ENTROPY = True
    except:
        HAS_CUT_CROSS_ENTROPY = False
elif DEVICE_TYPE == "xpu":
    try:
        from cut_cross_entropy import linear_cross_entropy
        HAS_CUT_CROSS_ENTROPY = True
    except:
        HAS_CUT_CROSS_ENTROPY = False
else:
    HAS_CUT_CROSS_ENTROPY = False
pass

__all__ = [
    "patch_loss_functions",
    "post_patch_loss_function",
    "HAS_CUT_CROSS_ENTROPY",
    "fused_linear_cross_entropy",
    "fast_linear_cross_entropy",
    "_unsloth_get_batch_samples",
    "unsloth_fused_ce_loss",
]

from unsloth_zoo.fused_losses import unsloth_fused_ce_loss

def patch_loss_functions(_fast_cross_entropy_loss, torch_compile = True):
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        import transformers.loss.loss_utils
    except:
        print("Unsloth: Cannot patch loss functions - update transformers for faster modules!")
        return None
    pass

    def unsloth_fixed_cross_entropy(source, target, num_items_in_batch: int = None, ignore_index: int = -100, **kwargs):
        if ignore_index == -100:
            loss = _fast_cross_entropy_loss(
                logits  = source,
                labels  = target,
                n_items = num_items_in_batch,
            )
        else:
            reduction = "sum" if num_items_in_batch is not None else "mean"
            # 2-D for F.cross_entropy; float32 as stock ForCausalLMLoss (an fp16 sum overflows past 65504).
            loss = torch_nn_functional_cross_entropy(
                source.reshape(-1, source.shape[-1]).float(),
                target.reshape(-1),
                ignore_index = ignore_index,
                reduction    = reduction,
            )
            if reduction == "sum":
                # Custom trainers may pass an int.
                if torch.is_tensor(num_items_in_batch):
                    num_items_in_batch = num_items_in_batch.to(loss.device)
                    # An all-ignored window sums to 0 over 0 items: 0, not NaN (as the -100 path guards it).
                    num_items_in_batch = torch.where(num_items_in_batch == 0, 1, num_items_in_batch)
                elif num_items_in_batch == 0:
                    num_items_in_batch = 1
                loss = loss / num_items_in_batch
        return loss
    pass
    
    def UnslothForCausalLMLoss(
        logits, labels, vocab_size: int, num_items_in_batch: int = None, ignore_index: int = -100,
        shift_labels: Optional[torch.Tensor] = None, **kwargs
    ):
        if shift_labels is None:
            if labels is None: return None
            # Flat (tokens, vocab) logits (Ling-2.6-flash MTP head): take the labels' rows.
            if logits.dim() == 2:
                labels = labels.reshape(1, -1) if labels.dim() < 2 else labels.reshape(-1, labels.shape[-1])
                logits = logits.view(*labels.shape, logits.shape[-1])
            shift_labels = torch.empty_like(labels, device = logits.device)
            shift_labels[..., :-1] = labels[..., 1:]
            shift_labels[..., -1] = ignore_index
        else:
            # Explicit targets are already aligned to logits.
            if logits.dim() == 2:
                logits = logits.unsqueeze(0)
            shift_labels = shift_labels.reshape(logits.shape[:-1]).to(logits.device).contiguous()
        loss = unsloth_fixed_cross_entropy(logits, shift_labels, num_items_in_batch, ignore_index, **kwargs)
        return loss
    pass
    # Dynamo traces a torch.compile wrapper as the raw function, so both carry the marker.
    UnslothForCausalLMLoss._unsloth_fused_loss = UnslothForCausalLMLoss

    if (Version(torch.__version__) < Version("2.4.0")):
        UnslothForCausalLMLoss = torch._disable_dynamo(UnslothForCausalLMLoss)
    
    elif torch_compile and not UNSLOTH_COMPILE_DISABLE:
        UnslothForCausalLMLoss = torch.compile(
            UnslothForCausalLMLoss,
            dynamic = True,
            fullgraph = False,
            options = torch_compile_options,
        )
    pass

    UnslothForCausalLMLoss._unsloth_fused_loss = UnslothForCausalLMLoss
    import transformers.modeling_utils
    LOSS_MAPPING = transformers.loss.loss_utils.LOSS_MAPPING
    # loss_type is matched by class-name regex, so other keys also alias the stock loss, which can OOM.
    for _key, _fn in list(LOSS_MAPPING.items()):
        if getattr(_fn, "__name__", "") == "ForCausalLMLoss":
            LOSS_MAPPING[_key] = UnslothForCausalLMLoss

    # Remove @property and @lru_cache
    if hasattr(transformers.modeling_utils.PreTrainedModel.loss_function, "fget") and \
        hasattr(transformers.modeling_utils.PreTrainedModel.loss_function.fget, "__wrapped__"):
        transformers.modeling_utils.PreTrainedModel.loss_function = \
            transformers.modeling_utils.PreTrainedModel.loss_function.fget.__wrapped__
    pass
    print("Unsloth: Patched cross entropy losses.")
    os.environ["UNSLOTH_PATCHED"] = "1"
pass


def post_patch_loss_function(model):
    current_model = model
    while hasattr(current_model, "model"):
        try:
            # loss_function is still a getter here: call it once and save the resolved loss on the model.
            current_model.loss_function = current_model.loss_function()
        except:
            # Already resolved: the loss itself needs arguments.
            pass
        pass
        current_model = current_model.model
    pass
    try: current_model.loss_function = current_model.loss_function()
    except: pass
    return model
pass


if DEVICE_TYPE == "xpu":
    current_device = torch.xpu.device
elif DEVICE_TYPE == "npu":
    current_device = torch.npu.device
else:
    current_device = torch.cuda.device
def fused_linear_cross_entropy(
    hidden_states      : torch.Tensor,
    lm_weight          : torch.Tensor,
    labels             : torch.Tensor,
    num_items_in_batch : int = None,
    ignore_index       : int = -100,
    reduction          : str = "mean",
    logit_softcapping  : float = 0,
    accuracy_threshold : str = "auto",
):
    # All Unsloth Zoo code licensed under LGPLv3
    if num_items_in_batch is not None and torch.is_tensor(num_items_in_batch):
        num_items_in_batch = num_items_in_batch.to(lm_weight.device, non_blocking = True)

    reduction = "sum" if num_items_in_batch is not None else "mean"
    if logit_softcapping == 0: logit_softcapping = None

    with current_device(lm_weight.device):
        loss = linear_cross_entropy(
            hidden_states.to(device = lm_weight.device, dtype = lm_weight.dtype, non_blocking = True),
            lm_weight,
            targets      = labels.to(lm_weight.device, non_blocking = True),
            ignore_index = ignore_index,
            softcap      = logit_softcapping,
            reduction    = reduction,
            shift        = True,
            filter_eps   = accuracy_threshold,
        )
    if num_items_in_batch is not None: loss = loss / num_items_in_batch
    return loss
pass


def fast_linear_cross_entropy(*args, **kwargs):
    raise RuntimeError(
        "Unsloth: `fast_linear_cross_entropy` has been deprecated. "
        "Please update Unsloth and Unsloth Zoo via:\n"
        "pip install --upgrade --no-cache-dir --no-deps unsloth_zoo unsloth"
    )
pass


global ALLOWED_NUM_ITEMS_IN_BATCH
ALLOWED_NUM_ITEMS_IN_BATCH = dict()

# Non-next-token heads, not counted; matched on top-level class name since the walk descends.
NON_CAUSAL_HEADS = (
    "ForSequenceClassification",
    "ForTokenClassification",
    "ForQuestionAnswering",
    "ForMultipleChoice",
)

# Snapshot at import: patch_loss_functions() later replaces the causal entries.
try:
    from transformers.loss.loss_utils import LOSS_MAPPING as _LOSS_MAPPING, ForCausalLMLoss
    CAUSAL_LOSS_TYPES = frozenset(
        key for key, fn in _LOSS_MAPPING.items() if fn is ForCausalLMLoss
    )
except Exception:
    CAUSAL_LOSS_TYPES = frozenset()


def _loss_shifts_labels(trainer, model, is_encoder_decoder):
    # All Unsloth Zoo code licensed under LGPLv3
    """Needs a positive signal: class names cannot tell BertForMaskedLM's unshifted labels from a causal LM's."""
    shifts = getattr(trainer, "_loss_shifts_labels", None)
    if isinstance(shifts, bool): return shifts
    return getattr(model, "loss_type", None) in CAUSAL_LOSS_TYPES \
        and not is_encoder_decoder
pass

UNSHIFTED_LABELS_MARKER = "_unsloth_counts_unshifted_labels"


def counts_unshifted_labels(model):
    # All Unsloth Zoo code licensed under LGPLv3
    if model is None: return False
    if getattr(model, "__dict__", {}).get(UNSHIFTED_LABELS_MARKER, None) is True: return True
    return getattr(type(model), UNSHIFTED_LABELS_MARKER, False) is True
pass

global TRAINING_ITERATIONS
TRAINING_ITERATIONS = 0

from transformers.training_args import ParallelMode

mark_static  = torch._dynamo.mark_static
mark_dynamic = torch._dynamo.mark_dynamic
maybe_mark_dynamic = torch._dynamo.maybe_mark_dynamic


def _normalize_packed_seq_lengths(seq_lengths):
    # All Unsloth Zoo code licensed under LGPLv3
    """Duplicated from unsloth/utils/packing.py, since unsloth_zoo must never import unsloth; None if unusable."""
    if seq_lengths is None: return None
    try:
        if isinstance(seq_lengths, torch.Tensor):
            lengths = seq_lengths.detach().to(device = "cpu", dtype = torch.long)
        else:
            lengths = torch.as_tensor(seq_lengths, dtype = torch.long)
        if lengths.ndim != 1:
            lengths = lengths.reshape(-1)
        # Keep inside the try: nonzero raises under FakeTensorMode/vmap. A 0 length would duplicate a start.
        lengths = lengths[lengths > 0]
        if lengths.numel() <= 1: return None
    except Exception:
        return None
    return lengths
pass


_TRAINING_WRAPPER_ATTRS = ("module", "_orig_mod", "_fsdp_wrapped_module")
_TRAINING_WRAPPER_TYPES = frozenset((
    "DistributedDataParallel", "DataParallel", "OptimizedModule", "FullyShardedDataParallel",
))


def _unwrap_training_wrappers(m):
    # All Unsloth Zoo code licensed under LGPLv3
    for _ in range(4):
        modules = getattr(m, "__dict__", {}).get("_modules") or {}
        inner = next((modules[a] for a in _TRAINING_WRAPPER_ATTRS if a in modules), None)
        if inner is None or type(m).__name__ not in _TRAINING_WRAPPER_TYPES:
            return m
        m = inner
    return m
pass


# Written by unsloth once it decides the head consumes the count; outranks the guesses below.
NUM_ITEMS_LABELS_ATTR = "_unsloth_num_items_labels"
_NUM_ITEMS_LABELS = ("shifted", "unshifted")


def num_items_labels_convention(model):
    # All Unsloth Zoo code licensed under LGPLv3
    """unsloth's recorded count convention off the model, its training wrappers or PEFT base, else None."""
    candidates = []
    m = model
    try:
        for _ in range(4):
            candidates.append(m)
            modules = getattr(m, "__dict__", {}).get("_modules") or {}
            inner = next((modules[a] for a in _TRAINING_WRAPPER_ATTRS if a in modules), None)
            if inner is None or type(m).__name__ not in _TRAINING_WRAPPER_TYPES: break
            m = inner
        get_base_model = getattr(m, "get_base_model", None)
        if callable(get_base_model):
            candidates.append(get_base_model())
    except Exception:
        pass
    for m in candidates:
        value = getattr(m, "__dict__", {}).get(NUM_ITEMS_LABELS_ATTR, None)
        if isinstance(value, str) and value in _NUM_ITEMS_LABELS:
            return value
    return None
pass


def _packed_boundary_targets(packed_seq_lengths, token_count):
    # All Unsloth Zoo code licensed under LGPLv3
    """Mask of shifted targets that start a later packed document, else None; no data-dependent shapes."""
    if isinstance(packed_seq_lengths, torch.Tensor) and (
        torch.compiler.is_compiling() or packed_seq_lengths.device.type == "cuda"
    ):
        # Clamp, not filter: nonzero cannot trace and syncs on CUDA; a 0 length only repeats a start.
        lengths = packed_seq_lengths.reshape(-1).long().clamp_min(0)
    else:
        lengths = _normalize_packed_seq_lengths(packed_seq_lengths)
    if lengths is None or lengths.numel() <= 1: return None
    n_shift = token_count.shape[-1]
    n_rows  = token_count.numel() // n_shift
    ends    = torch.cumsum(lengths, dim = 0)
    starts  = ends[:-1]
    rows    = torch.div(starts, n_shift + 1, rounding_mode = "floor")
    cols    = starts - rows * (n_shift + 1)
    # labels[..., 1:] already dropped column 0, and a start at the last end has no document after it.
    keep    = (cols > 0) & (rows < n_rows) & (starts < ends[-1])
    flat    = torch.where(keep, rows * n_shift + cols - 1, n_rows * n_shift).to(token_count.device)
    drop    = torch.zeros(n_rows * n_shift + 1, dtype = torch.bool, device = token_count.device)
    drop.index_fill_(0, flat, True)
    return drop[:-1].reshape(token_count.shape)
pass


def count_batch_items(labels, attention_mask = None, input_ids = None, packed_seq_lengths = None,
                      unshifted = False, shift_labels = None):
    # All Unsloth Zoo code licensed under LGPLv3
    """Returns (count, short, degenerate) without a device sync; shift_labels are never re-shifted or re-masked."""
    degenerate = input_ids is not None and labels.ndim != input_ids.ndim
    if isinstance(shift_labels, torch.Tensor):
        return (shift_labels != -100).sum(), shift_labels.shape[-1] < 1, degenerate
    if unshifted:
        return (labels != -100).sum(), labels.shape[-1] < 1, degenerate
    short = labels.shape[-1] < 2
    token_count = (labels[..., 1:] != -100)
    if attention_mask is not None:
        # Only AND a mask of the same shape: a seq2seq mask is the encoder's.
        if attention_mask.shape != labels.shape:
            degenerate = True
        else:
            token_count &= (attention_mask[..., 1:] != 0)
    if token_count.ndim in (1, 2) and token_count.shape[-1] != 0:
        # Zero the N-1 packed boundaries, never subtract: collators often mask them already.
        boundaries = _packed_boundary_targets(packed_seq_lengths, token_count)
        if boundaries is not None:
            token_count = token_count & ~boundaries
    pass
    return token_count.sum(), short, degenerate
pass


def _unsloth_get_batch_samples(self, epoch_iterator, num_batches, device = None, *args, **kwargs):
    # All Unsloth Zoo code licensed under LGPLv3
    batch_samples = []
    num_items_in_batch = None

    m = _unwrap_training_wrappers(self.model)
    if hasattr(m, "get_base_model"):
        m = m.get_base_model()
    model_name = m.__class__.__name__
    is_csm = model_name == "CsmForConditionalGeneration"
    csm_depth_num_items_in_batch = 0 if is_csm else None

    # Read before the walk reassigns m: LlamaForSequenceClassification would match the patched _fast_forward.
    top_model = m
    is_encoder_decoder = bool(getattr(getattr(m, "config", None), "is_encoder_decoder", False))
    is_non_causal_head = any(head in model_name for head in NON_CAUSAL_HEADS)
    # Read every call, never cached: the rewriter may install it after a first count.
    unshifted = counts_unshifted_labels(top_model)
    convention = num_items_labels_convention(self.model)
    if convention is not None:
        unshifted = convention == "unshifted"

    forward_key = getattr(type(top_model), "forward", None)
    global ALLOWED_NUM_ITEMS_IN_BATCH
    cached = ALLOWED_NUM_ITEMS_IN_BATCH.get(model_name)
    if cached is not None and len(cached) > 2 and cached[2] is not forward_key:
        cached = None
    if cached is None:

        has_kwargs = False
        is_vlm = False
        while True:
            if not hasattr(m, "forward"): break
            if not hasattr(m.forward, "__qualname__"): break
            forward = m.forward

            if hasattr(forward, "__wrapped__"):
                __wrapped__ = forward.__wrapped__
                if hasattr(__wrapped__, "__wrapped__"):
                    __wrapped__ = __wrapped__.__wrapped__
                    if hasattr(__wrapped__, "__qualname__"):
                        forward = __wrapped__
            pass
            name = forward.__qualname__
            # Patched forwards may have qualnames lacking "CausalLM", so the class name is checked too.
            class_name = type(m).__name__
            if "ForConditionalGeneration" in name or "ForConditionalGeneration" in class_name \
                or "VisionText2Text" in name:
                is_vlm = True
            if is_vlm or "CausalLM" in name or "CausalLM" in class_name or "_fast_forward" in name:
                signature = inspect.signature(forward).parameters.values()
                has_kwargs = tuple(signature)[-1].kind == inspect._VAR_KEYWORD
                break
            if not hasattr(m, "model"): break
            m = m.model
        pass
        ALLOWED_NUM_ITEMS_IN_BATCH[model_name] = (has_kwargs, is_vlm, forward_key)
    else:
        has_kwargs, is_vlm = cached[0], cached[1]
    pass
    if convention is not None:
        has_kwargs = True

    for _ in range(num_batches):
        try:
            batch_samples += [next(epoch_iterator)]
        except StopIteration:
            break
    pass

    # Classification labels are unshifted: let Trainer count them for a custom loss.
    if is_non_causal_head and getattr(self, "compute_loss_func", None) is not None:
        counter = getattr(self, "_get_num_items_in_batch", None)
        if callable(counter):
            return batch_samples, counter(batch_samples, device)
        # transformers < 4.57 counts inside the get_batch_samples this replaces: same rule.
        try:
            count = sum(batch["labels"].ne(-100).sum() for batch in batch_samples) if batch_samples else None
        except (KeyError, TypeError, AttributeError):
            count = None
        if torch.is_tensor(count):
            if device is not None: count = count.to(device)
            if getattr(self.args, "average_tokens_across_devices", False):
                count = self.accelerator.gather(count).sum()
            if getattr(self.args, "n_gpu", 1) > 1 and count.dim() == 0:
                count = count.unsqueeze(0)
        return batch_samples, count

    # Samples may be lists (TRL's GRPO collator), so check for a Mapping before reading labels.
    labels_are_countable = getattr(
        batch_samples[0].get("labels") if len(batch_samples) > 0
        and isinstance(batch_samples[0], Mapping) else None, "ndim", None,
    ) is not None
    if unshifted:
        has_consumer = has_kwargs or (getattr(self, "compute_loss_func", None) is not None
                                      and is_encoder_decoder)
    else:
        has_consumer = has_kwargs or (getattr(self, "compute_loss_func", None) is not None
                                      and _loss_shifts_labels(self, top_model, is_encoder_decoder))
    if (not is_non_causal_head) and labels_are_countable and has_consumer:
        try:
            token_counts = []
            # Act on this only after the collectives: one rank skipping gather would hang the others.
            degenerate = False
            # Void the count only when every microbatch is short: a short one in a mixed group just adds 0.
            all_short = True
            for x in batch_samples:
                labels = x["labels"]
                input_ids = attention_mask = None
                if "input_ids" in x:
                    input_ids = x["input_ids"]
                    if not unshifted:
                        mark_static (input_ids, 0)
                        mark_dynamic(input_ids, 1)
                if "attention_mask" in x and not unshifted:
                    attention_mask = x["attention_mask"]
                    mark_static (attention_mask, 0)
                    mark_dynamic(attention_mask, 1)
                if "token_type_ids" in x and not unshifted:
                    token_type_ids = x["token_type_ids"]
                    mark_static (token_type_ids, 0)
                    mark_dynamic(token_type_ids, 1)
                if input_ids is not None and not unshifted and input_ids.ndim == 2:
                    # One same-length tensor left static pins input_ids' length, and Dynamo raises.
                    for value in x.values():
                        if torch.is_tensor(value) and value.shape[-2:] == input_ids.shape:
                            maybe_mark_dynamic(value, value.ndim - 1)
                count, short, bad = count_batch_items(
                    labels, attention_mask, input_ids,
                    None if unshifted else x.get("packed_seq_lengths"), unshifted = unshifted,
                    shift_labels = x.get("shift_labels"),
                )
                if csm_depth_num_items_in_batch is not None:
                    # CsmProcessor: -101 frames train the backbone only. Same frames as the forward's train_mask.
                    if labels.ndim != 2:
                        csm_depth_num_items_in_batch = None
                    else:
                        csm_depth_num_items_in_batch += ((labels != -100) & (labels != -101)).sum() \
                            * (top_model.config.num_codebooks - 1)
                if not short: all_short = False
                if bad: degenerate = True
                token_counts.append(count)
            pass
            num_items_in_batch = sum(token_counts)

            if self.args.average_tokens_across_devices:
                if getattr(self.args, "world_size", 1) > 1:
                    # Flags ride in the one gather: any degenerate rank voids the count, but all_short needs every rank.
                    count = torch.as_tensor(num_items_in_batch).reshape(()).to(torch.int64)
                    # Fill kernels, not torch.tensor(..., device = cuda): that is a blocking H2D copy.
                    flags = [torch.full((), int(flag), dtype = torch.int64, device = count.device)
                             for flag in (degenerate, all_short)]
                    # CSM's depth count rides along as a 4th column on every rank (same model everywhere).
                    if is_csm:
                        flags.append(torch.zeros_like(count) if csm_depth_num_items_in_batch is None
                                     else csm_depth_num_items_in_batch.reshape(()).to(count))
                    packed = torch.stack([count, *flags])
                    packed = self.accelerator.gather(packed).reshape(-1, packed.numel())
                    num_items_in_batch = packed[:, 0].sum()
                    if csm_depth_num_items_in_batch is not None:
                        csm_depth_num_items_in_batch = packed[:, 3].sum()
                    # One D2H read for both flags, not one per bool().
                    degenerate, all_short = (
                        bool(flag) for flag in torch.stack([packed[:, 1].any(), packed[:, 2].all()]).tolist()
                    )
                else:
                    num_items_in_batch = self.accelerator.gather(num_items_in_batch).sum()
            if torch.is_tensor(num_items_in_batch):
                if device is not None:
                    num_items_in_batch = num_items_in_batch.to(device)
                if getattr(self.args, "n_gpu", 1) > 1 and self.args.parallel_mode == ParallelMode.NOT_DISTRIBUTED:
                    # DataParallel scatters inputs, so give each GPU its own copy of the count.
                    num_items_in_batch = num_items_in_batch.unsqueeze(0).repeat(self.args.n_gpu)
            if torch.is_tensor(csm_depth_num_items_in_batch):
                if device is not None:
                    csm_depth_num_items_in_batch = csm_depth_num_items_in_batch.to(device)
                if getattr(self.args, "n_gpu", 1) > 1 and self.args.parallel_mode == ParallelMode.NOT_DISTRIBUTED:
                    csm_depth_num_items_in_batch = csm_depth_num_items_in_batch.unsqueeze(0).repeat(self.args.n_gpu)
            # Discard last, so every collective above ran on every rank.
            if degenerate or all_short: num_items_in_batch = None
        except Exception as exception:
            raise RuntimeError(exception)
    pass

    # Without a consumer the count normalises twice: training_step also divides by grad-accum steps.
    if (num_items_in_batch is not None
            and not getattr(self, "model_accepts_loss_kwargs", True)
            and getattr(self, "compute_loss_func", None) is None):
        num_items_in_batch = None

    if num_items_in_batch is not None and csm_depth_num_items_in_batch is not None:
        for sample in batch_samples:
            sample["_unsloth_csm_depth_num_items_in_batch"] = csm_depth_num_items_in_batch

    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: num_items_in_batch = {num_items_in_batch}")
    
    # torch.compiler.set_stance(skip_guard_eval_unsafe = True) fails here after warmup, so it is not used.
    return batch_samples, num_items_in_batch

# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
