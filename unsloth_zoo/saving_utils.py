# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "create_huggingface_repo",
    "merge_and_dequantize_lora",
    "merge_and_overwrite_lora",
    "MTP_CONFIG_KEY",
    "is_mtp_tensor_name",
    "mtp_head_is_present",
    "reconcile_mtp_config",
    "normalize_safe_serialization",
    "PartialLoraMergeError",
]
import warnings
from .peft_utils import get_lora_layer_modules
from .utils import _get_dtype, Version
from .host_copy import Parts, fast_copies_to_ram, to_ram
from .hf_utils import dtype_from_config
from unsloth_zoo.out_of_memory import is_out_of_memory
from .private_staging import keep_mode, precreate_private_temp
from .device_type import DEVICE_TYPE, DEVICE_TYPE_TORCH, device_empty_cache
from .expert_stacks import has_single_experts, shards_left_to_the_second_pass, stack_per_expert_weights, stacked_layout
from .saved_names import names_transformers_cannot_read
from .shard_names import _shard_name_stays_inside
from unsloth_zoo.temporary_patches.common import UNSLOTH_ENABLE_LOGGING, logger
from collections import defaultdict

# Import separately: convert_moe_packed_tensors_cpu is patch-only; combined import nulls both.
try:
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors
except (ImportError, ModuleNotFoundError):
    convert_moe_packed_tensors = None
try:
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors_cpu
except (ImportError, ModuleNotFoundError):
    convert_moe_packed_tensors_cpu = None
pass

MODEL_CARD = \
"""---
base_model: {base_model}
tags:
- text-generation-inference
- transformers
- unsloth
- {model_type}
- {extra}
language:
- en
---

# Uploaded finetuned {method} model

- **Developed by:** {username}
- **Finetuned from model :** {base_model}

This {model_type} model was trained 2x faster with [Unsloth](https://github.com/unslothai/unsloth) and Huggingface's TRL library.

[<img src="https://raw.githubusercontent.com/unslothai/unsloth/main/images/unsloth%20made%20with%20love.png" width="200"/>](https://github.com/unslothai/unsloth)
"""

import torch
try:
    import bitsandbytes as bnb
    _BNB_LINEAR4BIT = (bnb.nn.Linear4bit,)
except Exception:
    # Without bnb no 4bit layers exist, so isinstance checks against the empty tuple are False.
    bnb = None
    _BNB_LINEAR4BIT = ()
try:
    from huggingface_hub import get_token
except:
    try:
        from huggingface_hub.utils import get_token
    except:
        # For older versions of huggingface_hub
        from huggingface_hub.utils._token import get_token
    pass
pass
from transformers.modeling_utils import PushToHubMixin
from transformers.pytorch_utils import Conv1D
import copy
import json
import ntpath
import os
import bisect
import sys
from contextlib import contextmanager, nullcontext
import posixpath
import re
import stat
import types
from pathlib import Path
from typing import Union, List, Optional
import tempfile
import contextvars
import threading
from peft import PeftModelForCausalLM, PeftModel

def find_skipped_quantized_modules(model):
    skipped_modules = []
    quantized_modules = []
    for name, module in model.named_modules():
        if isinstance(module, _BNB_LINEAR4BIT):
            if hasattr(module.weight, 'quant_state') and module.weight.quant_state is not None:
                quantized_modules.append(name)
            else:
                skipped_modules.append(name)
        elif isinstance(module, torch.nn.Linear):
            skipped_modules.append(name)
    return skipped_modules, quantized_modules
pass

# vLLM fuses these before reading `llm_int8_skip_modules`, so the fused name must be listed verbatim.
_VLLM_FUSED_SKIP_MODULES = (
    (("q_proj", "k_proj", "v_proj"), "qkv_proj"),
    (("gate_proj", "up_proj"),       "gate_up_proj"),
)

# Transformers >= 4.52 uses `model.language_model.*`, vLLM `language_model.model.*`; twin in vllm_utils.py.
_VLLM_SKIP_MODULE_NAMESPACES = (
    ("model.language_model.", ("language_model.model.", "model.")),
    ("language_model.model.", ("model.language_model.", "model.")),
    ("model.visual.",         ("visual.",)),
    ("model.vision_tower.",   ("vision_tower.",)),
    ("model.audio_tower.",    ("audio_tower.",)),
)

def add_vllm_namespace_skip_module_aliases(skipped_modules):
    if not skipped_modules: return skipped_modules
    seen = set(skipped_modules)
    aliases = []
    for module_name in skipped_modules:
        if not isinstance(module_name, str): continue
        for prefix, replacements in _VLLM_SKIP_MODULE_NAMESPACES:
            if not module_name.startswith(prefix): continue
            tail = module_name[len(prefix):]
            # A bare namespace root matches every module under it, leaving the whole model unquantized.
            if not tail: continue
            for replacement in replacements:
                alias = replacement + tail
                if alias in seen: continue
                seen.add(alias)
                aliases.append(alias)
    pass
    if not aliases: return skipped_modules
    return list(skipped_modules) + sorted(aliases)
pass

def add_vllm_fused_skip_module_aliases(skipped_modules):
    """Alias only when every shard is skipped: vLLM cannot express a partially skipped fused module."""
    if not skipped_modules: return skipped_modules

    by_parent = {}
    for module_name in skipped_modules:
        if not isinstance(module_name, str) or "." not in module_name: continue
        parent, _, leaf = module_name.rpartition(".")
        by_parent.setdefault(parent, set()).add(leaf)
    pass

    aliases = []
    seen = set(skipped_modules)
    for parent, leaves in by_parent.items():
        for shard_names, fused_name in _VLLM_FUSED_SKIP_MODULES:
            if not set(shard_names).issubset(leaves): continue
            alias = f"{parent}.{fused_name}"
            if alias in seen: continue
            seen.add(alias)
            aliases.append(alias)
    pass
    if not aliases: return skipped_modules
    return list(skipped_modules) + sorted(aliases)
pass

def drop_skip_module_aliases_that_widen(skipped_modules, aliased, module_names):
    """Drop aliases that make Transformers skip more modules: it matches by prefix and suffix, not exact name."""
    if not module_names: return aliased
    added = [name for name in aliased if name not in set(skipped_modules)]
    if not added: return aliased

    # Check every matcher, since the reloading transformers may differ from the saver.
    safe = set(added)
    for build in _SKIP_MATCHERS:
        try:
            matches_any = build(list(skipped_modules))
            convertible = [name for name in module_names if not matches_any(name)]
        except Exception:
            # Cannot evaluate this matcher, so it cannot clear anything either.
            safe = set()
            break
        for alias in sorted(safe):
            try:
                widens = any(build([alias])(name) for name in convertible)
            except Exception:
                # A pathological entry can make re.match raise: treat the alias as unsafe.
                widens = True
            if widens: safe.discard(alias)
    pass
    if len(safe) == len(added): return aliased
    return list(skipped_modules) + [alias for alias in added if alias in safe]
pass

def _transformers_4x_skip_matcher(entries):
    """transformers 4.x `integrations/bitsandbytes.py::replace_with_bnb_linear`: an unanchored substring match."""
    entries = [e for e in entries if isinstance(e, str)]
    if not entries:
        return lambda name: False
    exact = set(entries)
    dotted = tuple(e + "." for e in entries)

    def matches(name):
        if name in exact: return True
        if name.rpartition(".")[2] in exact: return True   # the short-name clause
        return any(d in name for d in dotted)
    return matches
pass

def _transformers_5x_skip_matcher(entries):
    """Mirrors transformers 5.x `quantizers/quantizers_utils.py::should_convert_module`; entries are regexes."""
    entries = [e for e in entries if isinstance(e, str)]
    if not entries:
        return lambda name: False
    suffixes = tuple(entries)
    try:
        pattern = re.compile("|".join(f"(?:{e})\\.|(?:{e})" for e in entries))
    except re.error:
        def slow(name):
            return any(re.match(f"{k}\\.", name) or re.match(f"{k}", name) or
                       name.endswith(k) for k in entries)
        return slow

    def matches(name):
        return bool(pattern.match(name)) or name.endswith(suffixes)
    return matches
pass

def _unsloth_patched_skip_matcher(entries):
    """5.x plus the whole-dot-component clause that patching_utils.py adds."""
    entries = [e for e in entries if isinstance(e, str)]
    if not entries:
        return lambda name: False
    base = _transformers_5x_skip_matcher(entries)
    exact = set(entries)

    def matches(name):
        return base(name) or bool(exact.intersection(name.split(".")))
    return matches
pass

# Every matcher a checkpoint written by this module can later be loaded with.
_SKIP_MATCHERS = (
    _transformers_4x_skip_matcher,
    _transformers_5x_skip_matcher,
    _unsloth_patched_skip_matcher,
)

def vllm_compatible_skip_modules(skipped_modules, module_names = None):
    """Fused aliases come first, so that they also get their namespace twins."""
    aliased = add_vllm_namespace_skip_module_aliases(
        add_vllm_fused_skip_module_aliases(skipped_modules)
    )
    return drop_skip_module_aliases_that_widen(skipped_modules, aliased, module_names)
pass

def create_huggingface_repo(
    model,
    repo_id,
    private = False,
    token = None,
):
    # All Unsloth Zoo code licensed under LGPLv3
    assert(type(repo_id) is str)
    if repo_id.count("/") != 1:
        raise TypeError(f"Unsloth: You are pushing to Hugging Face, but {repo_id} is not a valid repo.")

    from huggingface_hub import ModelCard, HfApi
    if token is None: token = get_token()
    api = HfApi(token = token)
    repo_url = api.create_repo(
        repo_id = repo_id,
        private = private,
        exist_ok = True,
    )
    # create_repo with exist_ok=True keeps an existing public repo public: refuse before the first upload.
    if private:
        _is_private = _error = None
        try:
            _is_private = getattr(api.repo_info(repo_id = repo_id, repo_type = "model"), "private", None)
        except Exception as exc:
            _error = exc
        if _is_private is None:
            raise RuntimeError(
                f"Unsloth: private=True was requested, but the Hugging Face Hub did not say whether {repo_id!r} is "
                "private. Stopping the upload so private weights are not published. Check your connection and token, "
                "then try again."
            ) from _error
        if not _is_private:
            raise RuntimeError(
                f"Unsloth: private=True was requested but the Hugging Face repo {repo_id!r} already exists and is "
                "public. Refusing to upload so private weights are not published. Make the repo private on the Hub, "
                "push to a new repo id, or pass private=False."
            )
    username = repo_id.split("/")[0]

    from .hub_card import hub_card_exists
    if hub_card_exists(api, repo_id) is not False:
        return username, repo_id, api

    # A local path in the card fails Hugging Face validation.
    base_model = model.config._name_or_path
    if os.path.exists(base_model) and os.path.isdir(base_model):
        original_model_id = get_original_model_id(base_model)
        if original_model_id is not None and not os.path.exists(original_model_id):
            base_model = original_model_id
        else:
            base_model = repo_id

    content = MODEL_CARD.format(
        username   = username,
        base_model = base_model,
        model_type = model.config.model_type,
        method     = "",
        extra      = "unsloth",
    )
    card = ModelCard(content)
    card.push_to_hub(repo_id, token = token, commit_message = "Unsloth Model Card")
    return username, repo_id, api
pass


from huggingface_hub import (
    snapshot_download,
    hf_hub_download,
    HfFileSystem,
)
from safetensors import safe_open
from safetensors.torch import save_file
from .safetensors_pread import pread_backend_kwargs
from tqdm import tqdm as ProgressBar
import os, shutil, re, functools

# Flush the allocator only after a large-tensor merge: doing it per key stalls the GPU.
_EMPTY_CACHE_BYTES_THRESHOLD = 256 * 1024 * 1024


@functools.lru_cache(maxsize = 1)
def _active_merge_device():
    """DEVICE_TYPE_TORCH drops MPS, which the MLX backend's on-host merge needs."""
    if torch.cuda.is_available():
        return "cuda"  # PyTorch ROCm aliases the cuda API, so this also covers HIP
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
pass


def _merge_non_blocking():
    # torch 2.11: a non-blocking bf16/fp16 -> fp32 copy from CPU to MPS returns wrong values.
    return _active_merge_device() != "mps"
pass

# Dequant base only where quant error swamps the delta; it regresses Qwen2.5.
_DEQUANT_MERGE_BASE_MODEL_TYPES = frozenset({"falcon_h1"})


def _model_type_needs_dequant_merge_base(model) -> bool:
    """UNSLOTH_QLORA_MERGE_BASE=dequant|original overrides the choice by architecture."""
    choice = os.environ.get("UNSLOTH_QLORA_MERGE_BASE", "auto").strip().lower()
    if choice in ("dequant", "dequantized", "4bit"): return True
    if choice in ("original", "16bit"): return False
    try:
        cfg = getattr(model, "config", None)
        mt = (getattr(cfg, "model_type", "") or "").lower()
    except Exception:
        return False
    return mt in _DEQUANT_MERGE_BASE_MODEL_TYPES


def _is_bnb_4bit_base(module):
    if module is None: return False
    weight = getattr(module, "weight", None)
    if weight is None: return False
    if weight.__class__.__name__ != "Params4bit": return False
    return getattr(weight, "quant_state", None) is not None
pass


# Round to nearest drops LoRA deltas below half a 16-bit ulp of W; stochastic rounding keeps them on average.
_MERGE_ROUNDING_MODES = ("auto", "nearest", "stochastic")
_MERGE_ROUNDING_DEFAULT = "auto"
_MERGE_KEEP = 0.98
_MERGE_SAMPLE_ROWS = 256
_SR_CHUNK = 1 << 24
_SR_POOL = 1 << 20


def _merge_rounding_mode():
    mode = os.environ.get("UNSLOTH_MERGE_ROUNDING", _MERGE_ROUNDING_DEFAULT).strip().lower()
    if mode in ("sr", "stochastic_rounding"): mode = "stochastic"
    if mode in ("rtn", "round_to_nearest", ""): mode = "nearest"
    if mode not in _MERGE_ROUNDING_MODES:
        warnings.warn(
            f"Unsloth: UNSLOTH_MERGE_ROUNDING={mode!r} is not one of {_MERGE_ROUNDING_MODES}; "
            "using round to nearest.", stacklevel = 2,
        )
        return "nearest"
    return mode
pass


def _hash32(x):
    # murmur3's 32-bit finalizer in int64: products wrap alike on every device; the mask keeps the low half.
    x = (x ^ (x >> 16)) * 0x85EBCA6B & 0xFFFFFFFF
    x = (x ^ (x >> 13)) * 0xC2B2AE35 & 0xFFFFFFFF
    return x ^ (x >> 16)
pass


@functools.lru_cache(maxsize = 2)
def _random_pool(size, bits, device):
    # `bits` random bits per entry, the same list on every device.
    return (_hash32(torch.arange(1, size + 1, device = device)) >> (32 - bits)).to(torch.int32)
pass


def _random_rows(key, first, rows, cols, bits, device):
    """`bits` random bits for each weight of `rows` rows. A row is a piece of one fixed random list, from a place given by the
    tensor's name and the row: a copy instead of a random number per weight."""
    import zlib
    pool = _random_pool(_SR_POOL * max(1, -(-2 * cols // _SR_POOL)), bits, str(device))
    place = _hash32(torch.arange(first, first + rows, device = device) & 0xFFFFFFFF)
    place = _hash32(place ^ zlib.crc32(str(key).encode("utf-8"))) % (pool.numel() - cols + 1)
    return pool.unfold(0, cols, 1).index_select(0, place)
pass


def _stochastic_round(W, dtype, key):
    """Unbiased (E[out] == W) rounding, seeded by `key` so a merge is bit-reproducible."""
    if dtype not in (torch.bfloat16, torch.float16) or W.dtype != torch.float32 or W.numel() == 0:
        return W.to(dtype)
    flat = W.reshape(-1, W.shape[-1] if W.dim() else 1)
    out = torch.empty(flat.shape, dtype = dtype, device = flat.device)
    # On a CPU the temporaries of a chunk stay in its caches.
    step = max(1, (_SR_CHUNK if flat.device.type != "cpu" else _SR_CHUNK >> 4) // flat.shape[1])
    for start in range(0, flat.shape[0], step):
        x = flat[start : start + step].contiguous()
        noise = _random_rows(key, start, *x.shape, 16 if dtype == torch.bfloat16 else 24, x.device)
        if dtype == torch.bfloat16:
            # 16 random bits below the bfloat16 mantissa, then truncated.
            y = noise.add_(x.view(torch.int32)).bitwise_and_(-65536).view(torch.float32)
            finite = torch.isfinite(x)
            out[start : start + step] = y if finite.all() else torch.where(finite, y, x)
            continue
        r = x.to(dtype)
        err = x - r.float()
        bits = r.view(torch.int16).to(torch.int32) & 0xFFFF
        sign = bits & 0x8000
        mag = bits & 0x7FFF
        away_from_zero = (err > 0) ^ (sign != 0)
        nb_bits = torch.where(away_from_zero, mag + 1, mag - 1) | sign
        nb_bits = torch.where(mag == 0, torch.where(err < 0, 0x8001, 0x0001), nb_bits)
        nb_bits = torch.where(nb_bits >= 0x8000, nb_bits - 0x10000, nb_bits)
        nb = nb_bits.to(torch.int16).view(dtype)
        p = err.abs() / (nb.float() - r.float()).abs()
        out[start : start + step] = torch.where(noise.to(torch.float32) * (1.0 / (1 << 24)) < p, nb, r)
    return out.view(W.shape)
pass


def _sample_rows(W):
    # A copy of rows spread over W; a stack of experts counts as one long list of rows.
    total = W.shape[:-1].numel()
    rows = torch.arange(0, total, max(1, total // _MERGE_SAMPLE_ROWS), device = W.device)
    return W[torch.unravel_index(rows, W.shape[:-1])].float()
pass


def _with_base_rows(merged, base_rows):
    # A copy or view of `merged` loses this: auto mode then rounds it stochastically, which never drops a LoRA.
    merged._unsloth_base_rows = base_rows
    return merged
pass


def _nearest_keeps_lora(W, base_rows, dtype):
    want = _sample_rows(W)
    change = want - base_rows
    # Unchanged rows (unseen tokens, experts without a LoRA): the sample may miss the rows the LoRA is in.
    if not change.ne(0).any(-1).all(): return False
    return bool(((want.to(dtype).float() - base_rows) * change).sum() >= _MERGE_KEEP * change.square().sum())
pass


def _round_merged_weight(W, dtype, key):
    base_rows = W.__dict__.pop("_unsloth_base_rows", None)
    if dtype not in (torch.bfloat16, torch.float16) or W.dtype != torch.float32: return W
    mode = _merge_rounding_mode()
    if mode == "nearest" or (mode == "auto" and base_rows is not None and _nearest_keeps_lora(W, base_rows, dtype)):
        return W
    del base_rows
    return _stochastic_round(W, dtype, key)
pass


def _store_merged(W, dtype, key):
    # `dtype` must be the one stored: a second cast (fp16 model, bf16 checkpoint) rounds the delta away.
    return _round_merged_weight(W, dtype, key).to(dtype)
pass


def _swapped_resident(module):
    try:
        from .block_swap import swapped_weights_resident
    except Exception:
        import contextlib
        return contextlib.nullcontext()
    return swapped_weights_resident(module)


def _merge_lora(W, lora_stats, name, use_dequant_base = False):
    if lora_stats.lora_A is None or lora_stats.lora_B is None: return W
    if (W.ndim > 2 and lora_stats.lora_A.shape[1:] == W.shape[1:] and lora_stats.lora_B.shape[0] == W.shape[0]
            and getattr(getattr(lora_stats, "module", None), "groups", 1) == 1):
        flat = copy.copy(lora_stats)
        flat.lora_A, flat.lora_B = lora_stats.lora_A.flatten(1), lora_stats.lora_B.flatten(1)
        return _merge_lora(W.flatten(1), flat, name).unflatten(1, W.shape[1:])
    if W.ndim != 2:
        raise ValueError(
            f"Unsloth: cannot merge a LoRA adapter into `{name}`, whose weight has shape "
            f"{tuple(W.shape)}. Only linear layers and convolutions without groups can be "
            "merged, and this target is neither (a convolution with groups, most likely, "
            "sharing its name with a layer that is a legitimate target).\n"
            "Exclude it from `target_modules` with a more specific pattern, for example a "
            "regex that anchors on the parent module, then merge again.\n"
            "If you believe this target should be mergeable, please report it at "
            "https://github.com/unslothai/unsloth-zoo/issues with your model name and this "
            "message."
        )
    # Conv1D (GPT-2) checkpoints store (in, out): merge in (out, in) like PEFT and flip back.
    flip = getattr(lora_stats, "fan_in_fan_out", False)
    if flip: W = W.t()
    device = _active_merge_device()
    # A live 4bit base is taken as QLoRA, so a 16bit-trained adapter reloaded in 4bit also uses dequant(W4).
    if use_dequant_base and (
        _is_bnb_4bit_base(getattr(lora_stats, "module", None))
        or _is_packed_nvfp4_linear(getattr(lora_stats, "module", None))
    ):
        try:
            with _swapped_resident(lora_stats.module):
                W_dq = dequantize_module_weight(lora_stats.module)
        except Exception as e:
            raise RuntimeError(
                f"Unsloth: could not dequantize the 4bit base for `{name}` during merged_16bit "
                "export of a model that requires dequant(W4) as the merge base. Falling back to "
                "the 16bit base would corrupt this checkpoint, so the merge was aborted. Free GPU "
                "memory (or merge on CPU) and retry."
            ) from e
        if tuple(W_dq.shape) == tuple(W.shape):
            W = W_dq
        # A shape mismatch is structural (e.g. vocab resize): keep the 16bit W for the resize below.
    W = W.to(device, dtype = torch.float32, non_blocking = _merge_non_blocking())
    lora_B = lora_stats.lora_B.to(device, dtype = torch.float32, non_blocking = _merge_non_blocking())
    lora_A = lora_stats.lora_A.to(device, dtype = torch.float32, non_blocking = _merge_non_blocking())
    module = getattr(lora_stats, "module", None)
    if (lora_B.shape[0] != W.shape[0] or getattr(lora_stats, "is_vocab", False)) and not (
        _is_packed_gguf_linear(module) or _is_packed_nvfp4_linear(module)
    ):
        live = getattr(module, "weight", None)
        if live is not None and live.device.type != "meta" and tuple(live.shape) == (lora_B.shape[0], W.shape[1]):
            W = _with_live_vocab_rows(W, live)
    # Handle vocab resize: LoRA may have more rows than base safetensors weight
    if lora_B.shape[0] != W.shape[0]:
        new_size = lora_B.shape[0]
        W_new = torch.zeros(new_size, W.shape[1], dtype=W.dtype, device=W.device)
        W_new[:min(W.shape[0], new_size)] = W[:new_size]
        W = W_new
    base_rows = _sample_rows(W.t() if flip else W)
    W = W.addmm_(lora_B, lora_A, alpha=lora_stats.alpha)
    # DoRA as in PEFT: W0 + delta is scaled by m / (L2 norm of each output row).
    magnitude = getattr(lora_stats, "magnitude", None)
    if magnitude is not None:
        magnitude = magnitude.to(device, dtype = torch.float32, non_blocking = _merge_non_blocking()).reshape(-1)
        if magnitude.shape[0] != W.shape[0]:
            raise ValueError(
                f"Unsloth: DoRA magnitude for `{name}` has {magnitude.shape[0]} entries but the "
                f"merged weight has {W.shape[0]} output rows."
            )
        weight_norm = torch.linalg.norm(W, dim = 1).clamp_min(1e-9)
        W = (magnitude / weight_norm).unsqueeze(1) * W
    if not torch.isfinite(torch.amax(W)).item():
        raise ValueError('Unsloth: Merge failed as there are infinite elements in ' + name)
    return _with_base_rows(W.t().contiguous() if flip else W, base_rows)
pass


def _with_live_vocab_rows(W, live, chunk = 8192):
    # Edits W in place: callers pass a private buffer. float8 and int live weights are skipped as scaled codes.
    if not live.dtype.is_floating_point or live.element_size() < 2: return W
    if not live.dim(): return W if torch.equal(W.to(live.dtype), live.detach().to(W.device)) else live.detach().to(W.device, W.dtype)
    rows, old = live.shape[0], W.shape[0]
    out = W if rows == old else W[:rows] if rows < old else torch.cat([W, W.new_zeros(rows - old, *W.shape[1:])])
    for i in range(0, min(rows, old), chunk):
        k = min(i + chunk, rows, old)
        live_rows = live[i:k].detach()
        # On W's device, so an unchanged CPU table is never staged on the accelerator.
        live_rows = live_rows.to(W.device)
        changed = (W[i:k].to(live_rows.dtype) != live_rows).reshape(k - i, -1).any(1)
        if changed.any(): out[i:k][changed] = live_rows.to(W.dtype)[changed]
    if rows > old:
        out[old:] = live[old:].detach().to(W.device, W.dtype)
    return out
pass


def _get_active_adapter(module):
    adapters = getattr(module, "active_adapters", None)
    if adapters is None:
        adapters = getattr(module, "active_adapter", "default")
    if isinstance(adapters, (list, tuple)):
        if len(adapters) > 1:
            raise ValueError("Unsloth: Merged export requires a single active adapter.")
        return adapters[0] if adapters else None
    return adapters
pass


def _has_active_adapter(module):
    adapter = _get_active_adapter(module)
    for attr in ("lora_A", "lora_embedding_A"):
        try:
            if adapter in getattr(module, attr): return True
        except Exception:
            continue
    return False
pass


_PACKED_NVFP4_COMPANION_SUFFIXES = (
    ".weight_scale",
    ".weight_global_scale",
    ".input_global_scale",
    ".input_scale",
    ".weight_zero_point",
)


def _is_packed_nvfp4_linear(module) -> bool:
    if module is None:
        return False
    params = getattr(module, "_parameters", None)
    if not isinstance(params, dict):
        return False
    packed = params.get("weight_packed")
    scale = params.get("weight_scale")
    global_scale = params.get("weight_global_scale")
    return (
        isinstance(packed, torch.Tensor)
        and packed.dtype == torch.uint8
        and packed.dim() == 2
        and isinstance(scale, torch.Tensor)
        and isinstance(global_scale, torch.Tensor)
    )


def _is_packed_gguf_linear(module) -> bool:
    """Reading `.weight` of a packed GGUF linear or head decodes the whole matrix."""
    if module is None or _is_packed_nvfp4_linear(module):
        return False
    params = getattr(module, "_parameters", None)
    if isinstance(params, dict) and params.get("weight_packed") is not None:
        return True
    return bool(getattr(module, "_unsloth_packed_lm_head", False))


def _get_modules_to_save_weight(module, attr = "weight"):
    modules_to_save = getattr(module, "modules_to_save", None)
    if modules_to_save is None:
        return None

    # A head's weight and bias must come from the same active adapter as the LoRA factors.
    for key in (_get_active_adapter(module),):
        try:
            candidate = modules_to_save[key]
            if hasattr(candidate, attr):
                return getattr(candidate, attr)
        except Exception:
            continue

    if hasattr(module, "active_adapters") or hasattr(module, "active_adapter"):
        return getattr(getattr(module, "original_module", None), attr, None)

    # Legacy wrappers without an active-adapter API.
    for _, candidate in modules_to_save.items():
        if hasattr(candidate, attr):
            return getattr(candidate, attr)

    return None


def check_if_quantized(module: torch.nn.Module) -> bool:
    # All Unsloth Zoo code licensed under LGPLv3
    # Adapted from https://github.com/huggingface/peft/blob/main/src/peft/utils/integrations.py
    if _is_packed_gguf_linear(module) or _is_packed_nvfp4_linear(module):
        return True
    if not hasattr(module, "weight"): return False

    if hasattr(module, "W_q"):
        return True
    elif type(module.weight).__module__.startswith("torchao."):
        # The class's module name identifies torchao weights without importing torchao.
        return True

    weight = module.weight
    if not isinstance(weight, torch.nn.Parameter):
        if isinstance(weight, torch.Tensor):
            # FSDP-specific edge case.
            return False
        return False

    cls_name = weight.__class__.__name__
    if cls_name not in ("Params4bit", "Int8Params"):
        return False

    quant_state = getattr(module, "state", None)
    device = weight.device
    is_cpu = device.type == torch.device("cpu").type
    return True
pass


def _state_dict_tensors(module):
    """In inference mode state_dict() raises for torchao's Float8Tensor weights (load_in_fp8) as it detaches them."""
    try:
        return module.state_dict()
    except RuntimeError as error:
        if "inference tensor" not in str(error):
            raise
    return collections.OrderedDict(
        (key, value.data if isinstance(value, torch.nn.Parameter) else value)
        for key, value in module.state_dict(keep_vars = True).items()
    )
pass


def expand_module_keys(name, module, original_keys):
    # All Unsloth Zoo code licensed under LGPLv3
    keys = module.state_dict(keep_vars = True).keys()
    for key in keys: original_keys.add(name + "." + key)
    return original_keys
pass


from peft.utils.integrations import dequantize_module_weight
_peft_dequantize_module_weight = dequantize_module_weight


def _dequantize_packed_nvfp4_linear(module: torch.nn.Module) -> torch.Tensor:
    params = module._parameters
    packed = params["weight_packed"]
    scale = params["weight_scale"]
    global_scale = params["weight_global_scale"]
    dtype = getattr(module, "_unsloth_nvfp4_dtype", None)
    if not isinstance(dtype, torch.dtype):
        qs = getattr(getattr(module, "weight", None), "quant_state", None)
        dtype = getattr(qs, "dtype", None)
    if not isinstance(dtype, torch.dtype):
        dtype = torch.bfloat16
    target_device = scale.device
    if packed.device != target_device:
        packed = packed.to(target_device)
    if global_scale.device != target_device:
        global_scale = global_scale.to(target_device)
    _unsloth_nvfp4_dequantize = None
    # Only once Unsloth is loaded: importing it here would patch transformers mid-save.
    if "unsloth" in sys.modules:
        try:
            from unsloth.kernels.nvfp4 import nvfp4_dequantize as _unsloth_nvfp4_dequantize
        except Exception:
            _unsloth_nvfp4_dequantize = None
    if _unsloth_nvfp4_dequantize is not None:
        return _unsloth_nvfp4_dequantize(packed, scale, global_scale, dtype)
    rows, half = packed.shape
    codes = torch.stack((packed & 0x0F, packed >> 4), dim = -1).reshape(rows, half * 2).to(torch.int32)
    mag = codes & 7
    e, m = (mag >> 1).to(torch.float32), (mag & 1).to(torch.float32)
    values = torch.where(mag >= 2, (m + 2.0) * torch.exp2(e - 2.0), m * 0.5)
    values = values * (1.0 - 2.0 * ((codes >> 3) & 1).to(torch.float32))
    group_scale = scale.to(torch.float32) / global_scale.to(torch.float32).reshape(-1).narrow(0, 0, 1)
    groups = group_scale.shape[1]
    group_scale = group_scale.unsqueeze(-1).expand(rows, groups, 16).reshape(rows, -1).narrow(1, 0, half * 2)
    return (values * group_scale).to(dtype)


def dequantize_module_weight(module: torch.nn.Module) -> torch.Tensor:
    if _is_packed_nvfp4_linear(module):
        return _dequantize_packed_nvfp4_linear(module)
    return _peft_dequantize_module_weight(module)
import collections
import numpy as np
import inspect
from tqdm import tqdm as ProgressBar
from dataclasses import dataclass

def _is_conv1d_layout(module):
    source = getattr(module, "source_cls", None)
    return isinstance(module, Conv1D) or (isinstance(source, type) and issubclass(source, Conv1D))
pass


@dataclass
class LoraStats:
    module : torch.nn.Module
    lora_A : torch.Tensor
    lora_B : torch.Tensor
    alpha  : float
    magnitude : object = None   # DoRA lora_magnitude_vector weight (None for plain LoRA)
    parameter_name : object = None  # PEFT ParamWrapper target (MoE experts), e.g. "up_proj"
    lora_B_bias : object = None     # PEFT lora_bias=True: lora_B's bias, merged into the base bias
    is_vocab : bool = False         # base layer of the input / output embeddings
    fan_in_fan_out : bool = False   # checkpoint stores the weight (in, out): Conv1D, incl. bnb-quantized Conv1D
    experts_module : object = None  # ParamWrapper: the experts module holding the stack (below every wrapper)
    delta_transposed : object = None  # ParamWrapper: True if PEFT's per-expert delta is (B_e @ A_e).T, None if unknown
    bias_already_merged : bool = False  # active adapter's lora_B_bias was already merged into base_layer.bias
    merged_other_lora_biases : tuple = ()  # (alpha, lora_B_bias) for other merged adapters with lora_bias=True
    parts : tuple = ()              # the LoRAs this one puts together for a tensor the file stores fused
pass


def _capture_merged_lora_biases(module, stats):
    merged = getattr(module, "merged_adapters", None) or ()
    if not merged:
        return
    active = _get_active_adapter(module)
    lora_B = getattr(module, "lora_B", None)
    scaling = getattr(module, "scaling", None)
    lora_bias_flags = getattr(module, "lora_bias", None)
    other = []
    for adapter in merged:
        if lora_B is None or adapter not in lora_B:
            continue
        b_bias = getattr(lora_B[adapter], "bias", None)
        if b_bias is None:
            continue
        if isinstance(lora_bias_flags, dict) and not lora_bias_flags.get(adapter, False):
            continue
        if adapter == active:
            stats.bias_already_merged = True
        elif isinstance(scaling, dict) and adapter in scaling:
            other.append((scaling[adapter], b_bias))
    if other:
        stats.merged_other_lora_biases = tuple(other)
pass


def _paramwrapper_delta_transposed(module):
    # PEFT 0.19+ swaps a non-`is_transposed` stack, PEFT 0.18 never does; a square stack's shape cannot tell.
    return not bool(getattr(module, "_did_swap_in_out_features", False))
pass


def _innermost_base_layer(module):
    while hasattr(module, "base_layer"):
        module = module.base_layer
    return module
pass


def assert_same_keys(model, new_state_dict):
    # Must resolve the base model as create_lora_statistics does, or the keys are not comparable.
    inner_model = find_lora_base_model(model)

    def _should_ignore(key: str) -> bool:
        # The merged state_dict intentionally omits LoRA factors and DoRA magnitudes.
        return (
            "modules_to_save" in key
            or "original_module" in key
            or ".quant_linear_module." in key
            or ".lora_A" in key
            or ".lora_B" in key
            or ".lora_embedding" in key
            or ".lora_magnitude_vector" in key
        )

    def _normalize(key: str) -> str:
        # The export writes a packed GGUF linear's `weight_packed` as `weight`.
        if key.endswith(".weight_packed"):
            key = key[:-len("_packed")]
        elif key.endswith(".qweight"):
            key = key[:-len("qweight")] + "weight"
        if not (key.endswith(".weight") or key.endswith(".bias")):
            return ""
        key = key.replace(".base_layer", "")
        key = key.replace(".modules_to_save.default", "")
        key = key.replace(".original_module", "")
        key = key.replace(".lora_A.default", ".lora_A")
        key = key.replace(".lora_B.default", ".lora_B")
        return key

    original_keys = {
        k
        for k in (_normalize(x) for x in inner_model.state_dict(keep_vars = True).keys())
        if k and not _should_ignore(k)
    }
    new_keys = {
        k
        for k in (_normalize(x) for x in new_state_dict.keys())
        if k and not _should_ignore(k)
    }

    # Tied lm_head / embed_tokens weights may be absent from either side, so exclude both.
    base_model = inner_model.model if hasattr(inner_model, "model") else inner_model
    tie_word_embeddings = getattr(
        getattr(base_model, "config", None), "tie_word_embeddings", False
    )
    if tie_word_embeddings:
        _tied_suffixes = ("lm_head.weight", "embed_tokens.weight")
        original_keys = {k for k in original_keys if not any(k.endswith(s) for s in _tied_suffixes)}
        new_keys      = {k for k in new_keys      if not any(k.endswith(s) for s in _tied_suffixes)}

    difference = original_keys ^ new_keys
    if len(difference) != 0:
        raise RuntimeError(f"Unsloth: Extracted keys = {difference} do not match!")
pass


def _get_lora_scaling(module):
    # All Unsloth Zoo code licensed under LGPLv3
    # 0.0 if unresolved so counts align. (#2966)
    active_adapter = _get_active_adapter(module)
    try:
        return module.scaling[active_adapter]
    except Exception:
        return 0.0
pass


# Trained parameters that belong to the adapter, or that the save writes by itself.
_NO_BASE_WEIGHT = re.compile(
    r"\.lora_|\.modules_to_save\.|\.original_module\.|\.trainable_tokens_|\.token_adapter\.|_unsloth_mtp_head\."
)


def trained_base_weights(model):
    """({name: module} whose weight trains, {name: bias} that trains, [other trained names]), all without those of the LoRA
    and those offloaded from the model, which cannot train."""
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    weights, biases, others = {}, {}, []
    vocab = []
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        try: vocab.append(getattr(base, getter)())
        except Exception: pass
    for name, param in base.named_parameters():
        if not param.requires_grad or param.is_meta or not param.is_floating_point() or _NO_BASE_WEIGHT.search(f".{name}"): continue
        owner, _, leaf = name.rpartition(".")
        module = base.get_submodule(owner)
        # The merge always takes the tables from the model.
        if any(module is table for table in vocab): continue
        # A quantized weight does not train, although a torchao load leaves `requires_grad` set.
        if (leaf == "weight" and check_if_quantized(module)) or type(param).__module__.startswith("torchao."): continue
        if leaf == "bias":
            biases[owner.removesuffix(".base_layer")] = param
        elif leaf == "weight" and not owner.endswith(".base_layer"):
            weights[owner] = module
        else:
            others.append(name)
    return weights, biases, others
pass


def _refuse_trained_weights_the_merge_leaves_out(names):
    if names: raise RuntimeError(
        f"Unsloth: {len(names)} weights of the base model were trained beside the LoRA, for example `{names[0]}`, and "
        "this merge reads them from the original checkpoint, so it would leave their training out. Nothing was written. "
        "Update Unsloth, or save with `model.merge_and_unload().save_pretrained(...)`."
    )
pass


def _trained_tensors(model, state_dict):
    """{name: {name or tied name: tensor}} of what trained_base_weights finds, without the weights under a LoRA."""
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    weights, biases, others = trained_base_weights(model)
    params = {f"{name}.weight" : module.weight for name, module in weights.items()}
    params.update((f"{name}.bias", bias) for name, bias in biases.items())
    params.update((name, base.get_parameter(name)) for name in others if ".base_layer." not in name)
    if not params: return {}
    tied = defaultdict(set)
    for name, param in base.named_parameters(remove_duplicate = False): tied[id(param)].add(name)
    # Block swapping empties the parameters; the state dict has their values.
    return {name : {
        n : (state_dict[n] if isinstance(state_dict.get(n), torch.Tensor) else param).detach()
        for n in (name, *sorted(tied[id(param)] - {name, name.replace(".bias", ".base_layer.bias")}))
    } for name, param in params.items()}
pass


# `score`, `classifier.0` or `classifier.dense`, but no layer of a stack; it sits beside the backbone.
_NEW_HEAD = re.compile(r"[^.]+(\.\d+)?(\.[^.\d]+)*")


def _place_trained_tensors(model, tensors, headers, model_class_name):
    """({name in the checkpoint: tensor}, {name: module} of the heads it lacks, [other names it lacks])."""
    stored = {}
    for key, entry in ((k, v) for header in headers for k, v in header.items() if k != "__metadata__"):
        stored[re.sub(r"\.(weight_packed|qweight)$", ".weight", key)] = (
            tuple(entry["shape"]) if entry["dtype"] in ("BF16", "F16", "F32", "F64") else None)
    placed, left = {}, {}
    # The renames know layers by their weight, so a bias is looked up as one.
    for leaf in (".weight", ".bias", ""):
        def layer(name): return name.removesuffix(leaf) if leaf else name
        mine = lambda name: name.endswith(leaf) if leaf else not name.endswith((".weight", ".bias"))
        as_weights = {f"{layer(key)}.weight" : key for key in stored if mine(key)}
        # Each name has a tensor object of its own, which tells its key after the renames.
        names = {id(tensor) : name for name, same in tensors.items() for n, tensor in same.items() if mine(n)}
        if not names: continue
        converted = _convert_lora_keys_to_safetensor_format(
            defaultdict(lambda: None, {layer(n) : tensor for same in tensors.values() for n, tensor in same.items() if mine(n)}),
            list(as_weights), model_class_name = model_class_name,
        )
        # Those gone from `converted` are part of a bias that the checkpoint stores fused.
        left.update(dict.fromkeys((names[id(tensor)] for tensor in converted.values() if id(tensor) in names), False))
        for key, tensor in converted.items():
            found = as_weights.get(f"{key}.weight") or as_weights.get(f"{key}.linear.weight")
            name = names.get(id(tensor))
            if found is None: continue
            if stored[found] in (None, tuple(tensor.shape)):
                placed[found] = tensor
                left.pop(name, None)
            elif name in left: left[name] = True
    base = model.get_base_model() if isinstance(model, PeftModel) else model
    backbone, heads = getattr(base, "base_model_prefix", ""), {}
    for name, other_shape in list(left.items()):
        owner, _, leaf = name.rpartition(".")
        if not other_shape and leaf in ("weight", "bias") and _NEW_HEAD.fullmatch(owner) \
            and backbone in base._modules and not name.startswith(f"{backbone}."):
            heads[owner] = base.get_submodule(owner)
            del left[name]
    return placed, heads, list(left)
pass


@torch.inference_mode
def create_lora_statistics(model, merge_into_original = False, return_state_dict = True):
    # All Unsloth Zoo code licensed under LGPLv3
    Linear_LoRA_Layers = get_lora_layer_modules()
    Linear_LoRA_Layers = tuple(x[0] for x in Linear_LoRA_Layers)

    lora_weights = collections.defaultdict(lambda: LoraStats(None, None, None, 0))
    module_count, lora_A_count, lora_B_count, scaling_count = 0, 0, 0, 0

    remove_keys = set()
    keep_keys   = set()
    _embedding_lora_keys = set()
    _untargeted_keys = set()
    _keep_downloaded_keys = set()
    _composite_weight_keys = {}
    _packed_gguf_modules = {}
    _token_tables = {} if merge_into_original else None

    inner_model = find_lora_base_model(model)
    for name, module in inner_model.named_modules():
        if name == "": continue
        adapter_path, _, adapter = name.rpartition(".")

        if adapter_path.endswith((".lora_A", ".lora_B", ".lora_magnitude_vector")):
            key, _, kind = adapter_path.rpartition(".")
            expand_module_keys(name, module, remove_keys)
            if adapter != _get_active_adapter(inner_model.get_submodule(key)): continue
            if kind == "lora_A":
                lora_weights[key].lora_A = module.weight
                lora_A_count += 1
            elif kind == "lora_B":
                lora_weights[key].lora_B = module.weight
                lora_weights[key].lora_B_bias = module.bias
                lora_B_count += 1
            else:
                lora_weights[key].magnitude = module.weight

        elif name.endswith((".lora_embedding_A", ".lora_embedding_B")):
            # PEFT Embedding delta (B_e @ A_e).T == Linear form with lora_B = A_e.T, lora_A = B_e.T.
            key = name[:-len(".lora_embedding_A")]
            adapter = _get_active_adapter(inner_model.get_submodule(key))
            if adapter not in module: continue
            _embedding_lora_keys.add(key)
            if name.endswith("_A"):
                lora_weights[key].lora_B = module[adapter].t()
                lora_B_count += 1
            else:
                lora_weights[key].lora_A = module[adapter].t()
                lora_A_count += 1

        elif isinstance(module, Linear_LoRA_Layers):
            lora_weights[name].alpha = _get_lora_scaling(module)
            lora_weights[name].parameter_name = getattr(module, "parameter_name", None)
            lora_weights[name].fan_in_fan_out = bool(getattr(module, "fan_in_fan_out", False))
            _capture_merged_lora_biases(module, lora_weights[name])
            if lora_weights[name].parameter_name is not None:
                # A wrapper over another wrapper gets no `.module` of its own: keep the experts module for the merge.
                lora_weights[name].experts_module = _innermost_base_layer(module)
                lora_weights[name].delta_transposed = _paramwrapper_delta_transposed(module)
            scaling_count += 1
            expand_module_keys(name, module, remove_keys)
            if not _has_active_adapter(module): _untargeted_keys.add(name)

        # Wrappers outside Linear_LoRA_Layers; require lora_A/lora_B, as non-LoRA modules may have `scaling`. (#2966)
        elif hasattr(module, "scaling") and \
            (hasattr(module, "lora_A") or hasattr(module, "lora_B")) and \
            (hasattr(module, "active_adapters") or hasattr(module, "active_adapter")):
            lora_weights[name].alpha = _get_lora_scaling(module)
            lora_weights[name].parameter_name = getattr(module, "parameter_name", None)
            _capture_merged_lora_biases(module, lora_weights[name])
            if lora_weights[name].parameter_name is not None:
                lora_weights[name].experts_module = _innermost_base_layer(module)
                lora_weights[name].delta_transposed = _paramwrapper_delta_transposed(module)
            scaling_count += 1
            expand_module_keys(name, module, remove_keys)
            if not _has_active_adapter(module): _untargeted_keys.add(name)

        elif name.endswith(".base_layer"):
            # base_layer alone is the untrained table; a TrainableTokensLayer exports its active trained rows.
            tokens = _active_trainable_tokens_weight(inner_model.get_submodule(name[:-len(".base_layer")]), _token_tables)
            lora_weights[name[:-len(".base_layer")]].module = module if tokens is None else types.SimpleNamespace(
                weight = tokens, bias = getattr(module, "bias", None),
            )
            # PEFT drops fan_in_fan_out for bnb-quantized Conv1D, but the checkpoint stays (in, out).
            if _is_conv1d_layout(module): lora_weights[name[:-len(".base_layer")]].fan_in_fan_out = True
            module_count += 1
            remove_keys.add(name)
            remove_keys.add(name[:-len(".base_layer")])

        elif getattr(module, "modules_to_save", None) is not None:
            saved_weight = _get_modules_to_save_weight(module)
            if saved_weight is not None:
                lora_weights[name].module = module
                expand_module_keys(name, module, remove_keys)
                remove_keys.add(name)
                # No saved copy for the active adapter and a quantized original: keep the downloaded tensor.
                original = getattr(module, "original_module", None)
                # `_parameters`, not `.weight`, which would decode a packed GGUF head whole.
                _orig_params = getattr(original, "_parameters", None)
                _orig_w = _orig_params.get("weight") if isinstance(_orig_params, dict) else getattr(original, "weight", None)
                if original is not None and saved_weight is _orig_w \
                    and check_if_quantized(original):
                    _keep_downloaded_keys.add(name)
            else:
                new_keys = expand_module_keys(name, module, set())
                remove_keys.update(new_keys)
                remove_keys.add(name)
                adapter = _get_active_adapter(module)
                head = module.modules_to_save[adapter] if adapter in module.modules_to_save else None
                # Only .weight/.bias are written out; any other tensor keeps the head refused.
                if head is None or any(not k.endswith((".weight", ".bias")) for k in head.state_dict()): continue
                for child_name, child in head.named_modules():
                    if getattr(child, "weight", None) is None: continue
                    key = f"{name}.{child_name}"
                    lora_weights[key].module = types.SimpleNamespace(
                        modules_to_save = {adapter : child}, active_adapters = [adapter],
                        weight = child.weight, bias = getattr(child, "bias", None),
                        parameters = child.parameters,
                    )
                    _composite_weight_keys[f"{name}.modules_to_save.{adapter}.{child_name}.weight"] = key

        elif (not merge_into_original) and check_if_quantized(module):
            lora_weights[name].module = module
            keep_keys.add(name + ".weight")
            if getattr(module, "bias", None) is not None: keep_keys.add(name + ".bias")
            expand_module_keys(name, module, remove_keys)
            remove_keys.add(name)

        elif ".lora_" in name: continue

        else:
            if _is_packed_gguf_linear(module) or _is_packed_nvfp4_linear(module):
                _packed_gguf_modules[name + ".weight_packed"] = module
            new_keys = expand_module_keys(name, module, set())
            for key in new_keys:
                if not key.endswith((".weight", ".bias")):
                    if ".weight." in key or (
                        _is_packed_nvfp4_linear(module)
                        and key.endswith(_PACKED_NVFP4_COMPANION_SUFFIXES)
                    ):
                        remove_keys.add(key)
                    else:
                        pass
            remove_keys.add(name)
        pass
    pass
    # Custom MoE LoRA wrappers may have no .base_layer child, so count their module here. (#3405, #3701)
    for _key, _stats in lora_weights.items():
        if (
            _stats.lora_A is not None
            and _stats.lora_B is not None
            and _stats.module is None
        ):
            module_count += 1

    # Fail loudly: _merge_lora would silently drop this magnitude and assert_same_keys ignores it.
    for _key, _stats in lora_weights.items():
        if getattr(_stats, "magnitude", None) is not None and (
            _stats.lora_A is None or _stats.lora_B is None or _key in _embedding_lora_keys
        ):
            raise RuntimeError(
                f"Unsloth: DoRA (use_dora=True) merging is not yet supported for `{_key}` "
                "(a non-Linear target such as an embedding / tied lm_head has a DoRA "
                "magnitude but no mergeable LoRA delta, so the magnitude would be silently "
                "dropped). Fine-tune such layers without DoRA, or open an issue at "
                "https://github.com/unslothai/unsloth/issues."
            )

    # Untargeted layers must keep the downloaded weight, else writers save the live, possibly 4-bit packed, one.
    _untargeted_keys = {k for k in _untargeted_keys if lora_weights[k].lora_A is None and lora_weights[k].lora_B is None}
    for _key in _untargeted_keys:
        scaling_count -= 1
        if lora_weights[_key].module is not None: module_count -= 1

    if not (module_count == lora_A_count == lora_B_count == scaling_count):
        print(
            f"[Unsloth merge debug] LoRA count mismatch: modules={module_count}, "
            f"lora_A={lora_A_count}, lora_B={lora_B_count}, scaling={scaling_count}"
        )
        try:
            items = list(lora_weights.items())
            print(f"[Unsloth merge debug] Total LoRA keys: {len(lora_weights)}")
            for k, v in items[:10]:
                param_name = getattr(v.module, "parameter_name", None)
                a_shape = tuple(v.lora_A.shape) if v.lora_A is not None else None
                b_shape = tuple(v.lora_B.shape) if v.lora_B is not None else None
                print(f"  key={k} param={param_name} A={a_shape} B={b_shape}")
        except Exception:
            pass

    if return_state_dict:
        old_state_dict = _state_dict_tensors(inner_model)
        state_dict     = collections.OrderedDict()
        for name, param in old_state_dict.items():
            # PEFT holds GPTQ / AWQ base layers twice; skip the quant_linear_module copy.
            if ".quant_linear_module." in name: continue
            source_name = name

            if name.endswith(".base_layer.weight"):
                name = name[:-len(".base_layer.weight")]

            elif name.endswith(".base_layer.qweight"):
                name = name[:-len(".base_layer.qweight")]

            elif name.endswith(".base_layer.weight_packed"):
                # A LoRA-wrapped packed GGUF linear: without this its bias is dropped and the key check fails.
                name = name[:-len(".base_layer.weight_packed")]

            elif name in _composite_weight_keys:
                name = _composite_weight_keys[name]

            # Strip only the .weight variant; the lora_weights branch adds both .weight and .bias.
            elif re.search(r"\.modules_to_save\.[^.]+\.weight$", name):
                name = name.rsplit(".modules_to_save.", 1)[0]

            if name in lora_weights:
                stats = lora_weights[name]
                state_dict[name + ".weight"]   = stats
                bias = getattr(stats.module, "bias", None)
                if bias is not None:
                    # Block swapping empties module.bias; the state dict has the values on CPU.
                    bias_key = source_name.rpartition(".")[0]
                    if bias_key.startswith(name + ".modules_to_save."):
                        bias_key = f"{name}.modules_to_save.{_get_active_adapter(stats.module)}"
                    bias = old_state_dict.get(bias_key + ".bias", bias)
                if bias is not None and stats.merged_other_lora_biases:
                    bias_f32 = bias.float()
                    for other_alpha, other_bias in stats.merged_other_lora_biases:
                        bias_f32 = bias_f32 - other_alpha * other_bias.to(bias.device).float()
                    bias = bias_f32.to(bias.dtype)
                if stats.lora_B_bias is not None and stats.lora_A is not None:
                    if bias is None:
                        raise RuntimeError(
                            f"Unsloth: cannot merge `{name}` trained with lora_bias=True because its "
                            "base layer has no bias. PEFT's own merge refuses this too."
                        )
                    if not stats.bias_already_merged:
                        bias = (bias.float() + stats.alpha * stats.lora_B_bias.to(bias.device).float()).to(bias.dtype)
                if bias is not None:
                    state_dict[name + ".bias"] = bias
                continue
            elif name.endswith(".weight_packed") and name[:-len("_packed")] in keep_keys:
                lora_name = name[:-len(".weight_packed")]
                name = lora_name + ".weight"
                if lora_name in lora_weights:
                    param = lora_weights[lora_name]
            elif name in keep_keys:
                lora_name = name[:-len(".weight")]
                if lora_name in lora_weights:
                    param = lora_weights[lora_name]
                else:
                    pass
            elif name in _packed_gguf_modules:
                # Untargeted packed GGUF linear/head: size logically via LoraStats without decoding.
                state_dict[name[:-len(".weight_packed")] + ".weight"] = LoraStats(
                    _packed_gguf_modules[name], None, None, 0
                )
                continue
            elif name in remove_keys: continue

            state_dict[name] = param
    else:
        state_dict = None
    pass

    if return_state_dict: assert_same_keys(model, state_dict)
    for _key in _untargeted_keys | _keep_downloaded_keys: lora_weights.pop(_key, None)
    _vocab_layers = []
    for _getter in ("get_input_embeddings", "get_output_embeddings"):
        try: _layer = getattr(inner_model, _getter)()
        except Exception: continue
        while hasattr(_layer, "base_layer"): _layer = _layer.base_layer
        _vocab_layers.append(_layer)
    for _stats in lora_weights.values():
        if any(_stats.module is _layer for _layer in _vocab_layers): _stats.is_vocab = True
    return lora_weights, state_dict
pass


import torch
import gc
import time
import safetensors
import json
import mmap
import ctypes
try:
    SAFETENSORS_DTYPES = safetensors.torch._TYPES
except:
    logger.info("Unsloth: `safetensors.torch._TYPES` does not exist. Will set to our default version")
    SAFETENSORS_DTYPES = {
        'F64': torch.float64,
        'F32': torch.float32,
        'F16': torch.float16,
        'BF16': torch.bfloat16,
        'I64': torch.int64,
        'I32': torch.int32,
        'I16': torch.int16,
        'I8': torch.int8,
        'U8': torch.uint8,
        'BOOL': torch.bool,
        'F8_E4M3': torch.float8_e4m3fn,
        'F8_E5M2': torch.float8_e5m2,
        'U64': torch.uint64,
        'U32': torch.uint32,
        'U16': torch.uint16,
    }
pass

# safetensors reads and writes these, but its own table leaves them out.
SAFETENSORS_DTYPES = dict(SAFETENSORS_DTYPES)
for _name, _attr in (("F8_E8M0", "float8_e8m0fnu"), ("U64", "uint64"), ("U32", "uint32"), ("U16", "uint16")):
    if hasattr(torch, _attr): SAFETENSORS_DTYPES.setdefault(_name, getattr(torch, _attr))

# Labels a tensor appended to a shard that has no header entry to copy from.
_SAFETENSORS_DTYPE_NAMES = {v : k for k, v in SAFETENSORS_DTYPES.items()}

def _get_bias_overrides(biases, safetensor_keys, model_class_name):
    if not biases: return {}
    # Lookup-only `.weight` aliases so the module-name remap also covers bias-only shards.
    bias_keys = [key for key in safetensor_keys if key.endswith((".bias", ".in_proj_bias"))]
    if not bias_keys: return {}
    converted = _convert_lora_keys_to_safetensor_format(
        biases, [key[:-len("bias")] + "weight" for key in bias_keys],
        model_class_name = model_class_name,
    )
    overrides = {}
    for key in bias_keys:
        module_key = (key[:-len("bias")] + "weight").removesuffix(".weight")
        bias = converted.get(module_key)
        if bias is None and module_key.endswith(".linear"):
            bias = converted.get(module_key[:-len(".linear")])
        if bias is not None: overrides[key] = bias
    return overrides
pass

def _active_trainable_tokens_weight(module, tables = None):
    # Base table with the active adapters' trained rows; None if none is active or already merged.
    # Tied layers share one merge; `base` and `deltas` are held so their ids in `key` are never reused.
    deltas = getattr(module, "trainable_tokens_delta", None)
    if deltas is None or not callable(getattr(module, "get_merged_weights", None)): return None
    if getattr(module, "disable_adapters", False) or getattr(module, "merged", False): return None
    active = getattr(module, "active_adapters", None)
    active = [active] if isinstance(active, str) else list(active or ())
    active = [name for name in active if name in deltas]
    if not active: return None
    base = module.base_layer._parameters.get("weight")
    if base is None: base = module.base_layer
    key = (id(base), id(deltas), tuple(active))
    if tables is not None and key in tables: return tables[key][0]
    with torch.no_grad():
        table = module.get_merged_weights(active).detach()
    if tables is not None: tables[key] = (table, base, deltas)
    return table
pass

def _untargeted_vocab_modules(base_model, lora_weights, tie_word_embeddings, per_layer_rows = None):
    # {name: (weight, bias)} of vocab layers nothing else writes; a LoRA-merged head gives only its bias.
    modules = []
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        try: modules.append(getattr(base_model, getter)())
        except Exception: pass
    named = [(n, m) for n, m in base_model.named_modules() if any(m is x for x in modules)]
    saved = [getattr(m, "modules_to_save", None) is not None for _, m in named]
    merged = [n in lora_weights and not s for (n, _), s in zip(named, saved)]
    skip_weights = tie_word_embeddings and any(m or s for m, s in zip(merged, saved))
    out = {}
    for (name, module), is_saved, is_merged in zip(named, saved, merged):
        if is_saved: continue
        # A wrapper left here holds only an inactive adapter.
        while hasattr(module, "base_layer"): module = module.base_layer
        # Reading a token wrapper's weight re-merges the whole table; use the copy merged above.
        tokens = getattr(lora_weights.get(f"{name}.token_adapter"), "module", None)
        source = tokens if isinstance(tokens, types.SimpleNamespace) else module
        if check_if_quantized(source): continue
        weight = getattr(source, "weight", None)
        if weight is None or weight.device.type == "meta": continue
        bias = getattr(module, "bias", None)
        bias = bias if isinstance(bias, torch.Tensor) else None
        weight = None if is_merged or skip_weights else weight
        if weight is not None or bias is not None: out[name] = (weight, bias)
    if per_layer_rows is not None:
        try: table = base_model.get_per_layer_input_embeddings()
        except Exception: table = None
        weight = getattr(table, "weight", None)
        # Only a resized table: comparing gigabytes of frozen rows would slow every merge.
        if weight is not None and weight.device.type != "meta" and weight.shape[0] != per_layer_rows:
            out.update((n, (weight, None)) for n, m in base_model.named_modules() if m is table)
    return out
pass

def _get_vocab_overrides(vocab_modules, safetensor_keys, model_class_name, bias_overrides = ()):
    # A bias the trained-bias overrides already write (lora_bias, bias="all") stays theirs.
    if not vocab_modules: return {}
    # Tensors from _place_trained_tensors have the checkpoint's name already.
    placed = {k: v for k, v in vocab_modules.items() if isinstance(v, torch.Tensor)}
    vocab_modules = {k: v for k, v in vocab_modules.items() if k not in placed}
    overrides = dict(_convert_lora_keys_to_safetensor_format(
        defaultdict(lambda: None, {n: w for n, (w, _) in vocab_modules.items() if w is not None}),
        safetensor_keys, model_class_name = model_class_name,
    ))
    biases = defaultdict(lambda: None, {n: b for n, (_, b) in vocab_modules.items() if b is not None})
    for key, bias in _get_bias_overrides(biases, safetensor_keys, model_class_name).items():
        if key not in bias_overrides: overrides[key] = bias
    overrides.update((k.removesuffix(".weight"), v) for k, v in placed.items() if k not in bias_overrides)
    return overrides
pass

def _apply_vocab_override(W, vocab_overrides, lora_key, lora_stats):
    live = vocab_overrides.get(lora_key) if lora_stats is None and W is not None else None
    if live is None or W.dim() != live.dim() or tuple(live.shape[1:]) != tuple(W.shape[1:]): return W
    return _with_live_vocab_rows(W, live)
pass

def _expert_lora(lora_weights, prefix, down):
    """A lone gate_up_proj LoRA also sits on `experts`, so parameter_name tells it from down_proj."""
    inner = prefix + ".base_layer"
    usual, other, leaf = (prefix, inner, ".down_proj") if down else (inner, prefix, ".gate_up_proj")
    for key in (usual, other, prefix + leaf):
        stats = lora_weights.get(key)
        if stats is None or stats.lora_A is None:
            continue
        name = getattr(stats, "parameter_name", None)
        if key != other if name is None else (name == "down_proj") == down:
            return key, stats
    return None, None
pass

_SHARDS_BEING_WRITTEN = []


def _removes_unfinished_shards(func):
    @functools.wraps(func)
    def merge(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except BaseException:
            for shard in list(_SHARDS_BEING_WRITTEN):
                if shard.thread == threading.get_ident(): shard.discard()
            raise
    return merge
pass


@torch.inference_mode
@_removes_unfinished_shards
def _merge_and_overwrite_lora(
    save_directory,
    filename,
    lora_weights,
    output_dtype,
    model_class_name,
    base_model_is_quantized = False,
    quant_type = None,
    save_method = "merged_16bit",
    counted_lora_modules = None,
    tie_word_embeddings = False,
    weight_block_size = None,
    use_dequant_base = False,
    biases = None,
    vocab_modules = None,
    fp8_header_cache = None,
    source_path = None,
    fp8_shard_files = None,
    fp8_fp4_experts = False,
    fp8_drop_kv_scales = False,
    base_model = None,
    fp8_sources = None,
    decoder = None,
):
    # All Unsloth Zoo code licensed under LGPLv3
    if base_model_is_quantized and quant_type == "mxfp4" and save_method != "mxfp4":
        if UNSLOTH_ENABLE_LOGGING:
            logger.info("mxfp4 quantized model detected. Using safe rewrite strategy (requires temporary disk space).")
        return _merge_and_overwrite_lora_mxfp4(
            save_directory, filename, lora_weights, output_dtype,
            model_class_name, base_model_is_quantized, quant_type,
            biases = biases, vocab_modules = vocab_modules, source_path = source_path,
        )
    pass

    # FP8 grows to 16bit, which mmap cannot resize; the dense rewrite cannot fuse per-expert adapters.
    _fp8_moe_expert_lora = any(
        isinstance(k, str) and (".experts" in k or ".moe" in k) for k in lora_weights
    )
    if base_model_is_quantized and quant_type == "fp8" and save_method == "merged_16bit" and not _fp8_moe_expert_lora:
        if UNSLOTH_ENABLE_LOGGING:
            logger.info("FP8 quantized model detected. Dequantizing to 16bit via full rewrite.")
        return _merge_and_overwrite_lora_fp8(
            save_directory, filename, lora_weights, output_dtype,
            model_class_name, tie_word_embeddings = tie_word_embeddings,
            weight_block_size = weight_block_size,
            biases = biases, vocab_modules = vocab_modules,
            header_cache = fp8_header_cache,
            shard_files = fp8_shard_files,
            fp4_experts = fp8_fp4_experts,
            drop_kv_scales = fp8_drop_kv_scales,
            model = base_model,
            sources = fp8_sources,
        )
    pass

    filename_original = os.path.join(save_directory, filename)
    _assert_shard_is_inside(filename_original, save_directory)
    count = 0
    safetensor_keys_seen = set()
    processed_moe_gate = set()  # (fused_key, expert_idx) processed for gate_up_proj
    if counted_lora_modules is None:
        counted_lora_modules = set()   # fused lora keys counted toward n_saved_modules

    raw_pointer = None
    mm = None
    header_metadata = None
    length_of_header = 0
    # Tensors that outgrew their byte slot; kept local so a failed merge cannot leak them into the next one.
    resized = {}

    try:
        if decoder is not None:
            mm = decoder.__enter__()
            length_of_header, header_metadata = mm.length_of_header, mm.header_metadata
        elif source_path is not None:
            mm = _SinglePassShardWriter(source_path, filename_original)
            length_of_header, header_metadata = mm.length_of_header, mm.header_metadata
        else:
            _ensure_shard_writable(filename_original)
            raw_pointer = open(filename_original, "r+b")
            mm = _InPlaceShard(raw_pointer.fileno(), length = 0, access = mmap.ACCESS_WRITE)
            length_of_header, header_metadata = mm.length_of_header, mm.header_metadata

        # Only LoRA / bias / vocab targets are read, one at a time: pread where mmap -> GPU is slow.
        with nullcontext(mm) if decoder is not None else safe_open(
            filename_original if source_path is None else source_path, framework = "pt", device = "cpu",
            **pread_backend_kwargs(),
        ) as file:
            file = _MergedShardReader(file, mm)
            safetensor_keys = list(file.keys())
            safetensor_keys_seen.update(safetensor_keys)
            bias_overrides = _get_bias_overrides(biases, safetensor_keys, model_class_name)
            vocab_overrides = _get_vocab_overrides(vocab_modules, safetensor_keys, model_class_name, bias_overrides)

            moe_num_experts = {}
            for _k in safetensor_keys:
                m = re.match(r"^(.*mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$", _k)
                if m:
                    prefix, idx, _ = m.groups()
                    idx = int(idx)
                    moe_num_experts[prefix] = max(moe_num_experts.get(prefix, -1), idx + 1)
                # Legacy Mixtral disk keys: count under the renamed mlp.experts.
                m = re.match(r"^(.*)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3)\.weight$", _k)
                if m:
                    prefix = m.group(1) + ".mlp.experts"
                    idx = int(m.group(2))
                    moe_num_experts[prefix] = max(moe_num_experts.get(prefix, -1), idx + 1)

            converted_lora_weights = _convert_lora_keys_to_safetensor_format(
                lora_weights,
                safetensor_keys,
                model_class_name = model_class_name,
            )
            def stats_of(lora_key):
                lora_stats = converted_lora_weights.get(lora_key, None)
                # Gemma4ClippableLinear stores .linear.weight on disk.
                if lora_stats is None and lora_key.endswith(".linear"):
                    lora_stats = converted_lora_weights.get(lora_key[:-len(".linear")], None)
                # Tied embeddings can omit lm_head.weight, so lm_head LoRA is applied onto embed_tokens.weight.
                if lora_stats is None and tie_word_embeddings and lora_key.endswith("embed_tokens"):
                    lm_head_key = lora_key[:-len("embed_tokens")] + "lm_head"
                    lora_stats = converted_lora_weights.get(lm_head_key, None)
                    if lora_stats is None and lm_head_key.startswith("model."):
                        lora_stats = converted_lora_weights.get(lm_head_key[len("model."):], None)
                    if lora_stats is None and not lm_head_key.startswith("model."):
                        lora_stats = converted_lora_weights.get("model." + lm_head_key, None)
                return lora_stats

            grown = {}
            # Windows cannot swap a file which something still maps; the rewrite below waits for it.
            if decoder is None and (source_path is not None or os.name != "nt") and os.environ.get("UNSLOTH_MERGE_GROWN_SLOTS", "1") != "0":
                grown = _grown_tables(header_metadata, vocab_overrides, bias_overrides, stats_of)
            if grown and _has_room_for_grown_shard(filename_original, header_metadata, grown, length_of_header):
                if source_path is None:
                    mm.close(); raw_pointer.close()
                    source_path = filename_original
                    mm = file._writer = _SinglePassShardWriter(source_path, filename_original)
                mm.make_room(grown)
                length_of_header, header_metadata = mm.length_of_header, mm.header_metadata
            # #5410: use the wrapped module's num_experts, not the shard-local one.
            for _lk, _ls in converted_lora_weights.items():
                if not isinstance(_lk, str): continue
                _pm = re.match(r"^(.*mlp\.experts)(?:\.base_layer)?$", _lk)
                if not _pm: continue
                _prefix = _pm.group(1)
                _ne = _resolve_num_experts_from_lora_stats(_ls, fallback = None)
                if _ne is not None and _ne > 1:
                    moe_num_experts[_prefix] = _ne
            processed_mxfp4_keys = set()
            if UNSLOTH_ENABLE_LOGGING:
                try:
                    logger.info(f"[merge_debug] Converted LoRA keys (sample): {list(converted_lora_weights.keys())[:6]}")
                except Exception:
                    pass

            if any(".experts" in k or ".moe" in k for k in converted_lora_weights.keys()):
                count = _merge_moe_experts_file(
                    mm = mm,
                    header_metadata = header_metadata,
                    length_of_header = length_of_header,
                    file = file,
                    converted_lora_weights = converted_lora_weights,
                    moe_num_experts = moe_num_experts,
                    output_dtype = output_dtype,
                    counted_lora_modules = counted_lora_modules,
                    processed_mxfp4_keys = processed_mxfp4_keys,
                    weight_block_size = weight_block_size,
                    use_dequant_base = use_dequant_base,
                )

            for key in safetensor_keys:
                if key in processed_mxfp4_keys:
                    continue

                if (
                    UNSLOTH_ENABLE_LOGGING
                    and count == 0
                    and len(processed_moe_gate) == 0
                    and len(processed_mxfp4_keys) == 0
                ):
                    logger.info(f"[merge_debug] First shard key example: {key}")

                # transformers v5 fuses legacy Mixtral experts under mlp.experts: w1 is gate, w3 is up, w2 is down.
                m_legacy = re.match(
                    r"^(.*)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3)\.weight$", key
                )
                if m_legacy:
                    layer_prefix, expert_idx, w_name = m_legacy.groups()
                    expert_idx = int(expert_idx)
                    base_prefix = layer_prefix + ".mlp.experts"
                    available_experts = moe_num_experts.get(base_prefix, None)
                    if available_experts is not None and expert_idx >= available_experts:
                        continue
                    # Fallback count only: the merge helpers re-resolve num_experts from the wrapped module.
                    num_experts = available_experts
                    fused_key, lora_stats = _expert_lora(converted_lora_weights, base_prefix, w_name == "w2")
                    if w_name == "w2":
                        merge_role = "down"
                        merge_fn = _merge_moe_down_proj_expert
                    else:
                        merge_role = "gate" if w_name == "w1" else "up"
                        merge_fn = _merge_moe_gate_expert if w_name == "w1" else _merge_moe_up_expert
                    if lora_stats is not None and lora_stats.lora_A is not None and lora_stats.lora_B is not None:
                        merged = _merge_moe_expert_quant_aware(
                            merge_role, key, file, header_metadata, lora_stats,
                            expert_idx, num_experts, output_dtype, mm, length_of_header,
                            processed_mxfp4_keys, merge_fn,
                            weight_block_size = weight_block_size,
                        )
                        if merged and fused_key not in counted_lora_modules:
                            count += 1
                            counted_lora_modules.add(fused_key)
                        continue

                # gate_up_proj is fused in the model but stored as per-expert gate_proj/up_proj on disk.
                m_gate = re.match(r"^(.*mlp\.experts)\.(\d+)\.(gate_proj|up_proj)\.weight$", key)
                if m_gate:
                    if UNSLOTH_ENABLE_LOGGING and len(processed_moe_gate) < 2:
                        logger.info(f"[merge_debug] Matched gate/up key {key}")
                    base_prefix, expert_idx, proj_type = m_gate.groups()
                    expert_idx = int(expert_idx)

                    available_experts = moe_num_experts.get(base_prefix, None)
                    if available_experts is not None and expert_idx >= available_experts:
                        continue

                    fused_key, lora_stats = _expert_lora(converted_lora_weights, base_prefix, down = False)

                    if lora_stats is not None and lora_stats.lora_A is not None and lora_stats.lora_B is not None:
                        num_experts = moe_num_experts.get(base_prefix, None)

                        W = file.get_tensor(key)

                        if proj_type == "gate_proj":
                             merged_W = _merge_moe_gate_expert(
                                W, lora_stats, expert_idx, num_experts, torch.float32
                            )
                        else:
                             merged_W = _merge_moe_up_expert(
                                W, lora_stats, expert_idx, num_experts, torch.float32
                            )

                        merged_W = _store_merged(merged_W, W.dtype, key)
                        _write_tensor_direct_torch(mm, header_metadata, length_of_header, key, merged_W, W.dtype, required = True)
                        processed_mxfp4_keys.add(key)

                        if fused_key not in counted_lora_modules:
                            count += 1
                            counted_lora_modules.add(fused_key)
                        continue

                m_down = re.match(r"^(.*mlp\.experts)\.(\d+)\.down_proj\.weight$", key)
                if m_down:
                    base_prefix, expert_idx = m_down.groups()
                    expert_idx = int(expert_idx)
                    available_experts = moe_num_experts.get(base_prefix, None)
                    if available_experts is not None and expert_idx >= available_experts:
                        continue
                    fused_key, lora_stats = _expert_lora(converted_lora_weights, base_prefix, down = True)
                    if lora_stats is None and len(processed_moe_gate) < 3:
                        if UNSLOTH_ENABLE_LOGGING:
                            logger.info(f"[merge_debug] No LoRA found for down_proj prefix {base_prefix}")
                    if lora_stats is not None and lora_stats.lora_A is not None and lora_stats.lora_B is not None:
                        num_experts = moe_num_experts.get(base_prefix, None)
                        if UNSLOTH_ENABLE_LOGGING:
                            logger.info(f"[merge_debug] Applying down_proj LoRA for {fused_key} expert {expert_idx}")
                        down_W = file.get_tensor(key)
                        merged_down = _merge_moe_down_proj_expert(
                            down_W, lora_stats, expert_idx, num_experts, torch.float32
                        )
                        merged_down = _store_merged(merged_down, down_W.dtype, key)
                        _write_tensor_direct_torch(mm, header_metadata, length_of_header, key, merged_down, down_W.dtype, required = True)
                        processed_mxfp4_keys.add(key)
                        if fused_key not in counted_lora_modules:
                            count += 1
                            counted_lora_modules.add(fused_key)
                        continue

                is_save_mxfp4 = base_model_is_quantized and quant_type == "mxfp4" and save_method == "mxfp4"
                if is_save_mxfp4 and (key.endswith("_blocks") or key.endswith("_scales")):
                    if UNSLOTH_ENABLE_LOGGING:
                        logger.info(f"[DEBUG] Preserving MXFP4 tensor: {key}")
                    continue
                pass

                output_key = key
                action_logged = False
                lora_key = output_key[:-len(".weight")] if output_key.endswith(".weight") else output_key
                lora_stats = stats_of(lora_key)

                # Nothing replaces it: the shard already holds these exact bytes.
                if (
                    lora_stats is None
                    and key not in bias_overrides
                    and vocab_overrides.get(lora_key) is None
                ):
                    continue
                if lora_stats is None and key in getattr(mm, "grown", ()):
                    mm.write_grown_rows(key, vocab_overrides[lora_key])
                    continue

                W = file.get_tensor(key)
                W_original_dtype = W.dtype
                W = bias_overrides.get(key, W)

                if W is None:
                    continue

                W = _apply_vocab_override(W, vocab_overrides, lora_key, lora_stats)

                if lora_stats is not None:
                    if getattr(lora_stats, "lora_A", None) is None and getattr(lora_stats, "module", None) is not None:
                        saved_weight = _get_modules_to_save_weight(lora_stats.module)
                        if saved_weight is None and hasattr(lora_stats.module, "weight"):
                            saved_weight = lora_stats.module.weight
                        if saved_weight is not None:
                            target_dtype = output_dtype if output_dtype is not None else W_original_dtype
                            # Blocking: an async D2H copy into pinned memory is read by the mmap write before it lands.
                            W = saved_weight.to(W.device, dtype = target_dtype)
                            count += 1
                    elif hasattr(lora_stats, 'lora_A') and lora_stats.lora_A is not None:
                        W = _merge_lora(W, lora_stats, output_key, use_dequant_base = use_dequant_base)
                        W = _round_merged_weight(W, W_original_dtype, output_key)
                        count += 1

                success = _write_tensor_direct_torch(mm, header_metadata, length_of_header, output_key, W, W_original_dtype)

                if not success:
                    resized[output_key] = W.to(dtype=W_original_dtype, device="cpu")

                nbytes = W.numel() * W.element_size()
                del W
                # Flushing the cache after every key would stall.
                if nbytes >= _EMPTY_CACHE_BYTES_THRESHOLD:
                    device_empty_cache()
            pass
        pass
        if decoder is not None:
            finished, decoder = decoder, None
            finished.__exit__(None, None, None)  # writes the tensors the merge did not touch
        elif source_path is not None:
            mm.commit()
        else:
            mm.flush()
            mm.close()
            raw_pointer.close()

        # Resized tensors no longer fit their byte slots, so the shard must be rewritten.
        if resized:
            gc.collect()
            device_empty_cache()

            temp_dir = os.path.dirname(os.path.abspath(filename_original))
            est_bytes = _estimate_resized_shard_bytes(header_metadata, resized, length_of_header)
            try:
                free_bytes = shutil.disk_usage(temp_dir).free
            except OSError:
                free_bytes = None
            margin = 64 * 1024 * 1024
            if free_bytes is not None and free_bytes < est_bytes + margin:
                # The in-place fallback is not atomic: a failed write truncates the shard, so it is opt-in.
                if os.environ.get("UNSLOTH_ALLOW_NON_ATOMIC_RESIZED_REWRITE") != "1":
                    raise RuntimeError(
                        f"Unsloth: not enough free disk to rewrite resized shard "
                        f"{filename_original} atomically (free={free_bytes}, "
                        f"need~={est_bytes + margin}). The original shard was left "
                        f"intact. Free disk space or point the save directory at a "
                        f"larger volume, or set "
                        f"UNSLOTH_ALLOW_NON_ATOMIC_RESIZED_REWRITE=1 to allow the "
                        f"non-atomic in-place rewrite (which can corrupt the shard if "
                        f"the write is interrupted)."
                    )
                logger.warning(
                    f"Unsloth: low disk to rewrite resized shard {filename_original} "
                    f"(free={free_bytes}, need~={est_bytes}); rewriting in place via "
                    f"UNSLOTH_ALLOW_NON_ATOMIC_RESIZED_REWRITE. This is non-atomic, so "
                    f"do not interrupt the save."
                )
                _inplace_rewrite_resized_shard(filename_original, header_metadata, resized)
            else:
                _stream_rewrite_resized_shard_and_replace(
                    filename_original, temp_dir, header_metadata, length_of_header, resized,
                )
            del resized
            gc.collect()
            device_empty_cache()

        device_empty_cache()
        return count, safetensor_keys_seen

    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Model merge failed with error: {e}") from e

    finally:
        if decoder is not None and mm is not None:
            try: decoder.__exit__(*sys.exc_info())
            except BaseException: pass  # the error on its way out is the one to show
        if mm is not None:
            try:
                mm.close()
            except:
                pass
        if raw_pointer is not None:
            try:
                raw_pointer.close()
            except:
                pass
    return count, safetensor_keys_seen
pass

# PEFT below 0.19.1 is swapped, later ones standard; the layout is matched by shape.

_MOE_MERGE_STATE = {
    "attempted":   0,
    "applied":     0,
    "fallback":    0,
    "first_error": None,
}


def _reset_moe_merge_state():
    _MOE_MERGE_STATE["attempted"]   = 0
    _MOE_MERGE_STATE["applied"]     = 0
    _MOE_MERGE_STATE["fallback"]    = 0
    _MOE_MERGE_STATE["first_error"] = None


def _record_moe_merge_fallback(role, expert_idx, reason, lora_stats, W_shape):
    _MOE_MERGE_STATE["fallback"] += 1
    if _MOE_MERGE_STATE["first_error"] is None:
        try:
            a_shape = tuple(lora_stats.lora_A.shape) if lora_stats is not None and lora_stats.lora_A is not None else None
            b_shape = tuple(lora_stats.lora_B.shape) if lora_stats is not None and lora_stats.lora_B is not None else None
        except Exception:
            a_shape, b_shape = None, None
        _MOE_MERGE_STATE["first_error"] = {
            "role":          role,
            "expert_idx":    expert_idx,
            "reason":        str(reason),
            "lora_A_shape":  a_shape,
            "lora_B_shape":  b_shape,
            "per_expert_W":  W_shape,
        }
    logger.warning(
        f"[Unsloth MoE merge fallback] role={role} expert={expert_idx} reason={reason}. "
        f"per_expert_W={W_shape}. The base weight is being written through; "
        "the merged checkpoint will be missing this delta."
    )


def _resolve_num_experts_from_lora_stats(lora_stats, fallback):
    """Walk module.base_layer for num_experts; bounded so cycles cannot hang."""
    try:
        module = getattr(lora_stats, "module", None)
    except Exception:
        return fallback
    seen = set()
    for _ in range(16):
        if module is None:
            break
        try:
            mid = id(module)
        except Exception:
            break
        if mid in seen:
            break
        seen.add(mid)
        for attr in (
            "num_experts",
            "num_experts_per_group",
            "num_routed_experts",
            "num_local_experts",
            "num_moe_experts",
        ):
            try:
                value = getattr(module, attr, None)
            except Exception:
                value = None
            if isinstance(value, int) and value > 1:
                return value
        try:
            module = getattr(module, "base_layer", None)
        except Exception:
            break
    return fallback


# Quant kinds register in unsloth_zoo.temporary_patches.moe_utils_fp8._MOE_QUANT_HANDLERS.
try:
    from unsloth_zoo.temporary_patches.moe_utils_fp8 import (
        apply_moe_quant_load as _apply_moe_quant_load,
        _MOE_QUANT_UNSAFE,
    )
except ImportError:
    _apply_moe_quant_load = None
    _MOE_QUANT_UNSAFE = object()


# Repeats PEFT's lora_B packing for when temporary_patches is unavailable; keep in sync with moe_utils.
_FALLBACK_GROUPED_BY_EXPERT = "grouped_by_expert"
_FALLBACK_LAYOUTS = ("rank_major", _FALLBACK_GROUPED_BY_EXPERT)


class _FallbackMoELoRABLayoutError(ValueError):
    """Own type so the per-expert merge can re-raise it rather than leave the expert unmerged."""


def _fallback_layout(layout):
    if layout is None:
        layout = os.environ.get("UNSLOTH_MOE_LORA_B_LAYOUT", "rank_major")
    if layout not in _FALLBACK_LAYOUTS:
        # A misspelled layout must raise, not quietly mean rank_major and scramble a legacy adapter.
        raise _FallbackMoELoRABLayoutError(
            f"Unsloth: UNSLOTH_MOE_LORA_B_LAYOUT must be one of {_FALLBACK_LAYOUTS}, "
            f"got {layout!r}."
        )
    return layout


def _fallback_moe_lora_b_expert_columns(expert_idx, num_experts, rank_per_expert, layout = None):
    if _fallback_layout(layout) == _FALLBACK_GROUPED_BY_EXPERT:
        return slice(expert_idx * rank_per_expert, (expert_idx + 1) * rank_per_expert)
    return slice(expert_idx, num_experts * rank_per_expert, num_experts)


def _fallback_unflatten_moe_lora_b(weight_B, num_experts, rank_per_expert, dim_B, layout = None):
    # reshape, not view: lora_B may be non-contiguous.
    if _fallback_layout(layout) == _FALLBACK_GROUPED_BY_EXPERT:
        return weight_B.reshape(dim_B, num_experts, rank_per_expert).permute(1, 0, 2).contiguous()
    return weight_B.reshape(dim_B, rank_per_expert, num_experts).permute(2, 0, 1).contiguous()


try:
    from unsloth_zoo.temporary_patches.moe_utils import (
        MoELoRABLayoutError as _MoELoRABLayoutError,
        moe_lora_b_expert_columns as _moe_lora_b_expert_columns,
        unflatten_moe_lora_b as _unflatten_moe_lora_b,
    )
except ImportError:
    _moe_lora_b_expert_columns = _fallback_moe_lora_b_expert_columns
    _unflatten_moe_lora_b = _fallback_unflatten_moe_lora_b
    _MoELoRABLayoutError = _FallbackMoELoRABLayoutError


def _merge_moe_expert_quant_aware(
    role: str,
    key: str,
    file,
    header_metadata,
    lora_stats,
    expert_idx: int,
    num_experts: int,
    output_dtype,
    mm,
    length_of_header,
    processed_mxfp4_keys,
    merge_fn,
    weight_block_size = None,
) -> bool:
    """Merge one expert weight, requantising if needed; True on merge and write, False on skip."""
    if key not in header_metadata:
        return False

    if _apply_moe_quant_load is None:
        W = file.get_tensor(key)
        requant_fn = None
    else:
        loaded = _apply_moe_quant_load(file, header_metadata, key, block_size = weight_block_size)
        if loaded[0] is _MOE_QUANT_UNSAFE:
            _record_moe_merge_fallback(
                role, expert_idx,
                f"{role} base at {key} has no usable quant companion scale; "
                "skipping LoRA merge to avoid scale-loss corruption",
                lora_stats, None,
            )
            return False
        W, requant_fn = loaded

    merged = merge_fn(
        W, lora_stats, expert_idx, num_experts,
        torch.float32 if requant_fn is None else output_dtype or W.dtype,
    )

    if requant_fn is None:
        merged = _store_merged(merged, W.dtype, key)
        write_dtype = W.dtype
    else:
        merged, write_dtype, extra_writes = requant_fn(merged)
        for extra_key, extra_tensor, extra_dtype in extra_writes:
            _write_tensor_direct_torch(
                mm, header_metadata, length_of_header,
                extra_key, extra_tensor, extra_dtype, required = True,
            )
            processed_mxfp4_keys.add(extra_key)

    _write_tensor_direct_torch(mm, header_metadata, length_of_header, key, merged, write_dtype, required = True)
    processed_mxfp4_keys.add(key)
    return True


def _peft_paramwrapper_swaps_in_out():
    """True if PEFT's ParamWrapper.update_layer swaps in/out features for 3D non-transposed MoE params (0.19.1+)."""
    try:
        from peft import __version__ as _peft_version
        # 0.19.0 swaps only the transposed ones.
        return tuple(int(x) for x in re.findall(r"\d+", _peft_version)[:3]) >= (0, 19, 1)
    except Exception:
        pass
    try:
        from peft.tuners.lora.layer import ParamWrapper
        # PEFT sets `_did_swap_in_out_features` on instances, so hasattr on the class does not suffice.
        import inspect
        return "_did_swap_in_out_features" in inspect.getsource(ParamWrapper.update_layer)
    except Exception:
        return True  # assume modern PEFT


_PEFT_AMBIGUOUS_LAYOUT_DEFAULT = "standard" if _peft_paramwrapper_swaps_in_out() else "swapped"


def _detect_moe_lora_layout(lora_A, lora_B, num_experts, out_dim, in_dim, lora_module=None):
    """Shape-classify as 'swapped' / 'standard' / 'unknown'; returns (layout, r)."""
    total_rank_A, dim_A = lora_A.shape
    dim_B, total_rank_B = lora_B.shape
    if total_rank_A != total_rank_B or num_experts is None or num_experts <= 0:
        return "unknown", 0
    if total_rank_A % num_experts != 0:
        return "unknown", 0
    r = total_rank_A // num_experts
    standard_match = (dim_A == in_dim and dim_B == out_dim)
    swapped_match  = (dim_A == out_dim and dim_B == in_dim)
    if standard_match and swapped_match:
        # Both layouts can match (typically 2*I == H): prefer the wrapper's flag, else the PEFT version default.
        if lora_module is not None and hasattr(lora_module, "_did_swap_in_out_features"):
            return ("standard" if lora_module._did_swap_in_out_features else "swapped"), r
        return _PEFT_AMBIGUOUS_LAYOUT_DEFAULT, r
    if standard_match:
        return "standard", r
    if swapped_match:
        return "swapped", r
    return "unknown", r


def _refuse_dora_on_moe(lora_stats):
    """The expert merge helpers fold only the LoRA delta, so the DoRA magnitude would be silently dropped."""
    if getattr(lora_stats, "magnitude", None) is not None:
        raise RuntimeError(
            "Unsloth: DoRA (use_dora=True) merging is not yet supported for MoE expert layers. "
            "Fine-tune only the non-expert (attention/MLP) layers with DoRA, or open an issue at "
            "https://github.com/unslothai/unsloth/issues."
        )
pass


MERGE_BASE_HOOK = "_unsloth_merge_base"


MERGED_WEIGHT_HOOK = "_unsloth_merged_weight"


class _MoEMergeRefused(RuntimeError):
    """A merge hook refused this expert tensor: re-raised, never recorded as a skipped expert."""
pass


def _experts_module_hook(lora_stats, name):
    module = getattr(lora_stats, "experts_module", None)
    if module is None:
        module = getattr(lora_stats, "module", None)
        module = None if module is None else _innermost_base_layer(module)
    return getattr(module, "__dict__", {}).get(name) if module is not None else None
pass


def _trained_merged_weight(lora_stats, merged, role, expert_idx = None):
    """Merged QAT-LoRA trains Q(W + delta): its hook returns that weight, or None to keep the merge."""
    hook = _experts_module_hook(lora_stats, MERGED_WEIGHT_HOOK)
    if hook is None:
        return merged
    try:
        trained = hook(getattr(lora_stats, "parameter_name", None), merged, role, expert_idx)
    except Exception as exc:
        raise _MoEMergeRefused(str(exc)) from exc
    if trained is None:
        return merged
    if tuple(trained.shape) != tuple(merged.shape):
        raise _MoEMergeRefused(
            f"Unsloth: the trained {role} expert weight has shape {tuple(trained.shape)}, but the merged "
            f"checkpoint tensor it replaces has shape {tuple(merged.shape)}. The merge was stopped rather than "
            "export weights the model was not trained with."
        )
    return trained.to(merged.device)
pass


def _trained_merge_base(lora_stats, W, role, expert_idx = None):
    """QAT may train the adapter on Q(W): the module's hook returns that base in W's layout, or None to keep W."""
    hook = _experts_module_hook(lora_stats, MERGE_BASE_HOOK)
    if hook is None:
        return W
    base = hook(getattr(lora_stats, "parameter_name", None), W, role, expert_idx)
    if base is None:
        return W
    if tuple(base.shape) != tuple(W.shape):
        raise RuntimeError(
            f"Unsloth: the trained base for the {role} expert weight has shape {tuple(base.shape)}, but the "
            f"checkpoint tensor it replaces has shape {tuple(W.shape)}. The merge was stopped rather than "
            "export weights the adapter was not trained on."
        )
    # Copy: the hook may return the live stack, and the fused helpers add the delta in place.
    return base.detach().to(torch.float32, copy = True)
pass


def _merge_moe_gate_or_up_expert(W, lora_stats, expert_idx, num_experts, output_dtype, *, role):
    """Per-expert merge for gate_proj/up_proj (role='gate' -> first I, 'up' -> last I)."""
    if lora_stats is None or lora_stats.lora_A is None or lora_stats.lora_B is None:
        return W
    _refuse_dora_on_moe(lora_stats)
    W = _trained_merge_base(lora_stats, W, role, expert_idx)
    _MOE_MERGE_STATE["attempted"] += 1
    try:
        num_experts = _resolve_num_experts_from_lora_stats(lora_stats, num_experts)
        if num_experts is None or num_experts <= 0:
            rank = getattr(lora_stats, "rank", 0) or 0
            if rank <= 0:
                # Without num_experts and rank, a degenerate r=1 slicing would silently give a wrong delta.
                _record_moe_merge_fallback(
                    role, expert_idx,
                    "num_experts and lora_stats.rank both missing — cannot derive per-expert slicing",
                    lora_stats, tuple(W.shape),
                )
                return W
            num_experts = lora_stats.lora_A.shape[0] // rank

        I, H = W.shape
        layout, r = _detect_moe_lora_layout(
            lora_stats.lora_A, lora_stats.lora_B,
            num_experts = num_experts, out_dim = 2 * I, in_dim = H,
            lora_module = getattr(lora_stats, "module", None),
        )
        # Ungated experts (NemotronH) have an I-wide up LoRA; a fused 2 * I LoRA never matches this.
        ungated = False
        if layout == "unknown" and role == "up":
            ungated_layout, ungated_r = _detect_moe_lora_layout(
                lora_stats.lora_A, lora_stats.lora_B,
                num_experts = num_experts, out_dim = I, in_dim = H,
                lora_module = getattr(lora_stats, "module", None),
            )
            if ungated_layout != "unknown" and ungated_r > 0:
                layout, r, ungated = ungated_layout, ungated_r, True
        if layout == "unknown" or r <= 0:
            _record_moe_merge_fallback(
                role, expert_idx,
                f"layout not detected (A={tuple(lora_stats.lora_A.shape)}, B={tuple(lora_stats.lora_B.shape)})",
                lora_stats, (I, H),
            )
            return W

        start, end = expert_idx * r, (expert_idx + 1) * r
        if end > num_experts * r:
            _record_moe_merge_fallback(role, expert_idx, "expert_idx out of range", lora_stats, (I, H))
            return W

        # lora_A is grouped by expert; lora_B packing must match the separated forward that trained it.
        a_slice = lora_stats.lora_A[start:end, :]
        b_slice = lora_stats.lora_B[:, _moe_lora_b_expert_columns(expert_idx, num_experts, r)]
        device  = _active_merge_device()
        a_f     = a_slice.to(device, dtype = torch.float32, non_blocking = _merge_non_blocking())
        b_f     = b_slice.to(device, dtype = torch.float32, non_blocking = _merge_non_blocking())

        W = W.to(device, dtype = torch.float32, non_blocking = _merge_non_blocking())
        if layout == "swapped":
            half = a_f if ungated else (a_f[:, :I] if role == "gate" else a_f[:, I:])
            delta = b_f @ half
            merged = W.add(delta.transpose(0, 1), alpha = lora_stats.alpha)
        else:
            half = b_f if ungated else (b_f[:I, :] if role == "gate" else b_f[I:, :])
            delta = half @ a_f
            merged = W.add(delta, alpha = lora_stats.alpha)

        merged = _trained_merged_weight(lora_stats, merged, role, expert_idx)
        _MOE_MERGE_STATE["applied"] += 1
        return _with_base_rows(merged.to(output_dtype), _sample_rows(W))
    except (_MoELoRABLayoutError, _MoEMergeRefused):
        # Must escape: a recorded fallback would let shards be written with expert deltas missing.
        raise
    except Exception as exc:
        _record_moe_merge_fallback(role, expert_idx, repr(exc), lora_stats, tuple(W.shape))
        return W


def _merge_moe_gate_expert(gate_W, lora_stats, expert_idx, num_experts, output_dtype):
    return _merge_moe_gate_or_up_expert(
        gate_W, lora_stats, expert_idx, num_experts, output_dtype, role = "gate",
    )


def _merge_moe_up_expert(up_W, lora_stats, expert_idx, num_experts, output_dtype):
    return _merge_moe_gate_or_up_expert(
        up_W, lora_stats, expert_idx, num_experts, output_dtype, role = "up",
    )
pass


def _merge_moe_down_proj_expert(down_W, lora_stats, expert_idx, num_experts, output_dtype):
    if lora_stats is None or lora_stats.lora_A is None or lora_stats.lora_B is None:
        return down_W
    _refuse_dora_on_moe(lora_stats)
    down_W = _trained_merge_base(lora_stats, down_W, "down", expert_idx)
    _MOE_MERGE_STATE["attempted"] += 1
    try:
        num_experts = _resolve_num_experts_from_lora_stats(lora_stats, num_experts)
        if num_experts is None or num_experts <= 0:
            rank = getattr(lora_stats, "rank", 0) or 0
            if rank <= 0:
                _record_moe_merge_fallback(
                    "down", expert_idx,
                    "num_experts and lora_stats.rank both missing — cannot derive per-expert slicing",
                    lora_stats, tuple(down_W.shape),
                )
                return down_W
            num_experts = lora_stats.lora_A.shape[0] // rank

        H, I = down_W.shape
        layout, r = _detect_moe_lora_layout(
            lora_stats.lora_A, lora_stats.lora_B,
            num_experts = num_experts, out_dim = H, in_dim = I,
            lora_module = getattr(lora_stats, "module", None),
        )
        if layout == "unknown" or r <= 0:
            _record_moe_merge_fallback(
                "down", expert_idx,
                f"layout not detected (A={tuple(lora_stats.lora_A.shape)}, B={tuple(lora_stats.lora_B.shape)})",
                lora_stats, (H, I),
            )
            return down_W

        start, end = expert_idx * r, (expert_idx + 1) * r
        if end > num_experts * r:
            _record_moe_merge_fallback("down", expert_idx, "expert_idx out of range", lora_stats, (H, I))
            return down_W

        a_slice = lora_stats.lora_A[start:end, :]
        b_slice = lora_stats.lora_B[:, _moe_lora_b_expert_columns(expert_idx, num_experts, r)]
        device  = _active_merge_device()
        a_f     = a_slice.to(device, dtype = torch.float32, non_blocking = _merge_non_blocking())
        b_f     = b_slice.to(device, dtype = torch.float32, non_blocking = _merge_non_blocking())

        delta = b_f @ a_f
        down_W = down_W.to(device, dtype = torch.float32, non_blocking = _merge_non_blocking())
        if layout == "swapped":
            merged = down_W.add(delta.transpose(0, 1), alpha = lora_stats.alpha)
        else:
            merged = down_W.add(delta, alpha = lora_stats.alpha)

        merged = _trained_merged_weight(lora_stats, merged, "down", expert_idx)
        _MOE_MERGE_STATE["applied"] += 1
        return _with_base_rows(merged.to(output_dtype), _sample_rows(down_W))
    except (_MoELoRABLayoutError, _MoEMergeRefused):
        # Must escape: a recorded fallback would let shards be written with expert deltas missing.
        raise
    except Exception as exc:
        _record_moe_merge_fallback("down", expert_idx, repr(exc), lora_stats, tuple(down_W.shape))
        return down_W
pass


def _resolve_moe_num_experts(prefix, lora_stats, moe_num_experts):
    if prefix in moe_num_experts and moe_num_experts[prefix] > 0:
        return moe_num_experts[prefix]

    if lora_stats is None:
        return None

    module = getattr(lora_stats, "module", None)
    if module is not None:
        for attr in (
            "num_experts",
            "num_experts_per_group",
            "num_experts_per_tok",
            "num_experts_per_token",
            "num_moe_experts",
            "num_routed_experts",
        ):
            value = getattr(module, attr, None)
            if isinstance(value, int) and value > 1:
                moe_num_experts[prefix] = value
                if UNSLOTH_ENABLE_LOGGING:
                    try:
                        logger.info(
                            f"[merge_debug] Derived num_experts={value} for {prefix} from module.{attr}"
                        )
                    except Exception:
                        pass
                return value

    lora_A = getattr(lora_stats, "lora_A", None)
    if lora_A is None:
        return None

    total_rank = lora_A.shape[0]
    rank = getattr(lora_stats, "rank", None)
    if not rank:
        lora_B = getattr(lora_stats, "lora_B", None)
        rank = lora_B.shape[-1] if lora_B is not None else None

    if not rank or rank == 0:
        return None
    if total_rank % rank != 0:
        return None

    candidate = total_rank // rank
    moe_num_experts[prefix] = candidate
    if UNSLOTH_ENABLE_LOGGING:
        try:
            logger.info(
                f"[merge_debug] Derived num_experts={candidate} for {prefix} from LoRA stats"
            )
        except Exception:
            pass

    return candidate



# (gate, up, down) disk names; LFM2 and some ERNIE variants use w1/w3/w2.
_MOE_PEREXPERT_SCHEMES = (
    ("gate_proj", "up_proj", "down_proj"),
    ("w1", "w3", "w2"),
)


def _detect_moe_perexpert_scheme(prefix, header_metadata):
    """Matches any expert index and projection, since a shard may hold only later experts."""
    esc = re.escape(prefix)
    for gate_name, up_name, down_name in _MOE_PEREXPERT_SCHEMES:
        names = "|".join(re.escape(n) for n in (gate_name, up_name, down_name))
        pat = re.compile(rf"^{esc}\.\d+\.(?:{names})\.weight$")
        if any(pat.match(k) for k in header_metadata):
            return gate_name, up_name, down_name
    return None


def _count_moe_experts_in_header(prefix, header_metadata, scheme):
    """Expert count (max per-expert index + 1) for ``prefix`` in the shard header, or None."""
    names = "|".join(re.escape(n) for n in scheme)
    pat = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.(?:{names})\.weight$")
    max_idx = -1
    for k in header_metadata:
        m = pat.match(k)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return (max_idx + 1) if max_idx >= 0 else None


def _resolve_moe_num_experts_with_header(prefix, resolution_stats, moe_num_experts, header_metadata, scheme):
    """The header may only raise the count: a partial shard under-counts and would corrupt the slicing stride."""
    num_experts = _resolve_moe_num_experts(prefix, resolution_stats, moe_num_experts)
    hdr_ne = _count_moe_experts_in_header(prefix, header_metadata, scheme)
    if hdr_ne and hdr_ne > (num_experts or 0):
        num_experts = hdr_ne
        moe_num_experts[prefix] = hdr_ne
    return num_experts


# On-disk GraniteMoe names; transformers 5 loads them under block_sparse_moe.experts.
_GRANITEMOE_STACKS = {"gate_up_proj": "input_linear.weight", "down_proj": "output_linear.weight"}


def _fused_stack_key(prefix, name, keys):
    key = f"{prefix}.{name}"
    if key in keys:
        return key
    if prefix.endswith(".block_sparse_moe.experts"):
        key = prefix[: -len("experts")] + _GRANITEMOE_STACKS[name]
        if key in keys:
            return key
    return None


def _merge_moe_experts_file(mm, header_metadata, length_of_header, file, converted_lora_weights, moe_num_experts, output_dtype, counted_lora_modules, processed_mxfp4_keys, weight_block_size = None, use_dequant_base = False):
    count = 0
    debug_logged = 0
    # File order, so a shard streamed from its source is written once; merges of one tensor keep their order.
    def _file_offset(key):
        return header_metadata[key]["data_offsets"][0] if key in header_metadata else -1
    file_path = getattr(file, "path", None)
    if UNSLOTH_ENABLE_LOGGING:
        try:
            logger.info(
                f"[merge_debug] Running MoE expert merge for {file_path or 'safetensors shard'}"
            )
        except Exception:
            pass

    # Check if this is GPT-OSS format (fused 3D tensors instead of per-expert 2D tensors)
    # GPT-OSS uses: model.layers.X.mlp.experts.gate_up_proj (3D tensor)
    # Gemma4 uses:  model.layers.X.experts.gate_up_proj (3D tensor, no mlp prefix)
    # Standard MoE uses: model.layers.X.mlp.experts.0.gate_proj (2D tensor per expert)
    is_gpt_oss_format = False
    for key in header_metadata.keys():
        if key.endswith(".gate_up_proj") or key.endswith(".down_proj"):
            if ".experts." in key:
                is_gpt_oss_format = True
                break

    # gate_up_proj shape: (E, H, 2*I) is transposed (GPT-OSS), (E, 2*I, H) is standard (Gemma4).
    _is_transposed_format = None
    if is_gpt_oss_format:
        for key, meta in header_metadata.items():
            if key.endswith(".gate_up_proj") and ".experts." in key:
                shape = meta.get("shape", [])
                if len(shape) == 3:
                    _is_transposed_format = shape[2] > shape[1]
                break
    if not is_gpt_oss_format and any(
        key.endswith(".block_sparse_moe." + leaf) and len(meta.get("shape", ())) == 3
        for key, meta in header_metadata.items() for leaf in _GRANITEMOE_STACKS.values()
    ):
        is_gpt_oss_format, _is_transposed_format = True, False   # [E, out, in] whatever the sizes

    if is_gpt_oss_format and UNSLOTH_ENABLE_LOGGING:
        try:
            logger.info(f"[merge_debug] Detected fused 3D tensor format (transposed={_is_transposed_format})")
        except Exception:
            pass

    # gpt-oss bnb-4bit: PEFT stores one 2D LoRA per expert Linear, but the checkpoint is fused 3D: fold each in.
    if is_gpt_oss_format:
        _perexpert = {}
        for _lk, _ls in converted_lora_weights.items():
            if not isinstance(_lk, str):
                continue
            _m = re.match(r"^(.*\.experts)\.(gate_up_projs|down_projs)\.(\d+)$", _lk)
            if _m is None:
                continue
            _fused_name = "gate_up_proj" if _m.group(2) == "gate_up_projs" else "down_proj"
            _fused_key = f"{_m.group(1)}.{_fused_name}"
            if _fused_key not in header_metadata:
                continue
            _perexpert.setdefault(_fused_key, {})[int(_m.group(3))] = (_lk, _ls)

        for _fused_key, _experts in sorted(_perexpert.items(), key = lambda item: _file_offset(item[0])):
            if _fused_key in processed_mxfp4_keys:
                continue
            # header only: a pread handle would read a skipped stack in full
            _fused_meta = header_metadata.get(_fused_key, {})
            if len(_fused_meta.get("shape", (0, 0, 0))) != 3 or _fused_meta.get("dtype") in ("F8_E4M3", "F8_E5M2"):
                continue
            _fused_W = file.get_tensor(_fused_key)
            if _fused_W.dim() != 3 or _fused_W.dtype in _FP8_WEIGHT_DTYPES:
                continue
            _num_experts_disk = _fused_W.shape[0]
            _device = _active_merge_device()
            _fused_dev = _fused_W.to(_device, dtype = torch.float32, non_blocking = _merge_non_blocking())
            # With use_dequant_base the LoRA lands on another base than this one: left unknown.
            _base_rows = None if use_dequant_base else _sample_rows(_fused_dev)
            _merged_any = False
            for _idx, (_lk, _ls) in _experts.items():
                if _idx >= _num_experts_disk or _ls.lora_A is None or _ls.lora_B is None:
                    continue
                _w_lin = _fused_dev[_idx].transpose(0, 1).contiguous()
                _merged_lin = _merge_lora(_w_lin, _ls, _fused_key + f".{_idx}", use_dequant_base = use_dequant_base)
                _fused_dev[_idx] = _merged_lin.transpose(0, 1)
                del _w_lin, _merged_lin
                _merged_any = True
                if _lk not in counted_lora_modules:
                    count += 1
                    counted_lora_modules.add(_lk)
            if _merged_any:
                _write_tensor_direct_torch(
                    mm, header_metadata, length_of_header,
                    _fused_key,
                    _store_merged(_with_base_rows(_fused_dev, _base_rows), _fused_W.dtype, _fused_key), _fused_W.dtype,
                    required = True,
                )
                processed_mxfp4_keys.add(_fused_key)
            del _fused_W, _fused_dev, _base_rows

    _moe_lora_to_shard_prefix = {}
    for lora_key in converted_lora_weights.keys():
        if ".experts" in lora_key or ".moe" in lora_key:
            base = lora_key.replace(".base_layer", "")
            if (
                _fused_stack_key(base, "gate_up_proj", header_metadata) is not None
                or _fused_stack_key(base, "down_proj", header_metadata) is not None
                or _detect_moe_perexpert_scheme(base, header_metadata) is not None
            ):
                _moe_lora_to_shard_prefix[lora_key] = base
            else:
                remapped = base.replace(".moe", ".experts")
                if (
                    f"{remapped}.gate_up_proj" in header_metadata
                    or f"{remapped}.down_proj" in header_metadata
                    or _detect_moe_perexpert_scheme(remapped, header_metadata) is not None
                ):
                    _moe_lora_to_shard_prefix[lora_key] = remapped

    _expert_loras = []
    for lora_key, lora_stats in converted_lora_weights.items():
        shard_prefix = _moe_lora_to_shard_prefix.get(lora_key)
        if shard_prefix is None:
            continue
        # A lone expert LoRA sits on `experts` whatever it targets, so the wrapped parameter decides, not the key.
        _param_name = getattr(lora_stats, "parameter_name", None)
        if _param_name in ("gate_up_proj", "gate_proj", "up_proj"):
            is_gate = True
        elif _param_name == "down_proj":
            is_gate = False
        else:
            is_gate = lora_key.endswith(".base_layer")
        _expert_loras.append((lora_key, lora_stats, shard_prefix, is_gate))
    if is_gpt_oss_format:
        _expert_loras.sort(key = lambda lora: _file_offset(
            _fused_stack_key(lora[2], "gate_up_proj" if lora[3] else "down_proj", header_metadata)))

    _expert_merges = []
    for lora_key, lora_stats, shard_prefix, is_gate in _expert_loras:
        prefix = shard_prefix

        if is_gpt_oss_format:
            module_updated = False
            already_counted = lora_key in counted_lora_modules

            if is_gate:
                gate_up_key = _fused_stack_key(shard_prefix, "gate_up_proj", header_metadata)
                if gate_up_key is not None:
                    gate_up_W = file.get_tensor(gate_up_key)
                    if gate_up_W.dtype in _FP8_WEIGHT_DTYPES:
                        raise RuntimeError(
                            "Unsloth: FP8 fused MoE expert LoRA merge (gate_up_proj) is not "
                            "supported; merging raw FP8 without its companion scale would "
                            "corrupt the delta. Please open an issue at "
                            "https://github.com/unslothai/unsloth/issues."
                        )
                    merged_gate_up = _merge_moe_fused_gate_up_expert(
                        gate_up_W, lora_stats, torch.float32, is_transposed=_is_transposed_format
                    )
                    merged_gate_up = _store_merged(merged_gate_up, gate_up_W.dtype, gate_up_key)
                    _write_tensor_direct_torch(
                        mm,
                        header_metadata,
                        length_of_header,
                        gate_up_key,
                        merged_gate_up,
                        gate_up_W.dtype,
                        required = True,
                    )
                    # Free now: the next read and FP32 build both run before these names are rebound.
                    del gate_up_W, merged_gate_up
                    processed_mxfp4_keys.add(gate_up_key)
                    module_updated = True
                    if UNSLOTH_ENABLE_LOGGING and debug_logged < 8:
                        try:
                            logger.info(
                                f"[merge_debug] Merged GPT-OSS gate_up_proj for {shard_prefix}"
                            )
                            debug_logged += 1
                        except Exception:
                            pass
            else:
                down_key = _fused_stack_key(shard_prefix, "down_proj", header_metadata)
                if down_key is not None:
                    down_W = file.get_tensor(down_key)
                    if down_W.dtype in _FP8_WEIGHT_DTYPES:
                        raise RuntimeError(
                            "Unsloth: FP8 fused MoE expert LoRA merge (down_proj) is not "
                            "supported; merging raw FP8 without its companion scale would "
                            "corrupt the delta. Please open an issue at "
                            "https://github.com/unslothai/unsloth/issues."
                        )
                    merged_down = _merge_moe_fused_down_proj_expert(
                        down_W, lora_stats, torch.float32, is_transposed=_is_transposed_format
                    )
                    merged_down = _store_merged(merged_down, down_W.dtype, down_key)
                    _write_tensor_direct_torch(
                        mm,
                        header_metadata,
                        length_of_header,
                        down_key,
                        merged_down,
                        down_W.dtype,
                        required = True,
                    )
                    del down_W, merged_down
                    processed_mxfp4_keys.add(down_key)
                    module_updated = True
                    if UNSLOTH_ENABLE_LOGGING and debug_logged < 8:
                        try:
                            logger.info(
                                f"[merge_debug] Merged GPT-OSS down_proj for {shard_prefix}"
                            )
                            debug_logged += 1
                        except Exception:
                            pass

            if module_updated and not already_counted:
                count += 1
                counted_lora_modules.add(lora_key)
            continue

        _scheme = _detect_moe_perexpert_scheme(prefix, header_metadata)
        gate_name, up_name, down_name = _scheme or ("gate_proj", "up_proj", "down_proj")
        resolution_stats = lora_stats
        if getattr(resolution_stats, "module", None) is None:
            base_stats = converted_lora_weights.get(prefix + ".base_layer")
            if (
                base_stats is not None
                and getattr(base_stats, "module", None) is not None
            ):
                resolution_stats = base_stats
        num_experts = _resolve_moe_num_experts_with_header(
            prefix, resolution_stats, moe_num_experts,
            header_metadata, (gate_name, up_name, down_name),
        )
        if UNSLOTH_ENABLE_LOGGING and num_experts is not None and debug_logged < 2:
            try:
                logger.info(
                    f"[merge_debug] {lora_key}: merging {num_experts} experts via MoE merge path"
                )
                debug_logged += 1
            except Exception:
                pass
        if num_experts is None or num_experts == 0:
            if UNSLOTH_ENABLE_LOGGING and debug_logged < 4:
                try:
                    logger.info(f"[merge_debug] Skipping {lora_key}: num_experts missing")
                    debug_logged += 1
                except Exception:
                    pass
            continue

        if UNSLOTH_ENABLE_LOGGING and debug_logged < 8:
            try:
                logger.info(f"[merge_debug] Merging {lora_key} is_gate={is_gate} num_experts={num_experts} A={tuple(lora_stats.lora_A.shape) if getattr(lora_stats,'lora_A',None) is not None else None} B={tuple(lora_stats.lora_B.shape) if getattr(lora_stats,'lora_B',None) is not None else None}")
                debug_logged += 1
            except Exception:
                pass
        roles = (
            ("gate", gate_name, _merge_moe_gate_expert), ("up", up_name, _merge_moe_up_expert),
        ) if is_gate else (("down", down_name, _merge_moe_down_proj_expert),)
        for expert_idx in range(num_experts):
            for role, name, merge_fn in roles:
                key = f"{prefix}.{expert_idx}.{name}.weight"
                if key in header_metadata:
                    _expert_merges.append((lora_key, lora_stats, role, key, expert_idx, num_experts, merge_fn))

    _expert_merges.sort(key = lambda merge: _file_offset(merge[3]))
    for lora_key, lora_stats, role, key, expert_idx, num_experts, merge_fn in _expert_merges:
        if _merge_moe_expert_quant_aware(
            role, key, file, header_metadata, lora_stats,
            expert_idx, num_experts, output_dtype, mm, length_of_header,
            processed_mxfp4_keys, merge_fn,
            weight_block_size = weight_block_size,
        ) and lora_key not in counted_lora_modules:
            count += 1
            counted_lora_modules.add(lora_key)
    return count


def _apply_fused_expert_lora_delta(merged, lora_A_dev, lora_B_dev, num_experts, rank,
                                   dim_A, dim_B, alpha, use_transpose):
    """In-place merged[e] += alpha * B_e @ A_e, transposed if use_transpose; batched bmm falls back to a loop on OOM."""
    def _loop():
        for expert_idx in range(num_experts):
            start, end = expert_idx * rank, (expert_idx + 1) * rank
            columns = _moe_lora_b_expert_columns(expert_idx, num_experts, rank)
            delta = lora_B_dev[:, columns] @ lora_A_dev[start:end, :]
            merged[expert_idx].add_(delta.T if use_transpose else delta, alpha=alpha)
        return merged

    if merged.device.type == "cpu":
        return _loop()

    try:
        # (E, dim_B, rank) @ (E, rank, dim_A) -> (E, dim_B, dim_A) = per-expert delta.
        B_exp = _unflatten_moe_lora_b(lora_B_dev, num_experts, rank, dim_B)
        A_exp = lora_A_dev.reshape(num_experts, rank, dim_A).contiguous()
        delta = torch.bmm(B_exp, A_exp)
        merged.add_(delta.transpose(1, 2) if use_transpose else delta, alpha=alpha)
        return merged
    except RuntimeError as exc:
        if not is_out_of_memory(exc):
            raise
    # Drop the partial allocations before the memory-light per-expert loop.
    B_exp = A_exp = delta = None
    if merged.device.type == "cuda":
        torch.cuda.empty_cache()
    return _loop()
pass


def _merge_moe_fused_gate_up_expert(gate_up_W, lora_stats, output_dtype, is_transposed=None):
    """gate_up_W is (E, H, 2*I) transposed (GPT-OSS) or (E, 2*I, H); lora_A (E*R, H), lora_B (2*I, E*R)."""
    _refuse_dora_on_moe(lora_stats)
    if lora_stats.lora_A is not None and lora_stats.lora_B is not None:
        gate_up_W = _trained_merge_base(lora_stats, gate_up_W, "gate_up")
    _MOE_MERGE_STATE["attempted"] += 1
    try:
        if lora_stats.lora_A is None or lora_stats.lora_B is None:
            _record_moe_merge_fallback(
                "fused_gate_up", -1, "lora_A or lora_B is None",
                lora_stats, tuple(gate_up_W.shape),
            )
            return gate_up_W

        num_experts, dim1, dim2 = gate_up_W.shape
        total_rank, dim_A = lora_stats.lora_A.shape
        dim_B, total_rank_B = lora_stats.lora_B.shape

        if total_rank_B != total_rank:
            _record_moe_merge_fallback(
                "fused_gate_up", -1,
                f"total_rank mismatch (A.shape[0]={total_rank}, B.shape[1]={total_rank_B})",
                lora_stats, tuple(gate_up_W.shape),
            )
            return gate_up_W

        rank = total_rank // num_experts
        if total_rank % num_experts != 0:
            _record_moe_merge_fallback(
                "fused_gate_up", -1,
                f"total_rank {total_rank} not divisible by num_experts {num_experts}",
                lora_stats, tuple(gate_up_W.shape),
            )
            return gate_up_W

        # LoRA dims fix the layout; the hints only break the square (in == out) tie.
        std = (dim_A == dim2 and dim_B == dim1)
        trn = (dim_A == dim1 and dim_B == dim2)
        if std and not trn:
            use_transpose = False
        elif trn and not std:
            use_transpose = True
        elif getattr(lora_stats, "delta_transposed", None) is not None:
            use_transpose = lora_stats.delta_transposed
        elif is_transposed is not None:
            use_transpose = is_transposed
        else:
            _record_moe_merge_fallback(
                "fused_gate_up", -1,
                f"layout ambiguous (W.shape={tuple(gate_up_W.shape)}, A.shape={tuple(lora_stats.lora_A.shape)}, B.shape={tuple(lora_stats.lora_B.shape)})",
                lora_stats, tuple(gate_up_W.shape),
            )
            return gate_up_W

        device = _active_merge_device()
        gate_up_merged = gate_up_W.to(device, dtype=torch.float32, non_blocking=_merge_non_blocking())
        lora_A_dev = lora_stats.lora_A.to(device, dtype=torch.float32, non_blocking=_merge_non_blocking())
        lora_B_dev = lora_stats.lora_B.to(device, dtype=torch.float32, non_blocking=_merge_non_blocking())

        base_rows = _sample_rows(gate_up_merged)
        gate_up_merged = _apply_fused_expert_lora_delta(
            gate_up_merged, lora_A_dev, lora_B_dev, num_experts, rank,
            dim_A, dim_B, lora_stats.alpha, use_transpose,
        )

        gate_up_merged = _trained_merged_weight(lora_stats, gate_up_merged, "gate_up")
        _MOE_MERGE_STATE["applied"] += 1
        return _with_base_rows(gate_up_merged.to(output_dtype), base_rows)
    except (_MoELoRABLayoutError, _MoEMergeRefused):
        # Must raise: _merge_moe_experts_file writes whatever this returns.
        raise
    except Exception as exc:
        _record_moe_merge_fallback(
            "fused_gate_up", -1, repr(exc),
            lora_stats, tuple(gate_up_W.shape),
        )
        return gate_up_W


def _merge_moe_fused_down_proj_expert(down_W, lora_stats, output_dtype, is_transposed=None):
    """down_W is (E, I, H) transposed (GPT-OSS) or (E, H, I); lora_A (E*R, I), lora_B (H, E*R)."""
    _refuse_dora_on_moe(lora_stats)
    if lora_stats.lora_A is not None and lora_stats.lora_B is not None:
        down_W = _trained_merge_base(lora_stats, down_W, "down")
    _MOE_MERGE_STATE["attempted"] += 1
    try:
        if lora_stats.lora_A is None or lora_stats.lora_B is None:
            _record_moe_merge_fallback(
                "fused_down", -1, "lora_A or lora_B is None",
                lora_stats, tuple(down_W.shape),
            )
            return down_W

        num_experts, dim1, dim2 = down_W.shape
        total_rank, dim_A = lora_stats.lora_A.shape
        dim_B, total_rank_B = lora_stats.lora_B.shape

        if total_rank_B != total_rank:
            _record_moe_merge_fallback(
                "fused_down", -1,
                f"total_rank mismatch (A.shape[0]={total_rank}, B.shape[1]={total_rank_B})",
                lora_stats, tuple(down_W.shape),
            )
            return down_W

        rank = total_rank // num_experts
        if total_rank % num_experts != 0:
            _record_moe_merge_fallback(
                "fused_down", -1,
                f"total_rank {total_rank} not divisible by num_experts {num_experts}",
                lora_stats, tuple(down_W.shape),
            )
            return down_W

        # LoRA dims fix the layout; the hints only break the square (in == out) tie.
        std = (dim_A == dim2 and dim_B == dim1)
        trn = (dim_A == dim1 and dim_B == dim2)
        if std and not trn:
            use_transpose = False
        elif trn and not std:
            use_transpose = True
        elif getattr(lora_stats, "delta_transposed", None) is not None:
            use_transpose = lora_stats.delta_transposed
        elif is_transposed is not None:
            use_transpose = is_transposed
        else:
            _record_moe_merge_fallback(
                "fused_down", -1,
                f"layout ambiguous (W.shape={tuple(down_W.shape)}, A.shape={tuple(lora_stats.lora_A.shape)}, B.shape={tuple(lora_stats.lora_B.shape)})",
                lora_stats, tuple(down_W.shape),
            )
            return down_W

        device = _active_merge_device()
        down_merged = down_W.to(device, dtype=torch.float32, non_blocking=_merge_non_blocking())
        lora_A_dev = lora_stats.lora_A.to(device, dtype=torch.float32, non_blocking=_merge_non_blocking())
        lora_B_dev = lora_stats.lora_B.to(device, dtype=torch.float32, non_blocking=_merge_non_blocking())

        base_rows = _sample_rows(down_merged)
        down_merged = _apply_fused_expert_lora_delta(
            down_merged, lora_A_dev, lora_B_dev, num_experts, rank,
            dim_A, dim_B, lora_stats.alpha, use_transpose,
        )

        down_merged = _trained_merged_weight(lora_stats, down_merged, "down")
        _MOE_MERGE_STATE["applied"] += 1
        return _with_base_rows(down_merged.to(output_dtype), base_rows)
    except (_MoELoRABLayoutError, _MoEMergeRefused):
        # Must raise: _merge_moe_experts_file writes whatever this returns.
        raise
    except Exception as exc:
        _record_moe_merge_fallback(
            "fused_down", -1, repr(exc),
            lora_stats, tuple(down_W.shape),
        )
        return down_W


def _mxfp4_base_returns_transposed(convert_cpu_variant, transformers_version):
    # All Unsloth Zoo code licensed under LGPLv3
    """Stock transformers self-transposes from 4.56.0; Unsloth's patch, which injects the _cpu variant, never does."""
    if convert_cpu_variant is not None:
        return False
    try:
        # Release tuple: 4.56.0 pre-releases are 4.56.0; plain Version double-transposes them.
        return Version(transformers_version).release >= (4, 56, 0)
    except Exception:
        return True


def _fold_perexpert_lora_into_fused(W, fused_base_name, converted_lora_weights):
    """Fold per-expert Linear LoRA into the fused W (E, in, out) in place; returns the number of experts merged."""
    if W is None or W.dim() != 3:
        return 0
    _m_base = re.match(r"^(.*\.experts)\.(gate_up_proj|down_proj)$", fused_base_name)
    if _m_base is None:
        return 0
    _experts_prefix = _m_base.group(1)
    _perexpert_leaf = "gate_up_projs" if _m_base.group(2) == "gate_up_proj" else "down_projs"
    _num_experts = W.shape[0]
    folded = 0
    for _lk, _ls in converted_lora_weights.items():
        if not isinstance(_lk, str):
            continue
        _m = re.match(r"^(.*\.experts)\.(gate_up_projs|down_projs)\.(\d+)$", _lk)
        if _m is None or _m.group(1) != _experts_prefix or _m.group(2) != _perexpert_leaf:
            continue
        _idx = int(_m.group(3))
        if _idx >= _num_experts or _ls.lora_A is None or _ls.lora_B is None:
            continue
        _refuse_dora_on_moe(_ls)
        # W[idx] is (in, out); _merge_lora expects a Linear weight (out, in).
        _w_lin = W[_idx].transpose(0, 1).contiguous()
        _merged = _merge_lora(_w_lin, _ls, f"{fused_base_name}.{_idx}")
        W[_idx] = _store_merged(_merged, W.dtype, f"{fused_base_name}.{_idx}").transpose(0, 1).to(W.device)
        folded += 1
    return folded
pass


def _paramwrapper_expert_lora(converted_lora_weights, fused_base_name):
    """PEFT ParamWrapper LoRA of a fused expert tensor, keyed on experts plus `.base_layer` per extra target, or None."""
    _m = re.match(r"^(.*\.experts)\.(gate_up_proj|down_proj)$", fused_base_name)
    if _m is None:
        return None
    key = _m.group(1)
    while key in converted_lora_weights:
        stats = converted_lora_weights[key]
        if getattr(stats, "parameter_name", None) == _m.group(2) and getattr(stats, "lora_A", None) is not None:
            return stats
        key += ".base_layer"
    return None
pass


class _ShardOnDisk:
    """Writes each tensor straight to its place in `path`, so no more than that tensor is in RAM."""
    _CHUNK = 64 * 1024 * 1024

    def __init__(self, path, expected, metadata, stack = None, in_order = False):
        self.path, self.metadata, self.in_order = path, metadata, in_order
        self._expected = expected
        self._where = {}  # name: (dtype, shape, offset) of what was written
        header, self._slots, self._end = self._layout(expected, stack)
        self._file = open(path, "w+b")
        self.thread = threading.get_ident()
        _SHARDS_BEING_WRITTEN.append(self)
        self._file.write(header)
        self.length_of_header = int.from_bytes(header[:8], "little")
        self.header_metadata = json.loads(header[8:])

    def _layout(self, entries, stack = None):
        """(header bytes, {name: offset in the file}, end of the file), as `save_file` lays `entries` out."""
        # The dtype order of `save_file` depends on the safetensors version, so it is probed.
        dtypes = list(dict.fromkeys(dtype for dtype, _ in entries.values()))
        blob = safetensors.torch.save({str(i): torch.zeros(1, dtype = dtype) for i, dtype in enumerate(dtypes)})
        probe = json.loads(blob[8 : 8 + int.from_bytes(blob[:8], "little")])
        rank = {dtypes[int(i)]: n for n, i in enumerate(probe)}
        names = list(entries) if self.in_order else sorted(entries, key = lambda name: (rank[entries[name][0]], name))
        header, slots, offset = {"__metadata__": self.metadata}, {}, 0
        for name in names:
            dtype, shape = entries[name]
            slots[name] = offset
            size = int(np.prod(shape, dtype = np.int64)) * torch.empty(0, dtype = dtype).element_size()
            header[name] = {
                "dtype": probe[str(dtypes.index(dtype))]["dtype"], "shape": list(shape),
                "data_offsets": [offset, offset + size],
            }
            offset += size
        header, slots, offset = (stack(header) if stack is not None else None) or (header, slots, offset)
        header = json.dumps(header, separators = (",", ":"), ensure_ascii = False).encode("utf-8")
        header += b" " * (-len(header) % 8)
        start = 8 + len(header)
        return len(header).to_bytes(8, "little") + header, {k: start + v for k, v in slots.items()}, start + offset

    def __setitem__(self, name, tensor):
        tensor = tensor.detach()
        kind = (tensor.dtype, tuple(tensor.shape))
        offset = self._slots[name] if self._expected.get(name) == kind else self._end
        data = Parts(tensor.contiguous())
        self._file.seek(offset)
        for _, part in data: self._file.write(memoryview(part))
        if offset == self._end: self._end += data.nbytes
        self._where[name] = (*kind, offset)

    def __len__(self):
        return len(self._where)

    def __contains__(self, name):
        return name in self._where

    def put(self, names, offset, data):
        self._file.seek(offset)
        self._file.write(data)
        for name in names: self._where[name] = (*self._expected[name], self._slots[name])

    def read(self, offset, size):
        self._file.seek(offset)
        data = bytearray(size)
        if self._file.readinto(data) != size: raise RuntimeError(f"Unsloth: unexpected EOF reading {self.path}")
        return data

    def save(self):
        entries = {name: (dtype, shape) for name, (dtype, shape, _) in self._where.items()}
        if entries != self._expected or any(self._slots[k] != w[2] for k, w in self._where.items()):
            header, slots, _ = self._layout(entries)
            other = self.path + ".unsloth_tmp"
            precreate_private_temp(other, self.path)
            try:
                with open(other, "wb") as out:
                    out.write(header)
                    for name, start in sorted(slots.items(), key = lambda slot: slot[1]):
                        dtype, shape, offset = self._where[name]
                        size = int(np.prod(shape, dtype = np.int64)) * torch.empty(0, dtype = dtype).element_size()
                        self._file.seek(offset)
                        while size > 0:
                            chunk = self._file.read(min(self._CHUNK, size))
                            if not chunk: raise RuntimeError(f"Unsloth: unexpected EOF reading {self.path}")
                            out.write(chunk)
                            size -= len(chunk)
                keep_mode(other, self.path)
                self._file.close()
                os.replace(other, self.path)
            except BaseException:
                try: os.remove(other)
                except OSError: pass
                raise
        self._file.close()
        _SHARDS_BEING_WRITTEN.remove(self)

    def discard(self):
        _SHARDS_BEING_WRITTEN.remove(self)
        try: self._file.close()
        except Exception: pass
        try: os.remove(self.path)
        except OSError: pass
pass


class _DecodedShard:
    def __init__(self, tensors, decode):
        self._tensors, self._decode = tensors, decode
        self.length_of_header = tensors.length_of_header
        self.header_metadata = tensors.header_metadata
        entries = {k: v["data_offsets"] for k, v in self.header_metadata.items() if k != "__metadata__"}
        starts = sorted((8 + self.length_of_header + start, stop, k) for k, (start, stop) in entries.items())
        self._inside, self._names = {k: [] for k in entries}, {start: k for start, _, k in starts}
        for name, slot in tensors._slots.items():
            owner = name if name in self._inside else starts[bisect.bisect_right(starts, (slot, float("inf"))) - 1][2]
            self._inside[owner].append(name)

    def keys(self):
        return list(self._inside)

    def get_tensor(self, key):
        inside = self._inside[key]
        if inside == [key]: return self._decode(key)
        dtype, shape = _stored_as(self.header_metadata[key])
        out = torch.empty(shape, dtype = dtype)
        flat, start = out.view(-1), min(self._tensors._slots[name] for name in inside)
        for name in inside:
            part, at = self._decode(name), (self._tensors._slots[name] - start) // out.element_size()
            flat[at : at + part.numel()] = part.reshape(-1)
        return out

    def __setitem__(self, index, data):
        self._tensors.put(self._inside[self._names[index.start]], index.start, data)

    def read_back(self, start, stop):
        inside = self._inside[self._names[start]] if stop > start else ()
        return self._tensors.read(start, stop - start) if inside and inside[0] in self._tensors else None

    def close(self): pass
pass


def _stored_as(entry):
    return SAFETENSORS_DTYPES[entry["dtype"]], tuple(entry["shape"])
pass


def _merged_shape(shape, live, lora_stats):
    """`shape` after a trained copy (modules_to_save) or a resized vocabulary (`live`) took the tensor's place."""
    module = getattr(lora_stats, "module", None)
    if module is not None and getattr(lora_stats, "lora_A", None) is None:
        live = _get_modules_to_save_weight(module)
        if live is None: live = getattr(module, "weight", None)
        return shape if live is None else tuple(live.shape)
    if lora_stats is not None or live is None or not live.dtype.is_floating_point or live.element_size() < 2: return shape
    return tuple(live.shape) if live.dim() == len(shape) and tuple(live.shape[1:]) == tuple(shape[1:]) else shape
pass


@torch.inference_mode
@_removes_unfinished_shards
def _merge_and_overwrite_lora_mxfp4(save_directory, filename, lora_weights, output_dtype, model_class_name, base_model_is_quantized=False, quant_type=None, biases=None, vocab_modules=None, source_path=None):
    # All Unsloth Zoo code licensed under LGPLv3
    filename_original = os.path.join(save_directory, filename)
    _assert_shard_is_inside(filename_original, save_directory)
    source = source_path if source_path is not None else filename_original
    count = 0
    safetensor_keys_seen = set()

    converted_lora_weights = _convert_lora_keys_to_safetensor_format(
        lora_weights,
        [],
        model_class_name = model_class_name,
    )

    with safe_open(source, framework = "pt", device = "cpu") as file:
        safetensor_keys = list(file.keys())
        safetensor_keys_seen.update(safetensor_keys)
        bias_overrides = _get_bias_overrides(biases, safetensor_keys, model_class_name)
        vocab_overrides = _get_vocab_overrides(vocab_modules, safetensor_keys, model_class_name, bias_overrides)

        converted_lora_weights = _convert_lora_keys_to_safetensor_format(
            lora_weights,
            safetensor_keys,
            model_class_name = model_class_name,
        )

        processed_mxfp4_keys = set()

        def _lora_of(output_key):
            lora_key = output_key[:-len(".weight")] if output_key.endswith(".weight") else output_key
            lora_stats = converted_lora_weights.get(lora_key, None)
            # Gemma4 ClippableLinear (.linear.weight -> .weight), mirror the standard merge loop
            if lora_stats is None and lora_key.endswith(".linear"):
                lora_stats = converted_lora_weights.get(lora_key[: -len(".linear")], None)
            return lora_key, lora_stats

        header_metadata = _read_shard_header(source)[1]
        expected = {}
        for key in safetensor_keys:
            if key.endswith("_scales"): continue
            dtype, shape = _stored_as(header_metadata[key])
            if key.endswith("_blocks"):
                key = key[:-len("_blocks")]
                if key + "_scales" not in header_metadata: continue
                shape = (shape[0], 32 * shape[2], shape[1]) if len(shape) == 4 else shape
            lora_key, lora_stats = _lora_of(key)
            shape = _merged_shape(shape, vocab_overrides.get(lora_key), lora_stats)
            if key in bias_overrides: shape = tuple(bias_overrides[key].shape)
            expected[key] = (output_dtype or dtype, shape)
        # In the same directory for the atomic rename.
        with tempfile.NamedTemporaryFile(suffix=".safetensors", dir=save_directory, delete=False) as tmpfile:
            temp_filename_safetensors = tmpfile.name
        tensors = _ShardOnDisk(temp_filename_safetensors, expected, {"format": "pt"})

        for key in safetensor_keys:
            if key in processed_mxfp4_keys:
                continue

            W = None
            output_key = key
            action_logged = False

            if key.endswith("_blocks"):
                if convert_moe_packed_tensors is None:
                    raise ImportError("MXFP4 dequantization is required, but `convert_moe_packed_tensors` could not be imported.")

                base_name = key[:-len("_blocks")]
                scales_key = base_name + "_scales"
                output_key = base_name
                if scales_key not in safetensor_keys:
                    warnings.warn(f"Found mxfp4 tensor {key} but missing its scales tensor {scales_key}. Skipping.")
                    continue

                # Refuse DoRA before the dequant: _merge_lora would fail with an opaque 3D shape error.
                _mxfp4_lora_stats = converted_lora_weights.get(base_name, None)
                if _mxfp4_lora_stats is not None and getattr(_mxfp4_lora_stats, "lora_A", None) is not None:
                    _refuse_dora_on_moe(_mxfp4_lora_stats)

                blocks_tensor, scales_tensor = file.get_tensor(key), file.get_tensor(scales_key)

                device_empty_cache()

                device_type, device_id, rows_per_chunk = _choose_mxfp4_processing_strategy(
                    blocks_tensor, scales_tensor
                )

                # Re-import so a patch applied after this module was imported is still picked up.
                try:
                    from transformers.integrations.mxfp4 import convert_moe_packed_tensors as _cmpt_base
                except (ImportError, ModuleNotFoundError):
                    _cmpt_base = convert_moe_packed_tensors
                try:
                    from transformers.integrations.mxfp4 import convert_moe_packed_tensors_cpu as _cmpt_cpu
                except (ImportError, ModuleNotFoundError):
                    _cmpt_cpu = None
                import transformers as _tx_for_mxfp4
                _base_returns_transposed = _mxfp4_base_returns_transposed(
                    _cmpt_cpu, getattr(_tx_for_mxfp4, "__version__", None),
                )

                if device_type == 'cpu' and _cmpt_cpu is not None:
                    W = _cmpt_cpu(
                        blocks_tensor, scales_tensor, rows_per_chunk=rows_per_chunk
                    ).transpose(1, 2).contiguous()
                    if UNSLOTH_ENABLE_LOGGING:
                        logger.info(f"[DEBUG] Using CPU dequantization for {base_name} with {rows_per_chunk:,} rows per chunk")
                else:
                    W = _cmpt_base(
                        blocks_tensor, scales_tensor, rows_per_chunk=rows_per_chunk
                    )
                    W = W.contiguous() if _base_returns_transposed else W.transpose(1, 2).contiguous()
                    if UNSLOTH_ENABLE_LOGGING:
                        _which = "GPU" if device_type != 'cpu' else "CPU-fallback"
                        logger.info(f"[DEBUG] Using {_which} dequantization for {base_name} with {rows_per_chunk:,} rows per chunk")

                processed_mxfp4_keys.add(key); processed_mxfp4_keys.add(scales_key)

                lora_stats = converted_lora_weights.get(base_name, None)
                if lora_stats and hasattr(lora_stats, 'lora_A') and lora_stats.lora_A is not None:
                    _refuse_dora_on_moe(lora_stats)
                    if UNSLOTH_ENABLE_LOGGING:
                        logger.info(f"[DEBUG] DEQUANTIZING MXFP4 & MERGING LoRA into Key Group: {base_name}")
                    count += 1; W = _store_merged(_merge_lora(W, lora_stats, output_key), output_dtype, output_key)
                elif (_pw_stats := _paramwrapper_expert_lora(converted_lora_weights, base_name)) is not None:
                    # Dequantized W is GPT-OSS (E, in, out), hence is_transposed.
                    _merge_fused = (_merge_moe_fused_gate_up_expert if base_name.endswith(".gate_up_proj")
                                    else _merge_moe_fused_down_proj_expert)
                    W = _store_merged(
                        _merge_fused(W, _pw_stats, torch.float32, is_transposed = True), output_dtype or W.dtype, output_key,
                    )
                    count += 1
                    if UNSLOTH_ENABLE_LOGGING:
                        logger.info(f"[DEBUG] DEQUANTIZING MXFP4 & MERGING expert LoRA into Key Group: {base_name}")
                else:
                    # The fused-name lookup misses per-expert Linear LoRA, so fold each delta into its slice of W.
                    if output_dtype is torch.float32: W = W.to(output_dtype)  # each merged slice is stored in the dtype of W
                    _folded = _fold_perexpert_lora_into_fused(W, base_name, converted_lora_weights)
                    count += _folded
                    if UNSLOTH_ENABLE_LOGGING:
                        if _folded:
                            logger.info(f"[DEBUG] DEQUANTIZING MXFP4 & MERGING {_folded} per-expert LoRA(s) into Key Group: {base_name}")
                        else:
                            logger.info(f"[DEBUG] DEQUANTIZING MXFP4 Key Group: {base_name}")
                action_logged = True

            elif key.endswith("_scales"):
                continue

            else:
                W = file.get_tensor(key)


            W = bias_overrides.get(output_key, W)
            lora_key, lora_stats = _lora_of(output_key)
            W = _apply_vocab_override(W, vocab_overrides, lora_key, lora_stats)

            if W is not None and lora_stats is not None and hasattr(lora_stats, 'lora_A') and lora_stats.lora_A is not None:
                if not action_logged:
                    count += 1
                    W = _store_merged(_merge_lora(W, lora_stats, output_key), output_dtype, output_key)
                    action_logged = True
            elif (W is not None and lora_stats is not None and not action_logged
                  and getattr(lora_stats, "lora_A", None) is None
                  and getattr(lora_stats, "module", None) is not None):
                # modules_to_save without a LoRA delta must be written and counted, else Step-7 sees an extra module and aborts.
                saved_weight = _get_modules_to_save_weight(lora_stats.module)
                if saved_weight is None and hasattr(lora_stats.module, "weight"):
                    saved_weight = lora_stats.module.weight
                if saved_weight is not None:
                    W = saved_weight.to(
                        W.device,
                        dtype = output_dtype if output_dtype is not None else W.dtype,
                    )
                    count += 1
                    action_logged = True

            if W is None:
                continue

            W = W.to(output_dtype)
            tensors[output_key] = W

            if W.numel() * W.element_size() >= _EMPTY_CACHE_BYTES_THRESHOLD:
                device_empty_cache()

        tensors.save()

    # CRITICAL: Force cleanup to release file handles on Windows
    if os.name == 'nt':
        gc.collect()
        time.sleep(0.1)

    try:
        os.replace(temp_filename_safetensors, filename_original)
    except OSError as e:
        print(f"Error renaming temporary file: {e}. Attempting copy and replace.")
        import shutil

        if os.name == 'nt':
            for attempt in range(3):
                try:
                    shutil.copy2(temp_filename_safetensors, filename_original)
                    break
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.5)
                    gc.collect()
        else:
            shutil.copy2(temp_filename_safetensors, filename_original)

        try:
            os.remove(temp_filename_safetensors)
        except:
            pass

    return count, safetensor_keys_seen
pass

# FP8 dtypes and scale suffixes are dropped on merge; underscore variants cover fused params.
_FP8_WEIGHT_DTYPES = tuple(
    getattr(torch, _n) for _n in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, _n)
)
# `.scale` is DeepSeek-V4.1's layout: e8m0 `<base>.scale` beside each FP8 `<base>.weight`.
_FP8_SCALE_SUFFIXES = (".weight_scale_inv", ".weight_scale", ".input_scale", ".activation_scale",
                       "_input_scale", "_activation_scale", "_scale_inv", "_scale", ".scale")
_FP8_HEADER_DTYPES = ("F8_E4M3", "F8_E5M2")
_FP8_CANONICAL_SCALE_SUFFIXES = (".weight_scale_inv", ".weight_scale", "_scale_inv", "_scale")
# DeepSeek-V4.1 fp4 experts: int8 bytes hold two e2m1 codes (low nibble first), one e8m0 scale per 32 values.
_FP4_PACKED_HEADER_DTYPES = ("I8", "U8")
_FP4_SCALE_HEADER_DTYPE = "F8_E8M0"
# bitsandbytes LLM.int8: int8 codes in <base>.weight, row absmax in <base>.SCB.
# compressed-tensors int-quantized: int8 codes in <base>.weight, their scale in <base>.weight_scale.
_INT8_OWN_SUFFIXES = (".SCB", ".weight_format", ".weight_g_idx", ".input_zero_point", ".output_scale", ".output_zero_point")
_INT8_COMPANION_SUFFIXES = _INT8_OWN_SUFFIXES + (".weight_scale", ".weight_zero_point", ".input_scale")


def _is_int8_weight(key, dtype_of, has_key):
    if not key.endswith(".weight") or dtype_of(key) != "I8":
        return False
    base = key[: -len(".weight")]
    return has_key(base + ".SCB") or dtype_of(base + ".weight_scale") in ("BF16", "F16", "F32", "F64")


def _int8_dequantize(key, codes, scale, zero_point = None, group_of_column = None, block_size = None):
    if group_of_column is not None and bool((group_of_column < 0).any()): group_of_column = None  # -1: in column order
    def spread(stored):
        x = stored.to(torch.float32)
        if x.numel() == 1: return x.reshape(())
        if x.ndim == 1: x = x.unsqueeze(1)
        fits = x.ndim == codes.ndim
        for dim, (have, want) in enumerate(zip(x.shape, codes.shape) if fits else ()):
            if have in (1, want): continue
            if group_of_column is not None and dim == codes.ndim - 1:
                x = x.index_select(dim, group_of_column.long())
                continue
            size = block_size[dim] if block_size is not None and codes.ndim == 2 else 0
            if not size or -(-want // size) != have:
                if want % have: fits = False; break
                size = want // have
            x = x.repeat_interleave(size, dim).narrow(dim, 0, want)
        if not fits:
            raise RuntimeError(
                f"Unsloth: the scale {tuple(stored.shape)} of the INT8 weight '{key}' {tuple(codes.shape)} does not divide it "
                "into equal groups; cannot dequantize to 16bit. The merged model would be corrupted."
            )
        return x
    values = codes.to(torch.float32)
    if zero_point is not None: values -= spread(zero_point)
    return values.mul_(spread(scale))


def _dot_scale_is_companion(base, has_key):
    return not any(has_key(base + s) for s in _FP8_CANONICAL_SCALE_SUFFIXES)


def _fp4_packed_scale_key(key, dtype_of, has_key):
    # A canonical weight scale beside it makes `.scale` the module's own buffer, not an fp4 block scale.
    if not isinstance(key, str) or not key.endswith(".weight") or dtype_of(key) not in _FP4_PACKED_HEADER_DTYPES:
        return None
    base = key[: -len(".weight")]
    if dtype_of(key + "_scale_inv") == _FP4_SCALE_HEADER_DTYPE:  # a V4.1 n-gram table saved with its model
        return key + "_scale_inv"
    if not _dot_scale_is_companion(base, has_key):
        return None
    scale_key = base + ".scale"
    return scale_key if dtype_of(scale_key) == _FP4_SCALE_HEADER_DTYPE else None


def _modelopt_nvfp4_scale_keys(key, dtype_of, has_key):
    """ModelOpt NVFP4: uint8 `weight`, e4m3 `weight_scale` per 16 values, `weight_scale_2` (multiplies)."""
    if not isinstance(key, str) or not key.endswith(".weight") or dtype_of(key) != "U8":
        return None
    scale, scale_2 = key + "_scale", key + "_scale_2"
    return (scale, scale_2) if dtype_of(scale) == "F8_E4M3" and has_key(scale_2) else None


def _fp4_expert_missing_scale(key, dtype_of, has_key, fp4_experts = False):
    # Without this check, merged_16bit would write the half-width packed bytes and report success.
    if not isinstance(key, str) or not key.endswith(".weight") or not (fp4_experts or ".experts." in key):
        return False
    if dtype_of(key) not in _FP4_PACKED_HEADER_DTYPES:
        return False
    base = key[: -len(".weight")]
    return not has_key(base + ".scale") and _dot_scale_is_companion(base, has_key)


def _fp4_packed_dequantize(packed, scale, key):
    if scale is None:
        raise RuntimeError(
            f"Unsloth: fp4-packed weight '{key}' has no e8m0 scale in this export's shards; cannot dequantize "
            "to 16bit. The merged model would be corrupted."
        )
    if (
        packed.dtype not in (torch.int8, torch.uint8)
        or packed.ndim < 2
        or packed.shape[-1] % 16 != 0
        or tuple(scale.shape) != (*packed.shape[:-1], packed.shape[-1] // 16)
        or scale.element_size() != 1
    ):
        raise RuntimeError(
            f"Unsloth: fp4-packed weight '{key}' {tuple(packed.shape)} {packed.dtype} does not match its e8m0 "
            f"scale {tuple(scale.shape)} {scale.dtype} (one scale per 32 values); cannot dequantize to 16bit. "
            "The merged model would be corrupted."
        )
    from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch
    blocks = packed.view(torch.uint8).reshape(*packed.shape[:-1], packed.shape[-1] // 16, 16)
    exponents = scale.view(torch.uint8)
    out = mxfp4_dequantize_torch(blocks, exponents, dtype = torch.float32)
    # e8m0 0xFF is NaN: the whole 32-value block is NaN, not 2^128 times its codes.
    nan_blocks = exponents == 0xFF
    if bool(nan_blocks.any()):
        out = out.masked_fill(nan_blocks.repeat_interleave(32, dim = -1), float("nan"))
    return out

# compressed-tensors NVFP4: uint8 weight_packed, two E2M1 codes per byte (low nibble first), scale per 16 columns.
_NVFP4_PACKED_SUFFIX = ".weight_packed"
_NVFP4_COMPANION_SUFFIXES = (".weight_scale", ".weight_global_scale", ".input_global_scale",
                             ".input_scale", ".weight_zero_point")
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

def _nvfp4_dequantize(packed, scale, global_scale):
    """fp32 (..., rows, 2 * cols) weight, as in compressed-tensors NVFP4PackedCompressor.decompress."""
    lead, half = packed.shape[:-1], packed.shape[-1]
    # Other pack-quantized formats (int32 packs) share the weight_packed name: refuse rather than misdecode.
    expected_scale = (*lead, (half * 2) // 16)
    if (
        packed.dtype != torch.uint8
        or scale.dtype != getattr(torch, "float8_e4m3fn", None)
        or tuple(scale.shape) != expected_scale
    ):
        raise RuntimeError(
            f"Unsloth: weight_packed {tuple(packed.shape)} {packed.dtype} with scale {tuple(scale.shape)} "
            f"{scale.dtype} is not NVFP4 (uint8 codes, float8_e4m3fn scale of shape {expected_scale}). "
            "The merged model would be corrupted."
        )
    codes = torch.stack((packed & 0x0F, packed >> 4), dim = -1).reshape(*lead, half * 2)
    values = torch.tensor(_E2M1_VALUES, dtype = torch.float32)[(codes & 0x07).long()]
    values = torch.where((codes & 0x08).bool(), -values, values)
    if global_scale is None:
        raise RuntimeError(
            f"Unsloth: NVFP4 weight of shape {tuple(packed.shape)} has no weight_global_scale; "
            "cannot dequantize to 16bit. The merged model would be corrupted."
        )
    group_scale = scale.to(torch.float32)
    global_scale = global_scale.to(torch.float32)
    experts = 1
    for dim in lead[:-1]:
        experts *= dim
    if global_scale.numel() == 1:
        group_scale = group_scale / global_scale.reshape(())
    elif global_scale.numel() == experts:
        # Fused MoE experts: one global scale per expert, broadcast over its rows and groups.
        group_scale = group_scale / global_scale.reshape(*lead[:-1], 1, 1)
    else:
        raise RuntimeError(
            f"Unsloth: NVFP4 weight of shape {tuple(packed.shape)} has {global_scale.numel()} global "
            "scales; expected 1 or one per expert. The merged model would be corrupted."
        )
    return (values.view(*lead, -1, 16) * group_scale.unsqueeze(-1)).view(*lead, half * 2)
pass

def _is_nvfp4_compressed_tensors_config(quant_config):
    if not isinstance(quant_config, dict) or str(quant_config.get("quant_method", "")).lower() != "compressed-tensors":
        return False
    if "nvfp4" in str(quant_config.get("format", "")).lower():
        return True
    return any(
        isinstance(group, dict) and "nvfp4" in str(group.get("format", "")).lower()
        for group in (quant_config.get("config_groups") or {}).values()
    )
pass

def _is_mxfp8_compressed_tensors_config(quant_config):
    if not isinstance(quant_config, dict) or str(quant_config.get("quant_method", "")).lower() != "compressed-tensors":
        return False
    if str(quant_config.get("format", "")).lower() == "mxfp8-quantized":
        return True
    return any(
        isinstance(group, dict) and str(group.get("format", "")).lower() == "mxfp8-quantized"
        for group in (quant_config.get("config_groups") or {}).values()
    )
pass

def _is_int_quantized_config(quant_config):
    """compressed-tensors INT8 with one code per byte; the packed layout has its own decoder."""
    if not isinstance(quant_config, dict) or str(quant_config.get("quant_method", "")).lower() != "compressed-tensors":
        return False
    if isinstance(quant_config.get("quantization_config"), dict): quant_config = quant_config["quantization_config"]
    groups = [g for g in (quant_config.get("config_groups") or {}).values() if isinstance(g, dict)]
    formats = {str(g.get("format") or quant_config.get("format", "")).lower() for g in groups}
    return bool(formats & {"int-quantized", "naive-quantized"}) and not any("pack" in f for f in formats)
pass

def _nvfp4_bases(keys):
    return {k[: -len(_NVFP4_PACKED_SUFFIX)] for k in keys if isinstance(k, str) and k.endswith(_NVFP4_PACKED_SUFFIX)}
pass

_FP8_TABLE_SHARD = re.compile(r"^(.*)\.shard_\d+$")
# kv_cache_scheme buffers: unused without the quantization config, and unknown to the GGUF converter.
_KV_CACHE_SCALE = re.compile(r"\.[qkv]_(?:scale|zero_point)$")

def _declares_kv_cache_scales(quant):
    # `kv_cache_scheme` in config.json, `kv_cache_quant_algo` in ModelOpt's hf_quant_config.json.
    nested = quant.get("quantization")
    blocks = (quant, nested) if isinstance(nested, dict) else (quant,)
    return any(block.get("kv_cache_scheme") or block.get("kv_cache_quant_algo") for block in blocks)
pass

def _fp8_shared_shard_scale(file, header_metadata, base, extra_scale_lookup = None):
    """`<table>.weight_scale` shared by `<table>.shard_<i>.weight` (Qwen3.8-Flash-Next-FP8 n-gram table)."""
    m = _FP8_TABLE_SHARD.match(base)
    if m is None:
        return None
    key = m.group(1) + ".weight_scale"
    scale = file.get_tensor(key) if key in header_metadata else (
        extra_scale_lookup(key) if extra_scale_lookup is not None else None)
    return scale if scale is not None and scale.numel() == 1 else None
pass

def _fp8_dequantize_weight(file, header_metadata, weight_key, weight_block_size = None, extra_scale_lookup = None, output_dtype = None):
    """Return (dequantized weight, scale keys to drop); raises if an FP8 weight has no usable scale."""
    from unsloth_zoo.temporary_patches.moe_utils_fp8 import _fp8_dequant_blockwise
    W = file.get_tensor(weight_key)
    base = weight_key[: -len(".weight")] if weight_key.endswith(".weight") else weight_key
    if W.dtype == torch.int8 and weight_key.endswith(".weight"):
        def companion(suffix):
            key = base + suffix
            if key in header_metadata: return file.get_tensor(key)
            return extra_scale_lookup(key) if extra_scale_lookup is not None else None
        SCB = companion(".SCB")
        scale = companion(".weight_scale") if SCB is None else SCB.to(torch.float32).view(-1, 1) / 127.0
        if scale is not None and scale.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
            return (
                _int8_dequantize(weight_key, W, scale) if SCB is not None else _int8_dequantize(
                    weight_key, W, scale, companion(".weight_zero_point"), companion(".weight_g_idx"), weight_block_size,
                ),
                [base + s for s in _INT8_COMPANION_SUFFIXES if base + s in header_metadata],
            )
    if W.dtype not in _FP8_WEIGHT_DTYPES:
        return W, []
    scale_inv = None
    # Suffix priority before shard: a same-shard `.scale` must not shadow a sibling-shard weight_scale_inv.
    for suffix in (".weight_scale_inv", ".weight_scale", "_scale_inv", "_scale", ".scale"):
        cand = base + suffix
        if cand in header_metadata:
            scale_inv = file.get_tensor(cand)
        elif extra_scale_lookup is not None:
            scale_inv = extra_scale_lookup(cand)
        if scale_inv is not None:
            break
    if scale_inv is None:
        scale_inv = _fp8_shared_shard_scale(file, header_metadata, base, extra_scale_lookup)
    if scale_inv is None:
        raise RuntimeError(
            f"Unsloth: FP8 weight '{weight_key}' has no companion weight_scale / "
            "weight_scale_inv; cannot dequantize to 16bit. The merged model would be "
            "corrupted. Please file a bug at https://github.com/unslothai/unsloth/issues."
        )
    if output_dtype is torch.float32 and scale_inv.dtype in (torch.bfloat16, torch.float16):
        scale_inv = scale_inv.to(torch.float32)  # the product is rounded to the dtype of the scale
    scale_keys = [base + s for s in _FP8_SCALE_SUFFIXES if base + s in header_metadata]
    if base + ".scale" in scale_keys and not _dot_scale_is_companion(base, lambda k: k in header_metadata or (
        extra_scale_lookup is not None and extra_scale_lookup(k) is not None
    )):
        scale_keys.remove(base + ".scale")
    # 3-D fused MoE experts (E, M, N): dequantize each expert with its scale slice.
    if W.ndim == 3:
        n_experts = W.shape[0]
        if scale_inv.numel() == 1:
            expert_scales = [scale_inv] * n_experts
        elif scale_inv.shape[0] == n_experts:
            expert_scales = [scale_inv[e] for e in range(n_experts)]
        else:
            raise RuntimeError(
                f"Unsloth: FP8 fused-expert weight '{weight_key}' shape {tuple(W.shape)} has "
                f"no per-expert scale aligned to its leading dim (scale {tuple(scale_inv.shape)})."
            )
        W_real = torch.stack(
            [_fp8_dequant_blockwise(W[e], expert_scales[e], block_size = weight_block_size)
             for e in range(n_experts)],
            dim = 0,
        )
        return W_real, scale_keys
    if W.ndim != 2:
        raise RuntimeError(
            f"Unsloth: FP8 weight '{weight_key}' is {W.ndim}-D; only 2-D dense and 3-D "
            "fused-expert FP8 weights are supported on a 16bit merge."
        )
    rows, cols = W.shape
    _scale_ok = (
        scale_inv.numel() == 1
        or (scale_inv.ndim == 1 and scale_inv.shape[0] in (rows, cols))
        or (scale_inv.ndim == 2 and rows % scale_inv.shape[0] == 0 and cols % scale_inv.shape[1] == 0)
        # The ceil grid must match the stored scale grid, else a wrong block size would silently dequantize.
        or (scale_inv.ndim == 2 and weight_block_size is not None and len(weight_block_size) == 2
            and scale_inv.shape[0] == -(-rows // weight_block_size[0])
            and scale_inv.shape[1] == -(-cols // weight_block_size[1]))
    )
    if not _scale_ok:
        raise RuntimeError(
            f"Unsloth: FP8 weight '{weight_key}' shape {tuple(W.shape)} is not tiled by "
            f"its scale {tuple(scale_inv.shape)}; cannot dequantize safely."
        )
    W_real = _fp8_dequant_blockwise(W, scale_inv, block_size = weight_block_size)
    return W_real, scale_keys

def _build_cross_shard_fp8_index(save_directory, current_filename, header_cache = None, shard_files = None, sources = None):
    """{key: (filename, dtype)} of the other shards; pass `shard_files`, else a stale shard could supply a scale."""
    index = {}
    if shard_files is not None:
        siblings = [f for f in shard_files if f != current_filename]
    else:
        try:
            siblings = [f for f in os.listdir(save_directory)
                        if f.endswith(".safetensors") and f != current_filename]
        except OSError:
            return index
    for fn in siblings:
        path = (sources or {}).get(fn) or os.path.join(save_directory, fn)
        stamp = entries = None
        if header_cache is not None:
            try:
                st = os.stat(path)
                stamp = (st.st_ino, st.st_size, st.st_mtime_ns)
            except OSError:
                stamp = None
            cached = header_cache.get(fn)
            if stamp is not None and cached is not None and cached[0] == stamp:
                entries = cached[1]
        if entries is None:
            try:
                with open(path, "rb") as fp:
                    length = int.from_bytes(fp.read(8), "little")
                    hdr = json.loads(fp.read(length))
            except Exception:
                continue
            entries = [(k, meta.get("dtype")) for k, meta in hdr.items()
                       if k != "__metadata__" and isinstance(meta, dict)]
            if stamp is not None:
                header_cache[fn] = (stamp, entries)
        for k, dtype in entries:
            index.setdefault(k, (fn, dtype))
    return index
pass

def _fp8_scale_key_weight_bases(scale_key):
    """Candidate weight keys that a companion scale belongs to."""
    for suffix in (".weight_global_scale", ".weight_scale_2", ".input_global_scale", ".weight_zero_point") + _INT8_OWN_SUFFIXES:
        if scale_key.endswith(suffix):
            return (scale_key[: -len(suffix)] + ".weight",)
    for suffix in _FP8_SCALE_SUFFIXES:
        if scale_key.endswith(suffix):
            base = scale_key[: -len(suffix)]
            return (base + ".weight", base)  # .weight_* -> <base>.weight ; fused -> <base>
    return ()
pass

def _refuse_codes_the_merge_keeps(headers, model_name, fp8 = False, packed = False, gptq = False, mxfp4 = False):
    """The merged config names no format, so codes or scales left in the file would be read as the weights."""
    entries = {k: v for header in headers for k, v in header.items() if k != "__metadata__"}
    dtype_of = lambda k: (entries.get(k) or {}).get("dtype")  # noqa: E731
    has_key = entries.__contains__
    decoded, first = set(), None
    for key, entry in entries.items():
        dtype, leaf = entry["dtype"], key.rpartition(".")[-1]
        if dtype in ("F64", "F32", "F16", "BF16", "BOOL", "C64"): continue
        if leaf == "weight_packed": known = packed or (fp8 and dtype == "U8")
        elif leaf == "qweight": known = gptq
        elif dtype in _FP8_HEADER_DTYPES: known = fp8
        elif leaf == "weight":
            known = fp8 and (
                _is_int8_weight(key, dtype_of, has_key) or _fp4_packed_scale_key(key, dtype_of, has_key) is not None
                or _modelopt_nvfp4_scale_keys(key, dtype_of, has_key) is not None
            )
        elif ".experts" in key and len(entry["shape"]) > 2 and not _fp8_scale_key_weight_bases(key): known = mxfp4
        else: continue
        if known: decoded.add(key.removesuffix("_packed"))
        elif not (dtype in _FP8_HEADER_DTYPES and _fp8_scale_key_weight_bases(key)): first = first or key
    decoded.update(m.group(1) + ".weight" for m in map(_FP8_TABLE_SHARD.match, [k.removesuffix(".weight") for k in decoded]) if m)
    if first is None:
        first = next((
            k for k in entries if k.endswith((".SCB", ".weight_scale", ".weight_zero_point"))
            and decoded.isdisjoint(_fp8_scale_key_weight_bases(k))
        ), None)
    if first is None: return
    raise RuntimeError(
        f"Unsloth: `{model_name}` stores `{first}` ({entries[first]['dtype']}) in a quantized format that cannot be merged "
        "to 16-bit yet: the merged model would hold its codes in place of the weights. Nothing was merged. Save the "
        "adapter with `model.save_pretrained(...)` instead."
    )
pass

class _Fp8KeySet(set):
    dot_scale_buffers = frozenset()


def _collect_fp8_weight_keys(save_directory, filenames, sources = None):
    """Call before the FP8 -> 16bit rewrite: the later scale cleanup anchors on these keys."""
    fp8_keys = set()
    dtypes = {}
    for filename in filenames:
        path = (sources or {}).get(filename) or os.path.join(save_directory, filename)
        if not os.path.exists(path):
            continue
        try:
            with open(path, "rb") as fp:
                length = int.from_bytes(fp.read(8), "little")
                header = json.loads(fp.read(length))
        except Exception:
            continue
        for key, meta in header.items():
            if key != "__metadata__" and isinstance(meta, dict):
                dtypes.setdefault(key, meta.get("dtype"))
                if meta.get("dtype") in _FP8_HEADER_DTYPES:
                    fp8_keys.add(key)
        # NVFP4: the dequantized <base>.weight anchors <base>.weight_scale / _global_scale.
        fp8_keys.update(base + ".weight" for base in _nvfp4_bases(header))
    fp8_keys.update(k for k in dtypes if _fp4_packed_scale_key(k, dtypes.get, dtypes.__contains__) is not None)
    fp8_keys.update(k for k in dtypes if _modelopt_nvfp4_scale_keys(k, dtypes.get, dtypes.__contains__) is not None)
    fp8_keys.update(k for k in dtypes if _is_int8_weight(k, dtypes.get, dtypes.__contains__))
    fp8_keys = _Fp8KeySet(fp8_keys)
    fp8_keys.dot_scale_buffers = {
        k for k in dtypes
        if k.endswith(".scale") and not _dot_scale_is_companion(k[: -len(".scale")], dtypes.__contains__)
    }
    return fp8_keys
pass

def _fp8_shards_the_merge_can_decode(save_directory, filenames, sources, model):
    try:
        headers = {f: _read_shard_header(sources.get(f) or os.path.join(save_directory, f))[1] for f in filenames}
    except (OSError, ValueError):
        return set()
    entries = {k: (f, v) for f, header in headers.items() for k, v in header.items() if k != "__metadata__"}
    dtype_of = lambda k: entries[k][1].get("dtype") if k in entries else None  # noqa: E731
    apart, decoded = set(), {f: {} for f in headers}
    for key, (filename, entry) in entries.items():
        if key.endswith(".weight") and _FP8_TABLE_SHARD.match(key[: -len(".weight")]): return set()
        related = {w for base in _fp8_scale_key_weight_bases(key) for w in (base, base + "_packed")}
        related.add(_fp4_packed_scale_key(key, dtype_of, entries.__contains__))
        apart.update(f for k in related if k in entries for f in (filename, entries[k][0]) if entries[k][0] != filename)
        name, shape = key, list(entry["shape"])
        if key.endswith(_NVFP4_PACKED_SUFFIX): name, shape = key[: -len("_packed")], [*shape[:-1], 2 * shape[-1]]
        if len(shape) == 2:
            size = 2 * shape[0] * shape[1]
            decoded[filename][name] = {"dtype": "BF16", "shape": shape, "data_offsets": [0, size]}
    return set(headers) - apart - shards_left_to_the_second_pass(decoded, model)
pass

@_removes_unfinished_shards
def _drop_resolved_fp8_scales_after_rewrite(save_directory, filenames, prerewrite_fp8_keys):
    """Run after every shard is rewritten; matching `*_scale` names alone would delete unrelated buffers."""
    if not prerewrite_fp8_keys:
        return set()
    headers = {}
    for filename in filenames:
        path = os.path.join(save_directory, filename)
        if not os.path.exists(path):
            continue
        try:
            with open(path, "rb") as fp:
                length = int.from_bytes(fp.read(8), "little")
                header = json.loads(fp.read(length))
        except Exception:
            continue
        headers[filename] = header

    # A row-sharded table's shared `<table>.weight_scale` belongs to its `<table>.shard_<i>.weight` weights.
    sharded_tables = {m.group(1) for m in (_FP8_TABLE_SHARD.match(k[: -len(".weight")])
                      for k in prerewrite_fp8_keys if k.endswith(".weight")) if m is not None}
    dot_scale_buffers = getattr(prerewrite_fp8_keys, "dot_scale_buffers", frozenset())
    removed = set()
    for filename, header in headers.items():
        drop = set()
        for key in header:
            if key == "__metadata__" or key in dot_scale_buffers:
                continue
            if any(wk in prerewrite_fp8_keys for wk in _fp8_scale_key_weight_bases(key)) or (
                key.endswith(".weight_scale") and key[: -len(".weight_scale")] in sharded_tables
            ):
                drop.add(key)
        if not drop:
            continue
        path = os.path.join(save_directory, filename)
        with tempfile.NamedTemporaryFile(suffix = ".safetensors", dir = save_directory, delete = False) as tmp:
            tmp_path = tmp.name
        kept = {k: _stored_as(v) for k, v in header.items() if k != "__metadata__" and k not in drop}
        # In the order it has: a stack of experts is behind the other tensors.
        tensors = _ShardOnDisk(tmp_path, kept, {"format": "pt"}, in_order = True)
        with safe_open(path, framework = "pt", device = "cpu") as f:
            for key in kept:
                tensors[key] = f.get_tensor(key)
        tensors.save()
        os.replace(tmp_path, path)
        removed.update(drop)
    return removed
pass

@contextmanager
def _fp8_shard_decoder(save_directory, filename, lora_weights, output_dtype, model_class_name, tie_word_embeddings = False, weight_block_size = None, biases = None, vocab_modules = None, header_cache = None, shard_files = None, fp4_experts = False, drop_kv_scales = False, model = None, sources = None, result = None):
    # All Unsloth Zoo code licensed under LGPLv3
    # Dequantize FP8 to 16bit, merge LoRA, drop scales, atomically rewrite the shard.
    sources = {} if sources is None else sources
    result = [] if result is None else result
    if header_cache is not None:
        header_cache.pop(filename, None)  # pre-rewrites (compressed / float32) may have changed it
    filename_original = os.path.join(save_directory, filename)
    _assert_shard_is_inside(filename_original, save_directory)
    source = sources.get(filename) or filename_original
    count = 0
    safetensor_keys_seen = set()

    with safe_open(source, framework = "pt", device = "cpu") as file:
        safetensor_keys = list(file.keys())
        safetensor_keys_seen.update(safetensor_keys)
        bias_overrides = _get_bias_overrides(biases, safetensor_keys, model_class_name)
        vocab_overrides = _get_vocab_overrides(vocab_modules, safetensor_keys, model_class_name, bias_overrides)

        # Read-only: "r+b" alongside safe_open's handle can trigger a PermissionError on Windows.
        raw_pointer = open(source, "rb")
        try:
            length_of_header = int.from_bytes(raw_pointer.read(8), "little")
            header_metadata = json.loads(raw_pointer.read(length_of_header))
        finally:
            raw_pointer.close()

        # NVFP4 layers are named by their dequantized <base>.weight so LoRA keys match.
        nvfp4_bases = _nvfp4_bases(safetensor_keys)
        converted_lora_weights = _convert_lora_keys_to_safetensor_format(
            lora_weights,
            [k[: -len("_packed")] if k.endswith(_NVFP4_PACKED_SUFFIX) else k for k in safetensor_keys],
            model_class_name = model_class_name,
        )

        # Dense path has no MoE fusion; refuse a fused-expert LoRA rather than drop it.
        if any(isinstance(k, str) and (".experts" in k or ".moe" in k) for k in converted_lora_weights):
            raise RuntimeError(
                "Unsloth: FP8 dequant-on-merge does not yet support LoRA adapters on "
                "MoE experts. Please open an issue at "
                "https://github.com/unslothai/unsloth/issues."
            )

        # FP8 weight/scale pairs can be split across shards.
        cross_shard = _build_cross_shard_fp8_index(save_directory, filename, header_cache, shard_files, sources)

        def _load_cross_shard_scale(scale_key):
            entry = cross_shard.get(scale_key)
            if entry is None:
                return None
            with safe_open(sources.get(entry[0]) or os.path.join(save_directory, entry[0]), framework = "pt", device = "cpu") as f2:
                return f2.get_tensor(scale_key)

        # Derived from the FP8 weights, not by suffix, so unrelated `*_scale` tensors (logit_scale) are not lost.
        scale_keys_to_drop = set()
        # A companion whose NVFP4 weight is in another shard stays until the post-rewrite cleanup.
        nvfp4_companions = {b + s for b in nvfp4_bases for s in _NVFP4_COMPANION_SUFFIXES if b + s in header_metadata}
        # FP8-typed NVFP4 scales whose weight is in another shard, possibly already rewritten to <base>.weight.
        other_nvfp4_companions = {
            key for key in safetensor_keys
            if any(key.endswith(sfx) and key[: -len(sfx)] not in nvfp4_bases
                   and key[: -len(sfx)] + ".weight" not in header_metadata
                   and (key[: -len(sfx)] + _NVFP4_PACKED_SUFFIX in cross_shard or key[: -len(sfx)] + ".weight" in cross_shard)
                   for sfx in _NVFP4_COMPANION_SUFFIXES[:3])
            and (header_metadata.get(key, {}).get("dtype") in _FP8_HEADER_DTYPES or not key.endswith(".weight_scale"))
        }
        scale_keys_to_drop.update(nvfp4_companions)
        if drop_kv_scales:
            scale_keys_to_drop.update(k for k in safetensor_keys if _KV_CACHE_SCALE.search(k))
        def _dtype_anywhere(name):
            meta = header_metadata.get(name)
            if isinstance(meta, dict):
                return meta.get("dtype")
            entry = cross_shard.get(name)
            return entry[1] if entry is not None else None

        def _has_key_anywhere(name):
            return name in header_metadata or name in cross_shard

        def _is_dot_scale_buffer(base):
            if not _dot_scale_is_companion(base, _has_key_anywhere):
                return True
            # The weight's shard was already rewritten to 16bit, so this `.scale` is the module's own buffer.
            weight = base + ".weight"
            return (weight not in header_metadata and weight in cross_shard
                    and cross_shard[weight][1] not in _FP8_HEADER_DTYPES + _FP4_PACKED_HEADER_DTYPES)

        fp4_scale_of, nvfp4_scales_of = {}, {}
        int8_keys = {key for key in safetensor_keys if _is_int8_weight(key, _dtype_anywhere, _has_key_anywhere)}
        for key in int8_keys:
            scale_keys_to_drop.update(
                key[: -len(".weight")] + s for s in _INT8_COMPANION_SUFFIXES if key[: -len(".weight")] + s in header_metadata
            )
        for key in safetensor_keys:
            if key not in int8_keys and _fp4_expert_missing_scale(key, _dtype_anywhere, _has_key_anywhere, fp4_experts):
                raise RuntimeError(
                    f"Unsloth: fp4-packed expert weight '{key}' has no e8m0 scale in this export's shards; "
                    "cannot dequantize to 16bit. The merged model would be corrupted."
                )
            nvfp4_scales = _modelopt_nvfp4_scale_keys(key, _dtype_anywhere, _has_key_anywhere)
            if nvfp4_scales is not None:
                nvfp4_scales_of[key] = nvfp4_scales
                scale_keys_to_drop.update(k for k in (*nvfp4_scales, key[: -len(".weight")] + ".input_scale") if k in header_metadata)
                continue
            fp4_scale = _fp4_packed_scale_key(key, _dtype_anywhere, _has_key_anywhere)
            if fp4_scale is not None:
                fp4_scale_of[key] = fp4_scale
                if fp4_scale in header_metadata:
                    scale_keys_to_drop.add(fp4_scale)
        for key in safetensor_keys:
            if key in nvfp4_companions or key in other_nvfp4_companions:
                continue
            if header_metadata.get(key, {}).get("dtype") not in _FP8_HEADER_DTYPES:
                continue
            base = key[: -len(".weight")] if key.endswith(".weight") else key
            scale_keys_to_drop.update(
                base + s for s in _FP8_SCALE_SUFFIXES if base + s in header_metadata
                and (s != ".scale" or _dot_scale_is_companion(base, _has_key_anywhere))
            )
        # A scale whose FP8 weight is in another shard stays until the post-rewrite cleanup.

        def _lora_of(output_key):
            lora_key = output_key[:-len(".weight")] if output_key.endswith(".weight") else output_key
            lora_stats = converted_lora_weights.get(lora_key, None)
            if lora_stats is None and lora_key.endswith(".linear"):
                lora_stats = converted_lora_weights.get(lora_key[: -len(".linear")], None)
            # Tied embeddings: fold an lm_head LoRA onto embed_tokens.
            if lora_stats is None and tie_word_embeddings and lora_key.endswith("embed_tokens"):
                lm_head_key = lora_key[: -len("embed_tokens")] + "lm_head"
                lora_stats = converted_lora_weights.get(lm_head_key, None)
                if lora_stats is None and lm_head_key.startswith("model."):
                    lora_stats = converted_lora_weights.get(lm_head_key[len("model."):], None)
                if lora_stats is None and not lm_head_key.startswith("model."):
                    lora_stats = converted_lora_weights.get("model." + lm_head_key, None)
            return lora_key, lora_stats

        expected, stored = {}, {}
        for key in safetensor_keys:
            if key in scale_keys_to_drop: continue
            (dtype, shape), name = _stored_as(header_metadata[key]), key
            if key in other_nvfp4_companions or (key.endswith(".scale") and _is_dot_scale_buffer(key[: -len(".scale")])):
                expected[key], stored[key] = (dtype, shape), key
                continue
            if key.endswith(_NVFP4_PACKED_SUFFIX): name = key[: -len("_packed")]
            packed = name != key or key in fp4_scale_of or key in nvfp4_scales_of
            if packed: shape = (*shape[:-1], 2 * shape[-1])
            lora_key, lora_stats = _lora_of(name)
            shape = _merged_shape(shape, vocab_overrides.get(lora_key), lora_stats)
            if packed or key in int8_keys or header_metadata[key]["dtype"] in _FP8_HEADER_DTYPES or lora_stats is not None:
                dtype = output_dtype
            if name in bias_overrides:
                shape = tuple(bias_overrides[name].shape)
            expected[name], stored[name] = (dtype, shape), key
        with tempfile.NamedTemporaryFile(suffix=".safetensors", dir=save_directory, delete=False) as tmpfile:
            temp_filename_safetensors = tmpfile.name
        # The model loads stacked experts (Gemma 4), so per-expert tensors are written as stacks.
        tensors = _ShardOnDisk(
            temp_filename_safetensors, expected, {"format": "pt"},
            stack = None if model is None else lambda header: stacked_layout(header, model, cross_shard),
        )

        def _decode(name):
            key = stored[name]
            if key in other_nvfp4_companions or (key.endswith(".scale") and _is_dot_scale_buffer(key[: -len(".scale")])):
                # A module's own `.scale` buffer is kept as is, even when FP8-typed.
                return file.get_tensor(key), False
            if key.endswith(_NVFP4_PACKED_SUFFIX):
                base = key[: -len(_NVFP4_PACKED_SUFFIX)]
                def _companion(name):
                    return file.get_tensor(name) if name in header_metadata else _load_cross_shard_scale(name)
                scale = _companion(base + ".weight_scale")
                if scale is None:
                    raise RuntimeError(
                        f"Unsloth: NVFP4 weight '{key}' has no companion weight_scale; cannot "
                        "dequantize to 16bit. The merged model would be corrupted."
                    )
                return _nvfp4_dequantize(file.get_tensor(key), scale, _companion(base + ".weight_global_scale")), True
            if key in nvfp4_scales_of:
                scale, scale_2 = (file.get_tensor(k) if k in header_metadata else _load_cross_shard_scale(k) for k in nvfp4_scales_of[key])
                return _nvfp4_dequantize(file.get_tensor(key), scale, torch.ones(())) * scale_2.to(torch.float32).reshape(()), True
            if key in fp4_scale_of:
                scale_key = fp4_scale_of[key]
                scale = file.get_tensor(scale_key) if scale_key in header_metadata else _load_cross_shard_scale(scale_key)
                return _fp4_packed_dequantize(file.get_tensor(key), scale, key), True
            was_fp8 = key in int8_keys or header_metadata.get(key, {}).get("dtype") in _FP8_HEADER_DTYPES
            W, _scale_keys = _fp8_dequantize_weight(file, header_metadata, key, weight_block_size = weight_block_size, extra_scale_lookup = _load_cross_shard_scale, output_dtype = output_dtype)
            return W, was_fp8

        def _decode_for_merge(name):
            W, was_fp8 = _decode(name)
            return W.to(device = "cpu", dtype = output_dtype if was_fp8 else W.dtype).contiguous()

        yield _DecodedShard(tensors, _decode_for_merge)

        for output_key, key in stored.items():
            if output_key in tensors:
                continue
            W, was_fp8 = _decode(output_key)
            if key in other_nvfp4_companions or (key.endswith(".scale") and _is_dot_scale_buffer(key[: -len(".scale")])):
                tensors[key] = W
                continue
            merged = False

            lora_key, lora_stats = _lora_of(output_key)
            W = _apply_vocab_override(W, vocab_overrides, lora_key, lora_stats)
            if lora_stats is not None:
                if getattr(lora_stats, "lora_A", None) is None and getattr(lora_stats, "module", None) is not None:
                    saved_weight = _get_modules_to_save_weight(lora_stats.module)
                    if saved_weight is None:
                        saved_weight = getattr(lora_stats.module, "weight", None)
                    if saved_weight is not None:
                        W = saved_weight.to(W.device, dtype = torch.float32)
                        merged = True
                        count += 1
                elif getattr(lora_stats, "lora_A", None) is not None:
                    W = _store_merged(_merge_lora(W, lora_stats, output_key), output_dtype, output_key)
                    merged = True
                    count += 1

            # Untouched non-FP8 buffers (int64/bool/fp32, e.g. inv_freq) keep their dtype.
            write_dtype = output_dtype if (was_fp8 or merged) else W.dtype
            W = bias_overrides.get(output_key, W)
            W = to_ram(W) if W.dtype == write_dtype else W.to(device = "cpu", dtype = write_dtype)
            tensors[output_key] = W
            large = W.numel() * W.element_size() >= _EMPTY_CACHE_BYTES_THRESHOLD
            del W
            if large: device_empty_cache()

        tensors.save()
        for k in list(safetensor_keys):
            if k in scale_keys_to_drop:
                safetensor_keys_seen.discard(k)
        # The LoRA count keys on <base>.weight, which replaced <base>.weight_packed.
        for base in nvfp4_bases:
            safetensor_keys_seen.discard(base + _NVFP4_PACKED_SUFFIX)
            safetensor_keys_seen.add(base + ".weight")

    if os.name == 'nt':
        gc.collect()
        time.sleep(0.1)

    if header_cache is not None:
        header_cache.pop(filename, None)
    try:
        os.replace(temp_filename_safetensors, filename_original)
    except OSError as e:
        print(f"Error renaming temporary file: {e}. Attempting copy and replace.")
        shutil.copy2(temp_filename_safetensors, filename_original)
        try: os.remove(temp_filename_safetensors)
        except: pass

    sources.pop(filename, None)  # the other shards find this one in the export from now on
    result.extend((count, safetensor_keys_seen))

@_removes_unfinished_shards
def _merge_and_overwrite_lora_fp8(*args, **kwargs):
    result = []
    with _fp8_shard_decoder(*args, result = result, **kwargs): pass
    return tuple(result)
pass

from huggingface_hub import (
    split_state_dict_into_shards_factory,
    get_torch_storage_size,
    get_torch_storage_id,
)
from torch.utils._python_dispatch import is_traceable_wrapper_subclass

def get_torch_storage_size_new(x, element_size):
    if isinstance(x, LoraStats):
        mod = x.module
        saved_w = _get_modules_to_save_weight(mod)
        if saved_w is None and (_is_packed_gguf_linear(mod) or _is_packed_nvfp4_linear(mod)):
            return int(mod.in_features) * int(mod.out_features) * element_size
        if saved_w is None and hasattr(mod, "qweight"):
            # gptqmodel's `weight` is a stand-in that only knows its shape; AutoGPTQ says infeatures / outfeatures.
            sides = [getattr(mod, f"{side}_features", None) or getattr(mod, f"{side}features") for side in ("in", "out")]
            return int(sides[0]) * int(sides[1]) * element_size
        if saved_w is None and hasattr(mod, "weight"):
            saved_w = mod.weight
        if saved_w is not None and hasattr(saved_w, "shape"):
            # Block Swap evicts a host-held layer's weights to empty tensors.
            if saved_w.numel() == 0 and hasattr(mod, "in_features") and hasattr(mod, "out_features"):
                return mod.in_features * mod.out_features * element_size
            return int(np.prod(saved_w.shape)) * element_size
        # MoE LoRA wrappers may have no .base_layer.
        if mod is None and x.lora_A is not None and x.lora_B is not None:
            shape = (x.lora_B.shape[0], x.lora_A.shape[1])
            return int(np.prod(shape)) * element_size
        shape = (mod.in_features, mod.out_features)
        return int(np.prod(shape)) * element_size
    else:
        return get_torch_storage_size(x)
pass


def _tied_tensor_key(x):
    # Tied names share one tensor; Block Swap arena views are distinct, so no storage-id key.
    if not isinstance(x, torch.Tensor) or x.is_meta or is_traceable_wrapper_subclass(x):
        return None
    try:
        ptr = x.data_ptr()
    except Exception:
        return None
    return (str(x.device), ptr, x.dtype, tuple(x.shape), tuple(x.stride())) if ptr else None
pass


def _save_size_in_bytes(state_dict, element_size, safe_serialization = True):
    # For safetensors, transformers clones disjoint views, drops ties: count each view once.
    seen, total = set(), 0
    for x in state_dict.values():
        size = get_torch_storage_size_new(x, element_size)
        if safe_serialization:
            key = _tied_tensor_key(x)
            if key is not None: size = min(size, x.nbytes)
        else:
            key = get_torch_storage_id_new(x)
        if key is not None:
            if key in seen: continue
            seen.add(key)
        total += size
    return total
pass


def get_torch_storage_id_new(x):
    if isinstance(x, LoraStats):
        return None
    else:
        return get_torch_storage_id(x)
pass


def _prepare_shard_merge(*, model, **kwargs):
    # The base shards supply frozen weights: only trained biases are read from this state dict.
    scope = nullcontext()
    configs = getattr(model, "peft_config", None)
    if isinstance(configs, dict) and configs and os.environ.get("UNSLOTH_DEFER_SWAPPED_MERGE", "1") != "0":
        from .block_swap import _adapter_save_keeps_no_frozen_weight, deferred_swapped_state_dict, offload_active
        if offload_active() and all(
            _adapter_save_keeps_no_frozen_weight(model, None, name)
            and not getattr(config, "lora_bias", False)
            and not getattr(config, "modules_to_save", None)
            and getattr(config, "trainable_token_indices", None) is None
            for name, config in configs.items()
        ) and not any(
            # A meta stand-in misprices a wrapper's inner storage or a local shard.
            is_traceable_wrapper_subclass(p) or hasattr(p, "_local_tensor") for p in model.parameters()
        ):
            scope = deferred_swapped_state_dict()
    with scope:
        return prepare_saving(model = model, **kwargs)


def _hub_shard_headers(repo_id, filenames, sizes, revision, token):
    from huggingface_hub import HfApi
    api, headers = HfApi(token = token), {}
    for filename in filenames:
        tensors = api.parse_safetensors_file_metadata(repo_id, filename, revision = revision).tensors
        headers[filename] = sizes[filename], {
            key: {"dtype": info.dtype, "shape": list(info.shape), "data_offsets": list(info.data_offsets)}
            for key, info in tensors.items()
        }
    return headers


def _hub_headers_before_download(repo_id, filenames, stand_ins, sizes, revision, token):
    """None when the Hub does not answer: the caller then reads the downloaded files."""
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import try_to_load_from_cache
    def header(filename):
        path = stand_ins.get(filename) or try_to_load_from_cache(
            repo_id, filename, cache_dir = _get_hf_cache_dir(), revision = revision)
        if isinstance(path, str): return _read_shard_header(path)[1]
        return _hub_shard_headers(repo_id, [filename], sizes, revision, token)[filename][1]
    try:
        with ThreadPoolExecutor(16) as pool: return list(pool.map(header, filenames))
    except Exception:
        return None


def _write_stand_in(directory, filename, size_and_header):
    size, header = size_and_header
    length = size - 8 - max(entry["data_offsets"][1] for entry in header.values())
    encoded = json.dumps(header, separators = (",", ":")).encode().ljust(length)
    if len(encoded) != length: raise ValueError(f"the header of {filename} does not fit")
    path = os.path.join(directory, filename)
    with open(path, "wb") as file:
        file.write(length.to_bytes(8, "little") + encoded)
        file.truncate(size)
    if getattr(os.stat(path), "st_blocks", size) * 512 > len(encoded) + (1 << 20):
        os.remove(path)
        raise OSError("this disk has no sparse files")
    return path


def _upload_room(base_model, paths, shard_size):
    """Most bytes an upload shard by shard holds at once, with 4 bytes a value: a 32-bit base keeps its dtype."""
    def table(getter):
        try: return getattr(base_model, getter)()
        except Exception: return None
    heads = [m for m in base_model.modules() if getattr(m, "modules_to_save", None) is not None]
    if heads:
        tables = [table("get_input_embeddings")]
        if not getattr(base_model.config, "tie_word_embeddings", False): tables.append(table("get_output_embeddings"))
        heads = [m for m in heads if not any(m is t for t in tables)]
    values = sum(p.numel() for m in heads for p in m.modules_to_save.parameters())
    # The files tell the old length: some configs (Gemma 3) leave `vocab_size` out.
    stored = [(key.split(".")[-2:-1], tuple(entry.get("shape", ()))) for path in paths for key, entry in _read_shard_header(path)[1].items()]
    resized = False
    for getter in ("get_input_embeddings", "get_per_layer_input_embeddings"):
        module = table(getter)
        shape = tuple(getattr(getattr(module, "weight", None), "shape", ()))
        names = [n.split(".")[-1:] for n, m in base_model.named_modules() if m is module]
        shapes = {s for name, s in stored if name in names} or {s for _, s in stored}
        if len(shape) != 2 or shape in shapes: continue
        resized, (rows, width) = True, shape
        old_rows = max((s[0] for s in shapes if len(s) == 2 and s[1] == width and s[0] < rows), default = 0)
        values += 2 * (rows - old_rows) * width # The output table grows as well.
    # A head that is new to the base waits in one shard; a tensor of another length is written beside its old shard.
    shards = 1 + bool(heads) + (resized or len(heads) > 1)
    return shard_size if shards == 1 else shards * shard_size + 4 * values + 64 * 1024 * 1024 # The rewrites keep that much free.
pass


def prepare_saving(
    model,
    save_directory,
    push_to_hub = False,
    max_shard_size = "5GB",
    private = True,
    token = None,
    output_dtype = None,
    merge_into_original = False,
    low_disk_space_usage = False,
    min_size_in_bytes = 100_000_000,
    use_temp_file = False,
    safe_serialization = True,
    merges_in_place = False,
    keeps_one_shard = None,
    decodes_shards = False,
    source_size = 0,
    created_folders = None,
    check_loras = None,
):
    # All Unsloth Zoo code licensed under LGPLv3
    from huggingface_hub.serialization._base import parse_size_to_int
    max_shard_size_in_bytes = max_shard_size
    if type(max_shard_size_in_bytes) is not int:
        max_shard_size_in_bytes = parse_size_to_int(max_shard_size)
    pass

    temp_file = None
    username, repo_id, hf_api = None, None, None

    if output_dtype is None: output_dtype = _get_dtype(dtype_from_config(model.config))
    # output_dtype is interpolated into generated source; raise, since -O strips asserts.
    if output_dtype not in (torch.float32, torch.float16, torch.float64, torch.bfloat16):
        raise ValueError(f"Unsloth: Unsupported output dtype `{output_dtype}`.")
    assert(type(torch.bfloat16) is torch.dtype)
    element_size = torch.tensor([], dtype = output_dtype).element_size()

    lora_weights, state_dict = create_lora_statistics(
        model,
        merge_into_original = merge_into_original,
        return_state_dict = True,
    )
    # Before the repository and the folder exist: a refusal leaves nothing behind.
    if check_loras is not None: check_loras(lora_weights, state_dict)

    if push_to_hub:
        if token is None: token = get_token()
        username, repo_id, hf_api = create_huggingface_repo(
            model = model,
            repo_id = save_directory,
            private = private,
            token = token,
        )
        if os.path.isdir(save_directory) or use_temp_file:
            temp_file = tempfile.TemporaryDirectory(ignore_cleanup_errors = True)
            save_directory = temp_file.name
            use_temp_file = True
        pass
    pass
    save_size = _save_size_in_bytes(state_dict, element_size, safe_serialization)
    if merges_in_place:
        # The shards are already there: at most one is rewritten beside itself at a time.
        save_size = min(save_size, min_size_in_bytes)

    def too_small(free):
        # A packed shard grows up to 4x in 16-bit beside its own file: ask for real sizes when it may not fit.
        if decodes_shards and element_size == 2 and free < max(save_size, source_size + 4 * min_size_in_bytes):
            room = keeps_one_shard()
            # `free` leaves out 5% of the disk: no reason to refuse what the check below lets through.
            if room: return free < (int(room * 0.95) if free >= save_size else room)
        # A base not on this disk yet is downloaded whole, and can exceed save_size.
        if free >= max(save_size, source_size): return False
        # An upload that removes each shard before it writes the next needs room for one, or a few: see _upload_room.
        if keeps_one_shard is not None and not decodes_shards and element_size <= 2 and free >= min_size_in_bytes:
            room = keeps_one_shard()
            if room and free >= room: return False
        return free < save_size

    # A push deletes its folder at the end, so it only takes one that it made itself.
    makes_folder = push_to_hub and temp_file is None
    if makes_folder or not os.path.exists(save_directory):
        try:
            os.makedirs(save_directory, exist_ok = not makes_folder)
            if makes_folder and created_folders is not None: created_folders.append(os.path.abspath(save_directory))
        except Exception as error:
            if not (makes_folder and isinstance(error, FileExistsError)):
                raise RuntimeError(f"Unsloth: Error creating directory {save_directory} with error = {str(error)}")
            temp_file = tempfile.TemporaryDirectory(ignore_cleanup_errors = True)
            save_directory = temp_file.name
            use_temp_file = True
    pass

    total, used, free = shutil.disk_usage(save_directory)
    free = int(free*0.95)

    def raise_upload_works():
        raise RuntimeError(
            "Unsloth: Failed saving locally - no disk space left. "\
            "Uploading can work luckily! Use .push_to_hub instead."
        )
    pass

    if too_small(free):
        if use_temp_file:
            if merge_into_original:
                if free > min_size_in_bytes:
                    low_disk_space_usage = True
                else: raise_upload_works()
            elif free > 100_000_000:
                if push_to_hub:
                    low_disk_space_usage = True
                    max_shard_size_in_bytes = free
                else: raise_upload_works()
            else:
                raise RuntimeError("Failed saving - no disk space left!")
        pass

        try_temp_file = tempfile.TemporaryDirectory(ignore_cleanup_errors = True)
        try_save_directory = try_temp_file.name

        total, used, free = shutil.disk_usage(try_save_directory)
        free = int(free*0.95)
        if not push_to_hub and free > save_size: raise_upload_works()
        elif push_to_hub and too_small(free):
            raise RuntimeError("Unsloth: Failed uploading - no disk space left.")
        elif push_to_hub:
            print(
                f"Unsloth: Saving to {save_directory} will fail, but using a temp folder works! "\
                "Switching to a temp folder then uploading!"
            )
            temp_file = try_temp_file
            save_directory = try_save_directory
            use_temp_file = True
        else:
            raise RuntimeError("Failed saving - no disk space left!")
        pass
    pass

    return (
        username, repo_id, hf_api, token,
        output_dtype, element_size,
        lora_weights, state_dict, save_size, free,
        temp_file, save_directory, use_temp_file,
        low_disk_space_usage, max_shard_size_in_bytes,
    )
pass


def _remove_quantization_config(config_path: Path, stacked_mxfp4 = False):
    assert config_path.exists(), "Given config does not exist"
    with open(config_path, "r", encoding = "utf-8") as f:
        config = json.load(f)
    # VLMs nest quantization_config; a leftover load_in_4bit breaks reload.
    def _strip_quantization_config(obj):
        removed = False
        if isinstance(obj, dict):
            # BitNet online mode ternarizes bf16 weights at runtime, so its config must stay (unsloth#2390).
            qc = obj.get("quantization_config")
            bitnet_online = isinstance(qc, dict) and qc.get("quant_method") == "bitnet" \
                and qc.get("linear_class") == "autobitlinear" and qc.get("quantization_mode") == "online"
            if "quantization_config" in obj and not bitnet_online:
                del obj["quantization_config"]
                removed = True
            if stacked_mxfp4 and obj.pop("unsloth_experts_format", None) is not None:
                removed = True
            for value in obj.values():
                if _strip_quantization_config(value):
                    removed = True
        elif isinstance(obj, list):
            for value in obj:
                if _strip_quantization_config(value):
                    removed = True
        return removed
    if not _strip_quantization_config(config):
        return
    with open(config_path, "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 4)
    pass
pass

_TRANSFORMERS_4_ROPE_TYPES = ("default", "linear", "dynamic", "yarn", "longrope", "llama3")
# Saved by transformers 5 as `num_local_experts` only.
_TRANSFORMERS_4_NUM_EXPERTS = (
    "qwen3_moe", "qwen3_vl_moe_text", "qwen3_omni_moe_text", "qwen3_omni_moe_talker_text",
)


def _transformers_4_rope_keys(model_type, rope):
    if not isinstance(rope, dict): return {}
    new, local = {}, rope.get("sliding_attention")
    local_theta = local.get("rope_theta") if isinstance(local, dict) else None
    if model_type.startswith("modernbert"):
        full = rope.get("full_attention")
        return {"global_rope_theta": full.get("rope_theta") if isinstance(full, dict) else None,
                "local_rope_theta": local_theta}
    if model_type.startswith(("gemma3", "olmo3")):
        # transformers 4 never scales the sliding attention RoPE.
        if model_type.startswith("gemma3"): new["rope_local_base_freq"] = local_theta
        rope = rope.get("full_attention", rope)
    if not isinstance(rope, dict) or "rope_theta" not in rope: return new
    rope_type = rope.get("rope_type") or rope.get("type") or "default"
    if rope_type not in _TRANSFORMERS_4_ROPE_TYPES: return new
    theta, partial = rope["rope_theta"], rope.get("partial_rotary_factor")
    new.update(rope_theta = theta, partial_rotary_factor = partial)
    if model_type.startswith("gpt_neox"): new.update(rotary_emb_base = theta, rotary_pct = partial)
    scaling = {k: v for k, v in rope.items() if k not in ("rope_theta", "partial_rotary_factor")}
    if model_type == "phi3":
        # Its transformers 4 config accepts longrope with exactly these keys.
        if rope_type == "longrope":
            new["rope_scaling"] = {
                "type": rope_type, "short_factor": rope.get("short_factor"), "long_factor": rope.get("long_factor"),
            }
    elif rope_type != "default" or set(scaling) - {"rope_type", "type"}:
        new["rope_scaling"] = scaling
    return new


def add_transformers_4_config_keys(config_path):
    """transformers 4 ignores `rope_parameters` and silently runs with rope_theta = 10000 and no scaling."""
    config_path = Path(config_path)
    try:
        config = json.loads(config_path.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict): return False
    changed, holders = False, [config]
    while holders:
        holder = holders.pop()
        holders += [v for v in holder.values() if isinstance(v, dict) and "model_type" in v]
        model_type, rope = str(holder.get("model_type")), holder.get("rope_parameters")
        new = _transformers_4_rope_keys(model_type, rope)
        if model_type in _TRANSFORMERS_4_NUM_EXPERTS: new["num_experts"] = holder.get("num_local_experts")
        new = {k: v for k, v in new.items() if v is not None and k not in holder}
        if model_type == "olmo3" and "rope_theta" in new and "full_attention" not in rope:
            # Flat as 5.0 to 5.5 save it, 5.15 drops the YaRN and crashes on rope_scaling beside it.
            del holder["rope_parameters"]
        holder.update(new)
        changed = changed or bool(new)
    if changed:
        config_path.write_text(json.dumps(config, indent = 2, ensure_ascii = False) + "\n", encoding = "utf-8")
    return changed
pass


def _remove_transformers_version(config_path: Path):
    if not config_path.exists():
        return
    try:
        with open(config_path, "r", encoding = "utf-8") as f:
            config = json.load(f)
    except Exception:
        return
    if "transformers_version" not in config:
        return
    # transformers 4.57.2 crashes on this field; without it >= 4.57.3 asks for fix_mistral_regex (issue 4996).
    from packaging.version import Version as PackagingVersion
    try:
        if PackagingVersion(str(config["transformers_version"])) > PackagingVersion("4.57.2"):
            return
    except Exception:
        pass
    del config["transformers_version"]
    with open(config_path, "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 4)
    pass
pass

# transformers drops mtp.* on load; a stale MTP declaration breaks llama.cpp and vLLM.
MTP_CONFIG_KEY = "mtp_num_hidden_layers"

# Qwen3.5 writes `model.language_model.mtp.*`, older Qwen2-VL naming `language_model.model.mtp.*`.
_MTP_TENSOR_RE = re.compile(r"^(?:(?:model|language_model)\.)*mtp\.")


def is_mtp_tensor_name(name):
    return _MTP_TENSOR_RE.match(str(name)) is not None


def _checkpoint_tensor_names(folder):
    """None means unknown, not "no tensors": callers must then leave the config alone."""
    folder = Path(folder)
    if not folder.is_dir():
        return None

    for index_name, pattern in (
        ("model.safetensors.index.json", "model*.safetensors"),
        ("pytorch_model.bin.index.json", "pytorch_model*.bin"),
    ):
        parts = sorted(folder.glob(pattern))
        if not parts:
            continue
        index_path = folder / index_name
        # The index is canonical whenever it exists, matching llama.cpp.
        if index_path.is_file():
            try:
                with index_path.open("r", encoding = "utf-8") as f:
                    index = json.load(f)
                weight_map = index["weight_map"]
                if not isinstance(weight_map, dict):
                    return None
                return list(weight_map.keys())
            except Exception:
                return None
        if pattern.endswith(".bin"):
            return None
        names = []
        for part in parts:
            try:
                with safe_open(part, framework = "pt", device = "cpu") as f:
                    names.extend(f.keys())
            except Exception:
                return None
        return names
    return None


# DeepSeek-V3 and GLM store the MTP head as layers.N past num_hidden_layers.
_LAYER_INDEX_RE = re.compile(r"^(?:(?:model|language_model)\.)*layers\.(\d+)\.")


def _has_layers_past(tensor_names, num_hidden_layers):
    if not isinstance(num_hidden_layers, int) or isinstance(num_hidden_layers, bool):
        return False
    if num_hidden_layers <= 0:
        return False
    for name in tensor_names:
        match = _LAYER_INDEX_RE.match(str(name))
        if match is not None and int(match.group(1)) >= num_hidden_layers:
            return True
    return False


def _config_layer_count(config, container = None):
    """A multimodal config can declare the MTP key at the top but num_hidden_layers in text_config."""
    for value in (container, config):
        if isinstance(value, int) and not isinstance(value, bool):
            return value

    def _get(holder, key):
        if holder is None:
            return None
        if isinstance(holder, dict):
            return holder.get(key)
        return getattr(holder, key, None)

    def _nested(holder):
        return _get(holder, "text_config")

    for holder in (container, config, _nested(config), _nested(container)):
        value = _get(holder, "num_hidden_layers")
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def mtp_head_is_present(tensor_names, config = None, container = None):
    """Without a layer count, a head stored as extra `layers.N` reads as absent."""
    tensor_names = list(tensor_names or ())
    if any(is_mtp_tensor_name(name) for name in tensor_names):
        return True
    return _has_layers_past(tensor_names, _config_layer_count(config, container))


def _mtp_config_containers(config):
    """Keep the nested shapes in sync with `_sync_gguf_nextn_layer_config` in mlx/utils.py."""
    if not isinstance(config, dict):
        return []
    thinker = config.get("thinker_config")
    candidates = [
        config,
        config.get("text_config"),
        config.get("language_config"),
        thinker.get("text_config") if isinstance(thinker, dict) else None,
    ]
    containers = []
    for candidate in candidates:
        if not isinstance(candidate, dict) or MTP_CONFIG_KEY not in candidate:
            continue
        # Identity, not equality: equal-but-distinct dicts both need rewriting.
        if any(candidate is seen for seen in containers):
            continue
        containers.append(candidate)
    return containers


def _config_is_writable(config_path) -> bool:
    """os.access(W_OK) is True for root even on 0444, so the mode is checked too."""
    if not os.access(config_path, os.W_OK):
        return False
    try:
        mode = stat.S_IMODE(os.stat(config_path).st_mode)
    except OSError:
        return True
    return bool(mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def reconcile_mtp_config(save_directory, tensor_names = None):
    """Never raises; pass `tensor_names` when there is no local folder to inspect (push_to_hub)."""
    try:
        config_path = os.path.join(str(save_directory), "config.json")
        if not os.path.isfile(config_path):
            return "no-config"
        with open(config_path, "r", encoding = "utf-8") as f:
            config = json.load(f)
        containers = _mtp_config_containers(config)
        if not containers:
            return "not-declared"

        if tensor_names is None:
            tensor_names = _checkpoint_tensor_names(save_directory)
        if tensor_names is None:
            return "unknown"
        tensor_names = list(tensor_names)
        # Same rule as `unsloth/save.py`'s dict-level stripper.
        if any(
            mtp_head_is_present(tensor_names, config, container)
            for container in containers
        ):
            return "agrees"

        for container in containers:
            container.pop(MTP_CONFIG_KEY, None)
        # Staged, then os.replace: a failed dump must not leave a truncated config.
        directory = os.path.dirname(config_path) or "."
        if not _config_is_writable(config_path):
            # os.replace only needs a writable directory, so it would replace a read-only config.json.
            raise PermissionError(f"{config_path} is not writable")
        handle, staged_path = tempfile.mkstemp(
            prefix = os.path.basename(config_path) + ".",
            suffix = ".tmp",
            dir = directory,
        )
        try:
            # mkstemp creates the file at 0600, so restore the original config mode.
            try:
                os.chmod(staged_path, stat.S_IMODE(os.stat(config_path).st_mode))
            except OSError:
                pass
            with os.fdopen(handle, "w", encoding = "utf-8") as f:
                json.dump(config, f, indent = 2, ensure_ascii = False)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(staged_path, config_path)
        except BaseException:
            try:
                os.unlink(staged_path)
            except OSError:
                pass
            raise
        logger.warning_once(
            f"Unsloth: `{os.path.basename(config_path)}` declared "
            f"`{MTP_CONFIG_KEY}` but the exported weights carry no `mtp.*` "
            f"tensors, so the declaration was removed. This model is exported "
            f"without its multi-token prediction head: transformers does not "
            f"load that head, so a merge or re-save cannot preserve it. The "
            f"export is otherwise complete and serves normally without "
            f"speculative decoding."
        )
        return "stripped"
    except Exception as error:
        logger.warning_once(
            f"Unsloth: Could not reconcile `{MTP_CONFIG_KEY}` in "
            f"{save_directory}: {error}"
        )
        return "unknown"
pass


def fix_tokenizer_config_json(tokenizer, saved_folder):
    tokenizer_config_path = os.path.join(saved_folder, "tokenizer_config.json")
    if os.path.exists(tokenizer_config_path) and tokenizer is not None:
        old_chat_template = getattr(tokenizer, "chat_template", None)
        if old_chat_template is not None:
            try:
                with open(tokenizer_config_path, "r", encoding="utf-8") as f:
                    f = json.load(f)
                if "chat_template" not in f or f["chat_template"] is None:
                    f["chat_template"] = tokenizer.chat_template
                with open(tokenizer_config_path, "w", encoding="utf-8") as new_f:
                    json.dump(f, new_f, indent = 2, ensure_ascii = False)
            except:
                pass
        pass

        try:
            with open(tokenizer_config_path, "r", encoding="utf-8") as f:
                f = json.load(f)
            if "chat_template" in f and (f["chat_template"] == "" or f["chat_template"] is None):
                del f["chat_template"]
            with open(tokenizer_config_path, "w", encoding="utf-8") as new_f:
                json.dump(f, new_f, indent = 2, ensure_ascii = False)
        except:
            pass
    pass
    config_file_path = os.path.join(saved_folder, "config.json")
    if os.path.exists(config_file_path):
        try:
            with open(config_file_path, "r", encoding="utf-8") as f:
                data = f.read()
            data = data.replace('"dtype"', '"torch_dtype"')
            data = data.replace("'dtype'", "'torch_dtype'")
            with open(config_file_path, "w", encoding="utf-8") as f:
                f.write(data)
        except:
            pass
    return
pass

def is_hf_sharded_safetensors(filenames: list[str]) -> bool:
    pattern = re.compile(r'^(.+?)-(\d+)-of-(\d+)\.safetensors$')

    matches = [pattern.match(f) for f in filenames]
    if not all(matches):
        return False

    parsed = [(m.group(1), m.group(2), m.group(3)) for m in matches]

    # Shard and total padding is not compared: DeepSeek-OCR's differs.

    prefixes, _, totals = zip(*parsed)
    return len(set(prefixes)) == 1 and len(set(totals)) == 1

def _loaded_with_trust_remote_code(model):
    return _find_load_marker(model, "_unsloth_trust_remote_code") is True
pass


def _find_load_marker(model, attr):
    seen, queue = set(), [model]
    while queue and len(seen) < 8:
        node = queue.pop(0)
        if node is None or id(node) in seen: continue
        seen.add(id(node))
        value = getattr(node, attr, None)
        if value is not None and value is not False: return value
        queue.extend(getattr(node, a, None) for a in ("base_model", "model"))
    return None
pass


def _trusted_code_commit(model):
    # Stamped marker first: under text_only the nested config carries no _commit_hash.
    commit = _find_load_marker(model, "_unsloth_trust_remote_code_commit")
    if commit is None:
        commit = getattr(getattr(model, "config", None), "_commit_hash", None)
    return commit if isinstance(commit, str) and commit else None
pass


def _is_export_source_loaded_repo(model_name, model):
    loaded = getattr(getattr(model, "config", None), "_name_or_path", None)
    if not isinstance(loaded, str) or not isinstance(model_name, str): return False
    if os.path.isdir(model_name) or os.path.isdir(loaded):
        try: return os.path.samefile(model_name, loaded)
        except OSError: return False
    return model_name == loaded
pass


def _read_export_base_config(model_name, token, model, source_is_loaded_repo = False, commit = None):
    # Repo code re-runs only for the exact repo (and Hub commit) the load trusted.
    from transformers import AutoConfig
    try:
        pinned = {"revision": commit} if commit else {}
        return AutoConfig.from_pretrained(model_name, token = token, trust_remote_code = False, **pinned)
    except Exception:
        if not (source_is_loaded_repo and _loaded_with_trust_remote_code(model)): raise
        commit = None if os.path.isdir(model_name) else _trusted_code_commit(model)
        if commit is None and not os.path.isdir(model_name): raise
    # No code_revision: transformers must not pin cross-repo auto_map code to this repo's `revision`.
    return AutoConfig.from_pretrained(model_name, token = token, trust_remote_code = True, revision = commit)
pass


def _is_remote_code_config(config):
    module = getattr(type(config), "__module__", None)
    return isinstance(module, str) and module.startswith("transformers_modules")
pass


def _copy_remote_code_files(model_name, save_directory, token = None, revision = None):
    os.makedirs(save_directory, exist_ok = True)
    copied = []
    if os.path.isdir(model_name):
        for name in sorted(os.listdir(model_name)):
            src = os.path.join(model_name, name)
            if not name.endswith(".py") or not os.path.isfile(src): continue
            dst = os.path.join(save_directory, name)
            if os.path.exists(dst) and os.path.samefile(src, dst): continue
            shutil.copyfile(src, dst)
            copied.append(name)
        return copied
    from huggingface_hub import HfApi, hf_hub_download
    for name in sorted(HfApi().list_repo_files(model_name, token = token, revision = revision)):
        if not name.endswith(".py") or "/" in name: continue
        path = hf_hub_download(model_name, name, token = token, revision = revision)
        shutil.copyfile(path, os.path.join(save_directory, name))
        copied.append(name)
    return copied
pass


def _copy_export_remote_code(model_name, save_directory, token, model):
    if not _is_export_source_loaded_repo(model_name, model):
        warnings.warn(
            f"Unsloth: `{model_name}` is not the repo the model was loaded from, so its repo code was not "
            f"copied into the export. Copy the loaded repo's *.py files into `{save_directory}` before "
            f"loading it with trust_remote_code=True."
        )
        return []
    commit = None if os.path.isdir(model_name) else _trusted_code_commit(model)
    if not os.path.isdir(model_name) and commit is None:
        warnings.warn(
            f"Unsloth: `{model_name}` was loaded without a recorded commit, so its repo code was "
            f"not copied into the export. Copy the repo's *.py files at the revision you loaded "
            f"into `{save_directory}` before loading it with trust_remote_code=True."
        )
        return []
    copied = _copy_remote_code_files(model_name, save_directory, token = token, revision = commit)
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: copied repo code {copied} from `{model_name}` into the export.")
    return copied
pass


def _source_config_dict(model_name, token = None, commit = None):
    # `commit` pins a moved branch to the loaded revision.
    try:
        if os.path.isdir(str(model_name)):
            path = os.path.join(str(model_name), "config.json")
        else:
            from huggingface_hub import hf_hub_download
            repo_id, revision = _hub_repo_and_revision(model_name)
            path = hf_hub_download(repo_id = repo_id, filename = "config.json", token = token,
                                   revision = revision or commit)
        with open(path, "r", encoding = "utf-8") as f:
            config = json.load(f)
    except Exception:
        return None
    return config if isinstance(config, dict) else None
pass


def _source_config_model_type(model_name, token = None, commit = None):
    model_type = (_source_config_dict(model_name, token, commit) or {}).get("model_type")
    return model_type if isinstance(model_type, str) and model_type else None
pass


# Set by the export itself, so never taken from the checkpoint.
_EXPORT_MANAGED_CONFIG_KEYS = frozenset((
    "vocab_size", "unsloth_vocab_pad_ids", "unsloth_vocab_pad_suppressed_ids",
    "quantization_config", "transformers_version", "torch_dtype", "dtype",
))


def _overlay_export_managed_keys(target, written, carried = ()):
    # `carried`: fields the export set from the trained config, which win too.
    for key, value in written.items():
        if key in _EXPORT_MANAGED_CONFIG_KEYS or key in carried:
            target[key] = value
            # A checkpoint spelling RoPE the other way would otherwise reload with its stale copy.
            if key in carried and key in ("rope_parameters", "rope_scaling"):
                other = "rope_scaling" if key == "rope_parameters" else "rope_parameters"
                if other in target: target[other] = value
        elif isinstance(value, dict) and isinstance(target.get(key), dict):
            _overlay_export_managed_keys(target[key], value, carried)
        elif key in target and target[key] == value:
            # Keep the saved type: transformers 5.20 rejects Ling-3.0-tiny's own int `kda_lower_bound`.
            target[key] = value
    for key in [k for k in target if k in _EXPORT_MANAGED_CONFIG_KEYS and k not in written]:
        del target[key]
pass


def _restore_checkpoint_config_keys(config_path, source, config_class, carried = ()):
    """Restore a repo-code checkpoint's config keys, which llama.cpp and its own code read (#14916)."""
    config_path = Path(config_path)
    if not isinstance(source, dict) or "auto_map" not in source or not config_path.exists(): return False
    try:
        written = json.loads(config_path.read_text(encoding = "utf-8"))
    except Exception:
        return False
    aliases = getattr(config_class, "attribute_map", None) or {}
    # Only when the save lost a checkpoint key to an alias: other built-in exports stay as they were.
    if not any(alias in source and alias not in written for alias in aliases): return False
    # Write carried fields under the checkpoint's spelling, else the restore reverts them.
    for key in carried:
        real = aliases.get(key, key)
        if real == key or real not in written: continue
        spellings = [name for name in (key, real) if name in source] or [key]
        for name in spellings: source[name] = written[real]
    _overlay_export_managed_keys(source, written, carried)
    config_path.write_text(json.dumps(source, indent = 2), encoding = "utf-8")
    return True
pass


def _restore_source_model_type(config_path, model_type):
    # Repo-code configs write their class `model_type` (`DeepseekOCR`); vLLM needs the checkpoint's (#3911).
    if model_type is None or not config_path.exists(): return
    try:
        with open(config_path, "r", encoding = "utf-8") as f:
            config = json.load(f)
    except Exception:
        return
    if config.get("model_type") == model_type: return
    config["model_type"] = model_type
    with open(config_path, "w", encoding = "utf-8") as f:
        json.dump(config, f, indent = 4)
pass


def _text_configs(config):
    # get_text_config() also finds sections not named text_config (qwen2_5_omni, t5gemma).
    holders = []
    try: holders.append(config.get_text_config())
    except Exception: pass
    holders.append(getattr(config, "text_config", None))
    # InternVL / Nemotron-Nano-VL.
    holders.append(getattr(config, "llm_config", None))
    holders.append(getattr(config, "language_config", None))
    seen = []
    for holder in holders:
        if holder is not None and not any(holder is s for s in seen): seen.append(holder)
    return seen
pass


def _config_vocab_size(config):
    # Nested first: resize_token_embeddings updates only nested copies; top-level may be stale.
    for holder in _text_configs(config):
        if holder is config: continue
        vocab_size = getattr(holder, "vocab_size", None)
        if vocab_size is not None: return vocab_size
    pass
    return getattr(config, "vocab_size", None)
pass


def _per_layer_vocab_size(config):
    sizes = (getattr(holder, "vocab_size_per_layer_input", None) for holder in _text_configs(config))
    return next((size for size in sizes if size is not None), None)
pass


def _carry_over_vocab_pad_records(base_config, trained_config):
    # Runs on every merged export, so must not raise.
    sources = _text_configs(trained_config) + [trained_config]
    targets = _text_configs(base_config) or [base_config]
    for key in ("unsloth_vocab_pad_ids", "unsloth_vocab_pad_suppressed_ids"):
        ids = next((getattr(h, key) for h in sources if getattr(h, key, None) is not None), None)
        if ids is None:
            # Record dropped by training: the base's stale copy would make vLLM mask real tokens.
            for holder in targets + [base_config]:
                try:
                    if key in getattr(holder, "__dict__", {}): delattr(holder, key)
                except Exception: pass
            pass
            continue
        pass
        # The first holder is get_text_config(), which vllm_utils._padded_vocab_ids reads.
        try: setattr(targets[0], key, list(ids))
        except Exception: pass
pass


def _carry_over_vocab_size(base_config, trained_config):
    # The merge writes the trained, possibly resized embeddings, so the base `vocab_size` would fail the reload.
    trained_vocab_size = _config_vocab_size(trained_config)
    if trained_vocab_size is None: return
    holders = [h for h in _text_configs(base_config) if h is not base_config]
    base_vocab_size = getattr(base_config, "vocab_size", None)
    # A top level that differs from the text vocab is a different vocabulary (Ovis2 lm_head): leave it alone.
    if base_vocab_size is not None and all(
        getattr(holder, "vocab_size", base_vocab_size) == base_vocab_size for holder in holders
    ):
        holders.append(base_config)
    for holder in holders:
        if getattr(holder, "vocab_size", None) is None: continue
        try: holder.vocab_size = trained_vocab_size
        except Exception: pass  # read-only on some composite configs
    pass
    per_layer_rows = _per_layer_vocab_size(trained_config)
    for holder in _text_configs(base_config):
        if per_layer_rows is not None and getattr(holder, "vocab_size_per_layer_input", None) is not None:
            holder.vocab_size_per_layer_input = per_layer_rows
    pass
    # vLLM only biases recorded pad rows, so the records go with the resized vocab.
    _carry_over_vocab_pad_records(base_config, trained_config)
    if _config_vocab_size(base_config) != trained_vocab_size:
        warnings.warn(
            f"Unsloth: could not set vocab_size={trained_vocab_size} on the base config of "
            f"`{getattr(base_config, 'model_type', '?')}`; the exported config may not match "
            f"the embedding rows written."
        )
    pass
pass


def _rotary_ignored_rope_scaling(model, rope):
    """Whether the model's rotary trained without the config's RoPE scaling, so exporting it would change the model."""
    rope = rope if isinstance(rope, dict) else {}
    rope_type = rope.get("rope_type") or rope.get("type")
    for module in model.modules():
        name = type(module).__name__
        if name == "GemmaFixedRotaryEmbedding" and getattr(module, "scaling_factor", 1.0) == 1.0: return True
        # dynamic leaves the frequencies unchanged at build time, so only static schemes can be judged here.
        if name != "LlamaRotaryEmbedding" or rope_type not in ("linear", "yarn", "llama3"): continue
        inv_freq = getattr(module, "_unsloth_inv_freq_cpu", None)
        dim, base = getattr(module, "dim", None), getattr(module, "base", None)
        if not isinstance(inv_freq, torch.Tensor) or not dim or not base: continue
        # YaRN can leave every frequency unchanged and scale only cos / sin, which the fallback never does.
        if getattr(module, "attention_scaling", 1.0) != 1.0: continue
        try:
            unscaled = 1.0 / (base ** (torch.arange(0, dim, 2, dtype = torch.int64, device = "cpu").float() / dim))
            if inv_freq.shape == unscaled.shape and torch.equal(inv_freq.detach().float().cpu(), unscaled): return True
        except Exception:
            continue
    return False
pass


def _rope_config_holder(config):
    # Nested first: repo-code composites keep RoPE and window in llm_config / language_config.
    holders = _text_configs(config)
    nested = [holder for holder in holders if holder is not config]
    return nested[0] if nested else config
pass


def _carry_over_rope_scaling(base_config, trained_config, model):
    # The loader sets RoPE scaling and the widened window on the in-memory config only, not the base checkpoint's.
    from copy import deepcopy
    source, target = _rope_config_holder(trained_config), _rope_config_holder(base_config)
    # transformers 5 keeps RoPE in rope_parameters (rope_scaling aliases it); 4.x in rope_scaling.
    keys = ["rope_parameters" if getattr(target, "rope_parameters", None) is not None else "rope_scaling"]
    # The weights trained with the RoPE the rotary applied, which is not always what the config says.
    if _rotary_ignored_rope_scaling(model, getattr(source, keys[0], None)): keys = []
    carried = []
    for key in keys + ["max_position_embeddings"]:
        trained = getattr(source, key, None)
        if trained is None or trained == getattr(target, key, None): continue
        try:
            setattr(target, key, deepcopy(trained))
            carried.append(key)
        except Exception: pass  # read-only on some composite configs
    pass
    return carried
pass


def _has_directory_component(name):
    """Whether `name` puts its shard in a subdirectory, under EITHER separator rule.

    Judged the same way the predicate that admitted the name judges: native
    `os.path.dirname` sees no directory in `weights\\model.safetensors` on POSIX, which
    would leave the export with neither a root shard nor an index naming the one it has.
    """
    return bool(posixpath.dirname(name)) or bool(ntpath.dirname(name))


def _reject_unsafe_shard_index(index_path):
    """Raise if weight_map escapes the directory; export the returned bytes, as the file can be swapped later."""
    try:
        with open(index_path, "rb") as file:
            raw = file.read()
        # surrogateescape, not strict: transformers reads in the locale encoding and could follow an index skipped here.
        index_data = json.loads(raw.decode("utf-8", errors = "surrogateescape"))
    except Exception:
        return None
    if not isinstance(index_data, dict):
        # A stale non-dict index beside a model needing no index must still be ignored.
        return None
    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, dict):
        return raw
    unsafe = sorted({
        str(value) for value in weight_map.values()
        if not _shard_name_stays_inside(value)
    })
    if unsafe:
        raise RuntimeError(
            f"Unsloth: Refusing to export {index_path} because its weight_map names "
            f"{len(unsafe)} shard path(s) outside the model directory: "
            f"{', '.join(repr(name) for name in unsafe[:5])}."
        )
    return raw


def _resolves_inside(path, directory):
    """Whether `path` really lands under `directory`, links resolved."""
    resolved = os.path.realpath(path)
    root = os.path.realpath(directory)
    try:
        # Not a `root + os.sep` prefix test, which is wrong at a filesystem root ("//").
        return os.path.commonpath([resolved, root]) == root
    except ValueError:
        return False


def _materialize_shard_that_resolves_outside(file_path, save_directory):
    """Replace a shard linking out of `save_directory` with a copy, else the in-place merge corrupts HF cache blobs."""
    if not _resolves_inside(os.path.dirname(file_path) or os.curdir, save_directory):
        # Materialising is a write, so it must not land in a directory that is not ours.
        return
    if not os.path.islink(file_path):
        # An escape through a symlinked parent is refused later by _assert_shard_is_inside.
        return
    if _resolves_inside(file_path, save_directory):
        return
    target = os.path.realpath(file_path)
    if not os.path.isfile(target):
        return
    # Copy beside, then os.replace: unlinking first loses the link on failure; mkstemp adds 8 name chars.
    _staging_directory = os.path.dirname(file_path) or os.curdir
    try:
        _name_max = os.pathconf(_staging_directory, "PC_NAME_MAX")
    except (AttributeError, OSError, ValueError):
        _name_max = 255
    _marker = ".unsloth-materializing-"
    _budget = max(0, _name_max - len(_marker) - 8)
    _staging_fd, staging = tempfile.mkstemp(
        dir = _staging_directory,
        prefix = os.path.basename(file_path)[:_budget] + _marker,
    )
    try:
        with os.fdopen(_staging_fd, "wb") as _staging_file, open(target, "rb") as _source:
            shutil.copyfileobj(_source, _staging_file)
        shutil.copystat(target, staging)
        os.replace(staging, file_path)
    except BaseException:
        if os.path.exists(staging):
            try:
                os.remove(staging)
            except OSError:
                pass
        raise
    print(
        f"Unsloth: Copied {os.path.basename(file_path)} out of the link it pointed at, "
        f"so the merge does not write outside {save_directory}"
    )


def _previous_export_shards(filenames, save_directory, source_directory = None):
    """Output shards an earlier export left behind, which the fetch must replace, not reuse."""
    stale = []
    for filename in filenames:
        output_path = os.path.join(save_directory, filename)
        if not os.path.lexists(output_path) or os.path.isdir(output_path):
            continue
        if not _resolves_inside(os.path.dirname(output_path) or os.curdir, save_directory):
            continue
        if source_directory is not None:
            source_path = os.path.join(source_directory, filename)
            if not os.path.exists(source_path) or (
                os.path.exists(output_path) and os.path.samefile(output_path, source_path)
            ):
                continue
        stale.append(filename)
    return stale
pass


_REFRESH_DISK_MARGIN = 64 * 1024 * 1024

def _check_disk_for_new_merge(save_directory, filenames, source_bytes, downloads = False):
    """A fresh dense merge writes the selected checkpoint, even when training used fewer bytes."""
    if os.environ.get("UNSLOTH_DISK_PREFLIGHT", "1").strip().lower() in ("0", "false", "no", "off"):
        return
    # An in-place merge already owns the space. Refreshes have a separate growth check.
    if any(os.path.lexists(os.path.join(save_directory, name)) for name in filenames):
        return
    # prepare_saving reserves 5%. Only reject a definite shortfall against the actual free bytes.
    try:
        usage = shutil.disk_usage(save_directory)
        free = usage.free
        # Root may also write to the blocks a filesystem reserves for it.
        if getattr(os, "geteuid", lambda: 1)() == 0: free = max(free, usage.total - usage.used)
        # An interrupted Hub download may resume. Counting an unrelated partial file only skips a refusal.
        partial = sum(
            p.stat().st_size for p in Path(save_directory, ".cache", "huggingface").rglob("*.incomplete")
        ) if downloads else 0
    except OSError:
        return
    # A drive without usable numbers reports 0.
    if 0 < free < source_bytes - partial:
        raise RuntimeError(
            f"Unsloth: Not enough disk space for the 16-bit merge in {save_directory}. "
            f"The 16-bit model needs {source_bytes / 2**30:.1f} GiB, and {free / 2**30:.1f} GiB are free. "
            "Nothing was written. Save the LoRA adapter instead, or save to a larger disk. "
            "UNSLOTH_DISK_PREFLIGHT=0 skips this check."
        )
pass


def _check_disk_for_previous_export_refresh(save_directory, new_sizes):
    """Refuse a re-export the disk cannot finish: it needs the set's growth plus the largest shard."""
    if not new_sizes:
        return
    try:
        growth = 0
        for filename, new_size in new_sizes.items():
            output_path = os.path.join(save_directory, filename)
            old_size = os.lstat(output_path).st_size if os.path.lexists(output_path) else 0
            growth += new_size - old_size
        needed = max(growth, 0) + max(new_sizes.values()) + _REFRESH_DISK_MARGIN
        free = shutil.disk_usage(save_directory).free
    except OSError:
        return
    if free < needed:
        raise RuntimeError(
            f"Unsloth: Not enough disk space to replace the previous export in {save_directory}: "
            f"{needed / 1024**3:.2f} GB is needed and {free / 1024**3:.2f} GB is free. "
            "Nothing was changed. Free up disk space or remove the previous export, then re-run."
        )
pass


_PREVIOUS_EXPORT_PREFIX = ".unsloth-previous-"
_PREVIOUS_EXPORT_METADATA_MAX = 64 * 1024 * 1024


def _snapshot_previous_export_metadata(save_directory):
    """Returns {"files": {path: (bytes, mode) or link target}, "shards": set}, or None if unreadable (no rollback)."""
    # Absolute, as the rollback derives its paths from the absolute backup dir.
    save_directory = os.path.abspath(save_directory)
    files = {}
    try:
        for name in os.listdir(save_directory):
            path = os.path.join(save_directory, name)
            if name.endswith(".safetensors") or name.startswith(_PREVIOUS_EXPORT_PREFIX):
                continue
            if os.path.islink(path):
                files[path] = os.readlink(path)
                continue
            if not os.path.isfile(path):
                continue
            if os.path.getsize(path) > _PREVIOUS_EXPORT_METADATA_MAX:
                return None
            with open(path, "rb") as f:
                # Permission bits only: a restored file is ours, so a planted setuid/setgid bit would become ours.
                files[path] = (f.read(), os.stat(path).st_mode & 0o777)
        shards = set(_export_shard_entries(save_directory))
    except OSError:
        return None
    return {"files" : files, "shards" : shards}
pass


def _export_shard_entries(save_directory):
    # Shard files and links anywhere under the export; never inside linked or .unsloth-* dirs.
    for root, dirs, names in os.walk(save_directory):
        dirs[:] = [d for d in dirs if not d.startswith(".unsloth-")]
        for name in names:
            path = os.path.join(root, name)
            if name.endswith(".safetensors") and (os.path.islink(path) or os.path.isfile(path)):
                yield path
pass


def _keep_previous_export_shards(filenames, save_directory, new_sizes, metadata = {"files" : {}, "shards" : None}):
    """Hard-link all previous shards or none, so a failed refresh can restore them; a partial rollback is mixed."""
    if metadata is None:
        return {}
    try:
        if shutil.disk_usage(save_directory).free < sum(new_sizes.values()) + _REFRESH_DISK_MARGIN:
            return {}
        backup_dir = tempfile.mkdtemp(prefix = _PREVIOUS_EXPORT_PREFIX, dir = save_directory)
    except OSError:
        return {}
    kept = {"dir" : backup_dir, "shards" : {}, "metadata" : metadata}
    try:
        for i, filename in enumerate(filenames):
            file_path = os.path.join(save_directory, filename)
            if os.path.islink(file_path) or not os.path.isfile(file_path):
                raise OSError(f"{file_path} is not a regular file")
            backup_path = os.path.join(backup_dir, str(i))
            os.link(file_path, backup_path)
            kept["shards"][file_path] = backup_path
    except OSError:
        _drop_previous_export_shards(kept)
    return kept
pass


def _restore_previous_export_shards(kept):
    for file_path, backup_path in kept["shards"].items():
        if not os.path.lexists(backup_path):
            continue
        if os.path.lexists(file_path) and os.path.samefile(file_path, backup_path):
            continue
        os.replace(backup_path, file_path)
    backup_dir = kept["dir"]
    save_directory = os.path.dirname(os.path.abspath(backup_dir))
    metadata = kept["metadata"]["files"]
    previous_shards = kept["metadata"].get("shards")
    if previous_shards is not None:
        # Remove shards the refresh added beside the previous export.
        for path in list(_export_shard_entries(save_directory)):
            if path not in previous_shards:
                os.remove(path)
    for name in os.listdir(save_directory):
        path = os.path.join(save_directory, name)
        # Remove metadata the refresh added beside the previous export.
        if path not in metadata and not name.endswith(".safetensors") and \
                not name.startswith(_PREVIOUS_EXPORT_PREFIX) and \
                (os.path.islink(path) or os.path.isfile(path)):
            os.remove(path)
    for i, (path, payload) in enumerate(metadata.items()):
        # Renamed over the entry from the backup dir, so a link is replaced, never followed.
        if isinstance(payload, str):
            if os.path.islink(path) and os.readlink(path) == payload:
                continue
            staged = os.path.join(backup_dir, f"link-{i}")
            os.symlink(payload, staged)
        else:
            data, mode = payload
            fd, staged = tempfile.mkstemp(dir = backup_dir, prefix = "restore-")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.chmod(staged, mode)
        os.replace(staged, path)
    _drop_previous_export_shards(kept)
pass


def _drop_previous_export_shards(kept):
    if kept:
        shutil.rmtree(kept["dir"], ignore_errors = True)
    kept.clear()
pass


_SCALE_SUFFIXES = ("_scale", "_scale_inv", "_scale_2", "_scales", ".scale", "_global_scale", "_zero_point")


def _read_shard_header(file_path):
    with open(file_path, "rb") as f:
        length_of_header = int.from_bytes(f.read(8), "little")
        return length_of_header, json.loads(f.read(length_of_header))
pass


def _dequantized_shard_bytes(file_path, output_element_size, fp4_experts = False, int_pack_bits = None, dtype_of = None, has_key = None):
    """Header-only dequantized shard size, never undercounted; `dtype_of` / `has_key` must see every shard."""
    length_of_header, header_metadata = _read_shard_header(file_path)
    if dtype_of is None:
        dtype_of = lambda k: (header_metadata.get(k) or {}).get("dtype") if k != "__metadata__" else None  # noqa: E731
        has_key = header_metadata.__contains__
    total = 8 + length_of_header
    for key, value in header_metadata.items():
        if key == "__metadata__" or not isinstance(value, dict) or "data_offsets" not in value:
            continue
        stored = value["data_offsets"][1] - value["data_offsets"][0]
        numel = int(np.prod(value.get("shape") or [1]))
        dtype = value.get("dtype", "")
        if key.endswith(_SCALE_SUFFIXES):
            values = 0
        elif dtype in ("F8_E4M3", "F8_E5M2") or _is_int8_weight(key, dtype_of, has_key):
            values = numel
        elif dtype == "U8" and (key.endswith("_blocks") or key.endswith("weight_packed")):
            values = 2 * numel
        elif dtype in _FP4_PACKED_HEADER_DTYPES and (
            (fp4_experts and ".experts." in key and key.endswith("weight"))
            or _fp4_packed_scale_key(key, dtype_of, has_key) is not None
            or _modelopt_nvfp4_scale_keys(key, dtype_of, has_key) is not None
        ):
            values = 2 * numel
        elif int_pack_bits and dtype == "I32" and key.endswith(("weight_packed", ".qweight")):
            values = (32 // int_pack_bits) * numel
        elif output_element_size > 2 and dtype in ("BF16", "F16"):
            values = numel  # a float32 export widens these too
        else:
            values = 0
        total += max(stored, values * output_element_size)
    return total
pass


def _check_disk_for_dequantized_export(save_directory, filenames, output_dtype, fp4_experts = False, int_pack_bits = None, fp8_cleanup = False, sources = None):
    """Refuse a dequantizing merge the disk cannot finish, before any shard is rewritten."""
    element_size = torch.tensor([], dtype = output_dtype or torch.bfloat16).element_size()
    try:
        sources = sources or {}
        paths = {f: sources.get(f) or os.path.join(save_directory, f) for f in filenames}
        replaced = {f: os.path.join(save_directory, f) for f in filenames}
        replaced = {f: os.path.getsize(p) if os.path.isfile(p) else 0 for f, p in replaced.items()}
        headers = {f: _read_shard_header(p)[1] for f, p in paths.items() if os.path.isfile(p)}
        dtypes = {k: v.get("dtype") for h in headers.values() for k, v in h.items() if isinstance(v, dict)}
        growth, largest, one_pass = 0, 0, 0
        for filename in headers:
            new_size = _dequantized_shard_bytes(
                paths[filename], element_size, fp4_experts, int_pack_bits, dtypes.get, dtypes.__contains__,
            )
            one_pass = max(one_pass, growth + new_size)
            growth += max(new_size - replaced[filename], 0)
            largest = max(largest, new_size)
        free = shutil.disk_usage(save_directory).free
    except (OSError, ValueError, AttributeError):
        return
    rewrites_again = False
    if fp8_cleanup and len(headers) > 1:
        # Same matching as _drop_resolved_fp8_scales_after_rewrite, including a row-sharded table's shared scale.
        tables = {}
        for k in dtypes:
            m = _FP8_TABLE_SHARD.match(k[: -len(".weight")]) if k.endswith(".weight") else None
            if m is not None:
                tables.setdefault(m.group(1) + ".weight_scale", set()).add(k)
        for keys in headers.values():
            for key in keys:
                weights = {
                    w for name in _fp8_scale_key_weight_bases(key) for w in (name, name + "_packed") if w in dtypes
                } | tables.get(key, set())
                if weights - set(keys):
                    rewrites_again = True
    needed = max(one_pass, growth + largest if rewrites_again else 0) + _REFRESH_DISK_MARGIN
    if growth and free < needed:
        raise RuntimeError(
            f"Unsloth: Not enough disk space to dequantize the merged export in {save_directory}: "
            f"writing the {output_dtype or torch.bfloat16} weights needs {needed / 1024**3:.2f} GB "
            f"more and {free / 1024**3:.2f} GB is free. Nothing was "
            "dequantized or merged. Free up disk space or save to a larger volume, then re-run."
        )
pass


# temp_split_*: earlier versions left these pieces behind when a split on a T4 failed.
_EXPORT_WEIGHT_SHARD = re.compile(
    r"model-\d{5}-of-\d{5}\.safetensors|pytorch_model-\d{5}-of-\d{5}\.bin|temp_split_[0-9a-f]{8}_\d{3}\.safetensors"
)
_EXPORT_WEIGHT_FILES = (
    "model.safetensors", "model.safetensors.index.json",
    "pytorch_model.bin", "pytorch_model.bin.index.json",
)


def _export_weight_stamps(save_directory):
    if not os.path.isdir(save_directory): return {}
    stats = {
        f: os.lstat(os.path.join(save_directory, f)) for f in os.listdir(save_directory)
        if f in _EXPORT_WEIGHT_FILES or _EXPORT_WEIGHT_SHARD.fullmatch(f)
    }
    return {f: (s.st_ino, s.st_size, s.st_mtime_ns) for f, s in stats.items()}
pass


def _remove_previous_export_weights(save_directory, filenames):
    """transformers loads a stale `model.safetensors` before a new sharded index."""
    keep = set(filenames)
    if len(keep) > 1 or is_hf_sharded_safetensors(list(keep)) or any(_has_directory_component(f) for f in keep):
        keep.add("model.safetensors.index.json")
    removed = []
    for name in sorted(os.listdir(save_directory)):
        if name in keep or not (name in _EXPORT_WEIGHT_FILES or _EXPORT_WEIGHT_SHARD.fullmatch(name)):
            continue
        path = os.path.join(save_directory, name)
        # Links are unlinked, never followed.
        if not os.path.islink(path) and not os.path.isfile(path):
            continue
        try:
            os.remove(path)
            removed.append(name)
        except OSError as error:
            print(f"Unsloth: Warning: could not remove {path} from an earlier export: {error}")
    if removed:
        print(
            f"Unsloth: Removed {len(removed)} weight file(s) an earlier export left in "
            f"{save_directory}: {', '.join(removed)}"
        )
    return removed
pass


_REMOTE_STALE_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin", "hf_quant_config.json")


def _names_in(paths):
    names = set()
    for path in paths:
        with safe_open(path, framework = "pt", device = "cpu") as f:
            names.update(f.keys())
    return names


def _refuse_unreadable_names(names, model, where):
    random, unread = names_transformers_cannot_read(names, model)
    if random:
        raise RuntimeError(
            f"Unsloth: do not use the merged model in `{where}`. Transformers would load {len(random)} of its "
            f"weights as random numbers, for example {random[0]}, because the files name them differently, for example "
            f"{unread[0]}. Save the LoRA adapter with `save_pretrained` instead, it is not affected. Please report this at "
            "https://github.com/unslothai/unsloth/issues."
        )


# Transformers 5.4.0 to 5.5.4 saved Qwen3.5 / 3.6 with nested names under language_model; no other reader takes them, so the merge renames them back.
_NESTED_QWEN3_5_NAME = re.compile(r"^model\.(?:language_model\.)+(?=visual\.|language_model\.)")


def _usual_qwen3_5_name(name):
    return _NESTED_QWEN3_5_NAME.sub("model.", name)


def _has_nested_qwen3_5_names(paths, model):
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if model_type not in ("qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"):
        return False
    return any(_usual_qwen3_5_name(name) != name for name in _names_in(paths))


def _write_usual_qwen3_5_names(save_directory, filenames, model):
    paths = [os.path.join(save_directory, filename) for filename in filenames]
    if not _has_nested_qwen3_5_names(paths, model):
        return False
    headers, names = {}, set()
    for path in paths:
        length_of_header, header = _read_shard_header(path)
        names.update(header)
        header = {_usual_qwen3_5_name(name): value for name, value in header.items()}
        header = json.dumps(header, ensure_ascii = False, separators = (",", ":")).encode("utf-8").ljust(length_of_header)
        if len(header) != length_of_header:
            raise RuntimeError(f"Unsloth: the header of `{path}` grew while its tensors were renamed.")
        headers[path] = header
    if len({_usual_qwen3_5_name(name) for name in names}) != len(names):
        return False  # it has both names of a tensor, and Transformers reads the usual one
    for path in paths:
        _assert_shard_is_inside(path, save_directory)
        _ensure_shard_writable(path)
    # The index goes first: only a nested name left in a file makes the next run finish an interrupted one.
    index_path = os.path.join(save_directory, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding = "utf-8") as f:
            index = json.load(f)
        index["weight_map"] = {_usual_qwen3_5_name(name): file for name, file in index["weight_map"].items()}
        _export_index_atomically(index_path, index_path, json.dumps(index, indent = 4).encode("utf-8"))
    for path, header in headers.items():
        with open(path, "r+b") as f:
            f.seek(8)
            f.write(header)
    return True


def _remove_previous_remote_weights(hf_api, repo_id, filenames):
    """Uploads only add files, and a leftover adapter or hf_quant_config.json changes how transformers loads the repo."""
    keep = set(filenames)
    if len(keep) > 1 or is_hf_sharded_safetensors(list(keep)) or any(_has_directory_component(f) for f in keep):
        keep.add("model.safetensors.index.json")
    try:
        remote = hf_api.list_repo_files(repo_id = repo_id, repo_type = "model")
    except Exception as error:
        print(f"Unsloth: Warning: could not list {repo_id} to remove an earlier upload's weights: {error}")
        return []
    stale = sorted(
        name for name in remote
        if name not in keep
        and (name in _EXPORT_WEIGHT_FILES or name in _REMOTE_STALE_FILES or _EXPORT_WEIGHT_SHARD.fullmatch(name))
    )
    if not stale:
        return []
    from huggingface_hub import CommitOperationDelete
    try:
        hf_api.create_commit(
            repo_id = repo_id, repo_type = "model",
            operations = [CommitOperationDelete(path_in_repo = name) for name in stale],
            commit_message = "Remove weights of an earlier upload (Trained with Unsloth)",
        )
    except Exception as error:
        print(
            f"Unsloth: Warning: {repo_id} still holds {', '.join(stale)} from an earlier upload, which "
            f"transformers may load instead of the new weights; delete them on the Hub. ({error})"
        )
        return []
    print(f"Unsloth: Removed {len(stale)} file(s) an earlier upload left in {repo_id}: {', '.join(stale)}")
    return stale
pass


def _resolve_hub_commit(repo_id, token, commit = None):
    # One commit for every file, so a mid-export push cannot mix shards; None means unpinned.
    from huggingface_hub import HfApi
    if commit is not None:
        from huggingface_hub.errors import RevisionNotFoundError
        try:
            return HfApi(token = token).model_info(repo_id, revision = commit).sha
        except RevisionNotFoundError:
            print(
                f"Unsloth: Warning: {repo_id} no longer has the revision {commit} this model was loaded from, "
                f"so the LoRA is merged into the latest weights."
            )
        except Exception:
            return commit
    try:
        return HfApi(token = token).model_info(repo_id).sha
    except Exception:
        return None
pass


def _loaded_hub_commit(model_name, model):
    """The commit the base was loaded from, when the merge reads the same repo: the LoRA fits those weights."""
    config = getattr(model, "config", None)
    # Transformers 4.57's Qwen2-VL configs answer attribute reads from text_config, which has no commit.
    commit = getattr(config, "__dict__", {}).get("_commit_hash") or getattr(config, "_commit_hash", None)
    if model_name != getattr(config, "_name_or_path", None) or getattr(model, "_unsloth_modelscope_snapshot", None): return None
    return commit if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit) else None
pass


def _offline_loaded_snapshot(model_name, model, hub_is_down = False, any_format = False):
    """Offline: the cached snapshot the base was loaded from. `main` may be absent or hold other weights."""
    from huggingface_hub import constants, try_to_load_from_cache
    commit = _loaded_hub_commit(model_name, model)
    if not _is_hub_repo_id(model_name): return None
    if not hub_is_down and (commit is None or not constants.HF_HUB_OFFLINE): return None
    folder = getattr(model, "_unsloth_hub_cache_dir", None)
    for cache_dir in dict.fromkeys((folder, None)):
        config_path = try_to_load_from_cache(model_name, "config.json", cache_dir = cache_dir, revision = commit)
        if isinstance(config_path, str) and _local_snapshot_is_complete(os.path.dirname(config_path)):
            snapshot = os.path.dirname(config_path)
            return snapshot if any_format or check_model_quantization_status(snapshot)[1] in (None, "fp8", "mxfp4") else None
    if hub_is_down: return None
    other = _offline_cached_snapshot(model_name)
    if other and os.path.basename(other) != commit and _local_snapshot_is_complete(other):
        raise RuntimeError(
            f"Unsloth: this model was loaded from {model_name} at revision {commit}, but the offline cache has "
            f"safetensors weights only for revision {os.path.basename(other)}. Nothing was written, because the LoRA "
            f"was not trained on those. Run `hf download {model_name} --revision {commit}` online, then save again."
        )
    return None
pass


def _safetensors_are_readable(folder):
    names = [f for f in os.listdir(folder) if f.endswith(".safetensors")] or _local_index_subfolder_shards(folder)
    try:
        for name in names:
            with safe_open(os.path.join(folder, name), framework = "pt", device = "cpu"): pass
    except Exception:
        return False
    return True
pass


def _cached_base_while_hub_is_down(model_name, model, save_method, error):
    if not _is_hub_outage(error): raise error
    uses_loaded_weights = save_method in _MERGES_FROM_LOADED_WEIGHTS
    loaded_name = getattr(model.config, "_name_or_path", None)
    snapshot = _offline_loaded_snapshot(model_name, model, hub_is_down = True)
    if snapshot is None and uses_loaded_weights and loaded_name:
        model_name = loaded_name
        snapshot = _offline_loaded_snapshot(model_name, model, hub_is_down = True, any_format = True)
    if snapshot is None or not _safetensors_are_readable(snapshot): raise error
    revision = os.path.basename(snapshot)
    if uses_loaded_weights:
        what = f"the LoRA is merged into the loaded weights, with the cached files of {model_name} (revision {revision}) as reference"
    elif _loaded_hub_commit(model_name, model) == revision:
        what = f"the LoRA is merged into the cached copy of the revision the model was loaded from: {model_name} (revision {revision})"
    else:
        loaded = "an unknown revision of it" if loaded_name == model_name else loaded_name
        what = (
            f"the LoRA is merged into the cached `main` of {model_name} (revision {revision}), which can be older than the "
            f"one on the Hub. The model was loaded from {loaded}"
        )
    print(f"Unsloth: Warning: the Hugging Face Hub cannot be reached, so {what}.")
    return snapshot
pass


def _merge_base_source(model_name, model, token, save_method):
    try:
        return determine_base_model_source(model_name, token, save_method)
    except HubUnreachableError as error:
        return determine_base_model_source(
            _cached_base_while_hub_is_down(model_name, model, save_method, error), token, save_method,
        )
pass


def _download_shard_over_previous_export(repo_id, filename, save_directory, cache_dir, token, revision = None):
    # Download beside the output, then rename over the old shard: a failed download keeps it.
    file_path = os.path.join(save_directory, filename)
    staging_dir = tempfile.mkdtemp(dir = save_directory, prefix = ".unsloth-fetch-")
    try:
        hf_hub_download(
            repo_id = repo_id,
            filename = filename,
            repo_type = "model",
            local_dir = staging_dir,
            cache_dir = cache_dir,
            token = token,
            revision = revision,
        )
        keep_mode(os.path.join(staging_dir, filename), file_path, add = stat.S_IWUSR)  # a re-export keeps weights the user restricted restricted
        os.replace(os.path.join(staging_dir, filename), file_path)
    finally:
        shutil.rmtree(staging_dir, ignore_errors = True)
pass


def _ensure_shard_writable(file_path):
    """A hard-linked shard gets a private copy first so the in-place write never mutates the cache blob."""
    st = os.stat(file_path)
    # Permission bits only: never carry a setuid/setgid bit onto the private copy.
    mode = (st.st_mode & 0o777) | stat.S_IWUSR
    if st.st_nlink > 1:
        _fd, staging = tempfile.mkstemp(
            dir = os.path.dirname(file_path) or os.curdir, prefix = ".unsloth-private-",
        )
        try:
            with os.fdopen(_fd, "wb") as _staging_file, open(file_path, "rb") as _source:
                shutil.copyfileobj(_source, _staging_file)
            os.chmod(staging, mode)
            os.replace(staging, file_path)
        except BaseException:
            if os.path.exists(staging):
                try:
                    os.remove(staging)
                except OSError:
                    pass
            raise
    elif not st.st_mode & stat.S_IWUSR:
        os.chmod(file_path, mode)
pass


def _assert_shard_is_inside(file_path, save_directory):
    """Every write sink calls this; the parent is checked too because os.replace does not follow a leaf link."""
    if _resolves_inside(os.path.dirname(file_path) or os.curdir, save_directory) and \
            _resolves_inside(file_path, save_directory):
        return
    raise RuntimeError(
        f"Unsloth: Refusing to write {file_path} because it, or the directory holding "
        f"it, resolves outside the output directory {os.path.realpath(save_directory)} "
        f"(the path resolves to {os.path.realpath(file_path)}, its directory to "
        f"{os.path.realpath(os.path.dirname(file_path) or os.curdir)}). A shard, or one "
        f"of its parent directories, is a link out of the directory being exported to."
    )


def _export_index_atomically(source_path, destination, payload, mode_from = None):
    """os.replace swaps the entry; open(destination, "wb") would follow a symlink and truncate its target."""
    _fd, _staging = tempfile.mkstemp(
        dir = os.path.dirname(destination) or os.curdir, prefix = ".unsloth-index-",
    )
    try:
        with os.fdopen(_fd, "wb") as _index_file:
            _index_file.write(payload)
        if source_path is not None:
            shutil.copystat(source_path, _staging)
        else:
            # mkstemp gives 0o600; copy a written file's mode (os.umask has no safe getter).
            _mode = 0o644
            if mode_from is not None:
                try:
                    _mode = os.stat(mode_from).st_mode & 0o666
                except OSError:
                    pass
            os.chmod(_staging, _mode)
        os.replace(_staging, destination)
    except BaseException:
        if os.path.exists(_staging):
            try:
                os.remove(_staging)
            except OSError:
                pass
        raise
pass


def _find_quantization_config(config):
    if not isinstance(config, dict):
        return None
    quant = config.get("quantization_config")
    if isinstance(quant, dict):
        return quant
    for value in config.values():
        found = _find_quantization_config(value)
        if found is not None:
            return found
    return None
pass


def _compressed_tensors_quantization_config(model_name, token = None, commit = None):
    config = None
    try:
        if os.path.isdir(str(model_name)):
            path = os.path.join(str(model_name), "config.json")
        else:
            from huggingface_hub import hf_hub_download
            repo_id, revision = _hub_repo_and_revision(model_name)
            path = hf_hub_download(repo_id = repo_id, filename = "config.json", token = token,
                                   revision = revision or commit)
        with open(path, "r", encoding = "utf-8") as f:
            config = json.load(f)
    except Exception:
        return None
    quant = _find_quantization_config(config)
    if quant is None:
        return None
    # Legacy llm-compressor checkpoints nest the real config one level down.
    inner = quant.get("quantization_config")
    if isinstance(inner, dict) and "config_groups" in inner:
        quant = dict(inner, quant_method = quant.get("quant_method"))
    if str(quant.get("quant_method", "")).lower().replace("_", "-") not in ("compressed-tensors", "sparseml"):
        return None
    return quant
pass


def _compressed_packed_format(model_name, token = None, commit = None):
    quant = _compressed_tensors_quantization_config(model_name, token, commit)
    if quant is None:
        return None
    top = quant.get("format")
    groups = [g for g in (quant.get("config_groups") or {}).values() if isinstance(g, dict)]
    formats = {str(g.get("format") or top) for g in groups} or {str(top)}
    if not any(f.endswith("pack-quantized") for f in formats):
        return None
    return "mxfp4-pack-quantized" if formats == {"mxfp4-pack-quantized"} else ",".join(sorted(formats))
pass


def _inspect_compressed_nvfp4(model_name, token = None, commit = None):
    """(why the merge cannot decode this NVFP4 checkpoint or None, weight args of its INT4 / INT8 groups)."""
    quant = _compressed_tensors_quantization_config(model_name, token, commit) or {}
    sparsity = quant.get("sparsity_config")
    if isinstance(sparsity, dict) and str(sparsity.get("format") or "dense") != "dense":
        return f"it is also sparsity-compressed ({sparsity.get('format')})", []
    top = str(quant.get("format") or "")
    found, int_schemes = False, []
    for name, group in (quant.get("config_groups") or {}).items():
        weights = group.get("weights") if isinstance(group, dict) else None
        if not isinstance(weights, dict):
            return f"group `{name}` has no weight quantization", []
        if group.get("output_activations"):
            return f"group `{name}` also quantizes output activations", []
        layout = (str(weights.get("type") or "").lower(), weights.get("num_bits"))
        # A group without its own format in a mixed checkpoint is recognised by its weights.
        fmt = str(group.get("format") or ("" if top == "mixed-precision" else top))
        if fmt == "pack-quantized" and not group.get("input_activations") and _int_pack_decodes(weights):
            int_schemes.append(dict(weights))
            continue
        # Group ordering stores permuted columns beside a weight_g_idx.
        in_place = str(weights.get("actorder") or "static").lower() in ("static", "weight")
        if not in_place or weights.get("symmetric", True) is False:
            return f"group `{name}` reorders its columns or uses zero points", []
        if fmt == "nvfp4-pack-quantized" and layout == ("float", 4) and weights.get("group_size") in (None, 16):
            found = True
        elif not (
            fmt in ("float-quantized", "naive-quantized", "mxfp8-quantized", "") and layout == ("float", 8)
        ):
            return f"group `{name}` is {fmt or 'unnamed'} {layout[0]} {layout[1]}-bit", []
    return None if found else "it has no nvfp4-pack-quantized group", int_schemes
pass


def _compressed_nvfp4_disk_view(save_directory, filenames, int_plan = None, sources = None):
    """A weight the NVFP4 rewrite cannot decode refuses here, before any shard changes."""
    int_plan = int_plan or dict(bases = {}, logical = {})
    sources = sources or {}
    keys, shapes = _compressed_int_disk_view(save_directory, filenames, int_plan, sources = sources)
    headers = {}
    for filename in filenames:
        headers.update(_read_shard_header(sources.get(filename) or os.path.join(save_directory, filename))[1])
    dtype_of = lambda k: (headers.get(k) or {}).get("dtype")  # noqa: E731
    shape_of = lambda k: tuple((headers.get(k) or {}).get("shape") or ())  # noqa: E731
    for base in _nvfp4_bases(headers) - set(int_plan["bases"]):
        packed, scale = base + _NVFP4_PACKED_SUFFIX, base + ".weight_scale"
        shape = shape_of(packed)
        if (
            len(shape) < 2
            or dtype_of(packed) != "U8"
            or dtype_of(scale) != "F8_E4M3"
            or shape_of(scale) != (*shape[:-1], shape[-1] * 2 // 16)
            or base + ".weight_global_scale" not in headers
            or base + ".weight_g_idx" in headers
        ):
            raise RuntimeError(
                f"Unsloth: `{packed}` {dtype_of(packed)} {shape} with scale {dtype_of(scale)} {shape_of(scale)} is not "
                "a complete NVFP4 weight, so the merged_16bit export cannot decode it. Nothing was merged."
            )
        for suffix in (_NVFP4_PACKED_SUFFIX, *_NVFP4_COMPANION_SUFFIXES):
            keys.discard(base + suffix)
        keys.add(base + ".weight")
        if len(shape) == 2:
            shapes[base] = (shape[0], shape[1] * 2)
    return keys, shapes
pass


_INT_PACKED_SUFFIXES = ("weight_packed", "weight_scale", "weight_shape", "weight_zero_point", "weight_g_idx")


def _int_pack_decodes(weights):
    return (
        str(weights.get("type") or "int") == "int"
        and weights.get("num_bits") in (4, 8)
        and str(weights.get("strategy") or "") in ("group", "channel")
        and not weights.get("block_structure")
    )
pass


def _compressed_int_pack_schemes(model_name, token = None, commit = None):
    quant = _compressed_tensors_quantization_config(model_name, token, commit) or {}
    refuse = lambda why: RuntimeError(  # noqa: E731
        f"Unsloth: `{model_name}` stores its weights compressed-tensors packed (pack-quantized) "
        f"and {why}, so a merged_16bit export of it is not supported. Nothing was written. Save "
        "the adapter with `model.save_pretrained(...)` instead."
    )
    sparsity = quant.get("sparsity_config")
    if isinstance(sparsity, dict) and str(sparsity.get("format") or "dense") != "dense":
        raise refuse(f"is also sparsity-compressed ({sparsity.get('format')})")
    if quant.get("kv_cache_scheme"):
        raise refuse("also quantizes its KV cache")
    schemes = []
    for name, group in (quant.get("config_groups") or {}).items():
        weights = group.get("weights") if isinstance(group, dict) else None
        if not isinstance(weights, dict):
            raise refuse(f"group `{name}` has no weight quantization")
        if group.get("input_activations") or group.get("output_activations"):
            raise refuse(f"group `{name}` also quantizes activations")
        strategy = str(weights.get("strategy") or "")
        if not _int_pack_decodes(weights):
            raise refuse(
                f"group `{name}` is {weights.get('type')} {weights.get('num_bits')}-bit {strategy} "
                "(only int 4 / 8-bit group or channel weights decode)"
            )
        schemes.append(dict(weights))
    if not schemes:
        raise refuse("has no config_groups")
    return schemes
pass


def _pick_int_scheme(base, schemes, packed_shape, scale_shape, logical_shape, has_zero_point):
    out_features, in_features = logical_shape
    found = {}
    for weights in schemes:
        bits, strategy = weights["num_bits"], weights["strategy"]
        groups = 1 if strategy == "channel" else -(-in_features // int(weights.get("group_size") or in_features))
        if (
            tuple(packed_shape) == (out_features, -(-in_features // (32 // bits)))
            and tuple(scale_shape) == (out_features, groups)
            and has_zero_point == (not weights.get("symmetric", True))
        ):
            found[(bits, strategy, bool(weights.get("symmetric", True)), weights.get("group_size"))] = weights
    if len(found) != 1:
        raise RuntimeError(
            f"Unsloth: `{base}.weight_packed` {tuple(packed_shape)} matches "
            f"{'none' if not found else 'more than one'} of the checkpoint's pack-quantized groups, "
            "so the merged_16bit export cannot decode it. Nothing was merged."
        )
    return next(iter(found.values()))
pass


def _read_tensors_by_shard(save_directory, locations, names):
    by_shard = {}
    for name in names:
        by_shard.setdefault(locations[name], []).append(name)
    tensors = {}
    for filename, keys in by_shard.items():
        with safe_open(os.path.join(save_directory, filename), framework = "pt", device = "cpu") as f:
            for key in keys:
                tensors[key] = f.get_tensor(key)
    return {name: tensors[name] for name in names}
pass


def _plan_compressed_int_rewrite(save_directory, filenames, schemes, nvfp4_beside = False):
    """All refusals happen here, before any shard is touched; `nvfp4_beside` leaves uint8 packs to the FP8 rewrite."""
    locations, shapes, stored_shapes = {}, {}, {}
    for filename in filenames:
        with safe_open(os.path.join(save_directory, filename), framework = "pt", device = "cpu") as f:
            for key in f.keys():
                if nvfp4_beside and key.endswith(_NVFP4_PACKED_SUFFIX) and f.get_slice(key).get_dtype() == "U8":
                    continue
                locations[key] = filename
                if key.endswith(("_packed", ".weight_scale", ".weight_zero_point")):
                    shapes[key] = tuple(f.get_slice(key).get_shape())
                elif key.endswith(".weight_shape"):
                    stored_shapes[key] = tuple(int(x) for x in f.get_tensor(key).tolist())

    bases, logical, elsewhere = {}, {}, []
    for key in sorted(k for k in locations if k.endswith("_packed")):
        base = key[: -len(".weight_packed")]
        if not key.endswith(".weight_packed") or len(shapes[key]) != 2 or base + ".weight_scale" not in locations:
            raise RuntimeError(
                f"Unsloth: `{key}` is not a 2D pack-quantized Linear weight with a `weight_scale`, so "
                "the merged_16bit export cannot decode it. Nothing was merged."
            )
        if base + ".weight_shape" in stored_shapes:
            shape = stored_shapes[base + ".weight_shape"]
        else:
            bits = {w["num_bits"] for w in schemes}
            if len(bits) != 1:
                raise RuntimeError(f"Unsloth: `{base}` has no `weight_shape`. Nothing was merged.")
            shape = (shapes[key][0], shapes[key][1] * (32 // bits.pop()))
        logical[base] = shape
        bases[base] = _pick_int_scheme(
            base, schemes, shapes[key], shapes[base + ".weight_scale"], shape,
            base + ".weight_zero_point" in locations,
        )
        for suffix in _INT_PACKED_SUFFIXES[1:]:
            companion = base + "." + suffix
            if companion in locations and locations[companion] != locations[key]:
                elsewhere.append(companion)
    elsewhere = _read_tensors_by_shard(save_directory, locations, elsewhere)
    return dict(bases = bases, logical = logical, elsewhere = elsewhere)
pass


def _compressed_int_disk_view(save_directory, filenames, plan, sources = None):
    keys, shapes = _disk_module_shapes(save_directory, filenames, sources = sources)
    for base, shape in plan["logical"].items():
        for suffix in plan.get("suffixes", _INT_PACKED_SUFFIXES):
            keys.discard(base + "." + suffix)
        keys.add(base + ".weight")
        shapes[base] = shape
    return keys, shapes
pass


def _decompress_int_packed(state, weights):
    """compressed-tensors' own decompressor, so the decoded weight is exactly what it loads."""
    from compressed_tensors.compressors import BaseCompressor
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

    # Only these reach the decode; `actorder = "group"` fails validation on newer releases.
    args = QuantizationArgs.model_validate(
        {k: weights[k] for k in ("num_bits", "type", "symmetric", "strategy", "group_size") if k in weights}
    )
    compressor = BaseCompressor.get_value_from_registry("pack-quantized")
    if hasattr(compressor, "decompress_weight"):  # compressed-tensors < 0.13
        return BaseCompressor.load_from_registry("pack-quantized").decompress_weight(
            compressed_data = state, quantization_args = args,
        )
    return compressor.decompress(state, QuantizationScheme(targets = ["Linear"], weights = args))["weight"]
pass


@_removes_unfinished_shards
def _rewrite_compressed_int_shard(save_directory, filename, plan, output_dtype = None):
    dtype = output_dtype or torch.bfloat16
    device = _active_merge_device()
    bases, elsewhere = plan["bases"], plan["elsewhere"]
    suffixes, decode = plan.get("suffixes", _INT_PACKED_SUFFIXES), plan.get("decode")

    def split(key):
        base, _, suffix = key.rpartition(".")
        return (base, suffix) if base in bases and suffix in suffixes else (None, None)

    path = os.path.join(save_directory, filename)
    with safe_open(path, framework = "pt", device = "cpu") as f:
        keys = list(f.keys())
    if not any(split(k)[0] is not None for k in keys):
        return
    header = _read_shard_header(path)[1]
    expected = {}
    for key in keys:
        base, suffix = split(key)
        if base is None: expected[key] = _stored_as(header[key])
        elif suffix == suffixes[0]: expected[base + ".weight"] = (dtype, tuple(plan["logical"][base]))
    with safe_open(path, framework = "pt", device = "cpu") as f:
        metadata = f.metadata() or {"format": "pt"}
        precreate_private_temp(path + ".unsloth_tmp", path)  # restricted weights stay private while written
        tensors = _ShardOnDisk(path + ".unsloth_tmp", expected, metadata)
        for key in keys:
            base, suffix = split(key)
            if base is None:
                tensors[key] = f.get_tensor(key)
                continue
            if suffix != suffixes[0]:
                continue
            state = {}
            for companion in suffixes:
                name = base + "." + companion
                if name in elsewhere:
                    state[companion] = elsewhere[name]
                elif name in keys:
                    state[companion] = f.get_tensor(name)
            if decode is not None:
                state = {k: v.to(device) for k, v in state.items()}
                tensors[base + ".weight"] = decode(state, bases[base], plan["logical"][base], dtype)
                continue
            state["weight_shape"] = torch.tensor(plan["logical"][base])
            if dtype is torch.float32:
                state["weight_scale"] = state["weight_scale"].to(dtype)  # the decode is rounded to the dtype of the scale
            state = {k: v.to(device) for k, v in state.items()}
            tensors[base + ".weight"] = _decompress_int_packed(state, bases[base]).to(dtype)
    tensors.save()
    keep_mode(path + ".unsloth_tmp", path, add = stat.S_IWUSR)
    os.replace(path + ".unsloth_tmp", path)
pass


_GPTQ_AWQ_SUFFIXES = ("qweight", "qzeros", "scales", "g_idx")
_AWQ_GEMM_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)


def _gptq_awq_layout(quant):
    text = lambda *names: next((str(getattr(quant.get(n), "value", quant.get(n))).lower() for n in names if quant.get(n) is not None), "")  # noqa: E731
    method, form = text("quant_method"), text("checkpoint_format", "format")
    if method == "awq":
        form = form or text("version")
        if form not in ("", "gemm") or text("backend") in ("llm-awq", "llmawq"):
            return None, f"its layout `{form or text('backend')}` is not the `gemm` one"
        if int(quant.get("bits", quant.get("w_bit")) or 4) != 4:
            return None, "only 4-bit AWQ is decoded"
        group_size = quant.get("group_size", quant.get("q_group_size"))
        return dict(method = "awq", group_size = int(128 if group_size is None else group_size)), None
    if form not in ("", "gptq", "gptq_v2") or quant.get("is_marlin_format"):
        return None, f"its layout `{form or 'marlin'}` is not the standard GPTQ one"
    if quant.get("rotation"):
        return None, f"its weights are rotated ({quant.get('rotation')})"
    return dict(method = "gptq", offset = 0 if form == "gptq_v2" else 1, sym = quant.get("sym") is not False), None
pass


def _plan_gptq_awq_rewrite(save_directory, filenames, layout):
    """All refusals happen here, before any shard is touched."""
    locations, shapes = {}, {}
    for filename in filenames:
        for key, value in _read_shard_header(os.path.join(save_directory, filename))[1].items():
            if key == "__metadata__":
                continue
            locations[key] = filename
            if key.endswith(tuple("." + s for s in _GPTQ_AWQ_SUFFIXES)):
                shapes[key] = tuple(value["shape"])
                if not key.endswith(".scales") and value["dtype"] != "I32":
                    raise RuntimeError(f"Unsloth: `{key}` is {value['dtype']}, not int32, so the merged export cannot decode it. Nothing was merged.")
    bases, logical, elsewhere = {}, {}, []
    for key in sorted(k for k in shapes if k.endswith(".qweight")):
        base = key[: -len(".qweight")]
        rows, columns = shapes[key] if len(shapes[key]) == 2 else (0, 0)
        zeros, scales = shapes.get(base + ".qzeros", ()), shapes.get(base + ".scales", ())
        found = None
        if len(zeros) == 2 and len(scales) == 2 and zeros[0] == scales[0]:
            if layout["method"] == "awq":
                group = layout["group_size"] if layout["group_size"] > 0 else rows
                if scales == (-(-rows // group), columns * 8) and zeros[1] == columns:
                    found = dict(layout, bits = 4, group_size = group), (scales[1], rows)
            else:
                width = shapes.get(base + ".g_idx", (0,))[0]
                # The shapes, not the config: `dynamic` gives single layers another width.
                bits = [b for b in (2, 4, 8) if (rows, zeros[1]) == (-(-width * b // 32), -(-columns * b // 32))]
                if len(bits) == 1 and scales[1] == columns:
                    found = dict(layout, bits = bits[0]), (columns, width)
        if found is None:
            raise RuntimeError(
                f"Unsloth: `{key}` {shapes[key]} with qzeros {zeros} and scales {scales} is no {layout['method'].upper()} "
                "layout the merged export can decode. Nothing was merged. Save the adapter with `model.save_pretrained(...)` instead."
            )
        bases[base], logical[base] = found
        elsewhere += [name for name in (base + "." + s for s in _GPTQ_AWQ_SUFFIXES[1:]) if name in locations and locations[name] != locations[key]]
    if not bases:
        raise RuntimeError("Unsloth: the checkpoint names GPTQ or AWQ but holds no `qweight` tensor. Nothing was merged.")
    elsewhere = _read_tensors_by_shard(save_directory, locations, elsewhere)
    return dict(bases = bases, logical = logical, elsewhere = elsewhere, suffixes = _GPTQ_AWQ_SUFFIXES, decode = _decode_gptq_awq)
pass


def _decode_gptq_awq(state, layout, shape, dtype, step = 1024):
    """scale * (code - zero point) in float32, exact for a 16-bit scale and rounded once; `step` inputs at a time limits peak memory."""
    out_features, in_features = shape
    bits, awq = layout["bits"], layout["method"] == "awq"
    qweight, scales = state["qweight"], state["scales"].float()
    shifts, mask = torch.arange(0, 32, bits, device = qweight.device, dtype = torch.int32), 2 ** bits - 1
    across = lambda x: ((x.unsqueeze(-1) >> shifts) & mask).flatten(1)[:, order]  # noqa: E731
    order = torch.arange(out_features, device = qweight.device)
    if awq:
        order = order // 8 * 8 + torch.tensor(_AWQ_GEMM_ORDER, device = qweight.device).repeat(out_features // 8)
        group = torch.arange(in_features, device = qweight.device) // layout["group_size"]
    else:
        group = state["g_idx"].long()
    zeros = across(state["qzeros"])
    # Symmetric files whose zero points are all the midpoint skip the v1 offset.
    if not awq and layout["offset"] and not (layout["sym"] and (zeros == 2 ** (bits - 1)).all()):
        zeros = (zeros + 1) & mask
    per_row = 1 if awq else 32 // bits
    weight = torch.empty(shape, dtype = dtype, device = qweight.device)
    for start in range(0, in_features, step):
        rows, index = qweight[start // per_row : (start + step) // per_row], group[start : start + step]
        codes = across(rows) if awq else ((rows.unsqueeze(1) >> shifts[None, :, None]) & mask).flatten(0, 1)[: len(index)]
        weight[:, start : start + step] = ((codes - zeros[index]).float() * scales[index]).t()
    return weight
pass


def _packed_expert_stacks(model):
    """Merged-in-memory adapters count too: the export rebuilds the weights from the checkpoint."""
    inner = find_lora_base_model(model)
    stacks = {}
    for name, module in inner.named_modules():
        if not getattr(type(module), "_unsloth_mxfp4_stacked_experts", False):
            continue
        path = name
        while path.endswith(".base_layer"):
            path = path[: -len(".base_layer")]
        loras, wrappers, holder, holder_name = [], [], inner.get_submodule(path), path
        while holder is not module:
            parameter = getattr(holder, "parameter_name", None)
            if parameter is not None and hasattr(holder, "lora_A"):
                wrappers.append(holder_name)
                adapters = list(getattr(holder, "active_adapters", None) or [])
                adapters += list(getattr(holder, "merged_adapters", None) or [])
                adapters = [a for a in dict.fromkeys(adapters) if a in holder.lora_A]
                if adapters:
                    loras.append((holder, parameter, adapters))
            holder, holder_name = holder.base_layer, holder_name + ".base_layer"
        stacks[path] = (module, loras, wrappers)
    return stacks
pass


def _expert_target(base_key, stacks):
    match = re.match(r"^(.*\.experts)\.(\d+)\.(w[123])$", base_key)
    if match is None:
        return None
    prefix = match.group(1)
    for path in stacks:
        if path == prefix or path.endswith("." + prefix) or prefix.endswith("." + path):
            return path, int(match.group(2)), match.group(3)
    return None
pass


def _stack_parameter(proj):
    return "down_proj" if proj == "w2" else "gate_up_proj"
pass


def _one_expert_lora_delta(holder, adapter, index):
    """Uses one expert's factor slice because the full delta is too big."""
    num = int(getattr(holder, "num_experts", 1) or 1)
    if num <= 1:
        return holder.get_delta_weight(adapter).detach().float()[index]
    weight_A = holder.lora_A[adapter].weight.detach()
    weight_B = holder.lora_B[adapter].weight.detach()
    # PEFT's layout: lora_A (experts, rank, in), lora_B (out, rank, experts).
    weight_A = weight_A.reshape(num, -1, weight_A.shape[-1])[index]
    grouped = False
    from unsloth_zoo.temporary_patches.moe_utils import _cast_delta_weight_like_param
    try:
        from unsloth_zoo.temporary_patches.moe_utils import (
            LORA_B_LAYOUT_GROUPED_BY_EXPERT, _legacy_lora_b_layout_requested, moe_lora_b_layout_for_wrapper,
        )
        grouped = _legacy_lora_b_layout_requested() and (
            moe_lora_b_layout_for_wrapper(holder, adapter) == LORA_B_LAYOUT_GROUPED_BY_EXPERT
        )
    except Exception:
        pass
    if grouped:
        weight_B = weight_B.reshape(weight_B.shape[0], num, -1)[:, index, :]
    else:
        weight_B = weight_B.reshape(weight_B.shape[0], -1, num)[:, :, index]
    if getattr(holder, "_did_swap_in_out_features", False):
        delta = torch.einsum("o r, r i -> o i", weight_B, weight_A)
    else:
        delta = torch.einsum("o r, r i -> i o", weight_B, weight_A)
    return _cast_delta_weight_like_param(delta * holder.scaling[adapter], holder.get_param()).float()
pass


def _expert_lora_delta(loras, parameter, index):
    total = None
    for holder, name, adapters in loras:
        if name != parameter:
            continue
        for adapter in adapters:
            delta = _one_expert_lora_delta(holder, adapter, index)
            total = delta if total is None else total + delta
    return total
pass


def _expert_slice(delta, stack, index, proj):
    if proj == "w2":
        return delta[index].t()
    inter = stack.intermediate_size
    return (delta[index, :, :inter] if proj == "w1" else delta[index, :, inter:]).t()
pass


@torch.inference_mode()
def _plan_compressed_mxfp4_rewrite(save_directory, filenames, model):
    """All refusals happen here, before any shard is touched; cross-shard scales are read up front."""
    stacks = _packed_expert_stacks(model)
    locations, shapes, dtypes, keys_of = {}, {}, {}, {}
    for filename in filenames:
        with safe_open(os.path.join(save_directory, filename), framework = "pt", device = "cpu") as f:
            keys_of[filename] = list(f.keys())
            for key in keys_of[filename]:
                locations[key] = filename
                if key.endswith((".weight_packed", ".weight_scale")):
                    view = f.get_slice(key)
                    shapes[key], dtypes[key] = tuple(view.get_shape()), view.get_dtype()
    packed_bases = {k[: -len(".weight_packed")] for k in locations if k.endswith(".weight_packed")}

    targets = {}
    for base in sorted(packed_bases):
        packed_shape, scale_key = shapes[base + ".weight_packed"], base + ".weight_scale"
        if (
            scale_key not in locations
            or dtypes[base + ".weight_packed"] != "U8" or dtypes[scale_key] != "U8"
            or len(packed_shape) != 2 or shapes[scale_key] != (packed_shape[0], packed_shape[1] // 16)
        ):
            raise RuntimeError(
                f"Unsloth: `{base}.weight_packed` is not an MXFP4 weight (uint8 [out, in / 2] with a "
                "uint8 [out, in / 32] scale), so the merged_16bit export cannot decode it. Nothing "
                "was merged."
            )
        target = _expert_target(base, stacks)
        if target is not None:
            targets[base] = target
    needed = {
        (path, index, proj)
        for path, (stack, loras, _) in stacks.items()
        for parameter in {name for _, name, _ in loras}
        for proj in (("w2",) if parameter == "down_proj" else ("w1", "w3"))
        for index in range(stack.num_experts)
    }
    unplaced = sorted({path for path, _, _ in needed - set(targets.values())})
    if unplaced:
        raise RuntimeError(
            f"Unsloth: the expert LoRA of {unplaced} has no matching `experts.<i>.w1 / w2 / w3` "
            "weights in the base checkpoint, so the merged export would drop it. Nothing was merged."
        )
    for base, (path, index, proj) in targets.items():
        stack = stacks[path][0]
        want = (stack.intermediate_size, stack.hidden_size)
        want = want[::-1] if proj == "w2" else want
        packed_shape = shapes[base + ".weight_packed"]
        if (path, index, proj) in needed and (packed_shape[0], packed_shape[1] * 2) != want:
            raise RuntimeError(
                f"Unsloth: the expert LoRA for `{base}` is {want} but the checkpoint weight is "
                f"{(packed_shape[0], packed_shape[1] * 2)}. Nothing was merged."
            )

    elsewhere = _read_tensors_by_shard(save_directory, locations, [
        base + ".weight_scale"
        for base in packed_bases
        if locations[base + ".weight_scale"] != locations[base + ".weight_packed"]
    ])
    return dict(
        stacks = stacks, keys_of = keys_of, shapes = shapes, packed_bases = packed_bases,
        targets = targets, elsewhere = elsewhere, deltas = {},
        wrappers = {wrapper for _, (_, _, paths) in stacks.items() for wrapper in paths},
    )
pass


def _compressed_mxfp4_disk_view(save_directory, filenames, plan):
    keys, shapes = _disk_module_shapes(save_directory, filenames)
    for base in plan["packed_bases"]:
        for suffix in (".weight_packed", ".weight_scale", ".weight_shape"):
            keys.discard(base + suffix)
        keys.add(base + ".weight")
        packed_shape = plan["shapes"][base + ".weight_packed"]
        shapes[base] = (packed_shape[0], packed_shape[1] * 2)
    return keys, shapes
pass


@_removes_unfinished_shards
def _rewrite_compressed_mxfp4_shard(save_directory, filename, plan, output_dtype = None):
    from .mxfp4_dequant import mxfp4_dequantize_torch

    dtype = output_dtype or torch.bfloat16
    device = _active_merge_device()
    stacks, targets, deltas = plan["stacks"], plan["targets"], plan["deltas"]
    packed_bases, elsewhere = plan["packed_bases"], plan["elsewhere"]

    def dropped(key):
        base, _, suffix = key.rpartition(".")
        return base in packed_bases and suffix in ("weight_scale", "weight_shape")

    path = os.path.join(save_directory, filename)
    # Read now, not at planning: a trained head may have been seeded into this shard since.
    with safe_open(path, framework = "pt", device = "cpu") as f:
        keys = list(f.keys())
    if not any(k.endswith(".weight_packed") or dropped(k) for k in keys):
        return
    header = _read_shard_header(path)[1]
    expected = {}
    for key in keys:
        kind, shape = _stored_as(header[key])
        if key.endswith(".weight_packed"): expected[key[: -len("_packed")]] = (dtype, (shape[0], 2 * shape[1]))
        elif not dropped(key): expected[key] = (kind, shape)
    with safe_open(path, framework = "pt", device = "cpu") as f:
        metadata = f.metadata() or {"format": "pt"}
        precreate_private_temp(path + ".unsloth_tmp", path)  # restricted weights stay private while written
        tensors = _ShardOnDisk(path + ".unsloth_tmp", expected, metadata)
        for key in keys:
            base, _, suffix = key.rpartition(".")
            if dropped(key):
                continue
            if suffix != "weight_packed":
                tensors[key] = f.get_tensor(key)
                continue
            packed = f.get_tensor(key)
            scale_key = base + ".weight_scale"
            scale = elsewhere[scale_key] if scale_key in elsewhere else f.get_tensor(scale_key)
            out_features = packed.shape[0]
            weight = mxfp4_dequantize_torch(
                packed.to(device).view(out_features, -1, 16), scale.to(device), dtype = torch.float32,
            ).reshape(out_features, -1)
            target = targets.get(base)
            if target is not None:
                stack_path, index, proj = target
                cache_key = (stack_path, _stack_parameter(proj), index)
                if cache_key not in deltas:
                    deltas.clear()
                    deltas[cache_key] = _expert_lora_delta(stacks[stack_path][1], cache_key[1], index)
                if deltas[cache_key] is not None:
                    base_rows = _sample_rows(weight)
                    weight = _with_base_rows(
                        weight + _expert_slice(deltas[cache_key][None], stacks[stack_path][0], 0, proj).to(weight.device),
                        base_rows,
                    )
                    weight = _store_merged(weight, dtype, base + ".weight")
            tensors[base + ".weight"] = weight.to(dtype)
            del weight
    tensors.save()
    keep_mode(path + ".unsloth_tmp", path, add = stat.S_IWUSR)
    os.replace(path + ".unsloth_tmp", path)
pass


def _dequantize_compressed_mxfp4_shards(save_directory, filenames, lora_weights, model, output_dtype = None):
    plan = _plan_compressed_mxfp4_rewrite(save_directory, filenames, model)
    for filename in filenames:
        _rewrite_compressed_mxfp4_shard(save_directory, filename, plan, output_dtype)
    for wrapper in plan["wrappers"]:
        lora_weights.pop(wrapper, None)
pass


# DeepSeek-V4.1 converted by Unsloth: one MXFP4 stack holds every expert of a layer.
_STACKED_MXFP4 = re.compile(r"^(.*\.experts\.(?:gate_up|down))_(blocks|scales)$")


def _merges_into_stacked_mxfp4(config, model):
    config = config or {}
    return any(
        (part or {}).get("unsloth_experts_format") == "mxfp4" for part in (config, config.get("text_config"))
    ) and any(name.rpartition(".")[2] == "experts" and hasattr(module, "lora_A") for name, module in model.named_modules())
pass


@torch.inference_mode()
@_removes_unfinished_shards
def _decode_stacked_mxfp4_shards(save_directory, filenames, output_dtype = None, sources = None):
    from .mxfp4_dequant import mxfp4_dequantize_torch

    dtype, device = output_dtype or torch.bfloat16, _active_merge_device()
    sources = {} if sources is None else sources
    paths = {f: sources.get(f) or os.path.join(save_directory, f) for f in filenames}
    headers = {f: _read_shard_header(path)[1] for f, path in paths.items()}
    where = {key: paths[f] for f, header in headers.items() for key in header if _STACKED_MXFP4.match(key)}
    def partner(key): return key[:-6] + ("scales" if key.endswith("blocks") else "blocks")
    alone = sorted(key for key in where if partner(key) not in where)
    if alone:
        raise RuntimeError(
            f"Unsloth: the MXFP4 experts in the base model miss the blocks or scales that belong to {alone[:3]}, "
            "so the merged_16bit export cannot decode them."
        )
    # Read first: a shard in `save_directory` loses its scales when it is rewritten.
    elsewhere = _read_tensors_by_shard("", where, [
        key for key in where if key.endswith("scales") and where[key] != where[partner(key)]
    ])
    for filename, header in headers.items():
        if where.keys().isdisjoint(header): continue
        expected = {}
        for key, entry in header.items():
            if key == "__metadata__" or (key in where and key.endswith("scales")): continue
            kind, shape = _stored_as(entry)
            if key in where: key, kind, shape = key[:-6] + "proj", dtype, (*shape[:2], shape[2] * shape[3] * 2)
            expected[key] = (kind, shape)
        source, final = paths[filename], os.path.join(save_directory, filename)
        temporary = final + ".unsloth_tmp"
        with safe_open(source, framework = "pt", device = "cpu") as f:
            precreate_private_temp(temporary, source)
            tensors = _ShardOnDisk(temporary, expected, f.metadata() or {"format": "pt"})
            for key in f.keys():
                if key not in where:
                    tensors[key] = f.get_tensor(key)
                elif key.endswith("blocks"):
                    name, blocks, scales = key[:-6] + "proj", f.get_slice(key), elsewhere.get(partner(key))
                    if scales is None: scales = f.get_tensor(partner(key))
                    # One expert at a time: a whole stack can be many GB.
                    for index in range(len(scales)):
                        weight = mxfp4_dequantize_torch(
                            blocks[index].to(device), scales[index].to(device), dtype = torch.float32,
                        ).to(dtype).cpu().contiguous()
                        data = memoryview(weight.view(torch.uint8).numpy())
                        tensors.put((name,), tensors._slots[name] + index * data.nbytes, data)
        tensors.save()
        keep_mode(temporary, final, source_mode = stat.S_IMODE(os.stat(source).st_mode), add = stat.S_IWUSR)
        os.replace(temporary, final)
        sources.pop(filename, None)
pass


def _save_remote_code_files(model, save_directory):
    """The config only writes its own file; `trust_remote_code` reload needs the modeling files too."""
    base = find_lora_base_model(model)
    if getattr(base, "_auto_class", None) is None:
        return
    try:
        from transformers.dynamic_module_utils import custom_object_save
        custom_object_save(base, save_directory)
    except Exception as error:
        warnings.warn(f"Unsloth: could not copy the model's remote code files ({error}).")
pass


_OUTPUT_DTYPE_ALIASES = {
    "float32" : torch.float32, "fp32" : torch.float32, "f32" : torch.float32,
    "float16" : torch.float16, "fp16" : torch.float16, "f16" : torch.float16, "half" : torch.float16,
    "bfloat16" : torch.bfloat16, "bf16" : torch.bfloat16,
}

def _normalize_output_dtype(output_dtype):
    if not isinstance(output_dtype, str): return output_dtype
    key = output_dtype.strip().lower().removeprefix("torch.")
    if key not in _OUTPUT_DTYPE_ALIASES:
        raise ValueError(
            f"Unsloth: Unsupported output dtype `{output_dtype}`. Use None (keep the base "
            f"checkpoint's dtype) or \"float32\"."
        )
    return _OUTPUT_DTYPE_ALIASES[key]
pass


def _float32_merge_peak_bytes(total_16bit_bytes, max_shard_16bit_bytes, uploads_as_it_goes = False):
    # Float32 merge peak: 2 x total + 2 x shard locally, or total + 3 x shard when streamed.
    if uploads_as_it_goes:
        return total_16bit_bytes + 3 * max_shard_16bit_bytes
    return 2 * total_16bit_bytes + 2 * max_shard_16bit_bytes
pass


def _upcast_shard_to_float32(save_directory, filename):
    file_path = os.path.join(save_directory, filename)
    with open(file_path, "rb") as f:
        length_of_header = int.from_bytes(f.read(8), "little")
        header_metadata = json.loads(f.read(length_of_header))
    if not any(
        isinstance(v, dict) and v.get("dtype") in ("BF16", "F16")
        for k, v in header_metadata.items() if k != "__metadata__"
    ):
        return
    _stream_rewrite_resized_shard_and_replace(
        file_path, os.path.dirname(os.path.abspath(file_path)),
        header_metadata, length_of_header, {}, cast_to = torch.float32,
    )
pass


def _shard_totals(file_path, skip = ()):
    """(bytes, elements) of a shard's tensors, read from its header."""
    with open(file_path, "rb") as f:
        length_of_header = int.from_bytes(f.read(8), "little")
        header_metadata = json.loads(f.read(length_of_header))
    tensors = [
        v for k, v in header_metadata.items()
        if k != "__metadata__" and k not in skip and isinstance(v, dict) and "data_offsets" in v
    ]
    return (
        sum(v["data_offsets"][1] - v["data_offsets"][0] for v in tensors),
        sum(torch.Size(v["shape"]).numel() for v in tensors),
    )
pass


def _set_index_total_size(save_directory, total_size, added_parameters = 0):
    index_path = os.path.join(save_directory, "model.safetensors.index.json")
    if not os.path.isfile(index_path): return False
    try:
        with open(index_path, "rb") as f:
            raw = f.read()
        # transformers reads the index in the locale encoding, so non-UTF-8 bytes are still valid.
        data = json.loads(raw.decode("utf-8", errors = "surrogateescape"))
    except Exception:
        return False
    metadata = data.get("metadata") if isinstance(data, dict) else None
    if not isinstance(metadata, dict): return False
    changes = {} if metadata.get("total_size") == total_size else {"total_size" : int(total_size)}
    # Transformers counts parameters, not saved buffers, so add to its number instead of counting again.
    if added_parameters and type(metadata.get("total_parameters")) in (int, float):
        changes["total_parameters"] = int(metadata["total_parameters"]) + added_parameters
    if not changes: return False
    # Rewrite only the numbers so every other byte stays as copied.
    updated = raw
    for name, value in changes.items():
        updated, found = re.subn(
            rb'("%s"\s*:\s*)-?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?' % name.encode("ascii"),
            lambda m: m.group(1) + str(value).encode("ascii"), updated,
        )
        if found == 1: continue
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            return False
        metadata.update(changes)
        updated = json.dumps(data, indent = 4).encode("utf-8")
        break
    _export_index_atomically(index_path, index_path, updated)
    return True
pass


def _mark_config_float32(config_path):
    # Without this, from_pretrained(dtype = "auto") reads bfloat16 and downcasts on load.
    if not os.path.exists(config_path): return
    with open(config_path, "r", encoding = "utf-8") as f:
        data = json.load(f)
    def _walk(obj):
        if isinstance(obj, dict):
            for key in ("torch_dtype", "dtype"):
                if obj.get(key) in ("bfloat16", "float16"): obj[key] = "float32"
            for value in obj.values(): _walk(value)
        elif isinstance(obj, list):
            for value in obj: _walk(value)
    _walk(data)
    if "torch_dtype" not in data and "dtype" not in data:
        data["torch_dtype"] = "float32"
    with open(config_path, "w", encoding = "utf-8") as f:
        json.dump(data, f, indent = 2, sort_keys = True)
        f.write("\n")
pass


_FP8_SOURCE_FILE = "unsloth_fp8_source.json"


def _fp8_artifact_source(model_name):
    """A torchao FP8 copy must merge from its recorded source: its tensors read as 16-bit weights write garbage."""
    name = str(model_name)
    if not os.path.isdir(name):
        return model_name
    record = os.path.join(name, _FP8_SOURCE_FILE)
    if os.path.isfile(record):
        with open(record, "r", encoding = "utf-8") as f:
            source = json.load(f)
        revision = source.get("revision")
        if revision is not None:
            raise RuntimeError(
                f"Unsloth: this model was loaded with load_in_fp8 from `{source.get('model_name')}` at revision "
                f"`{revision}`, and a 16-bit merge reads the latest weights only. Nothing was written. Load that "
                f"revision in 16 bit (load_in_fp8 = False) to merge, or save the LoRA adapter on its own."
            )
        print(f"Unsloth: merging onto `{source['model_name']}`, the 16-bit checkpoint load_in_fp8 converted.")
        return source["model_name"]
    config = os.path.join(name, "config.json")
    try:
        with open(config, "r", encoding = "utf-8") as f:
            quant = (json.load(f) or {}).get("quantization_config") or {}
    except Exception:
        return model_name
    if str(quant.get("quant_method", "")).lower() == "torchao":
        raise RuntimeError(
            f"Unsloth: `{name}` is a torchao quantized copy, and a 16-bit merge cannot read its weights. Nothing was "
            f"written. If it is an Unsloth load_in_fp8 cache, delete it and load again so the 16-bit source is "
            f"recorded, or save the LoRA adapter on its own."
        )
    return model_name
pass


def _merge_source_name(model_name, save_method):
    # The 4bit merges fold LoRA into the loaded weights and never read the source shards.
    if save_method in _MERGES_FROM_LOADED_WEIGHTS:
        return model_name
    return _fp8_artifact_source(model_name)
pass


_PACKED_QUANT_METHODS = frozenset((
    "gptq", "awq", "aqlm", "vptq", "hqq", "eetq", "higgs", "spqr", "quanto", "quark", "sinq", "fouroversix", "fp-quant",
    "metal", "gemma", "auto-round", "torchao", "bitnet",
))
_PEFT_MERGES_LOADED = frozenset(("hqq", "torchao", "bitnet"))


def _refuse_packed_quant_base(quant, model_name, save_method):
    quant = quant if isinstance(quant, dict) else getattr(quant, "__dict__", {})
    method = quant.get("quant_method")
    method = str(getattr(method, "value", method)).lower().replace("_", "-").removeprefix("intel/")
    if method not in _PACKED_QUANT_METHODS or (method in _PEFT_MERGES_LOADED and save_method in _MERGES_FROM_LOADED_WEIGHTS):
        return
    if method == "bitnet" and quant.get("quantization_mode") == "online":
        return  # 16-bit weights, ternarized at run time
    why = ""
    if method in ("gptq", "awq"):
        if save_method != "merged_16bit":
            why = " save_method = \"merged_16bit\" decodes them first."
        else:
            layout, why = _gptq_awq_layout(quant)
            if layout is not None:
                return
            why = f" It can decode GPTQ and AWQ in general, but not this one: {why}."
    raise RuntimeError(
        f"Unsloth: `{model_name}` is a checkpoint packed with {method.upper()}, and a LoRA cannot be merged into its packed weights "
        f"(save_method = \"{save_method}\").{why} Nothing was written. Save the adapter with `model.save_pretrained(...)`: it "
        "loads again on top of the same model. For a merged or GGUF export, train from the 16-bit model."
    )
pass


_UPLOAD_FOLDERS = contextvars.ContextVar("unsloth_upload_folders")

def _removes_a_broken_upload(function):
    """The next try takes a folder that exists for the user's: the shard left in it would keep its room for good."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        folders = []
        previous = _UPLOAD_FOLDERS.set(folders)
        try:
            return function(*args, **kwargs)
        except BaseException:
            for folder in folders: shutil.rmtree(folder, ignore_errors = True)
            raise
        finally:
            _UPLOAD_FOLDERS.reset(previous)
    return wrapper


@torch.inference_mode
@fast_copies_to_ram()
@_removes_a_broken_upload
def merge_and_overwrite_lora(
    get_model_name,
    model,
    tokenizer            = None,
    save_directory       = "unsloth_finetuned_merge",
    push_to_hub          = False,
    private              = False,
    token                = None,
    save_method          = "merged_16bit",
    output_dtype         = None,
    low_disk_space_usage = False,
    use_temp_file        = False,
    cleanup_temp_file    = True,
    without_adapter      = False,
):
    # All Unsloth Zoo code licensed under LGPLv3

    # "lora" falls through to a 16bit merge; warn, not raise, since the upstream caller defaults to this value.
    if isinstance(save_method, str) and save_method.strip().lower() == "lora":
        warnings.warn(
            "Unsloth: `save_method = \"lora\"` asks for the adapter, but this is the merge "
            "path, so what you get is a full-size merged checkpoint with no "
            "adapter_config.json.\n"
            "To save or push the adapter itself, call `model.save_pretrained"
            "(\"<directory>\")` or `model.push_to_hub(\"<repo>\")`.\n"
            "To merge deliberately, pass `save_method = \"merged_16bit\"` (or "
            "\"merged_4bit\", \"mxfp4\") so the intent is on the call."
        )

    # Only an explicit float32 on merged_16bit widens the shards.
    output_dtype = _normalize_output_dtype(output_dtype)
    upcast_to_float32 = output_dtype is torch.float32 and save_method == "merged_16bit"

    inner_model = model.base_model.model if isinstance(model, PeftModel) else model
    inner_model = inner_model.base_model if hasattr(model, "base_model") else inner_model
    safetensors_list = []
    _hub_revision = None
    _hub_shard_sizes = {}
    max_size_in_bytes = 0
    total_size_in_bytes = 0
    config = model.config

    without_adapter = without_adapter and save_method == "merged_16bit" and not isinstance(model, PeftModel)
    if save_method in _MERGES_FROM_LOADED_WEIGHTS and isinstance(model, PeftModel):
        _refuse_packed_quant_base(getattr(config, "quantization_config", None), getattr(config, "_name_or_path", ""), save_method)
    # A temporary copy of the base holds its current weights.
    _keeps_all_training = save_method not in _MERGES_FROM_LOADED_WEIGHTS and isinstance(model, PeftModel) \
        and not getattr(get_model_name, "is_temporary_copy", False)
    if _keeps_all_training:
        _refuse_trained_weights_the_merge_leaves_out([n for n in trained_base_weights(model)[2] if ".base_layer." in n])

    for loop_iteration in range(2):
        if not isinstance(model, PeftModel) and not without_adapter:
            warnings.warn("Model is not a PeftModel (no Lora adapters detected). Skipping Merge. Please use save_pretrained() or push_to_hub() instead!")
            return None
        if loop_iteration == 0:
            # Only do on the first iteration since MXFP4 gpt-oss might already have executed this
            try:
                model_name = model.config._name_or_path if without_adapter else get_model_name(model.config._name_or_path, load_in_4bit = False)
            except:
                model_name = model.config._name_or_path
            pass
            model_name = _merge_source_name(model_name, save_method)
            _repo_name = model_name
            if save_method not in _MERGES_FROM_LOADED_WEIGHTS:
                model_name = _offline_loaded_snapshot(model_name, model) or model_name
        pass

        # `save_method` goes in so an unreachable Hub cannot veto a 4bit merge, which never needs it.
        final_model_name, is_local_path, source_info, base_model_is_quantized, quant_type = _merge_base_source(model_name, model, token, save_method)
        # For a 16bit merge of an FP8 base, prefer an existing 16bit sibling (e.g.
        # unsloth/GLM-5.2-FP8 -> unsloth/GLM-5.2) and merge LoRA onto full-precision
        # weights, mirroring the 4bit flow. Only dequantize the FP8 if no sibling exists.
        if base_model_is_quantized and quant_type == "fp8" and save_method == "merged_16bit" and not without_adapter:
            _sibling = _resolve_fp8_16bit_sibling(_repo_name, token)
            if _sibling is not None:
                if UNSLOTH_ENABLE_LOGGING:
                    logger.info(f"Unsloth: FP8 base detected; merging onto 16bit sibling `{_sibling}`.")
                model_name = _sibling
                final_model_name, is_local_path, source_info, base_model_is_quantized, quant_type = _merge_base_source(model_name, model, token, save_method)
        if base_model_is_quantized and (quant_type == "nf4" or quant_type == "fp4") and save_method == "merged_16bit":
            raise RuntimeError(
                f"Unsloth: base model should be a 16bit or mxfp4 base model for a 16bit "
                f"merge, but `{model_name}` is {quant_type}. Nothing was written to "
                f"`{save_directory}`. Use `save_method=\"forced_merged_4bit\"` instead."
            )
        if final_model_name is None:
            # A repo that exists but ships no safetensors also lands here.
            _bin_only = _hub_repo_weights_without_safetensors(model_name, token)
            if _bin_only is not None:
                raise RuntimeError(
                    f"Unsloth: Model {model_name} exists on Hugging Face but ships no "
                    f"safetensors weights (found {', '.join(sorted(_bin_only)[:4])}), and "
                    f"the {save_method} merge reads safetensors only. Nothing was written "
                    f"to `{save_directory}`. Convert the base to safetensors, or point at "
                    f"a sibling repo that already publishes them."
                )
            # Never return None: `save_pretrained_merged` would look like it succeeded.
            raise RuntimeError(
                f"Unsloth: Model {model_name} could not be read locally or on Hugging Face, "
                f"so the {save_method} merge cannot obtain the base weights. Nothing was "
                f"written to `{save_directory}`. If the repo exists, it is either gated (accept "
                f"its terms or pass a token with access, and see the warning above) or the name "
                f"is wrong."
            )
        model_name = final_model_name

        # Per repo: an mxfp4 save can move on to a second one.
        _hub_files = _hub_index_path = None
        _absent, _weight_map = [], {}

        if not os.path.isdir(model_name):
            # Pin the listing to the fetch commit so shard names and sizes match the files.
            try:
                _loaded = _loaded_hub_commit(model_name, model)
                if _loaded is not None:
                    _loaded_status = check_model_quantization_status(f"{model_name}@{_loaded}", token)
                    # A 4-bit revision merges into main's 16-bit weights, like a `-bnb-4bit` repo into its base.
                    if _loaded_status[1] not in (None, "fp8", "mxfp4"): _loaded = None
                _hub_revision = _resolve_hub_commit(model_name, token, _loaded)
                if _loaded is not None and _hub_revision == _loaded:
                    base_model_is_quantized, quant_type = _loaded_status
                file_list = HfFileSystem(token = token).ls(model_name, detail = True, revision = _hub_revision)
            except _HUB_ABSENT_ERRORS:
                original_model_id = get_original_model_id(model_name)
                if original_model_id is None:
                    raise ValueError(f"Could not determine original model ID from {model_name}. "
                                    "If using a local model, ensure the path exists and contains safetensors files.")
                model_name = original_model_id
                _hub_revision = _resolve_hub_commit(model_name, token)
                file_list = HfFileSystem(token = token).ls(model_name, detail = True, revision = _hub_revision)
            except Exception as e:
                error = _hub_unreachable_error(model_name, e, action = f"listing the shards of `{model_name}`")
                error.__cause__ = e
                model_name = _cached_base_while_hub_is_down(model_name, model, save_method, error)
                _hub_revision = None
                _, _, _, base_model_is_quantized, quant_type = determine_base_model_source(model_name, token, save_method)

        # transformers loads this file before an index, which can be of an earlier save. vLLM follows the index.
        _named_file = getattr(config, "transformers_weights", None)
        _single_file = "model.safetensors"
        if _named_file or getattr(model, "vllm_engine", None) is not None or getattr(model, "_unsloth_hub_variant", None): _single_file = None
        _indexed = set()

        # config._name_or_path can be a local path: https://github.com/unslothai/unsloth/issues/2140
        is_local_path = False
        _local_tokenizer_model = None
        if os.path.exists(model_name) and os.path.isdir(model_name):
            is_local_path = True
            print(f"Detected local model directory: {model_name}")

            # Drop consolidated.safetensors when proper shards coexist (it duplicates them); keep it if it is the only file.
            _local_st = [f for f in os.listdir(model_name) if f.endswith(".safetensors")]
            _has_proper_shards = any(f != "consolidated.safetensors" for f in _local_st)
            for file in _local_st:
                if _has_proper_shards and file == "consolidated.safetensors":
                    continue
                safetensors_list.append(file)
                file_path = os.path.join(model_name, file)
                file_size = os.path.getsize(file_path)
                max_size_in_bytes = max(max_size_in_bytes, file_size)
                total_size_in_bytes += file_size

            index_path = os.path.join(model_name, "model.safetensors.index.json")
            if os.path.exists(index_path):
                try:
                    with open(index_path, 'r', encoding = "utf-8") as f:
                        index_data = json.load(f)
                        if "weight_map" in index_data:
                            # Drop names that escape; do not flatten: a contained nested name is a real file, its basename is not.
                            indexed_files = {
                                _name for _name in index_data["weight_map"].values()
                                if _shard_name_stays_inside(_name)
                            }
                            _absent = _absent_shards(indexed_files, lambda name: os.path.isfile(os.path.join(model_name, name)))
                            if not safetensors_list:
                                safetensors_list = list(indexed_files)
                                for file in safetensors_list:
                                    file_path = os.path.join(model_name, file)
                                    if os.path.exists(file_path):
                                        file_size = os.path.getsize(file_path)
                                        max_size_in_bytes = max(max_size_in_bytes, file_size)
                                        total_size_in_bytes += file_size
                            else:
                                _indexed = {os.path.split(v)[-1] for v in index_data["weight_map"].values()}
                except Exception as e:
                    print(f"Warning: Could not process index file: {e}")
            _kept = _files_of_one_save(safetensors_list, _indexed, _single_file)
            if len(_kept) != len(safetensors_list):
                if (
                    _single_file in _kept and _single_file not in _indexed and not push_to_hub and save_method not in _MERGES_FROM_LOADED_WEIGHTS
                    and os.path.isdir(save_directory) and os.path.samefile(model_name, save_directory)
                ):
                    raise RuntimeError(
                        f"Unsloth: `{model_name}` holds two saves of the model: `{_single_file}`, which was loaded, and "
                        f"{', '.join(sorted(set(safetensors_list) - set(_kept))[:3])}. A merge into the same folder would leave those "
                        "unmerged, and vLLM and llama.cpp read them. Nothing was written. Save to another folder."
                    )
                safetensors_list = _kept
                _sizes = [os.path.getsize(os.path.join(model_name, _s)) for _s in _kept]
                max_size_in_bytes, total_size_in_bytes = max(_sizes), sum(_sizes)
            tokenizer_model_path = os.path.join(model_name, "tokenizer.model")
            if os.path.exists(tokenizer_model_path):
                # Copied after the previous export snapshot below, so a rollback restores it too.
                _local_tokenizer_model = tokenizer_model_path
        else:
            # Files in the pinned commit; None when the listing could be of another commit than the files.
            if _hub_revision is not None:
                _hub_files = {os.path.split(x["name"])[-1] for x in file_list}

            # Drop consolidated.safetensors only when proper shards coexist.
            _hf_entries = [x for x in file_list if x["name"].endswith(".safetensors")]
            _hf_has_proper = any(
                os.path.split(x["name"])[-1] != "consolidated.safetensors"
                for x in _hf_entries
            )
            for x in _hf_entries:
                fname = os.path.split(x["name"])[-1]
                if _hf_has_proper and fname == "consolidated.safetensors":
                    continue
                safetensors_list.append(fname)
                _hub_shard_sizes[fname] = x["size"]
                max_size_in_bytes = max(max_size_in_bytes, x["size"])
                total_size_in_bytes += x["size"]
            if not safetensors_list:
                # No root shard: read the subfolder shards the root index names.
                try:
                    _hub_shard_sizes = _hub_index_subfolder_shards(model_name, file_list, token, _hub_revision)
                except Exception as e:
                    raise _hub_unreachable_error(
                        model_name, e, action = f"listing the shards of `{model_name}`",
                    ) from e
                safetensors_list = list(_hub_shard_sizes)
                if _hub_shard_sizes:
                    max_size_in_bytes = max(_hub_shard_sizes.values())
                    total_size_in_bytes = sum(_hub_shard_sizes.values())

            try:
                if _hub_files is None or "model.safetensors.index.json" in _hub_files:
                    from huggingface_hub import hf_hub_download as _hf_hub_download
                    _idx_path = _hf_hub_download(
                        repo_id  = model_name,
                        filename = "model.safetensors.index.json",
                        token    = token,
                        revision = _hub_revision,
                    )
                    if _hub_files is not None: _hub_index_path = _idx_path
                    with open(_idx_path, "r", encoding = "utf-8") as f:
                        _weight_map = json.load(f).get("weight_map", {})
                    _root_files = {os.path.split(x["name"])[-1] for x in file_list}
                    _absent = _absent_shards({v for v in _weight_map.values() if "/" not in v}, _root_files.__contains__)
                _indexed = {os.path.split(v)[-1] for v in _weight_map.values()}
            except Exception:
                # Best-effort: without a readable index, keep the full shard list.
                pass
            _kept = _files_of_one_save(safetensors_list, _indexed, _single_file)
            if len(_kept) != len(safetensors_list):
                safetensors_list = _kept
                _sizes = [_hub_shard_sizes[_s] for _s in _kept]
                max_size_in_bytes, total_size_in_bytes = max(_sizes), sum(_sizes)

        if (
            str(_named_file).endswith(".safetensors") and safetensors_list != [_named_file]
            and model_name == getattr(config, "_name_or_path", None) and save_method not in _MERGES_FROM_LOADED_WEIGHTS
        ):
            raise RuntimeError(
                f"Unsloth: the model was loaded from `{_named_file}`, which the config of `{model_name}` names, but the merge would "
                f"read {', '.join(sorted(safetensors_list)[:3])}. Nothing was written. Keep only `{_named_file}` in a local copy, "
                "named `model.safetensors`, remove `transformers_weights` from its config and load that copy."
            )
        if _single_file in safetensors_list and _single_file not in _indexed: _absent = []

        if not safetensors_list:
             raise RuntimeError(f"No '.safetensors' files found for the base model: {model_name}")
        assert(max_size_in_bytes != 0 and total_size_in_bytes != 0)

        # Before prepare_saving, which creates the folder or the Hub repository.
        _config_commit = None if is_local_path else _hub_revision
        if save_method not in _MERGES_FROM_LOADED_WEIGHTS:
            _source_config = _source_config_dict(model_name, token, _config_commit)
            _refuse_packed_quant_base(_find_quantization_config(_source_config), model_name, save_method)
        if _absent and save_method not in _MERGES_FROM_LOADED_WEIGHTS:
            raise RuntimeError(
                f"Unsloth: `{model_name}` is incomplete: its index names {', '.join(_absent)}, which it does not have. "
                "Nothing was written or uploaded. Download the base model again."
            )
        # Only a base Unsloth wrote for this merge: running out of disk in a user's own folder would damage it.
        _merges_in_place = (
            not push_to_hub and getattr(get_model_name, "is_temporary_copy", False)
            and os.path.isdir(save_directory) and os.path.samefile(model_name, save_directory)
        )

        # Stand-ins hold no weights: keep them out of `save_directory`, which `upload_folder` sends whole.
        _stand_ins, _stand_in_folder = {}, None
        _push_from_mxfp4 = (
            push_to_hub and low_disk_space_usage and save_method in ("mxfp4", "merged_16bit")
            and base_model_is_quantized and quant_type == "mxfp4"
            and (_source_config or {}).get("model_type") == "gpt_oss"
            and (_find_quantization_config(_source_config) or {}).get("quant_method") == "mxfp4"
            and os.environ.get("UNSLOTH_PUSH_ONE_SHARD", "1") != "0"
        )
        _push_packed_mxfp4 = _push_from_mxfp4 and save_method == "mxfp4" and not any(
            ".experts" in name and hasattr(module, "lora_A") for name, module in model.named_modules())
        _push_from_mxfp4 = _push_packed_mxfp4 or (_push_from_mxfp4 and save_method == "merged_16bit")
        def _keeps_one_shard():
            nonlocal _stand_in_folder
            if not _source_config: return False
            if (
                (not _push_from_mxfp4 and (base_model_is_quantized or _find_quantization_config(_source_config)))
                or _merges_into_stacked_mxfp4(_source_config, model)
                or os.environ.get("UNSLOTH_MERGE_SINGLE_PASS", "1") == "0"
                or os.environ.get("UNSLOTH_PUSH_ONE_SHARD", "1") == "0"
                or any(_has_directory_component(f) for f in safetensors_list)
            ): return False
            base = find_lora_base_model(model)
            if _push_from_mxfp4 and any(getattr(m, "modules_to_save", None) is not None for m in base.modules()): return False
            def room_for(paths):
                if has_single_experts(paths, base): return False
                room = _upload_room(base, paths, max_size_in_bytes)
                if not _push_from_mxfp4: return room
                if room != max_size_in_bytes: return False
                if _push_packed_mxfp4: return room
                # A download stays until its 16-bit shard is written; a cached or local file is not ours to count.
                downloads = {path: _hub_shard_sizes[f] for f, path in _stand_ins.items()}
                def written(path):
                    offsets = [v["data_offsets"] for k, v in _read_shard_header(path)[1].items() if k.endswith("_scales")]
                    return _dequantized_shard_bytes(path, 2) - sum(end - start for start, end in offsets)
                return max(written(p) + downloads.get(p, 0) for p in paths)
            if is_local_path:
                return _local_snapshot_is_complete(model_name, allow_zero_based = _push_from_mxfp4) and room_for(
                    [os.path.join(model_name, f) for f in safetensors_list])
            if _hub_revision is None: return False
            paths = {}
            _stand_in_folder = tempfile.TemporaryDirectory(prefix = "unsloth-headers-", ignore_cleanup_errors = True)
            _UPLOAD_FOLDERS.get().append(_stand_in_folder.name)
            if not _try_copy_all_from_cache(
                model_name, safetensors_list, _stand_in_folder.name, _get_hf_cache_dir(), token,
                revision = _hub_revision, defer = lambda _: True, deferred = paths,
            ):
                # Not downloaded yet: the checks before the merge read only headers, so stand-ins suffice.
                try:
                    headers = _hub_shard_headers(model_name, safetensors_list, _hub_shard_sizes, _hub_revision, token)
                    paths = {f: _write_stand_in(_stand_in_folder.name, f, headers[f]) for f in safetensors_list}
                except Exception as error:
                    print(f"Unsloth: the files of `{model_name}` cannot be downloaded and uploaded one by one: {error}")
                    return False
                _stand_ins.update(paths)
            room = room_for(paths.values())
            if not room: _stand_ins.clear()
            return room

        _source_headers = None
        def _headers_of_the_base():
            nonlocal _source_headers
            if _source_headers is None: _source_headers = [
                _read_shard_header(os.path.join(model_name, f))[1] for f in safetensors_list
            ] if is_local_path else _hub_headers_before_download(
                model_name, safetensors_list, _stand_ins, _hub_shard_sizes, _hub_revision, token)
            return _source_headers
        def _check_loras(loras, state_dict):
            _trained = _trained_tensors(model, state_dict) if _keeps_all_training else {}
            _base_headers = _headers_of_the_base() if _trained else None
            if _base_headers: _refuse_trained_weights_the_merge_leaves_out(
                _place_trained_tensors(model, _trained, _base_headers, _MergeModelName(find_lora_base_model(model)))[2])
            if save_method == "merged_16bit" and _compressed_packed_format(model_name, token, _config_commit) == "mxfp4-pack-quantized": return
            _refuse_lost_loras_before_download(
                loras, _weight_map, _headers_of_the_base, find_lora_base_model(model),
                count_packed_mxfp4 = not (base_model_is_quantized and quant_type == "mxfp4" and save_method == "mxfp4"),
            )

        (
            username, repo_id, hf_api, token,
            output_dtype, element_size,
            lora_weights, state_dict, save_size, free,
            temp_file, save_directory, new_use_temp_file,
            low_disk_space_usage, max_shard_size_in_bytes,
        ) = _prepare_shard_merge(
            check_loras = None if save_method in _MERGES_FROM_LOADED_WEIGHTS else _check_loras,
            model = model,
            save_directory = save_directory,
            push_to_hub = push_to_hub,
            max_shard_size = "5GB",
            private = private,
            token = token,
            output_dtype = output_dtype,
            low_disk_space_usage = low_disk_space_usage,
            merge_into_original = True,
            min_size_in_bytes = max_size_in_bytes,
            use_temp_file = use_temp_file,
            merges_in_place = _merges_in_place,
            keeps_one_shard = _keeps_one_shard if push_to_hub and low_disk_space_usage and (save_method == "merged_16bit" or _push_packed_mxfp4) else None,
            decodes_shards = _push_from_mxfp4 and not _push_packed_mxfp4,
            source_size = total_size_in_bytes if push_to_hub and low_disk_space_usage and not is_local_path else 0,
            created_folders = _UPLOAD_FOLDERS.get() if push_to_hub and low_disk_space_usage else None,
        )
        use_temp_file = use_temp_file or new_use_temp_file
        if push_to_hub and low_disk_space_usage and temp_file is not None: _UPLOAD_FOLDERS.get().append(save_directory)
        _save_dir_path = Path(save_directory)

        # Extra path for gpt-oss-20b-BF16 -> if only attention layers are provided
        all_lora_keys = "\n".join(lora_weights.keys())
        only_attention_loras = all_lora_keys.count("self_attn") == (all_lora_keys.count("\n") + 1)
        if only_attention_loras and save_method == "mxfp4" and model_name.endswith("-BF16"):
            try:
                model_name = get_model_name(model_name.removesuffix("-BF16"), load_in_4bit = False)
                print(f"Unsloth: Found MXFP4 variant = `{model_name}`")
                safetensors_list = []
                max_size_in_bytes = 0
                total_size_in_bytes = 0
                continue
            except:
                pass
        pass
        break
    pass

    # prepare_saving sizes untouched tensors at in-memory width, but every 16-bit tensor is widened to float32.
    if upcast_to_float32:
        _peak = _float32_merge_peak_bytes(
            total_size_in_bytes, max_size_in_bytes,
            uploads_as_it_goes = push_to_hub and low_disk_space_usage,
        )
        if free < _peak:
            raise RuntimeError(
                f"Unsloth: a float32 merged export of `{model_name}` needs about "
                f"{_peak / 1024**3:.1f} GB of free disk at its peak, but `{save_directory}` has "
                f"{free / 1024**3:.1f} GB. Nothing was written. Free disk space, save to a larger "
                f"volume, or use `output_dtype = None` for a 16-bit merge."
            )

    # Read configs at the shard commit, so they match the weights.
    _config_commit = None if is_local_path else _hub_revision
    # Check before any write: a refusal must leave the folder as it was.
    _ct_packed_format = _compressed_packed_format(model_name, token, _config_commit) if save_method == "merged_16bit" else None
    _ct_nvfp4_dequant, _ct_int_schemes = False, None
    if _ct_packed_format is not None and _ct_packed_format not in ("mxfp4-pack-quantized", "pack-quantized"):
        _refusal, _ct_int_schemes = _inspect_compressed_nvfp4(model_name, token, _config_commit)
        if _refusal is not None:
            raise RuntimeError(
                f"Unsloth: `{model_name}` stores its weights compressed-tensors packed "
                f"({_ct_packed_format}); a merged_16bit export of it is not supported, since {_refusal} "
                "and the packed tensors would be written unmerged. Nothing was written. Save the adapter "
                "with `model.save_pretrained(...)` instead."
            )
        # The FP8 rewrite decodes NVFP4 and the FP8 layers beside it.
        _ct_nvfp4_dequant = True
        base_model_is_quantized, quant_type = True, "fp8"
    _gptq_awq = None
    if save_method == "merged_16bit":
        _packed_quant = _find_quantization_config(_source_config) or {}
        if str(_packed_quant.get("quant_method", "")).lower() in ("gptq", "awq"):
            _gptq_awq = _gptq_awq_layout(_packed_quant)[0]
    _stacked_mxfp4 = save_method == "merged_16bit" and _merges_into_stacked_mxfp4(_source_config, model)
    if _ct_packed_format == "pack-quantized":
        _ct_int_schemes = _compressed_int_pack_schemes(model_name, token, _config_commit)

    _refuse_kept_codes = None
    if save_method == "merged_16bit":
        _quant = _find_quantization_config(_source_config)
        if (
            (base_model_is_quantized or _quant is not None or (
                os.path.isfile(os.path.join(model_name, "hf_quant_config.json")) if is_local_path
                else "hf_quant_config.json" in (_hub_files or ())
            )) and str((_quant or {}).get("quant_method", "")).lower() != "bitnet"
        ):
            _refuse_kept_codes = functools.partial(
                _refuse_codes_the_merge_keeps, model_name = model_name,
                fp8 = base_model_is_quantized and quant_type == "fp8",
                packed = _ct_int_schemes is not None or _ct_packed_format == "mxfp4-pack-quantized",
                gptq = _gptq_awq is not None,
                mxfp4 = _stacked_mxfp4 or (base_model_is_quantized and quant_type == "mxfp4"),
            )
            # gpt-oss' own MXFP4 is known, so its push asks the Hub for nothing more.
            if is_local_path or not (base_model_is_quantized and quant_type == "mxfp4"): _headers_of_the_base()
            if _source_headers is not None:
                _refuse_kept_codes(_source_headers)
                _refuse_kept_codes = None

    # Read before Step 1 rewrites config.json: an in-place export would strip the block size.
    _fp8_disk_quant = _compressed_tensors_quantization_config(model_name, token, _config_commit) if _ct_nvfp4_dequant else (
        _fp8_quant_config_on_disk(f"{model_name}@{_config_commit}" if _config_commit else model_name, token)
        if base_model_is_quantized and quant_type == "fp8" and save_method == "merged_16bit" else {}
    )
    _fp8_disk_block_size = _fp8_block_size_of(_fp8_disk_quant)

    n_saved_modules = 0
    def upload_items(filename = None):
        extras = {"repo_id" : repo_id, "repo_type" : "model", "commit_message" : "(Trained with Unsloth)", }
        empty = _stand_ins.keys() & (os.listdir(save_directory) if filename is None else [filename])
        if empty:
            raise RuntimeError(f"Unsloth: the weights of {sorted(empty)} were never downloaded, so they are not uploaded.")
        if filename is None:
            hf_api.upload_folder(folder_path = save_directory, ignore_patterns = ["README.md"], **extras)
        else:
            hf_api.upload_file(
                path_or_fileobj = os.path.join(save_directory, filename),
                path_in_repo = filename,
                **extras,
            )
        pass
    pass

    if _stacked_mxfp4 and is_local_path:
        _check_disk_for_dequantized_export(
            save_directory, safetensors_list, output_dtype, sources = {f: os.path.join(model_name, f) for f in safetensors_list},
        )
    _stale_shards = set()
    _new_sizes = {}
    _previous_metadata = None
    if save_method not in ("merged_4bit", "forced_merged_4bit"):
        # An earlier export's shard is already merged; reusing it would merge the LoRA twice.
        _stale_shards = set(_previous_export_shards(
            safetensors_list, save_directory, model_name if is_local_path else None,
        ))
        if _stale_shards:
            if is_local_path:
                _new_sizes = {
                    f : os.path.getsize(os.path.join(model_name, f)) for f in safetensors_list
                    if os.path.exists(os.path.join(model_name, f)) and (
                        f in _stale_shards or not os.path.lexists(os.path.join(save_directory, f))
                    )
                }
            else:
                _new_sizes = {
                    f : _hub_shard_sizes.get(f, max_size_in_bytes) for f in safetensors_list
                }
            _check_disk_for_previous_export_refresh(save_directory, _new_sizes)
            if not low_disk_space_usage:
                # Before the tokenizer, config and index writes below, which a rollback undoes too.
                _previous_metadata = _snapshot_previous_export_metadata(save_directory)
        elif (
            save_method == "merged_16bit" and not push_to_hub and not upcast_to_float32
            and not base_model_is_quantized and _ct_packed_format is None and _gptq_awq is None
            and total_size_in_bytes > free
        ):
            # An FP8 or 4-bit adapter may have resolved to a much larger 16-bit sibling.
            _check_disk_for_new_merge(
                save_directory, safetensors_list, total_size_in_bytes, downloads = not is_local_path,
            )
        pass

    if _local_tokenizer_model is not None:
        os.makedirs(save_directory, exist_ok=True)
        _copy_file_from_source(_local_tokenizer_model, save_directory, "tokenizer.model")
        print(f"Copied tokenizer.model from local model directory")

    # Save config / generation_config via no state_dict and tokenizer
    if tokenizer is not None:
        tokenizer.save_pretrained(save_directory = save_directory)
        fix_tokenizer_config_json(tokenizer, save_directory)

    if save_method == "merged_4bit" or save_method == "forced_merged_4bit":
        base_model = model.base_model if isinstance(model, PeftModel) else model
        print(f"Unsloth: Merging LoRA weights into 4bit model...")
        if not isinstance(model, PeftModelForCausalLM) and not isinstance(model, PeftModel):
             raise TypeError("Model must be a PeftModelForCausalLM or PeftModel for 'merged_4bit' save.")
        if not getattr(model.config, "quantization_config", None):
             raise ValueError("Model does not appear to be quantized. Cannot use 'merged_4bit'.")

        try:
            from .block_swap import remove_block_swaps
        except Exception:
            remove_block_swaps = None
        if remove_block_swaps is not None and remove_block_swaps(base_model):
            print("Unsloth: offload_layers moved the swapped layers back to the GPU for the in-place 4bit merge.")

        try:
            merged_model = base_model.merge_and_unload()
            print(f"Unsloth: Merging finished.")
        except Exception as e:
            raise RuntimeError(f"Failed to merge LoRA weights for 4-bit save: {e}")

        loaded_config = merged_model.config.quantization_config
        skipped_modules, _ = find_skipped_quantized_modules(merged_model)
        if len(skipped_modules) > 0:
            print(f"Unsloth: Found skipped modules: {skipped_modules}. Updating config.")
            # A load without load_in_4bit keeps the config object.
            quantization_config = dict(loaded_config if isinstance(loaded_config, dict) else loaded_config.to_dict())
            # vLLM only sees the fused modules, so without their aliases it fails with a shape mismatch on load.
            quantization_config["llm_int8_skip_modules"] = vllm_compatible_skip_modules(
                skipped_modules,
                module_names = [name for name, _ in merged_model.named_modules()],
            )
            merged_model.config.quantization_config = quantization_config

        print(f"Unsloth: Saving merged 4bit model to {save_directory}...")
        _earlier_weights = _export_weight_stamps(save_directory)
        try:
            merged_model.save_pretrained(save_directory = save_directory)
            add_transformers_4_config_keys(Path(save_directory) / "config.json")
            print(f"Unsloth: Merged 4bit model saved.")
        except Exception as e:
             merged_model.config.quantization_config = loaded_config
             raise RuntimeError(f"Failed to save merged 4-bit model: {e}")
        if not (is_local_path and os.path.samefile(model_name, save_directory)):
            # Transformers only removes numbered shards, and loads an older `model.safetensors` before the new index.
            _written = [f for f, stamp in _export_weight_stamps(save_directory).items() if _earlier_weights.get(f) != stamp]
            if _written: _remove_previous_export_weights(save_directory, _written)
        fix_tokenizer_config_json(tokenizer, save_directory)

        if push_to_hub:
            upload_items()
            if hf_api is not None:
                _remove_previous_remote_weights(hf_api, repo_id, [
                    f for f in os.listdir(save_directory)
                    if f in _EXPORT_WEIGHT_FILES or _EXPORT_WEIGHT_SHARD.fullmatch(f)
                ])

        if cleanup_temp_file and temp_file is not None:
            print("Unsloth: Cleaning up temporary file...")
            try: temp_file.cleanup()
            except Exception as e: print(f"Warning: Failed to cleanup temp file: {e}")

        print("Unsloth: Merged 4bit model process completed.")
        return save_directory
    pass

    _per_layer_rows = None
    if save_method == "merged_16bit":
        # Use the checkpoint's config: a text-only config beside VLM weights re-initializes tensors on reload (#969).
        try:
            base_config = _read_export_base_config(
                model_name, token, model,
                source_is_loaded_repo = _is_export_source_loaded_repo(model_name, model),
                commit = _config_commit,
            )
        except Exception as base_config_error:
            warnings.warn(
                f"Unsloth: Could not read the base config from `{model_name}` "
                f"({base_config_error}). Falling back to the in-memory config, which might not "
                f"describe the exported weights (see #969)."
            )
            base_config = config
            carried_rope_keys = ()
        else:
            _per_layer_rows = _per_layer_vocab_size(base_config)
            _carry_over_vocab_size(base_config, config)
            carried_rope_keys = _carry_over_rope_scaling(base_config, config, model)
        # Read before saving: an in-place export overwrites the source config.json.
        source_model_type = source_config = None
        if _is_remote_code_config(base_config):
            loaded_commit = _trusted_code_commit(model) if _is_export_source_loaded_repo(model_name, model) else None
            source_model_type = _source_config_model_type(model_name, token, loaded_commit)
        elif getattr(type(base_config), "attribute_map", None):
            source_config = _source_config_dict(model_name, token, _config_commit)
        base_config.save_pretrained(save_directory)
        if _is_remote_code_config(base_config):
            _restore_source_model_type(Path(save_directory) / "config.json", source_model_type)
            _copy_export_remote_code(model_name, save_directory, token, model)
        else:
            _restore_checkpoint_config_keys(
                Path(save_directory) / "config.json", source_config, type(base_config), carried = carried_rope_keys,
            )
        _remove_quantization_config(config_path = Path(save_directory) / "config.json", stacked_mxfp4 = _stacked_mxfp4)
        _remove_transformers_version(config_path = Path(save_directory) / "config.json")
        add_transformers_4_config_keys(Path(save_directory) / "config.json")
        if upcast_to_float32:
            _mark_config_float32(Path(save_directory) / "config.json")
        _save_remote_code_files(model, save_directory)
        # Keep trained eos / sampling defaults on reload (#5410).
        try:
            gen_cfg = getattr(model, "generation_config", None)
            if gen_cfg is None:
                gen_cfg = getattr(getattr(model, "config", None), "generation_config", None)
            if gen_cfg is not None:
                gen_cfg.save_pretrained(save_directory)
        except Exception as gen_cfg_err:
            print(f"Unsloth: failed to save generation_config.json: {gen_cfg_err}")
    elif save_method == "mxfp4":
        from transformers import AutoConfig
        model_config = AutoConfig.from_pretrained(
            model_name,
            token = token,  # needed to read a gated or private base
            trust_remote_code = False,
        )
        model_config.save_pretrained(save_directory)
        add_transformers_4_config_keys(Path(save_directory) / "config.json")

    fix_tokenizer_config_json(tokenizer, save_directory)
    if push_to_hub:
        upload_items()
    # Low disk mode has no final folder upload: Step 4 re-pushes tokenizer.model if it changes.
    _uploaded_tokenizer_model = (
        _file_sha256(os.path.join(save_directory, "tokenizer.model"))
        if push_to_hub and low_disk_space_usage else None
    )

    import subprocess
    _hf_cache_dir = _get_hf_cache_dir()
    copied_all_from_cache = False
    copied_tokenizer_model_from_cache = False
    _base_has_tokenizer_model = _hub_files is None or "tokenizer.model" in _hub_files
    is_hf_sharded = is_hf_sharded_safetensors(safetensors_list)
    # A lone nested shard needs its index too, or loaders cannot find it.
    _has_nested_shard = any(_has_directory_component(_f) for _f in safetensors_list)
    safe_tensor_index_files = ["model.safetensors.index.json"] if (len(safetensors_list) > 1 or is_hf_sharded or _has_nested_shard) else []

    _ct_mxfp4_dequant = _ct_packed_format == "mxfp4-pack-quantized"
    _ct_dequant = _ct_mxfp4_dequant or _ct_int_schemes is not None or _gptq_awq is not None or _stacked_mxfp4

    # The original index lists scale keys, so it goes stale on dequant; FP8 dequantizes only on merged_16bit.
    _is_quant_dequant = (
        base_model_is_quantized and quant_type == "mxfp4" and save_method != "mxfp4"
    ) or (base_model_is_quantized and quant_type == "fp8" and save_method == "merged_16bit") or _ct_dequant
    # Validate the raw index itself: a later from_pretrained joins its weight_map values to paths.
    _validated_index_bytes = None
    if is_local_path:
        _local_index_path = os.path.join(model_name, "model.safetensors.index.json")
        _exports_in_place = os.path.realpath(save_directory) == os.path.realpath(model_name)
        if (safe_tensor_index_files or _exports_in_place) and os.path.exists(_local_index_path):
            _validated_index_bytes = _reject_unsafe_shard_index(_local_index_path)
    _index_copied = False
    if not _is_quant_dequant:
        if is_local_path:
            os.makedirs(save_directory, exist_ok = True)
            local_index_path = os.path.join(model_name, "model.safetensors.index.json")
            if safe_tensor_index_files:
                if os.path.exists(local_index_path):
                    _index_destination = os.path.join(save_directory, "model.safetensors.index.json")
                    try:
                        # Covers both payloads; `samefile` follows links.
                        if os.path.exists(_index_destination) and \
                                os.path.samefile(local_index_path, _index_destination):
                            raise shutil.SameFileError
                        if _validated_index_bytes is None:
                            with open(local_index_path, "rb") as _index_source:
                                _index_payload = _index_source.read()
                        else:
                            # The bytes the guard read: a second read can be swapped.
                            _index_payload = _validated_index_bytes
                        _export_index_atomically(
                            local_index_path, _index_destination, _index_payload,
                        )
                    except shutil.SameFileError:
                        pass
                    except Exception as e:
                        print(f"Error copying model.safetensors.index.json: {e}")
                        raise e
        else:
            if safe_tensor_index_files and _hub_index_path is not None:
                _copy_file_from_source(_hub_index_path, save_directory, "model.safetensors.index.json")
                _index_copied = True
            elif safe_tensor_index_files:
                snapshot_download(
                    repo_id = model_name,
                    local_dir = save_directory,
                    allow_patterns = ["model.safetensors.index.json"],
                    local_dir_use_symlinks = False,
                    cache_dir = _hf_cache_dir,
                    token = token,
                    revision = _hub_revision,
                )

        if push_to_hub and safe_tensor_index_files:
            upload_items("model.safetensors.index.json")
        pass
    pass

    # Write each shard once from its source; nested names, output links or UNSLOTH_MERGE_SINGLE_PASS=0 keep a copy.
    _fp8_only = base_model_is_quantized and quant_type == "fp8" and not _ct_int_schemes and not _ct_mxfp4_dequant
    _native_mxfp4 = base_model_is_quantized and quant_type == "mxfp4" and not _ct_dequant and _ct_packed_format is None
    _single_pass_merge = (
        (save_method == "merged_16bit" or _push_packed_mxfp4)
        # FP8, NVFP4 and MXFP4 rebuild each output shard from its source.
        and (_fp8_only or _native_mxfp4 or _stacked_mxfp4 or not (base_model_is_quantized or _is_quant_dequant or _ct_dequant or _ct_packed_format is not None))
        and not upcast_to_float32
        and os.environ.get("UNSLOTH_MERGE_SINGLE_PASS", "1") != "0"
    )
    _deferred_sources = {}
    def _defers_copy(filename):
        if not _single_pass_merge or _has_directory_component(filename): return False
        output_path = os.path.join(save_directory, filename)
        return not os.path.islink(output_path) and not os.path.isdir(output_path)
    _moves_base = (
        push_to_hub and low_disk_space_usage and is_local_path and _single_pass_merge
        and getattr(get_model_name, "is_temporary_copy", False) and model_name == get_model_name()
        and os.environ.get("UNSLOTH_GGUF_REUSE_MERGE_BASE", "1") != "0"
    )
    def _moved(source, target):
        if not _moves_base or os.path.islink(source): return False
        try: os.replace(source, target)
        except OSError: return False  # another drive, or a file that Windows holds open
        return True

    _replaced_shards = []
    # Outside low disk mode a failed refresh restores the previous export when the disk can hold both.
    _previous_export = _keep_previous_export_shards(
        sorted(_stale_shards), save_directory, _new_sizes, _previous_metadata,
    ) if _stale_shards and not low_disk_space_usage else {}
    try:
        if not is_local_path and _hf_cache_dir is not None:
            # A copy that fails part way has still replaced the shards before it.
            _copied_from_cache = []
            try:
                copied_all_from_cache = _try_copy_all_from_cache(
                    repo_id = model_name,
                    filenames_to_check = safetensors_list,
                    target_dir_str = save_directory,
                    hf_cache_dir = _hf_cache_dir,
                    token = token,
                    revision = _hub_revision,
                    copied = _copied_from_cache,
                    defer = _defers_copy,
                    deferred = _deferred_sources,
                )
            finally:
                _replaced_shards.extend(f for f in _copied_from_cache if f in _stale_shards)
            copied_tokenizer_model_from_cache = _base_has_tokenizer_model and _try_copy_all_from_cache(
                repo_id=model_name,
                filenames_to_check=["tokenizer.model"],
                target_dir_str=save_directory,
                hf_cache_dir=_hf_cache_dir,
                token=token,
                revision = _hub_revision,
            )

        if not copied_all_from_cache and not low_disk_space_usage and not is_local_path:
            print(f"Downloading safetensors for {model_name}...")
            # Previous export shards are fetched one by one in the loop below.
            snapshot_download(
                repo_id = model_name,
                local_dir = save_directory,
                allow_patterns = ([] if _index_copied else safe_tensor_index_files)
                    + [f for f in safetensors_list if f not in _stale_shards],
                local_dir_use_symlinks = False,
                cache_dir = _hf_cache_dir,
                token = token,
                revision = _hub_revision,
            )

        if (
            _base_has_tokenizer_model and not copied_tokenizer_model_from_cache
            and not low_disk_space_usage and not is_local_path
        ):
            print(f"Attempting to download tokenizer.model for {model_name}...")
            snapshot_download(
                repo_id = model_name,
                local_dir = save_directory,
                allow_patterns = ["tokenizer.model"],
                local_dir_use_symlinks = False,
                cache_dir = _hf_cache_dir,
                token = token,
                revision = _hub_revision,
            )

        final_safetensors_list = []
        def _fetch_shard(filename):
            if filename not in _stand_ins: return
            _download_shard_over_previous_export(
                model_name, filename, save_directory, _hf_cache_dir, token, revision = _hub_revision,
            )
            _deferred_sources.pop(filename, None)
            del _stand_ins[filename]

        if copied_all_from_cache or (base_model_is_quantized and not _push_from_mxfp4) or not _single_pass_merge: _stand_ins.clear()
        _reset_moe_merge_state()

        for filename in ProgressBar(safetensors_list, desc = "Unsloth: Preparing safetensor model files"):
            file_path = os.path.join(save_directory, filename)
            # Decided before materialising: a link to the base shard is the source and must not be copied twice.
            local_file_path = os.path.join(model_name, filename) if is_local_path else None
            _replace_from_local = is_local_path and os.path.exists(local_file_path) and not (
                os.path.exists(file_path) and os.path.samefile(file_path, local_file_path)
            )
            _replace_from_hub = not copied_all_from_cache and not is_local_path and filename in _stale_shards
            # Both replacements `os.replace` the entry, never following a linked leaf: a link in a contained parent is safe.
            _replaces_link_entry = (_replace_from_local or _replace_from_hub) and \
                os.path.islink(file_path) and \
                _resolves_inside(os.path.dirname(file_path) or os.curdir, save_directory)
            if not _replaces_link_entry:
                _materialize_shard_that_resolves_outside(file_path, save_directory)
                # Must run before the copy: `makedirs` and `copy2` would follow a linked output component outside.
                _assert_shard_is_inside(file_path, save_directory)
            if _replace_from_local and _defers_copy(filename):
                if not _moved(local_file_path, file_path): _deferred_sources[filename] = local_file_path
            elif _replace_from_local:
                # A nested name has no parent here yet, so the copy would raise FileNotFoundError.
                os.makedirs(os.path.dirname(file_path), exist_ok = True)
                _copy_file_from_source(local_file_path, os.path.dirname(file_path), os.path.basename(file_path))
                print(f"Copied {filename} from local model directory")
                if filename in _stale_shards: _replaced_shards.append(filename)

            elif _replace_from_hub:
                _download_shard_over_previous_export(
                    model_name, filename, save_directory, _hf_cache_dir, token, revision = _hub_revision,
                )
                _replaced_shards.append(filename)

            elif not copied_all_from_cache and low_disk_space_usage and not os.path.exists(file_path) and not is_local_path:
                if filename in _stand_ins:
                    _deferred_sources[filename] = _stand_ins[filename]
                else:
                    hf_hub_download(
                        repo_id = model_name,
                        filename = filename,
                        repo_type = "model",
                        local_dir = save_directory,
                        cache_dir = _hf_cache_dir,
                        token = token,
                        revision = _hub_revision,
                    )
            pass
            if _replaces_link_entry:
                _assert_shard_is_inside(file_path, save_directory)

            final_safetensors_list.append(filename)
        pass
    except BaseException:
        if _previous_export:
            try:
                _restore_previous_export_shards(_previous_export)
                _replaced_shards = []
                print(f"Unsloth: Warning: the export in {save_directory} failed; the previous export was restored.")
            except OSError as restore_error:
                print(f"Unsloth: Warning: could not restore the previous export in {save_directory}: {restore_error}")
        if _replaced_shards:
            print(
                f"Unsloth: Warning: the export in {save_directory} is incomplete. These shards "
                f"already hold the base weights: {', '.join(dict.fromkeys(_replaced_shards))}. Re-run the export."
            )
        raise
    _drop_previous_export_shards(_previous_export)

    if (
        _base_has_tokenizer_model and low_disk_space_usage
        and not is_local_path and not copied_tokenizer_model_from_cache
    ):
        tokenizer_model_path = os.path.join(save_directory, "tokenizer.model")
        if not os.path.exists(tokenizer_model_path):
            try:
                hf_hub_download(
                    repo_id = model_name,
                    filename = "tokenizer.model",
                    repo_type = "model",
                    local_dir = save_directory,
                    cache_dir = _hf_cache_dir,
                    token = token,
                    revision = _hub_revision,
                )
                print("Downloaded tokenizer.model")
            except Exception as e:
                print(f"Note: tokenizer.model not found (this is OK for non-SentencePiece models)")

    if push_to_hub and low_disk_space_usage:
        _tokenizer_model_digest = _file_sha256(os.path.join(save_directory, "tokenizer.model"))
        if _tokenizer_model_digest is not None and _tokenizer_model_digest != _uploaded_tokenizer_model:
            upload_items("tokenizer.model")

    is_final_safetensors_list_sharded = is_hf_sharded_safetensors(final_safetensors_list)
    # FP8 dequant drops companion scale keys, so a sharded index must be rebuilt too.
    _quant_dequant_index = (
        base_model_is_quantized and quant_type == "mxfp4" and save_method != "mxfp4"
    ) or (base_model_is_quantized and quant_type == "fp8" and save_method == "merged_16bit") or _ct_dequant
    # from_pretrained does not find a nested single shard without a root index; read off the FINAL list.
    _final_has_nested_shard = any(_has_directory_component(_f) for _f in final_safetensors_list)
    regenerate_index = _quant_dequant_index and (len(final_safetensors_list) > 1 or is_final_safetensors_list_sharded or _final_has_nested_shard) and save_method != "mxfp4"
    weight_map = {}

    safetensor_keys_seen = set()
    counted_lora_modules_global = set()

    _merge_base_model = find_lora_base_model(model)
    _merge_model_class_name = _MergeModelName(model if without_adapter else _merge_base_model)
    _merge_tie_word_embeddings = bool(
        getattr(_merge_base_model.config, "tie_word_embeddings", False)
    )
    # Block size for partial final FP8 blocks; captured before merge16bit strips the config.
    _merge_weight_block_size = None
    # DeepSeek-V4.1: expert_dtype "fp4" means int8-packed e2m1 experts.
    _merge_fp4_experts = str(_fp8_disk_quant.get("expert_dtype", None) or "").lower() == "fp4"
    _drop_kv_scales = _declares_kv_cache_scales(_fp8_disk_quant)
    if base_model_is_quantized and quant_type == "fp8":
        _qc = getattr(_merge_base_model.config, "quantization_config", None)
        _qc_get = (_qc.get if isinstance(_qc, dict) else (lambda k, d = None: getattr(_qc, k, d))) if _qc is not None else None
        if _qc_get is not None:
            _merge_fp4_experts = _merge_fp4_experts or str(_qc_get("expert_dtype", None) or "").lower() == "fp4"
            _wbs = _qc_get("weight_block_size", None)
            if _wbs is None:
                # config_groups (and its weights) may be dicts or transformers objects.
                _grps = _qc_get("config_groups", None) or {}
                _grps_iter = _grps.values() if hasattr(_grps, "values") else _grps
                for _grp in _grps_iter:
                    _w = _grp.get("weights") if isinstance(_grp, dict) else getattr(_grp, "weights", None)
                    _bs = _w.get("block_structure") if isinstance(_w, dict) else getattr(_w, "block_structure", None)
                    if isinstance(_bs, (list, tuple)) and len(_bs) == 2:
                        _wbs = _bs
                        break
            if isinstance(_wbs, (list, tuple)) and len(_wbs) == 2:
                _merge_weight_block_size = tuple(int(x) for x in _wbs)
        if _merge_weight_block_size is None:
            # A 4bit load holds a bitsandbytes config in memory.
            _merge_weight_block_size = _fp8_disk_block_size
    # QLoRA merge base: dequant(W4) instead of W16 (see _merge_lora).
    _use_dequant_base = (
        save_method == "merged_16bit"
        and _model_type_needs_dequant_merge_base(_merge_base_model)
    )
    if _use_dequant_base:
        warnings.warn(
            "Unsloth: merging each LoRA delta onto the dequantized 4bit base "
            "dequant(W4) (the weights the QLoRA adapter trained against) instead of "
            "the downloaded 16bit base, to keep the merged_16bit checkpoint faithful "
            f"for model_type={getattr(getattr(_merge_base_model, 'config', None), 'model_type', '?')}."
        )

    # Native mxfp4 save does not write a LoRA on a packed tensor. Read before the FP8 pre-rewrite clears quant_type.
    _count_packed_mxfp4 = not (base_model_is_quantized and quant_type == "mxfp4" and save_method == "mxfp4")

    if _refuse_kept_codes is not None:
        _refuse_kept_codes([
            _read_shard_header(_deferred_sources.get(f) or os.path.join(save_directory, f))[1] for f in final_safetensors_list
        ])

    if _stacked_mxfp4:
        if push_to_hub and low_disk_space_usage:
            print("Unsloth: The MXFP4 experts are decoded before the first upload, so the disk must hold the whole 16-bit model.")
        _check_disk_for_dequantized_export(save_directory, final_safetensors_list, output_dtype, sources = _deferred_sources)
        _decode_stacked_mxfp4_shards(save_directory, final_safetensors_list, output_dtype, _deferred_sources)

    # Decoded per shard in the merge loop, so low-disk upload still streams.
    _mxfp4_rewrite = _int_rewrite = _disk_view = None
    if _ct_int_schemes:
        _int_rewrite = _plan_compressed_int_rewrite(
            save_directory, final_safetensors_list, _ct_int_schemes, nvfp4_beside = _ct_nvfp4_dequant,
        )
        _disk_view = _compressed_int_disk_view(save_directory, final_safetensors_list, _int_rewrite)
    if _gptq_awq is not None:
        _int_rewrite = _plan_gptq_awq_rewrite(save_directory, final_safetensors_list, _gptq_awq)
        _disk_view = _compressed_int_disk_view(save_directory, final_safetensors_list, _int_rewrite)
    if _ct_mxfp4_dequant:
        _mxfp4_rewrite = _plan_compressed_mxfp4_rewrite(save_directory, final_safetensors_list, model)
        _disk_view = _compressed_mxfp4_disk_view(save_directory, final_safetensors_list, _mxfp4_rewrite)
        for _wrapper in _mxfp4_rewrite["wrappers"]:
            lora_weights.pop(_wrapper, None)

    if _ct_nvfp4_dequant:
        _disk_view = _compressed_nvfp4_disk_view(save_directory, final_safetensors_list, _int_rewrite, sources = _deferred_sources)

    # Must run before the FP8 pre-rewrite below, which mutates every shard, to refuse a partial merge.
    _check_lora_merge_is_complete(
        save_directory, final_safetensors_list, lora_weights, _merge_model_class_name,
        tie_word_embeddings = _merge_tie_word_embeddings,
        count_packed_mxfp4 = _count_packed_mxfp4,
        disk = _disk_view,
        sources = _deferred_sources,
    )

    # Quantized weights widen to 16-bit here; the preflight in prepare_saving cannot see that.
    if _is_quant_dequant and not (push_to_hub and low_disk_space_usage):
        _check_disk_for_dequantized_export(
            save_directory, final_safetensors_list, output_dtype,
            fp4_experts = _merge_fp4_experts,
            # Smallest width packs the most values per int32: mixed 4 / 8-bit groups never undercount.
            int_pack_bits = min(int(w.get("num_bits") or 4) for w in _ct_int_schemes) if _ct_int_schemes
            else min(b["bits"] for b in _int_rewrite["bases"].values()) if _gptq_awq is not None else None,
            fp8_cleanup = base_model_is_quantized and quant_type == "fp8",
            sources = _deferred_sources,
        )

    if _ct_nvfp4_dequant and _int_rewrite is not None:
        # INT layers beside NVFP4 go first: the FP8 rewrite reads what is left.
        for _fn in final_safetensors_list:
            _rewrite_compressed_int_shard(save_directory, _fn, _int_rewrite, output_dtype)
        _int_rewrite = None

    _trained = _trained_tensors(model, _state_dict_tensors(model) if without_adapter else state_dict) \
        if save_method not in _MERGES_FROM_LOADED_WEIGHTS else {}
    if _trained:
        _trained, _new_heads, _lost = _place_trained_tensors(model, _trained, [
            _read_shard_header(_deferred_sources.get(f) or os.path.join(save_directory, f))[1] for f in final_safetensors_list
        ], _merge_model_class_name)
        if _lost and _keeps_all_training:  # the Hub gave no headers before the download
            warnings.warn(f"Unsloth: the merged model lacks the training of {len(_lost)} base weights, for example `{_lost[0]}`.")
        for name, module in _new_heads.items():
            # Written like a `modules_to_save` copy.
            lora_weights[name].module = types.SimpleNamespace(
                modules_to_save = {"default" : module}, active_adapters = ["default"],
                weight = module.weight, bias = getattr(module, "bias", None), parameters = module.parameters,
            )

    _decoded_by_merge, _decode_block_size = set(), None
    # The dense FP8 rewrite cannot fuse per-expert adapters, so dequantize to 16bit before merging them.
    if (base_model_is_quantized and quant_type == "fp8" and save_method == "merged_16bit"
            and any(isinstance(k, str) and (".experts" in k or ".moe" in k) for k in lora_weights)):
        if UNSLOTH_ENABLE_LOGGING:
            logger.info("FP8 MoE-expert LoRA detected: dequantizing to 16bit, then merging experts.")
        # Single pass unless a trained tensor the base never had needs the decoded files first.
        if _single_pass_merge and not _unbacked_trained_tensors(
            lora_weights,
            _disk_module_shapes(save_directory, final_safetensors_list, sources = _deferred_sources)[0],
            _merge_model_class_name, tie_word_embeddings = _merge_tie_word_embeddings,
        ):
            _decoded_by_merge = _fp8_shards_the_merge_can_decode(
                save_directory, final_safetensors_list, _deferred_sources, _merge_base_model,
            )
        _decode_block_size = _merge_weight_block_size
        _decoded_first = [_fn for _fn in final_safetensors_list if _fn not in _decoded_by_merge]
        _prerewrite_fp8_keys = _collect_fp8_weight_keys(save_directory, final_safetensors_list, _deferred_sources)
        _prerewrite_header_cache = {}
        for _fn in _decoded_first:
            _merge_and_overwrite_lora_fp8(
                save_directory, _fn, defaultdict(lambda: None), output_dtype, _merge_model_class_name,
                tie_word_embeddings = _merge_tie_word_embeddings,
                weight_block_size = _merge_weight_block_size,
                header_cache = _prerewrite_header_cache,
                shard_files = final_safetensors_list,
                fp4_experts = _merge_fp4_experts,
                drop_kv_scales = _drop_kv_scales,
                model = _merge_base_model,
                sources = _deferred_sources,
            )
        _drop_resolved_fp8_scales_after_rewrite(save_directory, _decoded_first, _prerewrite_fp8_keys)
        # One tensor per expert on disk, but the model loads stacks (Gemma 4).
        stack_per_expert_weights(save_directory, _decoded_first, _merge_base_model)
        # Model is now 16bit on disk; merge expert LoRA via the standard (non-quantized) path.
        base_model_is_quantized = False
        quant_type = None
        _merge_weight_block_size = None
    pass

    # An FP8 scale may sit in a sibling shard: index and low-disk upload wait for the cross-shard cleanup.
    _fp8_post_cleanup = base_model_is_quantized and quant_type == "fp8" and save_method == "merged_16bit"
    # Captured before the loop rewrites them to 16bit: scale cleanup anchors on weights that were FP8.
    _fp8_prerewrite_keys = _collect_fp8_weight_keys(save_directory, final_safetensors_list, _deferred_sources) if _fp8_post_cleanup else set()
    _uploads_as_it_goes = low_disk_space_usage and push_to_hub
    _defer_low_disk = _uploads_as_it_goes and _fp8_post_cleanup

    # merged_16bit only: a seeded 16bit head beside packed mxfp4 or native-quant tensors would not reload.
    _seeded_head_keys = _seed_unbacked_trained_tensors(
        save_directory, final_safetensors_list, lora_weights, _merge_model_class_name,
        output_dtype = output_dtype, tie_word_embeddings = _merge_tie_word_embeddings,
        sources = _deferred_sources, fetch = _fetch_shard,
    ) if save_method == "merged_16bit" else {}
    if _seeded_head_keys:
        print(f"Unsloth: Writing {len(_seeded_head_keys)} trained tensor(s) absent from the "
              f"base checkpoint: {', '.join(sorted(_seeded_head_keys))}")
        _carry_over_trained_head_config(save_directory, model, _merge_model_class_name)
        # config.json was uploaded before the head existed, and low-disk mode skips the final folder upload.
        if push_to_hub: upload_items("config.json")
        # The index may already be uploaded without the seeded keys.
        if _add_keys_to_index(save_directory, _seeded_head_keys) and push_to_hub:
            upload_items("model.safetensors.index.json")
    elif save_method == "merged_16bit" and _has_trained_classifier(model):
        # A head the base already holds is rewritten in place, but its labels and size come from training.
        _carry_over_trained_head_config(save_directory, model)
        if push_to_hub: upload_items("config.json")

    # Select by adapter config, not requires_grad: an adapter reloaded frozen still has trained biases.
    peft_config = getattr(model, "peft_config", {})
    bias_modes = {
        getattr(peft_config.get(adapter), "bias", "none")
        for adapter in ([] if without_adapter else getattr(model, "active_adapters", ["default"]))
    }
    bias_modules = {
        key for key, stats in lora_weights.items()
        if getattr(stats.module, "modules_to_save", None) is not None
        or ("lora_only" in bias_modes and stats.lora_A is not None)
        or (stats.lora_B_bias is not None and stats.lora_A is not None)
        or bool(stats.merged_other_lora_biases)
    }
    biases = defaultdict(lambda: None, {
        key[:-len(".bias")] : value for key, value in state_dict.items()
        if key.endswith(".bias") and isinstance(value, torch.Tensor)
        and ("all" in bias_modes or key[:-len(".bias")] in bias_modules)
    })
    _vocab_modules = _untargeted_vocab_modules(
        model if without_adapter else _merge_base_model, lora_weights, _merge_tie_word_embeddings, _per_layer_rows,
    ) if save_method == "merged_16bit" else {}
    _vocab_modules.update(_trained)
    if _uploads_as_it_goes and not _defer_low_disk and save_method == "merged_16bit":
        _merge_inputs = [_deferred_sources.get(f) or os.path.join(save_directory, f) for f in final_safetensors_list]
        # Stacks are made of several shards, and the index holds every name: upload after that.
        _defer_low_disk = has_single_experts(_merge_inputs, _merge_base_model) or _has_nested_qwen3_5_names(
            _merge_inputs, _merge_base_model)
        if not _defer_low_disk and not _is_quant_dequant:
            # The merge keeps the names of a 16-bit base, so stop before the first shard upload.
            _refuse_unreadable_names(_names_in(_merge_inputs), _merge_base_model, save_directory)
    _uploaded_names = set()
    _written_total_size = _added_parameters = 0
    _fp8_header_cache = {}
    for filename in ProgressBar(final_safetensors_list, desc=f'Unsloth: Merging weights into {"mxfp4" if save_method=="mxfp4" else "16bit"}'):
        _fetch_shard(filename)
        file_path = os.path.join(save_directory, filename)
        if not regenerate_index:
            _added_parameters -= _shard_totals(_deferred_sources.get(filename) or file_path, _seeded_head_keys)[1]
        if _mxfp4_rewrite is not None:
            _rewrite_compressed_mxfp4_shard(save_directory, filename, _mxfp4_rewrite, output_dtype)
        if _int_rewrite is not None:
            _rewrite_compressed_int_shard(save_directory, filename, _int_rewrite, output_dtype)
        if upcast_to_float32:
            # Widen the shard first so the in-place merge below writes float32 slots.
            _upcast_shard_to_float32(save_directory, filename)
        merged_count, shard_keys = _merge_and_overwrite_lora(
            save_directory = save_directory,
            filename = filename,
            lora_weights = lora_weights,
            output_dtype = output_dtype,
            model_class_name = _merge_model_class_name,
            base_model_is_quantized = base_model_is_quantized,
            quant_type = quant_type,
            save_method = save_method,
            counted_lora_modules = counted_lora_modules_global,
            tie_word_embeddings = _merge_tie_word_embeddings,
            weight_block_size = _merge_weight_block_size,
            use_dequant_base = _use_dequant_base,
            biases = biases,
            vocab_modules = _vocab_modules,
            fp8_header_cache = _fp8_header_cache,
            fp8_sources = _deferred_sources,
            source_path = None if _fp8_post_cleanup or filename in _decoded_by_merge else _deferred_sources.pop(filename, None),
            decoder = _fp8_shard_decoder(
                save_directory, filename, defaultdict(lambda: None), output_dtype, _merge_model_class_name,
                weight_block_size = _decode_block_size,
                header_cache = _fp8_header_cache,
                shard_files = final_safetensors_list,
                fp4_experts = _merge_fp4_experts,
                drop_kv_scales = _drop_kv_scales,
                model = _merge_base_model,
                sources = _deferred_sources,
            ) if filename in _decoded_by_merge else None,
            fp8_shard_files = final_safetensors_list,
            fp8_fp4_experts = _merge_fp4_experts,
            fp8_drop_kv_scales = _drop_kv_scales,
            base_model = _merge_base_model,
        )
        n_saved_modules += merged_count
        safetensor_keys_seen.update(shard_keys)
        device_empty_cache()

        if not regenerate_index:
            _shard_size, _shard_elements = _shard_totals(file_path)
            _written_total_size += _shard_size
            _added_parameters += _shard_elements

        if regenerate_index and not _fp8_post_cleanup:
            with safe_open(file_path, framework = "pt", device = "cpu") as f:
                for key in f.keys():
                    weight_map[key] = filename

        if _uploads_as_it_goes and not _defer_low_disk:
            _uploaded_names.update(_names_in([file_path]))
            upload_items(filename)
            os.remove(os.path.join(save_directory, filename))
        pass
    pass

    # Runs after every shard is rewritten: an FP8 scale can sit in a sibling shard.
    if _fp8_post_cleanup:
        for _removed_key in _drop_resolved_fp8_scales_after_rewrite(save_directory, final_safetensors_list, _fp8_prerewrite_keys):
            safetensor_keys_seen.discard(_removed_key)
    if save_method == "merged_16bit":
        for filename, _stacked_keys in stack_per_expert_weights(save_directory, final_safetensors_list, _merge_base_model).items():
            weight_map = {key: name for key, name in weight_map.items() if name != filename}
            weight_map.update(dict.fromkeys(_stacked_keys, filename))
    if save_method == "merged_16bit" and not _uploaded_names and _write_usual_qwen3_5_names(
        save_directory, final_safetensors_list, _merge_base_model,
    ):
        weight_map = {_usual_qwen3_5_name(key): name for key, name in weight_map.items()}
    if save_method == "merged_16bit":
        _written_files = [os.path.join(save_directory, f) for f in final_safetensors_list]
        _refuse_unreadable_names(
            _uploaded_names or _names_in(_written_files), _merge_base_model, repo_id if _uploaded_names else save_directory,
        )
    if _fp8_post_cleanup:
        if regenerate_index:
            for filename in final_safetensors_list:
                file_path = os.path.join(save_directory, filename)
                if not os.path.exists(file_path):
                    continue
                with safe_open(file_path, framework = "pt", device = "cpu") as f:
                    for key in f.keys():
                        weight_map[key] = filename
    # A copied index still carries the base's total_size: float32, a new vocabulary size or an added head change it.
    if not regenerate_index:
        if _set_index_total_size(save_directory, _written_total_size, _added_parameters) and _uploads_as_it_goes and not _defer_low_disk:
            # Low disk mode uploaded the index before the merge; Step 7 does not run.
            upload_items("model.safetensors.index.json")
    if _defer_low_disk:
        for filename in final_safetensors_list:
            upload_items(filename)
            try:
                os.remove(os.path.join(save_directory, filename))
            except FileNotFoundError:
                pass
        if not regenerate_index and os.path.exists(os.path.join(save_directory, "model.safetensors.index.json")):
            upload_items("model.safetensors.index.json")
    pass

    if save_method == "merged_16bit":
        # ModelOpt's marker makes 16-bit weights load as FP8 / NVFP4. Drop it last: a refused in-place merge needs it.
        (Path(save_directory) / "hf_quant_config.json").unlink(missing_ok = True)

    if regenerate_index:
        print("Unsloth: Regenerating safetensors index...")

        index_data = {"metadata": {}, "weight_map": weight_map}
        index_path = os.path.join(save_directory, "model.safetensors.index.json")
        _mode_donor = next(
            (_p for _p in (os.path.join(save_directory, _f) for _f in final_safetensors_list)
             if os.path.exists(_p)),
            None,
        )
        _export_index_atomically(
            None, index_path,
            json.dumps(index_data, indent = 4).encode("utf-8"),
            mode_from = _mode_donor,
        )

        if push_to_hub:
            upload_items("model.safetensors.index.json")

    if not low_disk_space_usage and push_to_hub:

        for filename in final_safetensors_list:
            upload_items(filename)
        upload_items()


    # Count only LoRA modules backed by a saved tensor: len(lora_weights) over-counts unbacked targets.
    effective_loras = _count_backed_lora_modules(
        lora_weights,
        safetensor_keys_seen,
        _merge_model_class_name,
        _merge_tie_word_embeddings,
        count_packed_mxfp4 = _count_packed_mxfp4,
    )

    if effective_loras != n_saved_modules:
        raise RuntimeError(
            f"Unsloth: Saving LoRA finetune failed since # of LoRAs = {effective_loras} "\
            f"does not match # of saved modules = {n_saved_modules}. Please file a bug report!"
        )
    pass

    if _MOE_MERGE_STATE["fallback"] > 0:  # #5410: never claim success on a partial merge
        err = _MOE_MERGE_STATE.get("first_error") or {}
        raise RuntimeError(
            "Unsloth: MoE LoRA merge fell back to the base weight on "
            f"{_MOE_MERGE_STATE['fallback']} per-expert tensor(s) "
            f"(of {_MOE_MERGE_STATE['attempted']} attempted, {_MOE_MERGE_STATE['applied']} applied). "
            "The merged checkpoint would be missing the expert LoRA delta. "
            f"First failure: role={err.get('role')} expert={err.get('expert_idx')} "
            f"reason={err.get('reason')} lora_A={err.get('lora_A_shape')} "
            f"lora_B={err.get('lora_B_shape')} per_expert_W={err.get('per_expert_W')}. "
            "This usually means an unrecognised PEFT/Transformers MoE LoRA layout. "
            "Please file a bug at https://github.com/unslothai/unsloth-zoo/issues "
            "with these shapes."
        )
    if _MOE_MERGE_STATE["attempted"] > 0:
        print(
            f"Unsloth: MoE LoRA merge applied to "
            f"{_MOE_MERGE_STATE['applied']}/{_MOE_MERGE_STATE['attempted']} "
            "per-expert tensors."
        )

    # Stale weights from an earlier export would load instead; never touch an in-place source.
    if not push_to_hub and os.path.isdir(save_directory) and not (
        is_local_path and os.path.isdir(model_name) and os.path.samefile(model_name, save_directory)
    ):
        _remove_previous_export_weights(save_directory, final_safetensors_list)
    elif push_to_hub and hf_api is not None:
        _remove_previous_remote_weights(hf_api, repo_id, final_safetensors_list)

    if _stand_in_folder is not None: _stand_in_folder.cleanup()
    if temp_file is not None:
        try: temp_file.cleanup()
        except: pass
    pass
    if push_to_hub and os.path.exists(save_directory):
        try:
            shutil.rmtree(save_directory)
        except Exception as e:
            print(f"Warning: Failed to remove temporary directory {save_directory}: {e}")
    pass
    print(f"Unsloth: Merge process complete. Saved to `{os.path.abspath(save_directory)}`")

    return save_directory
pass

def _cached_file_matching_revision(repo_id, filename, hf_cache_dir, token, revision):
    # Cached blob at revision, matched by content hash (LFS sha256, xet or git); else None.
    from huggingface_hub import HfApi
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        from huggingface_hub.file_download import repo_folder_name
        blobs = os.path.join(
            hf_cache_dir or HF_HUB_CACHE, repo_folder_name(repo_id = repo_id, repo_type = "model"), "blobs",
        )
        if not os.path.isdir(blobs): return None
        infos = HfApi(token = token).get_paths_info(repo_id, [filename], revision = revision)
    except Exception:
        return None
    for info in infos:
        if getattr(info, "path", None) != filename:
            continue
        lfs = getattr(info, "lfs", None)
        expected = {
            getattr(lfs, "sha256", None) if lfs is not None else getattr(info, "blob_id", None),
            getattr(info, "xet_hash", None),
        } - {None, ""}
        for name in expected:
            # A partial download is "<hash>.incomplete", never the bare hash.
            candidate = os.path.join(blobs, name)
            if os.path.isfile(candidate): return candidate
    return None
pass


def _file_sha256(path):
    if not os.path.isfile(path): return None
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _try_copy_all_from_cache(
    repo_id: str,
    filenames_to_check: List[str],
    target_dir_str: str,
    hf_cache_dir: Optional[Path],
    token: Optional[str],
    revision: Optional[str] = None,
    copied: Optional[list] = None,
    defer = None,
    deferred: Optional[dict] = None,
) -> bool:
    """Names copied so far are appended to `copied`; names `defer` accepts go into `deferred` as source paths."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    if not hf_cache_dir or not filenames_to_check:
        print("Skipping cache check: No cache directory or no files specified.")
        return False

    hf_cache_dir_str = str(hf_cache_dir)
    print(f"Checking cache directory for required files...")
    cached_paths_map = {}

    all_found = True
    for filename in filenames_to_check:
        try:
            cached_path_str = hf_hub_download(
                repo_id = repo_id,
                filename = filename,
                local_files_only = True,
                repo_type = "model",
                cache_dir = hf_cache_dir,
                token = token,
                revision = revision,
            )
            cached_paths_map[filename] = Path(cached_path_str)
        except LocalEntryNotFoundError:
            # No snapshot at this commit: reuse the cached main copy if it is the same file.
            cached_path_str = _cached_file_matching_revision(
                repo_id, filename, hf_cache_dir, token, revision,
            ) if revision is not None else None
            if cached_path_str is not None:
                cached_paths_map[filename] = Path(cached_path_str)
                continue
            print(f"Cache check failed: {filename} not found in local cache.")
            all_found = False
            break
        except Exception as check_err:
            print(f"Cache check failed: Error checking for {filename}: {check_err}.")
            all_found = False
            break

    if not all_found:
        print("Not all required files found in cache. Will proceed with downloading.")
        return False

    try:
        os.makedirs(target_dir_str, exist_ok = True)
        if not os.access(target_dir_str, os.W_OK | os.X_OK):
             raise PermissionError(f"No write/execute permission for target directory: {target_dir_str}")
    except Exception as dir_err:
        print(f"Cache copy failed: Could not create or access target directory {target_dir_str}: {dir_err}")
        return False

    all_copied = True
    _deferred_here = []
    for filename, cached_path in ProgressBar(cached_paths_map.items(), desc = f"Unsloth: Copying {len(filenames_to_check)} files from cache to `{target_dir_str}`"):
        try:
            if defer is not None and deferred is not None and defer(filename):
                if not Path(cached_path).is_file():
                    raise FileNotFoundError(f"Source {cached_path} is not a valid file.")
                if not os.access(cached_path, os.R_OK):
                    raise PermissionError(f"No read permission for source file: {cached_path}")
                deferred[filename] = str(cached_path)
                _deferred_here.append(filename)
                continue
            # A subfolder shard (Cosmos3 `transformer/...`) has no parent in the target yet.
            os.makedirs(os.path.dirname(os.path.join(target_dir_str, filename)), exist_ok = True)
            _copy_file_from_source(cached_path, target_dir_str, filename)
            if copied is not None: copied.append(filename)
        except (IOError, PermissionError, FileNotFoundError) as copy_err:
             print(f"Cache copy failed: Error copying {filename} from {cached_path} to {target_dir_str}: {copy_err}")
             all_copied = False; break
        except Exception as e:
            print(f"Cache copy failed: An unexpected error occurred copying {filename}: {e}")
            all_copied = False; break
    pass

    if all_copied:
        print(f"Successfully copied all {len(filenames_to_check)} files from cache to `{target_dir_str}`")
        return True
    else:
        for filename in _deferred_here: deferred.pop(filename, None)
        print("Failed to copy one or more files from cache. Will proceed with downloading.")
        return False
pass

def _copy_file_from_source(src_path: Union[str, Path], target_dir_str: str, filename: str):
    src_path = Path(src_path)
    dst_path = os.path.join(target_dir_str, filename)

    if not src_path.is_file():
        raise FileNotFoundError(f"Source {src_path} is not a valid file.")
    if not os.access(src_path, os.R_OK):
         raise PermissionError(f"No read permission for source file: {src_path}")
    # copy2 onto a read-only dst fails, so stage, os.replace, and add owner-write.
    _staging = None
    try:
        _fd, _staging = tempfile.mkstemp(
            dir = os.path.dirname(dst_path) or os.curdir, prefix = ".unsloth-copy-",
        )
        os.close(_fd)
        shutil.copy2(str(src_path), _staging)
        # Re-export keeps the existing mode; a first copy takes the source's mode, less umask.
        keep_mode(_staging, dst_path, source_mode = stat.S_IMODE(os.stat(_staging).st_mode), add = stat.S_IWUSR)
        os.replace(_staging, dst_path)
    except Exception as e:
        if _staging is not None and os.path.exists(_staging):
            try:
                os.remove(_staging)
            except OSError:
                pass
        raise IOError(f"Failed to copy {src_path} to {dst_path}: {e}") from e
pass

def _get_hf_cache_dir() -> Optional[Path]:
    # Use hf_cache._active_caches: the Hub's cache dir (XDG_CACHE_HOME, HUGGINGFACE_HUB_CACHE).
    from .hf_cache import _active_caches
    _, cache_dir, _ = _active_caches()

    if cache_dir is not None:
        try:
            if cache_dir.is_dir():
                # Need R/W/X for HF's lock files and internal operations
                if os.access(cache_dir, os.R_OK | os.W_OK | os.X_OK):
                    print(f"Found HuggingFace hub cache directory: {cache_dir.resolve()}")
                    return cache_dir.resolve()
                else:
                    print(f"Warning: Found cache directory {cache_dir}, but lack R/W/X permissions. Cannot use cache.")
                    return None
            elif cache_dir.exists():
                 print(f"Warning: Path {cache_dir} exists but is not a directory. Cannot use cache.")
                 return None
        except Exception as e:
            print(f"Warning: Error accessing potential cache path {cache_dir}: {e}.")

    print("No existing and accessible Hugging Face cache directory found.")
    return None
pass


_PUSHING_CODE = \
"""
PushToHubMixin._upload_modified_files(
    PushToHubMixin,
    working_dir = save_directory,
    repo_id = {repo_id!r},
    files_timestamps = files_timestamps,
    commit_message = "Upload Unsloth finetuned model",
    token = token,
    create_pr = False,
    revision = {revision!r},
    commit_description = "Upload Unsloth finetuned model",
)
if {use_temp_file} and temp_file is not None: temp_file.cleanup()
else:
    shutil.rmtree(save_directory)
    os.makedirs(save_directory, exist_ok = True)
if {use_temp_file}:
    temp_file = tempfile.TemporaryDirectory(ignore_cleanup_errors = True)
    save_directory = temp_file.name
files_timestamps = PushToHubMixin._get_files_timestamps(PushToHubMixin, save_directory)
"""

def incremental_save_pretrained(
    save_pretrained,
    low_disk_space_usage = True,
    use_temp_file = True,
    repo_id = "",
    revision = None,
):
    # All Unsloth Zoo code licensed under LGPLv3
    makedir = re.search(r"os\.makedirs\(save_directory.+?\n", save_pretrained)
    assert(makedir is not None)
    span = makedir.span(0)
    save_pretrained = save_pretrained[:span[1]-1] + \
        "; files_timestamps = self._get_files_timestamps(save_directory); temp_file = None;\n" + \
        save_pretrained[span[1]:]
    pass

    if "for shard_file, tensors in filename_to_tensors" not in save_pretrained:
        raise RuntimeError("Unsloth: Failed to find `for shard_file, tensors in filename_to_tensors`")
    for_loop = re.search(
        r"for shard_file, tensors in filename_to_tensors\:"\
        r".*?[\n]{1,}[ ]{4}[a-zA-Z0-9\_\#]",
        save_pretrained,
        flags = re.DOTALL | re.MULTILINE,
    )
    assert(for_loop is not None)

    span = for_loop.span(0)
    for_loop = save_pretrained[max(span[0], span[1]-8) : span[1]-1]
    where = re.search(r"[\n]{1,}", for_loop[::-1]).span(0)[0]
    for_loop = save_pretrained[span[0] : span[1]-where-1]
    spaces = len(re.findall(r"\n([ ]{4,})", for_loop)[0])

    first_newline = for_loop.find("\n") + 1
    for_loop = for_loop.rstrip()

    if low_disk_space_usage:
        new_for_loop = for_loop[:first_newline] + \
            for_loop[first_newline:] + \
            " "*spaces + \
            re.sub(r"[ ]{8,}", "",
                   _PUSHING_CODE.format(
                       repo_id = repo_id,
                       revision = revision,
                       use_temp_file = use_temp_file,
                    ).rstrip()
            ).replace("\n", "\n" + " "*spaces)
    else:
        new_for_loop = for_loop
    pass

    new_for_loop = new_for_loop + \
        "\n" + \
        " "*spaces + \
        "for tensor in shard:\n" + \
        " "*(spaces+4) + \
        "if tensor in DEQUANTIZED_KEYS: shard[tensor] = None\n"

    if low_disk_space_usage:
        new_for_loop = new_for_loop + \
            "\n" + \
            " "*(spaces-4) + \
            f"if {use_temp_file}:\n" + \
            " "*(spaces) + \
            "temp_file = tempfile.TemporaryDirectory(ignore_cleanup_errors = True)\n" + \
            " "*(spaces) + \
            "save_directory = temp_file.name\n" + \
            " "*(spaces) + \
            f"repo_id = '{repo_id}'\n"
    pass
    save_pretrained = save_pretrained.replace(for_loop, new_for_loop)

    if not low_disk_space_usage:
        save_pretrained = save_pretrained.replace(
            "for shard_file, tensors in filename_to_tensors",
            "for shard_file, tensors in ProgressBar(filename_to_tensors, desc = 'Unsloth: Saving ' + str(len(filename_to_tensors)) + ' safetensor(s)')",
            1,
        )
    pass
    return save_pretrained
pass


def normalize_safe_serialization(safe_serialization):
    """`None` is falsy to PEFT and transformers and would write a pickle, so map it to True (unslothai/unsloth#1792)."""
    return True if safe_serialization is None else safe_serialization
pass


def merge_and_dequantize_lora(
    model,
    tokenizer            = None,
    save_directory       = "unsloth_finetuned_merge",
    push_to_hub          = False,
    max_shard_size       = "5GB",
    safe_serialization   = True,
    token                = None,
    private              = False,
    revision             = None,
    output_dtype         = None,
    low_disk_space_usage = False,
    use_temp_file        = False,
    **kwargs,
):
    # All Unsloth Zoo code licensed under LGPLv3

    safe_serialization = normalize_safe_serialization(safe_serialization)

    inner_model = model.base_model.model if isinstance(model, PeftModelForCausalLM) else model
    inner_model = inner_model.base_model if hasattr(model, "base_model") else inner_model

    (
        username, repo_id, hf_api, token,
        output_dtype, element_size,
        lora_weights, state_dict, save_size, free,
        temp_file, save_directory, use_temp_file,
        low_disk_space_usage, max_shard_size_in_bytes,
    ) = prepare_saving(
        model = model,
        save_directory = save_directory,
        push_to_hub = push_to_hub,
        max_shard_size = max_shard_size,
        private = private,
        token = token,
        output_dtype = output_dtype,
        low_disk_space_usage = low_disk_space_usage,
        merge_into_original = False,
        min_size_in_bytes = 100_000_000,
        use_temp_file = use_temp_file,
        safe_serialization = safe_serialization,
    )

    import transformers.modeling_utils
    save_pretrained = inspect.getsource(transformers.modeling_utils.PreTrainedModel.save_pretrained)
    spaces = save_pretrained.find("def")
    save_pretrained = save_pretrained.split("\n")
    save_pretrained = "\n".join(x[spaces:] for x in save_pretrained)

    # transformers 5.x: no anchors, so this is plain save_pretrained; merge_and_unload() first.
    _required_anchors = [
        "state_dict_split = split_torch_state_dict_into_shards",
        "state_dict[tensor].contiguous()",
        "def save_pretrained",
    ]
    if push_to_hub:
        _required_anchors.append("for shard_file, tensors in filename_to_tensors")
    _missing_anchors = [a for a in _required_anchors if a not in save_pretrained]
    if _missing_anchors:
        import transformers as _tx
        warnings.warn(
            "Unsloth: transformers "
            f"{getattr(_tx, '__version__', 'unknown')} rewrote "
            f"PreTrainedModel.save_pretrained -- the source-string "
            f"anchors {_missing_anchors!r} are missing, so the "
            "LoRA-merge-on-save optimization is skipped. Calling "
            "vanilla model.save_pretrained instead; merge LoRA "
            "explicitly (e.g. model.merge_and_unload()) before "
            "saving if you need the merged weights on disk.",
            stacklevel = 2,
        )
        model.save_pretrained(
            save_directory     = save_directory,
            push_to_hub        = push_to_hub,
            max_shard_size     = max_shard_size,
            safe_serialization = safe_serialization,
            token              = token,
            private            = private,
            revision           = revision,
        )
        if tokenizer is not None:
            tokenizer.save_pretrained(save_directory = save_directory)
        return

    if push_to_hub:
        save_pretrained = incremental_save_pretrained(
            save_pretrained = save_pretrained,
            low_disk_space_usage = low_disk_space_usage,
            use_temp_file = use_temp_file,
            repo_id = repo_id,
            revision = revision,
        )
    pass

    functions = dir(transformers.modeling_utils)
    exec(f"from transformers.modeling_utils import ({', '.join(functions)})", locals(), globals())

    replace_state_dict = f"""
    DEQUANTIZED_KEYS = []

    def merge_lora_weights(state_dict, name):
        x = state_dict[name]
        if type(x) is LoraStats:
            DEQUANTIZED_KEYS.append(name)
            with _swapped_resident(x.module):
                W = dequantize_module_weight(x.module)
            if x.fan_in_fan_out and not isinstance(x.module, Conv1D): W = W.t()
            W = _merge_lora(W, x, name)
            x = _store_merged(W, {str(output_dtype)}, name).to('cpu')
        # Remove memory leak
        state_dict[name] = None
        return x
    pass
    state_dict_split = split_state_dict_into_shards_factory(
        state_dict,
        max_shard_size   = {max_shard_size_in_bytes},
        filename_pattern = filename_pattern,
        get_storage_size = functools.partial(get_torch_storage_size_new, element_size = {element_size}),
        get_storage_id   = get_torch_storage_id_new,
    )
    """
    left  = save_pretrained.find("state_dict_split = split_torch_state_dict_into_shards")
    if left == -1: raise RuntimeError("Unsloth: Failed to find `state_dict_split`")
    right = save_pretrained.find(")", left) + 1
    save_pretrained = save_pretrained[:left] + replace_state_dict + save_pretrained[right:]

    if "state_dict[tensor].contiguous()" not in save_pretrained:
        raise RuntimeError("Unsloth: Failed to find `state_dict[tensor].contiguous()`")
    save_pretrained = save_pretrained.replace(
        "state_dict[tensor].contiguous()",
        "merge_lora_weights(state_dict, tensor).contiguous()",
        1,
    )

    if "def save_pretrained" not in save_pretrained:
        raise RuntimeError("Unsloth: Failed to find `def save_pretrained`")
    save_pretrained = save_pretrained.replace(
        "def save_pretrained",
        "def save_pretrained_dequantized",
        1,
    )

    functions = {}
    exec(save_pretrained, globals(), functions)
    save_pretrained_dequantized = functions["save_pretrained_dequantized"]
    save_pretrained_dequantized = torch.inference_mode(save_pretrained_dequantized)

    files_timestamps = PushToHubMixin._get_files_timestamps(
        PushToHubMixin,
        save_directory,
    )
    save_pretrained_dequantized(
        inner_model,
        save_directory     = save_directory,
        push_to_hub        = False,
        max_shard_size     = max_shard_size_in_bytes,
        safe_serialization = safe_serialization,
        token              = token,
        private            = private,
        state_dict         = state_dict,
        **kwargs,
    )

    if tokenizer is not None: tokenizer.save_pretrained(save_directory = save_directory,)

    if push_to_hub:
        commit = PushToHubMixin._upload_modified_files(
            PushToHubMixin,
            working_dir = save_directory,
            repo_id = repo_id,
            files_timestamps = files_timestamps,
            commit_message = "Upload Unsloth finetuned model",
            token = token,
            create_pr = False,
            revision = revision,
            commit_description = "Upload Unsloth finetuned model",
        )
        print(f"Unsloth: Uploaded model to https://huggingface.co/{repo_id}")
        return commit
    pass
    if temp_file is not None:
        try: temp_file.cleanup()
        except: pass
    pass
pass

def get_original_model_id(local_path: str):
    import json
    import os

    config_path = os.path.join(local_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding = "utf-8") as f:
            config = json.load(f)

        # Loading with AutoConfig rewrites _name_or_path to the local path, so this may be a local path.
        if "_name_or_path" in config:
            return config["_name_or_path"]

    config_path = os.path.join(local_path, "adapter_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding = "utf-8") as f:
            config = json.load(f)

        if "base_model_name_or_path" in config:
            return config["base_model_name_or_path"]

    return None
pass

def _renamings_to_conversion_mapping(transforms):
    """A converter that splits, concatenates or permutes has no meaning as a key substitution, so it is skipped."""
    mapping = {}
    for transform in transforms or ():
        sources = getattr(transform, "source_patterns", None)
        targets = getattr(transform, "target_patterns", None)
        if getattr(transform, "operations", None):
            continue
        if not isinstance(sources, (list, tuple)) or len(sources) != 1: continue
        if not isinstance(targets, (list, tuple)) or len(targets) != 1: continue
        source, target = sources[0], targets[0]
        if not isinstance(source, str) or not isinstance(target, str): continue
        if "\\" in target:      # backreference: not a literal prefix
            continue
        mapping.setdefault(source, target)
    return mapping
pass


# Class being merged, by name: a same-named remote class from another model must not lend its renames.
_MERGE_MODEL_CLASSES = {}


class _MergeModelName(str):
    """Keep the checkpoint mapping local to this export, including across shards."""
    def __new__(cls, model):
        name = super().__new__(cls, type(model).__name__)
        name.model_class = type(model)
        name.mapping = _get_checkpoint_conversion_mapping(name)
        name.submodel_renames = _add_submodel_renames(name.mapping, model)
        name.loader_names = _LoaderNames(model)
        return name


class _LoaderNames:
    """Which layers Transformers fills from a tensor of the file: one by another name, or several cut from its rows (qkv)."""
    def __init__(self, model):
        self.places, self.renames, self.converters, self.config = {}, [], [], getattr(model, "config", None)
        self.modules = dict(model.named_modules())
        try:
            from transformers.conversion_mapping import get_model_conversion_mapping
            from transformers.core_model_loading import WeightConverter, rename_source_key
            for transform in get_model_conversion_mapping(model):
                if not isinstance(transform, WeightConverter):
                    self.renames.append(transform)
                    continue
                cuts_rows = len(transform.source_patterns) == 1 and all(
                    type(op).__name__ in ("Chunk", "Split", "Interleave", "PermuteForRope")
                    and getattr(op, "dim", 0) == 0 for op in transform.operations)
                self.converters.append(
                    (transform, [op.reverse_op for op in transform.operations[::-1]] if cuts_rows else None))
        except Exception:
            self.renames, self.converters = [], []  # an older Transformers cuts nothing at load
            return
        self.rename, self.prefix = rename_source_key, getattr(model, "base_model_prefix", None) or None
        self.rows = {name : module.out_features for name, module in self.modules.items()
                     if isinstance(getattr(module, "out_features", None), int)}
        self.weights = {f"{name}.weight" : True for name in self.rows}

    def layers_of(self, key):
        """(split or None, names of the layers filled from `key`), or None."""
        if key not in self.places: self.places[key] = self._layers_of(key)
        return self.places[key]

    def _layers_of(self, key):
        name, split, targets = key, None, [""]
        for rename in self.renames: name, _ = rename.rename_source_key(name)
        for converter, operations in self.converters:
            name, source = converter.rename_source_key(name)
            if source is None: continue
            if operations is None: return None
            split, targets = (converter, operations), converter.target_patterns
            break
        name, _ = self.rename(name, [], [], self.prefix, self.weights)
        names = [name.replace(targets[0], target, 1) for target in targets]
        if any(name not in self.weights for name in names):
            names = [f"model.{name}" for name in names]
            if any(name not in self.weights for name in names): return None
        return split, [name[: -len(".weight")] for name in names]

    def fuse(self, split, rows):
        split, operations = split
        rows = dict(zip(split.target_patterns, rows))
        for op in operations:
            rows = op.convert(rows, source_patterns = split.target_patterns, target_patterns = split.source_patterns,
                              config = self.config)
        return next(iter(rows.values()))

    def put_together(self, split, names, parts):
        """One LoRA, or one trained bias, for the fused tensor; None if a part is not a plain LoRA."""
        first = next(part for part in parts if part is not None)
        is_lora = isinstance(first, LoraStats)
        if not is_lora or any(part is not None and part.lora_B_bias is not None for part in parts):
            biases = [getattr(self.modules[name], "bias", None) if is_lora or part is None else part
                      for name, part in zip(names, parts)]
            if any(bias is None or bias.device.type == "meta" or bias.shape != (self.rows[name],)
                   for name, bias in zip(names, biases)): return None
            if not is_lora: return self.fuse(split, [bias.to(first.device) for bias in biases])
        lora_A, lora_B = [], []
        for name, part in zip(names, parts):
            if part is None: continue
            if part.lora_A is None or part.lora_B is None or part.magnitude is not None \
                or part.lora_B.ndim != 2 or part.lora_B.shape[0] != self.rows[name]:
                return None
            B = part.lora_B.to(first.lora_B.device).float() * part.alpha
            lora_A.append(part.lora_A.to(first.lora_A.device).float())
            lora_B.append(self.fuse(split, [B if n == name else B.new_zeros(self.rows[n], B.shape[1]) for n in names]))
        return LoraStats(
            module = None, lora_A = torch.cat(lora_A), lora_B = torch.cat(lora_B, dim = 1), alpha = 1.0,
            parts = tuple(part for part in parts if part is not None),
        )


def _place_by_loader_names(converted, lora_weights, safetensor_keys, model_class_name):
    loader = getattr(model_class_name, "loader_names", None)
    if loader is None or not (loader.renames or loader.converters): return converted
    key_set = {key for key in safetensor_keys if isinstance(key, str)}
    valid_prefixes = _build_valid_prefixes(key_set)
    unplaced = {id(stats) : key for key, stats in converted.items()
                if isinstance(key, str) and not _lora_key_has_backing(key, key_set, valid_prefixes = valid_prefixes)}
    if not unplaced: return converted
    for key in sorted(key_set):
        module_key = key.removesuffix(".weight")
        place = loader.layers_of(key) if module_key not in converted else None
        if place is None: continue
        split, names = place
        stats = [lora_weights[name] if name in lora_weights else None for name in names]
        # A LoRA with a tensor of its own (a file that holds both names) stays there.
        if all(part is None for part in stats) or any(part is not None and id(part) not in unplaced for part in stats): continue
        whole = stats[0] if split is None else loader.put_together(split, names, stats)
        if whole is None: continue
        for part in stats:
            if part is not None: del converted[unplaced.pop(id(part))]
        converted[module_key] = whole
    return converted
pass


def _add_submodel_renames(mapping, model):
    renames = {}
    try:
        from transformers import PreTrainedModel
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    except ImportError:
        return renames
    for name, module in model.named_modules():
        if not name or not isinstance(module, PreTrainedModel): continue
        transforms = get_checkpoint_conversion_mapping(type(module).__name__) or \
            get_checkpoint_conversion_mapping(getattr(module.config, "model_type", None))
        for transform in transforms or ():
            prefix = getattr(transform, "prefix_to_remove", None)
            if isinstance(prefix, str) and prefix and not getattr(transform, "model_prefix", ""):
                mapping.setdefault("^" + re.escape(f"{name}.{prefix}"), name)
        for source, target in _renamings_to_conversion_mapping(transforms).items():
            # Only anchored literals, as anything else could hit other parts; `^model(?!...)` is Qwen2.5-Omni's thinker.
            if re.fullmatch(r"\^(\w|\\\.)+(\(\?!.*\))?", source):
                renames.setdefault(name, {}).setdefault("^" + re.escape(f"{name}.{target}"), []).append(
                    f"{name}.{_pattern_literal_prefix(source)}")
    return renames
pass


def _place_by_submodel_renames(converted, lora_weights, safetensor_keys, model_class_name, reverse_mapping):
    renames = getattr(model_class_name, "submodel_renames", None)
    if not renames: return converted
    reverse_mapping = {**{pattern : names for of_model in renames.values() for pattern, names in of_model.items()},
                       **reverse_mapping}
    key_set = {key for key in safetensor_keys if isinstance(key, str)}
    valid_prefixes = _build_valid_prefixes(key_set)
    original_of_stats = {id(stats) : original for original, stats in lora_weights.items()}
    for key, stats in list(converted.items()):
        if not isinstance(key, str) or _lora_key_has_backing(key, key_set, valid_prefixes = valid_prefixes): continue
        placed = _reverse_renamed_backed_key(
            original_of_stats.get(id(stats), key), reverse_mapping, key_set, valid_prefixes,
        )
        if placed is None or placed in converted: continue
        del converted[key]
        converted[placed] = stats
    return converted
pass


def _drop_submodel_renames_unless_complete(lora_weights, disk_keys, model_class_name, **kwargs):
    """All or nothing: placing only some LoRAs of a model can hide the rest from the refusal."""
    renames = getattr(model_class_name, "submodel_renames", None)
    if not renames: return
    converted = _convert_lora_keys_to_safetensor_format(lora_weights, disk_keys, model_class_name = model_class_name)
    backed = _backed_lora_keys(converted, disk_keys, **kwargs)
    unplaced = {id(stats) for key, stats in converted.items() if key not in backed
                and stats.lora_A is not None and stats.lora_B is not None and not _lora_adds_nothing(stats)}
    inside = tuple(f"{name}." for name in renames)
    if any(id(stats) in unplaced and isinstance(name, str) and name.startswith(inside)
           for name, stats in lora_weights.items()):
        model_class_name.submodel_renames = {}
pass


def _model_classes_named(model_class_name):
    import sys
    exact = getattr(model_class_name, "model_class", None) or _MERGE_MODEL_CLASSES.get(model_class_name)
    if isinstance(exact, type):
        return [exact]
    classes = []
    try:
        module = __import__("transformers", fromlist = [model_class_name])
        classes.append(getattr(module, model_class_name))
    except Exception:
        pass
    try:
        from transformers.utils import TRANSFORMERS_DYNAMIC_MODULE_NAME as dynamic_prefix
    except Exception:
        dynamic_prefix = "transformers_modules"
    for name, module in list(sys.modules.items()):
        if not name.startswith(dynamic_prefix + "."): continue
        # vars(), not getattr: no lazy-module import side effects.
        model_class = vars(module).get(model_class_name) if module is not None else None
        if isinstance(model_class, type) and model_class not in classes:
            classes.append(model_class)
    return classes
pass


def _registry_checkpoint_conversion_mapping(model_class_name):
    """Not version-gated: a missing registry or entry yields `{}`."""
    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    except Exception:
        return {}
    lookups = [model_class_name]
    for model_class in _model_classes_named(model_class_name):
        model_type = getattr(getattr(model_class, "config_class", None), "model_type", None)
        if isinstance(model_type, str) and model_type and model_type not in lookups:
            lookups.append(model_type)
    for lookup in lookups:
        try:
            transforms = get_checkpoint_conversion_mapping(lookup)
        except Exception:
            continue
        if not transforms: continue
        mapping = _renamings_to_conversion_mapping(transforms)
        if mapping: return mapping
    return {}
pass


# Renames must match _QWEN3_ASR_PACKAGE_KEY_MAPPING, a key_mapping Transformers does not register.
_LOADER_CHECKPOINT_CONVERSION_MAPPINGS = {
    "Qwen3ASRForConditionalGeneration": {
        r"^thinker\.audio_tower\.proj1\.": "model.multi_modal_projector.linear_1.",
        r"^thinker\.audio_tower\.proj2\.": "model.multi_modal_projector.linear_2.",
        r"^thinker\.audio_tower\.": "model.audio_tower.",
        r"^thinker\.model\.": "model.language_model.",
        r"^thinker\.lm_head\.": "lm_head.",
    },
}


def _get_checkpoint_conversion_mapping(model_class_name):
    """Without the Transformers 5 registry fallback, pre-5 flat composite checkpoints fail to merge silently (#5290)."""
    for model_class in _model_classes_named(model_class_name):
        # DeepSeek-V4.1 loads a foreign layout; its renames are stated here for the merge.
        mapping = getattr(model_class, '_unsloth_checkpoint_conversion_mapping', None) or \
            getattr(model_class, '_checkpoint_conversion_mapping', {})
        if mapping:
            return dict(mapping)
    mapping = _registry_checkpoint_conversion_mapping(model_class_name)
    if mapping:
        return mapping
    return dict(_LOADER_CHECKPOINT_CONVERSION_MAPPINGS.get(model_class_name, {}))
pass


def detect_keys_format(keys_to_check, forward_mapping):
    if not forward_mapping:
        return "new"

    count_matches_old_pattern = 0
    count_matches_new_pattern = 0

    old_regex_compiled = [re.compile(p) for p in forward_mapping.keys()]
    new_regex_compiled = [re.compile(r"^" + re.escape(val)) for val in forward_mapping.values()]

    for key in keys_to_check:
        if not isinstance(key, str): continue

        # A key matching both patterns counts as new, so overlaps are not double counted.
        matched_new = any(r.match(key) for r in new_regex_compiled)
        matched_old = any(r.match(key) for r in old_regex_compiled)

        if matched_new:
            count_matches_new_pattern += 1
        elif matched_old:
            count_matches_old_pattern += 1

    if count_matches_new_pattern > 0 and count_matches_old_pattern == 0: return "new"
    if count_matches_old_pattern > 0 and count_matches_new_pattern == 0: return "old"

    if count_matches_new_pattern > count_matches_old_pattern: return "new"
    if count_matches_old_pattern > count_matches_new_pattern: return "old"

    return "new"
pass

def _safetensor_module_key(sf):
    """LoRA module path a .weight key backs; a trailing .linear (Gemma4 ClippableLinear) is stripped."""
    if not isinstance(sf, str) or not sf.endswith(".weight"):
        return None
    module_key = sf[: -len(".weight")]
    if module_key.endswith(".linear"):
        module_key = module_key[: -len(".linear")]
    return module_key
pass

def _build_valid_prefixes(keys_set, count_packed_mxfp4 = True):
    """Parent prefixes of merge-backing tensors, so MoE descendant checks are O(1) and not a scan per key."""
    valid_prefixes = set()
    for s in keys_set:
        if not isinstance(s, str):
            continue
        if s.endswith(".weight"):
            pass
        elif count_packed_mxfp4 and s.endswith("_blocks") and (s[: -len("_blocks")] + "_scales") in keys_set:
            pass
        else:
            continue
        parts = s.split(".")
        for i in range(1, len(parts)):
            valid_prefixes.add(".".join(parts[: i]))
    return valid_prefixes
pass

def _lora_key_has_backing(key, keys_set, count_packed_mxfp4 = True, valid_prefixes = None):
    """Must match what the merge writes; count_packed_mxfp4=False mirrors the native mxfp4 save."""
    if not isinstance(key, str):
        return False
    if (key + ".weight") in keys_set:
        return True
    if (key + ".linear.weight") in keys_set:                 # Gemma4 ClippableLinear
        return True
    if count_packed_mxfp4 and (key + "_blocks") in keys_set and (key + "_scales") in keys_set:
        return True                                          # mxfp4 packed (dequantized on save)
    if ".experts" in key or ".moe" in key:                   # fused / per-expert MoE
        base = key.replace(".base_layer", "")
        # Per-expert Linear MoE (gpt-oss bnb-4bit) is backed by the fused gate_up_proj / down_proj.
        _pe = re.match(r"^(.*\.experts)\.(gate_up_projs|down_projs)\.\d+$", base)
        if _pe is not None:
            _fused = _pe.group(1) + "." + ("gate_up_proj" if _pe.group(2) == "gate_up_projs" else "down_proj")
            if _fused in keys_set:
                return True
            if count_packed_mxfp4 and (_fused + "_blocks") in keys_set and (_fused + "_scales") in keys_set:
                return True
        cands = set()
        # Disk aliases: .moe -> .experts (Gemma4); .mlp.experts -> .block_sparse_moe.experts (legacy Mixtral).
        for b in (
            base,
            base.replace(".moe", ".experts"),
            base.replace(".mlp.experts", ".block_sparse_moe.experts"),
        ):
            cands.add(b)
            # A fused-named key is also backed by its per-expert descendants, which the merge maps onto it.
            for suf in (".gate_up_proj", ".down_proj"):
                if b.endswith(suf):
                    cands.add(b[: -len(suf)])
        for cand in cands:
            if _fused_stack_key(cand, "gate_up_proj", keys_set) or _fused_stack_key(cand, "down_proj", keys_set):
                return True
            if valid_prefixes is not None:
                if cand in valid_prefixes:
                    return True
            else:
                for s in keys_set:
                    if not (isinstance(s, str) and s.startswith(cand + ".")):
                        continue
                    if s.endswith(".weight"):
                        return True
                    if count_packed_mxfp4 and s.endswith("_blocks") and (s[: -len("_blocks")] + "_scales") in keys_set:
                        return True
    return False
pass

def _build_reversed_key_index(safetensor_keys):
    """Returns None unless keys are plain str in a list/tuple/set/frozenset; the caller then scans linearly."""
    if type(safetensor_keys) not in (list, tuple, set, frozenset):
        return None
    keys = safetensor_keys if type(safetensor_keys) in (list, tuple) else list(safetensor_keys)
    index = []
    for position, key in enumerate(keys):
        if type(key) is not str:
            return None
        index.append((key[::-1], position))
    index.sort()
    return index, keys
pass

def _is_key_prefix(prefix, k):
    """Prefix must end a path component, so not "pre_" + "classifier"; "model.*" may land on "*language_model.*"."""
    return prefix.endswith(".") or k.startswith("model.")
pass

def _indexed_prefix_candidates(index, keys, k):
    """Same list, in the same order, as the linear scan in `_infer_prefix_and_remap`."""
    import bisect
    candidates = []
    for suffix in (k + ".weight", k + ".linear.weight"):
        reversed_suffix = suffix[::-1]
        start = end = bisect.bisect_left(index, (reversed_suffix,))
        while end < len(index) and index[end][0].startswith(reversed_suffix):
            end += 1
        for position in sorted(position for _, position in index[start:end]):
            prefix = keys[position][: -len(suffix)]
            if prefix and _is_key_prefix(prefix, k):
                candidates.append(prefix)
    return list(dict.fromkeys(candidates))
pass

def _component_signature(parts):
    """Paths with different component multisets can never vote, so this buckets them apart."""
    return tuple(sorted(p for p in parts if p))
pass

def _infer_prefix_and_remap(lora_weights, safetensor_keys):
    """Remap LoRA keys onto safetensor keys by inferred prefix; None if nothing was remapped."""
    if not safetensor_keys:
        return None

    sf_key_set = set(safetensor_keys)
    valid_prefixes = _build_valid_prefixes(sf_key_set)
    remapped = defaultdict(lora_weights.default_factory)
    changed = False
    inferred_prefixes = []
    unmatched_keys = []
    suffix_index, suffix_index_built = None, False

    for k, v in lora_weights.items():
        if not isinstance(k, str):
            remapped[k] = v
            continue
        # Gemma4 ClippableLinear stores .linear.weight.
        if (k + ".weight") in sf_key_set or (k + ".linear.weight") in sf_key_set:
            remapped[k] = v
            continue
        # Also accept a .linear.weight shard (Gemma4), so a prefix-add onto it is not dropped.
        if not suffix_index_built:
            suffix_index, suffix_index_built = _build_reversed_key_index(safetensor_keys), True
        if suffix_index is not None and type(k) is str:
            candidates = _indexed_prefix_candidates(*suffix_index, k)
        else:
            candidates = list(dict.fromkeys(
                sf_key[: -len(suffix)]
                for suffix in (k + ".weight", k + ".linear.weight")
                for sf_key in safetensor_keys
                if sf_key.endswith(suffix) and sf_key[: -len(suffix)]
                and _is_key_prefix(sf_key[: -len(suffix)], k)
            ))
        if len(candidates) == 1:
            remapped[candidates[0] + k] = v
            inferred_prefixes.append(candidates[0])
            changed = True
        else:
            unmatched_keys.append((k, v))

    if unmatched_keys:
        from collections import Counter as _Counter2
        substitution_votes = _Counter2()
        # Short suffixes are safe to seed: only a reordering of the same path components votes.
        sf_parts_by_suffix = defaultdict(list)
        for sf in safetensor_keys:
            module_key = _safetensor_module_key(sf)   # strips .weight and a trailing .linear
            if module_key is None:
                continue
            sf_parts = module_key.split(".")
            signature = _component_signature(sf_parts)
            for sl in range(1, min(3, len(sf_parts)) + 1):
                sf_parts_by_suffix[(signature, sl, tuple(sf_parts[-sl:]))].append(sf_parts)
        for k, _ in unmatched_keys:
            if not isinstance(k, str):
                continue
            k_parts = k.split(".")
            signature = _component_signature(k_parts)
            seen_sf = set()
            for sl in range(min(3, len(k_parts)), 0, -1):
                for sf_parts in sf_parts_by_suffix.get((signature, sl, tuple(k_parts[-sl:])), ()):
                    sf_id = tuple(sf_parts)
                    if sf_id in seen_sf:        # process each sf once, at its longest match
                        continue
                    seen_sf.add(sf_id)
                    common_suffix_len = sl
                    for i in range(sl + 1, min(len(k_parts), len(sf_parts)) + 1):
                        if k_parts[-i] == sf_parts[-i]:
                            common_suffix_len = i
                        else:
                            break
                    lora_prefix = ".".join(k_parts[: -common_suffix_len]) + "." if common_suffix_len < len(k_parts) else ""
                    sf_prefix = ".".join(sf_parts[: -common_suffix_len]) + "." if common_suffix_len < len(sf_parts) else ""
                    # Multiset guard: only the same components in a different order seed a vote.
                    if (lora_prefix and sf_prefix and lora_prefix != sf_prefix
                            and sorted(p for p in lora_prefix.split(".") if p)
                                == sorted(p for p in sf_prefix.split(".") if p)):
                        substitution_votes[(lora_prefix, sf_prefix)] += 1

        # Claim only a free on-disk target, so an unmatched vision key can't overwrite a language tensor.
        if substitution_votes:
            remaining_unmatched = list(unmatched_keys)
            applied_prefixes = set()
            for (lora_prefix, sf_prefix), _ in substitution_votes.most_common():
                if lora_prefix in applied_prefixes:
                    continue
                if sorted(p for p in lora_prefix.split(".") if p) != \
                   sorted(p for p in sf_prefix.split(".") if p):
                    continue
                applied_prefixes.add(lora_prefix)
                still_unmatched = []
                for k, v in remaining_unmatched:
                    new_key = sf_prefix + k[len(lora_prefix):] if k.startswith(lora_prefix) else None
                    if new_key is not None and new_key not in remapped and _lora_key_has_backing(new_key, sf_key_set, valid_prefixes = valid_prefixes):
                        remapped[new_key] = v
                        inferred_prefixes.append(sf_prefix)
                        changed = True
                    else:
                        still_unmatched.append((k, v))
                remaining_unmatched = still_unmatched
            unmatched_keys = remaining_unmatched

    from collections import Counter as _Counter
    common_prefix = _Counter(inferred_prefixes).most_common(1)[0][0] if inferred_prefixes else None

    # Strip only generic wrappers: stripping vision_tower could merge an adapter onto a language tensor.
    if unmatched_keys:
        _WRAPPER_COMPONENTS = {"model", "base_model", "module"}
        still_unmatched = []
        for k, v in unmatched_keys:
            target = None
            if isinstance(k, str):
                parts = k.split(".")
                for i in range(1, len(parts)):
                    if any(p not in _WRAPPER_COMPONENTS for p in parts[: i]):
                        break
                    cand = ".".join(parts[i:])
                    if cand not in remapped and _lora_key_has_backing(cand, sf_key_set, valid_prefixes = valid_prefixes):
                        target = cand
                        break
            if target is not None:
                remapped[target] = v
                changed = True
            else:
                still_unmatched.append((k, v))
        unmatched_keys = still_unmatched

    if not changed:
        return None

    # Prefix only onto a real backing tensor, so the merge skips unbacked targets.
    for k, v in unmatched_keys:
        if (
            common_prefix is not None and isinstance(k, str)
            and (common_prefix + k) not in remapped
            and _lora_key_has_backing(common_prefix + k, sf_key_set, valid_prefixes = valid_prefixes)
        ):
            remapped[common_prefix + k] = v
        else:
            remapped[k] = v

    return remapped


def _convert_lora_keys_to_safetensor_format(
    lora_weights,
    safetensor_keys,     # keys from the CURRENT shard only
    model_class_name="PreTrainedModel"
):
    import re

    if model_class_name.startswith("Qwen3_5"):
        nested = [m for m in map(_NESTED_QWEN3_5_NAME.match, safetensor_keys) if m]
        usual = [_usual_qwen3_5_name(key) for key in safetensor_keys]
        # With both names of a tensor in the file, the LoRA belongs to the usual one.
        if nested and len(set(usual)) == len(set(safetensor_keys)):
            # Expert LoRAs find no prefix in a shard without another LoRA target, so match by the usual names.
            in_file = {f"model.{m.string[m.end():].partition('.')[0]}." : m[0] for m in nested}
            converted = _convert_lora_keys_to_safetensor_format(
                lora_weights, usual, model_class_name,
            )
            def name_in_file(key):
                prefix = next((p for p in in_file if isinstance(key, str) and key.startswith(p)), None)
                return key if prefix is None else in_file[prefix] + key[len("model."):]
            return defaultdict(converted.default_factory, {name_in_file(k): v for k, v in converted.items()})

    forward_mapping = (model_class_name.mapping if isinstance(model_class_name, _MergeModelName)
                       else _get_checkpoint_conversion_mapping(model_class_name))

    if not forward_mapping:
        remapped = _infer_prefix_and_remap(lora_weights, safetensor_keys)
        if remapped is None:
            remapped = defaultdict(lora_weights.default_factory, lora_weights)
        placed = _place_by_submodel_renames(remapped, lora_weights, safetensor_keys, model_class_name, {})
        return _place_by_loader_names(placed, lora_weights, safetensor_keys, model_class_name)

    # Keep every source per target: `hunyuan_vl` maps `^model\.vit` and `^vit` onto `model.vision_tower`.
    reverse_mapping = collections.OrderedDict()
    for pattern, replacement in forward_mapping.items():
        literal = _pattern_literal_prefix(pattern)
        if not literal: continue
        reverse_mapping.setdefault(replacement, []).append(literal)
    lora_key_format_assumed = "new"
    shard_key_format = detect_keys_format(safetensor_keys, forward_mapping)

    converted_lora_weights_output = defaultdict(lora_weights.default_factory)
    conversion_applied_count = 0
    mapped_from_original = {}
    shard_key_set = {key for key in safetensor_keys if isinstance(key, str)}
    shard_valid_prefixes = _build_valid_prefixes(shard_key_set)

    for lora_key_module_name, lora_stats in lora_weights.items():
        if not isinstance(lora_key_module_name, str):
            converted_lora_weights_output[lora_key_module_name] = lora_stats
            continue

        converted_key_for_lookup = lora_key_module_name
        applied_conversion_for_this_key = False

        if lora_key_format_assumed == "new" and shard_key_format == "old":
            # With several sources, prefer one the shard backs; the first match may be a prefix it does not use.
            backed_key = _reverse_renamed_backed_key(
                converted_key_for_lookup, reverse_mapping, shard_key_set, shard_valid_prefixes,
            )
            fallback_key = None
            if backed_key is None:
                for pattern, literals in reverse_mapping.items():
                    for literal in literals:
                        temp_key, n_replace = re.subn(pattern, literal, converted_key_for_lookup)
                        if n_replace == 0: continue
                        fallback_key = temp_key
                        break
                    if fallback_key is not None: break
            if backed_key is not None or fallback_key is not None:
                converted_key_for_lookup = backed_key if backed_key is not None else fallback_key
                applied_conversion_for_this_key = True

        elif (
            lora_key_format_assumed == "new"
            and not _lora_key_has_backing(converted_key_for_lookup, shard_key_set,
                                          valid_prefixes = shard_valid_prefixes)
        ):
            # detect_keys_format misses unanchored renamings (bailing_hybrid), so "new" may still hold old names.
            backed_key = _reverse_renamed_backed_key(
                converted_key_for_lookup, reverse_mapping, shard_key_set, shard_valid_prefixes,
            )
            if backed_key is not None:
                converted_key_for_lookup = backed_key
                applied_conversion_for_this_key = True

        elif lora_key_format_assumed == "old" and shard_key_format == "new":
            for pattern, replacement in forward_mapping.items():
                temp_key, n_replace = re.subn(pattern, replacement, converted_key_for_lookup)
                if n_replace > 0:
                    converted_key_for_lookup = temp_key
                    applied_conversion_for_this_key = True
                    break

        if applied_conversion_for_this_key:
            conversion_applied_count += 1

        converted_lora_weights_output[converted_key_for_lookup] = lora_stats
        mapped_from_original[lora_key_module_name] = converted_key_for_lookup

    converted_lora_weights_output = _splice_unbacked_with_inference(
        converted_lora_weights_output, mapped_from_original, lora_weights, safetensor_keys,
        key_set = shard_key_set, valid_prefixes = shard_valid_prefixes,
    )
    placed = _place_by_submodel_renames(
        converted_lora_weights_output, lora_weights, safetensor_keys, model_class_name, reverse_mapping,
    )
    return _place_by_loader_names(placed, lora_weights, safetensor_keys, model_class_name)
pass


def _reverse_renamed_backed_key(key, reverse_mapping, key_set, valid_prefixes, max_depth = 3):
    r"""Renamings chain (bailing_hybrid needs two reversals); breadth first, so a single reversal wins."""
    frontier, seen = [key], {key}
    for _ in range(max_depth):
        next_frontier = []
        for current in frontier:
            for pattern, literals in reverse_mapping.items():
                for literal in literals:
                    candidate, n_replace = re.subn(pattern, literal, current)
                    if n_replace == 0:
                        # A target ending in "." (`.self_attn.o_proj.`) needs the tensor suffix.
                        candidate, n_replace = re.subn(pattern, literal, current + ".weight")
                        if n_replace == 0 or not candidate.endswith(".weight"): continue
                        candidate = candidate[: -len(".weight")]
                    if candidate in seen: continue
                    if _lora_key_has_backing(candidate, key_set, valid_prefixes = valid_prefixes):
                        return candidate
                    # Without the model. prefix (DeepSeek-V4.1); transformers adds it at load.
                    head, dot, rest = candidate.partition(".")
                    if dot and head == "model" and rest and \
                            _lora_key_has_backing(rest, key_set, valid_prefixes = valid_prefixes):
                        return rest
                    seen.add(candidate)
                    next_frontier.append(candidate)
        frontier = next_frontier
        if not frontier: break
    return None
pass


def _pattern_literal_prefix(pattern):
    """The literal text a regex matches at its start, or `''` if it has none.

    Zero-width groups are dropped (Qwen2.5-VL renames via a literal behind a lookbehind on
    Transformers 5.4/5.5), and an escape contributes its character: `^backbone\\.` must yield
    `backbone.`, or `model.encoder...` becomes `backboneencoder...` and the adapter is lost.
    """
    if not isinstance(pattern, str): return ""
    text = pattern.lstrip("^")
    while True:
        opener = re.match(r"\(\?(?:<[=!]|[=!])", text)
        if opener is None: break
        depth, closed_at = 0, -1
        for index in range(opener.start(), len(text)):
            if text[index] == "(": depth += 1
            elif text[index] == ")":
                depth -= 1
                if depth == 0:
                    closed_at = index
                    break
        if closed_at < 0: return ""     # unbalanced: refuse to guess at it
        text = text[closed_at + 1 :]
    # A bare `.` stays literal: these patterns use it where a real dot is meant.
    literal, index = [], 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            if index + 1 >= len(text) or text[index + 1].isalnum():
                break               # a class (\d, \w, \b), not a literal
            literal.append(text[index + 1])
            index += 2
            continue
        if char in "([{?*+|$^": break
        literal.append(char)
        index += 1
    return "".join(literal)
pass


def _splice_unbacked_with_inference(converted, mapped_from_original, lora_weights,
                                    safetensor_keys, key_set = None, valid_prefixes = None):
    """Qwen2.5-VL needs both: the mapping or the inference alone can lose a tower."""
    if key_set is None:
        key_set = {key for key in safetensor_keys if isinstance(key, str)}
    if valid_prefixes is None:
        valid_prefixes = _build_valid_prefixes(key_set)

    def has_backing(key):
        return isinstance(key, str) and _lora_key_has_backing(
            key, key_set, valid_prefixes = valid_prefixes,
        )

    unplaced = {
        original : lora_weights[original]
        for original, mapped in mapped_from_original.items() if not has_backing(mapped)
    }
    if not unplaced: return converted

    inferred = _infer_prefix_and_remap(
        defaultdict(lora_weights.default_factory, unplaced), safetensor_keys,
    )
    if inferred is None: return converted

    # `_infer_prefix_and_remap` keeps the LoraStats objects, so identity recovers the original.
    original_of_stats = {id(stats) : original for original, stats in unplaced.items()}
    for inferred_key, stats in inferred.items():
        original = original_of_stats.get(id(stats))
        if original is None or not has_backing(inferred_key): continue
        mapped = mapped_from_original[original]
        if inferred_key == mapped: continue
        if inferred_key in converted and converted[inferred_key] is not stats: continue
        if converted.get(mapped) is stats: converted.pop(mapped, None)
        converted[inferred_key] = stats
    return converted
pass

def _count_backed_lora_modules(lora_weights, safetensor_keys_seen, model_class_name, tie_word_embeddings, count_packed_mxfp4 = True):
    """Must mirror the merge loop's key resolution, so the count equals what the merge writes."""
    converted = _convert_lora_keys_to_safetensor_format(
        lora_weights, safetensor_keys_seen, model_class_name = model_class_name,
    )
    return len(_backed_lora_keys(converted, safetensor_keys_seen, tie_word_embeddings,
                                 count_packed_mxfp4 = count_packed_mxfp4))
pass


def _backed_lora_keys(converted, safetensor_keys_seen, tie_word_embeddings,
                      count_packed_mxfp4 = True):
    """Converted keys the merge can write; the seeding pass shares this so both agree."""
    valid_prefixes = _build_valid_prefixes(safetensor_keys_seen, count_packed_mxfp4 = count_packed_mxfp4)

    def _backed(key):
        if not isinstance(key, str):
            return False
        if getattr(converted[key], "parts", ()): return key in safetensor_keys_seen or f"{key}.weight" in safetensor_keys_seen
        # all backing cases mirror the merge loop via the shared helper.
        if _lora_key_has_backing(key, safetensor_keys_seen, count_packed_mxfp4 = count_packed_mxfp4, valid_prefixes = valid_prefixes):
            return True
        if tie_word_embeddings and key.endswith("lm_head"):
            # Mirror the merge: lm_head folds onto an on-disk embed_tokens only if that embed is not a target.
            for sf in safetensor_keys_seen:
                if not (isinstance(sf, str) and sf.endswith("embed_tokens.weight")):
                    continue
                embed_key = sf[: -len(".weight")]
                if embed_key in converted:           # embed is a target -> lm_head dropped
                    continue
                lm_head_key = embed_key[: -len("embed_tokens")] + "lm_head"
                bridged = lm_head_key[len("model."):] if lm_head_key.startswith("model.") else "model." + lm_head_key
                if key == lm_head_key or key == bridged:
                    return True
        return False

    return {key for key in converted if _backed(key)}
pass


def _unbacked_trained_loras(lora_weights, safetensor_keys_seen, model_class_name,
                            tie_word_embeddings = False, count_packed_mxfp4 = True):
    """{trained LoRA no saved tensor backs: the merged layer it shares a tied weight with, or None}."""
    converted = _convert_lora_keys_to_safetensor_format(
        lora_weights, safetensor_keys_seen, model_class_name = model_class_name,
    )
    backed = _backed_lora_keys(converted, safetensor_keys_seen, tie_word_embeddings,
                               count_packed_mxfp4 = count_packed_mxfp4)
    placed = {id(part) for key in backed for part in (converted[key], *getattr(converted[key], "parts", ()))}
    trained = lambda t: t is not None and (t.device.type == "meta" or bool(t.any()))  # noqa: E731
    lost = sorted(
        key for key, stats in lora_weights.items()
        if isinstance(key, str) and id(stats) not in placed
        and (trained(getattr(stats, "lora_B", None)) or trained(getattr(stats, "lora_B_bias", None)))
    )
    if not lost: return {}
    merged = {_weight_id(stats) : key for key, stats in lora_weights.items() if isinstance(key, str) and id(stats) in placed}
    return {key : merged.get(_weight_id(lora_weights[key]) or key) for key in lost}
pass


def _weight_id(stats):
    module = getattr(stats, "module", None)
    module = getattr(module, "original_module", None) or module
    # Not `.weight`, which decodes a packed GGUF table.
    weight = (getattr(module, "_parameters", None) or {}).get("weight")
    return None if weight is None else id(weight)
pass


def _same_lora(stats, other):
    return stats.alpha == other.alpha and all(
        a is not None and b is not None and a.shape == b.shape and a.device.type != "meta" and torch.equal(a, b.to(a.device))
        for a, b in ((stats.lora_A, other.lora_A), (stats.lora_B, other.lora_B)))
pass


def _trained_loras_without_a_weight(lora_weights, disk_keys, model_class_name, say = False, **kwargs):
    """Without a tower of which the file holds nothing, and without tied layers: one weight holds one training."""
    lost = _unbacked_trained_loras(lora_weights, disk_keys, model_class_name, **kwargs)
    if not lost: return []
    # A file can hold the projector and leave the tower to another repository, as LLaVA does.
    words_of = lambda key: frozenset(re.split(r"[._]", key.lower())) & (_TOWER_WORDS | _PROJECTOR_WORDS)  # noqa: E731
    in_file = {words_of(key) for key in disk_keys if isinstance(key, str)}
    in_towers = frozenset().union(*(words for words in in_file if not words & _PROJECTOR_WORDS))
    in_file = frozenset().union(*in_file)
    def left_out(key):
        words = words_of(key)
        kinds = frozenset().union(*(kind for kind in (_VISION_WORDS, _AUDIO_WORDS) if words & kind))
        held = in_file if words & _PROJECTOR_WORDS else in_towers
        return bool(words) and not (held & kinds if kinds else held)
    tied = [key for key, merged in lost.items() if merged is not None]
    towers = [key for key in lost if key not in tied and left_out(key)]
    if say:
        for key in tied:
            if _same_lora(lora_weights[key], lora_weights[lost[key]]): continue
            print(
                f"Unsloth: the LoRA of `{key}` is not merged, as the layer shares its weight with `{lost[key]}`, whose "
                "training that weight gets. PEFT trains one LoRA for both with ensure_weight_tying = True."
            )
        if towers: print(
            f"Unsloth: the LoRA of {len(towers)} layer(s) is not merged, as the base checkpoint has no weights for them: "
            f"{', '.join(towers[:8])}{', ...' if len(towers) > 8 else ''}. The LoRA saved with model.save_pretrained(...) keeps them."
        )
    return [key for key in lost if key not in tied and key not in towers]
pass


def _lost_lora_message(lost, total_lora_modules, model_class_name, count_packed_mxfp4 = True):
    experts = [key for key in lost if ".experts" in key]
    what = (f"the LoRA on {len(lost)} expert stacks" if len(experts) == len(lost)
            else f"none of the {total_lora_modules} trained LoRA module(s)" if len(lost) == total_lora_modules
            else f"{len(lost)} of {total_lora_modules} trained LoRA module(s)")
    has = "matched a weight" if what.startswith("none") else "has no weight"
    return (
        f"Unsloth: Refusing to write a partially merged model: {what} of {model_class_name} "
        f"(first: `{(experts or lost)[0]}`) {has} in this checkpoint it can be merged into, "
        "so the export would miss that training. "
        + ('save_method = "mxfp4" keeps the packed experts as they are: use save_method = "merged_16bit". '
           if experts and not count_packed_mxfp4 else
           "The checkpoint names those weights in a way Unsloth does not know. Please report it "
           "at https://github.com/unslothai/unsloth-zoo/issues with your model name and `transformers` version. ")
        + "What you can do now: save the LoRA alone with `model.save_pretrained(...)`, or set "
        "UNSLOTH_ALLOW_PARTIAL_LORA_MERGE=1 to write the model without that training."
    )
pass


def _refuse_lost_loras_before_download(lora_weights, names, read_headers, base_model, count_packed_mxfp4):
    if os.environ.get("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE") == "1": return
    model_class_name = _MergeModelName(base_model)
    def lost_with(names):
        names = {re.sub(r"\.(weight_packed|qweight)$", ".weight", name) for name in names}
        _drop_submodel_renames_unless_complete(
            lora_weights, names, model_class_name, tie_word_embeddings = tied, count_packed_mxfp4 = count_packed_mxfp4)
        return _trained_loras_without_a_weight(
            lora_weights, names, model_class_name, tie_word_embeddings = tied, count_packed_mxfp4 = count_packed_mxfp4)
    tied = bool(getattr(base_model.config, "tie_word_embeddings", False))
    if names and not lost_with(names): return
    headers = read_headers()
    names = {name for header in headers or () for name in header if name != "__metadata__"}
    lost = lost_with(names) if names else []
    if not lost: return
    total = sum(getattr(stats, "lora_B", None) is not None for stats in lora_weights.values())
    raise PartialLoraMergeError(_lost_lora_message(lost, total, model_class_name, count_packed_mxfp4) + " Nothing was written.")
pass


class PartialLoraMergeError(RuntimeError):
    """A merge would leave LoRA-bearing modules unmerged, so the export is refused."""
pass


def _lora_target_logical_shape(lora_stats):
    """(out, in) from feature counts: a quantized layer's packed weight.shape would be wrong."""
    module = getattr(lora_stats, "module", None)
    if module is None: return None
    out_features = getattr(module, "out_features", None)
    in_features  = getattr(module, "in_features", None)
    if isinstance(out_features, int) and isinstance(in_features, int):
        return (out_features, in_features)
    weight = getattr(module, "weight", None)
    shape = getattr(weight, "shape", None)
    if shape is None or len(shape) != 2: return None
    return tuple(int(x) for x in shape)
pass


def _prefix_deletion_candidates(key):
    """Never deletes the last two components: they identify the layer, or anything would match."""
    parts = key.split(".")
    limit = max(len(parts) - 2, 0)
    for i in range(limit):
        for j in range(i + 1, limit + 1):
            candidate = ".".join(parts[: i] + parts[j :])
            lora_prefix = ".".join(parts[: j]) + "."
            disk_prefix = (".".join(parts[: i]) + ".") if i else ""
            yield candidate, lora_prefix, disk_prefix
pass


def _prefix_insertion_candidates(disk_module_shapes, unbacked):
    """Disk modules that are an unbacked key plus one nested prefix component, never at the first or last two components."""
    candidates = defaultdict(list)
    for module in disk_module_shapes:
        parts = module.split(".")
        for i in range(1, len(parts) - 2):
            key = ".".join(parts[: i] + parts[i + 1 :])
            if key not in unbacked: continue
            candidates[key].append(
                (module, ".".join(parts[: i]) + ".", ".".join(parts[: i + 1]) + "."),
            )
    return candidates
pass


def _disk_module_shapes(save_directory, safetensors_list, sources = None):
    """Returns raw keys too (module paths drop biases and mxfp4 pairs); must read every shard."""
    keys, shapes = set(), {}
    for filename in safetensors_list or ():
        path = (sources or {}).get(filename) or os.path.join(save_directory, filename)
        if not os.path.exists(path): continue
        try:
            with safe_open(path, framework = "pt", device = "cpu") as f:
                file_keys = set(f.keys())
                for key in file_keys:
                    keys.add(key)
                    module_key = _safetensor_module_key(key)
                    if module_key is None:
                        # Mxfp4 _blocks (rank 3 only): width is G * B * 2, two 4-bit values per byte.
                        if key.endswith("_blocks") and (key[: -len("_blocks")] + "_scales") in file_keys:
                            packed_key = key[: -len("_blocks")]
                            try:
                                blocks_shape = tuple(f.get_slice(key).get_shape())
                            except Exception:
                                blocks_shape = None
                            if blocks_shape is not None and len(blocks_shape) == 3:
                                shapes[packed_key] = (
                                    blocks_shape[0], blocks_shape[1] * blocks_shape[2] * 2,
                                )
                        continue
                    try:
                        shapes[module_key] = tuple(f.get_slice(key).get_shape())
                    except Exception:
                        shapes[module_key] = None
        except Exception:
            continue
    return keys, shapes
pass


def _lora_adds_nothing(lora_stats):
    """A DoRA magnitude or lora_B bias is not a no-op even when lora_B is all zeros."""
    if lora_stats.magnitude is not None or lora_stats.lora_B_bias is not None: return False
    return lora_stats.lora_B.device.type != "meta" and not bool(lora_stats.lora_B.any())
pass


def _unresolved_lora_targets(lora_weights, disk_keys, disk_module_shapes, model_class_name,
                             tie_word_embeddings = False, count_packed_mxfp4 = True):
    """LoRA targets whose weight is on disk under another prefix (one deleted or inserted component); the count check misses them (#5290)."""
    converted = _convert_lora_keys_to_safetensor_format(
        lora_weights, disk_keys, model_class_name = model_class_name,
    )
    backed = _backed_lora_keys(converted, disk_keys, tie_word_embeddings,
                               count_packed_mxfp4 = count_packed_mxfp4)
    groups = defaultdict(dict)
    insertions = None
    for key, lora_stats in converted.items():
        if not isinstance(key, str) or key in backed: continue
        # A `modules_to_save` weight with no adapter is the seeding pass's job.
        if getattr(lora_stats, "lora_A", None) is None: continue
        if getattr(lora_stats, "lora_B", None) is None: continue
        shape = _lora_target_logical_shape(lora_stats)
        if shape is None: continue
        if insertions is None:
            insertions = _prefix_insertion_candidates(disk_module_shapes, converted.keys() - backed)
        for candidate, lora_prefix, disk_prefix in (*_prefix_deletion_candidates(key), *insertions.get(key, ())):
            disk_shape = disk_module_shapes.get(candidate)
            if disk_shape is None or tuple(disk_shape) != shape: continue
            # Already a resolved module's target: a dimension coincidence, not a missed bridge.
            if candidate in backed: continue
            if _lora_adds_nothing(lora_stats): break
            groups[(lora_prefix, disk_prefix)][key] = candidate
            break
    # A rewrite aliasing two modules onto one tensor is a coincidence, not a missed bridge.
    return {
        prefixes : claimed for prefixes, claimed in groups.items()
        if len(set(claimed.values())) == len(claimed)
    }
pass


_TOWER_WORDS = frozenset((
    "vision", "visual", "vit", "clip", "siglip", "image", "img", "audio", "speech", "whisper",
    "encoder", "tower", "projector", "mm", "multimodal", "merger", "patch",
))


_VISION_WORDS = frozenset(("vision", "visual", "vit", "clip", "siglip", "image", "img", "merger", "patch"))
_AUDIO_WORDS = frozenset(("audio", "speech", "whisper"))
_PROJECTOR_WORDS = frozenset(("projector", "projection", "merger", "connector", "aligner", "resampler", "qformer", "perceiver", "newline"))


def _tower_words(prefix_parts):
    # Whole name components (`model.vit`, `vision_tower`): a substring test misses `vit` / `clip` towers.
    tokens = re.split(r"[._]", ".".join(prefix_parts).lower())
    return frozenset(token for token in tokens if token in _TOWER_WORDS)
pass


def _renamed_lora_counterparts(lora_weights, disk_keys, disk_module_shapes, model_class_name,
                               tie_word_embeddings = False, count_packed_mxfp4 = True):
    """Finds LoRA weights stored under another prefix, only when no target is placed; omitted towers stay exempt."""
    converted = _convert_lora_keys_to_safetensor_format(
        lora_weights, disk_keys, model_class_name = model_class_name,
    )
    if _backed_lora_keys(converted, disk_keys, tie_word_embeddings,
                         count_packed_mxfp4 = count_packed_mxfp4):
        return {}
    tails = defaultdict(list)
    for module, disk_shape in disk_module_shapes.items():
        parts = module.split(".")
        for i in range(len(parts) - 2):
            tails[".".join(parts[i:])].append((module, tuple(disk_shape)))
    found = {}
    for key, lora_stats in converted.items():
        if not isinstance(key, str): continue
        if getattr(lora_stats, "lora_A", None) is None: continue
        if getattr(lora_stats, "lora_B", None) is None: continue
        shape = _lora_target_logical_shape(lora_stats)
        if shape is None: continue
        parts = key.split(".")
        for i in range(len(parts) - 2):
            towers = _tower_words(parts[:i])
            match = next((
                m for m, sh in tails.get(".".join(parts[i:]), ())
                if sh == shape and _tower_words(m.split(".")[: len(m.split(".")) - len(parts) + i]) == towers
            ), None)
            if match is not None:
                if not _lora_adds_nothing(lora_stats): found[key] = match
                break
    return found
pass


def _format_partial_merge_error(unresolved, model_class_name, total_lora_modules = 0):
    total = sum(len(claimed) for claimed in unresolved.values())
    share = f"{total} of {total_lora_modules}" if total_lora_modules else str(total)
    lines = [
        f"Unsloth: Refusing to write a partially merged model. {share} LoRA module(s) on "
        f"{model_class_name} have no merge target under their own name, but this checkpoint "
        "holds their weights under a different prefix:",
    ]
    for (lora_prefix, disk_prefix), claimed in sorted(
        unresolved.items(), key = lambda item : (-len(item[1]), item[0]),
    ):
        example_lora = sorted(claimed)[0]
        lines.append(
            f"  `{lora_prefix}` in the adapter is `{disk_prefix or '(no prefix)'}` on disk "
            f"({len(claimed)} module(s), for example {example_lora} -> {claimed[example_lora]})"
        )
    lines += [
        "Merging would leave those weights byte-for-byte identical to the base model, so the "
        "export would look trained and would not be.",
        "This is usually a key-resolution bug in Unsloth rather than a problem with your run. "
        "Please report it at https://github.com/unslothai/unsloth-zoo/issues with your model "
        "name, your `transformers` version and this message.",
        "If those modules are a component this export deliberately leaves out, write the "
        "checkpoint anyway with UNSLOTH_ALLOW_PARTIAL_LORA_MERGE=1, knowing they will carry "
        "no training.",
    ]
    return "\n".join(lines)
pass


def _check_lora_merge_is_complete(save_directory, safetensors_list, lora_weights,
                                  model_class_name, tie_word_embeddings = False,
                                  count_packed_mxfp4 = True, disk = None, sources = None):
    """Must run before any staged shard is touched; on a push, config.json and the tokenizer are already uploaded."""
    disk_keys, disk_module_shapes = disk or _disk_module_shapes(save_directory, safetensors_list, sources = sources)
    _drop_submodel_renames_unless_complete(
        lora_weights, disk_keys, model_class_name,
        tie_word_embeddings = tie_word_embeddings, count_packed_mxfp4 = count_packed_mxfp4,
    )
    unresolved = _unresolved_lora_targets(
        lora_weights,
        disk_keys,
        disk_module_shapes,
        model_class_name,
        tie_word_embeddings = tie_word_embeddings,
        count_packed_mxfp4 = count_packed_mxfp4,
    )
    lora_keys = [
        key for key, stats in lora_weights.items()
        if isinstance(key, str)
        and getattr(stats, "lora_A", None) is not None
        and getattr(stats, "lora_B", None) is not None
    ]
    total_lora_modules = len(lora_keys)
    if unresolved:
        # Refuses at any size, since a threshold would hide a small under-merge; an env var overrides the refusal.
        message = _format_partial_merge_error(unresolved, model_class_name, total_lora_modules)
    elif total_lora_modules and disk_keys and _renamed_lora_counterparts(
        lora_weights, disk_keys, disk_module_shapes, model_class_name,
        tie_word_embeddings = tie_word_embeddings, count_packed_mxfp4 = count_packed_mxfp4,
    ):
        # An unseen rename also leaves `unresolved` empty; the export would be the untouched base.
        message = (
            f"Unsloth: Refusing to write a merged model: none of the {total_lora_modules} LoRA module(s) on "
            f"{model_class_name} matched a weight in this checkpoint (e.g. `{lora_keys[0]}`), so the export would be "
            "the untouched base weights. The checkpoint likely names its weights differently from the loaded "
            "model. Please report it at https://github.com/unslothai/unsloth-zoo/issues with your model name, "
            "your `transformers` version and this message. UNSLOTH_ALLOW_PARTIAL_LORA_MERGE=1 writes it anyway."
        )
        unresolved = {("", ""): dict.fromkeys(lora_keys)}
    elif disk_keys and (lost := _trained_loras_without_a_weight(
        lora_weights, disk_keys, model_class_name, say = True,
        tie_word_embeddings = tie_word_embeddings, count_packed_mxfp4 = count_packed_mxfp4,
    )):
        message = _lost_lora_message(lost, total_lora_modules, model_class_name, count_packed_mxfp4)
        unresolved = {("", ""): dict.fromkeys(lost)}
    else:
        return unresolved
    if os.environ.get("UNSLOTH_ALLOW_PARTIAL_LORA_MERGE") == "1":
        print(message)
        return unresolved
    raise PartialLoraMergeError(message)
pass


# Backbone tensors: seeding a tied `lm_head.weight` would put a key in the export with no slot for it.
_NEVER_SEEDED = ("lm_head", "embed_tokens")


def _unbacked_trained_tensors(lora_weights, shard_keys, model_class_name,
                              tie_word_embeddings = False):
    """Trained `modules_to_save` weights with no counterpart in the base checkpoint.

    A sequence-classification head trained on a causal-LM base exists ONLY in memory. The
    shard rewrite overwrites in place, so a key the base never had is never written, and
    `_count_backed_lora_modules` excludes it from both sides of the Step-7 check, so the
    head is dropped with no error and the reload silently builds a random one.

    Scoped to `modules_to_save` on purpose. A LoRA adapter whose target is absent from the
    base (a vision tower under `text_only`) has no trained tensor of its own to lose, and
    the merge is right to skip it.

    "No counterpart" has to mean what the MERGE means by it, not just a literal key miss:
    a tied or prefix-bridged `lm_head` reaches the base through `embed_tokens`, and seeding
    a bare `lm_head.weight` for it puts an unexpected key in the export.
    """
    # An NVFP4 <base>.weight_packed is rewritten to <base>.weight, so it backs that module too.
    shard_keys = set(shard_keys) | {
        k[: -len(_NVFP4_PACKED_SUFFIX)] + ".weight" for k in shard_keys if k.endswith(_NVFP4_PACKED_SUFFIX)
    }
    converted = _convert_lora_keys_to_safetensor_format(
        lora_weights, shard_keys, model_class_name = model_class_name,
    )
    backed = _backed_lora_keys(converted, shard_keys, tie_word_embeddings)
    tensors = {}
    for key, lora_stats in converted.items():
        if not isinstance(key, str) or f"{key}.weight" in shard_keys: continue
        if key in backed or key.rpartition(".")[2] in _NEVER_SEEDED: continue
        module = getattr(lora_stats, "module", None)
        if module is None: continue
        weight = _get_modules_to_save_weight(module)
        if weight is None: continue
        tensors[f"{key}.weight"] = weight
        bias = _get_modules_to_save_weight(module, "bias")
        if bias is not None: tensors[f"{key}.bias"] = bias
    return tensors
pass


def _seed_unbacked_trained_tensors(save_directory, safetensors_list, lora_weights,
                                   model_class_name, output_dtype = None,
                                   tie_word_embeddings = False, sources = None, fetch = None):
    """Must run before the merge loop, so later stages treat the seeded keys as ordinary shard keys."""
    if not safetensors_list: return {}
    sources = {} if sources is None else sources
    shard_keys, sizes = set(), {}
    for filename in safetensors_list:
        path = sources.get(filename) or os.path.join(save_directory, filename)
        if not os.path.exists(path): continue
        with safe_open(path, framework = "pt", device = "cpu") as f:
            shard_keys.update(f.keys())
        sizes[filename] = os.path.getsize(path)
    if not sizes: return {}

    tensors = _unbacked_trained_tensors(lora_weights, shard_keys, model_class_name,
                                        tie_word_embeddings = tie_word_embeddings)
    if not tensors: return {}
    # Merge can't change a seeded key's dtype, so cast here or it stays the lone fp32 tensor.
    if output_dtype is not None:
        tensors = {key : tensor.to(output_dtype) for key, tensor in tensors.items()}

    # Smallest shard, since the rewrite byte-copies everything it does not replace.
    target = min(sizes, key = sizes.get)
    path = os.path.join(save_directory, target)

    # Adding a key rewrites the shard through a temp copy that must fit; refuse rather than drop the head.
    needed = sizes[target] + sum(t.numel() * t.element_size() for t in tensors.values())
    margin = 64 * 1024 * 1024
    try: free_bytes = shutil.disk_usage(save_directory).free
    except OSError: free_bytes = None
    if free_bytes is not None and free_bytes < needed + margin:
        raise RuntimeError(
            f"Unsloth: not enough free disk to write the trained tensor(s) "
            f"{', '.join(sorted(tensors))} into {target} (free={free_bytes}, "
            f"need~={needed + margin}). They exist only in memory, so the export would "
            f"otherwise reload with a randomly initialized head. Free disk space, or point "
            f"the save directory at a larger volume."
        )

    if fetch is not None: fetch(target)
    source = sources.get(target) or path
    with open(source, "rb") as f:
        length_of_header = int.from_bytes(f.read(8), "little")
        header_metadata = json.loads(f.read(length_of_header))
    temp_path = path + ".unsloth_seed_tmp"
    try:
        precreate_private_temp(temp_path, source)  # restricted weights stay private while written
        _stream_rewrite_resized_shard(source, temp_path, header_metadata, length_of_header, tensors)
        # The mode of the shard it replaces, else what a copy of the source would get.
        keep_mode(temp_path, path, source_mode = stat.S_IMODE(os.stat(source).st_mode), add = stat.S_IWUSR)
        os.replace(temp_path, path)
    except Exception:
        if os.path.exists(temp_path): os.remove(temp_path)
        raise
    sources.pop(target, None)
    return {key : target for key in tensors}
pass


def _add_keys_to_index(save_directory, seeded_keys):
    """transformers loads a sharded checkpoint through this map alone, so a key missing from it is never loaded."""
    index_path = Path(save_directory) / "model.safetensors.index.json"
    if not index_path.exists(): return False
    try:
        data = json.loads(index_path.read_text(encoding = "utf-8"))
    except Exception as index_error:
        warnings.warn(f"Unsloth: could not read {index_path} to record "
                      f"{', '.join(sorted(seeded_keys))} ({index_error}); the reload may not "
                      f"find them.")
        return False
    weight_map = data.get("weight_map")
    if not isinstance(weight_map, dict): return False
    changed = False
    for key, filename in seeded_keys.items():
        if weight_map.get(key) != filename:
            weight_map[key] = filename
            changed = True
    if changed:
        index_path.write_text(json.dumps(data, indent = 4), encoding = "utf-8")
    return changed
pass


# Written only with the head's own tensors: advertising absent weights fails silently.
_TRAINED_HEAD_CONFIG_FIELDS = ("id2label", "label2id", "problem_type")


def _has_trained_classifier(model):
    heads = ("score", "classifier", "classification_head")
    return any(name.rsplit(".", 1)[-1] in heads and hasattr(module, "modules_to_save")
               for name, module in model.named_modules())
pass


def _carry_over_trained_head_config(save_directory, model, model_class_name = None):
    """The config comes from the base checkpoint, but a seeded head's architecture and labels do not."""
    config_path = Path(save_directory) / "config.json"
    if not config_path.exists(): return
    trained_config = getattr(model, "config", None)
    if trained_config is None: return
    try:
        data = json.loads(config_path.read_text(encoding = "utf-8"))
    except Exception as config_error:
        warnings.warn(f"Unsloth: could not read {config_path} to record the trained head "
                      f"({config_error}); the exported config may not match it.")
        return

    if model_class_name: data["architectures"] = [model_class_name]
    for field in _TRAINED_HEAD_CONFIG_FIELDS:
        value = getattr(trained_config, field, None)
        if value is None: continue
        # JSON object keys are strings, and transformers reads id2label back through int().
        if field == "id2label":
            value = {str(k) : v for k, v in value.items()}
            data.pop("num_labels", None)  # id2label sets the count
        data[field] = value
    if _has_trained_classifier(model):
        # The head scores the last token that is not this ID, so the base model's ID would score padding.
        pad = getattr(trained_config, "pad_token_id", None)
        text_pads = (getattr(holder, "pad_token_id", None) for holder in _text_configs(trained_config))
        text_pad = next((value for value in text_pads if value is not None), pad)
        for section, value in ((data, text_pad if pad is None else pad), (data.get("text_config"), text_pad)):
            if isinstance(section, dict) and value is not None: section["pad_token_id"] = value
    config_path.write_text(json.dumps(data, indent = 2), encoding = "utf-8")
pass

def find_lora_base_model(model_to_inspect):
    current = model_to_inspect
    if hasattr(current, "base_model"):
        current = current.base_model
    if hasattr(current, "model"):
        current = current.model
    return current
pass

from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HFValidationError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from huggingface_hub.utils import validate_repo_id

try:
    # huggingface_hub >= 1.0 reports a malformed path as HfUriError; older releases have no such class.
    from huggingface_hub.errors import HfUriError
    _HUB_INVALID_ID_ERRORS = (HFValidationError, HfUriError)
except ImportError:
    _HUB_INVALID_ID_ERRORS = (HFValidationError,)

try:
    # DisabledRepoError does not subclass RepositoryNotFoundError, so it must be named here.
    from huggingface_hub.errors import DisabledRepoError
    _HUB_DISABLED_REPO_ERRORS = (DisabledRepoError,)
except ImportError:
    _HUB_DISABLED_REPO_ERRORS = ()

try:
    # LocalEntryNotFoundError subclasses EntryNotFoundError, so it must be caught ahead of the absent set.
    from huggingface_hub.errors import LocalEntryNotFoundError
    _HUB_DOWNLOAD_UNREACHABLE_ERRORS = (LocalEntryNotFoundError,)
except ImportError:
    _HUB_DOWNLOAD_UNREACHABLE_ERRORS = ()

# Recent huggingface_hub refuses to *address* a canonical single segment id:
# `HfFileSystem.resolve_path` answers a plain
#     ValueError("Repository id must be 'namespace/name', got 'gpt2'. ...")
# from an argument check ahead of `parse_hf_uri` and `_repo_and_revision_exist`, so
# it never involves network I/O. Releases without the check list such ids happily,
# and there the network IS reached, so the same catch would swallow a real failure.
#
# Matched on wording, not on the version, because the guard is absent at 0.36.2,
# 1.0.0, 1.5.0, 1.10.0 and 1.15.0 and first appears at 1.16.0: a `major >= 1` test
# would swallow every plain ValueError across 1.0 - 1.15, including one out of a
# live socket, reporting a transport failure as a missing model. The wording is
# byte identical at 1.16.0, 1.20.0, 1.24.0 and 1.25.1 (matched twice there, on
# `namespace/name` and on `Single-segment`) and cannot false positive: a message
# that does not say what the guard says was not raised by the guard.
_SINGLE_SEGMENT_REJECTION = re.compile(r"single[\s\-_]?segment|namespace/name", re.IGNORECASE)

def _hub_addresses_typed_model_uris():
    """Probes what `resolve_path` uses: huggingface_hub 1.15 has `parse_hf_uri` but does not delegate to it."""
    try:
        from huggingface_hub import constants
        if "models/" in tuple(constants.REPO_TYPES_URL_PREFIXES.values()):
            return True
    except Exception:
        pass
    # Only where resolve_path delegates to the URI parser; check the code object, not source.
    try:
        code = HfFileSystem.resolve_path.__code__
        referenced = set(code.co_names)
        for const in code.co_consts:            # nested helpers, e.g. the revision aligner
            if hasattr(const, "co_names"): referenced |= set(const.co_names)
        if "parse_hf_uri" not in referenced: return False
        from huggingface_hub.utils._hf_uris import parse_hf_uri
        parsed = parse_hf_uri("hf://models/namespace/name")
    except Exception:
        return False
    return getattr(parsed, "type", None) == "model" and getattr(parsed, "id", None) == "namespace/name"
pass


def _as_hub_addressed(model_name):
    """Shared so `_is_hub_repo_id` and `_is_single_segment_id_rejection` cannot disagree on the repo id."""
    name = str(model_name)
    explicit_uri = name.startswith("hf://")
    if explicit_uri: name = name[len("hf://"):]
    # Only an explicit hf:// strips the trailing slash: a bare outputs/model/ is a local directory.
    if explicit_uri: name = name.rstrip("/")
    # Bare models/ is usually a local dir; without the parser mapping, stripping would probe another repo.
    if explicit_uri and name.startswith("models/") and _hub_addresses_typed_model_uris():
        name = name[len("models/"):]
    # Split @ only if the part before has at most one slash; otherwise it is part of a path.
    if "@" in name:
        repo_id = name.split("@", 1)[0]
        if repo_id.count("/") <= 1: name = repo_id
    return name
pass


def _hub_repo_and_revision(model_name):
    """An `@` still in the repo id is part of the name, so there is no revision to report."""
    repo_id = _as_hub_addressed(model_name)
    if "@" in repo_id:
        return repo_id, None
    name = str(model_name)
    if name.startswith("hf://"): name = name[len("hf://"):]
    revision = name.partition("@")[2] if "@" in name else ""
    return repo_id, (revision or None)
pass

def _is_single_segment_id_rejection(model_name, e):
    """True only when this huggingface_hub version cannot address a single segment id."""
    if type(e) is not ValueError: return False        # a subclass is a transport failure
    # Count slashes after normalisation: hf://gpt2 is a single-segment id too.
    if _as_hub_addressed(model_name).count("/") != 0: return False
    return bool(_SINGLE_SEGMENT_REJECTION.search(str(e)))
pass

# HfFileSystem.ls raises FileNotFoundError when absent; 429, 5xx, DNS and timeouts propagate.
_HUB_ABSENT_ERRORS = (
    FileNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
    EntryNotFoundError,
    GatedRepoError,
# Invalid repo ids (ValueError subclasses) answer False; other ValueErrors must still raise.
) + _HUB_INVALID_ID_ERRORS + _HUB_DISABLED_REPO_ERRORS

def _is_hub_repo_id(model_name):
    """False for a plain filesystem path; single segment names like `gpt2` are canonical repos and must pass."""
    name = _as_hub_addressed(model_name)
    # ls addresses only namespace/name, so deeper paths or ./ ~/ prefixes are filesystem paths.
    if name.count("/") > 1: return False
    if name.startswith((".", "/", "~")): return False
    if "\\" in name: return False
    try:
        validate_repo_id(name)
    except Exception:
        return False
    return True
pass

def _gated_repo_cause(e):
    """`HfFileSystem.ls` raises FileNotFoundError for a gated repo, with the GatedRepoError in `__cause__`."""
    seen = set()
    while e is not None and id(e) not in seen:
        if isinstance(e, GatedRepoError): return e
        seen.add(id(e))
        e = e.__cause__ or e.__context__
    return None
pass

def _warn_gated_repo(model_name, e):
    warnings.warn(
        f"Unsloth: `{model_name}` is gated on the Hugging Face Hub and the current "
        f"token cannot read it ({type(e).__name__}: {e}). Accept the model terms on "
        f"its Hub page, or pass a token that has access. Falling back to a local copy "
        f"if there is one."
    )
pass

class HubUnreachableError(RuntimeError):
    pass


# By name: huggingface_hub 0.x, 1.x and 2.x raise requests, httpx and httpx2 errors.
_CONNECTION_ERROR_NAMES = frozenset((
    "ConnectionError", "TimeoutError", "gaierror", "Timeout", "ChunkedEncodingError", "TransportError",
))


def _is_hub_outage(e):
    while isinstance(e, (HubUnreachableError,) + _HUB_DOWNLOAD_UNREACHABLE_ERRORS) and e.__cause__ is not None:
        e = e.__cause__
    status = getattr(getattr(e, "response", None), "status_code", None)
    if status is not None: return status == 429 or status >= 500
    return any(cls.__name__ in _CONNECTION_ERROR_NAMES for cls in type(e).__mro__)
pass


def _hub_unreachable_error(model_name, e, action = None, mistaken_for = "a missing model"):
    action = action or f"checking whether `{model_name}` exists"
    return HubUnreachableError(
        f"Unsloth: could not reach the Hugging Face Hub while {action} "
        f"({type(e).__name__}: {e}). This is a connectivity "
        f"or rate limiting problem, not {mistaken_for}. Retry, or pass a local path."
    )
pass

def _index_subfolder_shards(weight_map):
    """Shard names a root index maps into subfolders (e.g. Cosmos3), or None unless all are nested and stay inside."""
    if not isinstance(weight_map, dict) or not weight_map: return None
    shards = {v.replace("\\", "/") for v in weight_map.values() if isinstance(v, str)}
    if len(shards) != len(set(weight_map.values())): return None
    if not all(_shard_name_stays_inside(s) and _has_directory_component(s) for s in shards): return None
    return sorted(shards)


def _hub_index_subfolder_shards(model_name, root_listing, token = None, revision = None):
    """{shard: size} if no root safetensors and the root index maps into subfolders, else {}; transport errors raise"""
    names = {os.path.basename(x["name"]) for x in root_listing}
    if any(n.endswith(".safetensors") for n in names) or "model.safetensors.index.json" not in names:
        return {}
    # `hf://org/repo` and `org/repo@rev` list fine but are not repo ids to hf_hub_download.
    repo_id, address_revision = _hub_repo_and_revision(model_name)
    revision = revision or address_revision
    index_path = hf_hub_download(
        repo_id = repo_id, filename = "model.safetensors.index.json", token = token, revision = revision,
    )
    try:
        with open(index_path, "r", encoding = "utf-8") as f:
            shards = _index_subfolder_shards(json.load(f).get("weight_map"))
    except (OSError, ValueError, AttributeError):
        return {}
    if not shards: return {}
    fs = HfFileSystem(token = token)
    sizes = {}
    for folder in sorted({posixpath.dirname(s) for s in shards}):
        for x in fs.ls(f"{repo_id}/{folder}", detail = True, revision = revision):
            name = f"{folder}/{os.path.basename(x['name'])}"
            if name in shards: sizes[name] = x["size"]
    # A shard the index names but the repo lacks would fail the merge part way.
    return sizes if len(sizes) == len(shards) else {}


def _local_index_subfolder_shards(directory):
    """Shards a local root index maps into subfolders, if the root has no safetensors and all exist, else []."""
    try:
        if any(f.endswith(".safetensors") for f in os.listdir(directory)): return []
        with open(os.path.join(directory, "model.safetensors.index.json"), "r", encoding = "utf-8") as f:
            shards = _index_subfolder_shards(json.load(f).get("weight_map"))
    except (OSError, ValueError, AttributeError):
        return []
    if not shards or not all(os.path.isfile(os.path.join(directory, s)) for s in shards): return []
    return shards


def check_hf_model_exists(model_name, token=None):
    """False only for an absent, inaccessible or safetensors-free repo; transport failures must raise."""
    if not _is_hub_repo_id(model_name): return False
    try:
        file_list = HfFileSystem(token=token).ls(model_name, detail=True)
        if any(x["name"].endswith(".safetensors") for x in file_list): return True
        return bool(_hub_index_subfolder_shards(model_name, file_list, token))
    except _HUB_ABSENT_ERRORS as e:
        # Returns False so a local copy wins; a gated cause is warned about, since the repo is not absent.
        gated = _gated_repo_cause(e)
        if gated is not None: _warn_gated_repo(model_name, gated)
        return False
    except NotImplementedError:
        # NotImplementedError means a namespace or bucket listing, never a transport failure.
        return False
    except ValueError as e:
        # Only the single-segment ValueError means absent; other ValueErrors mean unreachable.
        if _is_single_segment_id_rejection(model_name, e): return False
        raise _hub_unreachable_error(model_name, e) from e
    except Exception as e:
        raise _hub_unreachable_error(model_name, e) from e
pass

def _hub_repo_weights_without_safetensors(model_name, token = None):
    """Weight files of a repo without safetensors; diagnosis only, so None whenever unanswerable."""
    if not _is_hub_repo_id(model_name): return None
    try:
        file_list = HfFileSystem(token = token).ls(model_name, detail = True)
    except Exception:
        return None
    names = [os.path.basename(x["name"]) for x in file_list]
    if any(n.endswith(".safetensors") for n in names): return None
    weights = [n for n in names
               if n.endswith((".bin", ".pt", ".pth", ".h5", ".msgpack", ".gguf"))]
    return weights or None


def check_local_model_exists(model_path):
    """Returns the actual path, matched case-insensitively, or None."""

    def has_safetensors(directory):
        if not os.path.exists(directory) or not os.path.isdir(directory):
            return False
        try:
            for file in os.listdir(directory):
                if file.endswith(".safetensors"):
                    return True
            return bool(_local_index_subfolder_shards(directory))
        except (OSError, PermissionError):
            return False

    def find_case_insensitive_path(target_path):
        if os.path.exists(target_path):
            return target_path

        parts = target_path.split(os.sep)
        current_path = ""

        for i, part in enumerate(parts):
            if i == 0:
                if part == "":
                    current_path = os.sep
                    continue
                elif part == ".":
                    current_path = "."
                else:
                    current_path = part
            else:
                current_path = os.path.join(current_path, part)

            if os.path.exists(current_path):
                continue

            parent_path = os.path.dirname(current_path) if i > 0 else "."
            target_name = os.path.basename(current_path).lower()

            if not os.path.exists(parent_path):
                return None

            try:
                found_match = False
                for item in os.listdir(parent_path):
                    if item.lower() == target_name:
                        current_path = os.path.join(parent_path, item)
                        found_match = True
                        break

                if not found_match:
                    return None
            except (OSError, PermissionError):
                return None

        return current_path if os.path.exists(current_path) else None

    paths_to_check = []

    paths_to_check.append(model_path)

    case_insensitive_full = find_case_insensitive_path(model_path)
    if case_insensitive_full:
        paths_to_check.append(case_insensitive_full)

    if "/" in model_path:
        model_name = model_path.split("/")[-1]

        paths_to_check.append(model_name)

        try:
            for item in os.listdir("."):
                if item.lower() == model_name.lower():
                    paths_to_check.append(item)
                    break
        except (OSError, PermissionError):
            pass

    seen = set()
    unique_paths = []
    for path in paths_to_check:
        if path and path not in seen:
            seen.add(path)
            unique_paths.append(path)

    for path in unique_paths:
        if has_safetensors(path):
            return os.path.abspath(path)

    # Offline, the cached snapshot is the only copy: every Hub call on this repo id would raise.
    snapshot = _offline_cached_snapshot(model_path)
    # The cache keeps whatever files finished downloading, so a snapshot can be missing shards.
    if snapshot and has_safetensors(snapshot) and _local_snapshot_is_complete(snapshot):
        return snapshot
    return None
pass

def _offline_cached_snapshot(model_name):
    try:
        from huggingface_hub import constants, try_to_load_from_cache
        if not constants.HF_HUB_OFFLINE or not _is_hub_repo_id(model_name): return None
        config_path = try_to_load_from_cache(model_name, "config.json")
        return os.path.dirname(config_path) if isinstance(config_path, str) else None
    except Exception:
        return None
pass

def _is_fp8_quant_config(quant_config):
    """True for dense 8-bit FP8 to dequantize on a 16bit merge; excludes microscaling and sub-8-bit floats."""
    if not isinstance(quant_config, dict):
        return False
    method = str(quant_config.get("quant_method", "")).lower()
    if "fp8" in method and not method.startswith("mx"):
        return True
    # mxfp8 and NVFP4 reuse type float with num_bits 8, so their format markers are excluded first.
    if method == "compressed-tensors":
        fmt = str(quant_config.get("format", "")).lower()
        if "mx" in fmt or "nvfp4" in fmt:
            return False
        if fmt == "float-quantized":
            return True
        for group in (quant_config.get("config_groups") or {}).values():
            weights = group.get("weights") if isinstance(group, dict) else None
            if not isinstance(weights, dict):
                continue
            wfmt = str(weights.get("format", "")).lower()
            if "mx" in wfmt or "nvfp4" in wfmt:
                continue
            try:
                num_bits = int(weights.get("num_bits", 8))
            except (TypeError, ValueError):
                num_bits = 0  # malformed: do not classify as FP8
            if str(weights.get("type", "")).lower() == "float" and num_bits == 8:
                return True
    return False
pass

def _load_quant_config_or_raise(config_path, model_name_or_path):
    """Raises on an unreadable config: assuming unquantized would merge 16bit over quantized weights."""
    try:
        with open(config_path, 'r', encoding = "utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise RuntimeError(
            f"Unsloth: could not read the quantization config of "
            f"`{model_name_or_path}` ({type(e).__name__}: {e}). It exists but cannot "
            f"be parsed, so whether the weights are quantized is unknown. Assuming "
            f"they are not would merge 16bit over quantized weights, and for an "
            f"mxfp4 base it would also pick the in place writer instead of the "
            f"full rewrite, whatever save_method you asked for. Repair or remove "
            f"config.json (or re-download the base) and retry."
        ) from e
pass

def _fp8_block_size_on_disk(model_name_or_path, token = None):
    """(rows, cols) from the base config, else None; guessing from the scale grid is wrong for ragged dims."""
    return _fp8_block_size_of(_fp8_quant_config_on_disk(model_name_or_path, token))
pass

def _fp8_block_size_of(quant):
    block, columns = quant.get("weight_block_size"), None
    if block is None:
        # compressed-tensors names it per group; the loaded config object does not expose the groups.
        for group in (quant.get("config_groups") or {}).values():
            weights = group.get("weights") if isinstance(group, dict) else None
            block = weights.get("block_structure") if isinstance(weights, dict) else None
            if block:
                break
            if isinstance(weights, dict) and weights.get("type") == "int" and weights.get("group_size"):
                columns = columns or (1, weights["group_size"])
    block = block or columns
    if isinstance(block, (list, tuple)) and len(block) == 2:
        try:
            return tuple(int(x) for x in block)
        except (TypeError, ValueError):
            return None
    return None
pass

def _fp8_quant_config_on_disk(model_name_or_path, token = None):
    """The base config.json's fp8 quantization_config, else ModelOpt's hf_quant_config.json, else {}."""
    try:
        is_quantized, quant_type = check_model_quantization_status(model_name_or_path, token)
    except Exception:
        return {}
    if not is_quantized or quant_type != "fp8":
        return {}
    def _read(filename):
        if os.path.isdir(str(model_name_or_path)):
            path = os.path.join(model_name_or_path, filename)
        else:
            from huggingface_hub import hf_hub_download
            repo_id, revision = _hub_repo_and_revision(model_name_or_path)
            path = hf_hub_download(repo_id = repo_id, filename = filename, token = token, revision = revision)
        return _load_quant_config_or_raise(path, model_name_or_path) or {}
    try:
        quant = _read("config.json").get("quantization_config") or _read("hf_quant_config.json")
    except Exception:
        return {}
    return quant if isinstance(quant, dict) else {}
pass

def check_model_quantization_status(model_name_or_path, token=None, local_ok=True):
    """`local_ok = False` asks the Hub even when a local directory has that name; an unreadable config raises."""
    config = None
    if local_ok and os.path.exists(model_name_or_path) and os.path.isdir(model_name_or_path):
        config_path = os.path.join(model_name_or_path, "config.json")
        if os.path.exists(config_path):
            config = _load_quant_config_or_raise(config_path, model_name_or_path)
    else:
        # Fetch and parse stay separate: JSONDecodeError is a ValueError, so one handler would confuse the two.
        from huggingface_hub import hf_hub_download
        # hf_hub_download rejects `hf://org/name` and `org/name@dev`, which would then read as unquantized.
        repo_id, revision = _hub_repo_and_revision(model_name_or_path)
        config_path = None
        try:
            config_path = hf_hub_download(
                repo_id = repo_id,
                filename = "config.json",
                cache_dir = None,
                token = token,
                revision = revision,
            )
        except _HUB_DOWNLOAD_UNREACHABLE_ERRORS as e:
            # Must precede the absent set, which would swallow it via EntryNotFoundError.
            raise _hub_unreachable_error(
                model_name_or_path, e,
                action = f"reading the quantization config of `{model_name_or_path}`",
                mistaken_for = "an unquantized model",
            ) from e
        except _HUB_ABSENT_ERRORS as e:
            # An absent config means unquantized, but a gated repo also lands here and its config is unread, so raise.
            gated = _gated_repo_cause(e)
            if gated is not None:
                _warn_gated_repo(model_name_or_path, gated)
                raise _hub_unreachable_error(
                    model_name_or_path, gated,
                    action = f"reading the quantization config of `{model_name_or_path}`",
                    mistaken_for = "an unquantized model",
                ) from e
        except Exception as e:
            raise _hub_unreachable_error(
                model_name_or_path, e,
                action = f"reading the quantization config of `{model_name_or_path}`",
                mistaken_for = "an unquantized model",
            ) from e

        if config_path is not None:
            config = _load_quant_config_or_raise(config_path, model_name_or_path)

    # ModelOpt FP8 with only hf_quant_config.json is not detected here, so a 16bit merge won't dequantize it.
    if config and "quantization_config" in config:
        quant_config = config["quantization_config"]

        if isinstance(quant_config, dict) and quant_config.get("quant_method") == "mxfp4":
            return (True, "mxfp4")

        elif isinstance(quant_config, dict) and _is_fp8_quant_config(quant_config):
            return (True, "fp8")

        # NVFP4 takes the same dequantize-on-merge rewrite, which unpacks weight_packed.
        elif _is_nvfp4_compressed_tensors_config(quant_config):
            return (True, "fp8")

        # MXFP8: fp8 weights with e8m0 1x32 scales, decoded by the same FP8 rewrite.
        elif _is_mxfp8_compressed_tensors_config(quant_config):
            return (True, "fp8")

        elif _is_int_quantized_config(quant_config):
            return (True, "fp8")

        # LLM.int8: the FP8 rewrite decodes its codes too; reading them as 16bit weights breaks the merge.
        elif isinstance(quant_config, dict) and quant_config.get("load_in_8bit", False):
            return (True, "fp8")

        elif isinstance(quant_config, dict):
            is_quantized = quant_config.get("load_in_4bit", False)
            quant_type = quant_config.get("bnb_4bit_quant_type", None)
            if is_quantized:
                return (True, quant_type if quant_type else "bitsandbytes")

    return (False, None)
pass

def _strip_fp8_suffix(model_name):
    """Uses the last FP8 marker, so an `fp8` inside a path or base name is not mistaken for it."""
    low = str(model_name).rstrip("/\\").lower()
    idx = max(low.rfind("-fp8"), low.rfind("_fp8"))
    # A marker in the parent (models-fp8/lesson) does not name a sibling of lesson.
    if idx <= max(low.rfind("/"), low.rfind("\\")) + 1:
        return None
    return model_name[:idx] or None
pass

def _sibling_content_reads_anonymously(model_name):
    """Gated repos list publicly and hf_hub_download may answer from the cache, so HEAD a file anonymously."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    repo_id, revision = _hub_repo_and_revision(model_name)
    try:
        get_hf_file_metadata(
            hf_hub_url(repo_id, "config.json", revision = revision), token = False,
        )
        return "public"
    except EntryNotFoundError:
        # A missing-file answer to an anonymous reader itself proves anonymous access.
        return "public"
    except (GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError):
        return "restricted"
    except Exception:
        return "unreachable"
pass

def _allow_restricted_fp8_sibling():
    """Off by default so a broad token cannot be aimed at an unrequested repo."""
    return os.environ.get("UNSLOTH_ALLOW_RESTRICTED_FP8_SIBLING") == "1"
pass

def _resolve_fp8_16bit_sibling(model_name, token=None):
    """The existing non-quantized 16bit sibling of an FP8 repo, else None."""
    base = _strip_fp8_suffix(model_name)
    if not base:
        return None
    local_rejected = False
    try:
        local = check_local_model_exists(base)
        if local and not check_model_quantization_status(local)[0]:
            return local
    except RuntimeError:
        # An unusable local candidate says nothing about the Hub, so keep looking.
        local_rejected = True
    except Exception:
        return None
    # No credentials unless opted in: a broader token could fold in weights the requester cannot reach.
    opted_in = _allow_restricted_fp8_sibling()
    sibling_token = token if opted_in else False
    try:
        # Pass local_ok only when needed: two-argument stand-ins for this function would break.
        _ask_the_hub = {"local_ok": False} if local_rejected else {}
        if check_hf_model_exists(base, sibling_token):
            # Existence came from a listing, which a gated repo also answers.
            anonymous = "public" if opted_in else _sibling_content_reads_anonymously(base)
            if anonymous == "unreachable":
                raise _hub_unreachable_error(
                    base, RuntimeError("anonymous read failed"),
                    action = f"checking whether `{base}` is readable without a token",
                    mistaken_for = "a missing model",
                )
            if anonymous != "public":
                warnings.warn(
                    f"Unsloth: the 16bit sibling `{base}` of `{model_name}` is gated or "
                    f"private, so reaching it would depend on the current token rather "
                    f"than on what was asked for. Merging onto the FP8 weights instead. "
                    f"Set `UNSLOTH_ALLOW_RESTRICTED_FP8_SIBLING=1` if you have access to "
                    f"both repos and want the 16bit sibling."
                )
                return None
            if not check_model_quantization_status(
                base, sibling_token, **_ask_the_hub,
            )[0]:
                return base
    except RuntimeError as e:
        # Unreachable is not the same as no sibling, so warn; None still works since the merge can dequantize FP8.
        warnings.warn(
            f"Unsloth: could not check the Hugging Face Hub for a 16bit sibling of "
            f"`{model_name}` ({e}). Merging onto the FP8 weights instead."
        )
        return None
    except Exception:
        return None
    return None
pass

# These merge the live PeftModel and read the base directory only to size shards.
_MERGES_FROM_LOADED_WEIGHTS = ("merged_4bit", "forced_merged_4bit")

# The prefix is captured because two shard sets can declare the same total.
_SHARD_NAME = re.compile(r"^(.+)-(\d+)-of-(\d+)\.safetensors$")

_CONSOLIDATED = "consolidated.safetensors"

def _absent_shards(names, is_there):
    """Files the index names but the checkpoint lacks; with none of them there, the index is from another save."""
    absent = sorted(name for name in names if not is_there(name))
    return absent if len(absent) < len(names) else []


_ONE_SAVE = re.compile(r"model(\.[^.]+)?(-\d{5}-of-\d{5})?\.safetensors")

def _files_of_one_save(names, indexed, single_file = "model.safetensors"):
    """The files that were loaded: a stale second save would give wrong tensors or "Bad in-place call"."""
    if single_file in names and single_file not in indexed:
        return [n for n in names if n == single_file or not (indexed or _ONE_SAVE.fullmatch(n))]
    return [n for n in names if n in indexed] or names


def _local_snapshot_is_complete(local_path, *, allow_zero_based = False):
    """An interrupted download can miss shards, and merging it would export a model with missing layers."""
    # Every subfolder shard the root index names is on disk (Cosmos3).
    if _local_index_subfolder_shards(local_path): return True
    indexed = None
    index_path = os.path.join(local_path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        try:
            with open(index_path, encoding = "utf-8") as f:
                weight_map = json.load(f).get("weight_map", {})
            indexed = {os.path.split(v)[-1] for v in weight_map.values()}
        except Exception:
            return False
        if not indexed: return False
        if "model.safetensors" not in indexed and os.path.isfile(os.path.join(local_path, "model.safetensors")): return True
        if not all(os.path.isfile(os.path.join(local_path, name)) for name in indexed):
            return False

    try:
        entries = os.listdir(local_path)
    except OSError:
        return False

    selected = _safetensors_the_merge_would_read(entries, indexed)
    if not _one_snapshot_on_disk(selected):
        # GPT-OSS 20B numbers shards 0..N and writes N (the last number) after "of".
        if not allow_zero_based or not indexed or indexed != {
            f"model-{i:05d}-of-{len(indexed) - 1:05d}.safetensors" for i in range(len(indexed))
        }: return False
    # The merge's own filters can disagree with the index, so check that it would read exactly the indexed files.
    if indexed is not None and set(selected) != indexed:
        return False
    return True
pass

def _safetensors_the_merge_would_read(entries, indexed = None):
    """Must mirror the file selection in the local branch of `merge_and_overwrite_lora`, in the same order."""
    files = [entry for entry in entries if entry.endswith(".safetensors")]
    if any(name != _CONSOLIDATED for name in files):
        files = [name for name in files if name != _CONSOLIDATED]
    return _files_of_one_save(files, indexed or ())

def _one_snapshot_on_disk(files):
    """The merge reads every file here, so a stale second snapshot could silently replace tensors."""
    if not files: return False
    if not _one_whole_shard_set(files): return False
    total = _shard_set_total(files)
    return len(files) == (total if total is not None else 1)

def _shard_set_total(names):
    for name in names:
        match = _SHARD_NAME.match(name)
        if match is not None: return int(match.group(3))
    return None
pass

def _one_whole_shard_set(names):
    """Grouped by prefix and total: `model-00001-of-00002` and `backup-00002-of-00002` are different sets."""
    seen_by_set = {}
    for name in names:
        match = _SHARD_NAME.match(name)
        if match is None: continue
        prefix, part, total = match.group(1), int(match.group(2)), int(match.group(3))
        seen_by_set.setdefault((prefix, total), set()).add(part)
    if not seen_by_set: return True
    if len(seen_by_set) != 1: return False
    (_prefix, total), seen = next(iter(seen_by_set.items()))
    return seen == set(range(1, total + 1))
pass

def _local_base_completes_without_the_hub(quant_type, save_method, local_path):
    """4bit merges never read base weights; FP8 under merged_16bit needs every shard; all else needs the Hub."""
    if save_method in _MERGES_FROM_LOADED_WEIGHTS: return True
    if quant_type == "fp8" and save_method == "merged_16bit":
        return _local_snapshot_is_complete(local_path)
    return False
pass

def determine_base_model_source(model_name, token=None, save_method=None):
    """`save_method` only decides whether a local quantized copy suffices when the Hub is unreachable."""

    # Local is checked first and needs no network, so an unreachable Hub must not fail it.
    local_path = check_local_model_exists(model_name)

    local_is_quantized, local_quant_type = None, None
    local_config_error = None
    if local_path:
        try:
            local_is_quantized, local_quant_type = check_model_quantization_status(local_path)
        except RuntimeError as e:
            # Drop the unreadable local candidate but keep its error, to raise if nothing else answers.
            local_config_error = e
            local_path = None

    if local_path and not local_is_quantized:
        return (local_path, True, "local_unquantized", False, None)

    if local_path and local_is_quantized and local_quant_type == "mxfp4":
        return (local_path, True, "local_mxfp4", True, "mxfp4")

    # An unreachable Hub propagates unless the local weights can finish the save.
    hf_exists = False
    hf_is_quantized, hf_quant_type = None, None
    try:
        hf_exists = check_hf_model_exists(model_name, token)
        if hf_exists:
            # A same-named local directory must not answer for the Hub; pass local_ok only then, as stubs take two arguments.
            _ask_the_hub = {"local_ok": False} if os.path.isdir(str(model_name)) else {}
            hf_is_quantized, hf_quant_type = check_model_quantization_status(
                model_name, token, **_ask_the_hub,
            )
    except RuntimeError:
        if local_path and local_is_quantized and \
            _local_base_completes_without_the_hub(local_quant_type, save_method, local_path):
            return (local_path, True, f"local_{local_quant_type}", True, local_quant_type)
        raise

    if hf_exists and not hf_is_quantized:
        return (model_name, False, "HF_unquantized", False, None)

    if hf_exists and hf_is_quantized:
        return (model_name, False, f"HF_{hf_quant_type}", True, hf_quant_type)

    if local_path and local_is_quantized:
        return (local_path, True, f"local_{local_quant_type}", True, local_quant_type)

    if local_config_error is not None:
        # Returning nothing here would make callers report that the model was not found.
        raise local_config_error
    return (None, False, "", False, None)
pass

def get_memory_stats():
    stats = {}
    import psutil

    cpu_mem = psutil.virtual_memory()
    stats['cpu'] = {
        'total': cpu_mem.total,
        'available': cpu_mem.available,
        'used': cpu_mem.used,
        'percent': cpu_mem.percent,
        'free': cpu_mem.available,
    }

    stats['gpus'] = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            gpu_mem = torch.cuda.mem_get_info(i)
            total = gpu_mem[1]
            free = gpu_mem[0]
            stats['gpus'].append({
                'device_id': i,
                'name': torch.cuda.get_device_name(i),
                'total': total,
                'free': free,
                'used': total - free,
                'percent': ((total - free) / total) * 100 if total > 0 else 0
            })

    return stats
pass

def format_bytes(bytes_value):
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_value < 1024.0:
            return f"{bytes_value:.2f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.2f} PB"
pass

def calculate_combined_score(speed_score, chunk_size):
    chunk_factor = min(1.0, chunk_size / (100 * 1024 * 1024))
    return speed_score * 0.6 + chunk_factor * 10 * 0.4
pass

def _choose_mxfp4_processing_strategy(blocks_tensor, scales_tensor):
    import math

    *prefix_shape, G, B = blocks_tensor.shape
    rows_total = math.prod(prefix_shape) * G

    base_memory_per_row = B * 35 if B else 128 * 35
    input_size = blocks_tensor.numel() + scales_tensor.numel() * 4
    output_size = rows_total * B * 2 * 2
    persistent_memory = input_size + output_size

    GPU_SAFETY_FACTOR = 0.75
    CPU_SAFETY_FACTOR = 0.75

    def calculate_safe_usable_memory(free_memory, safety_factor):
        usable_from_free = free_memory * safety_factor

        return usable_from_free


    def calculate_optimal_chunk_size(safe_usable_memory):
        temp_memory_budget = safe_usable_memory - persistent_memory
        if temp_memory_budget <= 0:
            return None

        max_chunk_from_memory = int(temp_memory_budget // base_memory_per_row)
        optimal_chunk = min(rows_total, max_chunk_from_memory)

        if optimal_chunk < 1024:
            return None

        return optimal_chunk

    stats = get_memory_stats()
    suitable_strategies = []

    for gpu in stats['gpus']:
        safe_usable_memory = calculate_safe_usable_memory(
            free_memory=gpu['free'],
            safety_factor=GPU_SAFETY_FACTOR,
        )
        chunk_size = calculate_optimal_chunk_size(safe_usable_memory)

        if chunk_size:
            temp_memory = min(chunk_size, rows_total) * base_memory_per_row
            total_memory_needed = persistent_memory + temp_memory

            combined_score = calculate_combined_score(3.0, chunk_size)

            suitable_strategies.append({
                'device_type': DEVICE_TYPE_TORCH,
                'device_id': gpu['device_id'],
                'rows_per_chunk': chunk_size,
                'available_memory': gpu['free'] * GPU_SAFETY_FACTOR,
                'total_memory': gpu['total'],
                'safe_usable_memory': safe_usable_memory,
                'needed_memory': total_memory_needed,
                'speed_score': 3.0,
                'efficiency_score': chunk_size,
                'safety_factor': GPU_SAFETY_FACTOR,
                'memory_utilization': total_memory_needed / safe_usable_memory,
                'combined_score': combined_score,
            })

    cpu_safe_usable_memory = calculate_safe_usable_memory(
        free_memory=stats['cpu']['available'],
        safety_factor=CPU_SAFETY_FACTOR,
    )
    cpu_chunk_size = calculate_optimal_chunk_size(cpu_safe_usable_memory)

    if cpu_chunk_size:
        temp_memory = min(cpu_chunk_size, rows_total) * base_memory_per_row
        total_memory_needed = persistent_memory + temp_memory
        combined_score = calculate_combined_score(1.0, cpu_chunk_size)
        suitable_strategies.append({
            'device_type': 'cpu',
            'device_id': None,
            'rows_per_chunk': cpu_chunk_size,
            'available_memory': stats['cpu']['available'] * CPU_SAFETY_FACTOR,
            'total_memory': stats['cpu']['total'],
            'safe_usable_memory': cpu_safe_usable_memory,
            'needed_memory': total_memory_needed,
            'speed_score': 1.0,
            'efficiency_score': cpu_chunk_size,
            'safety_factor': CPU_SAFETY_FACTOR,
            'fragmentation_factor': 1.0,
            'memory_utilization': total_memory_needed / cpu_safe_usable_memory,
            'combined_score': combined_score,
        })

    if suitable_strategies:

        suitable_strategies.sort(key=lambda x: x['combined_score'], reverse=True)

        best = suitable_strategies[0]

        if UNSLOTH_ENABLE_LOGGING:
            logger.info(
                f"[MXFP4] Selected {best['device_type']}:{best['device_id'] or ''} "
                f"with {best['rows_per_chunk']:,} rows per chunk "
                f"(safety factor: {best['safety_factor']:.0%}, "
                f"safe memory utilization: {best['memory_utilization']:.1%}) "
                f"- Need: {format_bytes(best['needed_memory'])}, "
                f"Available: {format_bytes(best['available_memory'])}"
            )

        return (best['device_type'], best['device_id'], best['rows_per_chunk'])

    fallback_options = []

    fallback_options.append({
        'device_type': 'cpu',
        'device_id': None,
        'available': stats['cpu']['available'] * CPU_SAFETY_FACTOR,
        'total_available': stats['cpu']['available']
    })

    for gpu in stats['gpus']:
        fallback_options.append({
            'device_type': DEVICE_TYPE_TORCH,
            'device_id': gpu['device_id'],
            'available': gpu['free'] * GPU_SAFETY_FACTOR,
            'total_available': gpu['free']
        })

    fallback_options.sort(key=lambda x: x['available'], reverse=True)
    best_fallback = fallback_options[0]

    remaining_memory = best_fallback['available'] - persistent_memory
    if remaining_memory > 0:
        fallback_chunk_size = max(1024, min(8192, int(remaining_memory // base_memory_per_row), rows_total))
    else:
        fallback_chunk_size = min(1024, rows_total)

    warnings.warn(
        f"[MXFP4] Insufficient memory for optimal processing on any device. "
        f"Using {best_fallback['device_type']}:{best_fallback['device_id'] or ''} "
        f"with minimal chunks ({fallback_chunk_size:,}). "
        f"Available: {format_bytes(best_fallback['total_available'])}, "
        f"Required: {format_bytes(persistent_memory)}. "
        f"Processing will be slow."
    )

    return (best_fallback['device_type'], best_fallback['device_id'], fallback_chunk_size)
pass

def _resized_layout(header_metadata, res_t, cast_to = None):
    cast_name = _SAFETENSORS_DTYPE_NAMES[cast_to] if cast_to is not None else None
    def _out_dtype(name):
        return cast_name if cast_name is not None and name in ("BF16", "F16") else name
    meta = header_metadata.get("__metadata__", None)
    tensor_keys = [k for k in header_metadata.keys() if k != "__metadata__"]
    tensor_keys.sort(key = lambda k: header_metadata[k]["data_offsets"][0])

    tensor_keys += [k for k in res_t if k not in header_metadata]

    new_header = {}
    if meta is not None:
        new_header["__metadata__"] = meta
    layout = []  # (key, src_off0, src_nbytes, is_resized, cast)
    cursor = 0
    for k in tensor_keys:
        entry = header_metadata.get(k)
        cast = None
        if k in res_t:
            t = res_t[k]
            shape = list(t.shape)
            nbytes = src_nbytes = t.numel() * t.element_size()
            dtype = _out_dtype(entry["dtype"]) if entry is not None else _SAFETENSORS_DTYPE_NAMES[t.dtype]
        else:
            shape = list(entry["shape"])
            o0, o1 = entry["data_offsets"]
            nbytes = src_nbytes = o1 - o0
            dtype = _out_dtype(entry["dtype"])
            if dtype != entry["dtype"]:
                cast = SAFETENSORS_DTYPES[entry["dtype"]]
                nbytes = src_nbytes // torch.tensor([], dtype = cast).element_size() * \
                    torch.tensor([], dtype = cast_to).element_size()
        new_header[k] = {"dtype": dtype, "shape": shape,
                         "data_offsets": [cursor, cursor + nbytes]}
        layout.append((k, entry["data_offsets"][0] if entry is not None else 0, src_nbytes, k in res_t, cast))
        cursor += nbytes

    header_bytes = json.dumps(new_header, separators = (",", ":")).encode("utf-8")
    header_bytes += b" " * ((8 - (len(header_bytes) % 8)) % 8)  # 8-byte align data start
    return new_header, header_bytes, layout
pass


def _stream_rewrite_resized_shard(src_path, dst_path, header_metadata, length_of_header, resized, cast_to = None):
    import struct
    src_data_start = 8 + length_of_header
    # Cast to the header dtype so bytes match the label; an appended key keeps its own dtype.
    res_t = {}
    for k in resized:
        name = header_metadata.get(k, {}).get("dtype")
        tensor = resized[k].detach()
        if name is not None: tensor = tensor.to(cast_to if cast_to is not None and name in ("BF16", "F16") else SAFETENSORS_DTYPES[name])
        res_t[k] = tensor.contiguous().cpu()
    _, header_bytes, layout = _resized_layout(header_metadata, res_t, cast_to)

    CHUNK = 64 * 1024 * 1024
    with open(dst_path, "wb") as out, open(src_path, "rb") as src:
        out.write(struct.pack("<Q", len(header_bytes)))
        out.write(header_bytes)
        for k, src_off0, nbytes, is_resized, cast in layout:
            if is_resized:
                # reshape(-1) so 0-dim scalars (e.g. Gemma-4 audio min/max) view as bytes
                out.write(memoryview(res_t[k].reshape(-1).view(torch.uint8).numpy()))
            elif cast is not None:
                # Bounded chunks, so a multi-GB embedding never sits in RAM at both widths.
                src.seek(src_data_start + src_off0)
                remaining = nbytes
                while remaining > 0:
                    raw = bytearray(src.read(min(CHUNK, remaining)))
                    if not raw:
                        raise RuntimeError(
                            f"Unsloth: unexpected EOF reading {src_path} for tensor {k}")
                    wide = torch.frombuffer(raw, dtype = cast).to(cast_to)
                    out.write(memoryview(wide.view(torch.uint8).numpy()))
                    remaining -= len(raw)
                    del raw, wide
            else:
                src.seek(src_data_start + src_off0)
                remaining = nbytes
                while remaining > 0:
                    chunk = src.read(min(CHUNK, remaining))
                    if not chunk:
                        raise RuntimeError(
                            f"Unsloth: unexpected EOF reading {src_path} for tensor {k}")
                    out.write(chunk)
                    remaining -= len(chunk)
    res_t.clear()
pass


def _grown_tables(header_metadata, vocab_overrides, bias_overrides, stats_of):
    grown = {}
    for key, entry in header_metadata.items():
        if key == "__metadata__" or key in bias_overrides or not key.endswith(".weight") or entry["dtype"] not in ("BF16", "F16", "F32"): continue
        name, old = key[:-len(".weight")], tuple(entry["shape"])
        if len(old) != 2: continue
        stats, live = stats_of(name), vocab_overrides.get(name)
        if stats is None and live is None: continue
        new = _merged_shape(old, live, stats)
        if len(new) == 2 and new[0] > old[0] and new[1] == old[1]:
            grown[key] = torch.empty(new, dtype = SAFETENSORS_DTYPES[entry["dtype"]], device = "meta")
    return grown


def _has_room_for_grown_shard(filename, header_metadata, grown, length_of_header):
    # Without it, the merge goes on as before and says what is missing.
    if os.path.islink(filename): return False
    try: free = shutil.disk_usage(os.path.dirname(os.path.abspath(filename))).free
    except OSError: return True
    return free >= _estimate_resized_shard_bytes(header_metadata, grown, length_of_header) + 64 * 1024 * 1024


def _estimate_resized_shard_bytes(header_metadata, resized, length_of_header):
    total = 0
    for k, entry in header_metadata.items():
        if k == "__metadata__":
            continue
        if k in resized:
            t = resized[k]
            total += t.numel() * t.element_size()
        else:
            o0, o1 = entry["data_offsets"]
            total += o1 - o0
    return total + 8 + length_of_header


def _inplace_rewrite_resized_shard(filename_original, header_metadata, resized):
    # Low-disk fallback: needs no transient second shard on disk, but uses more RAM and is not atomic.
    meta = header_metadata.get("__metadata__", None)
    tensors = {}
    with safe_open(filename_original, framework = "pt", device = "cpu") as f:
        for key in f.keys():
            tensors[key] = resized[key] if key in resized else f.get_tensor(key)
    save_file(tensors, filename_original, metadata = meta)
    tensors.clear()


def _stream_rewrite_resized_shard_and_replace(filename_original, temp_dir, header_metadata, length_of_header, resized, cast_to = None):
    # Needs disk room for a transient copy of the shard; the replace is atomic.
    max_retries = 5
    base_delay  = 0.2  # seconds
    try:
        original_mode = os.stat(filename_original).st_mode
    except OSError:
        original_mode = None

    fd, tmp_path = tempfile.mkstemp(dir=temp_dir, suffix=".safetensors.tmp")
    os.close(fd)

    try:
        _stream_rewrite_resized_shard(
            src_path = filename_original,
            dst_path = tmp_path,
            header_metadata = header_metadata,
            length_of_header = length_of_header,
            resized = resized,
            cast_to = cast_to,
        )
        if original_mode is not None:
            try:
                os.chmod(tmp_path, original_mode)
            except OSError:
                pass

        gc.collect()
        device_empty_cache()

        for attempt in range(max_retries):
            try:
                os.replace(tmp_path, filename_original)
                tmp_path = None
                break
            except OSError as e:
                winerror  = getattr(e, "winerror", None)
                error_msg = str(e).lower()
                is_lock_error = (
                    winerror in {32, 1224}
                    or (
                        winerror == 5 and (
                            "user-mapped" in error_msg
                            or "being used by another process" in error_msg
                            or "sharing violation" in error_msg
                        )
                    )
                    or "user-mapped" in error_msg
                    or "being used by another process" in error_msg
                )
                if is_lock_error and attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)
                    if UNSLOTH_ENABLE_LOGGING:
                        logger.warning(
                            f"[Retry {attempt + 1}/{max_retries}] Windows file lock "
                            f"detected for {filename_original}: {e}. "
                            f"Waiting {delay:.1f}s before retry..."
                        )
                    gc.collect()
                    time.sleep(delay)
                    continue
                if is_lock_error:
                    raise RuntimeError(
                        f"Failed to rewrite {filename_original} after {max_retries} "
                        f"attempts due to Windows file lock. Original shard is intact "
                        f"(atomic replace never committed). "
                        f"Solutions: 1) Restart Unsloth Studio 2) Disable antivirus "
                        f"3) Close File Explorer windows"
                    ) from e
                raise RuntimeError(
                    f"Model merge failed while rewriting {filename_original}: {e}"
                ) from e
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _on_an_ssd(fd):
    """True only where Linux says so: a container's own file system or a network disk stays unknown."""
    try:
        device = os.fstat(fd).st_dev
        disk = os.path.realpath(f"/sys/dev/block/{os.major(device)}:{os.minor(device)}")
        if not os.path.isdir(disk + "/queue"): disk = os.path.dirname(disk)  # a partition
        with open(disk + "/queue/rotational") as f: return f.read().strip() == "0"
    except Exception:
        return False


def _in_page_cache(fd, start, size):
    """Whether nearly all of the range can be read without the disk; False when it cannot be told."""
    try:
        file = os.fstat(fd)
        if os.geteuid() not in (0, file.st_uid): return False  # mincore tells strangers that every page is there
        start -= start % mmap.ALLOCATIONGRANULARITY
        size = min(size, file.st_size - start)
        if size <= 0: return True
        with mmap.mmap(fd, size, flags = mmap.MAP_PRIVATE, prot = mmap.PROT_READ | mmap.PROT_WRITE, offset = start) as view:
            pages = np.zeros(-(-size // mmap.PAGESIZE), dtype = np.uint8)
            first = ctypes.c_char.from_buffer(view)
            failed = ctypes.CDLL(None).mincore(
                ctypes.c_void_p(ctypes.addressof(first)), ctypes.c_size_t(size), ctypes.c_void_p(pages.ctypes.data))
            del first
        return not failed and float((pages & 1).mean()) > 0.9
    except Exception:
        return False


class _SinglePassShardWriter:
    """Streams the source around `mm[a:b] = bytes` writes; a write behind the cursor is still correct."""
    _CHUNK = 64 * 1024 * 1024
    _EARLY = 256 * 1024 * 1024

    def __init__(self, source_path, destination):
        self.source_path = str(source_path)
        self.destination = destination
        self._out = None
        self._staging = None
        self._disk = self._syncing = self._ssd = None
        self._synced = 0
        self._src = open(self.source_path, "rb")
        try:
            self.size = os.fstat(self._src.fileno()).st_size
            self.length_of_header = int.from_bytes(self._src.read(8), "little")
            self.header_metadata = json.loads(self._src.read(self.length_of_header))
            _fd, self._staging = tempfile.mkstemp(
                dir = os.path.dirname(destination) or os.curdir, prefix = ".unsloth-copy-",
            )
            self._out = os.fdopen(_fd, "w+b")
        except BaseException:
            self.close()
            raise
        self._cursor = 0
        self._written = set()
        self._failed = None
        self._kernel_copy = hasattr(os, "copy_file_range")
        self._moves = [(0, self.size, 0)]  # [start, stop) of the new file, and how much earlier the source has it; None: nowhere
        self.grown = {}

    def make_room(self, grown):
        old_start = 8 + self.length_of_header
        for key in grown:
            a, b = self.header_metadata[key]["data_offsets"]
            self.grown[key] = old_start + a, b - a
        self.header_metadata, header, layout = _resized_layout(self.header_metadata, grown)
        self.length_of_header, self._moves = len(header), []
        for key, source, _, resized, _ in layout:
            start, stop = (8 + len(header) + offset for offset in self.header_metadata[key]["data_offsets"])
            self._moves.append((start, stop, None if resized else start - old_start - source))
        self.size = max(stop for _, stop, _ in self._moves)
        self._out.write(len(header).to_bytes(8, "little") + header)
        self._cursor = 8 + len(header)

    def _copy_to(self, end):
        for start, stop, shift in self._moves:
            start, stop = max(start, self._cursor), min(stop, end)
            if start < stop and shift is not None: self._copy_range(start, stop, shift)
        self._cursor = max(self._cursor, end)

    def _copy_range(self, start, end, shift):
        if self._kernel_copy:
            self._out.flush()
            try:
                while start < end:
                    n = os.copy_file_range(self._src.fileno(), self._out.fileno(), end - start, start - shift, start)
                    if n <= 0: break
                    start += n
            except OSError:
                self._kernel_copy = False
        if start < end:
            self._src.seek(start - shift)
            self._out.seek(start)
            remaining = end - start
            while remaining > 0:
                chunk = self._src.read(min(self._CHUNK, remaining))
                if not chunk:
                    raise RuntimeError(f"Unsloth: unexpected EOF reading {self.source_path}")
                self._out.write(chunk)
                remaining -= len(chunk)

    def _sync_early(self):
        if self._cursor - self._synced < self._EARLY or not hasattr(os, "fdatasync"): return
        if self._syncing is not None:
            if not self._syncing.done(): return
            self._syncing.result()  # the kernel reports a failed write once: here, not to the sync in `commit`
        self._synced = self._cursor
        if self._ssd is None: self._ssd = _on_an_ssd(self._out.fileno())
        if not self._ssd and not _in_page_cache(self._src.fileno(), self._cursor, self._EARLY): return
        if self._disk is None:
            from concurrent.futures import ThreadPoolExecutor
            self._disk = ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "unsloth-shard-sync")
        try:
            self._syncing = self._disk.submit(os.fdatasync, self._out.fileno())
        except RuntimeError:
            self._syncing = None  # no thread to be had: `commit` syncs all of it

    def __setitem__(self, index, data):
        if not isinstance(index, slice) or index.step not in (None, 1):
            raise TypeError("Unsloth: a shard write takes a contiguous slice")
        start, stop = index.start, index.stop
        if not isinstance(data, Parts): data = memoryview(data).cast("B")
        if start is None or stop is None or start < 0 or stop > self.size or stop - start != data.nbytes:
            raise IndexError("Unsloth: shard write does not match the tensor's byte slot")
        try:
            self._copy_to(start)
            self._out.seek(start)
            for _, part in data if isinstance(data, Parts) else ((0, data),): self._out.write(part)
            self._cursor = max(self._cursor, stop)
            self._sync_early()
        except Exception as e:
            self._failed = e
            raise
        self._written.add((start, stop))

    def write_grown_rows(self, key, live, chunk = 8192):
        entry, (source, size) = self.header_metadata[key], self.grown[key]
        start, stop = (8 + self.length_of_header + offset for offset in entry["data_offsets"])
        dtype, (rows, cols) = SAFETENSORS_DTYPES[entry["dtype"]], entry["shape"]
        stride = (stop - start) // rows
        try:
            self._copy_to(start)
            self._src.seek(source)
            self._out.seek(start)
            for i in range(0, rows, chunk):
                data = bytearray(min(max(size - i * stride, 0), chunk * stride))
                if self._src.readinto(data) != len(data): raise RuntimeError(f"Unsloth: unexpected EOF reading {self.source_path}")
                part = torch.frombuffer(data, dtype = dtype).view(-1, cols) if data else torch.empty(0, cols, dtype = dtype)
                part = _with_live_vocab_rows(part, live[i : i + chunk])
                self._out.write(memoryview(part.reshape(-1).view(torch.uint8).numpy()))
            self._cursor = max(self._cursor, stop)
            self._sync_early()
        except Exception as e:
            self._failed = e
            raise
        self._written.add((start, stop))

    def read_back(self, start, stop):
        if (start, stop) not in self._written: return None
        self._out.seek(start)
        data = bytearray(stop - start)
        if self._out.readinto(data) != len(data):
            raise RuntimeError(f"Unsloth: unexpected EOF reading {self._staging}")
        return data

    def commit(self):
        # Published after a failed write, the shard would hold a base tensor.
        if self._failed is not None: raise self._failed
        for start, stop, shift in self._moves:
            if shift is None and (start, stop) not in self._written:
                raise RuntimeError(f"Unsloth: a table with new rows was not written to {self.destination}")
        self._copy_to(self.size)
        self._out.flush()
        if self._syncing is not None: self._syncing.result()
        os.fsync(self._out.fileno())
        self._out.close()
        self._src.close()
        shutil.copystat(self.source_path, self._staging)
        st = os.stat(self._staging)
        if self._written:
            os.utime(self._staging, ns = (st.st_atime_ns, time.time_ns()))
        # Re-export keeps the earlier output's mode, else a shard the user restricted to 0600 may become 0644.
        keep_mode(self._staging, self.destination, source_mode = stat.S_IMODE(st.st_mode), add = stat.S_IWUSR)
        os.replace(self._staging, self.destination)
        self._staging = None

    def close(self):
        if self._disk is not None: self._disk.shutdown()  # its sync must not meet a closed file
        for handle in (self._out, self._src):
            if handle is not None:
                try: handle.close()
                except Exception: pass
        if self._staging is not None:
            try: os.remove(self._staging)
            except OSError: pass
            self._staging = None
pass


class _InPlaceShard(mmap.mmap):
    def __init__(self, *args, **kwargs):
        self.length_of_header = int.from_bytes(self[:8], "little")
        self.header_metadata = json.loads(self[8 : 8 + self.length_of_header])
        self._written = set()

    def __setitem__(self, index, data):
        super().__setitem__(index, data)
        self._written.add((index.start, index.stop))

    def read_back(self, start, stop):
        return bytearray(self[start:stop]) if (start, stop) in self._written else None
pass


class _MergedShardReader:
    """Merged tensors read back merged, so a second LoRA on one adds to the first instead of replacing it."""
    def __init__(self, file, writer):
        self._file = file
        self._writer = writer

    def __getattr__(self, name):
        return getattr(self._file, name)

    def get_tensor(self, key):
        entry = self._writer.header_metadata.get(key)
        dtype = None if entry is None else SAFETENSORS_DTYPES.get(entry["dtype"])
        if dtype is not None:
            start, stop = (8 + self._writer.length_of_header + offset for offset in entry["data_offsets"])
            data = self._writer.read_back(start, stop)
            if data:
                return torch.frombuffer(data, dtype = dtype).reshape(entry["shape"])
        return self._file.get_tensor(key)
pass


def _write_tensor_direct_torch(mm, header_metadata, length_of_header, output_key, tensor, output_dtype, required = False):
    """False when it could not write; `required` raises, as a lost expert write exports it without its LoRA."""
    try:
        if output_key not in header_metadata:
            if required: raise RuntimeError(f"Unsloth: {output_key} has no slot in the exported shard")
            return False

        key_metadata = header_metadata[output_key]
        index_L, index_R = key_metadata["data_offsets"]

        index_L += 8 + length_of_header
        index_R += 8 + length_of_header

        expected_size = index_R - index_L

        tensor_formatted = tensor.to(output_dtype).contiguous()
        in_parts = tensor_formatted.is_cuda and isinstance(mm, _SinglePassShardWriter)
        if not in_parts: tensor_formatted = to_ram(tensor_formatted)

        # Not its storage: a table gathered from uneven FSDP2 shards is a view of a buffer with padding rows.
        tensor_bytes = tensor_formatted.nbytes

        if tensor_bytes != expected_size:
            if UNSLOTH_ENABLE_LOGGING:
                logger.warning(f"Size mismatch for {output_key}: expected {expected_size}, got {tensor_bytes}")
            if required: raise RuntimeError(f"Unsloth: {output_key} needs {expected_size} bytes, but its merge has {tensor_bytes}")
            return False

        # Zero-copy: a bytes() copy doubles peak RAM; reshape(-1) as multi-dim assignment errors on some Pythons.
        mm[index_L:index_R] = Parts(tensor_formatted) if in_parts else memoryview(
            tensor_formatted.detach().reshape(-1).view(torch.uint8).numpy())

        del tensor_formatted
        del tensor

        return True

    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Direct tensor write failed for {output_key}: {e}")
        if required: raise
        return False
