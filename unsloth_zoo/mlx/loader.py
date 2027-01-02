# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Lightweight FastLanguageModel for Apple Silicon / MLX.

No GPU deps: uses mlx-lm (text) and mlx-vlm (VLM) instead of unsloth.models
(which pulls in CUDA kernels).
"""

import ast
import contextvars
import copy
import gc
import hashlib
import json
import importlib
import inspect
import io
import math
import os
import traceback
import re
import reprlib
import shutil
import sys
import tempfile
import textwrap
import tokenize
import types
import warnings
import weakref
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from fnmatch import fnmatch
from functools import lru_cache, wraps
from pathlib import Path

from .compile import (
    install_mlx_compile_patches,
    normalize_mlx_patch_mode,
)
from .attention import install_fused_attention, install_quantized_attention
from unsloth_zoo.lora_init_seed import seed_default_lora_init
from .inference import inference_scopes
from .repack import holds_layouts, restore_model
from unsloth_zoo.pillow_gray16 import patch_pillow_gray16
from unsloth_zoo.tokenizers_from_transformers_5 import (
    coerce_list_extra_special_tokens as _coerce_list_extra_special_tokens,
    patch_named_tokenizers_from_transformers_5,
    patch_tokenizers_backend_class,
)
patch_pillow_gray16()

_vlm_model_types_cache = None
_VLM_MODALITY_CONFIG_FIELDS = ("vision_config", "audio_config", "dflash_config")
_SAFE_TEXT_SANITIZE_PATCHED: set[str] = set()
_AUDIO_CONV_SANITIZE_PATCHED: set[str] = set()
_TEXT_ONLY_CALL_PATCHED: set = set()
_MULTIMODAL_STRIP_KEYS = (
    "vision_tower",
    "audio_tower",
    "embed_audio",
    "embed_vision",
    "multi_modal_projector",
    "mm_projector",
)


import threading
_HF_TOKEN_ENV_LOCK = threading.RLock()
_LOAD_WEIGHTS_PATCH_LOCK = threading.RLock()


@contextmanager
def _temporary_hf_token_env(token):
    """Set an explicit HF token in env for the call since mlx-lm and mlx-vlm skip token= on some download paths; persistent HF login state is left alone."""
    if not token or not isinstance(token, str):
        yield
        return

    env_names = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
    with _HF_TOKEN_ENV_LOCK:
        previous = {name: os.environ.get(name) for name in env_names}
        try:
            for name in env_names:
                os.environ[name] = token
            yield
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _is_force_float32_arch(model_type: str) -> bool:
    """Case-insensitive model_type lookup in unsloth_zoo.FORCE_FLOAT32, stripping - and _ before matching; a trailing comma marks an exact-match entry."""
    if not model_type:
        return False
    from unsloth_zoo.model_lists import FORCE_FLOAT32
    def _norm(s: str) -> str:
        return s.lower().replace("-", "").replace("_", "")
    norm_input = _norm(model_type)
    for entry in FORCE_FLOAT32:
        e = entry.lower()
        if e.endswith(","):
            e = e[:-1]
        if _norm(e) == norm_input:
            return True
    return False


_ROUTER_BIAS = re.compile(r"score_correction_bias|expert_bias|router_bias|balancing_biases|\.gate\.bias(_vl)?$")


def _cast_dtype(model, target_dtype):
    """Returns a (name, value) -> dtype rule. Router biases get float32: 16 bits make most of GLM-4.5V's 128 equal."""
    import mlx.core as mx
    casts = getattr(model, "cast_predicate", lambda _: True)

    def cast_dtype(name, value):
        if not mx.issubdtype(value.dtype, mx.floating):
            return value.dtype
        if _ROUTER_BIAS.search(name):
            return mx.float32
        return target_dtype if casts(name) else value.dtype

    return cast_dtype


def _convert_mlx_dtype(model, target_dtype, model_type: str = "", default_dtype: bool = False) -> None:
    """Warns on bf16 to fp16 for FORCE_FLOAT32 archs: fp16's narrower range gives NaN/Infs in training."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_map_with_path
    cast_dtype = _cast_dtype(model, target_dtype)

    needs_cast = False
    has_bf16 = False
    float_elements = float32_elements = float32_tensors = 0
    for k, v in tree_flatten(model.parameters()):
        if not mx.issubdtype(v.dtype, mx.floating):
            continue
        if default_dtype:
            float_elements += v.size
        if v.dtype != cast_dtype(k, v):
            needs_cast = True
            if v.dtype == mx.bfloat16:
                has_bf16 = True
            elif default_dtype and v.dtype == mx.float32:
                float32_elements += v.size
                float32_tensors += 1
    if not needs_cast:
        return

    if default_dtype and target_dtype != mx.float32 and 2 * float32_elements >= float_elements > 0:
        name = "bfloat16" if target_dtype == mx.bfloat16 else "float16"
        print(
            f"Unsloth: dtype=None loads MLX weights in {name}, so {float32_tensors} float32 tensors of this "
            f"checkpoint were cast to {name}. Pass dtype='float32' to keep them in float32."
        )

    if has_bf16 and target_dtype == mx.float16 and _is_force_float32_arch(model_type):
        warnings.warn(
            f"Unsloth: downcasting bfloat16 -> float16 on {model_type!r}, "
            "which is known to NaN/Inf in fp16. Pass dtype='bfloat16' to keep "
            "native bf16 (emulated on M1/M2), or dtype='float32' for full precision.",
            stacklevel=2,
        )

    model.update(tree_map_with_path(
        lambda k, v: v if v.dtype == cast_dtype(k, v) else v.astype(cast_dtype(k, v)),
        model.parameters(),
    ))
    _eval_in_chunks(_resident_parameters(model))


_OFFLOAD_CACHE_LIMIT = 1 << 30
_offload_cache_cap = {"models": 0, "previous": None, "applied": None}
# Reentrant: a collected model's finalizer can run on a thread inside this lock.
_OFFLOAD_CACHE_LOCK = threading.RLock()


def _cap_cache_while_alive(model) -> None:
    """Caps MLX's buffer cache while model lives: offloaded reads free buffers of ever-changing sizes, which the cache would otherwise keep until the memory limit."""
    import mlx.core as mx

    cap = _offload_cache_cap
    with _OFFLOAD_CACHE_LOCK:
        if not cap["models"]:
            cap["previous"] = mx.set_cache_limit(_OFFLOAD_CACHE_LIMIT)
            cap["applied"] = min(cap["previous"], _OFFLOAD_CACHE_LIMIT)
            mx.set_cache_limit(cap["applied"])
        cap["models"] += 1

    def release():
        with _OFFLOAD_CACHE_LOCK:
            cap["models"] -= 1
            if not cap["models"]:
                current = mx.set_cache_limit(cap["previous"])
                if current != cap["applied"]:  # set by someone else since: theirs stays
                    mx.set_cache_limit(current)

    weakref.finalize(model, release)


def _settle_offload(offload, conflict, message):
    """Refuse an explicit offload fraction that conflict rules out; auto or a planner turns off."""
    if not conflict:
        return offload
    if not callable(offload) and any(value not in (None, "auto") for value in offload.values()):
        raise ValueError(message)
    return {"ple": None, "experts": None}


def _auto_offload(model, model_dir, offload, max_seq_length, target_dtype):
    import mlx.core as mx
    from .offload import PREFILL_STEPS, context_bytes, offload_inventory, offloadable, plan_offload, prefill_step_limit

    dtype_bytes = target_dtype.size if target_dtype is not None else 2
    try:
        context_bytes(model_dir, 0)
    except ValueError as error:
        warnings.warn(f"{error} offload 'auto' stays off.", stacklevel=4)
        return {key: None if value == "auto" else value for key, value in offload.items()}
    # The checkpoint's size, and what this model's offload can actually take from it.
    inventory = {**offload_inventory(model_dir, dtype_bytes), **offloadable(model, model_dir, cast_dtype=target_dtype)}
    budget = mx.device_info(mx.gpu)["max_recommended_working_set_size"]
    plan = plan_offload(
        budget=budget,
        resident=inventory["total_bytes"] - inventory["ple_bytes"] - inventory["expert_bytes"],
        inventory=inventory,
        context_cost=lambda tokens, step: context_bytes(model_dir, tokens, step, dtype_bytes),
        ceiling=max_seq_length,
        context=max_seq_length,
        prefill_step=PREFILL_STEPS[0],
        offload=offload,
    )
    fits = plan["context"] is not None
    if not fits:
        warnings.warn(
            f"Unsloth: the weights and max_seq_length={max_seq_length} do not fit in "
            f"{budget / 2**30:.1f} GiB even with every offload; offloading all that can be.",
            stacklevel=4,
        )
    resolved = dict(offload)
    step = prefill_step_limit(
        budget=budget,
        resident=inventory["total_bytes"] - inventory["ple_bytes"] - inventory["expert_bytes"],
        inventory=inventory,
        context_cost=lambda tokens, width: context_bytes(model_dir, tokens, width, dtype_bytes),
        context=max_seq_length, ple=plan["ple"], experts=plan["experts"],
    ) if fits else None
    for key, what in (("ple", "per-layer embedding rows"), ("experts", "routed experts")):
        if offload[key] != "auto":
            continue
        chosen = resolved[key] = plan[key] if fits else (None if inventory[key] else 1.0)
        if chosen is not None:
            warnings.warn(
                f"Unsloth: offload 'auto' leaves {chosen:.0%} of the {what} on disk, read on demand"
                + (f", so the weights and max_seq_length={max_seq_length} fit in {budget / 2**30:.1f} GiB. "
                   if fits else ". ")
                + (f"Unsloth generation limits requested prefill_step_size to {step}. "
                   if fits and (key == "experts" or plan["experts"] is None) else "")
                + f"Set offload's {key!r} to 'off' to keep them in memory.",
                stacklevel=4,
            )
    object.__setattr__(model, "_unsloth_auto_prefill_step", step)
    return resolved


def _apply_offload(model, model_dir, offload, target_dtype, max_seq_length) -> None:
    """Swap the still-lazy PLE tables and routed experts for ones read from ``model_dir``'s shards."""
    from .offload import offload_experts, offload_ple, offload_setting

    if not callable(offload) and not any(offload.values()):
        return
    if not model_dir:
        raise ValueError("Unsloth: offloading weights needs a local copy of the checkpoint.")
    if callable(offload):
        offload = offload_setting(offload(model_dir))
    if "auto" in offload.values():
        offload = _auto_offload(model, model_dir, offload, max_seq_length, target_dtype)
    reports, missing = {}, []
    for key, apply, count, what, label in (
        ("ple", offload_ple, "tables", "PLE table", "PLE"),
        ("experts", offload_experts, "layers", "quantized MoE experts", "Expert"),
    ):
        if offload[key] is None:
            continue
        report = apply(model, model_dir, offload[key], cast_dtype=target_dtype)
        for path, reason in report["skipped"]:
            warnings.warn(f"Unsloth: kept the {what} at {path} in memory: {reason}.", stacklevel=3)
        if not report[count]:
            missing += [] if report["skipped"] else [what]
            continue
        print(
            f"Unsloth: {label} offload reads {report['on_disk_bytes'] / 2**30:.2f} GiB from the "
            f"checkpoint on demand and holds {report['resident_bytes'] / 2**30:.2f} GiB in memory."
        )
        reports[key] = report
    # One knob sets both parts, so a part the model lacks is news only when nothing was offloaded.
    if missing and not reports:
        warnings.warn(f"Unsloth: offload is set, but this model has no {' or '.join(missing)}.", stacklevel=3)
    if reports:
        model._unsloth_offload = reports
        _cap_cache_while_alive(model)


_OFFLOAD_RUNTIME_QUANT = (
    "Unsloth: offload reads the checkpoint's tensors as stored, so "
    "they cannot be combined with runtime quantization. Load the checkpoint in its own "
    "quantization."
)


def _refuse_offloaded(model, action, *, needs_vision=True) -> None:
    if getattr(model, "_unsloth_offload", None):
        raise ValueError(
            f"Unsloth: this model was loaded with offload, which is for inference only; "
            f"{action} needs the model loaded without offload."
        )
    if needs_vision:
        from .utils import refuse_released_vision

        refuse_released_vision(model, action)


def _keep_norm_parameters_float32(model) -> None:
    """Prepare MLX training by keeping normalization parameters in fp32."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_map_with_path
    from .utils import is_mlx_norm_parameter_path

    try:
        parameters = model.parameters()
    except AttributeError:
        return

    needs_cast = False
    for k, v in tree_flatten(parameters):
        if (
            is_mlx_norm_parameter_path(k)
            and mx.issubdtype(v.dtype, mx.floating)
            and v.dtype != mx.float32
        ):
            needs_cast = True
            break
    if not needs_cast:
        return

    casted = tree_map_with_path(
        lambda k, v: v.astype(mx.float32)
        if is_mlx_norm_parameter_path(k) and mx.issubdtype(v.dtype, mx.floating)
        else v,
        parameters,
    )
    model.update(casted)
    # Evaluating the whole tree would page every weight into one command buffer.
    mx.eval([v for k, v in tree_flatten(casted) if is_mlx_norm_parameter_path(k)])


def _seed_mlx_random_state(random_state):
    try:
        seed = int(random_state)
    except (TypeError, ValueError):
        raise TypeError("Unsloth: random_state must be an integer.")

    import mlx.core as mx
    mx.random.seed(seed)


@dataclass(frozen=True)
class _MLXLoRATypeSpec:
    base_types: tuple[type, ...]
    wrapper_type: type


def _mlx_lora_type_specs(*, include_convolutions=False):
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear
    from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear

    specs = [
        _MLXLoRATypeSpec(
            (nn.Linear, nn.QuantizedLinear), LoRALinear,
        ),
        _MLXLoRATypeSpec(
            (SwitchLinear, QuantizedSwitchLinear),
            LoRASwitchLinear,
        ),
    ]
    vlm_switch_module = sys.modules.get("mlx_vlm.models.switch_layers")
    if vlm_switch_module is not None:
        try:
            vlm_lora_module = importlib.import_module("mlx_vlm.trainer.peft.lora_layers")
        except ModuleNotFoundError as exc:
            # mlx-vlm moved its LoRA layers into trainer.peft in 0.7.8.
            if exc.name not in ("mlx_vlm.trainer.peft", "mlx_vlm.trainer.peft.lora_layers"):
                raise
            vlm_lora_module = importlib.import_module("mlx_vlm.trainer.lora_layers")
        specs.append(
            _MLXLoRATypeSpec(
                (
                    vlm_switch_module.SwitchLinear,
                    vlm_switch_module.QuantizedSwitchLinear,
                ),
                vlm_lora_module.LoRASwitchLinear,
            )
        )
    from .utils import (
        LoRAHadamardLinear,
        LoRAScaledQuantizedLinear,
        LoRAScaledQuantizedSwitchLinear,
        _hadamard_pack_modules,
        _vlm_nvfp4_types,
    )
    packs = _hadamard_pack_modules()
    if packs:
        specs.append(_MLXLoRATypeSpec(
            tuple(pack.HadamardQuantizedLinear for pack in packs), LoRAHadamardLinear,
        ))
    nvfp4_types = _vlm_nvfp4_types()
    if len(nvfp4_types) == 2:
        scaled_linear, scaled_switch = nvfp4_types
        specs.extend((
            _MLXLoRATypeSpec((scaled_switch,), LoRAScaledQuantizedSwitchLinear),
            _MLXLoRATypeSpec((scaled_linear,), LoRAScaledQuantizedLinear),
        ))
    if include_convolutions:
        from .utils import LoRAPointwiseConv2d
        specs.append(_MLXLoRATypeSpec((nn.Conv2d,), LoRAPointwiseConv2d))
    return tuple(specs)


def _mlx_bitlinear_types():
    return tuple(
        cls for name in ("mlx_lm.models.bitlinear_layers",
                         "mlx_vlm.models.bitnet.bitlinear")
        if isinstance(cls := getattr(sys.modules.get(name), "BitLinear", None), type)
    )


def _check_mlx_lora_base(module):
    if isinstance(module, _mlx_bitlinear_types()):
        raise ValueError(
            "Unsloth: BitLinear cannot be adapted with MLX LoRA: its packed-weight "
            "CustomKernel has no input gradient (VJP). A residual adapter would "
            "still block backpropagation through the base product. Use "
            "differentiable linear layers, or target only a downstream lm_head."
        )


def _is_mlx_lora_base(module, specs=None):
    # BitLinear is found so that _check_mlx_lora_base can refuse it by name.
    specs = _mlx_lora_type_specs() if specs is None else specs
    return (_mlx_lora_spec_for_module(module, specs) is not None
            or isinstance(module, _mlx_bitlinear_types()))


def _mlx_quantized_switch_module_types():
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear
    from .utils import _vlm_nvfp4_types

    types = [QuantizedSwitchLinear]
    vlm_switch_module = sys.modules.get("mlx_vlm.models.switch_layers")
    if vlm_switch_module is not None:
        types.append(vlm_switch_module.QuantizedSwitchLinear)
    nvfp4_types = _vlm_nvfp4_types()
    if len(nvfp4_types) == 2:
        types.append(nvfp4_types[1])
    return tuple(types)


def _mlx_quantized_module_types():
    import mlx.nn as nn
    from .utils import _vlm_nvfp4_types

    nvfp4_types = _vlm_nvfp4_types()
    extra = (nvfp4_types[0],) if len(nvfp4_types) == 2 else ()
    # Drop non-class placeholders a stand-in runtime exports, else isinstance() raises.
    return tuple(
        t for t in (
            nn.QuantizedLinear,
            nn.QuantizedEmbedding,
            *extra,
            *_mlx_quantized_switch_module_types(),
        )
        if isinstance(t, type)
    )


def _mlx_lora_spec_for_module(module, specs):
    for spec in specs:
        if isinstance(module, spec.base_types):
            supports = getattr(spec.wrapper_type, "supports", None)
            if supports is None or supports(module):
                return spec
    return None


def _unfreeze_dora_magnitudes(model):
    from .utils import iter_mlx_lora_modules

    count = 0
    # LoRA pair AND DoRA class: a base that merely owns an `m` stays frozen.
    for _name, module in iter_mlx_lora_modules(model):
        if hasattr(module, "m") and type(module).__name__.startswith("DoRA"):
            module.unfreeze(keys=["m"], recurse=False)
            count += 1
    return count


def _is_lora_wrapper(module):
    """Matched by class name: some base architectures carry lora_a / lora_b layers of their own."""
    name = type(module).__name__
    return "LoRA" in name or "DoRA" in name


def _raise_on_kept_adapter_mismatch(modules, lora_config):
    """get_peft_model keeps existing adapters, so a different request would be silently ignored."""
    import mlx.core as mx
    from .utils import _coerce_mlx_lora_scale, _infer_mlx_lora_rank

    requested = (
        lora_config["rank"], float(lora_config["scale"]), lora_config["use_dora"],
        float(lora_config["dropout"] or 0.0),
    )
    kept = set()
    for module in modules:
        scale = getattr(module, "scale", None)
        # An array scale (per-expert switch layers) is compared at its own precision: float16 holds 45.25483 as 45.25.
        dtype = getattr(scale, "dtype", None)
        wanted = requested[1] if dtype is None else float(mx.array(requested[1]).astype(dtype))
        keep = getattr(getattr(module, "dropout", None), "_p_1", None)
        kept.add((
            _infer_mlx_lora_rank(module),
            None if scale is None else _coerce_mlx_lora_scale(scale),
            type(module).__name__.startswith("DoRA"),
            None if keep is None else 1.0 - float(keep),
            wanted,
        ))

    def same_rank_scale(rank, scale, wanted):
        return ((rank is None or rank == requested[0])
                and (scale is None or math.isclose(scale, wanted, rel_tol=1e-5)))

    # Adapters with rank_pattern / alpha_pattern keep several (r, scale) pairs; none need equal the request.
    mixed = len({(rank, scale) for rank, scale, _dora, _dropout, _wanted in kept}) > 1
    if any(
        (not mixed and not same_rank_scale(rank, scale, wanted))
        or dora != requested[2]
        or (dropout is not None and not math.isclose(dropout, requested[3], abs_tol=1e-6))
        for rank, scale, dora, dropout, wanted in kept
    ):
        found = "; ".join(sorted({
            f"r={rank}, scale={scale}, use_dora={dora}, lora_dropout={dropout}"
            for rank, scale, dora, dropout, _wanted in kept
        }))
        raise TypeError(
            "Unsloth: Your model already has LoRA adapters. Your new parameters are different. "
            f"Found {found}; requested r={requested[0]}, scale={requested[1]}, use_dora={requested[2]}, "
            f"lora_dropout={requested[3]}. Pass the adapter's own r, lora_alpha, use_rslora, use_dora and "
            "lora_dropout, or reload the base model."
        )


def _uncovered_language_targets(model, target_modules, finetune_last_n_layers=None, layer_keys=None,
                                selected_ids=None):
    """Returns (paths a fresh wrap would adapt that carry no kept adapter, count of paths selected)."""
    roots = list(_mlx_language_layers(model))
    if layer_keys is not None and len(layer_keys) != len(roots):
        layer_keys = None
    start = 0
    if finetune_last_n_layers is not None and roots:
        start = len(roots) - max(1, min(int(finetune_last_n_layers), len(roots)))
    missing, matched = [], 0
    root_paths = _decoder_layer_paths(model, roots)
    for index in range(start, len(roots)):
        wanted = set(layer_keys[index]) if layer_keys is not None else target_modules
        layer_missing, layer_matched = _uncovered_targets(
            [roots[index]], wanted, exact=layer_keys is not None, with_matched=True, selected_ids=selected_ids,
            root_path=root_paths[index], decoder=True,
        )
        missing += layer_missing
        matched += layer_matched
    if layer_keys is None and any(_in_token_selector(name) for name in missing):
        fresh = _read_without_kept_wrappers(model, lambda view: _resolve_lora_keys(view, target_modules))
        missing = [name for name in missing if not _in_token_selector(name) or name in fresh]
    return sorted(set(missing)), matched


def _uncovered_targets(roots, target_modules, skip_subtrees=(), *, exact=False, with_matched=False,
                       include_convolutions=False, selected_ids=None, root_path="", decoder=False):
    specs = _mlx_lora_type_specs(include_convolutions=include_convolutions)
    missing, matched = set(), 0
    for root in roots:
        modules = dict(root.named_modules())
        for name, module in modules.items():
            if _under_any(name, skip_subtrees):
                continue
            if not _is_mlx_lora_base(module, specs):
                continue
            # A kept wrapper's base is matched under the wrapper's own path.
            parent_name = name.rpartition(".")[0]
            parent = modules.get(parent_name) if name else None
            kept = parent is not None and _is_lora_wrapper(parent)
            path = parent_name if kept else name
            if exact:
                # Older default adapters also sit on sparse attention indexers: keep them.
                selected = path in target_modules or (kept and _in_token_selector(path))
            else:
                selected = _lora_name_matches_target(path, target_modules, root_path, decoder)
            if not selected or not _adaptable(root, name):
                continue
            matched += 1
            if not kept:
                missing.add(name)
            elif selected_ids is not None:
                selected_ids.add(id(parent))
    return (sorted(missing), matched) if with_matched else sorted(missing)


def _read_without_kept_wrappers(module, read):
    """Roles are read from layer names and siblings, which a kept wrapper hides."""
    def base_of(child):
        if not _is_lora_wrapper(child):
            return None
        return next((getattr(child, attr) for attr in ("linear", "conv", "embedding")
                     if getattr(child, attr, None) is not None), None)

    # A wrapper at the root (a tower that is one projection) is read as its base.
    view = base_of(module) or module
    swapped = []
    try:
        for name, child in list(view.named_modules()):
            base = base_of(child) if name else None
            if base is not None:
                parent_path, _dot, leaf = name.rpartition(".")
                parent = _navigate(view, parent_path) if parent_path else view
                _set_child(parent, leaf, base)
                swapped.append((parent, leaf, child))
        return read(view)
    finally:
        for parent, leaf, child in reversed(swapped):
            _set_child(parent, leaf, child)


def _mlx_dora_wrapper_type(module, path):
    import mlx.nn as nn

    from mlx_lm.tuner.dora import DoRALinear

    # Exact types, not isinstance: a fused linear subclasses nn.Linear but returns a tuple, so a wrapper attaches cleanly then breaks forward.
    if type(module) in (nn.Linear, nn.QuantizedLinear):
        # mlx-lm unpacks a DoRA base only at widths dividing 32; plain LoRA is unaffected, so refuse only here.
        bits = getattr(module, "bits", None)
        if bits is not None and 32 % int(bits):
            raise ValueError(
                f"Unsloth MLX: DoRA cannot wrap {path or type(module).__name__} "
                f"({int(bits)}-bit quantized); mlx-lm's DoRA wrapper only "
                "recovers the unpacked width for bit widths that divide 32 "
                "(2, 4, 8), and builds an unusable wrapper otherwise. "
                "Requantize the base at 4 or 8 bits, or train with "
                "use_dora=False."
            )
        return DoRALinear
    raise ValueError(
        f"Unsloth MLX: DoRA cannot wrap {path or type(module).__name__} "
        f"({type(module).__name__}); MLX DoRA training covers plain "
        "Linear/QuantizedLinear bases only, so fused projections and routed "
        "experts are unsupported. Deselect it, or train with use_dora=False."
    )


def _mlx_lora_from_base(module, config, *, specs, path=None):
    if config.get("use_dora"):
        # to_lora() would silently downgrade fused linears to plain LoRA.
        return _mlx_dora_wrapper_type(module, path).from_base(
            module,
            r=config["rank"],
            scale=config["scale"],
            dropout=config["dropout"],
        )
    if callable(getattr(module, "to_lora", None)):
        return module.to_lora(
            r=config["rank"],
            scale=config["scale"],
            dropout=config["dropout"],
        )
    spec = _mlx_lora_spec_for_module(module, specs)
    if spec is None:
        raise ValueError(
            "Unsloth MLX: cannot convert unsupported module type "
            f"{type(module).__module__}.{type(module).__name__} to LoRA."
        )
    return spec.wrapper_type.from_base(
        module,
        r=config["rank"],
        scale=config["scale"],
        dropout=config["dropout"],
    )


def _mlx_language_layers(model):
    from .utils import _get_transformer_layers
    layers = _get_transformer_layers(model)
    return layers if layers is not None else ()


def linear_to_lora_layers(model, num_layers, config, *, dry_run=False):
    """Attach namespace-compatible LoRA wrappers to selected language layers."""
    from mlx.utils import tree_unflatten

    layers = _mlx_language_layers(model)
    root = model
    seen = set()
    while not all(callable(getattr(root, name, None)) for name in ("named_modules", "update_modules")):
        if root is None or id(root) in seen:
            root = None
            break
        seen.add(id(root))
        root = getattr(root, "model", None)
    type_specs = _mlx_lora_type_specs()
    keys = set(config.get("keys") or ())
    # A generic name is attention beside a qkv and MLP beside an fc1, so the union cannot apply layer-wide; caller keys are not layer-local.
    layer_keys = config.get("layer_keys")
    if layer_keys is not None and len(layer_keys) != len(layers):
        layer_keys = None
    shared = keys - {k for ks in layer_keys for k in ks} if layer_keys else keys

    limit = max(int(num_layers), 0)
    offset = max(len(layers) - limit, 0)

    # A recurrent stack repeats a layer object, and _mlx_lora_from_base refuses a second wrap.
    order, wanted_by_layer = [], {}
    for index, layer in enumerate(layers[offset:], start=offset):
        wanted = (set(layer_keys[index]) | shared) if layer_keys else keys
        if id(layer) not in wanted_by_layer:
            order.append(layer)
            wanted_by_layer[id(layer)] = set()
        wanted_by_layer[id(layer)] |= wanted

    if config.get("use_dora"):
        # Preflight so that a type refusal leaves no layer converted.
        for layer in order:
            for name, module in layer.named_modules():
                if name in wanted_by_layer[id(layer)]:
                    _mlx_dora_wrapper_type(module, name)
        for name, module in (root.named_modules() if root is not None else ()):
            if name in shared:
                _mlx_dora_wrapper_type(module, name)
    selected = [(layer, [(name, module) for name, module in layer.named_modules()
                         if name in wanted_by_layer[id(layer)]])
                for layer in order]
    root_modules = [(name, module)
                    for name, module in (root.named_modules() if root is not None else ())
                    if name in shared]
    for _, modules in [*selected, (root, root_modules)]:
        for _, module in modules:
            _check_mlx_lora_base(module)
    if config.get("qat_scheme") not in (None, False):
        from .qat import validate_mlx_qat_targets
        validate_mlx_qat_targets(
            [pair for _, modules in [*selected, (root, root_modules)] for pair in modules],
            config["qat_scheme"],
            config.get("qat_towers", ()),
        )
    if dry_run:
        return sum(len(modules) for _, modules in selected) + len(root_modules)
    attached = 0
    for layer, modules in selected:
        replacements = []
        for name, module in modules:
            replacements.append((
                name,
                _mlx_lora_from_base(
                    module,
                    config,
                    specs=type_specs,
                    path=name,
                ),
            ))
        if replacements:
            layer.update_modules(tree_unflatten(replacements))
            attached += len(replacements)

    # Use shared, not keys: a layer-local ff_proj can name a root module too.
    root_replacements = [
        (name, _mlx_lora_from_base(module, config, specs=type_specs, path=name))
        for name, module in root_modules
    ]
    if root_replacements:
        root.update_modules(tree_unflatten(root_replacements))
        attached += len(root_replacements)

    return attached


def _decoder_layer_paths(model, layers):
    paths = {}
    for name, module in model.named_modules() if hasattr(model, "named_modules") else ():
        paths.setdefault(id(module), name)
    return [paths.get(id(layer), f"layers.{index}") for index, layer in enumerate(layers)]


def _in_token_selector(path):
    return "indexer" in str(path).split(".")


def _collect_all_linear_target_names(model):
    names = set()
    try:
        specs = _mlx_lora_type_specs()
        for path, mod in model.named_modules():
            if not _is_mlx_lora_base(mod, specs) or _in_token_selector(path):
                continue
            for token in reversed(str(path).split(".")):
                if token and not token.isdigit():
                    names.add(token)
                    break
    except Exception:
        # Never let discovery raise during LoRA setup; the caller falls back to the canonical 7-name default.
        return []
    return sorted(names)


def _is_vlm(config: dict) -> bool:
    """Detect a VLM from explicit modality data or a modality-aware model set."""
    if any(config.get(key) not in (None, {}) for key in _VLM_MODALITY_CONFIG_FIELDS):
        return True
    if _deepseek_ocr_config_model_type(config) is not None:
        return True

    model_type = config.get("model_type", "")
    if not model_type:
        return False

    global _vlm_model_types_cache
    if _vlm_model_types_cache is None:
        _vlm_model_types_cache = _build_vlm_model_types()

    architectures = config.get("architectures") or ()
    if isinstance(architectures, str):
        architectures = (architectures,)
    if (
        any(str(arch).endswith("ForCausalLM") for arch in architectures)
        and model_type not in _vlm_model_types_cache
    ):
        return False

    return model_type in _vlm_model_types_cache


_KNOWN_MLX_LM_STRICT_FALLBACKS = {
    "gemma4_text": {
        "message_tokens": (
            "parameters not in model",
            "self_attn.k_proj",
            "self_attn.v_proj",
        ),
        "notice": (
            "Unsloth: Gemma4 text checkpoint has extra KV-sharing weights - "
            "loading with mlx-lm strict=False."
        ),
    },
}


_KNOWN_VLM_EXTRA_WEIGHT_FILTERS = {
    "gemma4": {
        "message_token_sets": (
            (
                "parameters not in model",
                "per_layer_model_projection",
                "scales",
                "biases",
            ),
            (
                "parameters not in model",
                "language_model.model.layers.",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.k_norm",
            ),
        ),
        "notice": (
            "Unsloth: Gemma4 VLM checkpoint has extra model state - "
            "ignoring only keys known to be unused by the installed model."
        ),
        "allowed_extra": frozenset({
            "language_model.model.per_layer_model_projection.biases",
            "language_model.model.per_layer_model_projection.scales",
        }),
        "allow_shared_kv": True,
    },
}


def _message_matches_known_fallback(message, rule):
    token_sets = rule.get("message_token_sets")
    if token_sets is None:
        token_sets = (rule.get("message_tokens", ()),)
    return any(all(token in message for token in tokens) for tokens in token_sets)


# Only *Args / *Config __init__: load_model signature drift or an nn layer must keep its traceback.
_MLX_MISSING_ARGS_RE = re.compile(
    r"(?<![\w.])(?:\w*(?:Args|Config)\.)?__init__\(\) "
    r"missing \d+ required positional arguments?:(?P<keys>.*)"
)


def _missing_mlx_config_keys(message):
    """Required *Args / *Config fields named by an mlx-lm / mlx-vlm ``__init__`` TypeError, else []."""
    match = _MLX_MISSING_ARGS_RE.search(message)
    if match is None:
        return []
    return re.findall(r"'([^']+)'", match.group("keys"))


def _raise_if_incomplete_mlx_config(
    model_name, model_type, message, error, library="mlx-lm",
):
    """Mirrored configs can drop required keys (lfm2 block_ff_dim, unsloth#7306); the raw TypeError looks like missing MLX support, so the config is named instead."""
    keys = _missing_mlx_config_keys(message)
    if not keys:
        return
    # Python 3.9 omits the class name, so check the raising frame is a config from_dict.
    owner = re.search(r"(\w+)\.__init__\(\)", message)
    owner = owner.group(1) if owner is not None else None
    if owner is None:
        frames = traceback.extract_tb(error.__traceback__)
        if not frames or frames[-1].name != "from_dict":
            return
    listed = ", ".join(repr(key) for key in keys)
    plural = "keys" if len(keys) > 1 else "key"
    # Nested dataclasses (mlx-vlm TextConfig / VisionConfig) name a sub-config's fields.
    if owner is not None and owner not in ("ModelArgs", "ModelConfig"):
        listed = f"{listed} (fields of {owner})"
    raise ValueError(
        f"Unsloth: {model_name}'s config.json is missing the {plural} {listed}, "
        f"which {library}'s '{model_type or 'unknown'}' architecture requires and "
        f"cannot default. This is an incomplete config.json in the model repo - "
        f"MLX and Apple Silicon support are not the problem. Compare the config "
        f"against the upstream repo this model was mirrored from and add the "
        f"missing {plural}."
    ) from error


def _hf_config_default(model_type, key):
    try:
        from transformers import CONFIG_MAPPING
        return getattr(CONFIG_MAPPING[model_type](), key, None)
    except Exception:
        return None


# Transformers re-saves drop keys mlx-lm needs (unsloth issue 8126).
_MLX_LM_CONFIG_BACKFILLS = {
    "block_ff_dim": lambda config: config.get("intermediate_size"),
    "tie_word_embeddings": lambda config: _hf_config_default(config.get("model_type"), "tie_word_embeddings"),
}


def _rope_backfills(config, parameters):
    """The RoPE keys transformers 5 folds into rope_parameters. Most model classes default them, so a missing one raises nothing."""
    rope = config.get("rope_parameters")
    if not isinstance(rope, dict):
        return {}
    if "rope_parameters" in parameters:
        # Such a class reads it, yet mlx-vlm's mistral3 leaves rope_theta unset.
        if getattr(parameters.get("rope_theta"), "default", 0) not in (None, inspect.Parameter.empty):
            return {}
        parameters = {"rope_theta": parameters["rope_theta"]}
    local = rope.get("sliding_attention") or {}
    rope = rope.get("full_attention") or rope  # Gemma 3: one dict per layer type
    values = {key: rope.get(key) for key in ("rope_theta", "partial_rotary_factor", "original_max_position_embeddings")}
    values["rope_local_base_freq"] = local.get("rope_theta")
    values["rope_global_base_freq"] = values["rotary_emb_base"] = rope.get("rope_theta")  # mlx-vlm's gemma3, GPT-NeoX
    values["rotary_pct"] = rope.get("partial_rotary_factor")
    rope_type = rope.get("rope_type", "default")
    required = getattr(parameters.get("rope_scaling"), "default", None) is inspect.Parameter.empty
    # Plain dynamic only scales past max_position_embeddings, and mlx-lm 0.31 refuses it; Hunyuan's alpha always applies.
    if required or "mrope_section" in rope or rope_type != "default" and (rope_type != "dynamic" or rope.get("alpha")):
        # mlx-lm's phi3 reads the older `type`.
        values["rope_scaling"] = {**{k: v for k, v in rope.items() if k != "rope_theta"}, "type": rope_type}
    return {k: v for k, v in values.items() if v is not None and k in parameters and config.get(k) is None}


def _renamed_backfills(config, parameters):
    """num_experts is read from num_local_experts even when transformers' attribute_map does not list it."""
    names = {}
    try:
        from transformers import CONFIG_MAPPING
        names = {key: name for key, name in CONFIG_MAPPING[config["model_type"]].attribute_map.items()
                 if key in parameters and parameters[key].default is inspect.Parameter.empty}
    except Exception:
        pass
    names["num_experts"] = "num_local_experts"
    return {key: config[name] for key, name in names.items() if key in parameters and name not in parameters
            and config.get(key) is None and config.get(name) is not None}


def _transformers_5_backfills(config, parameters):
    return {**_renamed_backfills(config, parameters), **_rope_backfills(config, parameters)}


def _mlx_lm_backfills(config, args_class):
    parameters = inspect.signature(args_class).parameters
    filled = _transformers_5_backfills(config, parameters)
    for key, derive in _MLX_LM_CONFIG_BACKFILLS.items():
        parameter = parameters.get(key)
        if parameter is None or parameter.default is not inspect.Parameter.empty or key in config:
            continue
        value = derive(config)
        if value is not None:
            filled[key] = value
    if isinstance(config.get("text_config"), dict):
        module = sys.modules.get(args_class.__module__)
        inner = getattr(module, "TextArgs", None) or getattr(module, "TextConfig", None)
        if inner is None:  # another mlx-lm model: mistral3 picks it by model_type, qwen3_vl always builds qwen3
            model = _get_mlx_lm_model_class(config["text_config"].get("model_type"))
            inner = getattr(sys.modules.get(getattr(model, "__module__", None)), "ModelArgs", None)
            inner = inner or next((m.ModelArgs for m in vars(module).values() if inspect.ismodule(m) and hasattr(m, "ModelArgs")), None)
        filled.update(_text_config_backfill(config["text_config"], inner))
    return filled


def _text_config_backfill(text_config, args_class):
    rope, config = text_config.get("rope_parameters"), text_config
    if isinstance(rope, dict) and not text_config.get("rope_scaling"):
        # unsloth/GLM-4.6V keeps an old rope_theta beside rope_parameters, which transformers reads first.
        config = {k: v for k, v in text_config.items()
                  if k not in ("rope_theta", "partial_rotary_factor") or rope.get(k) in (None, v)}
    filled = _transformers_5_backfills(config, inspect.signature(args_class).parameters) if args_class else {}
    return {"text_config": {**text_config, **filled}} if filled else {}


def _mlx_vlm_rope_backfill(model_name, config):
    """config plus the RoPE keys its mlx-vlm classes do not read from rope_parameters."""
    model = _resolve_mlx_vlm_model_class(config.get("model_type"))
    package = sys.modules.get(getattr(model, "__module__", "").rpartition(".")[0])
    if isinstance(config.get("text_config"), dict):
        filled = _text_config_backfill(config["text_config"], getattr(package, "TextConfig", None))
    else:
        args_class = getattr(package, "ModelConfig", None)
        filled = _transformers_5_backfills(config, inspect.signature(args_class).parameters) if args_class else {}
    return _with_backfills(model_name, config, config, filled)


def _with_backfills(model_name, config, target, filled):
    if not filled:
        return target
    text = config.get("text_config") or {}
    listed = {k: v for k, v in filled.get("text_config", {}).items() if v is not None and text.get(k) != v}
    listed.update((k, v) for k, v in filled.items() if k != "text_config")
    listed = ", ".join(f"{key}={reprlib.repr(value)}" for key, value in listed.items())
    print(f"Unsloth: {model_name}'s config.json is missing or contradicts {listed}; set as transformers reads it.")
    return {**target, **filled}


def _mlx_lm_config_backfill(model_name, model_path, model_config):
    """model_config plus the mlx-lm ModelArgs fields config.json lacks but implies."""
    try:
        from mlx_lm.utils import _get_classes
        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as file:
            config = {**json.load(file), **model_config}
        if grid := _missing_global_quantization(config):
            config.update(grid)
            model_config = {**model_config, **grid}
        if config.get("model_file") is not None:
            return model_config
        model_class, args_class = _get_classes(config=config)
        if config.get("model_type") == "falcon_h1":
            _ensure_falcon_h1_key_multiplier(model_class)
        if config.get("model_type") == "gpt_oss":
            _ensure_gpt_oss_16bit_sanitize(model_class)
            _ensure_gpt_oss_yarn_range(model_class)
        filled = _mlx_lm_backfills(config, args_class)
    except Exception:
        return model_config
    return _with_backfills(model_name, config, model_config, filled)


def _raise_if_qk_norm_version_gap(model_type, message, error):
    """A strict load rejecting q_norm / k_norm means mlx-lm or mlx-vlm is too old for this QK-norm arch; dropping those weights breaks the model, so raise instead."""
    if "parameters not in model" not in message:
        return
    if not any(marker in message for marker in ("k_norm", "q_norm")):
        return
    # gemma4/gemma3n KV-sharing tails ship dead k_proj/v_proj/k_norm, never q_norm (mlx-lm issue 1242).
    kv_sharing_dead_tail = (
        "self_attn.k_proj" in message
        and "self_attn.v_proj" in message
        and "q_norm" not in message
    )
    if kv_sharing_dead_tail:
        return
    versions = []
    for pkg in ("mlx-lm", "mlx-vlm"):
        try:
            from importlib.metadata import version as _dist_version

            versions.append(f"{pkg}={_dist_version(pkg)}")
        except Exception:
            # Best-effort hint; omit a missing dist.
            pass
    installed = f" Installed: {', '.join(versions)}." if versions else ""
    raise ValueError(
        f"Unsloth: cannot load MLX {model_type or 'model'} - the installed "
        f"mlx-lm / mlx-vlm rejects its QK-norm (q_norm/k_norm) weights, so it is "
        f"too old or incompatible for this architecture. Upgrade unsloth-zoo, mlx, "
        f"mlx-lm, mlx-vlm, and mlx-audio together through the supported installer "
        f"or dependency policy for your environment; Studio users should rerun "
        f"installer/repair. Do not bypass this error with strict=False.{installed}"
    ) from error


# The layers mlx-vlm's glm5_next sanitize fuses, each by its first source projection.
_GLM5_NEXT_FUSED = {"gate_up_proj": "gate_proj", "qkv_proj": "q_proj", "fbg_a_proj": "f_a_proj", "qkv_a_proj": "q_a_proj"}


def _patch_glm5_next_quantization_aliases(model_type):
    """mlx-vlm fuses glm5_next projections without aliasing per-module quantization, so mixed-bit checkpoints fail."""
    if model_type != "glm5_next":
        return
    try:
        from mlx_vlm.models.glm5_next.glm5_next import Model as model
    except Exception:
        return
    if hasattr(model, "quantization_path_aliases"):
        return

    def quantization_path_aliases(self, path):
        parent, _, name = path.rpartition(".")
        name = _GLM5_NEXT_FUSED.get(name, name)
        paths = [f"{parent}.{name}"]
        if name in ("f_a_proj", "f_b_proj"):  # oQ quants (_omlx_glm5_next_weights)
            paths.append(f"{parent}.forget_gate.{name}")
        return [alias for path in paths for alias in (path, path.removeprefix("language_model."))]

    model.quantization_path_aliases = quantization_path_aliases


def _omlx_glm5_next_weights(weights, model):
    """Names of the glm5_next layout omlx vendors (and writes GLM-5.3-Flash oQ quants in) as mlx-vlm's."""
    renamed = {}
    for key, value in weights.items():
        key = re.sub(r"^vision_model\.", "vision_tower.", key).replace(".self_attn.forget_gate.", ".self_attn.")
        # Already the fused q, k, v short convolution, in MLX's layout.
        renamed[re.sub(r"\.self_attn\.conv1d\.weight$", ".self_attn.qkv_conv.conv.weight", key)] = value
    return renamed


_DEEPSEEK_REFERENCE_PROJECTIONS = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}


def _omlx_deepseek_v41_name(key):
    """mlx-vlm's name for a tensor of a DeepSeek-V4.1 oQ quant (omlx keeps the source's names)."""
    key = re.sub(r"^language_model\.embed\.", "language_model.embed_tokens.", key)
    key = re.sub(
        r"^(language_model\.layers\.\d+\.ffn\.experts)\.(w[123])\.",
        lambda match: f"{match[1]}.{_DEEPSEEK_REFERENCE_PROJECTIONS[match[2]]}.", key,
    )
    return re.sub(r"^(vision\.blocks\.\d+)\.ffn\.", r"\1.mlp.", key)


def _omlx_deepseek_v41_quantization(config_data):
    """``quantization`` from omlx's ``omlx_deepseek_v41.quantized_modules``; None for any other checkpoint."""
    converted = config_data.get("omlx_deepseek_v41")
    if (
        config_data.get("model_type") != "deepseek_v41" or "quantization" in config_data
        or not isinstance(converted, dict) or converted.get("version") != 1
    ):
        return None
    modules = {}
    for name, spec in (converted.get("quantized_modules") or {}).items():
        path = _omlx_deepseek_v41_name(f"{name}.weight").removesuffix(".weight").replace(".ffn.experts.", ".ffn.switch_mlp.")
        path = re.sub(r"\.shared_experts\.(w[123])$", lambda match: f".shared_experts.{_DEEPSEEK_REFERENCE_PROJECTIONS[match[1]]}", path)
        # Not quantize_input: it marks source FP8 projections, whose inputs mlx-vlm already fake-quantizes.
        modules[path] = {"group_size": spec.get("group_size", 32), "bits": spec["bits"], "mode": spec["mode"]}
    if not modules:
        return None
    # Routed experts hold the bytes: their format is the checkpoint's, so load_in_4bit keeps it.
    specs = [spec for path, spec in modules.items() if ".switch_mlp." in path] or list(modules.values())
    base = max(specs, key = specs.count)
    return {**base, **modules}


def _omlx_deepseek_v41_weights(weights, model):
    import mlx.core as mx

    weights = {_omlx_deepseek_v41_name(key): value for key, value in weights.items()}
    # FP8 Engram table: sanitize packs it only under the source's ``.scale`` name.
    for key in [key for key in weights if key.endswith(".engram.embed.scales")]:
        weight = weights.get(key.removesuffix("scales") + "weight")
        if weight is not None and weight.dtype == mx.uint8:
            weights[key.removesuffix("s")] = weights.pop(key)
    return weights


_INKLING2_LOOP_INPUTS = ("attn", "k", "v", "mlp")  # omlx's row order in loop_down, loop_gain_forget and loop_message


def _split_rows(out, prefix, tensors, sizes, names):
    import mlx.core as mx

    for leaf, value in tensors.items():
        if sum(sizes) != value.shape[0]:
            raise ValueError(f"Unsloth: {prefix}{names} stack {sizes} rows, but the checkpoint stores {value.shape[0]}")
        cuts = [sum(sizes[: end]) for end in range(1, len(sizes))]
        for name, part in zip(names, mx.split(value, cuts, axis = 0)):
            out[f"{prefix}{name}.{leaf}"] = part


def _omlx_inkling2_weights(weights, model):
    """Inverse of omlx patches/inkling2/loader.py; mlx-vlm's source path renames only unpacked weights."""
    if not any(key.startswith("model.layers.") for key in weights):
        return weights
    import mlx.core as mx
    from mlx_vlm.models.inkling.inkling import _split_gate_up

    out, layers, messages = {}, {}, {}
    for key, value in weights.items():
        if match := re.match(r"model\.layers\.(\d+)\.(.+)", key):
            layers.setdefault(int(match[1]), {})[match[2]] = value
        elif key.startswith("vision_tower."):
            out["model.visual." + key.removeprefix("vision_tower.")] = value
        elif key.startswith("model.embed."):
            out["language_model.model.embed_tokens." + key.removeprefix("model.embed.")] = value
        elif key.startswith("lm_head."):
            out["language_model." + key] = value
        elif key == "model.final_input.query":
            out["model.llm.attn_res.output_query"] = value.reshape(-1)
        else:
            out[re.sub(r"^model\.", "model.llm.", key)] = value
    for idx, d in layers.items():
        source = f"model.llm.layers.{idx}."
        stack = lambda name: {key.removeprefix(name + "."): d.pop(key) for key in [key for key in d if key.startswith(name + ".")]}
        heads, head_dim = d["attn.q_scale"].shape
        q, r = heads * head_dim, d["attn.r_scale"].size
        if "attn.in_proj.weight" in d:  # sliding layer
            kv = d["attn.k_conv"].shape[0]
            _split_rows(out, source + "attn.", stack("attn.in_proj"), (q, kv, kv, r, q, heads),
                        ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj"))
            for name in ("k", "v"):
                conv = d.pop(f"attn.{name}_conv")
                out[f"{source}attn.{name}_sconv.weight"] = conv.reshape(conv.shape[0], 1, -1)
        else:  # global: k / v each fused with their dynamic convolution's weight_proj
            _split_rows(out, source + "attn.", stack("attn.q_proj"), (q, r, q, heads), ("wq_du", "wr_du", "gate_attn", "attn_sink_proj"))
            for name in ("k", "v"):
                static = out[f"{source}attn.{name}_sconv.static_w"] = d.pop(f"attn.{name}_static")
                fused = stack(f"attn.{name}_proj")
                kv = static.shape[1]
                _split_rows(out, source + "attn.", fused, (kv, fused["weight"].shape[0] - kv), (f"w{name}_dv", f"{name}_sconv.weight_proj"))
        for name in ("attn_conv", "mlp_conv"):
            conv = d.pop(name)
            out[f"{source}{name.replace('_conv', '_sconv')}.weight"] = conv.reshape(conv.shape[0], 1, -1)
        for leaf, value in stack("attn.o_proj").items():
            out[f"{source}attn.wo_ud.{leaf}"] = value
        base = f"language_model.model.layers.{idx}.mlp.switch_mlp."
        for fused, projections in (("w13", ("gate_proj", "up_proj")), ("w2", ("down_proj",))):
            tensors = stack(f"mlp.experts.{fused}")
            outer = tensors.pop("global_scale", None)
            for leaf, value in tensors.items():
                for projection, part in zip(projections, _split_gate_up(value) if len(projections) == 2 else (value,)):
                    out[base + f"{projection}.{leaf}"] = part
            for projection in projections if outer is not None else ():
                out[base + f"{projection}.weight_scale_2"] = outer / (6 * 448)  # omlx keeps the amax, over E2M1 x E4M3 max
        if "loop_down" in d:
            down, gates = d.pop("loop_down"), d.pop("loop_gain_forget")  # [4, 2, H, rank], [4, rank, 2H]
            hidden = down.shape[2]
            for i, name in enumerate(_INKLING2_LOOP_INPUTS):
                out[f"{source}controllers.{name}.down_weight"] = down[i].transpose(2, 0, 1).reshape(down.shape[3], -1)
                out[f"{source}controllers.{name}.gain_weight"] = gates[i][:, :hidden].T
                out[f"{source}controllers.{name}.forget_weight"] = gates[i][:, hidden:].T
        if "loop_message.query" in d:
            messages[idx] = d.pop("loop_message.query")
        for name, renamed in (("attn_input.query", f"attn_res.attn_queries.{idx - 1}"), ("mlp_input.query", f"attn_res.mlp_queries.{idx}")):
            if name in d:
                query = d.pop(name)
                out["model.llm." + renamed] = query[0] if query.shape[0] == 1 else query
        renames = {"attn.q_scale": "attn.q_l2_clip.scale", "attn.r_scale": "attn.rel_l2_clip.scale",
                   "attn.rel_proj": "attn.rel_logits_proj.proj", "mlp.router_weight": "mlp.gate.weight", "mlp.router_bias": "mlp.gate.bias"}
        out.update((source + renames.get(key, key), value) for key, value in d.items())
    if messages:
        out["language_model.model.message_queries"] = mx.stack([messages[idx] for idx in sorted(messages)])
    return out


# omlx's names in a layer to mlx-vlm's; the first matching prefix wins.
_OMLX_MISTRAL5_LAYER = (
    ("input_layernorm.", "attention_norm."),
    ("post_attention_layernorm.", "ffn_norm."),
    ("attention_wide_residual.", "attention_connection."),
    ("ffn_wide_residual.", "ffn_connection."),
    ("self_attn.conv1d.", "attention.conv."),
    ("self_attn.o_norm.weight", "attention.o_norm"),
    ("self_attn.o_proj", "attention.wo"),
    ("self_attn.", "attention."),
    ("mlp.shortcut_wide_residual.", "shortcut_moe_reader."),
    ("mlp.shortcut_norm.", "ffn.shortcut_moe_pre_norm."),
    ("mlp.switch_mlp.w1", "ffn.experts.fc1"),
    ("mlp.switch_mlp.w2", "ffn.experts.fc2"),
    ("mlp.", "ffn."),
)
_OMLX_MISTRAL5_TOP = (
    ("vision_tower.", "vision_tower.vision_model."),
    ("multi_modal_projector.norm.", "pre_mm_projector_norm."),
    ("multi_modal_projector.patch_merger.", "patch_merger."),
    ("multi_modal_projector.linear_1", "vision_language_adapter.w_in"),
    ("multi_modal_projector.linear_2", "vision_language_adapter.w_out"),
    ("language_model.mtp.eagle_linear", "language_model.mtp.fc"),
    ("language_model.mtp.norm_e.", "language_model.mtp.pre_fc_norm_embedding."),
    ("language_model.mtp.norm_h.", "language_model.mtp.pre_fc_norm_hidden."),
)
# Parts of each stacked projection, in the row order omlx stacks them.
_OMLX_MISTRAL5_FUSED = {
    "wqkv_gate": ("qkv", "wo_gate"),
    "w_decay_beta": ("w_decay", "w_beta"),
    "qkv_proj": ("wq", "wk", "wv"),
}


def _omlx_mistral5_name(name):
    layer = re.match(r"language_model\.(?:model|mtp)\.layers\.\d+\.", name)
    prefix = layer.group() if layer else ""
    rest = name[len(prefix) :]
    for old, new in _OMLX_MISTRAL5_LAYER if layer else _OMLX_MISTRAL5_TOP:
        if rest.startswith(old):
            return prefix + new + rest[len(old) :]
    return name


def _omlx_mistral5_config(config_data):
    """mlx-vlm's ``mistral5`` config from omlx's ``mistral_large5``; None for other checkpoints and text-only quants (mlx-vlm's model always has a vision tower)."""
    if config_data.get("model_type") != "mistral_large5" or not config_data.get("vision_config"):
        return None
    text = config_data["text_config"]
    same = ("vocab_size", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim",
            "hybrid_layer_pattern", "rms_norm_eps", "max_position_embeddings")
    config = {
        "model_type": "mistral5",
        "text_config": {
            **{key: text[key] for key in same},
            "model_type": "mistral5",
            "gdp": {
                "n_qk_heads": text["linear_num_key_heads"], "n_v_heads": text["linear_num_value_heads"],
                "qk_head_dim": text["linear_key_head_dim"], "v_head_dim": text["linear_value_head_dim"],
                "conv_kernel_size": text["linear_conv_kernel_dim"], "num_householder": text["linear_num_householder"],
                "decay": {"lower_bound": text["linear_decay_lower_bound"]},
            },
            # omlx drops the FP8 rounding of index and attention keys that every release sets.
            "dsa": {
                "topk": text["index_topk"], "n_heads": text["index_n_heads"], "head_dim": text["index_head_dim"],
                "norm_eps": text["indexer_norm_eps"], "fp8_indexer": True, "fp8_kv_cache": True,
            },
            "moe": {
                "num_experts": text["n_routed_experts"], "num_experts_per_tok": text["num_experts_per_tok"],
                "expert_hidden_dim": text["moe_intermediate_size"], "expert_latent_dim": text["moe_latent_size"],
                "routed_scale": text["routed_scaling_factor"], "router_bias_space": text["router_bias_space"],
            },
            "num_residuals": text["num_residual_streams"],
            "max_forget": text["wide_residual_max_forget"],
            "squared_relu_tanh_clamp_scale": text["activation_tanh_clamp_scale"],
            "mtp": text.get("mtp_config"),
        },
        "vision_config": config_data["vision_config"],
        "spatial_merge_size": config_data["spatial_merge_size"],
        "image_token_id": config_data["image_token_index"],
        "eos_token_id": config_data["eos_token_id"],
    }
    for field in ("quantization", "quantization_config"):
        if isinstance(config_data.get(field), dict):
            config[field] = renamed = {}
            for path, spec in config_data[field].items():
                if ".switch_mlp." in path:
                    continue  # mlx-vlm builds routed experts packed; nn.quantize must not get them
                parent, _, module = _omlx_mistral5_name(path).rpartition(".")
                for part in _OMLX_MISTRAL5_FUSED.get(module, (module,)):
                    renamed[f"{parent}.{part}" if parent else part] = spec
    return config


def _omlx_mistral5_weights(weights, model):
    if not any(".self_attn." in key for key in weights):
        return weights
    return _split_omlx_mistral5(weights, model.config.text_config.to_dict())


def _split_omlx_mistral5(weights, text):
    """mlx-vlm's names for a Mistral 5 oQ quant; quantized rows are split, not requantized."""
    gdp, dim, out, fused = text["gdp"], text["head_dim"], {}, {}
    heads, value = gdp["n_v_heads"], gdp["n_v_heads"] * gdp["v_head_dim"]
    sizes = {
        "wqkv_gate": (heads * gdp["qk_head_dim"] * (1 + gdp["num_householder"]) + value * gdp["num_householder"], value),
        "w_decay_beta": (heads, heads * gdp["num_householder"]),
        "qkv_proj": (text["num_attention_heads"] * dim, dim, dim),
    }
    for key, tensor in weights.items():
        name = _omlx_mistral5_name(key)
        module, _, leaf = name.rpartition(".")
        prefix, _, last = module.rpartition(".")
        if last in _OMLX_MISTRAL5_FUSED:
            fused.setdefault((prefix + ".", last), {})[leaf] = tensor
        else:
            out[name] = tensor
    for (prefix, module), tensors in fused.items():
        _split_rows(out, prefix, tensors, sizes[module], _OMLX_MISTRAL5_FUSED[module])
    return out


def _match_mistral5_expert_formats(model, weights):
    """mlx-vlm builds Mistral 5's routed experts as MXFP4 only; give those stored affine (oQ3) their own format."""
    from mlx_vlm.models.mistral5.weights import partition_experts

    moe = model.config.text_config.moe
    for path, module in model.named_modules():
        if not path.endswith((".experts.fc1", ".experts.fc2")) or f"{path}.biases" not in weights:
            continue
        # Partitioned as mlx-vlm partitions the scales; it leaves biases out.
        scales = f"{path}.scales"
        weights[f"{path}.biases"] = partition_experts({scales: weights[f"{path}.biases"]}, moe)[scales]
        in_dims = module.input_dims
        module.weight, module.scales, module.biases = (weights[f"{path}.{leaf}"] for leaf in ("weight", "scales", "biases"))
        module.group_size = in_dims // module.scales.shape[-1]
        module.bits, module.mode = module.weight.shape[-1] * 32 // in_dims, "affine"
        module.freeze()
    return weights


def _mistral5_model():
    from mlx_vlm.models.mistral5.mistral5 import Model

    return Model


def _inkling2_model():
    from mlx_vlm.models.inkling2.inkling2 import Model

    return Model


def _deepseek_v41_model():
    from mlx_vlm.models.deepseek_v41.deepseek_v41 import Model

    return Model


def _glm5_next_model():
    from mlx_vlm.models.glm5_next.glm5_next import Model

    return Model


# Each family omlx converts: the mlx-vlm Model whose sanitize loads it, and the renames it needs first.
_OMLX_LAYOUTS = {
    "deepseek_v41": (_deepseek_v41_model, _omlx_deepseek_v41_weights),
    "glm5_next": (_glm5_next_model, _omlx_glm5_next_weights),
    "inkling2": (_inkling2_model, _omlx_inkling2_weights),
    "inkling2_loop": (_inkling2_model, _omlx_inkling2_weights),
    "mistral5": (_mistral5_model, _omlx_mistral5_weights),
}


def _ensure_omlx_layout(model_type):
    if model_type not in _OMLX_LAYOUTS:
        return
    # GLM-5.3 oQ quants key their fused layers' bits by module path; loads outside FastMLXModel need the aliases too.
    _patch_glm5_next_quantization_aliases(model_type)
    imported, rename = _OMLX_LAYOUTS[model_type]
    try:
        model = imported()
    except Exception:
        return
    if getattr(model.sanitize, "_unsloth_omlx_layout", False):
        return
    original = model.sanitize

    def sanitize(self, weights):
        weights = {key: value for key, value in weights.items() if not key.startswith("language_model.mtp.")}
        weights = original(self, rename(weights, self))
        return _match_mistral5_expert_formats(self, weights) if model_type == "mistral5" else weights

    sanitize._unsloth_omlx_layout = True
    model.sanitize = sanitize


# The name Unsloth Studio releases install the layout by.
_ensure_deepseek_v41_omlx_layout = _ensure_omlx_layout


def _packed_quantization(path, module, weights):
    """The quantization a layer's stored tensors were packed with, as mlx-lm's ``infer_quant_config`` reads it."""
    import mlx.core as mx

    in_dims = module.weight.shape[-1]
    scales = weights[f"{path}.scales"]
    group_size, bits = in_dims // scales.shape[-1], weights[f"{path}.weight"].shape[-1] * 32 // in_dims
    if scales.dtype != mx.uint8:
        return {"group_size": group_size, "bits": bits, "mode": "affine"}
    mode = {(4, 16): "nvfp4", (4, 32): "mxfp4", (8, 32): "mxfp8"}.get((bits, group_size))
    return mode and {"group_size": group_size, "bits": bits, "mode": mode}


def _ensure_vlm_checkpoint_quantization():
    """mlx-vlm gives unnamed layers the default quantization and takes weight_scale_2 only on linears."""
    try:
        vlm_utils = importlib.import_module("mlx_vlm.utils")
    except Exception:
        return
    import mlx.core as mx
    import mlx.nn as nn

    class ScaledQuantizedEmbedding(nn.Module):
        """Not a QuantizedEmbedding, so paths that read the packed weight directly cannot drop the scale."""

        def __init__(self, embedding, weight_scale_2):
            super().__init__()
            self.weight, self.scales, self.weight_scale_2 = embedding.weight, embedding.scales, weight_scale_2
            self.group_size, self.bits, self.mode = embedding.group_size, embedding.bits, embedding.mode
            self.num_embeddings, self.dims = embedding.num_embeddings, embedding.dims
            self.freeze()

        def __call__(self, x):
            rows = mx.dequantize(self.weight[x], scales = self.scales[x], group_size = self.group_size,
                                 bits = self.bits, mode = self.mode, dtype = mx.float32)
            return (rows * self.weight_scale_2).astype(mx.bfloat16)  # stock nvfp4 rows are bfloat16

        def as_linear(self, x):
            out = mx.quantized_matmul(x.astype(mx.float32), self.weight, scales = self.scales, transpose = True,
                                      group_size = self.group_size, bits = self.bits, mode = self.mode)
            return (out * self.weight_scale_2).astype(x.dtype)

    load_model_weights = getattr(vlm_utils, "load_model_weights", None)
    replace_scaled = getattr(vlm_utils, "replace_scaled_quantized_linears", None)
    if load_model_weights is None or getattr(load_model_weights, "_unsloth_packed_quantization", False):
        return
    lookup = getattr(vlm_utils, "_quantization_for_module_path", lambda quantization, path, _model: quantization.get(path))

    @wraps(load_model_weights)
    def patched_load_model_weights(model, config, weights, *args, **kwargs):
        quantization = config.get("quantization")
        default = _global_quant_params(quantization)
        inferred = {}
        if default is not None:
            for path, module in model.named_modules():
                if (
                    hasattr(module, "to_quantized") and hasattr(module, "weight") and f"{path}.scales" in weights
                    and f"{path}.weight" in weights and lookup(quantization, path, model) is None
                ):
                    packed = _packed_quantization(path, module, weights)
                    if packed is not None and packed != default:
                        quantization[path] = inferred[path] = packed
        loaded = load_model_weights(model, config, weights, *args, **kwargs)
        if inferred:
            # Outside the module tree, so it is not a parameter; the saved config needs it to reload.
            object.__setattr__(loaded, "_unsloth_packed_quantization", inferred)
        return loaded

    def patched_replace_scaled(model, weights):
        from mlx.utils import tree_map_with_path

        scaled = set()

        def replace(path, module):
            if isinstance(module, nn.QuantizedEmbedding) and module.mode == "nvfp4" and f"{path}.weight_scale_2" in weights:
                scaled.add(f"{path}.weight_scale_2")
                return ScaledQuantizedEmbedding(module, weights[f"{path}.weight_scale_2"])
            return module

        model.update_modules(tree_map_with_path(replace, model.leaf_modules(), is_leaf = nn.Module.is_module))
        return replace_scaled(model, {key: value for key, value in weights.items() if key not in scaled})

    patched_load_model_weights._unsloth_packed_quantization = True
    vlm_utils.load_model_weights = patched_load_model_weights
    if replace_scaled is not None:
        vlm_utils.replace_scaled_quantized_linears = patched_replace_scaled


def _with_packed_quantization(model, config):
    """*config* naming the layers the load found packed otherwise than its default, while the live module still is."""
    inferred = getattr(model, "_unsloth_packed_quantization", None)
    if not inferred or not isinstance(config, dict):
        return config
    modules = dict(model.named_modules())
    live = {
        path: spec for path, spec in inferred.items()
        if all(getattr(modules.get(path), key, None) == value for key, value in spec.items())
    }
    return {key: {**live, **value} if key in ("quantization", "quantization_config") and isinstance(value, dict) else value
            for key, value in config.items()}


def _patch_deepseek_ocr_transformers_import_compat(model_type):
    """DeepSeek-OCR's config import reads symbols newer Transformers removed; the alias is for import only."""
    if model_type not in {"deepseekocr", "deepseekocr_2", "deepseek_vl_v2"}:
        return
    try:
        from transformers.models.llama import modeling_llama
    except Exception:
        return
    try:
        if (
            not hasattr(modeling_llama, "LlamaFlashAttention2")
            and hasattr(modeling_llama, "LlamaAttention")
        ):
            modeling_llama.LlamaFlashAttention2 = modeling_llama.LlamaAttention
    except ImportError:
        # Torch-free placeholder: attribute access raises ImportError, which hasattr does not catch.
        pass
    try:
        from transformers.utils import import_utils
    except Exception:
        return
    if not hasattr(import_utils, "is_torch_fx_available"):
        import_utils.is_torch_fx_available = lambda: False


def _patch_torch_free_image_processor_lookup():
    """Transformers 5.x before 5.14 tags the Idefics2/3 and SmolVLM PIL image processors as needing torch."""
    try:
        # Not `from transformers.models.auto import ...`: before anything imports it, that yields a torch-free placeholder.
        image_processing_auto = importlib.import_module("transformers.models.auto.image_processing_auto")
        from transformers.utils.import_utils import DummyObject
        lookup = image_processing_auto.get_image_processor_class_from_name
    except Exception:
        return
    if getattr(lookup, "_unsloth_torch_free", False):
        return
    names = vars(image_processing_auto).get("IMAGE_PROCESSOR_MAPPING_NAMES") or {}
    to_module = vars(image_processing_auto).get("model_type_to_module_name")

    def get_image_processor_class_from_name(class_name):
        found = lookup(class_name)
        if not isinstance(found, DummyObject) or to_module is None:
            return found
        for model_type, classes in names.items():
            # Transformers 4 maps a model type to a (slow, fast) tuple with no PIL entry.
            if not isinstance(classes, dict) or class_name != classes.get("pil"):
                continue
            try:
                package = importlib.import_module(f"transformers.models.{to_module(model_type)}")
                submodule = package._class_to_module[class_name]
                real = getattr(importlib.import_module(f"{package.__name__}.{submodule}"), class_name)
            except Exception:
                continue
            if not isinstance(real, DummyObject):
                return real
        return found

    get_image_processor_class_from_name._unsloth_torch_free = True
    image_processing_auto.get_image_processor_class_from_name = get_image_processor_class_from_name


def _deepseek_ocr_config_model_type(config_data):
    architectures = config_data.get("architectures") or ()
    if isinstance(architectures, str):
        architectures = (architectures,)
    normalized = {str(arch).lower() for arch in architectures}
    if "deepseekocrforcausallm" in normalized:
        return "deepseekocr"
    if "deepseekocr2forcausallm" in normalized:
        return "deepseekocr_2"
    return None


def _tokenizer_supports_list_extra_special_tokens():
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    except Exception:
        return True
    init = PreTrainedTokenizerBase.__init__
    original_init = getattr(init, "_unsloth_original_init", init)

    class _ProbeTokenizer(PreTrainedTokenizerBase):
        model_input_names = ["input_ids"]
        padding_side = "right"
        truncation_side = "right"

        def _add_tokens(self, new_tokens, special_tokens=False):
            return len(new_tokens)

        def get_vocab(self):
            return {}

        @property
        def vocab_size(self):
            return 0

    try:
        probe = _ProbeTokenizer.__new__(_ProbeTokenizer)
        original_init(probe, extra_special_tokens=["<|unsloth_probe|>"])
    except AttributeError as error:
        if "keys" in str(error):
            return False
        return True
    except TypeError as error:
        if "extra_special_tokens" in str(error):
            return False
        return True
    except Exception:
        return True
    return True


def _normalize_tokenizer_config_extra_special_tokens(
    tokenizer_config,
    *,
    supports_list_extra_special_tokens=None,
):
    extra_special_tokens = tokenizer_config.get("extra_special_tokens")
    if not isinstance(extra_special_tokens, list):
        return tokenizer_config, False
    if supports_list_extra_special_tokens is None:
        supports_list_extra_special_tokens = (
            _tokenizer_supports_list_extra_special_tokens()
        )
    if supports_list_extra_special_tokens:
        return tokenizer_config, False

    patched_config = dict(tokenizer_config)
    additional_special_tokens = patched_config.get("additional_special_tokens")
    merged_additional = []
    if isinstance(additional_special_tokens, list):
        merged_additional.extend(additional_special_tokens)
    for token in extra_special_tokens:
        if token not in merged_additional:
            merged_additional.append(token)
    patched_config["additional_special_tokens"] = merged_additional

    model_specific_tokens = patched_config.get("model_specific_special_tokens")
    patched_config["extra_special_tokens"] = (
        dict(model_specific_tokens) if isinstance(model_specific_tokens, dict) else {}
    )
    return patched_config, True


def _mlx_vlm_config_override_data(config_data):
    if grid := _missing_global_quantization(config_data):
        config_data = {**config_data, **grid}
    quantization = _omlx_deepseek_v41_quantization(config_data)
    if quantization is not None:
        return {**config_data, "quantization": quantization}
    mistral5 = _omlx_mistral5_config(config_data)
    if mistral5 is not None:
        return mistral5
    corrected_model_type = _deepseek_ocr_config_model_type(config_data)
    if (
        corrected_model_type is None
        or config_data.get("model_type") == corrected_model_type
    ):
        return config_data if grid else None

    patched_config = dict(config_data)
    patched_config["model_type"] = corrected_model_type
    # Keeping auto_map would make AutoProcessor import incompatible DeepSeek OCR Torch modules.
    patched_config.pop("auto_map", None)
    print(
        "Unsloth: Routing DeepSeek OCR checkpoint through "
        f"mlx-vlm model_type={corrected_model_type!r}."
    )
    return patched_config


def _mistral5_params_config(path):
    params = _read_json_file(os.path.join(str(path), "params.json"))
    if os.path.exists(os.path.join(str(path), "config.json")) or not (params.get("gdp") and params.get("vision_encoder")):
        return {}
    try:
        from mlx_vlm.models.mistral5.config import from_consolidated
    except ImportError:
        return {}
    return from_consolidated(params)


def _keep_mlx_vlm_config_view_alive(model, override_dir):
    override_dir = str(override_dir)
    paths = list(getattr(model, "_unsloth_mlx_config_view_paths", ()))
    paths.append(override_dir)
    model._unsloth_mlx_config_view_paths = paths
    try:
        finalizers = list(getattr(model, "_unsloth_mlx_config_view_finalizers", ()))
        finalizers.append(weakref.finalize(model, shutil.rmtree, override_dir, ignore_errors=True))
        model._unsloth_mlx_config_view_finalizers = finalizers
    except TypeError:
        pass


class _MLXVLMConfigViewOwner:
    """Own a temporary load view until its lifetime moves to the model."""

    def __init__(self, local_path, original_local_path):
        self._path = str(local_path) if local_path else None
        self._finalizer = None
        if (
            self._path
            and original_local_path
            and self._path != str(original_local_path)
        ):
            self._finalizer = weakref.finalize(
                self,
                shutil.rmtree,
                self._path,
                ignore_errors=True,
            )

    def call(self, operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except Exception:
            self.cleanup()
            raise

    def cleanup(self):
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()

    def transfer_to(self, model):
        if self._finalizer is None:
            return
        try:
            _keep_mlx_vlm_config_view_alive(model, self._path)
        except Exception:
            self.cleanup()
            raise
        self._finalizer.detach()


_TOKENIZER_SIDECAR_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                            "vocab.json", "merges.txt", "chat_template.jinja", "chat_template.json")


def _mlx_saved_chat_template(folder):
    path = Path(folder)
    saved = _read_json_file(path / "tokenizer_config.json").get("chat_template")
    saved = saved or _read_json_file(path / "chat_template.json").get("chat_template")
    if isinstance(saved, list):
        saved = {entry["name"]: entry["template"] for entry in saved if isinstance(entry, dict)}
    named = dict(saved) if isinstance(saved, dict) else {"default": saved}
    files = {"default": path / "chat_template.jinja"}
    files.update((file.stem, file) for file in (path / "additional_chat_templates").glob("*.jinja"))
    named.update((name, file.read_text(encoding="utf-8")) for name, file in files.items() if file.is_file())
    named = {name: text for name, text in named.items() if isinstance(text, str) and text.strip()}
    return named["default"] if named.keys() == {"default"} else named or None


def _mlx_was_a_template_of_the_base(template, repo, token=None):
    from huggingface_hub import HfApi

    api, names = HfApi(token=token), ["chat_template.jinja", "tokenizer_config.json"]
    try:
        commits = [commit.commit_id for commit in api.list_repo_commits(repo)]
        place = 0
        while place < len(commits):
            files = api.get_paths_info(repo, names, revision=commits[place], expand=True)
            if not files:
                break
            files = [file for file in files if file.path == names[0]] or files
            with tempfile.TemporaryDirectory(prefix="unsloth_mlx_template_") as folder:
                for file in files:
                    api.hf_hub_download(repo, file.path, revision=commits[place], local_dir=folder)
                if _mlx_saved_chat_template(folder) == template:
                    return True
            place = 1 + min(commits.index(file.last_commit.oid) for file in files)
    except Exception:
        pass
    return False


def _mlx_lora_chat_template(adapter_dir, base_dir, repo, revision, token=None):
    template = _mlx_saved_chat_template(adapter_dir) if adapter_dir else None
    current = _mlx_saved_chat_template(base_dir) if template and base_dir else None
    if template == current:
        return None
    # Without a revision the base may have been repaired since the LoRA was trained.
    if (current and revision is None and not os.path.isdir(repo)
            and _mlx_was_a_template_of_the_base(template, repo, token)):
        print(f"Unsloth: this LoRA was saved with an earlier chat template of '{repo}'. Using the current one.")
        return None
    return template


def _mlx_adapter_changed_the_tokens(tokenizer, path):
    settings = _read_json_file(path / "tokenizer_config.json")
    for name in ("bos_token", "eos_token", "pad_token", "unk_token"):
        token = settings.get(name)
        token = token.get("content") if isinstance(token, dict) else token
        if token != getattr(tokenizer, name, None):
            return True
    added = _read_json_file(path / "tokenizer.json").get("added_tokens") or []
    known = {index: token.content for index, token in tokenizer.added_tokens_decoder.items()}
    return {token["id"]: token["content"] for token in added} != known


def _load_mlx_lm_tokenizer(
    model_path, adapter_dir, tokenizer_config, config, repo=None, revision=None, hf_token=None,
):
    from mlx_lm.utils import load_tokenizer

    base_config = _read_json_file(Path(model_path) / "config.json")

    def load(path, template):
        settings = {**tokenizer_config, **({"chat_template": template} if template else {})}
        with _mlx_tokenizer_loading_scope(tokenizer_config.get("trust_remote_code", False), base_config):
            return load_tokenizer(path, settings, eos_token_ids=config.get("eos_token_id", None))

    if not adapter_dir:
        return load(model_path, None)
    path = Path(adapter_dir)
    written_in_python = bool(_read_json_file(Path(model_path) / "tokenizer_config.json").get("chat_template_type"))
    template = None if written_in_python else _mlx_lora_chat_template(
        path, model_path, str(repo or model_path), revision, hf_token,
    )
    # Given here and not set later: mlx-lm reads the thinking and tool markers from it.
    tokenizer = load(model_path, template)
    if not all((path / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json")):
        return tokenizer
    try:
        if not _mlx_adapter_changed_the_tokens(tokenizer, path):
            return tokenizer
        if written_in_python:
            reason = "the chat format of its base is written in Python"
        else:
            own = load(path, tokenizer.chat_template)
            rows = (config.get("text_config") or config).get("vocab_size") or 0
            if max(own.get_vocab().values()) < max(rows, 1 + max(tokenizer.get_vocab().values())):
                # Repairs and the GGUF export look the base model up by this name.
                own._tokenizer.name_or_path = tokenizer.name_or_path
                # mlx-lm < 0.32 stops only at the model's end tokens. Muse gets these two by the model's config.json.
                own.eos_token_ids = tokenizer.eos_token_ids | ({own.eos_token_id} - {None, tokenizer.eos_token_id})
                own._response_format = getattr(tokenizer, "_response_format", {})
                return own
            reason = "it has more tokens than the model"
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
    warnings.warn(
        f"Unsloth: the tokenizer saved with this LoRA is not used ({reason}). Using the base model's tokenizer"
        + (" with the LoRA's chat template." if template else "."),
        stacklevel=2,
    )
    return tokenizer


def _tokenizer_compat_sidecars(local_path):
    """Tokenizer files in `tokenizer-compat/`, which Qwen4 ships for loaders without remote code; used when there is no root tokenizer.json."""
    compat = os.path.join(local_path, "tokenizer-compat")
    if os.path.isfile(os.path.join(local_path, "tokenizer.json")) or not os.path.isfile(os.path.join(compat, "tokenizer.json")):
        return {}
    return {name: os.path.abspath(os.path.join(compat, name)) for name in _TOKENIZER_SIDECAR_FILES
            if os.path.isfile(os.path.join(compat, name))}


def _materialize_mlx_vlm_config_override(
    local_path,
    config_data,
    *,
    normalize_tokenizer_config=False,
    supports_list_extra_special_tokens=None,
    allow_tokenizer_remote_code=True,
):
    """Return a load path whose sidecars are compatible with mlx-vlm loaders."""
    # Also reached by callers that then load through mlx-vlm directly (Unsloth Studio's memory preflight).
    _keep_qwen4_ngram_tables_resident((config_data or {}).get("model_type"))
    if not local_path:
        return local_path, config_data
    patched_files = {}
    linked_files = _tokenizer_compat_sidecars(local_path)
    # Persist a caller-corrected config only when a config.json sidecar exists to differ from; an absent config.json must not force a temporary view.
    source_config_path = os.path.join(local_path, "config.json")
    if os.path.exists(source_config_path):
        if _read_json_file(source_config_path) != config_data:
            patched_files["config.json"] = config_data

    corrected_model_type = _deepseek_ocr_config_model_type(config_data)
    patched_config = config_data
    if (
        corrected_model_type is not None
        and config_data.get("model_type") != corrected_model_type
    ):
        patched_config = dict(config_data)
        patched_config["model_type"] = corrected_model_type
        # Drop the Torch remote-code auto_map so AutoProcessor does not import incompatible DeepSeek OCR Torch modules during MLX loads.
        patched_config.pop("auto_map", None)
        patched_files["config.json"] = patched_config

    if normalize_tokenizer_config or not allow_tokenizer_remote_code:
        tokenizer_config = _read_json_file(
            linked_files.get("tokenizer_config.json")
            or os.path.join(local_path, "tokenizer_config.json")
        )
        patched_tokenizer_config = tokenizer_config
        patched_tokenizer = False
        if normalize_tokenizer_config:
            patched_tokenizer_config, patched_tokenizer = (
                _normalize_tokenizer_config_extra_special_tokens(
                    patched_tokenizer_config,
                    supports_list_extra_special_tokens=supports_list_extra_special_tokens,
                )
            )
        if not allow_tokenizer_remote_code and os.path.isfile(os.path.join(local_path, "tokenizer.json")):
            auto_map = patched_tokenizer_config.get("auto_map")
            if isinstance(auto_map, dict) and auto_map:
                patched_tokenizer_config = dict(patched_tokenizer_config)
                patched_tokenizer_config.pop("auto_map", None)
                patched_tokenizer = True
        if patched_tokenizer:
            patched_files["tokenizer_config.json"] = patched_tokenizer_config

        model_auto_map = patched_config.get("auto_map")
        if not allow_tokenizer_remote_code and isinstance(model_auto_map, dict):
            patched_model_config = dict(patched_config)
            patched_model_config.pop("auto_map", None)
            patched_config = patched_model_config
            patched_files["config.json"] = patched_model_config

    if config_data.get("model_type") == "llava":
        processor_config = _read_json_file(
            os.path.join(local_path, "processor_config.json")
        )
        if processor_config.get("processor_class") == "LlavaProcessor":
            patched_processor_config = dict(processor_config)
            vision_config = config_data.get("vision_config")
            if not isinstance(vision_config, dict):
                vision_config = {}
            if patched_processor_config.get("patch_size") is None:
                patch_size = vision_config.get("patch_size")
                if (
                    isinstance(patch_size, int)
                    and not isinstance(patch_size, bool)
                    and patch_size > 0
                ):
                    patched_processor_config["patch_size"] = patch_size
            if patched_processor_config.get("vision_feature_select_strategy") is None:
                strategy = config_data.get("vision_feature_select_strategy")
                if strategy in {"default", "full"}:
                    patched_processor_config["vision_feature_select_strategy"] = strategy
            if patched_processor_config != processor_config:
                patched_files["processor_config.json"] = patched_processor_config

    if not patched_files and not linked_files:
        return local_path, config_data

    override_dir = tempfile.mkdtemp(prefix="unsloth_mlx_vlm_config_")
    try:
        sources = {name: os.path.abspath(os.path.join(local_path, name)) for name in os.listdir(local_path)}
        sources.update(linked_files)
        for name, src in sources.items():
            if name in patched_files:
                continue
            try:
                os.symlink(src, os.path.join(override_dir, name))
            except FileExistsError:
                pass
        for name, data in patched_files.items():
            with open(os.path.join(override_dir, name), "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
    except Exception:
        shutil.rmtree(override_dir, ignore_errors=True)
        raise
    if corrected_model_type is not None and "config.json" in patched_files:
        print(
            "Unsloth: Routing DeepSeek OCR checkpoint through "
            f"mlx-vlm model_type={corrected_model_type!r}."
        )
    return override_dir, patched_config


_TOKENIZER_LOAD_LOCK = threading.RLock()
_TOKENIZER_LOAD_STATE = threading.local()


def _remote_code_reference(metadata, auto_class):
    auto_map = metadata.get("auto_map", {})
    reference = auto_map.get(auto_class) if isinstance(auto_map, dict) else (
        auto_map if auto_class == "AutoTokenizer" else None
    )
    if isinstance(reference, (list, tuple)):
        reference = next((item for item in reversed(reference) if item), None)
    return reference if isinstance(reference, str) else None


class _MLXRemoteCodeError(ValueError):
    pass


def _raise_mlx_remote_code_refusal(model_path, error, *, tokenizer_only=False):
    if "trust_remote_code" not in str(error) and "custom code" not in str(error):
        return
    for filename, auto_class in (
        ("processor_config.json", "AutoProcessor"),
        ("preprocessor_config.json", "AutoProcessor"),
        ("config.json", "AutoProcessor"),
        ("tokenizer_config.json", "AutoTokenizer"),
        ("preprocessor_config.json", "AutoImageProcessor"),
    ):
        if tokenizer_only and auto_class != "AutoTokenizer":
            continue
        reference = _remote_code_reference(
            _read_json_file(os.path.join(str(model_path), filename)), auto_class,
        )
        if reference:
            code_file = reference.split("--")[-1].rsplit(".", 1)[0] + ".py"
            raise _MLXRemoteCodeError(
                f"Unsloth: loading {model_path} requires {code_file} "
                f"(declared in {filename}). Pass trust_remote_code=True "
                "to allow this repository's custom code."
            ) from error


# mlx-lm < 0.32 and mlx-vlm exec a config.json `model_file` unchecked, so trust is scoped here and handed to releases that take their own `trust_remote_code`.
_MLX_MODEL_FILE_TRUST = contextvars.ContextVar("unsloth_mlx_model_file_trust", default=False)
# What the caller of from_pretrained asked for: load_in_4bit=True is also the default. Every other False asks for nothing.
_MLX_LOAD_ARGUMENTS = contextvars.ContextVar("unsloth_mlx_load_arguments", default=frozenset())
_MLX_QUANTIZATION_ARGUMENTS = frozenset((
    "load_in_4bit", "load_in_8bit", "load_in_16bit", "load_in_fp8", "load_in_mxfp4", "load_in_nvfp4", "full_finetuning",
    "q_bits", "q_group_size", "q_mode", "mlx_quantization_config", "quantization_config", "quant_predicate",
    "quantize_modules", "modules_to_quantize", "mlx_quantize_modules", "quantize_embeddings", "force_requantize",
))


def _mlx_lm_declared_model_file(arguments):
    model_config = arguments.get("model_config") or {}
    model_path = arguments.get("model_path")
    # mlx-lm applies model_config over config.json, so an explicit model_file (even None) wins.
    if isinstance(model_config, Mapping) and "model_file" in model_config:
        return model_path, model_config["model_file"]
    model_file = None
    if model_path is not None:
        model_file = _read_json_file(os.path.join(str(model_path), "config.json")).get("model_file")
    return model_path, model_file


def _mlx_vlm_declared_model_file(arguments):
    config = arguments.get("config")
    model_path = arguments.get("model_path")
    if model_path is None or not isinstance(config, Mapping):
        return model_path, None
    return model_path, config.get("model_file")


def _model_file_inside(model_path, model_file):
    if model_path is None or not isinstance(model_file, str) or not model_file.endswith(".py"):
        return False
    if os.path.isabs(model_file):
        return False
    # Lexical, not realpath: Hub snapshot files are symlinks into blobs/.
    root = os.path.normpath(os.path.abspath(str(model_path)))
    target = os.path.normpath(os.path.join(root, model_file))
    return os.path.commonpath([root, target]) == root


def _guard_mlx_model_file_loader(module, name, declared_model_file, required_parameter):
    original = getattr(module, name, None)
    if original is None or getattr(original, "_unsloth_model_file_guard", False):
        return
    try:
        signature = inspect.signature(original)
    except (TypeError, ValueError):
        return
    if required_parameter not in signature.parameters:
        return
    forwards_trust = "trust_remote_code" in signature.parameters

    @wraps(original)
    def guarded(*args, **kwargs):
        try:
            arguments = signature.bind(*args, **kwargs).arguments
        except TypeError:
            return original(*args, **kwargs)
        model_path, model_file = declared_model_file(arguments)
        # Even trusted, only a .py inside the folder (what Studio's consent scan fingerprints).
        if model_file and not _model_file_inside(model_path, model_file):
            raise ValueError(
                f"Unsloth: The model at {model_path} names a model_file ({model_file!r}) outside "
                "its own folder. Refusing to run it."
            )
        if model_file and not (_MLX_MODEL_FILE_TRUST.get() or forwards_trust and arguments.get("trust_remote_code")):
            raise ValueError(
                f"Unsloth: The model at {model_path} requires importing and running a custom "
                f"module ({model_file!r}) to build its architecture. This is disabled by "
                "default. Pass trust_remote_code=True if you trust this model."
            )
        if forwards_trust and "trust_remote_code" not in arguments:
            kwargs["trust_remote_code"] = _MLX_MODEL_FILE_TRUST.get()
        return original(*args, **kwargs)

    guarded._unsloth_model_file_guard = True
    setattr(module, name, guarded)


def _install_mlx_model_file_guard():
    for module_name, name, declared_model_file, required_parameter in (
        ("mlx_lm.utils", "load_model", _mlx_lm_declared_model_file, "model_path"),
        ("mlx_vlm.utils", "get_model_and_args", _mlx_vlm_declared_model_file, "model_path"),
    ):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        _guard_mlx_model_file_loader(module, name, declared_model_file, required_parameter)


def _scoped_mlx_model_file_trust(from_pretrained):
    signature = inspect.signature(from_pretrained)

    @wraps(from_pretrained)
    def wrapper(*args, **kwargs):
        _install_mlx_model_file_guard()
        try:
            given = signature.bind(*args, **kwargs).arguments
        except TypeError:
            given = kwargs
        token = _MLX_MODEL_FILE_TRUST.set(bool(given.get("trust_remote_code", False)))
        arguments = _MLX_LOAD_ARGUMENTS.set(frozenset(
            name for name, value in {**given, **kwargs}.items()
            if value is not None and (value is not False or name == "load_in_4bit")
        ))
        try:
            return from_pretrained(*args, **kwargs)
        finally:
            _MLX_LOAD_ARGUMENTS.reset(arguments)
            _MLX_MODEL_FILE_TRUST.reset(token)

    return wrapper


def _tokenizer_model_type(model_path):
    config = _read_json_file(os.path.join(str(model_path), "config.json"))
    return (config or getattr(_TOKENIZER_LOAD_STATE, "base_config", None) or {}).get("model_type")


def _tokenizer_class_for_model_type(model_path):
    """gpt2-style repos keep bos/eos/unk only in the tokenizer class defaults, which a bare backend drops."""
    from transformers.models.auto.tokenization_auto import (
        TOKENIZER_MAPPING_NAMES, tokenizer_class_from_name,
    )

    model_type = _tokenizer_model_type(model_path)
    if not model_type:
        return None
    mapped = TOKENIZER_MAPPING_NAMES.get(model_type)
    if isinstance(mapped, (list, tuple)):
        mapped = next((item for item in reversed(mapped) if item), None)
    return tokenizer_class_from_name(mapped) if mapped else None


# Tekken tokenizer.json conversions shipped Llama-3's split, not tekken.json's config.pattern.
_MISTRAL_WRONG_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_MISTRAL_TEKKEN_SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _has_wrong_mistral_split(model_path):
    """Transformers' check also flags SentencePiece repos, and its fix_mistral_regex raises on 5.5."""
    model_type = _tokenizer_model_type(model_path)
    if model_type not in ("mistral", "mistral3", "voxtral", "ministral", "pixtral"):
        return False
    pre_tokenizer = _read_json_file(os.path.join(str(model_path), "tokenizer.json")).get("pre_tokenizer") or {}
    first = (pre_tokenizer.get("pretokenizers") or [{}])[0] if pre_tokenizer.get("type") == "Sequence" else {}
    pattern = first.get("pattern") or {}
    return first.get("type") == "Split" and pattern.get("Regex") == _MISTRAL_WRONG_SPLIT_PATTERN


def _load_mlx_tokenizer(model_path, *args, _auto_loader=None, **kwargs):
    """AutoTokenizer in transformers 5.x fails on configs that raise AttributeError or KeyError."""
    import transformers
    from packaging.version import Version
    from transformers import AutoTokenizer, PretrainedConfig, PreTrainedTokenizerFast
    from transformers.models.auto import tokenization_auto
    from transformers.models.auto.tokenization_auto import (
        get_tokenizer_config, tokenizer_class_from_name,
    )

    auto_loader = _auto_loader or AutoTokenizer.from_pretrained
    # A missing trust_remote_code makes transformers prompt on stdin.
    kwargs.setdefault("trust_remote_code", False)
    metadata = get_tokenizer_config(model_path, **kwargs)
    class_name = metadata.get("tokenizer_class")
    remote = _remote_code_reference(metadata, "AutoTokenizer")
    tokenizer_class = None
    if class_name:
        tokenizer_class = tokenizer_class_from_name(class_name.removesuffix("Fast") + "Fast")
        if tokenizer_class is None:
            tokenizer_class = tokenizer_class_from_name(class_name)
    model_type_class = None if remote else _tokenizer_class_for_model_type(model_path)
    if tokenizer_class is None:
        tokenizer_class = model_type_class
    elif hasattr(transformers, "TokenizersBackend") and model_type_class is not None:
        if model_type_class.__name__ in (
            "TokenizersBackend", "PreTrainedTokenizerFast", "PythonBackend", "MistralCommonBackend",
        ):
            # Tekken repos declare LlamaTokenizerFast, which rebuilds a SentencePiece decoder over ByteLevel.
            tokenizer_class = transformers.TokenizersBackend
        elif (
            Version(transformers.__version__) < Version("5.7.0")
            and model_type_class.__name__.removesuffix("Fast") != class_name.removesuffix("Fast")
        ):
            # Pre-5.7 AutoTokenizer loads TokenizersBackend on any mismatch (DeepSeek-R1-Distill-Qwen).
            tokenizer_class = transformers.TokenizersBackend
        elif _tokenizer_model_type(model_path) in getattr(
            tokenization_auto, "MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS", (),
        ):
            tokenizer_class = model_type_class
    if not remote and (Path(model_path) / "tokenizer.json").is_file():
        if tokenizer_class is None or not issubclass(tokenizer_class, PreTrainedTokenizerFast):
            tokenizer_class = PreTrainedTokenizerFast
        tokenizer = tokenizer_class.from_pretrained(model_path, *args, **kwargs)
        if "fix_mistral_regex" not in kwargs and _has_wrong_mistral_split(model_path):
            from tokenizers import Regex, pre_tokenizers

            tokenizer.backend_tokenizer.pre_tokenizer[0] = pre_tokenizers.Split(
                Regex(_MISTRAL_TEKKEN_SPLIT_PATTERN), behavior="isolated",
            )
        return tokenizer
    # Tokenizer metadata selects the class; model validators have no role here.
    if class_name or remote:
        kwargs["config"] = PretrainedConfig()
    try:
        return auto_loader(model_path, *args, **kwargs)
    except ValueError as error:
        if not kwargs["trust_remote_code"]:
            _raise_mlx_remote_code_refusal(model_path, error, tokenizer_only=True)
        raise


@contextmanager
def _mlx_tokenizer_loading_scope(trust_remote_code=False, base_config=None):
    """Cover nested processor tokenizer loads without changing other threads."""
    from transformers import AutoTokenizer

    with _TOKENIZER_LOAD_LOCK:
        original_descriptor = AutoTokenizer.__dict__["from_pretrained"]
        original = getattr(_TOKENIZER_LOAD_STATE, "original", AutoTokenizer.from_pretrained)
        previous = getattr(_TOKENIZER_LOAD_STATE, "active", False)
        previous_config = getattr(_TOKENIZER_LOAD_STATE, "base_config", None)
        _TOKENIZER_LOAD_STATE.base_config = base_config
        _TOKENIZER_LOAD_STATE.active = True
        _TOKENIZER_LOAD_STATE.original = original

        refusals = []

        @classmethod
        def load(cls, model_path, *args, **kwargs):
            if not getattr(_TOKENIZER_LOAD_STATE, "active", False):
                return original(model_path, *args, **kwargs)
            kwargs["trust_remote_code"] = bool(trust_remote_code)
            try:
                return _load_mlx_tokenizer(
                    model_path, *args, _auto_loader=original, **kwargs,
                )
            except _MLXRemoteCodeError as error:
                refusals.append(error)
                raise

        AutoTokenizer.from_pretrained = load
        try:
            yield refusals
        finally:
            AutoTokenizer.from_pretrained = original_descriptor
            _TOKENIZER_LOAD_STATE.active = previous
            _TOKENIZER_LOAD_STATE.base_config = previous_config
            if not previous:
                del _TOKENIZER_LOAD_STATE.original


def _load_mlx_lm_with_strict_fallback(
    model_name,
    model_type,
    mlx_load,
    mlx_load_kwargs,
    hf_token=None,
    adapter_dir=None,
):
    """Load text models via mlx-lm, retrying strict=False only for registered extra-tensor mismatches, since its public load() does not expose strict=False."""
    from mlx_lm.utils import load_model

    tokenizer_config = mlx_load_kwargs.get("tokenizer_config") or {}
    model_config = mlx_load_kwargs.get("model_config") or {}
    lazy = mlx_load_kwargs.get("lazy", False)
    revision = mlx_load_kwargs.get("revision")
    want_config = mlx_load_kwargs.get("return_config", False)

    with _temporary_hf_token_env(hf_token):
        model_path = _mlx_download(model_name, revision=revision)
    model_config = _mlx_lm_config_backfill(model_name, model_path, model_config)

    try:
        model, config = load_model(
            model_path,
            lazy=lazy,
            model_config=model_config,
        )
    except TypeError as error:
        _raise_if_incomplete_mlx_config(model_name, model_type, str(error), error)
        raise
    except ValueError as error:
        message = str(error)
        # Active-layer QK-norm weights are load-bearing: never strict=False past them; the dead KV-sharing tail still falls through to the fallback.
        _raise_if_qk_norm_version_gap(model_type, message, error)
        rule = _KNOWN_MLX_LM_STRICT_FALLBACKS.get(model_type)
        if rule is None or not _message_matches_known_fallback(message, rule):
            raise
        print(rule["notice"])
        model, config = load_model(
            model_path,
            lazy=lazy,
            strict=False,
            model_config=model_config,
        )

    tokenizer = _load_mlx_lm_tokenizer(
        model_path, adapter_dir, tokenizer_config, config, model_name, revision, hf_token,
    )
    if want_config:
        return model, tokenizer, config
    return model, tokenizer


def _mlx_download(path_or_hf_repo, revision=None, allow_patterns=None, download=None):
    """`download` (mlx-lm's), else the cached snapshot: huggingface_hub 1.26-2.1.1 lists the tree for a pinned commit offline."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import LocalEntryNotFoundError, OfflineModeIsEnabled

    if download is None:
        import mlx_lm.utils as mlx_lm_utils

        download = mlx_lm_utils._download
    try:
        return download(path_or_hf_repo, revision=revision, allow_patterns=allow_patterns)
    except OfflineModeIsEnabled:
        pass
    hint = "Download it once with network access, or disable offline mode (HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE)."
    where = f"'{path_or_hf_repo}' (revision {revision or 'main'})"
    try:
        path = Path(snapshot_download(path_or_hf_repo, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError as error:
        if type(error) is not LocalEntryNotFoundError:
            raise
        missing_snapshot = LocalEntryNotFoundError(
            f"Unsloth: {where} is not in the Hugging Face cache and offline mode is enabled. {hint}"
        )
        # from_pretrained re-raises only this: mlx-vlm would retry the repo id and hide it.
        missing_snapshot._unsloth_offline_cache_miss = True
        raise missing_snapshot from error
    # No tree listing, so the Hub cannot check the folder; a strict=False load would skip a missing named shard.
    missing = [
        pattern for pattern in allow_patterns or ()
        if pattern.endswith(".safetensors")
        and not any(char in pattern for char in "*?[")
        and not (path / pattern).exists()
    ]
    if missing:
        raise LocalEntryNotFoundError(
            f"Unsloth: {where} is cached without {', '.join(missing)} and offline mode is enabled. {hint}"
        )
    return path


def _download_missing_index_shards(model_name, local_path, revision, download):
    """Fetch index-mapped shards mlx-lm's `model*.safetensors` default skipped; mlx-vlm drops absent ones."""
    if os.path.isdir(model_name):
        return local_path
    stem = "consolidated" if _mistral5_params_config(local_path) else "model"
    try:
        with open(os.path.join(local_path, f"{stem}.safetensors.index.json")) as file:
            weight_map = json.load(file).get("weight_map") or {}
    except (OSError, ValueError, AttributeError):
        return local_path
    missing = sorted(
        {shard for shard in weight_map.values()
         if isinstance(shard, str) and not os.path.exists(os.path.join(local_path, shard))}
    )
    if not missing:
        return local_path
    # Pin to the fetched `snapshots/<sha>`: a re-resolved branch could return only these shards.
    snapshot = os.path.basename(os.path.normpath(local_path))
    if re.fullmatch(r"[0-9a-f]{40}", snapshot):
        revision = snapshot
    return str(download(model_name, revision=revision, allow_patterns=missing))


def _mlx_lm_metadata_allow_patterns():
    return [
        "*.json",
        "*.py",
        "tokenizer.model",
        "*.tiktoken",
        "tiktoken.model",
        "*.txt",
        "*.jsonl",
        "*.jinja",
    ]


def _link_or_copy_path(src, dst):
    try:
        os.symlink(src, dst)
        return
    except FileExistsError:
        return
    except OSError:
        pass

    try:
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            os.link(src, dst)
        return
    except FileExistsError:
        return
    except OSError:
        pass

    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def _mlx_lm_snapshot_view(model_path, *, weight_files=()):
    src_root = Path(model_path).resolve()
    dst_root = Path(tempfile.mkdtemp(prefix="unsloth_mlx_dist_view_"))
    allowed_weights = {str(file) for file in (weight_files or ())}
    for root, dirs, files in os.walk(src_root):
        rel_root = os.path.relpath(root, src_root)
        dst_dir = dst_root if rel_root == "." else dst_root / rel_root
        dst_dir.mkdir(parents=True, exist_ok=True)
        for directory in dirs:
            (dst_dir / directory).mkdir(exist_ok=True)
        for name in files:
            rel_file = name if rel_root == "." else os.path.join(rel_root, name)
            is_weight = name.endswith(".safetensors")
            if (
                is_weight
                and rel_file not in allowed_weights
                and name not in allowed_weights
            ):
                continue
            src = os.path.join(root, name)
            dst = dst_dir / name
            _link_or_copy_path(src, dst)
    return dst_root


@contextmanager
def _temporary_mlx_lm_snapshot_view(model_path, *, weight_files=()):
    view_path = _mlx_lm_snapshot_view(model_path, weight_files=weight_files)
    try:
        yield view_path
    finally:
        shutil.rmtree(view_path, ignore_errors=True)


def _load_mlx_lm_distributed(
    model_name,
    model_type,
    mlx_load_kwargs,
    *,
    pipeline_group=None,
    tensor_group=None,
    hf_token=None,
):
    """Place before loading shards: later sharding defeats pipeline parallelism's memory savings."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_model, load_tokenizer

    pipeline_group, tensor_group = _mlx_active_distributed_groups(
        pipeline_group,
        tensor_group,
    )
    tokenizer_config = mlx_load_kwargs.get("tokenizer_config") or {}
    model_config = mlx_load_kwargs.get("model_config") or {}
    revision = mlx_load_kwargs.get("revision")
    want_config = mlx_load_kwargs.get("return_config", False)

    with _temporary_hf_token_env(hf_token):
        model_path = _mlx_download(
            model_name,
            revision=revision,
            allow_patterns=_mlx_lm_metadata_allow_patterns(),
        )
        model_config = _mlx_lm_config_backfill(model_name, model_path, model_config)
        with _temporary_mlx_lm_snapshot_view(model_path) as metadata_model_path:
            try:
                model, config = load_model(
                    metadata_model_path,
                    lazy=True,
                    strict=False,
                    model_config=model_config,
                )
            except TypeError as error:
                _raise_if_incomplete_mlx_config(model_name, model_type, str(error), error)
                raise

            mode = _mlx_distributed_sharding_mode(
                model,
                pipeline_group=pipeline_group,
                tensor_group=tensor_group,
                model_name=model_name,
            )
            if mode == "tensor":
                tensor_load_kwargs = dict(mlx_load_kwargs)
                tensor_load_kwargs["lazy"] = True
                tensor_load_kwargs["return_config"] = True
                model, tokenizer, config = _load_mlx_lm_with_strict_fallback(
                    model_name,
                    model_type,
                    None,
                    tensor_load_kwargs,
                    hf_token=hf_token,
                )
                _apply_mlx_distributed_sharding(
                    model,
                    tensor_group=tensor_group,
                    model_name=model_name,
                )
                _eval_in_chunks(model.parameters())
                mx.eval(mx.distributed.all_sum(mx.array(1.0), stream=mx.cpu))
                if want_config:
                    return model, tokenizer, config
                return model, tokenizer

            if mode == "pipeline":
                _apply_mlx_distributed_sharding(
                    model,
                    pipeline_group=pipeline_group,
                    model_name=model_name,
                )
                try:
                    with open(
                        metadata_model_path / "model.safetensors.index.json",
                        "r",
                    ) as file:
                        index_data = json.load(file)
                        weight_index = index_data.get("weight_map")
                        if not isinstance(weight_index, dict):
                            raise ValueError(
                                "Unsloth: MLX pipeline distributed loading requires a "
                                "valid 'weight_map' in model.safetensors.index.json."
                            )
                except FileNotFoundError as error:
                    raise ValueError(
                        "Unsloth: MLX pipeline distributed loading requires a "
                        "converted MLX checkpoint with model.safetensors.index.json."
                    ) from error

                local_files = set()
                for key, _value in tree_flatten(model.parameters()):
                    for indexed_key in _mlx_pipeline_index_keys_for_parameter(
                        key,
                        weight_index,
                    ):
                        file_name = weight_index.get(indexed_key)
                        if file_name is None:
                            raise ValueError(
                                "Unsloth: MLX pipeline distributed loading is only "
                                "supported for converted MLX models with indexed weights."
                            )
                        local_files.add(file_name)

        _mlx_download(model_name, revision=revision, allow_patterns=sorted(local_files))
        final_model_path = _mlx_lm_snapshot_view(model_path, weight_files=local_files)
        cleanup_final_model_path = True

        try:
            with _mlx_tokenizer_loading_scope(tokenizer_config.get("trust_remote_code", False)):
                tokenizer = load_tokenizer(
                    final_model_path,
                    tokenizer_config,
                    eos_token_ids=config.get("eos_token_id", None),
                )
            model, _config = load_model(
                final_model_path,
                lazy=True,
                strict=False,
                model_config=model_config,
            )
            config = _config
            _apply_mlx_distributed_sharding(
                model,
                pipeline_group=pipeline_group,
                tensor_group=tensor_group,
                model_name=model_name,
            )
            _eval_in_chunks(model.parameters())

            if pipeline_group is not None or tensor_group is not None:
                mx.eval(mx.distributed.all_sum(mx.array(1.0), stream=mx.cpu))
        finally:
            if cleanup_final_model_path:
                shutil.rmtree(final_model_path, ignore_errors=True)

    if want_config:
        return model, tokenizer, config
    return model, tokenizer


def _resolve_distributed_runtime_quantization(
    model_name,
    quantization_spec,
    *,
    distributed_requested,
    want_runtime_quant,
):
    if not distributed_requested or not want_runtime_quant:
        return quantization_spec, want_runtime_quant
    if quantization_spec.source == "load_in_4bit":
        warnings.warn(
            "Unsloth: distributed MLX inference does not support runtime "
            f"quantization for '{model_name}'. Loading the full-precision MLX "
            "checkpoint instead of applying the default load_in_4bit=True. "
            "Use a pre-quantized MLX repo for distributed quantized inference.",
            stacklevel=3,
        )
        return (
            _MLXQuantizationSpec(
                enabled=False,
                source="distributed_full_precision",
                quantize_modules=quantization_spec.quantize_modules,
                has_callable_predicate=quantization_spec.has_callable_predicate,
                force_requantize=quantization_spec.force_requantize,
            ),
            False,
        )
    raise ValueError(
        "Unsloth: distributed MLX inference requires a pre-quantized "
        "or full-precision MLX repo. Runtime MLX quantization while "
        "sharding is unsupported; use an mlx-community *-4bit/*-8bit "
        "repo or load without quantized load flags."
    )


def _mlx_pipeline_index_keys_for_parameter(key, weight_index):
    yield key
    if not key.endswith(".weight"):
        return
    prefix = key[:-len(".weight")]
    for suffix in (".scales", ".biases", ".bias"):
        sibling = f"{prefix}{suffix}"
        if sibling in weight_index:
            yield sibling


def _load_mlx_vlm_with_extra_weight_filter(
    model_name,
    model_type,
    vlm_load,
    vlm_kwargs,
    hf_token=None,
):
    _patch_deepseek_ocr_transformers_import_compat(model_type)
    _patch_glm5_next_quantization_aliases(model_type)
    try:
        with _temporary_hf_token_env(hf_token):
            return vlm_load(model_name, **vlm_kwargs)
    except TypeError as error:
        # The retry below runs after a ValueError, so config already built: unguarded.
        _raise_if_incomplete_mlx_config(
            model_name, model_type, str(error), error, library="mlx-vlm",
        )
        raise
    except ValueError as error:
        message = str(error)
        # QK-norm weights are load-bearing: check before the extra-weight filter.
        _raise_if_qk_norm_version_gap(model_type, message, error)
        rule = _KNOWN_VLM_EXTRA_WEIGHT_FILTERS.get(model_type)
        if rule is None or not _message_matches_known_fallback(message, rule):
            raise

        print(rule["notice"])
        import mlx.nn as nn

        allowed_extra = rule["allowed_extra"]

        # nn.Module.load_weights is patched process-globally; the lock serializes retries and the owner check preserves concurrent native loads.
        with _LOAD_WEIGHTS_PATCH_LOCK:
            original_load_weights = nn.Module.load_weights
            retry_thread = threading.get_ident()

            def _load_weights_without_projection_quant_state(self, file_or_weights, strict=True):
                if threading.get_ident() != retry_thread:
                    return original_load_weights(
                        self, file_or_weights, strict=strict
                    )
                if isinstance(file_or_weights, list):
                    file_or_weights = [
                        (key, value)
                        for key, value in file_or_weights
                        if (
                            key not in allowed_extra
                            and not (
                                rule.get("allow_shared_kv", False)
                                and _gemma4_unused_shared_kv_weight(self, key)
                            )
                        )
                    ]
                return original_load_weights(self, file_or_weights, strict=strict)

            nn.Module.load_weights = _load_weights_without_projection_quant_state
            try:
                with _temporary_hf_token_env(hf_token):
                    return vlm_load(model_name, **vlm_kwargs)
            except ValueError as retry_error:
                # Filtering extras can unmask a q_norm/k_norm version gap on retry; surface the actionable error instead of the raw one.
                _raise_if_qk_norm_version_gap(model_type, str(retry_error), retry_error)
                raise
            finally:
                nn.Module.load_weights = original_load_weights


def _load_mlx_vlm_distributed(
    model_name,
    model_type,
    *,
    pipeline_group=None,
    tensor_group=None,
    hf_token=None,
    revision=None,
    config_override_data=None,
    allow_remote_code=False,
):
    pipeline_group, tensor_group = _mlx_active_distributed_groups(
        pipeline_group,
        tensor_group,
    )
    mode = "tensor" if tensor_group is not None else "pipeline"
    model_label = f"'{model_name}'"
    if model_type:
        model_label = f"{model_label} (model_type={model_type!r})"
    _patch_glm5_next_quantization_aliases(model_type)

    try:
        from mlx_vlm.utils import get_model_path, sharded_load
    except ImportError as error:
        raise ImportError(
            "Unsloth: distributed MLX VLM inference requires mlx-vlm with "
            "sharded_load support. Install or upgrade mlx-vlm on Apple Silicon."
        ) from error
    sharded_load = _bind_mlx_vlm_processor_loader(
        sharded_load,
        allow_remote_code=allow_remote_code,
    )

    try:
        with _temporary_hf_token_env(hf_token):
            resolved_path = str(_mlx_download(
                model_name,
                revision=revision,
                download=lambda repo, revision, allow_patterns: get_model_path(repo, revision=revision),
            ))
            load_config = config_override_data or _read_json_file(
                os.path.join(resolved_path, "config.json")
            )
            load_target, _ = _materialize_mlx_vlm_config_override(
                resolved_path,
                load_config,
                normalize_tokenizer_config=True,
            )
            temporary_view = str(load_target) != resolved_path
            try:
                model, processor = sharded_load(
                    load_target,
                    tensor_group=tensor_group,
                    pipeline_group=pipeline_group,
                )
            except Exception:
                if temporary_view:
                    shutil.rmtree(load_target, ignore_errors=True)
                raise
            if temporary_view:
                _keep_mlx_vlm_config_view_alive(model, load_target)
            return model, processor
    except ValueError as error:
        message = str(error)
        lower_message = message.lower()
        support_error = (
            "does not support" in lower_message
            or "not supported" in lower_message
            or "unsupported model type" in lower_message
        )
        if not support_error:
            raise
        raise ValueError(
            f"Unsloth: {model_label} does not support MLX {mode} parallel "
            f"VLM inference through mlx-vlm. {message}"
        ) from error
    except TypeError as error:
        message = str(error)
        _raise_if_incomplete_mlx_config(
            model_name, model_type, message, error, library="mlx-vlm",
        )
        if "tensor_group" not in message and "pipeline_group" not in message:
            raise
        raise ImportError(
            "Unsloth: distributed MLX VLM inference requires a newer mlx-vlm "
            "with sharded_load(repo, tensor_group=..., pipeline_group=...) support."
        ) from error


def _read_json_file(path):
    """Read a JSON object, returning an empty dict for missing/bad sidecars."""
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError, OSError, UnicodeDecodeError):
        return {}
    # Non-object JSON (list/str/number/null) is as malformed; callers expect a dict.
    return data if isinstance(data, dict) else {}


def _is_processor_like_class(obj):
    """Security: a repo-chosen name could otherwise reach callables like transformers.pipeline."""
    if not isinstance(obj, type):
        return False
    try:
        from transformers.feature_extraction_utils import FeatureExtractionMixin
        from transformers.image_processing_base import ImageProcessingMixin
        from transformers.processing_utils import ProcessorMixin
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    except Exception:
        return False
    bases = (
        ProcessorMixin, ImageProcessingMixin, FeatureExtractionMixin,
        PreTrainedTokenizerBase,
    )
    try:
        return issubclass(obj, bases)
    except Exception:
        return False


def _resolve_mlx_vlm_processor_class(model_type, processor_class_name):
    """Resolve a custom mlx-vlm or Transformers processor class by name."""
    from .utils import _mlx_vlm_canonical_model_type
    module_type = _mlx_vlm_canonical_model_type(model_type)
    module_candidates = (
        f"mlx_vlm.models.{module_type}.processor",
        f"mlx_vlm.models.{module_type}.processing",
        f"mlx_vlm.models.{module_type}.processing_{module_type}",
    )
    for module_name in module_candidates:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        if processor_class_name:
            processor_class = getattr(module, processor_class_name, None)
        else:
            candidates = [getattr(module, name) for name in getattr(module, "__all__", ())
                          if name.endswith("Processor") and "ImageProcessor" not in name
                          and callable(getattr(getattr(module, name, None), "from_pretrained", None))]
            processor_class = candidates[0] if len(candidates) == 1 else None
        if isinstance(processor_class, type):
            return processor_class

    try:
        import transformers
        processor_class = getattr(transformers, processor_class_name or "", None)
        return processor_class if _is_processor_like_class(processor_class) else None
    except Exception:
        return None


def _load_declared_mlx_vlm_processor(model_path, model_type, **kwargs):
    """Construct a sidecar-declared processor with its installed components."""

    if not model_path or not os.path.isdir(str(model_path)):
        return None
    processor_config = _read_json_file(
        os.path.join(str(model_path), "processor_config.json")
    )
    preprocessor_config = _read_json_file(
        os.path.join(str(model_path), "preprocessor_config.json")
    )
    processor_class_name = (
        processor_config.get("processor_class")
        or preprocessor_config.get("processor_class")
    )
    processor_class = _resolve_mlx_vlm_processor_class(
        model_type, processor_class_name,
    )
    if processor_class is None or not str(
        getattr(processor_class, "__module__", "")
    ).startswith("mlx_vlm.models."):
        return None

    component_module = importlib.import_module(processor_class.__module__)
    inherited_resolver = getattr(
        processor_class, "get_possibly_dynamic_module", None,
    )
    scoped_processor_class = processor_class
    if inherited_resolver is not None:
        def resolve_component(class_name):
            component_class = getattr(component_module, class_name, None)
            if isinstance(component_class, type):
                return component_class
            return inherited_resolver(class_name)

        scoped_processor_class = type(
            processor_class.__name__,
            (processor_class,),
            {
                "__module__": processor_class.__module__,
                "get_possibly_dynamic_module": staticmethod(resolve_component),
            },
        )
    processor_load_path = model_path
    if not kwargs.get("trust_remote_code", False):
        config_data = _read_json_file(
            os.path.join(str(model_path), "config.json")
        )
        processor_load_path, _ = _materialize_mlx_vlm_config_override(
            str(model_path),
            config_data,
            allow_tokenizer_remote_code=False,
        )
    try:
        with _mlx_tokenizer_loading_scope(kwargs.get("trust_remote_code", False)):
            try:
                return scoped_processor_class.from_pretrained(processor_load_path, **kwargs)
            except AttributeError as error:
                if ("backend_tokenizer" not in str(error)
                        or "fix_mistral_regex" in kwargs):
                    raise
                # Transformers' regex repair expects a backend wrapper, not a raw Tokenizer.
                return scoped_processor_class.from_pretrained(
                    processor_load_path, **kwargs, fix_mistral_regex=False,
                )
    finally:
        if str(processor_load_path) != str(model_path):
            shutil.rmtree(processor_load_path, ignore_errors=True)


def _is_mlx_vlm_processor_resolution_error(error):
    """Return whether AutoProcessor failed before native MLX construction."""

    if isinstance(error, _MLXRemoteCodeError):
        return True
    message = str(error).lower()
    if isinstance(error, ValueError):
        return any(
            marker in message
            for marker in (
                "contains custom code which must be executed",
                "unrecognized processing class",
                "could not find module",
            )
        )
    return isinstance(error, ImportError) and "tensorflow" in message


def _is_degraded_mlx_vlm_processor(processor):
    """Whether a VLM processor came back without its tokenizer; a bare tokenizer counts as usable, since that is what a text-only repo yields."""
    if processor is None:
        return True
    if getattr(processor, "tokenizer", None) is not None:
        return False
    return not hasattr(processor, "encode")


def _inherit_mlx_vlm_processor_runtime(processor, repaired):
    """Carry mlx-vlm's runtime generation state onto a rebuilt processor."""

    chat_template = getattr(processor, "chat_template", None)
    if chat_template is not None and getattr(repaired, "chat_template", None) is None:
        repaired.chat_template = chat_template
    source_tokenizer = getattr(processor, "tokenizer", processor)
    target_tokenizer = getattr(repaired, "tokenizer", repaired)
    if source_tokenizer is not target_tokenizer:
        return repaired
    detokenizer = getattr(processor, "detokenizer", None)
    if detokenizer is not None:
        repaired.detokenizer = detokenizer
    stopping_criteria = getattr(source_tokenizer, "stopping_criteria", None)
    if stopping_criteria is not None:
        target_tokenizer.stopping_criteria = stopping_criteria
    return repaired


def _complete_mlx_vlm_processor_runtime(processor, model_path, eos_token_ids=None):
    tokenizer = getattr(processor, "tokenizer", processor)
    # mlx-vlm's load_processor leaves processors without decode() (depth, detection) bare.
    if not callable(getattr(tokenizer, "decode", None)):
        return processor
    try:
        if getattr(processor, "detokenizer", None) is None:
            from mlx_vlm.tokenizer_utils import load_tokenizer, NaiveStreamingDetokenizer
            try:
                detokenizer_class = load_tokenizer(Path(model_path), return_tokenizer=False)
                processor.detokenizer = detokenizer_class(tokenizer)
            except (AttributeError, TypeError, ValueError):
                processor.detokenizer = NaiveStreamingDetokenizer(tokenizer)
        if getattr(tokenizer, "stopping_criteria", None) is None:
            from mlx_vlm.utils import StoppingCriteria
            criteria_kwargs = {}
            if "additional_eos_token_ids" in inspect.signature(StoppingCriteria).parameters:
                criteria_kwargs["additional_eos_token_ids"] = getattr(
                    processor, "additional_eos_token_ids", (),
                )
            if eos_token_ids is None:
                eos_token_ids = getattr(tokenizer, "eos_token_ids", None)
                if eos_token_ids is None:
                    eos_token_ids = getattr(tokenizer, "eos_token_id", None)
                if eos_token_ids is None:
                    eos_token_ids = []
            tokenizer.stopping_criteria = StoppingCriteria(
                eos_token_ids, tokenizer, **criteria_kwargs,
            )
    except Exception as error:
        raise ValueError(
            f"Unsloth: cannot initialize generation for {type(processor).__name__} "
            f"with {type(tokenizer).__name__}: {error}"
        ) from error
    return processor


def _bind_mlx_vlm_processor_loader(load_callable, *, allow_remote_code=False):
    """Bind processor recovery to one mlx-vlm load without global mutation."""

    if not isinstance(load_callable, types.FunctionType):
        return load_callable
    processor_loader = load_callable.__globals__.get("load_processor")
    if not isinstance(processor_loader, types.FunctionType):
        return load_callable
    direct_processor_load = load_callable is processor_loader
    original_auto_processor = processor_loader.__globals__.get("AutoProcessor")
    if original_auto_processor is None:
        return load_callable

    class ScopedAutoProcessor:
        @classmethod
        def from_pretrained(cls, model_path, *args, **kwargs):
            processor_load_path = model_path
            call_kwargs = dict(kwargs)
            call_kwargs["trust_remote_code"] = bool(allow_remote_code)
            if not allow_remote_code and os.path.isdir(str(model_path)):
                config_data = _read_json_file(
                    os.path.join(str(model_path), "config.json")
                )
                model_type = config_data.get("model_type")
                processor_config = _read_json_file(
                    os.path.join(str(model_path), "processor_config.json")
                )
                processor_class = _resolve_mlx_vlm_processor_class(
                    model_type,
                    processor_config.get("processor_class"),
                )
                processor_owner = str(
                    getattr(processor_class, "__module__", "")
                )
                if (
                    model_type in {"molmo", "molmo2"}
                    and processor_owner.startswith("mlx_vlm.models.")
                ):
                    processor_load_path, _ = _materialize_mlx_vlm_config_override(
                        str(model_path),
                        config_data,
                        allow_tokenizer_remote_code=False,
                    )
            with _mlx_tokenizer_loading_scope(allow_remote_code) as refusals:
                try:
                    try:
                        processor = original_auto_processor.from_pretrained(
                            processor_load_path,
                            *args,
                            **call_kwargs,
                        )
                        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
                        if (isinstance(processor, PreTrainedTokenizerBase)
                                and getattr(processor, "image_processor", None) is None):
                            config_data = _read_json_file(
                                os.path.join(str(processor_load_path), "config.json")
                            )
                            native = _load_declared_mlx_vlm_processor(
                                processor_load_path, config_data.get("model_type"), **call_kwargs,
                            )
                            if native is not None:
                                processor = _inherit_mlx_vlm_processor_runtime(processor, native)
                    except Exception as error:
                        if not _is_mlx_vlm_processor_resolution_error(error):
                            raise
                        config_data = _read_json_file(
                            os.path.join(str(processor_load_path), "config.json")
                        )
                        processor = _load_declared_mlx_vlm_processor(
                            processor_load_path,
                            config_data.get("model_type"),
                            **call_kwargs,
                        )
                        if processor is None:
                            if refusals:
                                raise refusals[-1] from error
                            if not allow_remote_code:
                                _raise_mlx_remote_code_refusal(model_path, error)
                            raise
                        # A fallback that produced a processor outranks a refusal.
                        return processor
                    # mlx-vlm's AutoProcessor shim swallows refusals and returns only the image processor.
                    if refusals and _is_degraded_mlx_vlm_processor(processor):
                        raise refusals[-1]
                    return processor
                finally:
                    if str(processor_load_path) != str(model_path):
                        shutil.rmtree(processor_load_path, ignore_errors=True)

    processor_globals = dict(processor_loader.__globals__)
    processor_globals["AutoProcessor"] = ScopedAutoProcessor
    scoped_processor_loader = types.FunctionType(
        processor_loader.__code__,
        processor_globals,
        processor_loader.__name__,
        processor_loader.__defaults__,
        processor_loader.__closure__,
    )
    scoped_processor_loader.__kwdefaults__ = processor_loader.__kwdefaults__
    if direct_processor_load:
        return scoped_processor_loader

    load_globals = dict(load_callable.__globals__)
    load_globals["load_processor"] = scoped_processor_loader
    scoped_load = types.FunctionType(
        load_callable.__code__,
        load_globals,
        load_callable.__name__,
        load_callable.__defaults__,
        load_callable.__closure__,
    )
    scoped_load.__kwdefaults__ = load_callable.__kwdefaults__
    return scoped_load


def _build_vlm_image_processor_from_config(
    model_path, processor_config, preprocessor_config, model_type=None,
    *, trust_remote_code=False,
):
    """Recreate the image processor from saved processor sidecar configs."""
    image_config = processor_config.get("image_processor")
    if not isinstance(image_config, dict):
        image_config = preprocessor_config
    if not isinstance(image_config, dict):
        image_config = {}

    image_processor_type = (
        image_config.get("image_processor_type")
        or preprocessor_config.get("image_processor_type")
    )
    image_kwargs = dict(image_config)
    image_kwargs.pop("image_processor_type", None)
    image_kwargs.pop("processor_class", None)
    # Remote-code consent is the caller's to give, never the downloaded file's.
    image_kwargs.pop("trust_remote_code", None)

    if isinstance(image_processor_type, str) and image_processor_type.isidentifier():
        try:
            import transformers
            image_processor_class = getattr(transformers, image_processor_type, None)
            if _is_processor_like_class(image_processor_class):
                return image_processor_class(**image_kwargs)
        except Exception:
            pass
        # mlx-vlm image processors do not always inherit a Transformers base, so any class is accepted.
        try:
            image_processor_class = _resolve_mlx_vlm_processor_class(
                model_type, image_processor_type,
            )
            if isinstance(image_processor_class, type):
                return image_processor_class(**image_kwargs)
        except Exception:
            pass

    try:
        from transformers import AutoImageProcessor
        return AutoImageProcessor.from_pretrained(
            model_path, trust_remote_code=trust_remote_code,
        )
    except Exception:
        return None


def _repair_degraded_vlm_processor(
    processor,
    model_path,
    model_type,
    *,
    token=None,
    trust_remote_code=False,
):
    if processor is None or getattr(processor, "image_processor", None) is not None:
        return processor

    if not model_path or not os.path.isdir(str(model_path)):
        return processor

    processor_config = _read_json_file(
        os.path.join(str(model_path), "processor_config.json")
    )
    preprocessor_config = _read_json_file(
        os.path.join(str(model_path), "preprocessor_config.json")
    )
    processor_class_name = (
        processor_config.get("processor_class")
        or preprocessor_config.get("processor_class")
    )
    processor_class = _resolve_mlx_vlm_processor_class(
        model_type, processor_class_name,
    )
    if processor_class is None:
        return processor

    native_kwargs = {
        "use_fast": True,
        "trust_remote_code": trust_remote_code,
    }
    if token:
        native_kwargs["token"] = token
    try:
        repaired = _load_declared_mlx_vlm_processor(
            model_path,
            model_type,
            **native_kwargs,
        )
    except Exception:
        repaired = None
    if repaired is not None and getattr(repaired, "image_processor", None) is not None:
        return _inherit_mlx_vlm_processor_runtime(processor, repaired)

    image_processor = _build_vlm_image_processor_from_config(
        model_path, processor_config, preprocessor_config, model_type,
        trust_remote_code=trust_remote_code,
    )
    if image_processor is None:
        return processor

    tokenizer = getattr(processor, "tokenizer", None) or processor
    if tokenizer is None or not hasattr(tokenizer, "save_pretrained"):
        try:
            tokenizer_kwargs = {"trust_remote_code": trust_remote_code}
            if token:
                tokenizer_kwargs["token"] = token
            tokenizer = _load_mlx_tokenizer(model_path, **tokenizer_kwargs)
        except Exception:
            return processor

    chat_template = getattr(processor, "chat_template", None)
    if chat_template is not None and getattr(tokenizer, "chat_template", None) is None:
        tokenizer.chat_template = chat_template

    try:
        repaired = processor_class(
            image_processor=image_processor,
            tokenizer=tokenizer,
            chat_template=chat_template,
        )
    except TypeError:
        try:
            repaired = processor_class(
                image_processor=image_processor,
                tokenizer=tokenizer,
            )
        except Exception:
            return processor
    except Exception:
        return processor

    if chat_template is not None and getattr(repaired, "chat_template", None) is None:
        repaired.chat_template = chat_template
    return _inherit_mlx_vlm_processor_runtime(processor, repaired)


def _config_source_has_modality(package_dir: Path) -> bool:
    """Inspect config declarations without importing model packages."""

    candidates = (
        package_dir / "config.py",
        package_dir / f"{package_dir.name}.py",
        package_dir / "__init__.py",
    )
    for path in candidates:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            fields = {
                item.target.id for item in node.body
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
            }
            if fields.intersection(_VLM_MODALITY_CONFIG_FIELDS):
                return True
            # Built in __post_init__, as LFM3-Audio's audio_encoder_config.
            for item in ast.walk(node):
                if isinstance(item, ast.Assign) and not (isinstance(item.value, ast.Constant) and item.value.value is None):
                    for target in item.targets:
                        if (
                            isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                            and target.value.id == "self" and _names_modality_config(target.attr)
                        ):
                            return True
    return False


def _names_modality_config(name: str) -> bool:
    return name in _VLM_MODALITY_CONFIG_FIELDS or (
        name.endswith("_config") and ("audio" in name or "vision" in name)
    )


def _build_vlm_model_types():
    """Discover only model types whose mlx-vlm config declares a modality."""
    types_set = set()
    try:
        import mlx_vlm.models as vlm_models_pkg
        import pkgutil
        for finder, modname, ispkg in pkgutil.iter_modules(vlm_models_pkg.__path__):
            if not ispkg:
                continue
            if _config_source_has_modality(Path(finder.path) / modname):
                types_set.add(modname)
    except ImportError:
        pass

    try:
        from mlx_vlm.utils import MODEL_REMAPPING
        for src, tgt in MODEL_REMAPPING.items():
            if src in types_set or tgt in types_set:
                types_set.update((src, tgt))
    except (ImportError, AttributeError):
        pass

    return frozenset(types_set)


def _fix_missing_no_grad(model):
    """Some upstream modules use __new__ without __init__ (gemma4 AudioRelativePositionEmbedding)."""
    import mlx.nn as nn
    # _finish_load runs this for every load, and not every loader hands back an nn.Module.
    named_modules = getattr(model, "named_modules", None)
    if named_modules is None:
        return
    for _, mod in named_modules():
        if isinstance(mod, nn.Module):
            if not hasattr(mod, "_no_grad"):
                object.__setattr__(mod, "_no_grad", set())
            if not hasattr(mod, "_training"):
                object.__setattr__(mod, "_training", True)


def _gemma4_has_native_shared_kv(backbone):
    """Return whether mlx-vlm already threads Gemma4 shared K/V for training."""
    layers = getattr(backbone, "layers", None) or []
    previous_kvs = getattr(backbone, "previous_kvs", None)
    if (
        isinstance(previous_kvs, (list, tuple))
        and layers
        and len(previous_kvs) == len(layers)
    ):
        return True

    try:
        call_params = inspect.signature(backbone.__class__.__call__).parameters
    except (TypeError, ValueError):
        return False

    return "shared_kv_sink" in call_params


def _fix_gemma4_kv_sharing(model):
    """Before mlx-vlm 0.5.0, KV-shared layers recompute K/V from the wrong hidden state when cache=None."""
    lm = getattr(model, "language_model", None)
    if lm is None:
        return
    backbone = getattr(lm, "model", None)
    if backbone is None:
        return

    first_shared = getattr(backbone, "first_kv_shared_layer_idx", None)
    num_layers = getattr(backbone, "num_hidden_layers", None)
    if first_shared is None or num_layers is None or first_shared >= num_layers:
        return

    if _gemma4_has_native_shared_kv(backbone):
        return  # Native mlx-vlm shared_kv support

    cls = backbone.__class__
    if getattr(cls, "_kv_sharing_patched", False):
        return

    original_call = cls.__call__

    def patched_call(self, inputs=None, inputs_embeds=None, mask=None,
                     cache=None, per_layer_inputs=None, **kwargs):
        if cache is None:
            # Read n_stores from the live instance so a second Gemma4 variant with a different first_kv_shared_layer_idx is not given the first model's count.
            n_stores = getattr(self, "first_kv_shared_layer_idx", None)
            if n_stores is None:
                n_stores = 0
            # Gradient checkpointing threads only _SharedKVSlot K/V through the recomputed region; any other cache drops shared-layer grads.
            from .utils import _SharedKVSlot
            cache = [_SharedKVSlot() for _ in range(int(n_stores))]
        return original_call(
            self, inputs=inputs, inputs_embeds=inputs_embeds, mask=mask,
            cache=cache, per_layer_inputs=per_layer_inputs, **kwargs,
        )

    cls.__call__ = patched_call
    cls._kv_sharing_patched = True
    n_shared = num_layers - first_shared
    print(f"Unsloth: Fixed Gemma4 KV-sharing for training "
          f"({n_shared} shared layers now read correct K/V).")


def _fix_qwen35_attention_cache(model):
    """mlx-vlm's Qwen3.5 attention reads cache.offset without a None check."""
    try:
        import importlib
        mod = importlib.import_module("mlx_vlm.models.qwen3_5.language")
        attn_cls = getattr(mod, "Qwen3_5Attention", None)
        if attn_cls is None:
            return
    except (ImportError, AttributeError):
        return

    if getattr(attn_cls, "_unsloth_cache_patched", False):
        return

    original_attn_call = attn_cls.__call__

    def patched_attn_call(self, x, mask=None, cache=None, position_ids=None, *args, **kwargs):
        if cache is None and position_ids is None:
            import mlx.core as mx
            L = x.shape[1]
            position_ids = mx.arange(L)
            position_ids = mx.expand_dims(position_ids, axis=0)
            position_ids = mx.tile(position_ids, (3, 1, 1))
        return original_attn_call(self, x, mask, cache, position_ids, *args, **kwargs)

    attn_cls.__call__ = patched_attn_call
    attn_cls._unsloth_cache_patched = True
    print("Unsloth: Fixed Qwen3.5 attention for training (cache=None).")


def _fix_gemma3_vision_post_layernorm_eps(model):
    """mlx-vlm builds post_layernorm with eps=1e-5, not the config's layer_norm_eps."""

    vision_tower = getattr(model, "vision_tower", None)
    vision_model = getattr(vision_tower, "vision_model", None)
    post_layernorm = getattr(vision_model, "post_layernorm", None)
    if post_layernorm is None or not hasattr(post_layernorm, "eps"):
        return False

    config = getattr(model, "config", None)
    vision_config = getattr(config, "vision_config", None)
    if vision_config is None and isinstance(config, dict):
        vision_config = config.get("vision_config")

    eps = None
    if isinstance(vision_config, dict):
        eps = vision_config.get("layer_norm_eps")
    elif vision_config is not None:
        eps = getattr(vision_config, "layer_norm_eps", None)
    if eps is None:
        return False

    eps = float(eps)
    if float(getattr(post_layernorm, "eps")) == eps:
        return False

    post_layernorm.eps = eps
    model._unsloth_gemma3_vision_post_layernorm_eps = eps
    return True


def _fix_gemma3_text_rmsnorm_fp32(model=None):
    """Match HF Gemma3 text RMSNorm: fp32 math, then cast back to activation dtype."""

    try:
        import mlx.core as mx
        language_module = importlib.import_module("mlx_vlm.models.gemma3.language")
    except Exception:
        return False

    rmsnorm_cls = getattr(language_module, "RMSNorm", None)
    if rmsnorm_cls is None:
        return False
    if getattr(rmsnorm_cls, "_unsloth_fp32_rmsnorm_patched", False):
        if model is not None:
            model._unsloth_gemma3_text_rmsnorm_fp32 = True
        return True

    def patched_rmsnorm_call(self, x):
        orig_dtype = x.dtype
        x_f = x.astype(mx.float32)
        y = x_f * mx.rsqrt(mx.mean(x_f * x_f, axis=-1, keepdims=True) + self.eps)
        if "weight" in self:
            y = y * (1.0 + self.weight.astype(mx.float32))
        return y.astype(orig_dtype)

    try:
        rmsnorm_cls.__call__ = patched_rmsnorm_call
        rmsnorm_cls._unsloth_fp32_rmsnorm_patched = True
    except Exception:
        return False
    if model is not None:
        model._unsloth_gemma3_text_rmsnorm_fp32 = True
    return True


def _fix_gemma4_vision_pooler_fp32(model=None):
    """In fp16, pooling and scaling overflow to inf on 26B-A4B / 31B towers, so use fp32 as HF does."""

    try:
        import mlx.core as mx
        vision_module = importlib.import_module("mlx_vlm.models.gemma4.vision")
    except Exception:
        return False

    pooler_cls = getattr(vision_module, "VisionPooler", None)
    tower_cls = getattr(vision_module, "VisionModel", None)
    if not isinstance(pooler_cls, type) or not isinstance(tower_cls, type):
        return False
    if getattr(pooler_cls, "_unsloth_fp32_pooler_patched", False):
        return True
    original_pool = pooler_cls.__call__
    original_tower = tower_cls.__call__
    projection_lock = threading.RLock()

    @wraps(original_pool)
    def pool(self, hidden_states, *args, **kwargs):
        if hidden_states.dtype == mx.float16:
            hidden_states = hidden_states.astype(mx.float32)
        return original_pool(self, hidden_states, *args, **kwargs)

    @wraps(original_tower)
    def tower(self, *args, **kwargs):
        # Gemma 4 reads input_proj.weight.dtype before calling the adapted projection.
        proj = getattr(getattr(self, "patch_embedder", None), "input_proj", None)
        if not hasattr(proj, "lora_a"):
            out = original_tower(self, *args, **kwargs)
        else:
            with projection_lock:
                expose = not hasattr(proj, "weight")
                if expose:
                    object.__setattr__(proj, "weight", proj.linear.weight)
                try:
                    out = original_tower(self, *args, **kwargs)
                finally:
                    if expose:
                        object.__delattr__(proj, "weight")
        table = getattr(self.patch_embedder, "position_embedding_table", None)
        if out.dtype == mx.float32 and getattr(table, "dtype", None) == mx.float16:
            out = out.astype(mx.float16)
        return out

    try:
        pooler_cls.__call__ = pool
        tower_cls.__call__ = tower
        pooler_cls._unsloth_fp32_pooler_patched = True
    except Exception:
        return False
    if model is not None:
        model._unsloth_gemma4_vision_pooler_fp32 = True
    return True


def _fix_gemma3_vision_attention_fp32_sdpa(model=None):
    """Run Gemma3 vision SDPA in fp32, then cast back before the output proj."""

    try:
        import mlx.core as mx
        vision_module = importlib.import_module("mlx_vlm.models.gemma3.vision")
    except Exception:
        return False

    attention_cls = getattr(vision_module, "Attention", None)
    if attention_cls is None:
        return False
    if getattr(attention_cls, "_unsloth_fp32_sdpa_patched", False):
        return False

    def patched_attention_call(self, x, mask=None):
        queries = self.q_proj(x)
        keys = self.k_proj(x)
        values = self.v_proj(x)
        orig_dtype = queries.dtype

        num_heads = self.num_heads
        batch_size, query_length, hidden_size = queries.shape
        _, key_length, _ = keys.shape
        queries = queries.reshape(
            batch_size, query_length, num_heads, -1,
        ).transpose(0, 2, 1, 3).astype(mx.float32)
        keys = keys.reshape(
            batch_size, key_length, num_heads, -1,
        ).transpose(0, 2, 1, 3).astype(mx.float32)
        values = values.reshape(
            batch_size, key_length, num_heads, -1,
        ).transpose(0, 2, 1, 3).astype(mx.float32)

        output = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask,
        )
        output = output.astype(orig_dtype)
        output = output.transpose(0, 2, 1, 3).reshape(
            batch_size, query_length, hidden_size,
        )
        return self.out_proj(output)

    try:
        attention_cls.__call__ = patched_attention_call
        attention_cls._unsloth_fp32_sdpa_patched = True
    except Exception:
        return False
    if model is not None:
        model._unsloth_gemma3_vision_attention_fp32_sdpa = True
    return True


def _fix_gemma3_vision_mlp_fp32_activation(model=None):
    """Match CUDA SigLIP GELU: compute activation in fp32, then cast back."""

    try:
        import mlx.core as mx
        vision_module = importlib.import_module("mlx_vlm.models.gemma3.vision")
    except Exception:
        return False

    mlp_cls = getattr(vision_module, "MLP", None)
    if mlp_cls is None:
        return False
    if getattr(mlp_cls, "_unsloth_fp32_activation_patched", False):
        if model is not None:
            model._unsloth_gemma3_vision_mlp_fp32_activation = True
        return True

    def patched_mlp_call(self, x):
        x = self.fc1(x)
        orig_dtype = x.dtype
        x = self.activation_fn(x.astype(mx.float32)).astype(orig_dtype)
        x = self.fc2(x)
        return x

    try:
        mlp_cls.__call__ = patched_mlp_call
        mlp_cls._unsloth_fp32_activation_patched = True
    except Exception:
        return False
    if model is not None:
        model._unsloth_gemma3_vision_mlp_fp32_activation = True
    return True


def _fix_gemma3_language_mlp_fp32_activation(model=None):
    """gelu_approx's x^3 can overflow in bf16/fp16 and give NaN gradients, so activate in fp32."""

    try:
        import mlx.core as mx
        import mlx.nn as nn
        language_module = importlib.import_module("mlx_vlm.models.gemma3.language")
    except Exception:
        return False

    mlp_cls = getattr(language_module, "MLP", None)
    if mlp_cls is None:
        return False
    if getattr(mlp_cls, "_unsloth_fp32_activation_patched", False):
        if model is not None:
            model._unsloth_gemma3_language_mlp_fp32_activation = True
        return True

    def patched_mlp_call(self, x):
        orig_dtype = x.dtype
        gate_pre = self.gate_proj(x)
        gate_post = nn.gelu_approx(gate_pre.astype(mx.float32)).astype(orig_dtype)
        up = self.up_proj(x)
        return self.down_proj(gate_post * up)

    try:
        mlp_cls.__call__ = patched_mlp_call
        mlp_cls._unsloth_fp32_activation_patched = True
    except Exception:
        return False
    if model is not None:
        model._unsloth_gemma3_language_mlp_fp32_activation = True
    return True


def _fix_gemma3_vision_encoder_fp32_layernorm(model=None):
    """Match CUDA SigLIP LayerNorm math in fp32 while preserving bf16 activations."""

    try:
        import mlx.core as mx
        vision_module = importlib.import_module("mlx_vlm.models.gemma3.vision")
    except Exception:
        return False

    encoder_layer_cls = getattr(vision_module, "EncoderLayer", None)
    if encoder_layer_cls is None:
        return False
    if getattr(encoder_layer_cls, "_unsloth_fp32_layernorm_patched", False):
        if model is not None:
            model._unsloth_gemma3_vision_encoder_fp32_layernorm = True
        return True

    def torch_like_layer_norm(norm, x):
        orig_dtype = x.dtype
        x_f = x.astype(mx.float32)
        mean = mx.mean(x_f, axis=-1, keepdims=True)
        centered = x_f - mean
        var = mx.mean(centered * centered, axis=-1, keepdims=True)
        y = centered * mx.rsqrt(var + norm.eps)
        if "weight" in norm:
            y = y * norm.weight.astype(mx.float32)
        if "bias" in norm:
            y = y + norm.bias.astype(mx.float32)
        return y.astype(orig_dtype)

    def patched_encoder_layer_call(self, x, mask=None):
        r = self.self_attn(torch_like_layer_norm(self.layer_norm1, x), mask)
        h = x + r
        r = self.mlp(torch_like_layer_norm(self.layer_norm2, h))
        return h + r

    try:
        encoder_layer_cls.__call__ = patched_encoder_layer_call
        encoder_layer_cls._unsloth_fp32_layernorm_patched = True
    except Exception:
        return False
    if model is not None:
        model._unsloth_gemma3_vision_encoder_fp32_layernorm = True
    return True


def _fix_gemma3_vision_post_layernorm_fp32(model=None):
    """Run Gemma3 final SigLIP vision LayerNorm in fp32, then cast back."""

    try:
        import mlx.core as mx
        vision_module = importlib.import_module("mlx_vlm.models.gemma3.vision")
    except Exception:
        return False

    siglip_cls = getattr(vision_module, "SigLipVisionModel", None)
    if siglip_cls is None:
        return False
    if getattr(siglip_cls, "_unsloth_fp32_post_layernorm_patched", False):
        if model is not None:
            model._unsloth_gemma3_vision_post_layernorm_fp32 = True
        return True

    def torch_like_layer_norm(norm, x):
        orig_dtype = x.dtype
        x_f = x.astype(mx.float32)
        mean = mx.mean(x_f, axis=-1, keepdims=True)
        centered = x_f - mean
        var = mx.mean(centered * centered, axis=-1, keepdims=True)
        y = centered * mx.rsqrt(var + norm.eps)
        if "weight" in norm:
            y = y * norm.weight.astype(mx.float32)
        if "bias" in norm:
            y = y + norm.bias.astype(mx.float32)
        return y.astype(orig_dtype)

    def patched_siglip_call(self, x, output_hidden_states=None):
        x = self.embeddings(x)
        encoder_outputs = self.encoder(
            x=x, output_hidden_states=output_hidden_states, mask=None,
        )
        pooler_output = torch_like_layer_norm(self.post_layernorm, encoder_outputs[0])
        return pooler_output, x, encoder_outputs[-1]

    try:
        siglip_cls.__call__ = patched_siglip_call
        siglip_cls._unsloth_fp32_post_layernorm_patched = True
    except Exception:
        return False
    if model is not None:
        model._unsloth_gemma3_vision_post_layernorm_fp32 = True
    return True


def _fix_gemma3_multimodal_image_feature_scale(model=None):
    """Use text embedding width when compensating Gemma3 image feature scaling."""

    try:
        import mlx.core as mx
        gemma3_module = importlib.import_module("mlx_vlm.models.gemma3.gemma3")
        embedding_scale = getattr(importlib.import_module("mlx_vlm.models.gemma3.language"), "embedding_scale", None)
    except Exception:
        return False

    model_cls = getattr(gemma3_module, "Model", None)
    masked_scatter = getattr(gemma3_module, "masked_scatter", None)
    if model_cls is None or masked_scatter is None:
        return False
    if getattr(model_cls, "_unsloth_image_feature_scale_patched", False):
        if model is not None:
            model._unsloth_gemma3_image_feature_scale = "text_embed_dim"
        return True

    def prepare_inputs_for_multimodal(
        hidden_size,
        pad_token_id,
        image_token_index,
        image_features,
        inputs_embeds,
        input_ids,
        attention_mask,
    ):
        del hidden_size
        embed_dim = image_features.shape[-1]
        batch_size, sequence_length = input_ids.shape
        # Gemma3 scales all inputs_embeds by sqrt(text hidden size), so divide image features by it.
        scaled_image_features = image_features / (
            embed_dim**0.5 if embedding_scale is None else embedding_scale(embed_dim, image_features.dtype))
        final_embedding = mx.zeros((batch_size, sequence_length, embed_dim))

        pad_token_id = pad_token_id if pad_token_id is not None else 0
        text_mask = (input_ids != image_token_index) & (input_ids != pad_token_id)
        image_mask = input_ids == image_token_index
        pad_mask = input_ids == pad_token_id

        text_mask_expanded = mx.repeat(mx.expand_dims(text_mask, -1), embed_dim, axis=-1)
        pad_mask_expanded = mx.repeat(mx.expand_dims(pad_mask, -1), embed_dim, axis=-1)
        image_mask_expanded = mx.repeat(mx.expand_dims(image_mask, -1), embed_dim, axis=-1)

        final_embedding = mx.where(text_mask_expanded, inputs_embeds, final_embedding)
        final_embedding = mx.where(
            pad_mask_expanded, mx.zeros_like(final_embedding), final_embedding,
        )
        final_embedding = masked_scatter(
            final_embedding, image_mask_expanded, scaled_image_features,
        )

        # Gemma3's layers use this mask verbatim, so it must carry causality.
        from .utils import _build_gemma_image_attention_mask
        token_type_ids = (input_ids == image_token_index).astype(mx.int32)
        final_attention_mask_4d = _build_gemma_image_attention_mask(
            token_type_ids, attention_mask=attention_mask,
        )
        return final_embedding.astype(inputs_embeds.dtype), final_attention_mask_4d

    try:
        model_cls.prepare_inputs_for_multimodal = staticmethod(
            prepare_inputs_for_multimodal,
        )
        model_cls._unsloth_image_feature_scale_patched = True
    except Exception:
        return False
    if model is not None:
        model._unsloth_gemma3_image_feature_scale = "text_embed_dim"
    return True
def _paligemma_prefix_lm_mask(token_type_ids, attention_mask):
    """PaliGemma marks the suffix with 1, the reverse of the builder's convention."""
    from .utils import _build_gemma_image_attention_mask
    prefix = (token_type_ids == 0).astype(token_type_ids.dtype)
    return _build_gemma_image_attention_mask(prefix, attention_mask=attention_mask)


def _paligemma_replace_mask(features, token_type_ids, attention_mask):
    """Without token types there is no prefix boundary, so upstream's mask is kept."""
    if token_type_ids is None:
        return features
    features.attention_mask_4d = _paligemma_prefix_lm_mask(
        token_type_ids, attention_mask,
    )
    return features


# Per-thread slot where the call wrapper leaves token types for the embedder; not a model attribute, which would let concurrent callers read each other's batch.
_PALIGEMMA_TOKEN_TYPES = threading.local()


def _paligemma_pending_token_types():
    stack = getattr(_PALIGEMMA_TOKEN_TYPES, "stack", None)
    return stack[-1] if stack else None


def _paligemma_call_wrapper(original_call):
    """Upstream's call embeds with three fixed arguments, dropping token_type_ids."""

    def __call__(self, *args, **kwargs):
        stack = getattr(_PALIGEMMA_TOKEN_TYPES, "stack", None)
        if stack is None:
            stack = _PALIGEMMA_TOKEN_TYPES.stack = []
        stack.append(kwargs.get("token_type_ids"))
        try:
            return original_call(self, *args, **kwargs)
        finally:
            stack.pop()

    return __call__


def _paligemma_causal_mask_wrapper(original):
    """Wrap PaliGemma's embedder so its 4-D mask carries a causal suffix."""

    def get_input_embeddings(self, input_ids=None, pixel_values=None, mask=None,
                             **kwargs):
        features = original(self, input_ids, pixel_values, mask, **kwargs)
        token_type_ids = kwargs.get("token_type_ids")
        if token_type_ids is None:
            token_type_ids = _paligemma_pending_token_types()
        return _paligemma_replace_mask(features, token_type_ids, mask)

    return get_input_embeddings


class _ForwardStartCache:
    """The cache a KV-shared layer reads, with the offset it had when the forward started."""

    # mlx-vlm picks its TurboQuant attention with isinstance.
    __class__ = property(lambda self: type(self._cache))

    def __init__(self, cache, offset):
        self._cache, self.offset = cache, offset

    def __getattr__(self, name):
        return getattr(self._cache, name)


def _fix_gemma3n_generation(model):
    """mlx-vlm's cached forwards leave out the sqrt(hidden_size) scale and rotate KV-shared layers one forward too far."""
    from .utils import _SharedKVSlot, _apply_vlm_embed_scale, _vlm_embed_scale
    model_cls = type(model)
    if _vlm_embed_scale(model) is None or getattr(model_cls, "_unsloth_generation_patched", False):
        return
    attention_cls = type(model.language_model.model.layers[0].self_attn)
    attend, embed = attention_cls.__call__, model_cls.get_input_embeddings

    @wraps(attend)
    def attend_from_forward_start(self, x, mask=None, cache=None):
        # The training slot never advances.
        if self.is_kv_shared_layer and cache is not None and not isinstance(cache, _SharedKVSlot):
            cache = _ForwardStartCache(cache, cache.offset - x.shape[1])
        return attend(self, x, mask, cache)

    @wraps(embed)
    def get_scaled_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        features = embed(self, input_ids, pixel_values, **kwargs)
        features.inputs_embeds = _apply_vlm_embed_scale(self, input_ids, features.inputs_embeds)
        return features

    attention_cls.__call__ = attend_from_forward_start
    model_cls.get_input_embeddings = get_scaled_input_embeddings
    model_cls._unsloth_generation_patched = True


def _install_paligemma_causal_mask(model_cls):
    """Put both wrappers on a PaliGemma model class, or report why not."""
    original_embed = getattr(model_cls, "get_input_embeddings", None)
    original_call = getattr(model_cls, "__call__", None)
    if not callable(original_embed) or not callable(original_call):
        return False
    model_cls.get_input_embeddings = _paligemma_causal_mask_wrapper(original_embed)
    model_cls.__call__ = _paligemma_call_wrapper(original_call)
    model_cls._unsloth_causal_mask_patched = True
    return True


def _fix_paligemma_multimodal_causal_mask(model=None):
    """Upstream's outer-product mask lets suffix tokens read later answers when nothing is padded."""
    try:
        import mlx.core as mx
        paligemma_module = importlib.import_module("mlx_vlm.models.paligemma.paligemma")
    except Exception:
        return False

    model_cls = getattr(paligemma_module, "Model", None)
    # A real class, not the simulation shim's stand-in object.
    if not isinstance(model_cls, type):
        return False
    if getattr(model_cls, "_unsloth_causal_mask_patched", False):
        return True
    try:
        return _install_paligemma_causal_mask(model_cls)
    except Exception:
        return False


def _fix_fastvlm_embedder(model):
    """mlx-vlm skips a picture per text-only row, puts a row's second picture a token late and cuts rows at 8192 columns."""
    model_cls = type(model)
    if model_cls.__module__ != "mlx_vlm.models.fastvlm.fastvlm":
        return
    import mlx.core as mx
    import numpy as np

    def prepare_inputs_for_multimodal(self, image_features, input_ids, mask):
        rows, marker = list(np.array(input_ids)), self.config.image_token_index
        if mask is not None:
            rows = [ids[keep] for ids, keep in zip(rows, np.array(mask).astype(bool))]
        # LLaVA's batches hold a dummy picture per text-only row.
        dummies = image_features.shape[0] != sum((ids == marker).sum() for ids in rows)
        merged, picture = [], 0
        for ids in rows:
            text = self.language_model.model.embed_tokens(mx.array(np.where(ids == marker, 0, ids)))
            parts, start = [], 0
            for at in np.flatnonzero(ids == marker).tolist():
                parts += [text[start:at], image_features[picture]]
                picture, start = picture + 1, at + 1
            if not parts and dummies:
                picture += 1
            merged.append(mx.concatenate(parts + [text[start:]]))
        width = max(len(row) for row in merged)
        left = self.config.tokenizer_padding_side == "left"
        return mx.stack([
            mx.pad(row, (((width - len(row), 0) if left else (0, width - len(row))), (0, 0))) for row in merged
        ])

    model_cls.prepare_inputs_for_multimodal = prepare_inputs_for_multimodal


def _fix_frozen_batch_norms(model):
    """A frozen BatchNorm keeps its running statistics: no adapter would save new ones."""
    if os.environ.get("UNSLOTH_FREEZE_NORM_RUNNING_STATS", "1") == "0":
        return
    import mlx.nn as nn

    class BatchNorm(nn.BatchNorm):
        training = property(lambda self: self._training and ("weight" not in self or bool(self.trainable_parameters())))

    for _, module in model.named_modules():
        if type(module) is nn.BatchNorm:
            module.__class__ = BatchNorm


# Upstream corrections applied to every VLM as it loads, in order.
_VLM_MODEL_FIXUPS = (
    _fix_gemma4_kv_sharing,
    _fix_gemma4_vision_pooler_fp32,
    _fix_gemma3_vision_post_layernorm_eps,
    _fix_gemma3_vision_attention_fp32_sdpa,
    _fix_gemma3_vision_encoder_fp32_layernorm,
    _fix_gemma3_vision_post_layernorm_fp32,
    _fix_gemma3_vision_mlp_fp32_activation,
    _fix_gemma3_language_mlp_fp32_activation,
    _fix_gemma3_multimodal_image_feature_scale,
    _fix_gemma3n_generation,
    _fix_paligemma_multimodal_causal_mask,
    _fix_fastvlm_embedder,
    _fix_frozen_batch_norms,
)


def _disable_fused_mrope(model):
    """The fused MRoPE Metal kernel has no VJP; training needs the cos/sin fallback."""
    changed = []
    try:
        modules = model.modules()
    except Exception:
        return changed
    for module in modules:
        if getattr(module, "fused_apply", False):
            module.fused_apply = False
            changed.append(module)
    if changed:
        print(f"Unsloth: Disabled fused MRoPE kernel on {len(changed)} modules for training (no VJP).")
    return changed


def _disable_fused_input_projections(model):
    """GLM-5.x linear attention caches raw .weight: LoRA wrappers have none, full fine-tunes would use old weights."""
    changed = []
    try:
        modules = model.modules()
    except Exception:
        return changed
    for module in modules:
        if getattr(module, "fuse_in", False) and hasattr(module, "_fused_ready"):
            module.fuse_in = False
            module._fused_ready = False
            changed.append(module)
    if changed:
        print(f"Unsloth: Disabled fused input projections on {len(changed)} modules.")
    return changed


def _safe_getsource(obj) -> str:
    try:
        return inspect.getsource(obj)
    except Exception:
        return ""


def _has_multimodal_strip_sanitize(model_or_cls) -> bool:
    """Whether a sanitize path strips multimodal towers, a generic signal of a text-only load of a multimodal wrapper, instead of hardcoding model families."""

    cls = model_or_cls if inspect.isclass(model_or_cls) else type(model_or_cls)
    sanitize = getattr(cls, "sanitize", None)
    if sanitize is None:
        return False
    source = _safe_getsource(sanitize)
    if not source:
        return False
    return any(token in source for token in _MULTIMODAL_STRIP_KEYS)


def _mlx_lm_module_name(model_type: str) -> str:
    """The mlx_lm.models module mlx_lm itself would import: it remaps the raw config spelling and imports the result verbatim, hyphens included (lfm2-vl)."""
    if not model_type:
        return ""
    try:
        from mlx_lm.utils import MODEL_REMAPPING
        return str(MODEL_REMAPPING.get(model_type, model_type))
    except Exception:
        return str(model_type)


def _get_mlx_lm_model_class(model_type: str):
    module_name = _mlx_lm_module_name(model_type)
    if not module_name:
        return None
    try:
        module = importlib.import_module(f"mlx_lm.models.{module_name}")
    except (Exception, SystemExit):
        # mlx_lm modules may call exit(1) at import when an optional dependency is missing.
        return None
    return getattr(module, "Model", None)


def _prefer_vlm_loader_for_text(config: dict, model_type: str) -> bool:
    """mlx_lm paths that strip towers in sanitize() build a different object graph than the checkpoint."""

    if not _is_vlm(config):
        return False

    cls = _get_mlx_lm_model_class(model_type)
    if cls is not None and _mlx_lm_accepts_config(cls, config) and not _has_multimodal_strip_sanitize(cls):
        return False
    return _resolve_mlx_vlm_model_class(model_type) is not None


def _mlx_lm_accepts_config(cls, config: dict) -> bool:
    """Whether mlx_lm's ModelArgs take the config its load hands over (deepseek_v41's refuse engram layers)."""
    args_class = getattr(sys.modules.get(cls.__module__), "ModelArgs", None)
    if args_class is None or config.get("model_file") is not None:
        return True
    try:
        # Deep: __post_init__ may rewrite nested configs (gemma3's text_config vocab_size).
        args_class.from_dict(copy.deepcopy({**config, **_mlx_lm_backfills(config, args_class)}))
    except Exception:
        return False
    return True


def _mlx_lm_serves_images(config: dict, model_type: str) -> bool:
    """Whether mlx_lm builds and feeds this checkpoint's vision tower: a populated vision_config and a registered processor per mlx_lm.processors, plus embed_inputs."""
    if not config.get("vision_config"):
        return False
    cls = _get_mlx_lm_model_class(model_type)
    if cls is None or not callable(getattr(cls, "embed_inputs", None)):
        return False
    try:
        from mlx_lm.processors import PROCESSORS
    except ImportError:
        return False
    module = cls.__module__.rsplit(".", 1)[-1]
    return config.get("processor_type", module) in PROCESSORS and _mlx_lm_accepts_config(cls, config)


def _mlx_vlm_only_text_model(config: dict, model_type: str) -> bool:
    if _is_vlm(config) or not model_type:
        return False
    module_name = _mlx_lm_module_name(model_type)
    try:
        spec = importlib.util.find_spec(f"mlx_lm.models.{module_name}")
    except (ImportError, ValueError):
        return False
    if spec is not None and not _mlx_lm_refuses_config(module_name, config):
        return False
    return _resolve_mlx_vlm_model_class(model_type) is not None


def _routes_to_mlx_vlm(config, model_type, text_only):
    """Whether from_pretrained's routing below (force_vlm_text_path / text_only) picks mlx-vlm."""
    if text_only is True and _prefer_vlm_loader_for_text(config, model_type):
        return True
    if text_only is not False and _mlx_vlm_only_text_model(config, model_type):
        return True
    if text_only is None:
        return _is_vlm(config)
    return text_only is False


def _mlx_lm_refuses_config(module_name, config):
    """Whether mlx_lm's model arguments refuse ``config``, as its DeepSeek V4.1 refuses Engram layers."""
    try:
        importlib.import_module(f"mlx_lm.models.{module_name}").ModelArgs.from_dict(config)
    except ValueError:
        return True
    except (Exception, SystemExit):
        return False
    return False


class _NativeVLMWeightSanitizer:
    def __init__(self, original):
        self.original = original

    def __get__(self, model, owner):
        sanitize = self.original.__get__(model, owner)
        # Class calls and export inspection retain the backend's own sanitizer.
        if model is None:
            return sanitize

        @wraps(sanitize)
        def preserving_native_names(weights):
            from mlx.utils import tree_flatten

            native = dict(tree_flatten(model.parameters()))
            native.update({
                key[:-len("weight")] + suffix: None
                for key in tuple(native) if key.endswith(".weight")
                for suffix in ("scales", "biases")
            })
            import mlx.core as mx

            # Sanitizers shift 1-D values in place; restore, not subtract, as (w + 1) - 1 != w in bf16.
            converted = (
                bool(weights) and all(key in native for key in weights)
                and not getattr(model, "_unsloth_measuring_norm_offsets", False)
            )
            source = dict(weights) if converted else None
            before = {
                key: mx.array(value)
                for key, value in weights.items() if value.ndim == 1
            } if converted else None
            sources = {}
            for key, value in weights.items():
                if key in native:
                    sources.setdefault(id(value), []).append(key)
            sanitized = sanitize(weights)
            for key, value in list(sanitized.items()):
                candidates = sources.get(id(value), ())
                # Undo only unambiguous pure renames of already-native parameters.
                if key not in native and len(candidates) == 1:
                    original = candidates[0]
                    if original not in sanitized:
                        sanitized[original] = sanitized.pop(key)
            if converted:
                _restore_reapplied_offsets(
                    source, before, sanitized,
                    lambda probe: self.original.__get__(copy.copy(model), owner)(probe),
                )
            return sanitized

        return preserving_native_names


def _restore_reapplied_offsets(source, before, sanitized, replay):
    """All-native keys with no moved N-D tensor means already converted, so a measured 1-D shift (mlx-vlm 0.6.4 Qwen3.5 RMSNorm +1) would be applied twice."""
    import mlx.core as mx
    from .utils import _mlx_measure_norm_offsets

    for key, value in source.items():
        if value.ndim != 1 and key in sanitized and sanitized[key] is not value:
            return
    try:
        offsets = _mlx_measure_norm_offsets(
            replay, {key: mx.array(value) for key, value in source.items()}
        )
    except Exception as exc:
        print(f"Unsloth: Could not measure MLX norm offsets ({exc}); continuing.")
        return
    restored = [key for key in offsets if key in before]
    for key in restored:
        sanitized[key] = before[key]
    if restored:
        print(
            f"Unsloth: mlx-vlm re-shifted {len(restored)} weight(s) of an "
            "already-converted checkpoint; keeping the checkpoint's values."
        )


def _ensure_native_vlm_weight_names(model_type: str) -> None:
    cls = _resolve_mlx_vlm_model_class(model_type)
    sanitize = inspect.getattr_static(cls, "sanitize", None)
    if sanitize is None or isinstance(sanitize, _NativeVLMWeightSanitizer):
        return
    cls.sanitize = _NativeVLMWeightSanitizer(sanitize)


_MLX_VLM_FAMILY_ALIASES_CHECKED = set()
_MLX_VLM_FAMILY_ALIAS_LOCK = threading.RLock()


def _ensure_mlx_vlm_family_alias(model_type) -> None:
    """Alias a family mlx-vlm lacks to its base, under every name lookups use literally; configs keep their own model_type."""
    from .utils import MLX_VLM_FAMILY_ALIASES

    model_type = str(model_type or "").lower().removesuffix("_text")
    base = MLX_VLM_FAMILY_ALIASES.get(model_type)
    if base is None or model_type in _MLX_VLM_FAMILY_ALIASES_CHECKED:
        return
    with _MLX_VLM_FAMILY_ALIAS_LOCK:
        if model_type in _MLX_VLM_FAMILY_ALIASES_CHECKED:
            return
        if _alias_mlx_vlm_family(model_type, base):
            _MLX_VLM_FAMILY_ALIASES_CHECKED.add(model_type)


def _alias_mlx_vlm_family(model_type, base) -> bool:
    try:
        from importlib.util import find_spec
        from mlx_vlm import utils as vlm_utils
        from mlx_vlm.models.base import install_auto_processor_patch
        package = importlib.import_module(f"mlx_vlm.models.{base}")
        native = find_spec(f"mlx_vlm.models.{model_type}") is not None
    except (Exception, SystemExit):
        return False
    if not native and model_type not in vlm_utils.MODEL_REMAPPING:
        vlm_utils.MODEL_REMAPPING[model_type] = base
        vision_types = {model_type, f"{model_type}_vision"}
        vision_init = package.VisionModel.__init__

        def vision_model_init(self, config):
            if getattr(config, "model_type", None) not in vision_types:
                return vision_init(self, config)
            listed = copy.copy(config)
            listed.model_type = f"{base}_vision"
            vision_init(self, listed)
            self.config, self.model_type = config, config.model_type

        package.VisionModel.__init__ = vision_model_init
        install_auto_processor_patch(model_type, package.Qwen3VLProcessor)
    # A native family can still lack the MTP drafter (mlx-vlm's qwen4_moe registers no splitter).
    _alias_mlx_vlm_mtp_drafter(model_type, base)
    return True


def _alias_mlx_vlm_mtp_drafter(model_type, base) -> None:
    try:
        from mlx_vlm.speculative.drafters.mtp_split import MTP_SPLITTERS
        drafter = importlib.import_module(f"mlx_vlm.speculative.drafters.{base}_mtp.{base}_mtp")
    except (Exception, SystemExit):
        return
    for suffix in ("", "_text"):
        if f"{base}{suffix}" in MTP_SPLITTERS:
            MTP_SPLITTERS.setdefault(f"{model_type}{suffix}", MTP_SPLITTERS[f"{base}{suffix}"])
    for cls in vars(drafter).values():
        validate = inspect.getattr_static(cls, "validate_target_compatibility", None) if isinstance(cls, type) else None
        if validate is None or cls.__module__ != drafter.__name__ or getattr(validate, "_unsloth_aliases", None) == model_type:
            continue

        def validate_target_compatibility(self, target_model, validate=validate):
            target = getattr(target_model, "language_model", target_model)
            args = getattr(target, "args", None)
            target_type = str(getattr(args, "model_type", ""))
            if target_type.startswith(model_type):
                args = copy.copy(args)
                args.model_type = base + target_type[len(model_type):]
                target_model = types.SimpleNamespace(language_model=types.SimpleNamespace(args=args))
            return validate(self, target_model)

        validate_target_compatibility._unsloth_aliases = model_type
        cls.validate_target_compatibility = validate_target_compatibility


_QWEN4_MOE_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")
_QWEN4_EXP_MODEL_TYPES = ("qwen4_exp", "qwen4_exp_text")
# mlx-lm's qwen4_exp stores these norms folded as `1 + w`; mlx-vlm keeps `w` and adds 1 in float32.
_QWEN4_LM_FOLDED_NORMS = ("q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
                          "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight")
_QWEN4_NGRAM_CONSTANTS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
_QWEN4_LM_NGRAM_HEAD = re.compile(r"\.ngram_embedding\.(\d+)\.")
# Outside the language model, so layout checks skip them; mlx-vlm 0.8.3 drops a grafted MTP head, whose drafter reads the checkpoint.
_QWEN4_VISION_PREFIXES = ("vision_tower.", "model.visual.", "model.vision_tower.")
_QWEN4_MTP_PREFIXES = ("mtp.", "model.mtp.", "language_model.mtp.")


def _is_qwen4_mlx_lm_layout(weights) -> bool:
    trunk = [k for k in weights if not k.startswith(_QWEN4_VISION_PREFIXES + _QWEN4_MTP_PREFIXES)]
    return (any(k.startswith("model.layers.") for k in trunk)
            and not any(k.startswith(("language_model.", "model.language_model.")) or ".block_inject_weight." in k for k in trunk))


def _from_qwen4_mlx_lm_layout(model, weights, unfold_norms=True):
    import mlx.core as mx

    out, derived = {}, []
    for key, value in weights.items():
        if key.startswith(_QWEN4_MTP_PREFIXES):
            continue
        if key.startswith(_QWEN4_VISION_PREFIXES):
            if hasattr(model, "vision_tower"):
                if key.endswith("patch_embed.proj.weight") and value.ndim == 2:
                    # mlx-lm multiplies flattened patches (channels, frames, height, width) by it; mlx-vlm convolves.
                    vision = model.config.vision_config
                    value = value.reshape(-1, vision.in_channels, vision.temporal_patch_size, vision.patch_size, vision.patch_size)
                    value = value.transpose(0, 2, 3, 4, 1)
                out[key.removeprefix("model.") if key.startswith("model.vision_tower.") else key] = value
            continue
        if unfold_norms and key.endswith(_QWEN4_LM_FOLDED_NORMS):
            value = value.astype(mx.float32) - 1
            derived.append(value)
        out["language_model." + _QWEN4_LM_NGRAM_HEAD.sub(r".ngram_embedding.shards.\1.", key)] = value
    for name, module in model.language_model.named_modules():
        path = "language_model." + name
        if "block_inject_weight" in module and "input_mix_weight_down" in module:
            rows = module.input_mix_weight_down.weight.shape[0]
            down = f"{path}.input_mix_weight_down"
            if out[f"{down}.weight"].shape[0] != rows + module.block_inject_weight.weight.shape[0]:
                raise ValueError(f"Unsloth: {down} does not hold the merged block_inject_weight")
            for part in ("weight", "scales", "biases"):
                if (merged := out.pop(f"{down}.{part}", None)) is not None:
                    out[f"{down}.{part}"] = merged[:rows]
                    out[f"{path}.block_inject_weight.{part}"] = merged[rows:]
                    derived += (out[f"{down}.{part}"], out[f"{path}.block_inject_weight.{part}"])
        if name.endswith("ple_embedding"):
            for constant in _QWEN4_NGRAM_CONSTANTS:
                out[f"{path}.{constant}"] = getattr(module, constant)
    # Lazy, these share one command buffer reading the whole checkpoint, which can outlast the Metal watchdog.
    mx.eval(derived)
    return out


def _qwen4_layout_for_norm_offsets(model, weights):
    """mlx-vlm >= 0.8.5 unfolds mlx-lm's folded Qwen4 norms in sanitize, which the GGUF export's norm-offset probe would read as an offset; convert without that unfold."""
    family = str(getattr(getattr(model, "config", None), "model_type", "") or "").lower()
    if (family in _QWEN4_MOE_MODEL_TYPES + _QWEN4_EXP_MODEL_TYPES
            and getattr(model, "language_model", None) is not None and _is_qwen4_mlx_lm_layout(weights)):
        # The probe shares the model's modules and sanitize rebinds n-gram shards to the tables it is given, so the n-gram keys are dropped here.
        converted = _from_qwen4_mlx_lm_layout(model, weights, unfold_norms=False)
        return {k: v for k, v in converted.items() if ".ngram_embedding." not in k}
    return weights


def _bind_qwen4_per_head_ngram_tables(model, weights, required) -> bool:
    from itertools import accumulate
    import mlx.nn as nn

    bound = False
    for name, module in model.language_model.named_modules():
        table = module.get("ngram_embedding") if name.endswith("ple_embedding") else None
        if table is None or not hasattr(table, "shard_offsets"):
            continue
        prefix = f"language_model.{name}.ngram_embedding.shards."
        sizes = module.ngram_heads_vocab_sizes.tolist()
        count = sum(k.startswith(prefix) and k.endswith(".weight") for k in weights)
        heads = [weights.get(f"{prefix}{h}.weight") for h in range(len(sizes))]
        if count != len(sizes) or any(t is None or t.shape[0] != s for t, s in zip(heads, sizes)):
            if required:
                raise ValueError(f"Unsloth: language_model.{name} n-gram tables do not match the configured head sizes")
            continue
        bound = True
        if table.shard_sizes != tuple(sizes):
            table.shard_sizes = tuple(sizes)
            table.shards = [nn.Embedding(size, table.dims) for size in sizes]
            table.shard_offsets = tuple(accumulate(sizes, initial=0))
    return bound


def _qwen4_injects_packed_like_mix_down(weights) -> set:
    found = set()
    for key in weights:
        if not key.endswith(".block_inject_weight.scales"):
            continue
        inject = key[:-len(".scales")]
        down = inject[:-len("block_inject_weight")] + "input_mix_weight_down"
        if (all(f"{down}.{part}" in weights and weights[f"{inject}.{part}"].shape[-1] == weights[f"{down}.{part}"].shape[-1]
                for part in ("weight", "scales"))
                and (f"{inject}.biases" in weights) == (f"{down}.biases" in weights)
                and weights[f"{inject}.scales"].dtype == weights[f"{down}.scales"].dtype):
            found.add(inject)
    return found


def _qwen4_mlx_lm_quantization_paths(path, injects, bound) -> tuple:
    short = path.removeprefix("language_model.")
    head, sep, index = short.rpartition(".ngram_embedding.shards.")
    if path in injects:
        alias = short[:-len("block_inject_weight")] + "input_mix_weight_down"
    elif sep and bound:
        alias = f"{head}.ngram_embedding.{index}"
    else:
        return ()
    return alias, "language_model." + alias   # mlx-vlm's text-only configs move quantization keys under language_model.


def _keep_qwen4_ngram_tables_resident(model_type) -> None:
    """Keep qwen4's n-gram tables as parameters: mlx-vlm 0.8.3 would swap them for host reads that training and quantization cannot use."""
    if not str(model_type or "").lower().startswith("qwen4"):
        return
    try:
        storage = importlib.import_module("mlx_vlm.models.qwen4_exp.ple_storage")
    except (Exception, SystemExit):
        return
    if hasattr(storage, "offload_ngram_embeddings"):
        storage.offload_ngram_embeddings = lambda model, weights, sources: None


def _ensure_qwen4_mlx_lm_layout(model_type) -> None:
    if str(model_type or "").lower() not in _QWEN4_MOE_MODEL_TYPES:
        return
    cls = _resolve_mlx_vlm_model_class(model_type)
    original = getattr(cls, "sanitize", None)
    if original is None or getattr(original, "_unsloth_qwen4_moe", False):
        return

    @wraps(original)
    def sanitize(self, weights):
        if (str(getattr(self.config, "model_type", "") or "").lower() in _QWEN4_MOE_MODEL_TYPES
                and getattr(self, "language_model", None) is not None):
            # The GGUF export's norm-offset probe must see only upstream's sanitize, not this unfolding.
            lm_layout = _is_qwen4_mlx_lm_layout(weights) and not getattr(self, "_unsloth_measuring_norm_offsets", False)
            if lm_layout:
                weights = _from_qwen4_mlx_lm_layout(self, weights)
            bound = _bind_qwen4_per_head_ngram_tables(self, weights, required=lm_layout)
            injects = _qwen4_injects_packed_like_mix_down(weights)
            # Decided by the tensors, not the layout: a model loaded from mlx-lm's layout and saved keeps its keys.
            self.__dict__.pop("quantization_path_aliases", None)
            upstream = getattr(self, "quantization_path_aliases", None)
            self.quantization_path_aliases = lambda path: (
                *(upstream(path) if upstream else ()), *_qwen4_mlx_lm_quantization_paths(path, injects, bound))
        return original(self, weights)

    sanitize._unsloth_qwen4_moe = True
    cls.sanitize = sanitize


def _ensure_safe_text_wrapper_sanitize(model_type: str) -> None:
    """Some wrappers index weights["model"], which breaks when towers sit at the top level."""

    module_name = _mlx_lm_module_name(model_type)
    if not module_name or module_name in _SAFE_TEXT_SANITIZE_PATCHED:
        return

    try:
        module = importlib.import_module(f"mlx_lm.models.{module_name}")
    except (Exception, SystemExit):
        # See `_get_mlx_lm_model_class`: an `exit(1)` at import must become a skipped patch, not a dead process; this runs on every mlx_lm text load.
        return

    cls = getattr(module, "Model", None)
    sanitize = getattr(cls, "sanitize", None)
    if cls is None or sanitize is None:
        return

    source = _safe_getsource(sanitize)
    if 'weights["model"]' not in source or not any(token in source for token in _MULTIMODAL_STRIP_KEYS):
        return

    tree_unflatten = getattr(module, "tree_unflatten", None)
    tree_flatten = getattr(module, "tree_flatten", None)
    if tree_unflatten is None or tree_flatten is None:
        return

    def patched_sanitize(self, weights):
        structured = tree_unflatten(list(weights.items()))
        target = structured.get("model")
        if not isinstance(target, dict):
            target = structured

        for key in _MULTIMODAL_STRIP_KEYS:
            if isinstance(target, dict):
                target.pop(key, None)

        if target is not structured and isinstance(structured, dict):
            structured["model"] = target
        return dict(tree_flatten(structured))

    cls.sanitize = patched_sanitize
    _SAFE_TEXT_SANITIZE_PATCHED.add(module_name)


def _ensure_qwen3_5_mtp_norm_sanitize() -> None:
    # mlx-lm < 0.32 adds +1 to norms whenever mtp.* keys exist (ml-explore/mlx-lm#1623).
    try:
        module = importlib.import_module("mlx_lm.models.qwen3_5")
    except (Exception, SystemExit):
        return
    cls = getattr(module, "TextModel", None)
    sanitize = getattr(cls, "sanitize", None)
    if sanitize is None or hasattr(sanitize, "__wrapped__"):
        return
    if "has_mtp_weights" not in _safe_getsource(sanitize):
        return

    @wraps(sanitize)
    def patched_sanitize(self, weights):
        return sanitize(self, {k: v for k, v in weights.items() if "mtp." not in k})

    cls.sanitize = patched_sanitize


def _ensure_falcon_h1_key_multiplier(cls) -> None:
    """mlx-lm <= 0.32.2 and mlx-vlm never apply key_multiplier (0.39 for 0.5B), also in the models they converted."""
    module = sys.modules[cls.__module__]
    # mlx-vlm and mlx-lm main keep the layers in another file than Model.
    owner = getattr(module, "FalconH1DecoderLayer", None) or getattr(module, "LanguageModel", cls)
    attention = getattr(sys.modules[owner.__module__], "FalconH1Attention", None)
    if attention is None or getattr(attention.__init__, "_unsloth_key_multiplier", False):
        return
    build = attention.__init__

    @wraps(build)
    def __init__(self, args):
        build(self, args)
        if not hasattr(self, "key_multiplier"):  # mlx-lm's own fix (ml-explore/mlx-lm#2150) sets it
            self.key_multiplier = args.key_multiplier
            self.scale *= args.key_multiplier

    __init__._unsloth_key_multiplier = True
    attention.__init__ = __init__


def _ensure_gpt_oss_16bit_sanitize(cls) -> None:
    sanitize = getattr(cls, "sanitize", None)
    if not isinstance(cls, type) or not callable(sanitize) or getattr(sanitize, "_unsloth_gpt_oss", False):
        return

    @wraps(sanitize)
    def patched_sanitize(self, weights):
        # mlx-lm already splits interleaved rows once the weights are [expert, out, in].
        dense = [k for k in weights if k.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj"))]
        if dense:
            weights = weights.copy()
            for name in dense:
                weights[name + ".weight"] = weights.pop(name).swapaxes(-1, -2)
        return sanitize(self, weights)

    patched_sanitize._unsloth_gpt_oss = True
    cls.sanitize = patched_sanitize


def _ensure_gpt_oss_yarn_range(cls) -> None:
    """mlx-lm <= 0.32.2 and mlx-vlm <= 0.8.6 ignore truncate = False and round the range of frequencies YaRN scales."""
    import mlx.core as mx

    name = getattr(cls, "__module__", "")
    # mlx-vlm builds the rope in gpt_oss/language.py, beside the module of its Model.
    module = sys.modules.get(name.rpartition(".")[0] + ".language") or sys.modules.get(name)
    build = getattr(module, "initialize_rope", None)
    if not callable(build) or getattr(build, "_unsloth_yarn_range", False):
        return

    @wraps(build)
    def initialize_rope(dims, base, traditional, scaling_config = None, *args, **kwargs):
        rope = build(dims, base, traditional, scaling_config, *args, **kwargs)
        scaling = scaling_config or {}
        if (scaling.get("type") or scaling.get("rope_type")) != "yarn" or scaling.get("truncate", True):
            return rope
        original = scaling.get("original_max_position_embeddings", 4096)
        low, high = (
            dims * math.log(original / (turns * 2 * math.pi)) / (2 * math.log(base))
            for turns in (scaling.get("beta_fast", 32), scaling.get("beta_slow", 1))
        )
        low, high = max(low, 0), min(high, dims - 1)
        ramp = mx.clip((mx.arange(dims // 2) - low) / max(high - low, 0.001), 0, 1)
        rope._freqs = base ** (mx.arange(0, dims, 2) / dims) / (1 - ramp + ramp / scaling["factor"])
        return rope

    initialize_rope._unsloth_yarn_range = True
    module.initialize_rope = initialize_rope


# No installed mlx-vlm wrapper demands more than two.
_MODALITY_ARGUMENT_LIMIT = 3

# Pairs differ only in the last position; ids sharing an embedding row tie, so the next pair is tried.
_PROBE_TOKEN_PAIRS = (
    ((2, 3, 2), (2, 3, 3)),
    ((0, 1, 0), (0, 1, 1)),
    ((5, 7, 5), (5, 7, 7)),
    ((11, 13, 11), (11, 13, 13)),
)


def _call_restoring_module_state(model, call):
    """Runs call and restores the module state it leaves behind, since qwen2_vl reuses a cached _position_ids without checking it still fits."""

    from .utils import _mlx_module_state_restored

    try:
        modules = list(model.modules())
    except Exception:
        return call()

    with _mlx_module_state_restored(modules):
        # Eval mode: dropout would draw from the global RNG a seeded run relies on.
        model.eval()
        return call()


def _bind_text_only_modality_arguments(model, extra: int) -> None:
    cls = type(model)
    if extra <= 0 or cls in _TEXT_ONLY_CALL_PATCHED:
        return

    call = cls.__call__

    def patched_call(self, input_ids, *args, **kwargs):
        if args:
            return call(self, input_ids, *args, **kwargs)
        try:
            return call(self, input_ids, *(None,) * extra, **kwargs)
        except TypeError as exc:
            # The image path names `pixel_values`, so yield to a caller that did.
            if "multiple values for" not in str(exc):
                raise
            return call(self, input_ids, **kwargs)

    cls.__call__ = patched_call
    _TEXT_ONLY_CALL_PATCHED.add(cls)
    print(
        f"Unsloth: Passing {extra} empty modality argument(s) to {cls.__name__} "
        "so the text-only path can call it."
    )


def _verify_text_only_wrapper(model, model_type: str, *, check_causality=True) -> int:
    """Returns how many empty modality args the call needs; signatures depend on what is patched."""

    import mlx.core as mx
    from .utils import _model_logits

    def forward(tokens, extra=0):
        ids = mx.array([list(tokens)])
        return _model_logits(model(ids, *((None,) * extra)))

    def refuse(exc):
        return ValueError(
            f"Unsloth: mlx-vlm's `{model_type}` cannot be fine-tuned on text alone "
            f"({type(exc).__name__}: {exc}). Train it with a dataset carrying its "
            "own modality, or pick a checkpoint whose text tower stands on its own."
        )

    def discover_arity():
        for extra in range(_MODALITY_ARGUMENT_LIMIT + 1):
            try:
                forward(_PROBE_TOKEN_PAIRS[0][0], extra)
            except TypeError as exc:
                if "positional argument" not in str(exc):
                    raise
                continue
            return extra
        raise TypeError(
            f"needs more than {_MODALITY_ARGUMENT_LIMIT} modality arguments"
        )

    try:
        extra = _call_restoring_module_state(model, discover_arity)
    except Exception as exc:
        raise refuse(exc) from exc

    if not check_causality:
        return extra

    for tokens, perturbed_tokens in _PROBE_TOKEN_PAIRS:
        try:
            baseline = _call_restoring_module_state(model, lambda: forward(tokens, extra))
            perturbed = _call_restoring_module_state(model, lambda: forward(perturbed_tokens, extra))
            mx.eval(baseline, perturbed)
            shape = tuple(baseline.shape)
        except Exception as exc:
            raise refuse(exc) from exc

        if len(shape) != 3 or shape[:2] != (1, len(tokens)):
            raise ValueError(
                f"Unsloth: mlx-vlm's `{model_type}` answered {len(tokens)} tokens with "
                f"logits shaped {shape}, so it is not a causal language model the text "
                "path can train."
            )

        # Nothing moved where the input changed, so this pair says nothing.
        if mx.array_equal(baseline[:, -1], perturbed[:, -1]).item():
            continue

        if not mx.array_equal(baseline[:, :-1], perturbed[:, :-1]).item():
            raise ValueError(
                f"Unsloth: mlx-vlm's `{model_type}` attends bidirectionally — changing "
                "the last token moved the logits before it — so a shifted causal "
                "objective would train it to predict tokens it can already see."
            )
        return extra

    raise ValueError(
        f"Unsloth: mlx-vlm's `{model_type}` answered every probe identically, so "
        "whether it attends causally could not be established and a text-only "
        "fine-tune cannot be trusted."
    )


def _mark_text_only_vlm(model, model_type: str) -> None:
    # A refused load must leave the class unpatched and the model unflagged.
    extra = _verify_text_only_wrapper(model, model_type)
    _bind_text_only_modality_arguments(model, extra)
    model._unsloth_text_only_vlm = True


def _freeze_text_only_full_finetune(model) -> None:
    """Freeze the towers for a text-only full fine-tune of a VLM; no-op otherwise."""
    if getattr(model, "_unsloth_full_finetuning", False) and getattr(
        model, "_unsloth_text_only_vlm", False
    ):
        _freeze_outside_language_model(model)


def _freeze_integer_leaves(model) -> None:
    """Integer and bool arrays take no gradient; an optimizer casting them to float would break the lookups they index."""
    import mlx.core as mx
    import mlx.nn as nn

    named_modules = getattr(model, "named_modules", None)
    if named_modules is None:
        return
    for _, module in named_modules():
        if isinstance(module, nn.Module):
            keys = [k for k, v in module.items() if isinstance(v, mx.array) and not mx.issubdtype(v.dtype, mx.inexact)]
            if keys:
                module.freeze(keys=keys, recurse=False)


def _fix_full_finetune_modality_weights(model) -> None:
    """Phi-4-multimodal rewrites decoder weights from frozen copies, over what full fine-tuning changed."""
    if not getattr(model, "_base_weights", None):
        return
    import mlx.core as mx
    from mlx.utils import tree_flatten

    # The copies keep the checkpoint's dtype; the decoder they are written over may since have been cast to the requested one.
    current = dict(tree_flatten(model.parameters()))
    tables = [getattr(model, name, None) or {} for name in ("_base_weights", "_vision_lora_a", "_vision_lora_b", "_speech_lora_a", "_speech_lora_b")]
    for table in tables:
        for key, value in table.items():
            if key in current and mx.issubdtype(current[key].dtype, mx.floating) and value.dtype != current[key].dtype:
                table[key] = value.astype(current[key].dtype)
    if getattr(model, "_unsloth_full_finetuning", False):
        model.apply_both_loras()
        model._base_weights = {}
    else:
        # Lazy on this thread's stream, which a model served from another thread cannot evaluate.
        mx.eval([value for table in tables for value in table.values()])


def _freeze_outside_language_model(model) -> None:
    """Text batches never reach the towers, so train only the language model, as mlx-lm does."""
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return
    # recurse=False per module, so a module the language model shares stays trainable.
    shared = {id(module) for module in language_model.modules()}
    for _, module in model.named_modules():
        if id(module) not in shared:
            module.freeze(recurse=False)


def _detach_vision_modules(model) -> dict:
    """Detach top-level non-audio modules outside the language model that share none of its modules."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from .utils import _AUDIO_TOWER_ATTRS

    language_model = getattr(model, "language_model", None)
    if not isinstance(model, nn.Module) or language_model is None:
        return {}
    shared = {id(module) for module in language_model.modules()}
    released = {}
    for name, child in model.children().items():
        modules = [m for _, m in tree_flatten(child, is_leaf=lambda x: isinstance(x, nn.Module))]
        if (
            name == "language_model"
            or "audio" in name
            or name in _AUDIO_TOWER_ATTRS
            or not modules
            or not all(isinstance(m, nn.Module) for m in modules)
        ):
            continue
        if not any(id(m) in shared for module in modules for m in module.modules()):
            released[name] = child
    for name in released:
        del model[name]
    return released


def _detached_holder(detached):
    import mlx.nn as nn

    holder = nn.Module()
    for name, child in detached.items():
        holder[name] = child
    return holder


def _record_detached_quantization(model, detached, spec, user_predicate) -> None:
    """Records what quantization would do to detached modules, so adapters saved without them keep the full base map."""
    import mlx.nn as nn

    if not detached or not spec.enabled:
        return

    def resolved(mode, group_size=None, bits=None):
        default_group_size, default_bits = _MLX_QUANT_MODE_DEFAULTS.get(mode, (64, 4))
        return {"bits": bits or default_bits, "group_size": group_size or default_group_size, "mode": mode}

    mode = spec.mode or "affine"
    # Dense NF4 always records 4 bits, whatever bits were requested.
    params = resolved(mode, spec.group_size, 4 if mode == "nf4_dense" else spec.bits)
    holder = _detached_holder(detached)
    predicate = _compose_mlx_quant_predicate(model, spec, is_vlm=True, user_predicate=user_predicate, root=holder)
    recorded = {}
    for path, module in holder.named_modules():
        shape = getattr(getattr(module, "weight", None), "shape", ())
        # force_requantize dequantizes selected quantized modules first; None records one left dense.
        requantized = (
            spec.force_requantize
            and isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding))
            and predicate(path, module)
        )
        if requantized:
            shape = (shape[0], shape[1] * 32 // module.bits)
            recorded[path] = None
        # quantize_model needs to_quantized and a divisible width; dense NF4 takes any selected 2-D weight.
        eligible = len(shape) == 2 if mode == "nf4_dense" else (
            (requantized or hasattr(module, "to_quantized")) and len(shape) > 0 and shape[-1] % params["group_size"] == 0
        )
        selected = eligible and predicate(path, module)
        if not selected:
            continue
        if not isinstance(selected, dict) or mode == "nf4_dense":
            recorded[path] = dict(params)
        elif not selected.get("quantize_input"):
            recorded[path] = resolved(selected.get("mode", "affine"), selected.get("group_size"), selected.get("bits"))
        elif "bits" in selected and "group_size" in selected:
            # A QQLinear is not in the module scan; the full base lists it only through the config entry mlx-lm wrote.
            recorded[path] = {
                "bits": selected["bits"], "group_size": selected["group_size"], "mode": selected.get("mode", "affine")
            }
    model._unsloth_detached_quantization = recorded


def _settle_detached_vision(model, released, target_dtype=None, model_type="") -> int:
    """Returns the bytes released, or reattaches the modules and returns 0 if text cannot run without them."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from .utils import _get_processor_tokenizer

    if not released:
        return 0
    ids = mx.array([list(_PROBE_TOKEN_PAIRS[0][0])])
    try:
        embed = getattr(model, "get_input_embeddings", None)
        if callable(embed):
            embeds = _call_restoring_module_state(model, lambda: embed(ids))
            mx.eval(getattr(embeds, "inputs_embeds", embeds))
        _verify_text_only_wrapper(
            model, getattr(model, "_unsloth_modality_model_type", ""), check_causality=False
        )
    except Exception:
        for name, child in released.items():
            model[name] = child
        if target_dtype is not None:
            _convert_mlx_dtype(model, target_dtype, model_type=model_type)
        _eval_in_chunks(_resident_parameters(model))
        return 0
    processor = getattr(model, "_processor", None)
    for target in (model, processor, _get_processor_tokenizer(processor) if processor else None):
        if target is not None:
            target._unsloth_supports_images = False
    model._unsloth_vision_released = True
    # Adapters record and check the full base's quantization map, so they reload onto a base that kept the tower.
    from .utils import iter_mlx_lora_modules

    holder = _detached_holder(released)
    predicted = getattr(model, "_unsloth_detached_quantization", None) or {}
    packed = getattr(model, "_unsloth_packed_quantization", None) or {}
    released_map = {
        **_quantization_config_to_path_map(
            {path: spec for path, spec in packed.items() if path.split(".", 1)[0] in released}
        ),
        **_quantized_module_map(holder),
        **_quantization_config_to_path_map({path: spec for path, spec in predicted.items() if spec is not None}),
    }
    for path in (path for path, spec in predicted.items() if spec is None):
        released_map.pop(_canonical_mlx_quantization_path(path), None)
    model._unsloth_released_quantization_map = released_map
    # Saving the rest would silently drop adapter state held on the released modules.
    restored = getattr(model, "_unsloth_reloaded_parameter_keys", None) or ()
    adapted = restored or any(True for _ in iter_mlx_lora_modules(model))
    model._unsloth_released_adapter_state = (
        any(True for _ in iter_mlx_lora_modules(holder))
        or any(key.split(".", 1)[0] in released for key in restored)
        or bool(adapted and tree_flatten(holder.trainable_parameters()))
    )
    return sum(value.nbytes for _, value in tree_flatten(released) if isinstance(value, mx.array))


# Marks a zoo whose drop_vision_weights load supports LoRA training and adapter saves.
DROP_VISION_WEIGHTS_TRAINS_LORA = True


def release_vision_weights(model) -> int:
    """Free a VLM's vision modules and return bytes freed; LoRA still trains and saves, whole-model saves refuse."""
    import mlx.core as mx

    freed = _settle_detached_vision(model, _detach_vision_modules(model))
    if freed:
        gc.collect()
        mx.clear_cache()
    return freed


def _resolve_mlx_vlm_model_class(model_type):
    """Resolve the mlx_vlm ``Model`` class for a model_type (honoring remaps)."""
    if not model_type:
        return None
    # Shared with utils' vision-grid resolution: mlx-vlm lower-cases before it remaps.
    from .utils import _mlx_vlm_canonical_model_type
    module_type = _mlx_vlm_canonical_model_type(model_type)
    if not module_type:
        return None
    for candidate in (
        f"mlx_vlm.models.{module_type}.{module_type}",
        f"mlx_vlm.models.{module_type}",
    ):
        try:
            module = importlib.import_module(candidate)
        except (Exception, SystemExit):
            continue
        cls = getattr(module, "Model", None)
        if cls is not None:
            return cls
    return None


_MINICPM_SOURCE_PREFIXES = ("llm.", "vpm.", "apm.")
_MINICPM_MLX_PREFIX_ALIASES = {
    "language_model.": "llm.",
    "vision_tower.": "vpm.",
    "audio_tower.": "apm.",
}
_MINICPM_SANITIZE_TOKEN_SHA256 = (
    "0706ec1a5d2252c16b6e9a2e665c7774fb6061aef763494d8e78d3fda68b439b"
)
_MINICPMV4_7_EMBEDDINGS_TOKEN_SHA256 = (
    "27f53c37ff8473cf4c0e1381016ddfaabe5aafcbba13fc24db79bfc2871c1576",
    "ae6c02d68719bee0ce97ab68458eed1f092aa2ab0398f0b903d5a9bf68cfc7ab",
    "a36cb4f00a865d1d141b6bcfe6fe4f87b40dcb798d2ba00d80f709b1c2d8c10a",
)
# mlx-vlm 0.7.12 keeps CanvasRoPE's rope_deltas, which subtract each row's valid length instead of the padded width.
_MINICPMV4_7_VALID_LENGTH_DELTAS_TOKEN_SHA256 = (
    "a36cb4f00a865d1d141b6bcfe6fe4f87b40dcb798d2ba00d80f709b1c2d8c10a",
)
_MINICPMV4_7_CANVAS_ROPE_TOKEN_SHA256 = (
    "f995c993dd959cc55a43f70f8f87c115d18833179e464426d63153022f4770ec"
)
_GEMMA4_UNUSED_SHARED_KV_TOKEN_SHA256 = (
    "e859b50eb966089f8966a38ca2e69c3b68ccf48c5b4a264fbc01f415be60003f"
)
_XING4_0_HYPER_CONNECTION_CALL_TOKEN_SHA256 = (
    "d33c41e769c36a1d01595314a684092576323fb12077090b3caf83325cf7bf64"
)
_QWEN3_5_VERIFY_QK_TOKEN_SHA256 = (
    "e6f9df6af39d81908f992befef96ce200dd55c55c6fe14cd15c8267a9904dc87"
)
_QWEN3_5_DIVIDED_QK_TOKEN_SHA256 = (
    "bb94a73450a3430389fab37f6c066725705ce042d059289587a9e6f4795e631e"
)


def _source_token_sha256(source: str) -> str:
    """Hash Python tokens while retaining indentation as semantic markers."""

    ignored = {
        tokenize.ENCODING,
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.ENDMARKER,
    }
    parts = []
    try:
        tokens = tokenize.generate_tokens(
            io.StringIO(textwrap.dedent(source)).readline
        )
        for token in tokens:
            if token.type in ignored:
                continue
            if token.type == tokenize.INDENT:
                parts.append("<INDENT>")
            elif token.type == tokenize.DEDENT:
                parts.append("<DEDENT>")
            else:
                parts.append(token.string)
    except (IndentationError, tokenize.TokenError, TypeError):
        return ""
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _ensure_mistral4_yarn_scale(config) -> None:
    """mlx-vlm <= 0.8.6 omits the YaRN mscale transformers puts on Mistral 4's attention."""
    if (config.get("text_config") or config).get("model_type") != "mistral4":
        return
    try:
        from mlx_vlm.models.mistral4.language import Mistral4Attention
    except ImportError:
        return
    build = Mistral4Attention.__init__
    if getattr(build, "_unsloth_yarn_scale", False):
        return

    @wraps(build)
    def __init__(self, config):
        build(self, config)
        rope = config.rope_parameters
        factor = rope.get("factor") or 1
        if factor > 1 and self.scale == self.qk_head_dim**-0.5:  # unless mlx-vlm applied it
            self.scale *= (0.1 * (rope.get("mscale_all_dim") or 0) * math.log(factor) + 1) ** 2

    __init__._unsloth_yarn_scale = True
    Mistral4Attention.__init__ = __init__


def _ensure_mistral5_gradients(model_type) -> None:
    if model_type != "mistral5":
        return
    try:
        from mlx_vlm.models.mistral5 import attention, gdp, language
    except ImportError:
        return
    if getattr(attention.round_fp8, "_unsloth_gradient", False):
        return
    import mlx.core as mx

    stock_round, stock_inverse, stock_reduce = attention.round_fp8, gdp._unit_lower_inverse, language.reduce_experts
    stock_kernel, stock_ops = attention.gated_delta_kernel, attention.gated_delta_ops

    def round_fp8(x, group_size=32, scale=None):
        rounded = mx.custom_function(lambda x: stock_round(x, group_size, scale))
        rounded.vjp(lambda x, cotangent, _output: cotangent)
        return rounded(x)

    @mx.custom_function
    def inverse(lower):
        return stock_inverse(lower)

    @inverse.vjp
    def inverse_vjp(_lower, cotangent, output):
        transposed = output.swapaxes(-1, -2)
        return -(transposed @ cotangent @ transposed)

    @mx.custom_function
    def reduced(values, weights, *order):
        return stock_reduce(values, weights, *order)

    @reduced.vjp
    def reduced_vjp(primals, cotangent, _output):
        values, weights, *order = primals
        # float32 takes mlx-vlm's differentiable path, not its bfloat16 kernel.
        _, (values_grad, weights_grad) = mx.vjp(
            lambda v, w: stock_reduce(v, w, *order), [values.astype(mx.float32), weights], [cotangent.astype(mx.float32)])
        return (values_grad.astype(values.dtype), weights_grad, *(mx.zeros_like(o) for o in order))

    def reduce_experts(values, weights, order=None):
        return reduced(values, weights, *(() if order is None else (order,)))

    @mx.custom_function
    def kernel(*inputs):
        return stock_kernel(*inputs)

    @kernel.vjp
    def kernel_vjp(primals, cotangents, _outputs):
        arrays, mask = primals[:6], primals[6:]
        y, state = cotangents
        if mask:  # the kernel's output is zero at a masked step, unlike the ops'
            y = mx.where(mask[0][..., None, None], y, 0)
        _, grads = mx.vjp(lambda *arrays: stock_ops(*arrays, *mask), list(arrays), [y, state])
        return (*grads, *(mx.zeros_like(m) for m in mask))

    def gated_delta_kernel(q, k, v, g, beta, state, mask=None):
        return kernel(q, k, v, g, beta, state, *(() if mask is None else (mask,)))

    round_fp8._unsloth_gradient = True
    attention.gated_delta_kernel = gated_delta_kernel
    attention.round_fp8, gdp._unit_lower_inverse, language.reduce_experts = round_fp8, inverse, reduce_experts


def _deepseek_v4_tiny_attention(language):
    from mlx_vlm.models.deepseek_v4.config import ModelConfig

    return language.SparseCompressedAttention(ModelConfig(
        num_hidden_layers = 1, hidden_size = 8, num_attention_heads = 1, head_dim = 8, qk_rope_head_dim = 4, q_lora_rank = 8,
        o_groups = 1, o_lora_rank = 8, index_n_heads = 1, index_head_dim = 8, compress_ratios = [4],
    ), 0)


def _wrap_deepseek_v4_caches(language, wrap):
    def patch(attention):
        if hasattr(attention, "_attend"):
            stock = attention._attend

            def _attend(self, x, q, kv, q_residual, mask, cache, offset):
                return stock(self, x, q, kv, q_residual, mask, wrap(self, x, cache), offset)

            attention._attend = _attend
        else:  # mlx-vlm up to 0.7.0
            stock_call = attention.__call__

            def __call__(self, x, mask = None, cache = None, position_offset = None):
                return stock_call(self, x, mask, wrap(self, x, cache), position_offset)

            attention.__call__ = __call__

    patch(language.CompressedAttention)
    patch(language.SparseCompressedAttention)


def _ensure_deepseek_v4_causal_pools(model_type) -> None:
    """mlx-vlm masks V4's pools only through a cache, so uncached training leaked future tokens into the logits."""
    if model_type != "deepseek_v4":
        return
    try:
        from mlx_vlm.models.deepseek_v4 import language
    except ImportError:
        return
    if getattr(language, "_unsloth_causal_pools", False):
        return
    import mlx.core as mx

    def reads_ahead():
        attention, mask = _deepseek_v4_tiny_attention(language), mx.tri(4, dtype = mx.bool_)
        row = mx.arange(1.0, 33).reshape(1, 4, 8)
        other = mx.concatenate([row[:, :3], -row[:, 3:]], axis = 1)
        return not mx.array_equal(attention(row, mask)[:, :3], attention(other, mask)[:, :3])

    class RowPools:
        def __init__(self, ratio):
            self.ratio = ratio

        def accumulate_windows(self, kv, gate, offset):
            usable = kv.shape[1] // self.ratio * self.ratio
            return kv[:, :usable], gate[:, :usable], offset

        def update_and_fetch(self, pooled):
            return pooled

        def make_mask(self, length, offset = 0):
            return mx.arange(length // self.ratio) < mx.arange(1, length + 1)[:, None] // self.ratio

    def causal(attention, x, cache):
        pools = RowPools(attention.compress_ratio)
        return (None, pools, pools) if cache is None else cache

    if reads_ahead():
        _wrap_deepseek_v4_caches(language, causal)
    language._unsloth_causal_pools = True


def _ensure_xing4_0_sliced_hyper_connection_base(model_type) -> None:
    """Slice Xing4.0's hyper-connection base where the installed forward splits it."""

    if model_type != "xing4_0":
        return
    try:
        module = importlib.import_module("mlx_vlm.models.xing4_0.language")
    except Exception:
        return
    connection = getattr(module, "HyperConnection", None)
    if not isinstance(connection, type) or connection.__module__ != module.__name__:
        return
    installed_call = connection.__call__
    if (
        getattr(installed_call, "_unsloth_sliced_base", False)
        or _source_token_sha256(_safe_getsource(installed_call))
        != _XING4_0_HYPER_CONNECTION_CALL_TOKEN_SHA256
    ):
        return
    import mlx.core as mx

    # mx.compile raises `unordered_map::at` when a gradient-checkpointed layer splits a frozen parameter; taking the three parts as slices traces cleanly.
    @wraps(installed_call)
    def patched(self, x):
        config = self.config
        hc = config.hc_mult
        flat = x.reshape(*x.shape[:2], -1).astype(mx.float32)
        flat = flat * mx.rsqrt(
            mx.mean(flat * flat, axis=-1, keepdims=True) + config.rms_norm_eps
        )
        mix = (flat.astype(x.dtype) @ self.hc_fn.astype(x.dtype).T).astype(mx.float32)
        pre, post, comb = mx.split(mix, [hc, 2 * hc], axis=-1)
        pre_b = self.hc_base[:hc]
        post_b = self.hc_base[hc : 2 * hc]
        comb_b = self.hc_base[2 * hc :]
        pre = mx.sigmoid(pre * self.hc_scale[0] + pre_b)
        post = 2 * mx.sigmoid(post * self.hc_scale[1] + post_b)
        comb = comb.reshape(*comb.shape[:-1], hc, hc) * self.hc_scale[
            2
        ] + comb_b.reshape(hc, hc)
        comb = mx.clip(comb, config.mhc_h_res_clamp_min, config.mhc_h_res_clamp_max)
        comb = mx.exp(comb - comb.max(axis=-1, keepdims=True))
        for _ in range(config.hc_sinkhorn_iters):
            comb = comb / (comb.sum(axis=-1, keepdims=True) + config.hc_eps)
            comb = comb / (comb.sum(axis=-2, keepdims=True) + config.hc_eps)
        collapsed = (pre[..., None].astype(x.dtype) * x).sum(axis=2)
        return post.astype(x.dtype), comb.astype(x.dtype), collapsed

    patched._unsloth_sliced_base = True
    connection.__call__ = patched


def _gemma4_unused_shared_kv_weight(model, key) -> bool:
    """Whether the installed Gemma4 model owns this redundant shared-KV key."""

    language_model = getattr(model, "language_model", None)
    cls = type(language_model)
    predicate = cls.__dict__.get("_is_unused_shared_kv_weight")
    if (
        cls.__module__ != "mlx_vlm.models.gemma4.language"
        or cls.__name__ != "LanguageModel"
        or not callable(predicate)
        or _source_token_sha256(_safe_getsource(predicate))
        != _GEMMA4_UNUSED_SHARED_KV_TOKEN_SHA256
    ):
        return False
    match = re.fullmatch(
        r"language_model\.model\.layers\.(0|[1-9][0-9]*)"
        r"\.self_attn\.(?:[kv]_proj\.(?:weight|bias|biases|scales)"
        r"|[kv]_norm\.weight)",
        key,
    )
    if match is None:
        return False
    layers = getattr(getattr(language_model, "model", None), "layers", ())
    try:
        layer_index = int(match.group(1))
        if layer_index >= len(layers):
            return False
        return bool(predicate(language_model, key))
    except (AttributeError, IndexError, TypeError, ValueError):
        return False


def _unconditionally_sanitizes_mlx_vlm_weights(load_model) -> bool:
    """Whether load_model sanitizes model weights without an MLX-format gate."""

    try:
        tree = ast.parse(textwrap.dedent(_safe_getsource(load_model)))
    except (IndentationError, SyntaxError):
        return False
    functions = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "load_model"
    ]
    if len(functions) != 1:
        return False
    function = functions[0]
    sanitize_calls = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sanitize_weights"
        and len(node.args) >= 2
        and all(
            isinstance(argument, ast.Name) and argument.id == expected
            for argument, expected in zip(node.args[:2], ("model", "weights"))
        )
    ]
    direct_assignments = [
        statement
        for statement in function.body
        if isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id == "weights"
        and sanitize_calls
        and statement.value is sanitize_calls[0]
    ]
    if len(sanitize_calls) != 1 or len(direct_assignments) != 1:
        return False
    assignment_index = function.body.index(direct_assignments[0])
    return not any(
        isinstance(node, ast.Return)
        for statement in function.body[:assignment_index]
        for node in ast.walk(statement)
    )


def _minicpmo_sanitize_requires_source_prefixes(sanitize) -> bool:
    """Whether MiniCPM accepts source tower names but drops converted names."""

    try:
        parameters = inspect.signature(
            sanitize,
            follow_wrapped=False,
        ).parameters
    except (TypeError, ValueError):
        return False
    fingerprint = _source_token_sha256(_safe_getsource(sanitize))
    if (
        tuple(parameters) != ("self", "weights")
        or fingerprint != _MINICPM_SANITIZE_TOKEN_SHA256
    ):
        return False

    suffixes = (
        "model.norm._unsloth_probe",
        "embeddings.norm._unsloth_probe",
        "layer_norm._unsloth_probe",
    )
    source_keys = tuple(
        prefix + suffix
        for prefix, suffix in zip(_MINICPM_SOURCE_PREFIXES, suffixes)
    )
    mlx_keys = tuple(
        prefix + suffix
        for prefix, suffix in zip(_MINICPM_MLX_PREFIX_ALIASES, suffixes)
    )
    values = tuple(object() for _ in source_keys)
    probe = types.SimpleNamespace(
        config=types.SimpleNamespace(
            text_config=types.SimpleNamespace(tie_word_embeddings=False),
        ),
    )
    try:
        source_result = sanitize(probe, dict(zip(source_keys, values)))
        mlx_result = sanitize(probe, dict(zip(mlx_keys, values)))
    except Exception:
        return False
    return (
        isinstance(source_result, Mapping)
        and tuple(source_result) == mlx_keys
        and all(source_result[key] is value for key, value in zip(mlx_keys, values))
        and isinstance(mlx_result, Mapping)
        and not mlx_result
    )


def _minicpmo_mlx_sanitize_adapter(original):
    """Delegate converted MiniCPM tower names through its installed sanitizer."""

    if getattr(original, "_unsloth_minicpmo_mlx_weights", False):
        return original
    if not _minicpmo_sanitize_requires_source_prefixes(original):
        return original

    @wraps(original)
    def patched(self, weights):
        if not isinstance(weights, Mapping):
            return original(self, weights)
        has_source_names = any(
            key.startswith(_MINICPM_SOURCE_PREFIXES)
            for key in weights
        )
        mlx_prefix_presence = tuple(
            any(key.startswith(prefix) for key in weights)
            for prefix in _MINICPM_MLX_PREFIX_ALIASES
        )
        if has_source_names and any(mlx_prefix_presence):
            raise ValueError(
                "Unsloth: MiniCPM checkpoint mixes source and MLX tower names."
            )
        if not all(mlx_prefix_presence):
            return original(self, weights)

        prepared = {}
        for key, value in weights.items():
            for target, source in _MINICPM_MLX_PREFIX_ALIASES.items():
                if key.startswith(target):
                    key = source + key[len(target) :]
                    break
            prepared[key] = value
        return original(self, prepared)

    patched._unsloth_minicpmo_mlx_weights = True
    return patched


def _ensure_deepseek_v4_pool_overlap(model_type) -> None:
    """V4 blends each pool of 4 tokens with the 4 before; mlx-vlm's cache forgets those between calls, so for every pool of a reply."""
    if model_type != "deepseek_v4":
        return
    try:
        from mlx_vlm.models.cache import CacheList, PoolingCache, RotatingKVCache
        from mlx_vlm.models.deepseek_v4 import language
    except ImportError:
        return
    if getattr(language, "_unsloth_pool_overlap", False):
        return
    import mlx.core as mx
    import numpy as np

    def forgets():
        compressor, cache = _deepseek_v4_tiny_attention(language).compressor, PoolingCache(4)
        row = mx.arange(64.0).reshape(1, 8, 8) / 64
        compressor(row[:, :4], cache, 0)
        return not mx.allclose(compressor(row[:, 4:], cache, 4), compressor(row, None, 0), atol = 1e-3)

    class Overlap:
        """Pools that only count. ``compressor`` reads the tokens of a finished pool, and the 4 before them, from ``tokens``."""

        def __init__(self, compressor, pools, tokens, end):
            self.compressor, self.pools, self.tokens, self.end, self.make_mask = compressor, pools, tokens, end, pools.make_mask

        def accumulate_windows(self, kv, gate, offset):
            pools, tokens, ratio = self.pools, self.tokens, self.pools.ratio
            behind = kv.shape[1] + ratio + np.array(pools.remainder) - np.array(getattr(pools, "left_padding", 0))
            made = getattr(pools, "_pool_lengths", [pools.offset])
            # A slice of ``kv`` would have mlx compute it for every token.
            nothing = mx.zeros((*kv.shape[:2], 0), dtype = kv.dtype)
            ready, _, base = pools.accumulate_windows(nothing, nothing, offset)
            if not ready.shape[1]:
                return nothing, nothing, base
            at = self.end - behind.reshape(-1, 1) + np.arange(ratio + ready.shape[1])
            x = mx.take_along_axis(tokens, mx.array(at % tokens.shape[1])[..., None], axis = 1)
            kv, gate = self.compressor.wkv(x), self.compressor.wgate(x)
            if not all(made):
                alone = mx.array(made)[:, None, None] == 0
                gate = mx.where(alone & (mx.arange(gate.shape[1])[:, None] < ratio), -mx.inf, gate)
            return kv, gate, base - ratio

        def update_and_fetch(self, pooled):
            return self.pools.update_and_fetch(pooled[:, 1:])

    def overlapping(attention, x, cache):
        if not isinstance(cache, CacheList) or len(cache.caches) != 4:
            return cache
        local, pools, index, before = cache.caches
        if before.keys is None and not pools.empty():
            return cache  # state from plain mlx-vlm, without the tokens
        before.update_and_fetch(x[:, None], mx.zeros((x.shape[0], 1, x.shape[1], 0)))
        tokens, end = before.keys[:, 0], before._idx
        extra = before.keys.shape[2] - before.max_size - 1
        if extra > 0 and x.shape[1] > 1 and getattr(before, "_lengths", None) is None:
            # Else the whole prompt chunk stays until the next token. That token writes in place at ``max_size`` rows, also into a snapshot: keep one more.
            before.keys, before.values = (mx.contiguous(held[:, :, extra:]) for held in (before.keys, before.values))
            before._idx = before.max_size + 1
            if hasattr(before, "left_padding"):
                before.left_padding -= extra
        return local, Overlap(attention.compressor, pools, tokens, end), Overlap(attention.indexer.compressor, index, tokens, end)

    if forgets():
        _wrap_deepseek_v4_caches(language, overlapping)
        stock_make_cache = language.LanguageModel.make_cache

        def make_cache(self):
            caches = stock_make_cache(self)
            for entry in caches:
                pools = entry.caches[1:] if isinstance(entry, CacheList) else ()
                if [pool.ratio for pool in pools] == [4, 4]:
                    entry.caches = (*entry.caches, RotatingKVCache(max_size = 8))
            return caches

        language.LanguageModel.make_cache = make_cache
    language._unsloth_pool_overlap = True


def _ensure_minicpmo_mlx_sanitize(model_type: str) -> None:
    """Preserve converted MiniCPM weights in unconditional sanitize loaders."""

    cls = _resolve_mlx_vlm_model_class(model_type)
    if (
        cls is None
        or cls.__module__ != "mlx_vlm.models.minicpmo.minicpmo"
        or not hasattr(cls, "sanitize")
    ):
        return
    try:
        from mlx_vlm.utils import load_model
    except (ImportError, AttributeError):
        return
    if not _unconditionally_sanitizes_mlx_vlm_weights(load_model):
        return
    adapted = _minicpmo_mlx_sanitize_adapter(cls.sanitize)
    if adapted is not cls.sanitize:
        cls.sanitize = adapted


def _minicpmv4_7_text_positions_adapter(cls):
    """The host-side canvas M-RoPE builder cannot be traced by mx.compile, so text-only batches use token rank."""

    original = cls.__dict__.get("get_input_embeddings")
    rope = getattr(sys.modules.get(cls.__module__), "CanvasRoPE", None)
    source_sha256 = _source_token_sha256(_safe_getsource(original))
    if (
        getattr(original, "_unsloth_minicpmv4_7_text_positions", False)
        or source_sha256 not in _MINICPMV4_7_EMBEDDINGS_TOKEN_SHA256
        or _source_token_sha256(_safe_getsource(getattr(rope, "get_rope_index", None)))
        != _MINICPMV4_7_CANVAS_ROPE_TOKEN_SHA256
    ):
        return original
    import mlx.core as mx

    features_cls = original.__globals__["InputEmbeddingsFeatures"]
    valid_length_deltas = source_sha256 in _MINICPMV4_7_VALID_LENGTH_DELTAS_TOKEN_SHA256

    @wraps(original)
    def patched(self, input_ids, pixel_values=None, **kwargs):
        mask = kwargs.get("attention_mask", kwargs.get("mask"))
        if (
            not getattr(self, "training", False)
            or pixel_values is not None
            or kwargs.get("cached_image_features") is not None
            or kwargs.get("tgt_sizes") is not None
            or kwargs.get("downsample_mode", self.config.downsample_mode)
            not in ("4x", "16x")
            or not isinstance(input_ids, mx.array)
            or input_ids.ndim != 2
            or mask is not None
            and (not isinstance(mask, mx.array) or mask.shape != input_ids.shape)
        ):
            return original(self, input_ids, pixel_values, **kwargs)
        # A traced step cannot read token values, so a literal visual placeholder in a text row trains as a token.
        embeddings = super(cls, self).get_input_embeddings(
            input_ids, pixel_values=None, **kwargs
        )
        batch, width = input_ids.shape
        lengths = width
        if mask is None:
            positions = mx.arange(width, dtype=mx.int32)
        else:
            valid = mask.astype(mx.bool_)
            positions = mx.where(
                valid, mx.cumsum(valid.astype(mx.int32), axis=-1) - 1, 0
            )
            if valid_length_deltas:
                lengths = valid.astype(mx.int32).sum(axis=-1)[:, None]
        positions = mx.broadcast_to(positions, (3, batch, width))
        deltas = positions.max(axis=(0, 2))[:, None] + 1 - lengths
        self.language_model._position_ids = positions
        self.language_model._rope_deltas = deltas
        return features_cls(
            inputs_embeds=embeddings.inputs_embeds,
            position_ids=positions,
            rope_deltas=deltas,
        )

    patched._unsloth_minicpmv4_7_text_positions = True
    return patched


def _ensure_minicpmv4_7_text_positions(model_type: str) -> None:
    cls = _resolve_mlx_vlm_model_class(model_type)
    if (
        cls is None
        or cls.__module__ != "mlx_vlm.models.minicpmv4_7.minicpmv4_7"
        or "get_input_embeddings" not in cls.__dict__
    ):
        return
    cls.get_input_embeddings = _minicpmv4_7_text_positions_adapter(cls)


def _lookup_module_array(root, dotted_key):
    """Resolve a parameter (mx.array) by its checkpoint dotted key, else None."""
    obj = root
    for part in dotted_key.split("."):
        if isinstance(obj, Mapping):
            if part not in obj:
                return None
            obj = obj[part]
        elif isinstance(obj, (list, tuple)):
            if not part.isdigit() or int(part) >= len(obj):
                return None
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


# Inverse of the PyTorch->MLX conv transpose in mlx-vlm sanitize(), keyed by weight ndim.
_MLX_CONV_TRANSPOSE_INVERSE = {3: (0, 2, 1), 4: (0, 3, 1, 2)}


def _ensure_audio_conv_sanitize(model_type: str) -> None:
    """mlx-vlm sanitize transposes already channel-last MLX audio conv weights again; pre-apply the inverse."""
    if not model_type or model_type in _AUDIO_CONV_SANITIZE_PATCHED:
        return
    cls = _resolve_mlx_vlm_model_class(model_type)
    if cls is None:
        return
    sanitize = getattr(cls, "sanitize", None)
    if sanitize is None:
        return
    source = _safe_getsource(sanitize)
    if not source:
        return
    compact = re.sub(r"\s+", "", source)
    conv2d_transpose = "subsample_conv_projection" in source and "transpose(0,2,3,1)" in compact
    conv1d_transpose = "depthwise_conv1d.weight" in source and "transpose(0,2,1)" in compact
    if not (conv2d_transpose or conv1d_transpose):
        return

    original_sanitize = sanitize

    def _is_audio_conv_key(key, ndim):
        if ndim == 4 and "subsample_conv_projection" in key and "conv.weight" in key:
            return conv2d_transpose
        if ndim == 3 and "depthwise_conv1d.weight" in key:
            return conv1d_transpose
        return False

    def patched_sanitize(self, weights):
        prepared = {}
        for key, value in weights.items():
            ndim = getattr(value, "ndim", 0)
            inverse = _MLX_CONV_TRANSPOSE_INVERSE.get(ndim)
            if inverse is not None and _is_audio_conv_key(key, ndim):
                target = _lookup_module_array(self, key)
                target_shape = tuple(getattr(target, "shape", ()) or ())
                if target_shape and target_shape == tuple(value.shape):
                    # Already channel-last: undo the upcoming upstream transpose.
                    value = value.transpose(*inverse)
            prepared[key] = value
        return original_sanitize(self, prepared)

    cls.sanitize = patched_sanitize
    _AUDIO_CONV_SANITIZE_PATCHED.add(model_type)


def _encode_audio_clips_one_at_a_time(get_audio_features):
    @wraps(get_audio_features)
    def per_clip(self, input_features, feature_attention_mask=None,
                 audio_feature_lengths=None):
        if input_features.ndim != 3 or input_features.shape[0] < 2:
            return get_audio_features(
                self, input_features, feature_attention_mask, audio_feature_lengths,
            )
        import mlx.core as mx

        return mx.concatenate([
            get_audio_features(
                self,
                input_features[index:index + 1],
                None if feature_attention_mask is None
                else feature_attention_mask[index:index + 1],
                None if audio_feature_lengths is None
                else audio_feature_lengths[index:index + 1],
            )
            for index in range(input_features.shape[0])
        ], axis=0)

    return per_clip


def _ensure_qwen3_omni_audio_per_clip(model_type: str) -> None:
    """mlx-vlm <= 0.7.4 masks audio chunks by clip index so later clips read the first clip's chunks; clips are encoded one at a time, gated on the tower's source."""
    cls = _resolve_mlx_vlm_model_class(model_type)
    if cls is None or cls.__module__ != "mlx_vlm.models.qwen3_omni_moe.qwen3_omni_moe":
        return
    thinker = importlib.import_module("mlx_vlm.models.qwen3_omni_moe.thinker").Thinker
    audio = importlib.import_module("mlx_vlm.models.qwen3_omni_moe.audio")
    source = _safe_getsource(audio.AudioModel.__call__) or ""
    if (
        "enumerate(feature_lens_after_cnn)" not in source
        or getattr(thinker.get_audio_features, "__wrapped__", None) is not None
    ):
        return
    thinker.get_audio_features = _encode_audio_clips_one_at_a_time(
        thinker.get_audio_features,
    )


def _protect_muse_glimmer_vision(model, config_data):
    from .utils import _mlx_vlm_canonical_model_type

    # Released mlx-vlm drops this field when constructing VisionConfig.
    if not (config_data.get("vision_config") or {}).get("use_ij_pos_encoding"):
        return
    if _mlx_vlm_canonical_model_type(config_data.get("model_type")) != "muse_glimmer":
        return
    tower = getattr(model, "vision_tower", None)
    if tower is None:
        return

    import mlx.core as mx
    from mlx_vlm.models.muse_glimmer.vision import gelu

    mlp = tower.layers[-1].mlp

    class WideOutputMLP(type(mlp)):
        def __call__(self, x):
            if x.dtype != mx.float16:
                return super().__call__(x)
            return self.fc2(gelu(self.fc1(x)).astype(mx.float32))

    class SafeVisionTower(type(tower)):
        def _pixel_shuffle(self, hidden_states, grid, *args, **kwargs):
            if (
                hidden_states.dtype == mx.float32
                and self.patch_embedder.patch_embedding.weight.dtype == mx.float16
            ):
                hidden_states = hidden_states.astype(mx.float16)
            return super()._pixel_shuffle(hidden_states, grid, *args, **kwargs)

    # LoRA fusion replaces fc2. Keep the precision boundary in its callers.
    mlp.__class__ = WideOutputMLP
    tower.__class__ = SafeVisionTower


def _fp16_needs_bf16_modules(model):
    """Some Pixtral/Mistral3 vision features exceed fp16's range (65,504), so these modules stay bf16."""
    model_module = type(model).__module__
    vision_tower = getattr(model, "vision_tower", None)
    vision_module = type(vision_tower).__module__ if vision_tower is not None else ""

    modules = []
    if (
        "mlx_vlm.models.mistral3.mistral3" in model_module
        or "mlx_vlm.models.pixtral" in vision_module
    ):
        if vision_tower is not None:
            modules.append(vision_tower)

        for attr in ("multi_modal_projector", "mm_projector", "connector", "aligner"):
            module = getattr(model, attr, None)
            if module is not None:
                modules.append(module)
                break

    if _has_multimodal_strip_sanitize(model):
        language_backbone = getattr(model, "language_model", None) or getattr(model, "model", None)
        if language_backbone is not None:
            modules.append(language_backbone)

    if getattr(model, "_unsloth_text_only_vlm", False):
        language_backbone = getattr(model, "language_model", None) or getattr(model, "model", None)
        if language_backbone is not None:
            modules.append(language_backbone)

    return tuple(modules)


def _mlx_dtype(dtype):
    """Compared by name: an mx dtype's == raises on anything that is not a dtype."""
    import mlx.core as mx
    supported = {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}
    return supported.get(str(dtype).lower().replace("torch.", "").replace("mlx.core.", ""))


def _resolve_full_finetune_dtype(target_dtype, float32_mixed_precision, mx):
    if target_dtype == mx.bfloat16:
        if type(float32_mixed_precision) is not bool:
            # Match Torch: bf16 full finetuning stays bf16 unless float32_mixed_precision=True is passed explicitly.
            float32_mixed_precision = False
        if float32_mixed_precision is False:
            return mx.bfloat16, False
    return mx.float32, True


def _patch_mixed_precision_set_dtype(model):
    """Patch set_dtype so unstable fp16 vision towers keep a safer dtype."""
    if getattr(model, "_unsloth_mixed_precision_set_dtype_patched", False):
        return

    original_set_dtype = model.set_dtype

    def patched_set_dtype(self, dtype):
        repack = sys.modules.get(f"{__package__}.repack")
        if repack is not None and repack._native_cast is not None and getattr(original_set_dtype, "__func__", None) is repack._native_cast:
            result = repack._set_dtype(self, dtype)
        else:
            result = original_set_dtype(dtype)

        try:
            import mlx.core as mx
        except ImportError:
            return result

        safe_modules = _fp16_needs_bf16_modules(self)
        if dtype == mx.float16 and safe_modules:
            for module in safe_modules:
                if hasattr(module, "set_dtype"):
                    module.set_dtype(mx.bfloat16)
            self._unsloth_vision_precision_override = "bf16"
        else:
            self._unsloth_vision_precision_override = None

        return result

    model.set_dtype = types.MethodType(patched_set_dtype, model)
    model._unsloth_mixed_precision_set_dtype_patched = True


# VLM prompt/template compatibility patches
_vlm_prompt_utils_patched = False
_original_vlm_apply_chat_template = None

_NON_USER_ROLES = frozenset({"system", "assistant"})
_COUNT_RENDERER_ITEM_TYPES = frozenset(
    {"text", "input_text", "image", "image_url", "input_image", "audio", "input_audio", "video", "input_video", "video_url"}
)
_ROLE_PROMPT_NAMES = {
    "user": "Human",
    "assistant": "Assistant",
    "system": "System",
}

# Fragments that identify text modules skipped by default for both LLMs and VLMs.
_DEFAULT_QUANT_SKIP_FRAGMENTS = (
    "lm_head", "embed_tokens",
)

# Fragments that identify multimodal sub-networks we must *never* quantize.
_MULTIMODAL_SKIP_FRAGMENTS = (
    "multi_modal_projector", "mm_projector", "connector", "aligner",
    "projector",
    "vision_tower", "vision_model", "vision_encoder", "visual",
    "embed_vision", "vision_embed_tokens", "img_processor", "img_projection",
    "audio_encoder", "audio_projection", "embed_audio", "sound_encoder", "sound_projection",
    # Connectors no name above matches: MiniCPM-o's two, ERNIE 4.5's, and the one of InternVL-style models.
    "resampler", "audio_projection_layer", "resampler_model", "mlp1",
    # Molmo Point's, whose decoder is not a module of its own to tell it from.
    "build_vit_embedding",
)

# Speech generators beside the decoder are language models of their own, quantized like it.
_SPEECH_OUTPUT_MODULES = ("talker", "code2wav", "tts")

_MLX_QUANT_MODE_DEFAULTS = {
    "affine": (64, 4),
    # CUDA bnb NF4 parity (diagnostic): quantize then dequantize; not memory-saving.
    "nf4_dense": (64, 4),
    "mxfp4": (32, 4),
    "nvfp4": (16, 4),
    "mxfp8": (32, 8),
}


@dataclass
class _MLXQuantizationSpec:
    enabled: bool = False
    bits: int | None = None
    group_size: int | None = None
    mode: str | None = None
    source: str = "none"
    quantize_modules: tuple[str, ...] | None = None
    has_callable_predicate: bool = False
    force_requantize: bool = False
    quantize_embeddings: bool = False

    def to_metadata(self):
        data = asdict(self)
        if self.quantize_modules is not None:
            data["quantize_modules"] = list(self.quantize_modules)
        return data

_LORA_TARGET_ALIASES = {
    "q_proj": {"qkv", "qkv_proj", "query_key_value", "Wqkv"},
    "k_proj": {"qkv", "qkv_proj", "query_key_value", "Wqkv"},
    "v_proj": {"qkv", "qkv_proj", "query_key_value", "Wqkv"},
    "o_proj": {"proj", "out_proj", "dense"},
    "gate_proj": {"gate_up_proj"},
    "up_proj": {"gate_up_proj"},
}


def _dotted_targets(target_modules):
    return [str(target) for target in target_modules or () if "." in str(target)]


def _expand_target_regex(model, target_modules):
    """As in PEFT, a string with pattern characters selects the modules whose whole path it matches."""
    if not isinstance(target_modules, str) or re.fullmatch(r"[\w.-]+", target_modules):
        return target_modules
    from .utils import describe_output_head

    pattern, specs = re.compile(target_modules), _mlx_lora_type_specs()

    def matches(path):
        spellings = [path, path.replace("language_model.model.", "model.language_model.", 1), path.removeprefix("language_model.")]
        tower = _tower_path(path)
        if tower.startswith("vision_tower."):
            spellings += [tower.replace("vision_tower", root, 1) for root in ("model.visual", "model.vision_tower", "model.vision_tower.vision_model")]
        return any(pattern.fullmatch(name.removesuffix(end)) for name in spellings for end in ("", ".linear"))

    paths = _read_without_kept_wrappers(model, lambda view: [
        name for name, module in view.named_modules() if _is_mlx_lora_base(module, specs) and matches(name)])
    head = describe_output_head(model)
    head_path = head.path if head.status != "tied" else None
    return ["lm_head" if path == head_path else path for path in paths if path == head_path or "." in path]


def _decoder_path(path):
    # model.language_model.layers.0 in checkpoints, language_model.model.layers.0 in MLX.
    return ".".join(part for part in str(path).split(".") if part not in ("model", "language_model"))


def _tower_path(path):
    # model.visual.blocks.0 or model.vision_tower.vision_model.encoder.layers.0 in checkpoints, vision_tower.blocks.0 in MLX.
    return re.sub(r"^(?:(?:model|thinker)\.)*(?:visual|vision_tower|vision_model)\.(?:vision_model\.)?", "vision_tower.", str(path))


def _lora_name_matches_target(name, target_modules, root_path="", decoder=False):
    if target_modules is None:
        return True
    if not name:
        return False
    dotted = _dotted_targets(target_modules)
    if dotted:
        spell = _decoder_path if decoder else _tower_path
        path = spell(f"{root_path}.{name}" if root_path else name)
        paths = (path, path.removesuffix(".linear"))
        if any("." in target and any(p == target or p.endswith(f".{target}") for p in paths) for target in map(spell, dotted)):
            return True
    parts = name.split(".")
    leaf = parts[-1]
    parent_leaf = parts[-2] if len(parts) >= 2 else ""
    if (
        leaf in target_modules
        or parent_leaf in target_modules
        or name in target_modules
    ):
        return True
    return any(
        alias in (leaf, parent_leaf)
        for target in target_modules
        for alias in _LORA_TARGET_ALIASES.get(target, ())
    )


def _get_existing_mlx_quantization(config_data: dict):
    if not isinstance(config_data, dict):
        return None
    quantization = config_data.get("quantization", None)
    if quantization:
        return quantization
    quantization_config = config_data.get("quantization_config", None)
    if quantization_config:
        return quantization_config
    return None


def _vlm_config_is_already_quantized(config_data: dict) -> bool:
    """Return True when config indicates pre-quantized MLX/HF weights."""
    quantization = _get_existing_mlx_quantization(config_data)
    if quantization:
        return True
    return False


def _quant_config_to_dict(quantization_config):
    if quantization_config is None:
        return {}
    if isinstance(quantization_config, dict):
        return dict(quantization_config)
    if hasattr(quantization_config, "to_dict"):
        return dict(quantization_config.to_dict())
    data = {}
    for key in (
        "load_in_4bit", "load_in_8bit", "bnb_4bit_compute_dtype",
        "bnb_4bit_quant_type", "bnb_4bit_use_double_quant",
        "llm_int8_threshold", "llm_int8_skip_modules",
    ):
        if hasattr(quantization_config, key):
            data[key] = getattr(quantization_config, key)
    return data


def _reject_unsupported_hf_quantization_fields(config_dict):
    unsupported = []
    allowed_defaults = {
        "bnb_4bit_compute_dtype": ("float32", None),
        "bnb_4bit_quant_type": ("fp4", None),
        "bnb_4bit_quant_storage": ("uint8", None),
        "llm_int8_threshold": (6.0, None),
        "llm_int8_skip_modules": (None, [], {}),
        "llm_int8_enable_fp32_cpu_offload": (False, None),
        "llm_int8_has_fp16_weight": (False, None),
    }
    # Nested checkpoints are not rejected: the bnb dequant path rebuilds the nested absmax exactly.
    double_quant = config_dict.get("bnb_4bit_use_double_quant", None)
    if double_quant is not None and not isinstance(double_quant, bool):
        raise ValueError(
            "Unsloth: bnb_4bit_use_double_quant must be a bool (True or False), "
            f"got {double_quant!r}. Nested/double-quantized checkpoints are "
            "supported on the MLX path; only this value is invalid."
        )
    if double_quant:
        print("Unsloth: bnb_4bit_use_double_quant has no effect; MLX does not use bitsandbytes nested quantization.")
    for key in (
        "bnb_4bit_compute_dtype", "bnb_4bit_quant_type",
        "bnb_4bit_quant_storage",
        "llm_int8_threshold", "llm_int8_skip_modules",
        "llm_int8_enable_fp32_cpu_offload", "llm_int8_has_fp16_weight",
    ):
        value = config_dict.get(key, None)
        if value not in allowed_defaults[key]:
            unsupported.append(key)
    if unsupported:
        raise ValueError(
            "Unsloth: MLX quantization does not support these "
            f"BitsAndBytesConfig fields: {', '.join(sorted(unsupported))}. "
            "Use mlx_quantization_config/q_bits/q_group_size/q_mode instead."
        )


def _normalize_quantize_modules(value):
    if value is None:
        return None
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(str(x) for x in value)
    raise TypeError("Unsloth: quantize_modules must be a string or list of strings.")


def _infer_snapshot_commit(path):
    if not path:
        return None
    parts = os.path.normpath(str(path)).split(os.sep)
    try:
        index = parts.index("snapshots")
    except ValueError:
        return None
    if index + 1 >= len(parts):
        return None
    commit = parts[index + 1]
    return commit or None


def _effective_mlx_quantization_map(model):
    quantized = {}
    quantized.update(_quantization_config_to_path_map(
        _get_existing_mlx_quantization(getattr(model, "_config", None))
    ))
    quantized.update(_quantization_config_to_path_map(
        getattr(model, "_unsloth_quantization_config", None)
    ))
    quantized.update(_quantized_module_map(model))
    return quantized


def _quantized_module_map(model):
    quantized_types = _mlx_quantized_module_types()
    quantized = {}
    for path, module in model.named_modules():
        if not path:
            continue
        # isinstance, not a class-name match: NEFTune's _NEFTuneEmbed subclass must still count.
        if not isinstance(module, quantized_types):
            continue
        path = _canonical_mlx_quantization_path(path)
        entry = {}
        for key in ("bits", "group_size", "mode"):
            if hasattr(module, key):
                value = getattr(module, key)
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    pass
                entry[key] = value
        quantized[path] = entry
    return quantized


def _quantization_config_to_path_map(config):
    if not isinstance(config, dict):
        return {}
    defaults = {
        key: config.get(key)
        for key in ("bits", "group_size", "mode")
        if config.get(key) is not None
    }
    if defaults and "mode" not in defaults:
        defaults["mode"] = "affine"
    reserved = {
        "bits", "group_size", "mode", "quant_method", "skip_vision",
        "skip_projector", "skip_lm_head",
    }
    quantized = {}
    for path, value in config.items():
        if path in reserved or not isinstance(value, dict):
            continue
        entry = dict(defaults)
        entry.update(value)
        if "bits" not in entry or "group_size" not in entry:
            continue
        if "mode" not in entry:
            entry["mode"] = "affine"
        quantized[_canonical_mlx_quantization_path(str(path))] = {
            key: int(item) if key in ("bits", "group_size") else item
            for key, item in entry.items()
            if key in ("bits", "group_size", "mode")
        }
    return quantized


def _canonical_mlx_quantization_path(path):
    # mlx-lm LoRA/DoRA wrappers keep the base layer under these names; metadata must name the base path.
    for suffix in (".linear", ".embedding"):
        if path.endswith(suffix):
            return path[:-len(suffix)]
    return path


def _normalize_quantization_map(value):
    if not value:
        return {}
    normalized = {}
    for path, config in dict(value).items():
        path = _canonical_mlx_quantization_path(str(path))
        if not isinstance(config, dict):
            normalized[path] = config
            continue
        entry = {}
        for key in ("bits", "group_size", "mode"):
            if key not in config:
                continue
            item = config[key]
            try:
                item = int(item)
            except (TypeError, ValueError):
                pass
            entry[key] = item
        normalized[path] = entry
    return normalized


def _validate_mlx_adapter_base(model, adapter_cfg):
    expected_map = _normalize_quantization_map(
        adapter_cfg.get("base_resolved_quantization_map")
        or adapter_cfg.get("base_quantization_map")
    )
    if expected_map:
        live_map = _normalize_quantization_map({
            **(getattr(model, "_unsloth_released_quantization_map", None) or {}),
            **_effective_mlx_quantization_map(model),
        })
        expected_paths = set(expected_map)
        live_paths = set(live_map)
        missing = sorted(expected_paths - live_paths)
        extra = live_paths - expected_paths
        changed = sorted(
            path for path in expected_paths & live_paths
            if expected_map[path] != live_map[path]
        )

        # Legacy allowance only for unmarked, Switch-free maps: old saves could not see quantized Switch modules.
        switch_types = _mlx_quantized_switch_module_types()
        legacy_switch_paths = {
            _canonical_mlx_quantization_path(path)
            for path, module in model.named_modules()
            if path and isinstance(module, switch_types)
        }
        switch_aware_map = bool(
            adapter_cfg.get("base_resolved_quantization_map_supports_switch")
        ) or not expected_paths.isdisjoint(legacy_switch_paths)
        if not switch_aware_map:
            extra -= legacy_switch_paths
        from .utils import _vlm_nvfp4_types
        scaled_types = _vlm_nvfp4_types()
        if scaled_types and not adapter_cfg.get("base_resolved_quantization_map_supports_scaled_nvfp4"):
            extra -= {
                _canonical_mlx_quantization_path(path)
                for path, module in model.named_modules()
                if path and isinstance(module, scaled_types)
            }
        extra = sorted(extra)
        if missing or extra or changed:
            details = []
            if missing:
                details.append(f"missing quantized modules: {missing[:5]!r}")
            if extra:
                details.append(f"unexpected quantized modules: {extra[:5]!r}")
            if changed:
                details.append(f"changed quantized modules: {changed[:5]!r}")
            detail_text = "; ".join(details) if details else "quantization map differs"
            raise ValueError(
                "Unsloth: This MLX adapter was saved for a base model with a "
                f"different resolved quantization map ({detail_text}). Reload "
                "the adapter with the exact saved base and quantization settings, "
                "or export a standalone merged/quantized model."
            )

    expected_config = adapter_cfg.get("base_quantization_config")
    if isinstance(expected_config, dict) and {"bits", "group_size"} <= set(expected_config):
        expected = _global_quant_params(expected_config)
        live = (
            _global_quant_params(getattr(model, "_unsloth_quantization_config", None))
            or _global_quant_params(
                _get_existing_mlx_quantization(getattr(model, "_config", None))
            )
        )
        if expected is not None and live is None and not expected_map:
            raise ValueError(
                "Unsloth: This MLX adapter was saved with base quantization "
                f"{expected!r}, but the reloaded base has no verifiable MLX "
                "quantization config. Reload the adapter with the exact saved "
                "base and quantization settings, or export a standalone "
                "merged/quantized model."
            )
        if expected is not None and live is not None and live != expected:
            raise ValueError(
                "Unsloth: This MLX adapter was saved with base quantization "
                f"{expected!r}, but the reloaded base has {live!r}."
            )


def _quant_config_from_resolved_map(resolved_map):
    resolved_map = _normalize_quantization_map(resolved_map)
    if not resolved_map:
        return None
    configs = {
        (
            config.get("bits"),
            config.get("group_size"),
            config.get("mode", "affine"),
        )
        for config in resolved_map.values()
    }
    if len(configs) != 1:
        return None
    bits, group_size, mode = next(iter(configs))
    if bits is None or group_size is None:
        return None
    return {
        "bits": bits,
        "group_size": group_size,
        "mode": mode,
        "quantize_modules": sorted(resolved_map),
    }


def _normalize_mlx_lora_module_paths(module_paths):
    if module_paths is None:
        return []
    if isinstance(module_paths, str):
        return [module_paths] if module_paths else []
    if isinstance(module_paths, os.PathLike):
        s = os.fspath(module_paths)
        return [s] if s else []
    if isinstance(module_paths, dict):
        out = []
        for value in module_paths.values():
            out.extend(_normalize_mlx_lora_module_paths(value))
        return out
    if isinstance(module_paths, (list, tuple, set)):
        out = []
        for p in module_paths:
            if isinstance(p, str):
                if p:
                    out.append(p)
            elif isinstance(p, os.PathLike):
                s = os.fspath(p)
                if s:
                    out.append(s)
        return out
    return []


def _infer_rank_from_saved_adapter(adapter_weights_file, module_path):
    """Compat shim: reads the LoRA rank from the saved tensor for module_path, for legacy adapters saved without
    rank/scale/dropout; returns None if the file or path is absent or imports fail."""
    if not adapter_weights_file or not os.path.exists(adapter_weights_file):
        return None
    try:
        from safetensors import safe_open
    except Exception:
        return None
    candidate_suffixes = (
        ".lora_a.weight", ".lora_a",
        ".lora_A.weight", ".lora_A",
        ".lora_embedding_a.weight", ".lora_embedding_a",
    )
    # Suffixes whose 2-D shape is (rank, in_dims); raw `.lora_a` is (in_dims, rank).
    _rank_first_2d_suffixes = frozenset({
        ".lora_a.weight",
        ".lora_A",
        ".lora_A.weight",
    })
    try:
        with safe_open(adapter_weights_file, framework="numpy") as _f:
            keys = set(_f.keys())
            for suffix in candidate_suffixes:
                key = f"{module_path}{suffix}"
                if key not in keys:
                    continue
                shape = tuple(_f.get_slice(key).get_shape())
                if not shape:
                    return None
                # MoE/switch (experts, rank, in_dims): rank is shape[-2].
                if len(shape) >= 3:
                    return int(shape[-2])
                if suffix == ".lora_a" and len(shape) == 2:
                    b_key = f"{module_path}.lora_b"
                    if b_key in keys:
                        b_shape = tuple(_f.get_slice(b_key).get_shape())
                        if len(b_shape) == 3:
                            experts, _, rank = b_shape
                            if shape[0] == experts * rank:
                                return int(rank)
                if suffix in _rank_first_2d_suffixes:
                    return int(shape[0])
                return int(shape[-1])
    except Exception:
        return None
    return None


def _apply_lora_at_paths(model, module_paths, adapter_cfg, adapter_weights_file=None):
    """mlx-lm's load_adapters rebuilds only the language tower; recreate LoRA/DoRA at the saved paths."""
    import mlx.nn as nn

    module_paths = _normalize_mlx_lora_module_paths(module_paths)
    if not module_paths:
        return 0

    type_specs = _mlx_lora_type_specs(include_convolutions=True)
    from mlx_lm.tuner.dora import DoRAEmbedding, DoRALinear
    from mlx_lm.tuner.lora import LoRAEmbedding

    embedding_types = (nn.Embedding, nn.QuantizedEmbedding)
    fine_tune_type = str(adapter_cfg.get("fine_tune_type", "lora")).lower()
    use_dora = fine_tune_type == "dora"

    # Defer rank validation until a module needs wrapping, so a legacy adapter with no rank (but already wrapped by load_adapters) doesn't crash here.
    _metadata = {"rank": None, "scale": None, "dropout": None}
    _per_path_ranks = adapter_cfg.get("unsloth_mlx_lora_module_ranks") or {}
    _per_path_scales = adapter_cfg.get("unsloth_mlx_lora_module_scales") or {}

    def _ensure_metadata(module_path=None):
        if _metadata["rank"] is not None:
            return
        lora_params = adapter_cfg.get("lora_parameters") or {}
        raw_rank = lora_params.get("rank", adapter_cfg.get("rank"))
        if raw_rank is None and module_path is not None:
            # Legacy fallback: recover rank from the saved tensor shape; scale/dropout stay at 1.0 / 0.0.
            raw_rank = _infer_rank_from_saved_adapter(
                adapter_weights_file, module_path,
            )
        if raw_rank is None:
            raise ValueError(
                "Unsloth MLX: adapter_config.json is missing LoRA rank "
                "metadata and rank could not be inferred from "
                "adapters.safetensors; refusing to recreate adapter "
                "wrappers with placeholder rank=8. Re-save the adapter "
                "with rank/scale/dropout populated."
            )
        # The outer catch preserves only the Unsloth MLX: prefix; a plain ValueError would be swallowed.
        try:
            _metadata["rank"] = int(raw_rank)
            _metadata["scale"] = float(
                lora_params.get("scale", adapter_cfg.get("scale", 1.0))
            )
            _metadata["dropout"] = float(
                lora_params.get("dropout", adapter_cfg.get("dropout", 0.0))
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Unsloth MLX: adapter_config.json has invalid LoRA "
                "rank/scale/dropout metadata; refusing to recreate adapter "
                "wrappers with placeholder defaults. Re-save the adapter "
                "with numeric rank, scale, and dropout values."
            ) from exc

    by_name = dict(model.named_modules())
    linear_types = (nn.Linear, nn.QuantizedLinear)
    attached = 0
    # Track per-path skip reasons for the final warning; the saved-vs-live key diff is the gate that actually raises.
    _skipped_paths = []
    for name in module_paths:
        module = by_name.get(name)
        if module is None:
            _skipped_paths.append((name, "module_missing"))
            continue
        if hasattr(module, "lora_a") and hasattr(module, "lora_b"):
            _want_rank = _per_path_ranks.get(name)
            _want_scale = _per_path_scales.get(name)
            _have_rank = None
            try:
                _b = getattr(module, "lora_b", None)
                if hasattr(module, "num_experts") and getattr(_b, "ndim", 0) >= 3:
                    _have_rank = int(_b.shape[-1])
                else:
                    _have_rank = int(module.lora_a.shape[-1])
            except Exception:
                pass
            _have_scale = getattr(module, "scale", None)
            _rank_ok = _want_rank is None or _have_rank == int(_want_rank)
            try:
                _scale_ok = (
                    _want_scale is None
                    or (_have_scale is not None
                        and float(_have_scale) == float(_want_scale))
                )
            except (TypeError, ValueError):
                _scale_ok = True
            _base_mod = (
                getattr(module, "linear", None)
                or getattr(module, "embedding", None)
            )
            if (_rank_ok and _scale_ok) or _base_mod is None:
                continue
            module = _base_mod
            by_name[name] = module
        type_spec = _mlx_lora_spec_for_module(module, type_specs)
        if use_dora and isinstance(module, linear_types):
            type_spec = None
        lora_cls = None
        if type_spec is None and use_dora and isinstance(module, linear_types):
            lora_cls = DoRALinear
        elif type_spec is None and isinstance(module, embedding_types):
            lora_cls = DoRAEmbedding if use_dora else LoRAEmbedding
        if type_spec is None and lora_cls is None:
            _skipped_paths.append(
                (name, f"unhandled_type:{type(module).__name__}"),
            )
            continue
        if name in _per_path_ranks or name in _per_path_scales:
            if name not in _per_path_ranks or name not in _per_path_scales:
                _ensure_metadata(module_path=name)
            _rank = int(_per_path_ranks.get(name, _metadata["rank"] or 0))
            _scale = float(
                _per_path_scales.get(
                    name,
                    _metadata["scale"] if _metadata["scale"] is not None else 1.0,
                )
            )
            _dropout = _metadata["dropout"] if _metadata["dropout"] is not None else 0.0
            if _metadata["dropout"] is None:
                _lp = adapter_cfg.get("lora_parameters") or {}
                _dropout = float(_lp.get("dropout", adapter_cfg.get("dropout", 0.0)))
        else:
            _ensure_metadata(module_path=name)
            _rank = _metadata["rank"]
            _scale = _metadata["scale"]
            _dropout = _metadata["dropout"]
        if type_spec is not None:
            wrapped = _mlx_lora_from_base(
                module,
                {**_metadata, "rank": _rank, "scale": _scale, "dropout": _dropout},
                specs=type_specs,
            )
        else:
            wrapped = lora_cls.from_base(
                module, r=_rank, scale=_scale, dropout=_dropout,
            )
        # Resolve numeric path segments (e.g. `...layers.0`) via parent[int(seg)] then getattr; same on the leaf so list-indexed wrappers install.
        parts = name.split(".")
        parent = model
        parent_reachable = True
        for seg in parts[:-1]:
            try:
                parent = parent[int(seg)]
            except (ValueError, TypeError):
                next_parent = getattr(parent, seg, None)
                if next_parent is None:
                    parent_reachable = False
                    break
                parent = next_parent
            except (IndexError, KeyError):
                parent_reachable = False
                break
        if not parent_reachable or parent is None:
            _skipped_paths.append((name, "parent_unreachable"))
            continue
        leaf = parts[-1]
        try:
            parent[int(leaf)] = wrapped
        except (ValueError, TypeError):
            if not hasattr(parent, leaf):
                _skipped_paths.append((name, "parent_unreachable"))
                continue
            setattr(parent, leaf, wrapped)
        except (IndexError, KeyError):
            _skipped_paths.append((name, "parent_unreachable"))
            continue
        attached += 1

    if _skipped_paths:
        _preview = ", ".join(
            f"{name} ({reason})" for name, reason in _skipped_paths[:5]
        )
        if len(_skipped_paths) > 5:
            _preview += f", ... (+{len(_skipped_paths) - 5} more)"
        warnings.warn(
            f"Unsloth MLX: skipped {len(_skipped_paths)} saved auxiliary "
            f"LoRA path(s) during reload: {_preview}. Their saved tensors "
            "will not bind into the live model; the saved-vs-live key diff "
            "may also raise.",
            stacklevel=2,
        )
    return attached


def _eval_mlx_model_after_adapter_reload(model):
    try:
        model.eval()
    except Exception:
        pass
    return model


# Saved-file suffixes used by _warn_missing_adapter_keys; `.m` and `.m.weight` cover raw and layer-wrapped DoRA magnitudes.
_ADAPTER_LORA_KEY_SUFFIXES = (
    ".lora_a", ".lora_b",
    ".lora_a.weight", ".lora_b.weight",
    ".lora_A", ".lora_B",
    ".lora_A.weight", ".lora_B.weight",
    ".lora_embedding_a", ".lora_embedding_b",
    ".lora_embedding_a.weight", ".lora_embedding_b.weight",
    ".m", ".m.weight",
)


def _unfreeze_saved_mlx_non_adapter_parameters(model, adapter_weights_file):
    """Restore trainability for non-adapter tensors saved in a checkpoint."""
    from safetensors import safe_open
    from mlx.utils import tree_flatten
    from .utils import collect_mlx_lora_adapter_tensors

    with safe_open(adapter_weights_file, framework="numpy") as adapter_file:
        saved_keys = set(adapter_file.keys())
    live_keys = {name for name, _ in tree_flatten(model.parameters())}
    adapter_keys = set(collect_mlx_lora_adapter_tensors(model))
    modules = {"": model, **dict(model.named_modules())}
    restored = set()
    for path in (saved_keys & live_keys) - adapter_keys:
        parts = path.split(".")
        for split in range(len(parts) - 1, -1, -1):
            module_path = ".".join(parts[:split])
            module = modules.get(module_path)
            if module is None:
                continue
            key = ".".join(parts[split:])
            module.unfreeze(keys=[key], recurse=False, strict=False)
            restored.add(path)
            break
    model._unsloth_reloaded_parameter_keys = restored
    _rebuild_cpt_full_module_weight_keys(model, restored)


def _rebuild_cpt_full_module_weight_keys(model, restored_keys):
    """Adapter reload never runs get_peft_model, which records the CPT scoped-LR keys, so re-derive them."""
    if not restored_keys:
        return
    from .utils import describe_output_head

    specs = []
    embedding, embedding_path = _resolve_embedding_module(model)
    if embedding is not None:
        specs.append((embedding_path, embedding))
    head = describe_output_head(model)
    if head.module is not None:
        specs.append((head.path, head.module))
    if not specs:
        return
    # Only tensors this reload made trainable; anything else stays on the main LR.
    keys = _full_module_weight_keys(model, specs) & set(restored_keys)
    if keys:
        model._unsloth_cpt_full_module_weight_keys = keys
        float16_model = _has_float16_parameters(model)
        for _path, module in specs:
            if _full_module_weight_keys(model, [(_path, module)]) & keys:
                _restore_float16_full_module(module, float16_model)


def _is_partial_mlx_checkpoint(model, adapter_weights_file):
    """A whole-model save is a full fine-tune and reloads unfrozen; a strict subset retrains only those tensors."""
    if not adapter_weights_file or not os.path.exists(adapter_weights_file):
        return False
    from safetensors import safe_open
    from mlx.utils import tree_flatten

    with safe_open(adapter_weights_file, framework="numpy") as adapter_file:
        saved_keys = set(adapter_file.keys())
    if not saved_keys:
        return False
    live_keys = {name for name, _ in tree_flatten(model.parameters())}
    # Overlap required: a checkpoint naming no live key is a mismatch, not a partition; the existing missing-key check should own that error.
    return bool(saved_keys & live_keys) and not live_keys <= saved_keys


def _load_pathless_mlx_adapter(
    model, local_path, adapter_weights_file, adapter_cfg, full_finetuning,
):
    """load_adapters never freezes, so freeze first and re-enable only the tensors of a partial checkpoint."""
    from mlx_lm.tuner.utils import load_adapters

    partial_full_module = (
        not full_finetuning
        and adapter_cfg.get("fine_tune_type") == "full"
        and _is_partial_mlx_checkpoint(model, adapter_weights_file)
    )
    if partial_full_module:
        model.freeze()
    model = load_adapters(model, local_path)
    if partial_full_module:
        _unfreeze_saved_mlx_non_adapter_parameters(model, adapter_weights_file)
    return model


def _saved_mlx_lora_tensor_shapes(adapter_weights_file):
    """Return raw MLX LoRA A/B shapes grouped by module path."""
    if not adapter_weights_file or not os.path.exists(adapter_weights_file):
        return {}

    from safetensors import safe_open

    roots = {}
    with safe_open(adapter_weights_file, framework="numpy") as adapter_file:
        for key in adapter_file.keys():
            for suffix, side in ((".lora_a", "a"), (".lora_b", "b")):
                if key.endswith(suffix):
                    roots.setdefault(key[:-len(suffix)], {})[side] = tuple(
                        adapter_file.get_slice(key).get_shape()
                    )
                    break
    return roots


def _validate_pathless_switch_adapter(model, tensor_shapes, adapter_cfg, weights_file):
    """Preflight pathless Switch tensors before upstream strict=False loading."""
    import mlx.nn as nn

    specs = _mlx_lora_type_specs()
    modules = dict(model.named_modules())
    lora_params = adapter_cfg.get("lora_parameters") or {}

    for path, saved in tensor_shapes.items():
        module = modules.get(path)
        spec = _mlx_lora_spec_for_module(module, specs) if module is not None else None
        if spec is None or isinstance(module, (nn.Linear, nn.QuantizedLinear)):
            continue
        if set(saved) != {"a", "b"}:
            raise RuntimeError(
                "Unsloth MLX: saved Switch LoRA path has an incomplete A/B "
                f"tensor pair; refusing to load a partial adapter ({path!r})."
            )

        rank = lora_params.get("rank", adapter_cfg.get("rank"))
        if rank is None:
            rank = _infer_rank_from_saved_adapter(weights_file, path)
        if rank is None:
            raise RuntimeError(
                f"Unsloth MLX: cannot infer the saved Switch LoRA rank for {path!r}."
            )
        wrapped = spec.wrapper_type.from_base(
            module, r=int(rank), scale=1.0, dropout=0.0,
        )
        expected = {
            "a": tuple(wrapped.lora_a.shape),
            "b": tuple(wrapped.lora_b.shape),
        }
        if saved != expected:
            raise RuntimeError(
                "Unsloth MLX: saved Switch LoRA tensors are shape-incompatible "
                f"with {path!r}; refusing to load a partial adapter."
            )
def _warn_missing_adapter_keys(model, adapter_weights_file):
    """Compares shape too, so a wrong-rank live wrapper counts as missing; returns the missing keys."""
    if not adapter_weights_file or not os.path.exists(adapter_weights_file):
        return []
    try:
        from safetensors import safe_open
        from mlx.utils import tree_flatten as _tree_flatten

        with safe_open(adapter_weights_file, framework="numpy") as _f:
            _saved_shapes = {
                k: tuple(_f.get_slice(k).get_shape())
                for k in _f.keys()
                if k.endswith(_ADAPTER_LORA_KEY_SUFFIXES)
            }
        _bound_shapes = {}
        for k, v in _tree_flatten(model.parameters()):
            if not k.endswith(_ADAPTER_LORA_KEY_SUFFIXES):
                continue
            shape = getattr(v, "shape", None)
            _bound_shapes[k] = tuple(shape) if shape is not None else None
        # Presence AND shape: a pure key-set diff would call a wrong-rank wrapper fully bound, and strict=False would drop the saved tensors.
        _missing = sorted(
            k for k, saved_shape in _saved_shapes.items()
            if k not in _bound_shapes or _bound_shapes[k] != saved_shape
        )
        if _missing:
            def _describe(k):
                live = _bound_shapes.get(k)
                if live is None:
                    return f"{k} saved={_saved_shapes[k]} live=<missing>"
                return f"{k} saved={_saved_shapes[k]} live={live}"

            _preview = ", ".join(_describe(k) for k in _missing[:5])
            if len(_missing) > 5:
                _preview += f", ... (+{len(_missing) - 5} more)"
            warnings.warn(
                f"Unsloth MLX: {len(_missing)} saved LoRA adapter "
                f"tensor(s) are missing or shape-incompatible with the "
                f"live module tree and will not load: {_preview}",
                stacklevel=3,
            )
        return _missing
    except Exception as _diff_exc:
        raise RuntimeError(
            "Unsloth MLX: failed to validate saved LoRA tensor shapes."
        ) from _diff_exc


def _adapter_actual_quant_config(adapter_cfg, resolved_map):
    expected = _global_quant_params(adapter_cfg.get("base_quantization_config"))
    if expected is not None:
        expected["quantize_modules"] = None
        return expected
    return _quant_config_from_resolved_map(resolved_map)


def _peft_import_quant_override(flags):
    if flags.get("load_in_4bit") is False:
        return True
    if any(
        flags.get(k)
        for k in ("load_in_8bit", "load_in_16bit", "load_in_fp8",
                  "load_in_mxfp4", "load_in_nvfp4")
    ):
        return True
    return any(
        flags.get(k) is not None
        for k in ("q_bits", "q_mode", "q_group_size",
                  "mlx_quantization_config", "quantization_config")
    )


def _adapter_base_revision(adapter_cfg):
    return (
        adapter_cfg.get("base_model_commit_hash")
        or adapter_cfg.get("base_model_revision")
    )


def _adapter_needs_runtime_quantization(adapter_cfg, quant_policy):
    if adapter_cfg.get("requires_unsloth_mlx_runtime_quantization") is not None:
        return bool(adapter_cfg.get("requires_unsloth_mlx_runtime_quantization"))
    source = adapter_cfg.get("base_quantized_source")
    if source is not None:
        return source == "runtime"
    return bool(quant_policy.get("enabled"))


def _resolve_mlx_quantization_spec(
    *,
    load_in_4bit,
    load_in_8bit,
    load_in_16bit,
    load_in_fp8,
    load_in_mxfp4,
    load_in_nvfp4,
    full_finetuning,
    q_bits,
    q_group_size,
    q_mode,
    mlx_quantization_config,
    quantization_config,
    quant_predicate,
    quantize_modules,
    force_requantize,
    quantize_embeddings=False,
):
    if full_finetuning:
        load_in_4bit = load_in_8bit = load_in_fp8 = False
        load_in_mxfp4 = load_in_nvfp4 = False
        load_in_16bit = True

    mlx_config = dict(mlx_quantization_config or {})
    if "quantize_modules" in mlx_config and quantize_modules is None:
        quantize_modules = mlx_config.get("quantize_modules")
    if "modules" in mlx_config and quantize_modules is None:
        quantize_modules = mlx_config.get("modules")

    hf_config = _quant_config_to_dict(quantization_config)
    if hf_config:
        if not mlx_config and any(
            key in hf_config
            for key in (
                "bits", "q_bits", "group_size", "q_group_size", "mode", "q_mode",
                "quantize_modules", "modules",
            )
        ):
            mlx_config = dict(hf_config)
        _reject_unsupported_hf_quantization_fields(hf_config)
        if hf_config.get("load_in_4bit"):
            load_in_4bit = True
        if hf_config.get("load_in_8bit"):
            load_in_8bit = True
        if hf_config.get("load_in_mxfp4"):
            load_in_mxfp4 = True
        if hf_config.get("load_in_nvfp4"):
            load_in_nvfp4 = True
        if quantize_modules is None:
            if "quantize_modules" in hf_config:
                quantize_modules = hf_config.get("quantize_modules")
            elif "modules" in hf_config:
                quantize_modules = hf_config.get("modules")

    explicit_mlx_quant_config = bool(mlx_config) or q_bits is not None or q_mode is not None
    if explicit_mlx_quant_config and load_in_4bit and not any((
        load_in_8bit, load_in_fp8, load_in_mxfp4, load_in_nvfp4, load_in_16bit,
    )):
        # FastMLXModel defaults load_in_4bit=True for CUDA API parity, but explicit MLX quantization knobs should not be silently shadowed by that default.
        if not hf_config.get("load_in_4bit"):
            print(
                "Unsloth: Explicit MLX quantization settings detected - "
                "disabling the default load_in_4bit=True."
            )
            load_in_4bit = False

    load_flags = {
        "load_in_4bit": bool(load_in_4bit),
        "load_in_8bit": bool(load_in_8bit),
        "load_in_fp8": bool(load_in_fp8),
        "load_in_mxfp4": bool(load_in_mxfp4),
        "load_in_nvfp4": bool(load_in_nvfp4),
        "load_in_16bit": bool(load_in_16bit),
    }
    if load_flags["load_in_4bit"] and any(
        load_flags[x] for x in (
            "load_in_8bit", "load_in_fp8", "load_in_mxfp4",
            "load_in_nvfp4", "load_in_16bit",
        )
    ):
        # FastMLXModel keeps CUDA Unsloth's load_in_4bit=True default; explicit non-4bit flags override it, e.g. from_pretrained(..., load_in_8bit=True).
        load_flags["load_in_4bit"] = False
        load_in_4bit = False
    active = [name for name, enabled in load_flags.items() if enabled]
    if len([x for x in active if x != "load_in_16bit"]) > 1:
        raise ValueError(
            "Unsloth: pass only one MLX quantization load flag among "
            "load_in_4bit, load_in_8bit, load_in_fp8, load_in_mxfp4, "
            "and load_in_nvfp4."
        )
    if load_in_16bit and any(load_flags[x] for x in (
        "load_in_4bit", "load_in_8bit", "load_in_fp8",
        "load_in_mxfp4", "load_in_nvfp4",
    )):
        raise ValueError("Unsloth: load_in_16bit conflicts with quantized load flags.")

    if load_in_16bit:
        return _MLXQuantizationSpec(
            enabled=False,
            source="load_in_16bit",
            quantize_modules=_normalize_quantize_modules(quantize_modules),
            has_callable_predicate=quant_predicate is not None,
            force_requantize=bool(force_requantize),
        )

    source = "none"
    if load_in_4bit:
        bits, mode, source = 4, "affine", "load_in_4bit"
    elif load_in_8bit:
        bits, mode, source = 8, "affine", "load_in_8bit"
    elif load_in_fp8:
        bits, mode, source = 8, "mxfp8", "load_in_fp8"
    elif load_in_mxfp4:
        bits, mode, source = 4, "mxfp4", "load_in_mxfp4"
    elif load_in_nvfp4:
        bits, mode, source = 4, "nvfp4", "load_in_nvfp4"
    elif mlx_config:
        bits = mlx_config.get("bits", mlx_config.get("q_bits", q_bits))
        mode = mlx_config.get("mode", mlx_config.get("q_mode", q_mode))
        if bits is None and mode is None:
            bits, mode = 4, "affine"
        source = "mlx_quantization_config"
    else:
        bits, mode = q_bits, q_mode
        source = "q_args" if bits is not None or mode is not None else "none"

    if source.startswith("load_in"):
        # q_group_size is the only low-level override intentionally allowed for Unsloth-style load flags.
        group_size = q_group_size
    else:
        group_size = mlx_config.get("group_size", mlx_config.get("q_group_size", q_group_size))

    if mode is None and bits is not None:
        mode = "affine"
    if mode is not None:
        if mode not in _MLX_QUANT_MODE_DEFAULTS:
            raise ValueError(
                f"Unsloth: Unsupported MLX q_mode={mode!r}. "
                f"Supported modes: {sorted(_MLX_QUANT_MODE_DEFAULTS)}"
            )
        default_group, default_bits = _MLX_QUANT_MODE_DEFAULTS[mode]
        bits = bits or default_bits
        group_size = group_size or default_group

    enabled = bits is not None or mode is not None
    return _MLXQuantizationSpec(
        enabled=bool(enabled),
        bits=int(bits) if bits is not None else None,
        group_size=int(group_size) if group_size is not None else None,
        mode=mode,
        source=source,
        quantize_modules=_normalize_quantize_modules(quantize_modules),
        has_callable_predicate=quant_predicate is not None,
        force_requantize=bool(force_requantize),
        quantize_embeddings=bool(quantize_embeddings),
    )


def _global_quant_params(quantization):
    if not isinstance(quantization, dict):
        return None
    if {"bits", "group_size"} <= set(quantization):
        return {
            "bits": quantization.get("bits"),
            "group_size": quantization.get("group_size"),
            "mode": quantization.get("mode", "affine"),
        }
    return None


def _missing_global_quantization(config):
    entries = config.get("quantization")
    keys = {"group_size", "bits", "mode"}
    if not isinstance(entries, dict) or not keys.isdisjoint(entries):
        return {}
    counts = Counter()
    modules = {}
    for path, entry in entries.items():
        if not isinstance(entry, dict):
            return {}
        if not entry:  # The predicate left this module dense.
            continue
        mode = entry.get("mode", "affine")
        if keys.isdisjoint(entry) or mode not in ("affine", "mxfp4", "mxfp8", "nvfp4"):
            return {}
        group, bits = entry.get("group_size"), entry.get("bits")
        if any(v is not None and (type(v) is not int or v <= 0) for v in (group, bits)):
            return {}
        default_group, default_bits = _MLX_QUANT_MODE_DEFAULTS[mode]
        counts[group or default_group, bits or default_bits, mode] += 1
        modules[path] = entry
    if not counts:
        return {}
    group, bits, mode = max(counts, key=counts.get)
    grid = {"group_size": group, "bits": bits, "mode": mode, **modules}
    return {"quantization": grid, "quantization_config": grid}


def _ensure_quantization_compatible(config_data, spec: _MLXQuantizationSpec, model_name):
    existing = _get_existing_mlx_quantization(config_data)
    if not existing or not spec.enabled:
        return "none"
    existing_global = _global_quant_params(existing)
    requested = {
        "bits": spec.bits,
        "group_size": spec.group_size,
        "mode": spec.mode,
    }
    is_full_model_request = spec.quantize_modules is None and not spec.has_callable_predicate
    if existing_global == requested and is_full_model_request:
        return "compatible"
    if (
        is_full_model_request
        and spec.source == "load_in_4bit"
        and existing_global is not None
    ):
        return "compatible"
    if spec.force_requantize:
        warnings.warn(
            f"Unsloth: '{model_name}' is already quantized but force_requantize=True; "
            "attempting requested MLX requantization.",
            stacklevel=2,
        )
        return "force"
    if existing_global is None and isinstance(existing, dict):
        raise ValueError(
            f"Unsloth: '{model_name}' has per-module MLX quantization metadata "
            f"{existing!r}, but requested {requested!r}. Unsloth cannot treat "
            "a partial quantization config as a globally quantized model. Load "
            "without additional quantization, request matching per-module "
            "quantization, or pass force_requantize=True if you intend to "
            "replace the existing quantized modules."
        )
    raise ValueError(
        f"Unsloth: '{model_name}' is already quantized with {existing!r}, "
        f"but requested incompatible MLX quantization {requested!r}. "
        "Load without quantization, request matching quantization, or pass "
        "force_requantize=True to explicitly attempt requantization."
    )


def _path_matches_any(path, patterns):
    if patterns is None:
        return True
    if not patterns:
        return False
    parts = path.split(".")
    return any(
        path == p
        or path.endswith(f".{p}")
        or p in parts
        or fnmatch(path, p)
        for p in patterns
    )


def _text_decoder_paths(model):
    """Where the text decoder sits in ``model``; empty when it is not a module of its own."""
    from .utils import _get_text_model
    text_model = _get_text_model(model)
    if text_model is model or not hasattr(model, "named_modules"):
        return ()
    return tuple(path for path, module in model.named_modules() if module is text_model)


def _beside_text_decoder(path, decoder_paths):
    """Whether ``path`` is a tower, a connector or a head on one: outside the decoder, and no speech generator."""
    return (
        bool(decoder_paths)
        and not _under_any(path, decoder_paths)
        and not any(name in path.split(".") for name in _SPEECH_OUTPUT_MODULES)
    )


def _compose_mlx_quant_predicate(model, spec: _MLXQuantizationSpec, *, is_vlm, user_predicate=None, root=None):
    model_predicate = getattr(model, "quant_predicate", None)
    include_patterns = spec.quantize_modules
    try:
        from mlx_vlm.utils import skip_multimodal_module
    except ImportError:
        skip_multimodal_module = None
    # By path, not identity: a forced requantize replaces the decoder's modules first.
    decoder_paths = _text_decoder_paths(model)

    def predicate(path: str, module):
        path_parts = path.split(".")
        explicitly_included = (
            include_patterns is not None and _path_matches_any(path, include_patterns)
        )

        if is_vlm:
            if skip_multimodal_module is not None and skip_multimodal_module(path):
                return False
            if any(fragment in path_parts for fragment in _MULTIMODAL_SKIP_FRAGMENTS):
                return False
            if _beside_text_decoder(path, decoder_paths):
                return False

        # A weight an ancestor reads directly, as Ergo's router does in FP32, would reach it packed.
        if not _adaptable(model if root is None else root, path):
            return False

        if not explicitly_included and not spec.quantize_embeddings:
            if any(fragment in path_parts for fragment in _DEFAULT_QUANT_SKIP_FRAGMENTS):
                return False
            if type(module).__name__ in {"Embedding", "QuantizedEmbedding"}:
                return False

        if include_patterns is not None and not _path_matches_any(path, include_patterns):
            return False
        if model_predicate is not None:
            model_result = model_predicate(path, module)
            if model_result is False:
                return False
            if isinstance(model_result, dict):
                return model_result
        if user_predicate is not None:
            user_result = user_predicate(path, module)
            if user_result is not True:
                return user_result
        return True

    return predicate


def _dequantize_selected_mlx_modules(model, predicate):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_unflatten

    replacements = []
    for path, module in model.named_modules():
        if not predicate(path, module):
            continue
        if isinstance(module, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            _materialize_weights(module)
        if isinstance(module, nn.QuantizedLinear):
            weight = mx.dequantize(
                module.weight,
                module.scales,
                module.biases,
                group_size=module.group_size,
                bits=module.bits,
                mode=module.mode,
            )
            output_dims, input_dims = weight.shape
            replacement = nn.Linear(input_dims, output_dims, bias="bias" in module)
            replacement.weight = weight
            if "bias" in module:
                replacement.bias = module.bias
            replacements.append((path, replacement))
        elif isinstance(module, nn.QuantizedEmbedding):
            weight = mx.dequantize(
                module.weight,
                module.scales,
                module.biases,
                group_size=module.group_size,
                bits=module.bits,
                mode=module.mode,
            )
            num_embeddings, dims = weight.shape
            replacement = nn.Embedding(num_embeddings, dims)
            replacement.weight = weight
            replacements.append((path, replacement))

    if replacements:
        model.update_modules(tree_unflatten(replacements))
        _eval_in_chunks(model.parameters())
    return len(replacements)


def _nf4_dense_dequantize_weight(weight, group_size=64, use_double_quant=False):
    import mlx.core as mx

    codebook = mx.array(
        [
            -1.0,
            -0.6961928009986877,
            -0.5250730514526367,
            -0.39491748809814453,
            -0.28444138169288635,
            -0.18477343022823334,
            -0.09105003625154495,
            0.0,
            0.07958029955625534,
            0.16093020141124725,
            0.24611230194568634,
            0.33791524171829224,
            0.44070982933044434,
            0.5626170039176941,
            0.7229568362236023,
            1.0,
        ],
        dtype=mx.float32,
    )

    def _bnb_dynamic_codebook():
        data = []
        max_exponent_bits = 7
        total_bits = 8
        non_sign_bits = total_bits - 1
        additional_items = 2 ** (non_sign_bits - max_exponent_bits) - 1
        for i in range(max_exponent_bits):
            fraction_items = int(2 ** (i + non_sign_bits - max_exponent_bits) + 1)
            boundaries = mx.linspace(0.1, 1.0, fraction_items, dtype=mx.float32)
            means = (boundaries[:-1] + boundaries[1:]) / 2.0
            scale = 10 ** (-(max_exponent_bits - 1) + i)
            data.extend((scale * means).tolist())
            data.extend((-scale * means).tolist())
        if additional_items > 0:
            boundaries = mx.linspace(0.1, 1.0, additional_items + 1, dtype=mx.float32)
            means = (boundaries[:-1] + boundaries[1:]) / 2.0
            scale = 10 ** (-(max_exponent_bits - 1) + i)
            data.extend((scale * means).tolist())
            data.extend((-scale * means).tolist())
        data.append(0.0)
        data.append(1.0)
        data.sort()
        return mx.array(data, dtype=mx.float32)

    def _bnb_nested_absmax(absmax):
        dynamic_codebook = _bnb_dynamic_codebook()
        original_size = (
            absmax.numel()
            if callable(getattr(absmax, "numel", None))
            else (absmax.size() if callable(getattr(absmax, "size", None)) else absmax.size)
        )
        offset = mx.mean(absmax)
        shifted = (absmax - offset).reshape((-1,))
        pad = (-original_size) % 256
        if pad:
            shifted = mx.concatenate([shifted, mx.zeros((pad,), dtype=mx.float32)])
        scale_groups = shifted.reshape((-1, 256))
        scale_absmax = mx.max(mx.abs(scale_groups), axis=1, keepdims=True)
        scale_denom = mx.where(scale_absmax > 0, scale_absmax, mx.ones_like(scale_absmax))
        scaled = scale_groups / scale_denom
        scale_indices = mx.argmin(mx.abs(scaled[..., None] - dynamic_codebook), axis=-1)
        nested = (dynamic_codebook[scale_indices] * scale_absmax).reshape((-1,))[:original_size]
        return nested + offset

    original_shape = weight.shape
    original_dtype = weight.dtype
    flat = weight.astype(mx.float32).reshape((-1,))
    original_size = (
        flat.numel()
        if callable(getattr(flat, "numel", None))
        else (flat.size() if callable(getattr(flat, "size", None)) else flat.size)
    )
    pad = (-original_size) % group_size
    if pad:
        flat = mx.concatenate([flat, mx.zeros((pad,), dtype=mx.float32)])
    groups = flat.reshape((-1, group_size))
    absmax = mx.max(mx.abs(groups), axis=1, keepdims=True)
    denom = mx.where(absmax > 0, absmax, mx.ones_like(absmax))
    scaled = groups / denom
    indices = mx.argmin(mx.abs(scaled[..., None] - codebook), axis=-1)
    # Real double-quant checkpoints are dequantized by bitsandbytes on the bnb load path, not here.
    if use_double_quant:
        absmax = _bnb_nested_absmax(absmax.reshape((-1,))).reshape((-1, 1))
    dequantized = (codebook[indices] * absmax).reshape((-1,))[:original_size]
    return dequantized.reshape(original_shape).astype(original_dtype)


# GPTQ/AWQ: mlx-lm (>= 0.30.4, PR #730) loads standard AWQ, contiguous-group GPTQ is repacked as MLX affine, the rest is dequantized to fp16.
_HF_RUNTIME_DEQUANT_METHODS = frozenset({"gptq", "awq"})
# Fail loud; else the generic MLX check misreports them as a bits/group_size mismatch.
_HF_UNSUPPORTED_PACKED_METHODS = frozenset({
    "compressed-tensors", "compressed_tensors", "aqlm",
    "quip", "quip_sharp", "eetq", "hqq", "vptq", "fp_quant",
})
_AWQ_REVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)


def _mlx_reinterpret_uint32(arr):
    # Widen to int64 so top-nibble shifts don't sign-extend.
    import mlx.core as mx

    a = arr.astype(mx.int64)
    return mx.where(a < 0, a + (1 << 32), a)


def _gptq_dequantize_weight(qweight, qzeros, scales, g_idx, bits=4):
    """AutoGPTQ v1 4-bit -> dense [out, in]; g_idx may be an act-order permutation."""
    import mlx.core as mx

    qw = _mlx_reinterpret_uint32(qweight)               # [in//8, out]
    qz = _mlx_reinterpret_uint32(qzeros)                # [groups, out//8]
    scales = scales.astype(mx.float32)                  # [groups, out]
    shifts = mx.arange(0, 32, bits).astype(mx.int64)    # [8]
    w = (mx.right_shift(qw[:, None, :], shifts[None, :, None]) & 0xF)
    w = w.reshape(-1, qw.shape[1]).astype(mx.float32)   # [in, out]
    z = (mx.right_shift(qz[:, :, None], shifts[None, None, :]) & 0xF)
    # Mask AFTER the +1: stored 15 encodes zero-point 0 (AutoGPTQ: (zeros + 1) & 0xF).
    z = ((z.reshape(qz.shape[0], -1) + 1) & 0xF).astype(mx.float32)   # [groups, out]
    g = g_idx.astype(mx.int32)                          # [in]
    eff = (w - z[g]) * scales[g]                        # [in, out]
    return mx.transpose(eff)                            # [out, in]


def _awq_dequantize_weight(qweight, qzeros, scales, group_size, bits=4):
    """AutoAWQ GEMM 4-bit -> dense [out, in] (the AWQ smoothed weight)."""
    import mlx.core as mx

    qw = _mlx_reinterpret_uint32(qweight)               # [in, out//8]
    qz = _mlx_reinterpret_uint32(qzeros)                # [groups, out//8]
    scales = scales.astype(mx.float32)                  # [groups, out]
    shifts = mx.arange(0, 32, bits).astype(mx.int64)
    pack = 32 // bits                                   # 8
    reorder = mx.array(
        [b * pack + o for b in range(scales.shape[1] // pack) for o in _AWQ_REVERSE_ORDER]
    )

    def _unpack(x):
        y = (mx.right_shift(x[:, :, None], shifts[None, None, :]) & 0xF).reshape(x.shape[0], -1)
        return y[:, reorder]

    w = _unpack(qw).astype(mx.float32)                  # [in, out]
    z = _unpack(qz).astype(mx.float32)                  # [groups, out]
    if group_size and group_size > 0:
        g = (mx.arange(w.shape[0]) // group_size).astype(mx.int32)   # [in]
    else:
        # Full-group (group_size <= 0): arange // -1 would give negative indices.
        g = mx.zeros((w.shape[0],), dtype=mx.int32)     # [in]
    eff = (w - z[g]) * scales[g]                        # [in, out]
    return mx.transpose(eff)                            # [out, in]


def _detect_hf_prequant_method(config_data):
    """Return (method, quant_config_dict) for a GPTQ/AWQ repo, else (None, None)."""
    if not isinstance(config_data, dict):
        return None, None
    quant_config = config_data.get("quantization_config", None)
    if not isinstance(quant_config, dict):
        return None, None
    method = str(quant_config.get("quant_method", "")).lower()
    if method in _HF_RUNTIME_DEQUANT_METHODS:
        return method, quant_config
    return None, None


# Only the GEMM layout (blank version = default) matches mlx-lm's and our AWQ unpacking.
_AWQ_NATIVE_GEMM_VERSIONS = frozenset({"", "gemm"})


def _awq_quant_config_is_gemm(quant_config):
    """Non-GEMM AWQ variants would silently decode to wrong weights."""
    if not isinstance(quant_config, dict):
        return True
    version = str(quant_config.get("version", "") or "").strip().lower()
    return version in _AWQ_NATIVE_GEMM_VERSIONS


def _awq_group_size_is_full(quant_config):
    """q_group_size <= 0 (per-column); mlx-lm passes it to nn.quantize, which rejects it."""
    if not isinstance(quant_config, dict):
        return False
    raw = quant_config.get("group_size", quant_config.get("q_group_size"))
    if raw is None:
        return False
    try:
        return int(raw) <= 0
    except (TypeError, ValueError):
        return False


def _mlx_lm_would_reject_prequant(method, quant_config):
    """GPTQ always (mlx-lm decodes it with the AWQ layout and raises on g_idx), and full-group AWQ."""
    return method == "gptq" or (method == "awq" and _awq_group_size_is_full(quant_config))


def _packed_experts_need_dense(local_path, config_data, method):
    """mlx-lm stacks an expert list before it unpacks AWQ, and for some models (Qwen3 MoE) only the experts' `.weight`."""
    from .hub_names import source_shapes

    # vlm: all file names, as GPTQ files can be called gptq_model-*.safetensors.
    if not any(re.search(r"\.experts\.\d+\..*\.qweight$", name) for name in source_shapes(local_path, vlm=True)):
        return False
    if method == "awq":
        return True
    try:
        from mlx_lm.utils import _get_classes
        # `for k in ["weight", "scales", "biases"]`: other uses of "scales" are not about experts.
        return not re.search(r"""["']weight["'],[^\])]*["']scales["']""", inspect.getsource(_get_classes(config_data)[0].sanitize))
    except Exception:
        return True


def _adapter_base_prefers_native_prequant(
    adapter_cfg,
    *,
    adapter_requires_runtime_quant,
    adapter_mlx_quant_config,
    adapter_base_is_bnb,
):
    """Native AWQ and repacked GPTQ bases must reload 4-bit; load_in_4bit=False would dequantize and fail base validation."""
    if adapter_requires_runtime_quant:
        return False
    if adapter_mlx_quant_config is not None:
        return False
    if adapter_base_is_bnb:
        return False
    base_quant_cfg = adapter_cfg.get("base_quantization_config")
    if not isinstance(base_quant_cfg, dict):
        return False
    return str(base_quant_cfg.get("quant_method", "")).lower() in _HF_RUNTIME_DEQUANT_METHODS


_DEQUANT_DROP_SIDECARS = ("quantize_config.json", "quant_config.json")


def _is_dropped_dequant_sidecar(filename):
    """Weights (packed or alternate exports) and GPTQ/AWQ sidecars, which would make the dense copy look packed."""
    from .utils import _MODEL_WEIGHT_SUFFIXES

    if filename.endswith(_MODEL_WEIGHT_SUFFIXES) or filename.endswith(".safetensors.index.json"):
        return True
    return filename in _DEQUANT_DROP_SIDECARS


_MLX_AFFINE_GROUP_SIZES = (32, 64, 128)
_DEQUANT_SHARD_BYTES = 2 << 30


def _gptq_to_mlx_affine(qweight, qzeros, scales):
    """Lossless, w = s*(q - z): qweight [in//8, out] packs rows low nibble first; MLX's [out, in//8] is its transpose."""
    import mlx.core as mx

    shifts = mx.arange(0, 32, 4).astype(mx.int64)
    qz = _mlx_reinterpret_uint32(qzeros)
    z = ((mx.right_shift(qz[:, :, None], shifts[None, None, :]) & 0xF).reshape(qz.shape[0], -1) + 1) & 0xF
    weight = mx.contiguous(_mlx_reinterpret_uint32(qweight).astype(mx.uint32).T)
    biases = -(z.astype(mx.float32) * scales.astype(mx.float32))
    return weight, mx.contiguous(scales.T), mx.contiguous(biases.T.astype(scales.dtype))


def _materialize_dequantized_hf_checkpoint(local_path, config_data, method, quant_config, mlx_affine=False):
    """mlx_affine avoids double rounding for 4-bit GPTQ; act-order or unsupported group sizes fall back to fp16."""
    import glob
    import shutil
    import mlx.core as mx

    bits = int(quant_config.get("bits", 4) or 4)
    # Keep group_size <= 0 (full-group); defaulting it to 128 gathers wrong scale rows.
    if method == "awq":
        raw_group_size = quant_config.get("q_group_size", quant_config.get("group_size"))
    else:
        raw_group_size = quant_config.get("group_size")
    group_size = int(raw_group_size) if raw_group_size is not None else 128
    if bits != 4:
        raise NotImplementedError(
            f"Unsloth: {method.upper()} runtime dequant on MLX currently supports "
            f"4-bit checkpoints only (got bits={bits})."
        )
    if method == "gptq":
        # gptq_v2 stores raw zero-points (no -1 offset); v1 decoding would be off by one.
        _ckpt_fmts = {
            str(quant_config.get(_key, "") or "").lower()
            for _key in ("checkpoint_format", "format")
        }
        if _ckpt_fmts & {"gptq_v2", "gptqv2"}:
            raise NotImplementedError(
                "Unsloth: GPTQ v2 checkpoints (checkpoint_format='gptq_v2') use a "
                "different zero-point convention than AutoGPTQ v1 and are not yet "
                "supported for MLX runtime dequant. Convert to the v1 GPTQ format, "
                "or use a v1 GPTQ / AWQ checkpoint."
            )
        # Marlin / BitBLAS / IPEX / QQQ repack qweight differently; only the AutoGPTQ v1 layout decodes here.
        _other_fmts = _ckpt_fmts - {"", "gptq"}
        if _other_fmts or quant_config.get("is_marlin_format"):
            raise NotImplementedError(
                f"Unsloth: GPTQ checkpoint format {sorted(_other_fmts) or ['marlin']} is "
                "not supported on MLX; only the standard AutoGPTQ (v1) packing can be "
                "loaded. Use a checkpoint saved with format='gptq'."
            )
        # GPTQModel `dynamic` overrides re-pack matched modules at their own bits / group size.
        _dynamic = quant_config.get("dynamic")
        if isinstance(_dynamic, dict) and any(
            isinstance(_override, dict)
            and (
                int(_override.get("bits", bits)) != bits
                or _override.get("group_size", raw_group_size) != raw_group_size
            )
            for _override in _dynamic.values()
        ):
            raise NotImplementedError(
                "Unsloth: GPTQ checkpoints whose `dynamic` config gives some modules "
                "different bits or group sizes are not supported on MLX."
            )

    shard_paths = sorted(glob.glob(os.path.join(local_path, "*.safetensors")))
    if not shard_paths:
        raise FileNotFoundError(
            f"Unsloth: no .safetensors weights found in '{local_path}' for "
            f"{method.upper()} dequantization."
        )
    weights = {}
    for shard in shard_paths:
        weights.update(mx.load(shard))

    quant_modules = sorted(
        {k[: -len(".qweight")] for k in weights if k.endswith(".qweight")}
    )
    if not quant_modules:
        raise ValueError(
            f"Unsloth: '{local_path}' is declared {method.upper()} but no packed "
            "'.qweight' tensors were found."
        )

    in_rows = 32 // bits
    affine = (
        mlx_affine
        and method == "gptq"
        and group_size in _MLX_AFFINE_GROUP_SIZES
        and all(
            name + ".g_idx" not in weights
            or bool(mx.array_equal(
                weights[name + ".g_idx"].astype(mx.int32),
                mx.arange(weights[name + ".qweight"].shape[0] * in_rows) // group_size,
            ))
            for name in quant_modules
        )
    )

    def _convert(name):
        qweight = weights[name + ".qweight"]
        qzeros = weights[name + ".qzeros"]
        scales = weights[name + ".scales"]
        if affine:
            weight, scales, biases = _gptq_to_mlx_affine(qweight, qzeros, scales)
            return {name + ".weight": weight, name + ".scales": scales, name + ".biases": biases}
        if method == "gptq":
            g_idx = weights.get(name + ".g_idx")
            if g_idx is None:
                in_features = int(qweight.shape[0]) * in_rows
                if group_size and group_size > 0:
                    g_idx = mx.arange(in_features) // group_size
                else:
                    g_idx = mx.zeros((in_features,), dtype=mx.int32)
            dense = _gptq_dequantize_weight(qweight, qzeros, scales, g_idx, bits=bits)
        else:
            dense = _awq_dequantize_weight(qweight, qzeros, scales, group_size, bits=bits)
        return {name + ".weight": dense.astype(mx.float16)}

    packed = {name + suffix for name in quant_modules
              for suffix in (".qweight", ".qzeros", ".scales", ".g_idx")}
    quant_set = set(quant_modules)
    temp_dir = tempfile.mkdtemp(prefix="unsloth_mlx_dequant_")
    # BaseException: also clean up a multi-GB save interrupted by Ctrl-C.
    try:
        # Bounded shards: peak memory is one shard of dense weights, not the model.
        shard, shard_bytes, weight_map, n_shards = {}, 0, {}, 0

        def _flush():
            nonlocal shard, shard_bytes, n_shards
            if not shard:
                return
            n_shards += 1
            filename = f"model-{n_shards:05d}.safetensors"
            mx.eval(list(shard.values()))
            mx.save_safetensors(os.path.join(temp_dir, filename), shard)
            weight_map.update({key: filename for key in shard})
            shard, shard_bytes = {}, 0

        items = [(name, None) for name in quant_modules] + [
            (None, key) for key in weights if key not in packed
        ]
        for name, key in items:
            if name is not None:
                tensors = _convert(name)
            else:
                tensor = weights[key]
                # Drop GPTQ QuantLinear's all-zero placeholder bias on packed modules only.
                if (
                    key.endswith(".bias")
                    and key[: -len(".bias")] in quant_set
                    and bool(mx.all(tensor == 0).item())
                ):
                    continue
                tensors = {key: tensor}
            for k, v in tensors.items():
                shard[k] = v
                shard_bytes += v.nbytes
            if shard_bytes >= _DEQUANT_SHARD_BYTES:
                _flush()
        _flush()
        with open(os.path.join(temp_dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=2)

        for filename in os.listdir(local_path):
            src = os.path.join(local_path, filename)
            if os.path.isdir(src):
                # Nested assets (chat_templates/, remote-code packages) by link, never copied weights.
                if not filename.startswith("."):
                    os.symlink(os.path.realpath(src), os.path.join(temp_dir, filename))
                continue
            if not os.path.isfile(src):
                continue
            if _is_dropped_dequant_sidecar(filename):
                continue
            shutil.copy(src, os.path.join(temp_dir, filename))

        new_config_data = dict(config_data)
        new_config_data.pop("quantization_config", None)
        new_config_data.pop("quantization", None)
        if affine:
            new_config_data["quantization"] = {"group_size": group_size, "bits": bits, "mode": "affine"}
        with open(os.path.join(temp_dir, "config.json"), "w") as f:
            json.dump(new_config_data, f, indent=2)
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return temp_dir, new_config_data


def _apply_dense_nf4_quantization(model, config, spec: _MLXQuantizationSpec, predicate):
    import mlx.core as mx

    quantized = {}
    for path, module in model.named_modules():
        if not predicate(path, module):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or len(getattr(weight, "shape", ())) != 2:
            continue
        _materialize_weights(module)
        module.weight = _nf4_dense_dequantize_weight(weight, spec.group_size or 64)
        quantized[path] = {
            "bits": 4,
            "group_size": spec.group_size or 64,
            "mode": "nf4_dense",
            "storage": "dense_dequantized",
        }
        mx.eval(module.weight)

    updated_config = dict(config or {}) if isinstance(config, dict) else {}
    updated_config["quantization"] = quantized
    updated_config["quantization_config"] = quantized
    model._config = updated_config
    model._unsloth_quantization_config = quantized
    model._unsloth_quantization_policy = {
        **spec.to_metadata(),
        "storage": "dense_dequantized",
        "warning": (
            "nf4_dense is a diagnostic CUDA bitsandbytes NF4 parity mode. "
            "Weights are stored densely after quantize/dequantize and this "
            "does not reduce memory like QLoRA."
        ),
    }
    model._unsloth_quantized_source = "runtime_dense_nf4"
    return model, updated_config


# bnb registers torch custom ops at import, which raises if repeated in one process, so cache the real modules.
_REAL_BITSANDBYTES_MODULES = {}
# Concurrent callers would race on the lifted stub and sys.modules, and two dequants risk OOM.
_BNB_IMPORT_LOCK = threading.Lock()


def _bnb_module_names():
    return [
        name for name in sys.modules
        if name == "bitsandbytes" or name.startswith("bitsandbytes.")
    ]


def _bitsandbytes_is_stubbed():
    return getattr(sys.modules.get("bitsandbytes"), "IS_UNSLOTH_STUB", False)


@contextmanager
def _lifted_bitsandbytes_stub():
    """No-op without a stub: evicting the real wheel would make the next import re-register torch ops and raise."""
    global _REAL_BITSANDBYTES_MODULES
    if not _bitsandbytes_is_stubbed():
        yield
        return
    stub_modules = {name: sys.modules[name] for name in _bnb_module_names()}
    # Restoring a whole sys.meta_path snapshot would drop finders other threads installed meanwhile.
    lifted_finders = [
        (index, finder) for index, finder in enumerate(sys.meta_path)
        if type(finder).__name__ == "_BnbFinder"
    ]
    for _, finder in lifted_finders:
        sys.meta_path.remove(finder)
    for name in _bnb_module_names():
        del sys.modules[name]
    # Reuse the already-initialized real bnb if imported earlier; only a cold process re-imports and re-registers torch ops.
    sys.modules.update(_REAL_BITSANDBYTES_MODULES)
    try:
        yield
    finally:
        _REAL_BITSANDBYTES_MODULES = {
            name: sys.modules[name] for name in _bnb_module_names()
        }
        for name in _bnb_module_names():
            del sys.modules[name]
        sys.modules.update(stub_modules)
        for index, finder in lifted_finders:
            sys.meta_path.insert(min(index, len(sys.meta_path)), finder)


# Kept between loads, so transformers meets the same layer classes again.
_OWN_BITSANDBYTES_MODULES = {}


def _forget_bitsandbytes_availability():
    """transformers, PEFT and accelerate cache whether the package is there."""
    for name in ("transformers.utils.import_utils", "peft.import_utils", "accelerate.utils.imports"):
        for attr, value in list(vars(sys.modules.get(name, object)).items()):
            if ("bnb" in attr or "bitsandbytes" in attr) and hasattr(value, "cache_clear"):
                value.cache_clear()


def _bnb_integration_namespaces(integration):
    replace = getattr(integration, "_replace_with_bnb_linear", None)
    return [vars(integration), getattr(replace, "__globals__", {})]


@contextmanager
def _package_or_own_bitsandbytes(load_in_8bit=False):
    """The package, or inside this block Unsloth's stand-in where it is missing (UNSLOTH_BNB_SHIM=0 turns that off)."""
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        try:
            from unsloth import bnb_shim
            refused = bnb_shim._mode() == "off" or (load_in_8bit and not bnb_shim.int8_layers_enabled())
            finder = None if refused else bnb_shim._ShimFinder()
        except Exception:  # an older unsloth beside this zoo
            finder = None
        if finder is None:
            raise
    else:
        yield
        return
    import torch
    from transformers.pytorch_utils import Conv1D
    from transformers.utils import import_utils

    flag = getattr(import_utils, "_bitsandbytes_available", None)  # transformers 4.x
    cache = os.environ.get("UNSLOTH_BNB_SHIM_CPU_CACHE")
    sys.modules.update(_OWN_BITSANDBYTES_MODULES)
    sys.meta_path.append(finder)
    # transformers 5 decodes each weight twice, for which the stand-in would keep a second copy of the model.
    os.environ["UNSLOTH_BNB_SHIM_CPU_CACHE"] = "0"
    try:
        if flag is not None:
            import_utils._bitsandbytes_available = True
        _forget_bitsandbytes_availability()
        import bitsandbytes
        import transformers.integrations.bitsandbytes as integration
        # Earlier imports skipped these names; on transformers 4 so did patching_utils' copy of the function.
        for namespace in _bnb_integration_namespaces(integration):
            for name, value in dict(bnb=bitsandbytes, torch=torch, nn=torch.nn, Conv1D=Conv1D).items():
                namespace.setdefault(name, value)
        yield
    finally:
        if cache is None:
            os.environ.pop("UNSLOTH_BNB_SHIM_CPU_CACHE", None)
        else:
            os.environ["UNSLOTH_BNB_SHIM_CPU_CACHE"] = cache
        sys.meta_path.remove(finder)
        for name in _bnb_module_names():
            _OWN_BITSANDBYTES_MODULES[name] = sys.modules.pop(name)
        integration = sys.modules.get("transformers.integrations.bitsandbytes")
        if integration is not None:
            for namespace in _bnb_integration_namespaces(integration):
                namespace.pop("bnb", None)
        if flag is not None:
            import_utils._bitsandbytes_available = flag
        _forget_bitsandbytes_availability()


@contextmanager
def _one_weight_at_a_time_on_old_mps(device):
    """transformers 5 copies weights from four threads; on MPS with torch 2.14 that crashes or hangs, with 2.16 not."""
    import torch
    from packaging.version import Version

    if device != "mps" or Version(torch.__version__).release >= (2, 16):
        yield
        return
    before = os.environ.get("HF_DEACTIVATE_ASYNC_LOAD")
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("HF_DEACTIVATE_ASYNC_LOAD", None)
        else:
            os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = before


def _unpack_bnb_experts(source, folder, device):
    """Write a bitsandbytes checkpoint as per-expert 16-bit tensors under their own names; False for other kinds. transformers 5 stacks experts before unpacking and fails."""
    import bitsandbytes as bnb
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    files = {path.name: safe_open(path, "pt") for path in sorted(Path(source).glob("model*.safetensors"))}
    owner = {name: file for file in files.values() for name in file.keys()}
    if not any(re.search(r"\.experts\.\d+\.", name) for name in owner):
        return False
    config = json.loads((Path(source) / "config.json").read_text(encoding="utf-8"))
    if "auto_map" in config:
        return False
    states = {}
    for name in owner:
        weight, found, key = name.partition(".weight.")
        if found:
            states.setdefault(f"{weight}.weight", {})[key] = name
    weight_map = {}
    for path, file in files.items():
        tensors = {}
        for name in file.keys():
            if ".weight." in name or name.endswith((".SCB", ".weight_format")):
                continue
            tensor = file.get_tensor(name)
            if name in states:
                # A weight's state can sit in another shard.
                state = {key: owner[part].get_tensor(part) for key, part in states[name].items()}
                state = bnb.functional.QuantState.from_dict(state, device=torch.device(device))
                tensor = bnb.functional.dequantize_4bit(tensor.to(device), state).cpu()
            elif (scale := name.removesuffix("weight") + "SCB") in owner:
                tensor = tensor.float() * owner[scale].get_tensor(scale).float().reshape(-1, 1) / 127
            # transformers keeps the router's correction bias in 32 bit.
            if tensor.is_floating_point() and not name.endswith("e_score_correction_bias"):
                tensor = tensor.to(torch.float16)
            tensors[name] = tensor.contiguous()
            weight_map[name] = path
        save_file(tensors, os.path.join(folder, path), metadata={"format": "pt"})
    if len(files) > 1:
        index = {"metadata": {}, "weight_map": weight_map}
        (Path(folder) / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    config = {k: v for k, v in config.items() if k not in ("quantization_config", "dtype")}
    (Path(folder) / "config.json").write_text(json.dumps({**config, "torch_dtype": "float16"}), encoding="utf-8")
    if (generation := Path(source) / "generation_config.json").exists():
        shutil.copy(generation, folder)
    return True


def _dequantize_bnb_to_tempdir(source, *, token, trust_remote_code, load_in_8bit=False):
    """Raises if bitsandbytes or its dequant is unavailable, so the caller can fall back."""
    with _BNB_IMPORT_LOCK, _lifted_bitsandbytes_stub(), _package_or_own_bitsandbytes(load_in_8bit):
        import torch
        from transformers import AutoModelForCausalLM, __version__ as transformers_version

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        tmpdir = tempfile.mkdtemp(prefix="unsloth_bnb_dequant_")
        try:
            # transformers 4 unpacks 8-bit experts itself.
            if not (load_in_8bit and transformers_version.startswith("4.")) and _unpack_bnb_experts(source, tmpdir, device):
                _load_mlx_tokenizer(
                    source, token=token, trust_remote_code=trust_remote_code,
                ).save_pretrained(tmpdir)
                return tmpdir
        except BaseException:
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise
        os.rmdir(tmpdir)

        # Pass torch_dtype, not dtype: transformers 4.x raises TypeError on dtype.
        with _one_weight_at_a_time_on_old_mps(device):
            model = AutoModelForCausalLM.from_pretrained(
                source,
                torch_dtype=torch.float16,
                device_map={"": device},
                token=token,
                trust_remote_code=trust_remote_code,
            )
        model = model.dequantize()
        # _pre_quantization_dtype is a torch.dtype, which is not JSON-serializable and breaks save_pretrained.
        def _strip_quant_meta(cfg):
            if cfg is None:
                return
            for _attr in ("quantization_config", "_pre_quantization_dtype"):
                if hasattr(cfg, _attr):
                    try:
                        delattr(cfg, _attr)
                    except Exception:
                        pass
            for _sub in (
                "vision_config", "text_config", "audio_config",
                "speech_config", "image_config", "encoder_config",
                "decoder_config",
            ):
                _strip_quant_meta(getattr(cfg, _sub, None))
        _strip_quant_meta(model.config)
        tmpdir = tempfile.mkdtemp(prefix="unsloth_bnb_dequant_")
        try:
            try:
                model.save_pretrained(tmpdir, safe_serialization=True)
            except Exception:
                # transformers 5 can raise reverting leftover quantized-weight conversions. Only then: without them it writes MoE names mlx-lm cannot read.
                model._weight_conversions = []
                model.save_pretrained(tmpdir, safe_serialization=True)
            # Needed by the downstream mlx-lm load.
            _load_mlx_tokenizer(
                source, token=token, trust_remote_code=trust_remote_code,
            ).save_pretrained(tmpdir)
        except BaseException:
            # Don't leak the multi-GB fp16 scratch copy; BaseException catches Ctrl-C during the long safetensors write, the likeliest abort.
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise
        # Release the fp16 model and bnb's MPS allocator cache so the caller's MLX re-quantization isn't starved of memory.
        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        return tmpdir


def _apply_mlx_quantization(model, config, spec: _MLXQuantizationSpec, *, is_vlm, user_predicate=None):
    if not spec.enabled:
        model._unsloth_quantization_config = None
        model._unsloth_quantization_policy = spec.to_metadata()
        model._unsloth_quantized_source = "none"
        return model, config

    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.utils import quantize_model

    predicate = _compose_mlx_quant_predicate(
        model, spec, is_vlm=is_vlm, user_predicate=user_predicate,
    )
    if spec.force_requantize:
        existing_quantization = _get_existing_mlx_quantization(config)
        is_selective = is_vlm or spec.quantize_modules is not None or user_predicate is not None
        if is_selective and _global_quant_params(existing_quantization):
            raise ValueError(
                "Unsloth: selective force_requantize=True on a globally quantized "
                "MLX model is unsupported because MLX config metadata cannot "
                "safely express dequantized exceptions. Load a non-quantized base "
                "model first, or force-requantize the full model."
            )
        n_dequantized = _dequantize_selected_mlx_modules(model, predicate)
        if n_dequantized == 0 and _get_existing_mlx_quantization(config):
            raise ValueError(
                "Unsloth: force_requantize=True was requested for an already "
                "quantized model, but no selected MLX quantized modules could "
                "be dequantized for requantization."
            )
        if not is_vlm and spec.quantize_modules is None and user_predicate is None:
            config = dict(config or {})
            config.pop("quantization", None)
            config.pop("quantization_config", None)
    if is_vlm or spec.quantize_modules is not None or user_predicate is not None:
        config = dict(config or {})
        config.setdefault("quantization", {})
    if spec.mode == "nf4_dense":
        return _apply_dense_nf4_quantization(model, config, spec, predicate)
    sources = dict(tree_flatten(model.leaf_modules(), is_leaf=lambda node: isinstance(node, nn.Module)))
    model, updated_config = quantize_model(
        model,
        config,
        group_size=spec.group_size,
        bits=spec.bits,
        mode=spec.mode or "affine",
        quant_predicate=predicate,
    )
    _evaluate_quantized_modules(model, sources)
    model._config = updated_config
    model._unsloth_quantization_config = updated_config.get(
        "quantization_config", updated_config.get("quantization")
    )
    model._unsloth_quantization_policy = spec.to_metadata()
    model._unsloth_quantized_source = "runtime"
    return model, updated_config


def _mlx_distributed_rank_size(group=None):
    """Return ``(rank, world_size)`` for an optional MLX distributed group."""
    if group is None:
        return 0, 1
    rank = int(group.rank())
    world_size = int(group.size())
    if world_size < 1:
        raise ValueError(f"Invalid MLX distributed world_size={world_size}.")
    if rank < 0 or rank >= world_size:
        raise ValueError(
            f"Invalid MLX distributed rank={rank} for world_size={world_size}."
        )
    return rank, world_size


def _mlx_distributed_group_size(group):
    return _mlx_distributed_rank_size(group)[1]


def _mlx_group_is_distributed(group) -> bool:
    size = _mlx_distributed_group_size(group)
    return group is not None and size != 1


def _mlx_active_distributed_groups(pipeline_group=None, tensor_group=None):
    active_pipeline = pipeline_group if _mlx_group_is_distributed(pipeline_group) else None
    active_tensor = tensor_group if _mlx_group_is_distributed(tensor_group) else None
    if active_pipeline is not None and active_tensor is not None:
        raise ValueError(
            "Unsloth: MLX distributed loading accepts only one parallel mode. "
            "Pass either pipeline_group or tensor_group, not both."
        )
    return active_pipeline, active_tensor


def _mlx_distributed_requested(pipeline_group=None, tensor_group=None) -> bool:
    return any(
        _mlx_group_is_distributed(group)
        for group in (pipeline_group, tensor_group)
    )


def _mlx_distributed_sharding_mode(
    model,
    *,
    pipeline_group=None,
    tensor_group=None,
    model_name="model",
):
    pipeline_group, tensor_group = _mlx_active_distributed_groups(
        pipeline_group,
        tensor_group,
    )
    if pipeline_group is None and tensor_group is None:
        return None

    has_pipelining = hasattr(getattr(model, "model", None), "pipeline")
    has_tensor_parallel = hasattr(model, "shard")

    if tensor_group is not None:
        if has_tensor_parallel:
            return "tensor"
        else:
            raise ValueError(
                f"Unsloth: '{model_name}' does not support MLX tensor "
                "parallelism. The model must expose shard(group)."
            )
    else:
        if has_pipelining:
            return "pipeline"
        else:
            raise ValueError(
                f"Unsloth: '{model_name}' does not support MLX pipeline "
                "parallelism. The model must expose model.pipeline(group)."
            )


def _apply_mlx_distributed_sharding(
    model,
    *,
    pipeline_group=None,
    tensor_group=None,
    model_name="model",
):
    mode = _mlx_distributed_sharding_mode(
        model,
        pipeline_group=pipeline_group,
        tensor_group=tensor_group,
        model_name=model_name,
    )
    if mode is None:
        return None

    if mode == "tensor":
        model.shard(tensor_group)
    else:
        model.model.pipeline(pipeline_group)
    model._unsloth_mlx_distributed_parallel_mode = mode
    return mode


def _structured_multimodal_counts(content):
    """Count explicit image, audio, and video items in structured content."""
    if isinstance(content, list):
        counts = [_structured_multimodal_counts(item) for item in content]
        return tuple(sum(values) for values in zip(*counts)) if counts else (0, 0, 0)

    if not isinstance(content, dict):
        return (0, 0, 0)

    item_type = str(content.get("type", "")).lower()
    if item_type in ("image", "image_url", "input_image"):
        return (1, 0, 0)
    if item_type in ("audio", "input_audio"):
        return (0, 1, 0)
    if item_type in ("video", "input_video", "video_url"):
        return (0, 0, 1)
    nested = content.get("content", None)
    if nested is not None and nested is not content:
        return _structured_multimodal_counts(nested)
    return (0, 0, 0)


def _content_has_structured_multimodal_markers(content):
    """Return True when content already contains explicit image/audio/video items."""
    return any(_structured_multimodal_counts(content))


def _normalize_prompt_messages(prompt_utils_module, prompt):
    """Normalize prompt-like items into a message list without discarding content."""
    messages = []
    for item in prompt:
        if isinstance(item, str):
            messages.append({"role": "user", "content": item})
            continue

        role_content = prompt_utils_module._get_role_content(item)
        if role_content is not None:
            role, content = role_content
            message = dict(item) if isinstance(item, dict) else {}
            normalize_tool_calls = getattr(
                prompt_utils_module, "_normalize_tool_call_arguments", None
            )
            if isinstance(item, dict) and callable(normalize_tool_calls):
                message = normalize_tool_calls(message)
            message.update(role=role, content=content)
            messages.append(message)
            continue

        messages.append({"role": "user", "content": str(item)})
    return messages


def _messages_have_structured_multimodal_content(messages):
    """Return True when any normalized message already carries media markers."""
    return any(
        _content_has_structured_multimodal_markers(message.get("content", ""))
        for message in messages
    )


def _content_matches_count_renderer_shape(content):
    """Return whether mlx-vlm's flat content extractor preserves this content."""
    if isinstance(content, str):
        return True
    if not isinstance(content, list):
        return False
    return all(
        isinstance(item, dict)
        and str(item.get("type", "")) in _COUNT_RENDERER_ITEM_TYPES
        and not isinstance(item.get("content"), (list, dict))
        for item in content
    )


def _prompt_has_tool_metadata(prompt):
    """Return whether mlx-vlm bypasses count rendering for a tool message."""
    items = prompt if isinstance(prompt, list) else [prompt]
    return any(
        isinstance(item, dict)
        and ("tool_calls" in item or "tool_call_id" in item or item.get("role") == "tool")
        for item in items
    )


def _structured_media_matches_count_renderer(messages, num_images, num_audios):
    """Return whether upstream count-based rendering preserves media ownership."""
    last_target_idx = -1
    media_indices = set()
    totals = [0, 0, 0]
    for i, message in enumerate(messages):
        role = str(message.get("role", "user"))
        if role not in _NON_USER_ROLES:
            last_target_idx = i
        content = message.get("content", "")
        if not _content_matches_count_renderer_shape(content):
            return False
        counts = _structured_multimodal_counts(content)
        if any(counts):
            media_indices.add(i)
            totals = [total + count for total, count in zip(totals, counts)]

    return (
        last_target_idx >= 0
        and str(messages[last_target_idx].get("role", "user")) == "user"
        and media_indices == {last_target_idx}
        and any(totals)
        and totals == [num_images, num_audios, 0]
    )


def _first_media_user_message_index(messages):
    """Return the first user-like turn that should own conversation-level media."""
    for i, message in enumerate(messages):
        role = str(message.get("role", "user")).lower()
        if role not in _NON_USER_ROLES:
            return i
    return -1


def _qwen3_omni_media_counts(content):
    """Count top-level media items rendered by Qwen3 Omni's native template."""
    counts = [0, 0, 0]
    for item in content if isinstance(content, list) else ():
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type", "")).lower()
        if kind == "image" or "image" in item or "image_url" in item:
            index = 0
        elif kind == "audio" or "audio" in item or "audio_url" in item:
            index = 1
        # Must agree with `_structured_multimodal_counts`.
        elif kind in ("video", "video_url") or "video" in item or "video_url" in item:
            index = 2
        else:
            index = None
        if index is not None:
            counts[index] += 1
    return tuple(counts)


def _normalize_qwen3_omni_counted_message(message, num_images, num_audios, kwargs):
    """Put Qwen's counted media before text without losing formatter metadata."""
    if not isinstance(message, dict):
        return message
    # A tool call or empty assistant stub carries no content; subscripting raised KeyError where every neighbouring guard returns the message.
    content = message.get("content")
    if content is None:
        return message
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    elif not isinstance(content, list):
        return message
    groups = [[], [], [], []]
    for item in content:
        counts = _qwen3_omni_media_counts([item])
        group = 0 if counts[2] else 1 if counts[0] else 2 if counts[1] else 3
        groups[group].append(item)
    counts = _qwen3_omni_media_counts(content)
    if str(message.get("role", "user")).lower() not in _NON_USER_ROLES:
        if not kwargs.get("skip_image_token"):
            groups[1] += [{"type": "image"}] * max(0, num_images - counts[0])
        if not kwargs.get("skip_audio_token"):
            groups[2] += [{"type": "audio"}] * max(0, num_audios - counts[1])
    return {**message, "content": sum(groups, [])}


def _anchor_conversation_media_to_first_user_turn(
    prompt_utils_module,
    model_type,
    messages,
    *,
    num_images,
    num_audios,
    kwargs,
):
    """Keep media on the first user turn; mlx-vlm uses the last, breaking prompt-cache reuse for e.g. Qwen3.5."""
    target_idx = _first_media_user_message_index(messages)
    if target_idx < 0:
        return messages
    role_text = getattr(prompt_utils_module, "_dots_ocr_role_text", None)

    anchored = []
    for i, message in enumerate(messages):
        role = str(message.get("role", "user"))
        content = message.get("content", "")
        if role_text is None or role_text(model_type, role, content) is None:
            content = prompt_utils_module.extract_text_from_content(content)
        is_target = i == target_idx and role.lower() not in _NON_USER_ROLES
        message_kwargs = dict(kwargs)
        skip_image_token = bool(message_kwargs.pop("skip_image_token", False)) or not is_target
        skip_audio_token = bool(message_kwargs.pop("skip_audio_token", False)) or not is_target
        message_kwargs.pop("role", None)
        if not is_target:
            message_kwargs.pop("video", None)
        rendered = prompt_utils_module.get_message_json(
            model_type,
            content,
            role,
            skip_image_token=skip_image_token,
            skip_audio_token=skip_audio_token,
            num_images=num_images,
            num_audios=num_audios,
            **message_kwargs,
        )
        if model_type == "qwen3_omni_moe":
            options = {
                **message_kwargs,
                "skip_image_token": skip_image_token,
                "skip_audio_token": skip_audio_token,
            }
            rendered = _normalize_qwen3_omni_counted_message(
                rendered,
                num_images if is_target else 0,
                num_audios if is_target else 0,
                options,
            )
        if isinstance(message, dict):
            if isinstance(rendered, dict):
                rendered = {**message, **rendered}
            elif set(message).difference(("role", "content")):
                rendered = {**message, "role": role, "content": rendered}
        anchored.append(rendered)
    return anchored


def _get_vlm_image_token(processor):
    """Best-effort image token string for manual prompt fallbacks."""
    image_token = getattr(processor, "image_token", None)
    if isinstance(image_token, str) and image_token:
        return image_token
    tokenizer = getattr(processor, "tokenizer", None)
    image_token = getattr(tokenizer, "image_token", None)
    if isinstance(image_token, str) and image_token:
        return image_token
    return "<image>"


def _flatten_multimodal_content_for_prompt(
    content,
    image_token,
    *,
    audio_token="<audio>",
    video_token="<video>",
):
    """Flatten OpenAI-style multimodal content into a plain prompt string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            parts.append(
                _flatten_multimodal_content_for_prompt(
                    item,
                    image_token,
                    audio_token=audio_token,
                    video_token=video_token,
                )
            )
        stitched = []
        prev_marker = False
        markers = {image_token, audio_token, video_token}
        for part in parts:
            if not part:
                continue
            is_marker = part in markers
            if prev_marker and not is_marker and not part[0].isspace():
                stitched.append(" ")
            stitched.append(part)
            prev_marker = is_marker
        return "".join(stitched).strip()
    if isinstance(content, dict):
        item_type = str(content.get("type", "")).lower()
        if item_type in ("image", "image_url", "input_image"):
            return image_token
        if item_type in ("audio", "input_audio"):
            return audio_token
        if item_type in ("video", "input_video", "video_url"):
            return video_token
        nested = content.get("content", None)
        if nested is not None and nested is not content:
            return _flatten_multimodal_content_for_prompt(
                nested,
                image_token,
                audio_token=audio_token,
                video_token=video_token,
            )
        text = content.get("text", "") or content.get("content", "")
        return str(text) if text else ""
    return str(content) if content is not None else ""


def _build_role_prompt_fallback(processor, messages, *, add_generation_prompt):
    """Render a plain role-prefixed prompt while preserving media markers."""
    image_token = f"<|vision_start|>{_get_vlm_image_token(processor)}<|vision_end|>"
    lines = []
    for message in messages:
        role = str(message.get("role", "user"))
        content = message.get("content", "")
        flattened = _flatten_multimodal_content_for_prompt(content, image_token)
        prefix = _ROLE_PROMPT_NAMES.get(role.lower(), role.capitalize())
        lines.append(f"{prefix}: {flattened}" if flattened else f"{prefix}:")

    if add_generation_prompt:
        lines.append("Assistant:")
    return "\n".join(lines).strip()


_EMPTY_VLM_CHAT_TEMPLATE_FALLBACKS = {
    # Qwen2-VL's MLX template expects a flat content list, so role-wrapped chat can render empty; fall back to a role-prefixed prompt.
    "qwen2_vl": _build_role_prompt_fallback,
}


def _render_empty_template_fallback(model_type, processor, messages, *, add_generation_prompt):
    """Render a model-specific fallback when an upstream template is unusable."""
    builder = _EMPTY_VLM_CHAT_TEMPLATE_FALLBACKS.get(model_type)
    if builder is None:
        return None
    return builder(
        processor,
        messages,
        add_generation_prompt=add_generation_prompt,
    )


def _prepare_vlm_template_messages(
    prompt_utils_module,
    model_type,
    prompt,
    *,
    num_images,
    num_audios,
    kwargs,
):
    prompt_items = prompt if isinstance(prompt, list) else [prompt]
    normalized_messages = _normalize_prompt_messages(prompt_utils_module, prompt_items)
    has_structured_multimodal = _messages_have_structured_multimodal_content(
        normalized_messages
    )
    if model_type == "qwen3_omni_moe":
        has_structured_multimodal |= any(
            any(_qwen3_omni_media_counts(message.get("content", "")))
            for message in normalized_messages
        )
    needs_media_anchor = (
        not has_structured_multimodal and (num_images > 0 or num_audios > 0)
    )

    template_messages = normalized_messages
    # Not gated on the counts: embedded media leaves them at zero and ordering is wrong on its own merits; counts only size the anchor's deficit.
    if (
        model_type == "qwen3_omni_moe"
        and has_structured_multimodal
        and (
            target_idx := _first_media_user_message_index(normalized_messages)
        ) >= 0
    ):
        counts = [
            _qwen3_omni_media_counts(message.get("content", ""))
            for message in normalized_messages
        ]
        missing = (
            0
            if kwargs.get("skip_image_token")
            else max(0, num_images - sum(item[0] for item in counts)),
            0
            if kwargs.get("skip_audio_token")
            else max(0, num_audios - sum(item[1] for item in counts)),
        )
        # Every user-like turn, not just the anchor: audio rendered last loses Thinker conditioning.
        rebuilt = list(normalized_messages)
        changed = False
        for index, message in enumerate(normalized_messages):
            if str(message.get("role", "user")).lower() in _NON_USER_ROLES:
                continue
            extra = missing if index == target_idx else (0, 0)
            if not (any(counts[index]) or any(extra)):
                continue
            rebuilt[index] = _normalize_qwen3_omni_counted_message(
                message,
                counts[index][0] + extra[0],
                counts[index][1] + extra[1],
                kwargs,
            )
            changed = True
        if changed:
            template_messages = rebuilt
    elif needs_media_anchor:
        template_messages = _anchor_conversation_media_to_first_user_turn(
            prompt_utils_module,
            model_type,
            normalized_messages,
            num_images=num_images,
            num_audios=num_audios,
            kwargs=kwargs,
        )

    role_text = getattr(prompt_utils_module, "_dots_ocr_role_text", None)
    if role_text is not None:
        template_messages = [
            message if (text := role_text(model_type, str(message.get("role", "user")), message.get("content"))) is None
            else {**message, "content": text}
            for message in template_messages
        ]
    return normalized_messages, template_messages, (
        has_structured_multimodal or needs_media_anchor
    )


def _render_vlm_template_or_fallback(
    prompt_utils_module,
    model_type,
    processor,
    messages,
    *,
    add_generation_prompt,
    kwargs,
):
    """Render a message list, falling back only when the upstream template is empty."""
    if model_type == "qwen3_omni_moe" and hasattr(processor, "apply_chat_template"):
        # Omit Qwen Instruct's implicit `enable_thinking=False`; keep explicit overrides.
        native_kwargs = dict(kwargs)
        tokenize = native_kwargs.pop("tokenize", False)
        rendered = processor.apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **native_kwargs)
    else:
        rendered = prompt_utils_module.get_chat_template(
            processor,
            messages,
            add_generation_prompt,
            **kwargs,
        )
    if isinstance(rendered, str) and rendered.strip():
        return rendered

    fallback = _render_empty_template_fallback(
        model_type,
        processor,
        messages,
        add_generation_prompt=add_generation_prompt,
    )
    if fallback is not None:
        return fallback
    return rendered


def _has_vlm_template_result(rendered):
    """Return whether a chat renderer produced a usable prompt or message list."""
    if isinstance(rendered, str):
        return bool(rendered.strip())
    if isinstance(rendered, (list, tuple, dict)):
        return bool(rendered)
    return rendered is not None


def _ensure_vlm_prompt_utils_patched():
    """Patch mlx-vlm chat-template helper for stable multi-turn multimodal chat."""
    global _vlm_prompt_utils_patched, _original_vlm_apply_chat_template

    if _vlm_prompt_utils_patched:
        return

    import importlib
    from .utils import MLX_VLM_FAMILY_ALIASES

    prompt_bases = MLX_VLM_FAMILY_ALIASES
    prompt_utils = importlib.import_module("mlx_vlm.prompt_utils")
    _original_vlm_apply_chat_template = prompt_utils.apply_chat_template

    def patched_apply_chat_template(
        processor,
        config,
        prompt,
        add_generation_prompt=True,
        return_messages=False,
        num_images=0,
        num_audios=0,
        **kwargs,
    ):
        config_data = config if isinstance(config, dict) else config.__dict__
        model_type = config_data["model_type"]
        model_config = getattr(prompt_utils, "MODEL_CONFIG", {})
        if isinstance(model_type, str) and model_type not in model_config:
            folded = model_type.casefold()
            canonical = next((key for key in model_config if isinstance(key, str) and key.casefold() == folded), None)
            if canonical is None and prompt_bases.get(folded) in model_config:
                # mlx-vlm formats by model name, so an aliased family takes its base's message and video formats.
                canonical = prompt_bases[folded]
            if canonical is not None:
                # Published configs may capitalize mlx-vlm's lowercase key.
                config_data = dict(config_data)
                config_data["model_type"] = canonical
                config = config_data
                model_type = canonical

        if (
            model_type == "qwen3_omni_moe"
            and not isinstance(prompt, (dict, list))
            and num_audios > 0
        ):
            # Qwen requires media before text; mlx-vlm renders audio last.
            message = prompt_utils.get_message_json(
                model_type,
                str(prompt),
                num_images=num_images,
                num_audios=num_audios,
                **kwargs,
            )
            message = _normalize_qwen3_omni_counted_message(
                message, num_images, num_audios, kwargs
            )
            messages = [message]
            if return_messages:
                return messages
            return _render_vlm_template_or_fallback(
                prompt_utils,
                model_type,
                processor,
                messages,
                add_generation_prompt=add_generation_prompt,
                kwargs=kwargs,
            )

        if not isinstance(prompt, (dict, list)):
            return _original_vlm_apply_chat_template(
                processor,
                config,
                prompt,
                add_generation_prompt=add_generation_prompt,
                return_messages=return_messages,
                num_images=num_images,
                num_audios=num_audios,
                **kwargs,
            )

        normalized_messages, template_messages, needs_custom_render = (
            _prepare_vlm_template_messages(
                prompt_utils,
                model_type,
                prompt,
                num_images=num_images,
                num_audios=num_audios,
                kwargs=kwargs,
            )
        )
        if (
            not return_messages
            and not kwargs.get("video")
            and not _prompt_has_tool_metadata(prompt)
            and model_type != "qwen3_omni_moe"
            and model_type in getattr(prompt_utils, "MODEL_CONFIG", {})
            and _structured_media_matches_count_renderer(
                normalized_messages, num_images, num_audios
            )
        ):
            try:
                rendered = _original_vlm_apply_chat_template(
                    processor,
                    config,
                    prompt,
                    add_generation_prompt=add_generation_prompt,
                    return_messages=return_messages,
                    num_images=num_images,
                    num_audios=num_audios,
                    **kwargs,
                )
            except Exception:
                pass
            else:
                if _has_vlm_template_result(rendered):
                    return rendered

        if needs_custom_render:
            if return_messages:
                return template_messages
            return _render_vlm_template_or_fallback(
                prompt_utils,
                model_type,
                processor,
                template_messages,
                add_generation_prompt=add_generation_prompt,
                kwargs=kwargs,
            )

        rendered = _original_vlm_apply_chat_template(
            processor,
            config,
            prompt,
            add_generation_prompt=add_generation_prompt,
            return_messages=return_messages,
            num_images=num_images,
            num_audios=num_audios,
            **kwargs,
        )
        if return_messages or not (isinstance(rendered, str) and not rendered.strip()):
            return rendered

        return _render_vlm_template_or_fallback(
            prompt_utils,
            model_type,
            processor,
            normalized_messages,
            add_generation_prompt=add_generation_prompt,
            kwargs=kwargs,
        )

    prompt_utils.apply_chat_template = patched_apply_chat_template

    for modname in (
        "mlx_vlm.chat",
        "mlx_vlm.generate",
        "mlx_vlm.generate.dispatch",
        "mlx_vlm.generate.ar",
        "mlx_vlm.server",
        "mlx_vlm.evals.utils",
    ):
        try:
            module = importlib.import_module(modname)
        except Exception:
            continue
        if getattr(module, "apply_chat_template", None) is _original_vlm_apply_chat_template:
            module.apply_chat_template = patched_apply_chat_template

    # Already-loaded aliases keep the original; read __dict__, not getattr, to avoid waking a lazy __getattr__.
    for name, module in list(sys.modules.items()):
        if name != "mlx_vlm" and not name.startswith("mlx_vlm."):
            continue
        namespace = getattr(module, "__dict__", None)
        if namespace is None:
            continue
        if namespace.get("apply_chat_template") is _original_vlm_apply_chat_template:
            namespace["apply_chat_template"] = patched_apply_chat_template

    _vlm_prompt_utils_patched = True


_exact_verify_sums_promoted = False
_LOW_PRECISION_SUM = re.compile(r"sum \+= x\[i\][^;]*;")
_SUMMED_ELEMENT = re.compile(r"\bx\[i(?: \+ \d+)?\]")
# Header strings and header builders of mlx-vlm's exact verify kernels, which copy MLX's qmv input sum.
_EXACT_VERIFY_SUM_SOURCES = {
    "mlx_vlm.models.quantized_verifier": ("_AFFINE_MOE_HC_HEADER", "_target_verify_qlinear_header"),
    "mlx_vlm.models.fast_ops": ("_AFFINE5_SWITCH_HEADER", "_AFFINE4_SWITCH_HEADER"),
    "mlx_vlm.models.glm_moe_dsa.speculative_verifier": ("_quantized_head_header",),
}


def _promote_partial_sums(source):
    return _LOW_PRECISION_SUM.sub(
        lambda statement: _SUMMED_ELEMENT.sub(lambda x: f"float({x.group(0)})", statement.group(0)), source)


def _ensure_exact_verify_sums_promoted():
    """mlx-vlm <= 0.7.8 verify kernels sum in the input dtype, MLX qmv in float32, so verify drifts from decode."""
    global _exact_verify_sums_promoted

    if _exact_verify_sums_promoted:
        return
    for module_name, names in _EXACT_VERIFY_SUM_SOURCES.items():
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for name in names:
            source = getattr(module, name, None)
            if isinstance(source, str):
                setattr(module, name, _promote_partial_sums(source))
            elif isinstance(source, types.FunctionType) and _LOW_PRECISION_SUM.search(_safe_getsource(source) or ""):
                setattr(module, name, wraps(source)(lambda *a, _build = source, **k: _promote_partial_sums(_build(*a, **k))))
        # A verify run before this load built kernels from the old sources.
        for value in list(vars(module).values()):
            if getattr(value, "__module__", None) == module_name and callable(getattr(value, "cache_clear", None)):
                value.cache_clear()
    _exact_verify_sums_promoted = True


def _ensure_verify_qk_norm_matches_decode():
    """mlx-vlm 0.7.9's Qwen3.5 layer divides the q/k RMSNorm epsilon by head width while the exact verifier keeps 1e-6, so verify must use the layer's own norm."""
    try:
        language = importlib.import_module("mlx_vlm.models.qwen3_5.language")
        verifier = importlib.import_module("mlx_vlm.models.qwen3_5.speculative_verifier")
    except Exception:
        return
    forward = getattr(verifier, "Qwen3_5BatchInvariantForward", None)
    layer = getattr(language, "Qwen3_5GatedDeltaNet", None)
    if not isinstance(forward, type) or not isinstance(layer, type):
        return
    decode = vars(layer).get("_normalize_qk")
    native = vars(forward).get("_normalize_gated_delta_qk")
    if (
        not isinstance(native, staticmethod)
        or _source_token_sha256(_safe_getsource(native.__func__))
        != _QWEN3_5_VERIFY_QK_TOKEN_SHA256
        or _source_token_sha256(_safe_getsource(decode))
        != _QWEN3_5_DIVIDED_QK_TOKEN_SHA256
    ):
        return
    original = native.__func__

    def normalize(layer, q, k):
        if getattr(type(layer), "_normalize_qk", None) is decode:
            return decode(layer, q, k)
        return original(layer, q, k)

    # Not wrapped: getsource would follow __wrapped__ back to the guarded body and patch twice.
    forward._normalize_gated_delta_qk = staticmethod(normalize)


def _ensure_vlm_processor_inputs_patched():
    """Patch mlx-vlm's processor call without replacing its input preparation."""

    from .utils import _mlx_vlm_process_inputs_adapter

    vlm_utils = importlib.import_module("mlx_vlm.utils")
    original = vlm_utils.process_inputs
    adapted = _mlx_vlm_process_inputs_adapter(original)
    if adapted is not original:
        vlm_utils.process_inputs = adapted


def _mlx_save_pretrained(self, save_directory, tokenizer=None, save_method=None, **kwargs):
    """The LoRA adapter, or the whole model without one."""
    if save_method is None:
        from .utils import collect_mlx_lora_adapter_tensors
        save_method = "lora" if collect_mlx_lora_adapter_tensors(self) else "merged_16bit"
    _mlx_save_pretrained_merged(self, save_directory, tokenizer, save_method, **kwargs)


def _mlx_save_pretrained_merged(self, save_directory, tokenizer=None, save_method=None, **kwargs):
    # A merged save refuses a released tower itself; an adapter save does not need it.
    _refuse_offloaded(self, "saving", needs_vision=False)
    from .utils import collect_mlx_lora_adapter_tensors, save_pretrained_merged
    tokenizer = tokenizer or self._tokenizer
    if save_method is None:
        save_method = "merged_16bit"
        if collect_mlx_lora_adapter_tensors(self):  # it saved only the adapter before
            print(
                "Unsloth: save_pretrained_merged merges the LoRA and saves the whole model in 16 bit. "
                "For the adapter alone, use save_method = 'lora' or model.save_pretrained(...)."
            )
    kwargs = _mlx_supported_kwargs(
        kwargs,
        (
            "push_to_hub", "token", "private", "tags",
            "repo_id", "commit_message", "commit_description",
            "create_pr", "revision", "adapter_format",
        ),
        context="save_pretrained_merged",
    )
    save_pretrained_merged(self, tokenizer, save_directory, save_method=save_method, **kwargs)


def _mlx_supported_kwargs(kwargs, supported, context=None):
    """Keep CUDA-only kwargs out of MLX save/export APIs; `context` names the caller in the warning, since a silently dropped save option misexports."""
    kept = {key: kwargs[key] for key in supported if key in kwargs}
    if context is not None:
        dropped = sorted(set(kwargs) - set(kept))
        if dropped:
            warnings.warn(
                f"Unsloth: {context} ignored unsupported argument(s) "
                f"{', '.join(dropped)} on the MLX path."
            )
    return kept


def _mlx_push_to_hub(self, repo_id, *args, **kwargs):
    """Upload MLX LoRA adapters through the HF-style push_to_hub API."""
    import tempfile
    tokenizer = kwargs.pop("tokenizer", None) or getattr(self, "_tokenizer", None)
    save_directory = kwargs.pop("save_directory", None)
    kwargs = _mlx_supported_kwargs(
        kwargs,
        (
            "token", "private", "tags", "commit_message",
            "commit_description", "create_pr", "revision", "adapter_format",
        ),
        context="push_to_hub",
    )
    if save_directory is not None:
        _mlx_save_pretrained(
            self,
            save_directory,
            tokenizer=tokenizer,
            push_to_hub=True,
            repo_id=repo_id,
            **kwargs,
        )
        return
    with tempfile.TemporaryDirectory() as tmp_dir:
        _mlx_save_pretrained(
            self,
            tmp_dir,
            tokenizer=tokenizer,
            push_to_hub=True,
            repo_id=repo_id,
            **kwargs,
        )


def _mlx_save_pretrained_gguf(self, save_directory, tokenizer=None,
                               quantization_method="fast_quantized", **kwargs):
    _refuse_offloaded(self, "saving")
    from .utils import save_pretrained_gguf
    tokenizer = tokenizer or self._tokenizer
    kwargs = _mlx_supported_kwargs(
        kwargs,
        ("first_conversion", "token", "imatrix_file"),
        context="save_pretrained_gguf",
    )
    save_pretrained_gguf(self, tokenizer, save_directory,
                         quantization_method=quantization_method, **kwargs)


def _mlx_push_to_hub_merged(self, repo_id, tokenizer=None, *args, save_method=None, save_directory=None, **kwargs):
    """The third argument is save_method, as on CUDA. Any other name there is the folder, as before."""
    from .utils import check_adapter_format, mlx_save_method, push_to_hub_merged
    for value in args:
        if value is None:
            continue
        if save_method is None and isinstance(value, str) and mlx_save_method(value, is_name=True):
            save_method = value
            if os.path.isdir(str(value)):
                print(f"Unsloth: {value!r} is taken as save_method. For the folder of that name, use save_directory = {value!r}.")
        elif save_directory is None and isinstance(value, (str, os.PathLike)):
            save_directory = value
        else:
            raise TypeError(f"push_to_hub_merged() got an unexpected positional argument: {value!r}")
    method = None if save_method is None else mlx_save_method(save_method)
    _refuse_offloaded(self, "saving", needs_vision=method != "lora")
    tokenizer = tokenizer or self._tokenizer
    kwargs = _mlx_supported_kwargs(
        kwargs,
        ("token", "private", "tags", "commit_message", "commit_description", "create_pr", "revision", "adapter_format"),
        context="push_to_hub_merged",
    )
    if method == "lora":
        with nullcontext(save_directory) if save_directory else tempfile.TemporaryDirectory() as folder:
            _mlx_save_pretrained_merged(self, folder, tokenizer, "lora", push_to_hub=True, repo_id=repo_id, **kwargs)
        return
    check_adapter_format(kwargs.pop("adapter_format", "mlx"), method or "merged_16bit")
    # Without save_directory, save afresh: a save left in repo_id by an earlier push is an older model.
    if not save_directory:
        kwargs["_always_save"] = True
    push_to_hub_merged(self, tokenizer, save_directory or repo_id, repo_id=repo_id, save_method=method, **kwargs)


def _mlx_push_to_hub_gguf(self, repo_id, tokenizer=None,
                            quantization_method="fast_quantized", **kwargs):
    _refuse_offloaded(self, "saving")
    from .utils import push_to_hub_gguf
    tokenizer = tokenizer or self._tokenizer
    kwargs = _mlx_supported_kwargs(
        kwargs,
        ("first_conversion", "token", "private", "imatrix_file"),
        context="push_to_hub_gguf",
    )
    push_to_hub_gguf(self, tokenizer, repo_id, repo_id=repo_id,
                     quantization_method=quantization_method, **kwargs)


def _mlx_save_lora_adapters(self, path, adapter_config=None, adapter_format=None):
    from .utils import _settle_adapter_config
    sources = (getattr(self, "_config_src_path", None), getattr(self, "_src_path", None))
    if adapter_format is None:
        from .utils import _save_adapter_in_the_format_there
        written = _save_adapter_in_the_format_there(
            self, path, lambda: _mlx_save_lora_adapters(self, path, adapter_config=adapter_config, adapter_format="mlx"),
        )
        if written == "peft":
            _settle_adapter_config(path, sources, written, add=False)
        return
    # Validate first: the trainable-tensor writer ignores adapter_format.
    if adapter_format not in ("mlx", "peft"):
        raise ValueError(
            f"Unsloth MLX: adapter_format={adapter_format!r}; expected "
            "'mlx' or 'peft'."
        )
    import mlx.utils as _mu
    from .utils import (
        save_lora_adapters, save_trainable_adapters,
        collect_mlx_lora_adapter_tensors, iter_mlx_lora_modules,
        _is_base_tensor_inside_lora_module,
    )
    # CPT trains full modules (embed_tokens / lm_head) that the LoRA-only writer would drop.
    _trainable = dict(_mu.tree_flatten(self.trainable_parameters()))
    _all = dict(_mu.tree_flatten(self.parameters()))
    _lora = set(collect_mlx_lora_adapter_tensors(self))
    _lora_names = [name for name, _ in iter_mlx_lora_modules(self)]
    _lora_prefixes = tuple(f"{name}." for name in _lora_names if name)
    _root_lora = any(name == "" for name in _lora_names)
    _fs_paths = frozenset(
        path
        for path, origin in (
            getattr(self, "_unsloth_full_state_modules", None) or {}
        ).items()
        if origin == "modules_to_save"
    )

    from unsloth_zoo.mlx.peft_interop import _full_state_owner

    def _is_adapter_full_state(key):
        return _full_state_owner(key.rsplit(".", 1)[0], _fs_paths) is not None
    # A tree nothing froze reports every parameter trainable, which is not evidence of CPT.
    _has_full_module = len(_trainable) < len(_all) and any(
        k not in _lora
        and not _is_base_tensor_inside_lora_module(k, _lora_prefixes, _root_lora)
        and not _is_adapter_full_state(k)
        for k in _trainable
    )
    if _has_full_module:
        if adapter_format == "peft":
            raise ValueError(
                "Unsloth MLX: this checkpoint trains full modules "
                "(continued pretraining), which the PEFT adapter format "
                "cannot represent here. Export the MLX adapter, or merge "
                "the model and export the merged weights."
            )
        save_trainable_adapters(self, path, adapter_config=adapter_config)
    else:
        save_lora_adapters(
            self, path, adapter_config=adapter_config, adapter_format=adapter_format,
        )
    # A used folder can hold the config.json of another model.
    _settle_adapter_config(path, sources, adapter_format, add=False)


def _mlx_prompt_to_ids(prompt):
    """Normalize HF/torch/MLX tokenizer outputs into one token-id list."""
    if prompt is None:
        raise ValueError("Unsloth MLX: generate() requires input_ids or a prompt.")
    if isinstance(prompt, dict):
        prompt = prompt.get("input_ids")
    if isinstance(prompt, str):
        return prompt
    if hasattr(prompt, "tolist"):
        prompt = prompt.tolist()
    if isinstance(prompt, tuple):
        prompt = list(prompt)
    if isinstance(prompt, list):
        if len(prompt) == 1 and isinstance(prompt[0], (list, tuple)):
            prompt = list(prompt[0])
        elif prompt and isinstance(prompt[0], (list, tuple)):
            raise ValueError("Unsloth MLX: generate() only supports batch size 1.")
        return [int(token) for token in prompt]
    raise TypeError(
        "Unsloth MLX: generate() expected input_ids as a string, list, "
        "or tensor-like object with .tolist()."
    )


def _mlx_attention_mask_to_list(attention_mask):
    """Normalize HF/torch/MLX attention masks into one mask list."""
    if attention_mask is None:
        return None
    if hasattr(attention_mask, "tolist"):
        attention_mask = attention_mask.tolist()
    if isinstance(attention_mask, tuple):
        attention_mask = list(attention_mask)
    if isinstance(attention_mask, list):
        if len(attention_mask) == 1 and isinstance(attention_mask[0], (list, tuple)):
            attention_mask = list(attention_mask[0])
        elif attention_mask and isinstance(attention_mask[0], (list, tuple)):
            raise ValueError("Unsloth MLX: generate() only supports batch size 1.")
        return [int(token) for token in attention_mask]
    raise TypeError(
        "Unsloth MLX: generate() expected attention_mask as a list "
        "or tensor-like object with .tolist()."
    )


def _mlx_apply_attention_mask(prompt_ids, attention_mask):
    """Drop padded prompt ids before MLX generation and max_length math."""
    mask = _mlx_attention_mask_to_list(attention_mask)
    if mask is None or isinstance(prompt_ids, str):
        return prompt_ids
    if len(mask) != len(prompt_ids):
        raise ValueError(
            "Unsloth MLX: attention_mask length must match input_ids length."
        )
    return [token for token, keep in zip(prompt_ids, mask) if keep != 0]


def _mlx_generate_output(prompt_ids, generated_ids):
    """Build a Transformers-friendly batched generate return value."""
    sequences = [list(prompt_ids) + list(generated_ids)]
    try:
        # Broad except: a broken torch install raises OSError or RuntimeError, not ImportError.
        import torch
        return torch.tensor(sequences, dtype=torch.long)
    except Exception:
        import numpy as np
        return np.asarray(sequences, dtype=np.int64)


def _mlx_eos_token_id_set(eos_token_id):
    """Normalize HF-style eos_token_id values into a set of token ids."""
    if eos_token_id is None:
        return None
    if hasattr(eos_token_id, "tolist"):
        eos_token_id = eos_token_id.tolist()
    if isinstance(eos_token_id, tuple):
        eos_token_id = list(eos_token_id)
    if isinstance(eos_token_id, list):
        if len(eos_token_id) == 1 and isinstance(eos_token_id[0], (list, tuple)):
            eos_token_id = list(eos_token_id[0])
        return {int(token) for token in eos_token_id}
    return {int(eos_token_id)}


def _mlx_override_tokenizer_eos_ids(tokenizer, eos_token_id):
    """Temporarily override mlx-lm tokenizer EOS ids for one generate call."""
    eos_ids = _mlx_eos_token_id_set(eos_token_id)
    if eos_ids is None:
        return None
    had_attr = hasattr(tokenizer, "eos_token_ids")
    original = getattr(tokenizer, "eos_token_ids", None)
    try:
        tokenizer.eos_token_ids = eos_ids
    except Exception:
        return None
    return (had_attr, original)


def _mlx_restore_tokenizer_eos_ids(tokenizer, restore_state):
    """Restore tokenizer EOS ids after a temporary generate override."""
    if restore_state is None:
        return
    had_attr, original = restore_state
    try:
        if had_attr:
            tokenizer.eos_token_ids = original
        else:
            delattr(tokenizer, "eos_token_ids")
    except Exception:
        pass


def _mlx_put_streamer_tokens(streamer, token_ids):
    """Send token ids to a HF TextStreamer-compatible object."""
    if streamer is None:
        return
    import mlx.core as mx
    streamer.put(mx.array(token_ids))


def _mlx_token_to_int(token):
    """Convert an MLX scalar / Python scalar token into a Python int."""
    if token is None:
        return None
    if hasattr(token, "item"):
        token = token.item()
    return int(token)


@contextmanager
def _closed_reply(stream):
    """An interrupted stream restores the wired limit it found once collected, so close it before ours is undone."""
    from .generate import shared_wired_limit

    with shared_wired_limit():
        try:
            yield stream
        finally:
            if hasattr(stream, "close"):
                stream.close()


@contextmanager
def _reply_scopes(model, call, **scopes):
    from .generate import dropout_off
    with dropout_off(model) as modules, inference_scopes(model, call, _modules = modules, **scopes):
        yield


def _repetition_penalty_processor(penalty, prompt_ids):
    """As transformers: reads the whole prompt and reply, not the last 20 tokens as mlx-lm and mlx-vlm do."""
    from .grpo import GRPOSampling, hf_logits_warper
    return hf_logits_warper(GRPOSampling(repetition_penalty=float(penalty)), prompt_ids)


def _mlx_generate_vlm(self, *args, **kwargs):
    """HF-style VLM generate() shim backed by mlx-vlm stream_generate."""
    from mlx_vlm import stream_generate
    from .generate import _install_nested_kv_quant_guard
    from .utils import _to_mx_vlm_batch

    _install_nested_kv_quant_guard()

    # Check presence, not truthiness: a text-only load's inner tokenizer cannot drive mlx-vlm preprocessing.
    processor = getattr(self, "_processor", None)
    if processor is None:
        processor = getattr(self, "_tokenizer", None)
    if processor is None:
        raise ValueError(
            "Unsloth MLX: VLM generate() requires model._processor or "
            "model._tokenizer."
        )

    inputs = {}
    if args:
        if len(args) > 1:
            raise TypeError(
                "Unsloth MLX: VLM generate() accepts at most one positional "
                "input argument."
            )
        positional = args[0]
        if isinstance(positional, dict):
            inputs.update(positional)
        elif "input_ids" not in kwargs:
            inputs["input_ids"] = positional
        else:
            raise TypeError(
                "Unsloth MLX: pass input_ids either positionally or by keyword, "
                "not both."
            )
    inputs.update(kwargs)
    from .utils import _row_has_images, _validate_mlx_image_input
    _validate_mlx_image_input(self, _row_has_images(inputs))

    int8_prefill = inputs.pop("int8_prefill", None)
    ane_prefill = inputs.pop("ane_prefill", None)
    fast_verify = inputs.pop("fast_verify", None)
    streamer = inputs.pop("streamer", None)
    max_tokens = inputs.pop("max_tokens", None)
    max_new_tokens = inputs.pop("max_new_tokens", None)
    max_length = inputs.pop("max_length", None)

    # HF generation flags common in notebooks but not consumed by mlx-vlm's generation loop, so they are dropped here.
    do_sample = inputs.pop("do_sample", None)
    inputs.pop("use_cache", None)
    inputs.pop("return_dict_in_generate", None)
    inputs.pop("output_scores", None)
    inputs.pop("output_attentions", None)
    inputs.pop("output_hidden_states", None)
    inputs.pop("pad_token_id", None)

    eos_token_id = inputs.pop("eos_token_id", None)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if hasattr(tokenizer, "stopping_criteria"):
        eos = eos_token_id
        if eos is None:
            eos = getattr(getattr(self, "config", None), "eos_token_id", None)
        tokenizer.stopping_criteria.reset(eos)

    batch = _to_mx_vlm_batch(inputs)
    batch = {
        key: value for key, value in batch.items()
        if key != "labels" and not key.startswith("_unsloth_")
    }
    input_ids = batch.get("input_ids")
    if input_ids is None:
        raise ValueError("Unsloth MLX: VLM generate() requires input_ids.")
    if len(input_ids.shape) != 2 or input_ids.shape[0] != 1:
        raise ValueError("Unsloth MLX: VLM generate() only supports batch size 1.")

    if "mask" not in batch and "attention_mask" in batch:
        batch["mask"] = batch.pop("attention_mask")
    else:
        batch.pop("attention_mask", None)

    prompt_ids = [int(token) for token in input_ids.flatten().tolist()]
    prompt_ids = _mlx_apply_attention_mask(prompt_ids, batch.get("mask", None))
    if max_tokens is None:
        if max_new_tokens is not None:
            max_tokens = int(max_new_tokens)
        elif max_length is not None:
            max_tokens = max(0, int(max_length) - len(prompt_ids))
        else:
            max_tokens = 256

    repetition_penalty = batch.get("repetition_penalty")
    if repetition_penalty not in (None, 0, 1.0) and "repetition_context_size" not in batch:
        from mlx_vlm.generate.diffusion import is_diffusion_model
        from mlx_vlm.sample_utils import make_logits_processors
        # mlx-vlm refuses logits_processors for diffusion models.
        if not is_diffusion_model(self, batch):
            del batch["repetition_penalty"]
            # mlx-vlm runs its own penalties before ours; build them here to keep its order.
            additive = {
                key: batch.pop(key) for key in (
                    "presence_penalty", "presence_context_size", "frequency_penalty", "frequency_context_size",
                ) if key in batch
            }
            batch["logits_processors"] = [
                _repetition_penalty_processor(repetition_penalty, prompt_ids),
                *(make_logits_processors(**additive) if additive else ()),
                *(batch.get("logits_processors") or ()),
            ]

    if "temp" in batch and "temperature" not in batch:
        batch["temperature"] = batch.pop("temp")
    if do_sample is False:
        batch["temperature"] = 0.0
        batch.pop("temp", None)
        batch.pop("top_p", None)
        batch.pop("top_k", None)
        batch.pop("min_p", None)
    elif do_sample is True and batch.get("temperature", None) is None:
        batch["temperature"] = 1.0
    elif batch.get("temperature", None) is None:
        batch.pop("temperature", None)

    _mlx_put_streamer_tokens(streamer, [prompt_ids])

    if "prefill_step_size" in batch:
        from .generate import capped_prefill_step
        batch["prefill_step_size"] = capped_prefill_step(self, batch["prefill_step_size"])

    generated_ids = []
    last_generation_tokens = None
    with (_reply_scopes(self, ("vision",), int8_prefill = int8_prefill, ane_prefill = ane_prefill, fast_verify = fast_verify),
          _closed_reply(stream_generate(self, processor, "", max_tokens = max_tokens, **batch)) as responses):
        for response in responses:
            token_id = _mlx_token_to_int(getattr(response, "token", None))
            if token_id is None:
                continue
            generation_tokens = getattr(response, "generation_tokens", None)
            if (
                generation_tokens is not None
                and generation_tokens == last_generation_tokens
            ):
                continue
            last_generation_tokens = generation_tokens
            generated_ids.append(token_id)
            _mlx_put_streamer_tokens(streamer, [token_id])
    if streamer is not None:
        streamer.end()
    return _mlx_generate_output(prompt_ids, generated_ids)


def _mlx_generate(self, *args, **kwargs):
    """HF-style text generate() shim backed by mlx-lm stream_generate."""
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    if getattr(self, "_is_vlm_model", False):
        return _mlx_generate_vlm(self, *args, **kwargs)

    tokenizer = getattr(self, "_tokenizer", None)
    if tokenizer is None:
        raise ValueError("Unsloth MLX: generate() requires model._tokenizer.")

    prompt = kwargs.pop("input_ids", None)
    attention_mask = kwargs.pop("attention_mask", None)
    if args:
        if prompt is None:
            prompt = args[0]
            if attention_mask is None and isinstance(prompt, dict):
                attention_mask = prompt.get("attention_mask")
        else:
            raise TypeError(
                "Unsloth MLX: pass prompt input either positionally or as "
                "input_ids, not both."
            )
    prompt_ids = _mlx_prompt_to_ids(prompt)
    prompt_ids = _mlx_apply_attention_mask(prompt_ids, attention_mask)
    if isinstance(prompt_ids, str):
        add_special_tokens = (
            getattr(tokenizer, "bos_token", None) is None
            or not prompt_ids.startswith(getattr(tokenizer, "bos_token", ""))
        )
        try:
            prompt_ids = tokenizer.encode(
                prompt_ids,
                add_special_tokens=add_special_tokens,
            )
        except TypeError:
            prompt_ids = tokenizer.encode(prompt_ids)

    pixel_values = kwargs.pop("pixel_values", None)
    if pixel_values is None and isinstance(prompt, dict):
        pixel_values = prompt.get("pixel_values")
    if pixel_values is not None and getattr(self, "_unsloth_supports_images", False):
        import mlx.core as mx
        if isinstance(pixel_values, (list, tuple)):
            pixel_values = [mx.array(image) for image in pixel_values]
        kwargs["input_embeddings"] = self.embed_inputs(mx.array(prompt_ids), pixel_values=pixel_values)
        # As mlx_lm's generate: the prefill runs on another stream, so compute the vision rows first.
        mx.eval(kwargs["input_embeddings"])

    int8_prefill = kwargs.pop("int8_prefill", None)
    ane_prefill = kwargs.pop("ane_prefill", None)
    fast_verify = kwargs.pop("fast_verify", None)
    streamer = kwargs.pop("streamer", None)
    max_tokens = kwargs.pop("max_tokens", None)
    max_new_tokens = kwargs.pop("max_new_tokens", None)
    max_length = kwargs.pop("max_length", None)
    if max_tokens is None:
        if max_new_tokens is not None:
            max_tokens = int(max_new_tokens)
        elif max_length is not None:
            max_tokens = max(0, int(max_length) - len(prompt_ids))
        else:
            max_tokens = 256

    do_sample = kwargs.pop("do_sample", None)
    eos_token_id = kwargs.pop("eos_token_id", None)
    sampler = kwargs.pop("sampler", None)
    _missing_temperature = object()
    temp = kwargs.pop("temperature", kwargs.pop("temp", _missing_temperature))
    if temp is _missing_temperature:
        temp = 1.0 if do_sample is True else 0.0
    if temp is None:
        temp = 0.0
    top_p = float(kwargs.pop("top_p", 0.0) or 0.0)
    min_p = float(kwargs.pop("min_p", 0.0) or 0.0)
    top_k = int(kwargs.pop("top_k", 0) or 0)
    if do_sample is False and sampler is None:
        temp = 0.0
        top_p = 0.0
        min_p = 0.0
        top_k = 0
    sampler = sampler or make_sampler(
        temp=float(temp),
        top_p=top_p,
        min_p=min_p,
        top_k=top_k,
    )
    logits_processors = kwargs.pop("logits_processors", None)
    if logits_processors is None:
        logits_processors = make_logits_processors(logit_bias=kwargs.pop("logit_bias", None))
        repetition_penalty = kwargs.pop("repetition_penalty", None)
        if repetition_penalty not in (None, 0, 1.0):
            logits_processors.append(_repetition_penalty_processor(repetition_penalty, prompt_ids))
        logits_processors += make_logits_processors(
            presence_penalty=kwargs.pop("presence_penalty", None),
            frequency_penalty=kwargs.pop("frequency_penalty", None),
        )

    stream_kwargs = _mlx_supported_kwargs(
        kwargs,
        (
            "max_kv_size", "prompt_cache", "prefill_step_size",
            "kv_bits", "kv_group_size", "quantized_kv_start",
            "prompt_progress_callback", "input_embeddings",
        ),
    )
    if "prefill_step_size" in stream_kwargs:
        from .generate import capped_prefill_step
        stream_kwargs["prefill_step_size"] = capped_prefill_step(self, stream_kwargs["prefill_step_size"])

    # HF TextStreamer(skip_prompt=True) expects one prompt callback first.
    _mlx_put_streamer_tokens(streamer, [prompt_ids])

    generated_ids = []
    eos_restore_state = _mlx_override_tokenizer_eos_ids(tokenizer, eos_token_id)
    try:
        # mlx-lm 0.32 refuses max_tokens=0; the reply is then just the prompt.
        with (_reply_scopes(self, (), int8_prefill = int8_prefill, ane_prefill = ane_prefill, fast_verify = fast_verify),
              _closed_reply(() if max_tokens == 0 else stream_generate(
                  self, tokenizer, prompt_ids, max_tokens = max_tokens, sampler = sampler,
                  logits_processors = logits_processors, **stream_kwargs)) as responses):
            for response in responses:
                token = getattr(response, "token", None)
                token_id = _mlx_token_to_int(token)
                if token_id is None:
                    continue
                generated_ids.append(token_id)
                _mlx_put_streamer_tokens(streamer, [token_id])
    finally:
        _mlx_restore_tokenizer_eos_ids(tokenizer, eos_restore_state)

    if streamer is not None:
        streamer.end()
    return _mlx_generate_output(prompt_ids, generated_ids)


def _mlx_chat_template_batch_encoding(output):
    """Wrap tokenized chat-template output in a HF mapping when requested."""
    from transformers import BatchEncoding

    if isinstance(output, BatchEncoding):
        return output
    if isinstance(output, Mapping):
        return BatchEncoding(dict(output))
    return BatchEncoding({"input_ids": output})


def _is_mlx_image_input(value):
    import numpy as np
    from PIL import Image

    if isinstance(value, (list, tuple)):
        return bool(value) and all(_is_mlx_image_input(item) for item in value)
    return isinstance(value, Image.Image) or isinstance(value, np.ndarray) and value.ndim == 3


def _mlx_lm_image_inputs(tokenizer, processor, images, text=None, *, return_tensors=None,
                         add_special_tokens=None, **kwargs):
    """HF processor-style `input_ids`, `attention_mask` and `pixel_values` (a list of per-image arrays) for one prompt of an mlx_lm image model."""
    import numpy as np
    from PIL import Image
    from transformers import BatchEncoding

    if isinstance(text, (list, tuple)) and len(text) == 1:
        text = text[0]
    if not isinstance(text, str):
        raise ValueError("Unsloth MLX: image inputs of an mlx_lm model take one prompt string.")
    # Arrays pass as given: the processor refuses non-uint8 ones, where a cast would corrupt [0, 1] floats.
    images = [
        np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else np.asarray(image)
        for image in (images if isinstance(images, (list, tuple)) else [images])
    ]
    text, pixel_values = processor(text, images=images)
    if add_special_tokens is None:
        bos = getattr(tokenizer, "bos_token", None)
        add_special_tokens = bos is None or not text.startswith(bos)
    ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    encoding = BatchEncoding({"input_ids": [ids], "attention_mask": [[1] * len(ids)]}, tensor_type=return_tensors)
    encoding["pixel_values"] = pixel_values
    return encoding


def _patch_mlx_tokenizer_call(tokenizer):
    """Patch mlx-lm TokenizerWrapper to match HF notebook tokenizer APIs."""
    if tokenizer is None:
        return
    cls = type(tokenizer)
    if cls.__name__ != "TokenizerWrapper":
        return
    if "__call__" not in cls.__dict__:
        if hasattr(tokenizer, "_tokenizer") and callable(tokenizer._tokenizer):
            def tokenizer_wrapper_call(self, *args, **kwargs):
                image_processor = self.__dict__.get("_unsloth_image_processor")
                if image_processor is not None:
                    images = kwargs.pop("images", None)
                    if images is None and args and _is_mlx_image_input(args[0]):
                        images, args = args[0], args[1:]
                    if images is not None:
                        return _mlx_lm_image_inputs(self, image_processor, images, *args, **kwargs)
                return self._tokenizer(*args, **kwargs)

            tokenizer_wrapper_call._unsloth_mlx_call = True
            cls.__call__ = tokenizer_wrapper_call

    if getattr(cls, "_unsloth_mlx_apply_chat_template", False):
        return
    original_apply_chat_template = getattr(cls, "apply_chat_template", None)
    if original_apply_chat_template is None:
        return

    def tokenizer_wrapper_apply_chat_template(self, *args, tokenize=True, **kwargs):
        return_dict = bool(kwargs.get("return_dict", False))
        inner_tokenizer = getattr(self, "_tokenizer", None)
        if (
            tokenize
            and return_dict
            and getattr(self, "_chat_template", None) is None
            and hasattr(inner_tokenizer, "apply_chat_template")
        ):
            if "enable_thinking" not in kwargs:
                kwargs["enable_thinking"] = getattr(self, "has_thinking", False)
            output = inner_tokenizer.apply_chat_template(
                *args,
                tokenize=tokenize,
                **kwargs,
            )
            return _mlx_chat_template_batch_encoding(output)

        output = original_apply_chat_template(
            self,
            *args,
            tokenize=tokenize,
            **kwargs,
        )
        if tokenize and return_dict:
            return _mlx_chat_template_batch_encoding(output)
        return output

    tokenizer_wrapper_apply_chat_template._unsloth_mlx_call = True
    cls.apply_chat_template = tokenizer_wrapper_apply_chat_template
    cls._unsloth_mlx_apply_chat_template = True


def _patch_mlx_saving(model, tokenizer):
    """Attach save/push methods to the model, matching unsloth's CUDA pattern."""
    _patch_mlx_tokenizer_call(tokenizer)
    model._tokenizer = tokenizer
    model.generate               = types.MethodType(_mlx_generate, model)
    from .generate import fast_generate
    model.fast_generate          = types.MethodType(fast_generate, model)
    model.save_pretrained        = types.MethodType(_mlx_save_pretrained, model)
    model.save_pretrained_merged = types.MethodType(_mlx_save_pretrained_merged, model)
    model.save_pretrained_gguf   = types.MethodType(_mlx_save_pretrained_gguf, model)
    model.push_to_hub            = types.MethodType(_mlx_push_to_hub, model)
    model.push_to_hub_merged     = types.MethodType(_mlx_push_to_hub_merged, model)
    model.push_to_hub_gguf       = types.MethodType(_mlx_push_to_hub_gguf, model)
    model.save_lora_adapters     = types.MethodType(_mlx_save_lora_adapters, model)
    from .vllm_utils import save_lora
    model.save_lora              = types.MethodType(save_lora, model)


# Searched first, so a tree that resolves today keeps resolving the same way.
_VISION_GROUP_ATTRS = ("vision_tower", "vision_model", "vision_encoder")
_PROJECTOR_GROUP_ATTRS = (
    "multi_modal_projector", "mm_projector", "connector", "aligner",
    "embed_vision",
)
_VISION_ROLE_TOKENS = frozenset((
    "vision", "visual", "vit", "image", "img", "pixel", "siglip", "clip", "sam",
))
_PROJECTOR_ROLE_TOKENS = frozenset((
    "projector", "projection", "proj", "connector", "aligner", "align",
    "merger", "merge", "resampler", "mlp1",
))
# Names the role outright; "proj", "merge" and "align" also occur elsewhere.
_STRONG_PROJECTOR_TOKENS = frozenset((
    "projector", "projection", "connector", "aligner", "merger", "resampler",
    "mlp1",
))
# `audio_projection` is shaped like a vision connector; only the name differs.
_OTHER_MODALITY_TOKENS = frozenset((
    "audio", "sound", "speech", "voice", "wav", "mel", "talker",
))
_NON_VISION_ROLE_TOKENS = _OTHER_MODALITY_TOKENS | frozenset(("language", "text"))
# Whole words, not substrings: "sam" occurs inside `itok_upsampler`.
_ROLE_TOKEN_SPLIT = re.compile(
    r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _role_tokens(name):
    tokens = set()
    for token in _ROLE_TOKEN_SPLIT.split(str(name)):
        if not token:
            continue
        token = token.lower()
        tokens.add(token)
        # A plural names the same role: `layerwise_projectors`.
        if len(token) > 3 and token.endswith("s"):
            tokens.add(token[:-1])
    return frozenset(tokens)


def _has_role_token(name, tokens):
    return bool(_role_tokens(name) & tokens)


def _reads_as(name, module, tokens):
    return (_has_role_token(name, tokens)
            or _has_role_token(type(module).__name__, tokens))


def _named_child_modules(module):
    # A list-valued attribute is flattened to `attr.i`.
    import mlx.nn as nn
    try:
        children = module.children()
    except Exception:
        return []
    found = []
    for name, child in children.items():
        if isinstance(child, nn.Module):
            found.append((name, child))
        # Lists and mappings only: mlx registers no tuple, and none is writable.
        elif isinstance(child, list):
            found.extend(
                (f"{name}.{index}", item)
                for index, item in enumerate(child)
                if isinstance(item, nn.Module)
            )
        elif isinstance(child, dict):
            found.extend(
                (f"{name}.{key}", item)
                for key, item in child.items()
                if isinstance(item, nn.Module)
            )
    return found


def _child_names(module):
    return sorted({name.rpartition(".")[0] or name
                   for name, _ in _named_child_modules(module)})


def _navigate(owner, path):
    node = owner
    for segment in str(path).split("."):
        if node is None:
            return None
        # A Module is a dict too, so reach its children by attribute, not key.
        if isinstance(node, dict) and not hasattr(node, "named_modules"):
            node = node.get(segment)
            continue
        try:
            node = node[int(segment)]
        except (ValueError, TypeError):
            node = getattr(node, segment, None)
        except (IndexError, KeyError):
            return None
    return node


def _set_child(parent, leaf, value):
    if isinstance(parent, dict) and not hasattr(parent, "named_modules"):
        parent[leaf] = value
        return
    try:
        # A Module is a dict: `parent[0]` inserts an int key beside "0".
        if not isinstance(parent, (list, tuple)):
            raise TypeError
        parent[int(leaf)] = value
    except (ValueError, TypeError):
        setattr(parent, leaf, value)


def _subtree_linears(module):
    specs = _mlx_lora_type_specs()
    return [
        (name, child) for name, child in module.named_modules()
        if _is_mlx_lora_base(child, specs)
    ]


def _leaf_name(path):
    for token in reversed(str(path).split(".")):
        if token and not token.isdigit():
            return token
    return str(path)


def _subtree_linear_leaf_names(module):
    return sorted({_leaf_name(path) for path, _ in _subtree_linears(module)})


def _holds_text_decoder(module):
    # Anchored on the token embedding (`embed_tokens`, or GPT-2's `wte`), not the type: towers carry position embeddings.
    return any(
        hasattr(child, "embed_tokens") or hasattr(child, "wte") for _, child in module.named_modules()
    )


def _config_hidden_size(config, depth):
    if config is None:
        return None
    if depth > 1:
        for field in ("text_config", "thinker_config", "language_config"):
            size = _config_hidden_size(getattr(config, field, None), depth - 1)
            if size:
                return size
    for field in ("hidden_size", "d_model"):
        size = getattr(config, field, None)
        if isinstance(size, int) and size > 0:
            return size
    return None


def _text_hidden_size(model):
    # The embedding carries the width whatever the config calls the field.
    import mlx.nn as nn
    from .utils import _embedding_dims
    for _, child in model.named_modules():
        embed = getattr(child, "embed_tokens", None)
        if isinstance(embed, (nn.Embedding, nn.QuantizedEmbedding)):
            return _embedding_dims(embed)[1]
    return _config_hidden_size(getattr(model, "config", None), 3)


def _feeds_text_width(name, module, text_hidden_size):
    """Whether `module` feeds the decoder; a head merely running at the text width also fits, so a weakly named candidate must change width somewhere."""
    if not text_hidden_size:
        return False
    text_hidden_size = int(text_hidden_size)
    reaches = changes = False
    for _, linear in _subtree_linears(module):
        out_dim, in_dim = _semantic_dims(linear)
        reaches = reaches or out_dim == text_hidden_size
        changes = changes or in_dim != text_hidden_size
    if not reaches:
        return False
    return changes or _reads_as(name, module, _STRONG_PROJECTOR_TOKENS)


def _model_supports_images(model):
    # Pixel projections can live inside the decoder rather than a separate tower.
    return any(
        _reads_as(name, module, _VISION_ROLE_TOKENS)
        for name, module in model.named_modules() if name
    )


def _resolve_vision_group(model):
    import mlx.nn as nn
    from .utils import _get_text_model

    for attr in _VISION_GROUP_ATTRS:
        module = getattr(model, attr, None)
        if isinstance(module, nn.Module):
            return model, attr, attr, module
    return _search_vision_group(model, "", _get_text_model(model), 2)


def _search_vision_group(owner, owner_path, text_model, depth):
    """Image encoder below ``owner``, by the role its name or class reads as."""
    found, containers = [], []
    for name, child in _named_child_modules(owner):
        if child is text_model or _has_role_token(name, _NON_VISION_ROLE_TOKENS):
            continue
        path = f"{owner_path}.{name}" if owner_path else name
        # A child holding the decoder is a container, not a tower.
        if _holds_text_decoder(child):
            containers.append((child, path))
        elif _reads_as(name, child, _VISION_ROLE_TOKENS):
            found.append((owner, name, path, child))
    if found:
        return found[0]
    if depth > 1:
        for child, path in containers:
            found = _search_vision_group(child, path, text_model, depth - 1)
            if found[0] is not None:
                return found
    return None, None, None, None


def _projector_candidates(owner, owner_path, skip, text_hidden_size):
    found = []
    for name, child in _named_child_modules(owner):
        if any(child is s for s in skip):
            continue
        if not _reads_as(name, child, _PROJECTOR_ROLE_TOKENS):
            continue
        # `text_projection` reads as a connector but is the text side, not the bridge to it.
        if _reads_as(name, child, _NON_VISION_ROLE_TOKENS):
            continue
        # The decoder is what a connector feeds, not something it holds.
        if _holds_text_decoder(child):
            continue
        if not _feeds_text_width(name, child, text_hidden_size):
            continue
        path = f"{owner_path}.{name}" if owner_path else name
        found.append((owner, name, path, child))
    return found


def _resolve_projector_group(model, vision_owner=None, vision_module=None,
                             vision_path=None):
    import mlx.nn as nn
    from .utils import _get_text_model

    for attr in _PROJECTOR_GROUP_ATTRS:
        module = getattr(model, attr, None)
        if isinstance(module, nn.Module):
            # Alone: joining it with others would adapt more than today.
            return [(model, attr, attr, module)]

    text_hidden_size = _text_hidden_size(model)
    skip = (_get_text_model(model), vision_module)
    roots = [(model, "")]
    if vision_owner is not None and vision_owner is not model:
        roots.append((vision_owner, vision_path.rsplit(".", 1)[0]))
    if vision_module is not None:
        roots.append((vision_module, vision_path))
    for root, root_path in roots:
        candidates = _projector_candidates(root, root_path, skip, text_hidden_size)
        if candidates:
            return candidates
    return []


def _raise_vision_unresolved(flag, model):
    raise ValueError(
        f"Unsloth: {flag}=True, but no vision tower was found. Looked for a "
        f"module named one of {list(_VISION_GROUP_ATTRS)!r}, then any module "
        f"beside or below them whose name or class reads as an image encoder. "
        f"This model's top-level modules are "
        f"{_child_names(model)!r}. If one of "
        f"those is the vision tower, please report the architecture; otherwise "
        f"set {flag}=False."
    )


def _raise_projector_unresolved(model, vision_path, vision_module):
    searched = _child_names(model)
    if vision_module is not None:
        searched += [f"{vision_path}.{name}"
                    for name in _child_names(vision_module)]
    raise ValueError(
        "Unsloth: train_projector=True, but no vision-to-text projector was "
        f"found. Looked for a module named one of {list(_PROJECTOR_GROUP_ATTRS)!r}, "
        "then any module beside or below the vision tower whose name or class "
        "reads as a connector and that projects to the decoder's hidden size. "
        f"The modules searched were {searched!r}. If one of those is the "
        "projector, please report the architecture; otherwise set "
        "train_projector=False."
    )


# The enclosing block names the role even where the leaf does not.
_ATTENTION_PATH_TOKENS = frozenset(("attn", "attention", "att"))
_MLP_PATH_TOKENS = frozenset(("mlp", "ffn", "feedforward", "swiglu", "ff"))
# Neither lists `proj` or `dense`: they say a linear projects, not into what.
_ATTENTION_LEAVES = frozenset((
    "q", "k", "v", "o", "kv", "qkv", "wq", "wk", "wv", "wo", "wkv", "wqkv",
    "query", "key", "value", "out",
))
_MLP_LEAVES = frozenset((
    "fc", "fc0", "fc1", "fc2", "fc3", "w1", "w2", "w3", "gate", "up", "down",
    "c_fc", "linear1", "linear2",
))

def _decides(segment):
    """Whether `segment` names a gate or router rather than a projection; `gate_proj` names what it projects into, `shared_expert_gate` does not."""
    tokens = _role_tokens(segment)
    if not tokens & {"gate", "router"}:
        return False
    rest = tokens - {"gate", "router"}
    # talkie's `mlp_gate` is its block's gate projection, as llama.cpp's `ffn_gate` is.
    if "router" not in tokens and rest and rest <= _MLP_PATH_TOKENS:
        return False
    return not rest & (_MLP_LEAVES | {"proj"})


def _linear_role(path):
    """An enclosing block outranks the names below it, and a gate outranks the block."""
    segments = str(path).lower().split(".")
    # A gate outranks its enclosing block and reaches the subtree below it, since ZAYA's router is a small MLP and adapting it trains the routing decision.
    if any(_decides(segment) for segment in segments):
        return "gate"
    for segment in reversed(segments):
        tokens = _role_tokens(segment)
        if tokens & _ATTENTION_PATH_TOKENS:
            return "attention"
        # `feed_forward` splits in two, so name it beside `feedforward`.
        if tokens & _MLP_PATH_TOKENS or {"feed", "forward"} <= tokens:
            return "mlp"
    for segment in reversed(segments):
        names = _role_tokens(segment)
        if names & _ATTENTION_LEAVES:
            return "attention"
        if names & _MLP_LEAVES:
            return "mlp"
    return None


def _under_any(path, prefixes):
    return any(path == p or path.startswith(f"{p}.") for p in prefixes)


def _semantic_dims(linear):
    """For fused expert stacks the first two axes are expert count and output width, so read the last two."""
    from .utils import _linear_semantic_dims
    if len(linear.weight.shape) <= 2:
        return _linear_semantic_dims(linear)
    out_dim, in_dim = int(linear.weight.shape[-2]), int(linear.weight.shape[-1])
    bits = getattr(linear, "bits", None)
    if isinstance(bits, int) and bits > 0 and hasattr(linear, "scales"):
        in_dim = in_dim * 32 // bits
    return out_dim, in_dim


def _projects(linear):
    """A single output unit is a scale, gate or head; Kimi K3 reads its weight directly."""
    return int(linear.weight.shape[-2]) > 1


_WEIGHT_READERS = weakref.WeakKeyDictionary()


def _attribute_chain(node):
    names = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    return ".".join(reversed(names)) if names and isinstance(node, ast.Name) and node.id == "self" else None


def _weights_read_in_call(cls):
    names = _WEIGHT_READERS.get(cls)
    if names is None:
        names = set()
        for klass in cls.__mro__:
            call = klass.__dict__.get("__call__")
            try:
                tree = ast.parse(textwrap.dedent(inspect.getsource(call)))
            except (OSError, TypeError, SyntaxError):
                continue
            # A grandchild's `.weight.shape` is left out: MiniMax M3 reads its experts' only when sharded.
            shape_reads = {id(node.value) for node in ast.walk(tree)
                           if isinstance(node, ast.Attribute) and node.attr == "shape"}
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "weight":
                    chain = _attribute_chain(node.value)
                    if chain and ("." not in chain or id(node) not in shape_reads):
                        names.add(chain)
        _WEIGHT_READERS[cls] = names = frozenset(names)
    return names


def _adaptable(root, path):
    from .utils import _packed_only_experts

    parts = str(path).split(".")
    for split in range(len(parts)):
        owner = _navigate(root, ".".join(parts[:split])) if split else root
        if ".".join(parts[split:]) in _weights_read_in_call(type(owner)):
            return False
        if isinstance(owner, _packed_only_experts()):  # a merge would round the adapter to the experts' 4 bits
            return False
    return True


def _role_selected_paths(module, attention, mlp, skip_subtrees=()):
    """``module``'s linears by role, one whose role cannot be read left alone."""
    wanted = {"attention": attention, "mlp": mlp}
    paths = [path for path, linear in _subtree_linears(module)
             if not _under_any(path, skip_subtrees) and _projects(linear)
             and _adaptable(module, path) and not _in_token_selector(path)]
    roles = {path: _linear_role(path) for path in paths}
    # A projection naming no role takes the role of its sibling linears where those agree.
    for path, role in list(roles.items()):
        if role:
            continue
        parent = path.rpartition(".")[0]
        beside = {roles[other] for other in paths
                  if other != path and other.rpartition(".")[0] == parent}
        beside &= wanted.keys()
        if len(beside) == 1:
            roles[path] = beside.pop()
    return [path for path in paths if wanted.get(roles[path], False)]


def _vision_projection_paths(module, attention, mlp, skip_subtrees=()):
    paths = _role_selected_paths(module, attention, mlp, skip_subtrees)
    if paths or not (attention and mlp):
        return paths
    from .utils import LoRAPointwiseConv2d
    paths = [path for path, linear in _subtree_linears(module)
             if _projects(linear) and _linear_role(path) is None
             and not _under_any(path, skip_subtrees)]
    paths.extend(path for path, child in module.named_modules()
                 if LoRAPointwiseConv2d.supports(child) and child.weight.shape[0] > 1
                 and _linear_role(path) != "gate"
                 and not _under_any(path, skip_subtrees))
    return paths


def _raise_empty_target_modules():
    raise ValueError(
        "Unsloth: target_modules became empty after filtering by "
        "finetune_attention_modules / finetune_mlp_modules. Enable at least one "
        "of these flags."
    )


def _raise_group_empty(flag, role, module_path, module, target_modules=None):
    leaf_names = _subtree_linear_leaf_names(module)
    if not leaf_names:
        raise ValueError(
            f"Unsloth: {flag}=True, but the {role} at {module_path!r} holds no "
            f"linear layer to adapt. Its modules are "
            f"{_child_names(module)!r}. Set "
            f"{flag}=False."
        )
    if target_modules is None:
        raise ValueError(
            f"Unsloth: {flag}=True, but none of the linear layers in the {role} "
            f"at {module_path!r} read as attention or MLP, so the group flags "
            f"select none of them. They are named {leaf_names!r}. Pass "
            f"target_modules with names from that list to train the {role} "
            f"anyway, or set {flag}=False."
        )
    raise ValueError(
        f"Unsloth: {flag}=True selected no LoRA target inside the {role} at "
        f"{module_path!r}. target_modules={list(target_modules)!r} matched none "
        f"of its linear layers, which are named {leaf_names!r}. Pass "
        f"target_modules with names from that list to train the {role}, or set "
        f"{flag}=False."
    )


def _warn_text_only_towers(model, vision_flag, train_vision, train_projector, *, stacklevel):
    """A text-only wrapper's tower still adapts, but its forward never reaches those adapters, so they never train."""
    if not getattr(model, "_unsloth_text_only_vlm", False):
        return
    for flag, requested in ((vision_flag, train_vision), ("train_projector", train_projector)):
        if requested:
            warnings.warn(
                f"Unsloth: {flag}=True, but this model was loaded with "
                "text_only=True. Its vision tower is still attached, so "
                "the flag will wrap adapters that the text-only forward "
                "pass never reaches and never trains. Reload with "
                f"text_only=False to train the vision path, or set "
                f"{flag}=False.",
                stacklevel=stacklevel,   # name `get_peft_model`'s caller
            )


def _vlm_group_lora(model, lora_config, target_modules, *, vision_flag,
                    train_vision, train_projector, targets_defaulted,
                    finetune_attention_modules, finetune_mlp_modules,
                    dry_run, found=None, projector_paths=None):
    """Refuse in the dry_run pass, before any adapter exists: a later raise would leave adapters for a retry to stack on."""
    if dry_run:
        _warn_text_only_towers(model, vision_flag, train_vision, train_projector, stacklevel=4)
    (vision_owner, vision_attr, vision_path,
     vision_module) = _resolve_vision_group(model)
    projector_path = None
    if train_vision and vision_module is None:
        _raise_vision_unresolved(vision_flag, model)
    projector_entries = (
        _resolve_projector_group(model, vision_owner, vision_module, vision_path)
        if train_projector else []
    )
    if train_projector:
        if not projector_entries:
            _raise_projector_unresolved(model, vision_path, vision_module)
        projector_path = projector_entries[0][2]
        if len(projector_entries) > 1:
            projector_path = projector_path.rpartition(".")[0]

    # Skip a nested connector only if the projector pass adapts it: otherwise it goes unadapted, and if both adapt it, LoRA stacks.
    nested_projectors = [
        attr for owner, attr, _, _ in projector_entries
        if owner is vision_module
    ]

    vision_lora_count = 0
    if train_vision:
        tower_owner = model if vision_owner is None else vision_owner
        if targets_defaulted:
            role_paths = _vision_projection_paths(
                vision_module, finetune_attention_modules,
                finetune_mlp_modules, skip_subtrees=nested_projectors,
            )
            if role_paths:
                vision_lora_count = _lora_walk_module(
                    tower_owner, vision_attr, lora_config, None,
                    match_paths=set(role_paths), dry_run=dry_run, found=found,
                )
        else:
            vision_lora_count = _lora_walk_module(
                tower_owner, vision_attr, lora_config, target_modules,
                skip_subtrees=nested_projectors, dry_run=dry_run, found=found, root_path=vision_path,
            )
    projector_lora_count = 0
    if train_projector:
        for p_owner, p_attr, path, _ in projector_entries:
            paths = None if projector_paths is None else {
                name[len(path) + 1:] for name in projector_paths if name == path or name.startswith(path + ".")
            }
            projector_lora_count += _lora_walk_module(
                p_owner, p_attr, lora_config,
                target_modules=(), match_all_linear=True, match_paths=paths, dry_run=dry_run, found=found,
            )

    if train_vision and vision_lora_count == 0:
        if isinstance(target_modules, list) and len(target_modules) == 0:
            _raise_empty_target_modules()
        _raise_group_empty(
            vision_flag, "vision tower", vision_path, vision_module,
            None if targets_defaulted else target_modules,
        )
    if train_projector and projector_lora_count == 0:
        _raise_group_empty(
            "train_projector", "projector", projector_path,
            projector_entries[0][3],
        )
    return vision_lora_count, projector_lora_count


def _lora_walk_module(
    owner,
    attr_name,
    lora_config,
    target_modules,
    *,
    match_all_linear=False,
    skip_subtrees=(),
    match_paths=None,
    dry_run=False,
    found=None,
    root_path="",
):
    try:
        specs = _mlx_lora_type_specs(include_convolutions=match_paths is not None)
    except ImportError:
        return 0

    root = _navigate(owner, attr_name) if attr_name else None
    if root is None:
        return 0
    root_base, _, root_leaf = str(attr_name).rpartition(".")
    root_parent = _navigate(owner, root_base) if root_base else owner

    if target_modules is None:
        match_all_linear = True
        target_modules = set()
    else:
        target_modules = set(target_modules or ())

    replacements = 0
    for name, child in list(root.named_modules()):
        if _under_any(name, skip_subtrees):
            continue
        if match_paths is not None:
            if name not in match_paths:
                continue
        elif not match_all_linear and not _lora_name_matches_target(name, target_modules, root_path):
            continue
        _check_mlx_lora_base(child)
        spec = _mlx_lora_spec_for_module(child, specs)
        if spec is None:
            continue
        if dry_run:
            replacements += 1
            if found is not None:
                found.append((f"{attr_name}.{name}" if name else attr_name, child))
            continue
        lora_layer = spec.wrapper_type.from_base(
            child,
            r=lora_config["rank"],
            scale=lora_config["scale"],
            dropout=lora_config.get("dropout", 0.0),
        )
        replacements += 1
        if name == "":
            _set_child(root_parent, root_leaf, lora_layer)
            continue
        parent_path, _, leaf = name.rpartition(".")
        parent = _navigate(root, parent_path) if parent_path else root
        _set_child(parent, leaf, lora_layer)
    return replacements


def _named_layer_keys(model, target_modules):
    target_modules = set(target_modules or ())
    specs = _mlx_lora_type_specs()
    layers = list(_mlx_language_layers(model))
    layer_keys = [
        {
            name for name, module in root.named_modules()
            if _is_mlx_lora_base(module, specs)
            and _lora_name_matches_target(name, target_modules, root_path, decoder=True)
            and _adaptable(root, name)
        }
        for root, root_path in zip(layers, _decoder_layer_paths(model, layers))
    ]

    # MiniMax-M3 and DeepSeek V4 reuse learning leaf names: unless a target names the indexer, keep leaves no learning key has.
    if not any("indexer" in str(target) for target in target_modules):
        learning = {name.rsplit(".", 1)[-1] for keys in layer_keys for name in keys if not _in_token_selector(name)}
        layer_keys = [
            {name for name in keys if not _in_token_selector(name) or name.rsplit(".", 1)[-1] not in learning}
            for keys in layer_keys
        ]
    return layer_keys


def _resolve_lora_keys(model, target_modules):
    if not target_modules:
        return None
    keys = set().union(*_named_layer_keys(model, target_modules))
    asked_for = sorted(name for name in keys if _in_token_selector(name))
    if asked_for:
        warnings.warn(f"Unsloth: target_modules selects sparse attention indexer projection(s) such as {asked_for[0]}; "
                      "the indexer only picks tokens and gets no gradient, so these adapters will not train.", stacklevel=3)
    return keys


def _language_lora_keys(model, target_modules, targets_defaulted,
                        attention, mlp):
    if targets_defaulted:
        keys = set()
        for selected in _language_layer_keys(model, attention, mlp):
            keys.update(selected)
        return keys
    return _resolve_lora_keys(model, target_modules)


def _language_layer_keys(model, attention, mlp):
    """Each decoder layer's own role selection, in layer order."""
    return [set(_role_selected_paths(root, attention, mlp))
            for root in _mlx_language_layers(model)]


def _selected_layer_keys(model, target_modules, targets_defaulted, attention, mlp):
    if targets_defaulted:
        return _language_layer_keys(model, attention, mlp)
    return _named_layer_keys(model, target_modules) if _dotted_targets(target_modules) else None


def _raise_no_lora_targets(target_modules, model=None, requested=None):
    supported = tuple(cls for spec in _mlx_lora_type_specs() for cls in spec.base_types)
    found = sorted({type(module).__name__ for _, module in model.named_modules()}) if model is not None else []
    layers = list(_mlx_language_layers(model)) if model is not None else []
    example = next((
        f"{path}.{name}".removesuffix(".linear") for path, layer in zip(_decoder_layer_paths(model, layers), layers)
        for name, module in layer.named_modules() if name and isinstance(module, supported)
    ), None)
    hint = (f"Name layers as this model does, for example {example.rpartition('.')[2]!r} for every layer or "
            f"{example!r} for one. ") if example else ""
    raise ValueError(
        "Unsloth: No MLX LoRA target modules were found for "
        f"target_modules={requested if requested is not None else target_modules!r}. "
        f"{hint}Searched names {target_modules!r} for supported types "
        f"{', '.join(cls.__name__ for cls in supported)}. "
        f"Found module types: {', '.join(found) or 'none'}. "
        "SparseLinear is not supported by MLX LoRA."
    )


def _resolve_embedding_module(model):
    import mlx.nn as nn
    from .utils import (
        _get_text_model, _resolve_embedding_anchor, _output_accessor_modules,
    )
    prefix = "language_model." if hasattr(model, "language_model") else ""
    tm = _get_text_model(model)
    backbone = getattr(tm, "model", None)
    if backbone is not None:
        owner, owner_prefix = backbone, prefix + "model."
    else:
        owner, owner_prefix = tm, prefix
    entry = _resolve_embedding_anchor(
        owner, (nn.Embedding, nn.QuantizedEmbedding),
        accessor_modules=_output_accessor_modules(tm),
    )
    if entry is None:
        return None, None
    return entry[1], owner_prefix + entry[0]


def _is_lora_capable_head(module):
    """Whether a LoRA wrapper can wrap this head (or already does); conversion raises otherwise."""
    return _is_lora_wrapper(module) or hasattr(module, "to_lora") or _mlx_lora_spec_for_module(
        module, _mlx_lora_type_specs()) is not None


def _quantized_descendant_path(path, module):
    """A wrapper head may keep its quantization one level down (phixtral's lm_head.linear)."""
    for name, child in module.named_modules():
        if hasattr(child, "scales"):
            return f"{path}.{name}" if name else path
    return None


def _partition_cpt_targets(model, target_modules, modules_to_save):
    """Mirrors the CUDA CPT recipe (unsloth/models/llama.py); modules_to_save wins over target_modules."""
    from .utils import describe_output_head
    desc = describe_output_head(model)
    tied = desc.status == "tied"

    if isinstance(target_modules, str):
        tm = [target_modules]  # a bare name, not a char iterable
    elif isinstance(target_modules, (list, tuple, set, frozenset)):
        tm = list(target_modules)
    else:
        tm = []
    if isinstance(modules_to_save, str):
        modules_to_save = [modules_to_save]  # a bare name, not a char iterable
    mts = list(dict.fromkeys(modules_to_save or []))  # dedup, keep order
    for name in mts:
        if name not in ("embed_tokens", "lm_head"):
            raise ValueError(
                f"Unsloth: modules_to_save={name!r} is not supported on MLX; "
                "only 'embed_tokens' and 'lm_head' can be trained as full "
                "modules (continued-pretraining recipe)."
            )

    full_specs, seen_full = [], set()

    def _add_full(path, module):
        if path is None or path in seen_full:
            return
        # Quantized full modules never update: the CCE backward zeroes the grad.
        quantized_path = _quantized_descendant_path(path, module)
        if quantized_path is not None:
            raise ValueError(
                f"Unsloth: full-module training of the quantized module at "
                f"{quantized_path!r} is not supported. Load the unquantized "
                "(16-bit) base model for continued pretraining, or LoRA-target "
                "it instead."
            )
        seen_full.add(path)
        full_specs.append((path, module))

    if "embed_tokens" in tm or "embed_tokens" in mts:
        emb, emb_path = _resolve_embedding_module(model)
        if emb is None:
            raise ValueError(
                "Unsloth: could not resolve the token embedding for full-module "
                "(embed_tokens) training on this model."
            )
        _add_full(emb_path, emb)

    lora_targets = [m for m in tm if m not in ("embed_tokens", "lm_head")]

    lm_head_lora_path = None
    if "lm_head" in tm or "lm_head" in mts:
        unusable = None
        if tied:
            # A tied head shares embed_tokens' weight, so it trains via that full module when embed_tokens is co-requested.
            if "embed_tokens" not in tm and "embed_tokens" not in mts:
                unusable = (
                    "Unsloth: lm_head cannot be trained separately on a tied-"
                    "embedding model — the output head shares embed_tokens' "
                    "weight. Add 'embed_tokens' to target_modules to train the "
                    "shared matrix."
                )
        elif desc.module is None:
            unusable = (
                "Unsloth: the output head could not be resolved on this model, "
                "so lm_head cannot be trained. Use target_modules='all-linear' "
                "or name the head's own module (for example 'output' or "
                "'embed_out') instead."
            )
        elif "lm_head" in mts:            # precedence: modules_to_save -> full module
            _add_full(desc.path, desc.module)
        elif _is_lora_capable_head(desc.module):
            lm_head_lora_path = desc.path  # target_modules -> LoRA on the head
        else:
            # to_lora() raises inside linear_to_lora_layers for a head it cannot wrap (phixtral's OutputHead is a LayerNorm+Linear).
            unusable = (
                f"Unsloth: the output head at {desc.path!r} is a "
                f"{type(desc.module).__name__}, which mlx-lm cannot wrap as a "
                "LoRA layer, so lm_head cannot be trained. Pass "
                "modules_to_save=['lm_head'] to train it as a full module."
            )
        if unusable is not None:
            # In modules_to_save the head is the only module, so fail loudly; in target_modules it is one entry among many, so drop it and warn.
            if "lm_head" in mts or not (lora_targets or full_specs):
                raise ValueError(unusable)
            warnings.warn(unusable, stacklevel=3)

    return lora_targets, full_specs, lm_head_lora_path, desc


def _cast_embedding_output(module, dtype):
    """Cast embeddings from the float32 master to `dtype`, else the whole decoder runs in float32."""
    module._unsloth_full_module_dtype = dtype
    cls = type(module)
    if not hasattr(module, "as_linear") or getattr(cls.__call__, "_unsloth_output_cast", False):
        return
    original = cls.__call__

    @wraps(original)
    def __call__(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        cast = getattr(self, "_unsloth_full_module_dtype", None)
        return out if cast is None else out.astype(cast)

    __call__._unsloth_output_cast = True
    cls.__call__ = __call__


def _upcast_float16_full_module(module):
    """Train a float16 full module in float32 like CUDA: Adam's 1e-8 eps is 0 in float16, so one step makes it nan."""
    import mlx.core as mx
    import mlx.utils as _mu

    if not any(p.dtype == mx.float16 for _, p in _mu.tree_flatten(module.parameters())):
        return
    module.apply(lambda p: p.astype(mx.float32) if p.dtype == mx.float16 else p)
    _cast_embedding_output(module, mx.float16)


def _restore_float16_full_module(module, float16_model, trainable=True):
    """Reloaded full module of a float16 model: train it in float32, and feed the decoder float16 from a float32 master."""
    import mlx.core as mx
    import mlx.utils as _mu

    if trainable:
        _upcast_float16_full_module(module)
    if float16_model and all(
        v.dtype == mx.float32 for _, v in _mu.tree_flatten(module.parameters())
    ):
        _cast_embedding_output(module, mx.float16)


def _has_float16_parameters(model):
    import mlx.core as mx
    import mlx.utils as _mu

    return any(v.dtype == mx.float16 for _, v in _mu.tree_flatten(model.parameters()))


def _unfreeze_full_modules(full_specs):
    """Unfreeze the CPT full modules; the trainer scales only their `.weight` by `embedding_learning_rate`."""
    for _path, module in full_specs:
        _upcast_float16_full_module(module)
        module.unfreeze(recurse=True)


def _full_module_weight_keys(model, full_specs):
    """Match by identity: registered paths differ from access paths, and wrapper heads nest their `.weight`."""
    import mlx.utils as _mu
    targets = [m for _, m in full_specs]
    keys = set()
    for name, module in model.named_modules():
        if not name or not any(module is t for t in targets):
            continue
        for leaf, _value in _mu.tree_flatten(module.parameters()):
            if leaf == "weight" or leaf.endswith(".weight"):
                keys.add(f"{name}.{leaf}")
    return keys


def _validate_mlx_init_lora_weights(init_lora_weights):
    if (
        type(init_lora_weights) is bool
        or init_lora_weights == "gaussian"
    ):
        return
    peft_only_initializers = ("eva", "olora", "pissa", "corda", "loftq", "orthogonal")
    if (
        init_lora_weights in peft_only_initializers
        or (
            isinstance(init_lora_weights, str)
            and init_lora_weights.startswith("pissa_niter_")
        )
    ):
        raise NotImplementedError(
            f"Unsloth: init_lora_weights={init_lora_weights!r} is not "
            "supported for MLX LoRA yet."
        )
    raise ValueError(
        'Unsloth: init_lora_weights must be one of [True, False, "gaussian"]. '
        "MLX does not support PEFT-only data-driven or quantization-aware "
        "initializers yet."
    )


def _apply_mlx_lora_initialization(model, init_lora_weights):
    """Match PEFT LoRA initialization for MLX LoRA modules."""
    if init_lora_weights is True:
        # mlx-lm LoRA constructors already use Linear-style A init and zero B.
        return

    import mlx.core as mx

    def _lora_tensor_shape(tensor):
        # mlx-lm wraps lora tensors in nn.Linear; unwrap to .weight when the bare object doesn't expose .shape.
        if hasattr(tensor, "shape"):
            return tensor.shape
        weight = getattr(tensor, "weight", None)
        if weight is not None and hasattr(weight, "shape"):
            return weight.shape
        return None

    def _assign_lora_tensor(module, attr, value):
        # mlx-lm may wrap lora_a / lora_b in nn.Linear; setattr would replace the whole wrapper.
        current = getattr(module, attr, None)
        if current is not None and hasattr(current, "weight") \
                and hasattr(getattr(current, "weight"), "shape"):
            try:
                current.weight = value
                return
            except Exception:
                pass
        setattr(module, attr, value)

    for _, module in model.named_modules():
        if not (hasattr(module, "lora_a") and hasattr(module, "lora_b")):
            continue
        a_shape = _lora_tensor_shape(module.lora_a)
        b_shape = _lora_tensor_shape(module.lora_b)
        if a_shape is None or b_shape is None:
            continue
        is_routed = hasattr(module, "num_experts")
        a_scale_dim = a_shape[-1] if is_routed else a_shape[0]
        b_scale_dim = b_shape[-1] if is_routed else b_shape[0]
        if init_lora_weights == "gaussian":
            if hasattr(module, "embedding"):
                _assign_lora_tensor(module, "lora_a", mx.zeros(a_shape))
                _assign_lora_tensor(module, "lora_b", mx.random.normal(shape=b_shape))
            else:
                _assign_lora_tensor(
                    module, "lora_a",
                    mx.random.normal(shape=a_shape) * (1.0 / b_scale_dim),
                )
                _assign_lora_tensor(module, "lora_b", mx.zeros(b_shape))
        elif init_lora_weights is False:
            _assign_lora_tensor(
                module, "lora_a",
                mx.random.uniform(
                    low=-1.0 / math.sqrt(a_scale_dim),
                    high=1.0 / math.sqrt(a_scale_dim),
                    shape=a_shape,
                ),
            )
            _assign_lora_tensor(
                module, "lora_b",
                mx.random.uniform(
                    low=-1.0 / math.sqrt(b_scale_dim),
                    high=1.0 / math.sqrt(b_scale_dim),
                    shape=b_shape,
                ),
            )


def _remap_unsloth_bnb_hub_id_for_mlx(model_name, revision):
    """mlx-lm cannot read bitsandbytes weights, so map to the base repo and drop the bnb-pinned revision."""
    if (
        not isinstance(model_name, str)
        or not model_name.startswith("unsloth/")
        or os.path.exists(model_name)
    ):
        return model_name, revision, None
    for _bnb_suffix in ("-unsloth-bnb-4bit", "-bnb-4bit"):
        if model_name.endswith(_bnb_suffix):
            return model_name[: -len(_bnb_suffix)], None, model_name
    return model_name, revision, None


_LAZY_WEIGHTS_ENV = "UNSLOTH_MLX_LAZY_WEIGHTS"


@contextmanager
def _default_streams(streams):
    """Arrays made here run on `streams`, on whichever thread evaluates them."""
    import mlx.core as mx

    previous = [mx.default_stream(stream.device) for stream in streams]
    for stream in streams:
        mx.set_default_stream(stream)
    try:
        yield
    finally:
        for stream in previous:
            mx.set_default_stream(stream)


def _any_thread_streams() -> list:
    """MLX refuses a lazy array on any thread but its stream's, and a save may run on another thread than the load."""
    import mlx.core as mx

    make = getattr(mx, "new_thread_unsafe_stream", None)
    return [make(device) for device in (mx.cpu, mx.gpu) if mx.is_available(device)] if make is not None else []


def _read_modules(modules, files) -> None:
    """Read weights left in the checkpoint `files`, unless one of those was written over since."""
    from .utils import _vlm_file_identity

    for path, loaded in files:
        found = _vlm_file_identity(path)
        # A deleted or replaced file stays readable through the open one; one written in place would give wrong weights.
        if found and loaded and found != loaded and found[:2] == loaded[:2]:
            raise RuntimeError(
                f"Unsloth: {path} was written to after this model was loaded from it, so its vision and audio weights can no "
                "longer be read. Save the LoRA adapter, which does not need them, restore the checkpoint and load both again. "
                "UNSLOTH_MLX_READ_MEDIA_WEIGHTS=1 reads them at load."
            )
    for module in modules:
        _eval_in_chunks(module.parameters())


@lru_cache(maxsize=None)
def _reads_when_called(native):
    def call(self, *args, **kwargs):
        if not self.__dict__.get("_unsloth_weights_read"):
            _read_modules([self], self._unsloth_unread_files)
            object.__setattr__(self, "_unsloth_weights_read", True)
        if type(self) is reading:  # a subclass put on it since stays
            self.__class__ = native
            return self(*args, **kwargs)
        return native.__call__(self, *args, **kwargs)

    reading = type(native.__name__, (native,), {
        "__call__": call, "__module__": native.__module__, "__qualname__": native.__qualname__,
        "_unsloth_reads_when_called": native,
    })
    return reading


def _used_as_a_whole(model, name) -> bool:
    """False if the model's code runs parts of `name` or hands it on: nothing would then read its weights."""
    child = model[name]
    for module in {cls.__module__ for cls in type(model).__mro__ if not cls.__module__.startswith(("mlx.", "builtins"))}:
        try:
            source = inspect.getsource(sys.modules[module])
        except (KeyError, OSError, TypeError):
            return False
        for use in re.finditer(rf"\bself\.{name}\b((?:\.\w+)*)(\s*\(|\s*=(?!=)|\s+is\b)?", source):
            path, whole = use.groups()
            if not path and whole or path == ".sanitize":
                continue
            value = child
            for attribute in path.split(".")[1:]:
                value = getattr(value, attribute, None)
            if value is None or callable(value) or isinstance(value, (dict, list, tuple)) or hasattr(value, "astype"):
                return False
    return True


def _leave_media_weights_unread(model, model_dir=None, text_only=True) -> None:
    """Keep modules text never runs as lazy arrays; the checkpoint must stay readable until their first call."""
    from .utils import _vlm_file_identity

    if getattr(model, "language_model", None) is None:
        return
    # LoRA, DoRA and exports match the exact class of a plain nn.Linear projector, so it keeps that and is read at load.
    plain = lambda child: type(child).__module__.startswith("mlx.")
    shared = {id(module) for module in model.language_model.modules()}
    model._unsloth_unread_modules = frozenset(  # a tuple would become part of the module's state
        name for name, child in model.children().items()
        if name != "language_model" and callable(getattr(child, "modules", None))
        and not any(id(module) in shared for module in child.modules())
        and (text_only or not plain(child) and _used_as_a_whole(model, name)))
    model._unsloth_unread_files = frozenset(
        (os.path.realpath(path), _vlm_file_identity(path)) for path in (Path(model_dir).glob("*.safetensors") if model_dir else ()))
    for name in model._unsloth_unread_modules:
        if callable(getattr(type(model[name]), "__call__", None)) and not plain(model[name]):
            model[name].__class__ = _reads_when_called(type(model[name]))
            object.__setattr__(model[name], "_unsloth_unread_files", model._unsloth_unread_files)


def _leave_ngram_tables_unread(model, model_dir) -> None:
    from .batch_rows import leave_ngram_tables

    if model_dir:
        model._unsloth_unread_tables = leave_ngram_tables(model, model_dir)


def read_unread_weights(model) -> None:
    _read_unread_media(model)
    if getattr(model, "_unsloth_unread_tables", ()):
        from .batch_rows import read_ngram_tables

        read_ngram_tables(model)


def _read_unread_media(model) -> None:
    unread = getattr(model, "_unsloth_unread_modules", ())
    if not unread:
        return
    _read_modules([model[name] for name in unread], getattr(model, "_unsloth_unread_files", ()))
    for name in unread:
        model[name].__class__ = vars(type(model[name])).get("_unsloth_reads_when_called", type(model[name]))
        object.__setattr__(model[name], "_unsloth_weights_read", True)  # a subclass put on it since still asks
    model._unsloth_unread_modules = frozenset()


def read_trained_weights(model, batch=None) -> None:
    """Read the unread modules when one of them trains (LoRA on a vision tower) or `batch` brings images or clips."""
    from mlx.utils import tree_flatten

    from .utils import _VLM_RAGGED_MEDIA_PAYLOAD_KEYS

    unread = getattr(model, "_unsloth_unread_modules", ())
    media = isinstance(batch, dict) and any(batch.get(key) is not None for key in _VLM_RAGGED_MEDIA_PAYLOAD_KEYS)
    if media or any(tree_flatten(model[name].trainable_parameters()) for name in unread):
        _read_unread_media(model)


def _resident_parameters(model):
    """Skips tables mlx-vlm reads from disk by row, and modules left unread at load."""
    from mlx.utils import tree_flatten

    mapped = tuple(path + "." for path, module in model.named_modules() if type(module).__name__ == "OffloadedEngramEmbedding")
    mapped += tuple(name + "." for name in getattr(model, "_unsloth_unread_modules", ()))
    mapped += tuple(path + "." for path in getattr(model, "_unsloth_unread_tables", ()))
    if not mapped:
        return model.parameters()
    return [value for name, value in tree_flatten(model.parameters()) if not name.startswith(mapped)]


_EVAL_CHUNK_BYTES = 256 << 20


def _eval_in_chunks(tree):
    """One eval over a whole cold-cache model can outlast Apple's command-buffer watchdog."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from .generate import shared_wired_limit
    from .offload import hold_ram_fills

    with shared_wired_limit(), hold_ram_fills():
        chunk, size = [], 0
        for _, value in tree_flatten(tree):
            if chunk and size + value.nbytes > _EVAL_CHUNK_BYTES:
                mx.eval(chunk)
                chunk, size = [], 0
            chunk.append(value)
            size += value.nbytes
        mx.eval(chunk)


def _materialize_weights(model):
    """Left mapped, the first GPU kernel to touch a weight can stall long enough for Apple's watchdog to kill the process's queue."""
    if os.environ.get(_LAZY_WEIGHTS_ENV, "").strip().lower() in ("1", "true", "yes", "on"):
        return

    try:
        _eval_in_chunks(_resident_parameters(model))
    except Exception as error:
        # Not fatal for an unreadable weight, which stays lazy; a Metal failure has already lost the GPU queue.
        print(f"Unsloth: Could not read {type(model).__name__} weights at load time: {error}")


def _evaluate_quantized_modules(model, sources):
    """Read each module's source weights first: a pending read keeps the GPU command buffer waiting on disk."""
    import mlx.core as mx

    from .batch_rows import tables_over_the_buffer_limit

    quantized = dict(model.named_modules())
    for path in tables_over_the_buffer_limit(model):  # stay in the checkpoint
        sources.pop(path, None)
    for path in list(sources):
        _materialize_weights(sources.pop(path))
        target = quantized.get(path)
        if target is not None:
            mx.eval(target.parameters())


_LOAD_SCRATCH_DIRS = contextvars.ContextVar("unsloth_mlx_load_scratch_dirs", default=None)


def _remove_scratch_dirs_on_error(load):
    """A failed (and caught) load must not leave its dequantized checkpoint behind until exit."""
    @wraps(load)
    def wrapper(*args, **kwargs):
        dirs = []
        token = _LOAD_SCRATCH_DIRS.set(dirs)
        try:
            return load(*args, **kwargs)
        except BaseException:
            for path in dirs:
                shutil.rmtree(path, ignore_errors=True)
            raise
        finally:
            _LOAD_SCRATCH_DIRS.reset(token)
    return wrapper


def _finish_load(model, tokenizer):
    """The single exit from a load, so the patch installs after the runtimes the load imports."""
    install_quantized_attention()
    install_fused_attention()
    # Here rather than in get_peft_model: the trainer and callers freeze loaded models too.
    _fix_missing_no_grad(model)
    # A call, not an if: tests/test_mlx_attention_metal.py keeps this body straight-line so the attention patch above can never sit behind a branch.
    _freeze_text_only_full_finetune(model)
    _freeze_integer_leaves(model)
    _fix_full_finetune_modality_weights(model)
    _materialize_weights(model)
    _stamp_remote_code_trust(model)
    return model, tokenizer


def _stamp_remote_code_trust(model):
    """Record trust_remote_code=True on the model so the GGUF converter honours the same decision."""
    if _MLX_MODEL_FILE_TRUST.get():
        try:
            model._unsloth_trust_remote_code = True
        except Exception:
            pass


def _warn_block_swap(kwargs):
    # block_swap_layers is the original name of offload_layers; drop both.
    requested = [kwargs.pop("offload_layers", 0), kwargs.pop("block_swap_layers", 0)]
    if any(requested):
        print("Unsloth: offload_layers has no effect on Apple Silicon; "
              "unified memory has no separate RAM to offload to.")


class FastMLXModel:
    """MLX loader for Apple Silicon mirroring the unsloth GPU API."""

    @staticmethod
    @_scoped_mlx_model_file_trust
    @_remove_scratch_dirs_on_error
    def from_pretrained(
        model_name="mlx-community/Llama-3.2-1B-Instruct-4bit",
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
        load_in_8bit=False,
        load_in_16bit=False,
        load_in_fp8=False,
        load_in_mxfp4=False,
        load_in_nvfp4=False,
        full_finetuning=False,
        token=None,
        trust_remote_code=False,
        text_only=None,
        patch_mode="patched",
        revision=None,
        random_state=3407,
        float32_mixed_precision=None,
        pipeline_group=None,
        tensor_group=None,
        offload=None,
        drop_vision_weights=False,
        **kwargs,  # Accept and ignore GPU-only kwargs
    ):
        """Load a model via mlx-lm (text) or mlx-vlm (vision) on Apple Silicon.

        Args:
            model_name: Any HuggingFace repo name.
            max_seq_length: Maximum sequence length for training.
            dtype: Target floating-point dtype. ``None`` (default) loads
                floating weights in bfloat16 (float16 on M1/M2), like Unsloth's
                CUDA default, so a float32 checkpoint is cast down and a notice
                says so; pass ``"float32"`` to keep it. Accepts ``"float16"``,
                ``"bfloat16"``, ``"float32"`` or the corresponding ``mx.*``
                constants.
                Quantized integer weights are preserved regardless. On M1/M2,
                bf16 is emulated and ~40-70%% slower in prefill — fp16 is
                recommended on those chips.
            load_in_4bit: Accepted for API compat with CUDA unsloth.
            full_finetuning: When True, disable runtime quantization so
                full-precision weights are trainable. MLX mirrors Unsloth Torch
                and upcasts trainable float weights to float32; pass
                ``float32_mixed_precision=False`` to keep native bf16 on
                bf16-capable chips. ``get_peft_model`` becomes a no-op.
            token: HuggingFace token for gated models.
            text_only: Loading mode:
                None  — auto-detect from config (default)
                True  — force text-only via mlx-lm
                False — force VLM via mlx-vlm
            pipeline_group: Optional MLX distributed group for pipeline
                parallel text or VLM inference.
            tensor_group: Optional MLX distributed group for tensor parallel
                text or VLM inference.
            offload: Inference only: leave weights in the checkpoint's
                safetensors and read them on demand. ``"off"`` / ``None``
                (default), ``"auto"``, or a fraction in (0, 1] for both parts,
                or ``{"ple": ..., "experts": ...}`` per part (a missing part is
                off). ``"ple"`` is each per-layer embedding table's share read
                by row on lookup; ``"experts"`` is each quantized MoE layer's
                share of experts, the rest held in slots experts are read into
                as tokens route to them (at least ``max(8, top_k)``).
                ``"auto"`` offloads only what the weights and
                ``max_seq_length`` need to fit within the GPU's recommended
                working set, PLE tables first, and warns for each offload it
                turns on; it turns off where offloading cannot apply
                (adapters, runtime quantization, training, distributed loads)
                instead of refusing. A callable decides in place of that rule,
                for a caller that prices loads its own way: called with the
                downloaded checkpoint's directory before any weight is read, it
                returns either of the forms above.
            drop_vision_weights: For text-only inference and LoRA training,
                on a checkpoint that loads through mlx-vlm: never read the
                vision tower and projector, so the model reads no images, trains
                and saves only language-model LoRA adapters (which reload onto
                the full base), and cannot be saved whole or fully fine-tuned.
                Kept when the text path turns out to need them;
                ``model._unsloth_vision_freed`` holds the bytes left unread.

        Reloading a saved LoRA/DoRA adapter directory returns a model whose
        base is frozen and whose adapter parameters are trainable, so it can be
        passed straight to a new ``MLXTrainer`` to warm-start continued training
        with a fresh optimizer and schedule. The reload restores the trainable
        set the checkpoint recorded, not the adapter-only set of a fresh
        ``get_peft_model``: a directory written by ``save_trainable_adapters``
        also holds the non-adapter tensors that were trainable at save time
        (embeddings, the head, a projector, biases or norms), and those come
        back trainable too. Freeze them again after loading if the continued
        run should train the adapters alone.
        """
        _warn_block_swap(kwargs)
        _coerce_list_extra_special_tokens()
        patch_tokenizers_backend_class()
        patch_named_tokenizers_from_transformers_5()
        _mlx_active_distributed_groups(pipeline_group, tensor_group)
        from .offload import offload_setting
        offload = _settle_offload(
            offload_setting(offload),
            full_finetuning or _mlx_distributed_requested(pipeline_group, tensor_group),
            "Unsloth: offload is for single-process inference and cannot be combined with "
            "full_finetuning or distributed loading.",
        )

        model_name, revision, _bnb_remapped_from = _remap_unsloth_bnb_hub_id_for_mlx(
            model_name, revision
        )
        if _bnb_remapped_from is not None:
            print(
                f"Unsloth: mlx-lm cannot load bitsandbytes 4-bit weights; "
                f"loading base '{model_name}' and applying MLX 4-bit "
                f"quantization instead of '{_bnb_remapped_from}'."
            )
        if full_finetuning and (
            load_in_4bit or load_in_8bit or load_in_fp8
            or load_in_mxfp4 or load_in_nvfp4
        ):
            print(
                "Unsloth: full_finetuning=True — disabling quantized loads "
                "(quantized weights cannot be trained directly)."
            )
            load_in_4bit = False
            load_in_8bit = False
            load_in_fp8 = False
            load_in_mxfp4 = False
            load_in_nvfp4 = False
            load_in_16bit = True
        import mlx.core as mx
        chip = mx.device_info(mx.gpu).get("device_name", "") or ""
        bf16_supported = not chip.startswith(("Apple M1", "Apple M2"))
        target_dtype = None
        # "auto" is not a dtype, so the default below applies.
        torch_dtype = kwargs.pop("torch_dtype", None)
        if dtype is None and torch_dtype != "auto":
            dtype = torch_dtype
        if dtype is None:
            target_dtype = mx.bfloat16 if bf16_supported else mx.float16
        else:
            target_dtype = _mlx_dtype(dtype)
            if target_dtype is None:
                raise ValueError(
                    f"Unsloth: Unsupported dtype {dtype!r}. "
                    f"Use 'float16', 'bfloat16', or 'float32'."
                )
            if target_dtype == mx.bfloat16 and not bf16_supported:
                warnings.warn(
                    f"Unsloth: {chip} lacks native bf16 GPU support — "
                    f"bf16 will be emulated (~40-70%% slower prefill). "
                    f"Pass dtype='float16' on M1/M2.",
                    stacklevel=2,
                )
        if full_finetuning:
            original_target_dtype = target_dtype
            target_dtype, using_float32_full_ft = _resolve_full_finetune_dtype(
                target_dtype,
                float32_mixed_precision,
                mx,
            )
            if not using_float32_full_ft:
                print(
                    "Unsloth: Using bfloat16 MLX full finetuning. "
                    "This reduces memory but can differ from Unsloth Torch's "
                    "float32_mixed_precision=True path."
                )
            else:
                if original_target_dtype != mx.float32:
                    print(
                        "Unsloth: Using float32 MLX full finetuning to match "
                        "Unsloth Torch's explicit float32_mixed_precision=True "
                        "path."
                    )
        try:
            from mlx_lm import load as mlx_load
        except ImportError:
            raise ImportError(
                "Unsloth: mlx-lm is required for Apple Silicon. "
                "Install via: pip install unsloth-zoo[mlx]"
            )

        from .utils import apply_gelu_approx_finite_grad
        apply_gelu_approx_finite_grad()

        chat_template = kwargs.pop("chat_template", None)
        adapter_dir = kwargs.pop("_adapter_dir", None)
        patch_mode = normalize_mlx_patch_mode(kwargs.pop("patch_mode", patch_mode))
        q_bits = kwargs.pop("q_bits", None)
        q_group_size = kwargs.pop("q_group_size", None)
        q_mode = kwargs.pop("q_mode", None)
        mlx_quantization_config = kwargs.pop("mlx_quantization_config", None)
        quantization_config = kwargs.pop("quantization_config", None)
        caller_supplied_quant_config = (
            mlx_quantization_config is not None
            or quantization_config is not None
            or q_bits is not None
            or q_group_size is not None
            or q_mode is not None
            or load_in_8bit
            or load_in_fp8
            or load_in_mxfp4
            or load_in_nvfp4
        )
        quant_predicate = kwargs.pop("quant_predicate", None)
        quantize_modules = kwargs.pop(
            "quantize_modules",
            kwargs.pop("modules_to_quantize", kwargs.pop("mlx_quantize_modules", None)),
        )
        force_requantize = bool(kwargs.pop("force_requantize", False))
        quantize_embeddings = bool(kwargs.pop("quantize_embeddings", False))
        quantization_spec = _resolve_mlx_quantization_spec(
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
            load_in_16bit=load_in_16bit,
            load_in_fp8=load_in_fp8,
            load_in_mxfp4=load_in_mxfp4,
            load_in_nvfp4=load_in_nvfp4,
            full_finetuning=full_finetuning,
            q_bits=q_bits,
            q_group_size=q_group_size,
            q_mode=q_mode,
            mlx_quantization_config=mlx_quantization_config,
            quantization_config=quantization_config,
            quant_predicate=quant_predicate,
            quantize_modules=quantize_modules,
            force_requantize=force_requantize,
            quantize_embeddings=quantize_embeddings,
        )
        distributed_requested = _mlx_distributed_requested(pipeline_group, tensor_group)

        # Seed mlx random state so construction-time randomness (e.g. runtime quant layer init) is reproducible.
        _seed_mlx_random_state(random_state)

        # Adapter dirs may lack config.json, but the adapter branch still needs local_path.
        local_path = None
        original_local_path = None
        vlm_config_override_data = None
        try:
            with _temporary_hf_token_env(token):
                config_allow_patterns = None
                if distributed_requested:
                    config_allow_patterns = _mlx_lm_metadata_allow_patterns()
                local_path = str(
                    _mlx_download(
                        model_name,
                        revision=revision,
                        allow_patterns=config_allow_patterns,
                    )
                )
                if not distributed_requested:
                    local_path = _download_missing_index_shards(
                        model_name, local_path, revision, _mlx_download,
                    )
                original_local_path = local_path
        except Exception as error:
            if distributed_requested or getattr(error, "_unsloth_offline_cache_miss", False):
                raise
            local_path = None

        config_data = {}
        if local_path:
            config_path = os.path.join(local_path, "config.json")
            if os.path.exists(config_path):
                try:
                    with open(config_path, "r") as f:
                        config_data = json.load(f)
                except (json.JSONDecodeError, KeyError):
                    config_data = {}
            else:
                config_data = _mistral5_params_config(local_path)
            original_local_path = local_path
            patched_config_data = _mlx_vlm_config_override_data(config_data)
            if patched_config_data is not None:
                config_data = patched_config_data
                vlm_config_override_data = dict(config_data)
        # Before any routing below: an aliased family resolves to mlx-vlm only once its alias is installed.
        _ensure_mlx_vlm_family_alias(config_data.get("model_type", ""))

        # MLX cannot read bitsandbytes NF4 weights: dequantize first if bitsandbytes is importable, else raise an error.
        _existing_quant = _get_existing_mlx_quantization(config_data)
        # An adapter dir may carry a bnb base's config.json but must take the adapter branch.
        _is_adapter_dir = bool(local_path) and os.path.exists(
            os.path.join(local_path, "adapter_config.json")
        )
        _is_bnb_checkpoint = (
            not _is_adapter_dir
            and isinstance(_existing_quant, dict)
            and _existing_quant.get("quant_method") == "bitsandbytes"
        )
        offload = _settle_offload(
            offload, _is_adapter_dir or _is_bnb_checkpoint,
            "Unsloth: offload reads an MLX checkpoint's own safetensors, so it cannot be used "
            "with a LoRA adapter directory or a bitsandbytes checkpoint.",
        )
        if _is_bnb_checkpoint:
            _suggested = re.sub(
                r"-(?:unsloth-)?bnb-\d+bit$", "", model_name,
            ) or model_name
            _suggestion_line = (
                f"  - Try the non-bnb variant: '{_suggested}'\n"
                if _suggested != model_name
                else "  - Try the non-bnb variant of this model (drop the "
                     "'-bnb-4bit' suffix)\n"
            )
            # DeepSeek-OCR is a VLM that _is_vlm can miss, so its model_type is checked too.
            if _is_vlm(config_data) or _deepseek_ocr_config_model_type(config_data):
                raise ValueError(
                    f"Unsloth: '{model_name}' is a bitsandbytes-quantized VLM, "
                    "which isn't supported on the MLX path yet.\n"
                    f"{_suggestion_line}"
                )
            try:
                _dequant_dir = _dequantize_bnb_to_tempdir(
                    local_path or model_name,
                    token=token,
                    trust_remote_code=trust_remote_code,
                    load_in_8bit=bool(_existing_quant.get("load_in_8bit")),
                )
            except ImportError:
                raise ValueError(
                    f"Unsloth: '{model_name}' is a bitsandbytes-quantized model "
                    "and bitsandbytes is not available to dequantize it on this "
                    "machine.\n"
                    f"{_suggestion_line}"
                    "  - Or install a bitsandbytes build that runs here so "
                    "Unsloth can dequantize and re-quantize via MLX"
                )
            except Exception as _bnb_exc:
                # transformers needs `accelerate` for bnb-4bit loading, but our darwin-arm64 deps exclude it.
                if "accelerate" in str(_bnb_exc).lower():
                    raise ValueError(
                        f"Unsloth: loading the bitsandbytes model '{model_name}' "
                        "requires the `accelerate` package, which isn't installed "
                        "on this machine.\n"
                        "  - Install it with: pip install accelerate\n"
                        "  - Then re-run; Unsloth will dequantize and re-quantize "
                        "via MLX."
                    ) from _bnb_exc
                raise ValueError(
                    f"Unsloth: failed to dequantize the bitsandbytes model "
                    f"'{model_name}' "
                    f"({type(_bnb_exc).__name__}: {_bnb_exc}).\n"
                    f"{_suggestion_line}"
                ) from _bnb_exc
            try:
                model, tokenizer = FastMLXModel.from_pretrained(
                    _dequant_dir,
                    max_seq_length=max_seq_length,
                    dtype=dtype,
                    load_in_4bit=load_in_4bit,
                    load_in_8bit=load_in_8bit,
                    load_in_16bit=load_in_16bit,
                    load_in_fp8=load_in_fp8,
                    load_in_mxfp4=load_in_mxfp4,
                    load_in_nvfp4=load_in_nvfp4,
                    full_finetuning=full_finetuning,
                    token=token,
                    trust_remote_code=trust_remote_code,
                    text_only=text_only,
                    patch_mode=patch_mode,
                    revision=None,
                    random_state=random_state,
                    float32_mixed_precision=float32_mixed_precision,
                    chat_template=chat_template,
                    _adapter_dir=adapter_dir,
                    q_bits=q_bits,
                    q_group_size=q_group_size,
                    q_mode=q_mode,
                    quant_predicate=quant_predicate,
                    quantize_modules=quantize_modules,
                    force_requantize=force_requantize,
                    quantize_embeddings=quantize_embeddings,
                    **(
                        {"mlx_quantization_config": mlx_quantization_config}
                        if mlx_quantization_config is not None
                        else {}
                    ),
                    **(
                        {"quantization_config": quantization_config}
                        if quantization_config is not None
                        else {}
                    ),
                )
                # For merged saves: the checkpoint's own shapes are packed. As an item it would be walked in every compiled step.
                from .hub_names import source_shapes
                object.__setattr__(model, "_unsloth_base_shapes", source_shapes(_dequant_dir))
            finally:
                # MLX has materialized its weights by now, so the fp16 scratch copy (several GB) is no longer needed.
                shutil.rmtree(_dequant_dir, ignore_errors=True)
            model._hf_repo = model_name
            model._src_path = local_path
            model._unsloth_base_revision = revision
            model._unsloth_base_commit_hash = _infer_snapshot_commit(local_path)
            return _finish_load(model, tokenizer)

        dequant_temp_dir = None
        # Original identity when the load is rerouted through a dequant temp dir.
        _prequant_src_path = None
        _prequant_model_name = None
        hf_prequant_method, hf_prequant_config = _detect_hf_prequant_method(config_data)
        # Adapter dirs carry the base config.json but no packed weights.
        if hf_prequant_method is not None and not _is_adapter_dir:
            if local_path is None:
                raise FileNotFoundError(
                    f"Unsloth: could not resolve local files for "
                    f"{hf_prequant_method.upper()} model '{model_name}'."
                )
            # The mlx-vlm branch never restores the repo or removes the scratch dir.
            if _routes_to_mlx_vlm(config_data, config_data.get("model_type", ""), text_only):
                raise NotImplementedError(
                    f"Unsloth: {hf_prequant_method.upper()} runtime dequant is not "
                    "yet supported for models MLX loads through mlx-vlm (vision "
                    "models and mlx-vlm-only architectures). Load an unquantized base instead."
                )
            if hf_prequant_method == "awq" and not _awq_quant_config_is_gemm(
                hf_prequant_config
            ):
                _awq_version = str(
                    (hf_prequant_config or {}).get("version", "")
                ).strip()
                raise NotImplementedError(
                    f"Unsloth: '{model_name}' is an AWQ checkpoint packed with the "
                    f"'{_awq_version or 'unknown'}' layout, which is not supported "
                    "on the MLX path. Only the standard AutoAWQ GEMM layout can be "
                    "loaded (mlx-lm's native loader and the local dequant both "
                    "assume the GEMM packing). Re-quantize with version=\"GEMM\" or "
                    "load an unquantized base for LoRA."
                )
            # Dense / full-finetuning needs trainable fp16 weights, not mlx-lm's quantized base.
            _force_dense_dequant = not quantization_spec.enabled
            _experts_need_dense = _packed_experts_need_dense(local_path, config_data, hf_prequant_method)
            if _force_dense_dequant or _experts_need_dense or _mlx_lm_would_reject_prequant(
                hf_prequant_method, hf_prequant_config
            ):
                if distributed_requested:
                    raise NotImplementedError(
                        f"Unsloth: distributed MLX loading of the "
                        f"{hf_prequant_method.upper()} checkpoint '{model_name}' "
                        "is not supported: it must be dequantized to fp16 first "
                        "and the metadata-only distributed snapshot ships no "
                        "packed weights. Convert it with mlx_lm.convert to an MLX "
                        "checkpoint before distributed loading."
                    )
                # A plain 4-bit request keeps GPTQ's own 4-bit codes (lossless MLX affine repack).
                _gptq_affine = (
                    hf_prequant_method == "gptq"
                    and not _experts_need_dense
                    and quantization_spec.source == "load_in_4bit"
                    and quantization_spec.mode == "affine"
                    and quantization_spec.quantize_modules is None
                    and not quantization_spec.has_callable_predicate
                    and not quantization_spec.force_requantize
                )
                _prequant_src_path = local_path
                _prequant_model_name = model_name
                dequant_dir, config_data = _materialize_dequantized_hf_checkpoint(
                    _prequant_src_path, config_data, hf_prequant_method, hf_prequant_config,
                    mlx_affine=_gptq_affine,
                )
                # Registered before any warning: warnings-as-errors must still clean it up.
                _scratch = _LOAD_SCRATCH_DIRS.get()
                if _scratch is not None:
                    _scratch.append(dequant_dir)
                if "quantization" in config_data:
                    print(
                        f"Unsloth: '{model_name}' is a GPTQ checkpoint; repacked its "
                        "4-bit weights losslessly as MLX affine."
                    )
                else:
                    _reason = (
                        "a dense / 16-bit / full-finetuning load was requested"
                        if _force_dense_dequant
                        else "mlx-lm cannot load it natively (act-order g_idx, "
                             "full-group AWQ or packed experts)"
                    )
                    warnings.warn(
                        f"Unsloth: '{model_name}' is a {hf_prequant_method.upper()} "
                        f"pre-quantized checkpoint and {_reason}; dequantized it to "
                        "fp16 for MLX (a LoRA base is re-quantized to MLX affine).",
                        stacklevel=2,
                    )
                local_path = dequant_dir
                model_name = dequant_dir
                dequant_temp_dir = dequant_dir
            else:
                print(
                    f"Unsloth: '{model_name}' is a standard "
                    f"{hf_prequant_method.upper()} checkpoint; loading natively "
                    "via mlx-lm."
                )
        else:
            _other_quant = (
                config_data.get("quantization_config")
                if isinstance(config_data, dict) else None
            )
            if isinstance(_other_quant, dict):
                _other_method = str(_other_quant.get("quant_method", "")).lower()
                if _other_method in _HF_UNSUPPORTED_PACKED_METHODS:
                    raise NotImplementedError(
                        f"Unsloth: '{model_name}' uses '{_other_method}' "
                        "quantization, which is not supported on the MLX path. "
                        "Supported pre-quantized formats are GPTQ and AWQ "
                        "(dequantized to MLX affine for LoRA); otherwise load an "
                        "unquantized or MLX-quantized checkpoint."
                    )

        if full_finetuning and _get_existing_mlx_quantization(config_data):
            raise ValueError(
                f"Unsloth: full_finetuning=True was requested against "
                f"'{model_name}', which is a pre-quantized repo. The "
                "quantized weights on disk cannot be trained directly: our "
                "CCE backward zeros the weight gradient for quantized "
                "linears, so full FT would silently update only the "
                "non-quantized params (LayerNorms, biases) and leave every "
                "quantized linear unchanged. Either:\n"
                "  - load the unquantized base (drop the '-4bit' / '-8bit' "
                "suffix from the repo name) for full fine-tuning, or\n"
                "  - keep this quantized base and use LoRA "
                "(full_finetuning=False, the default) which trains only the "
                "adapter matrices."
            )

        adapter_cfg_path = os.path.join(local_path, "adapter_config.json") if local_path else None
        adapter_cfg = None
        caller_picks_quantization = False  # a PEFT LoRA without a saved recipe, or with one the caller overrides
        if adapter_cfg_path and os.path.exists(adapter_cfg_path):
            try:
                with open(adapter_cfg_path, "r") as f:
                    adapter_cfg = json.load(f)
                # The latest save wrote the config: native (fine_tune_type) wins over a stale PEFT file.
                if "fine_tune_type" not in adapter_cfg and (os.path.exists(
                    os.path.join(local_path, "adapter_model.safetensors")
                ) or os.path.exists(
                    os.path.join(
                        local_path, "adapter_model.safetensors.index.json"
                    )
                )):
                    from .utils import (
                        detect_adapter_format,
                        normalize_peft_adapter_config,
                    )
                    adapter_cfg = normalize_peft_adapter_config(
                        adapter_cfg, adapter_dir=local_path,
                    )
                    detect_adapter_format(local_path)
                    from .peft_interop import saved_base_quantization
                    caller_picks_quantization = True
                    if _MLX_QUANTIZATION_ARGUMENTS.isdisjoint(_MLX_LOAD_ARGUMENTS.get()):
                        recipe = saved_base_quantization(local_path)
                        if recipe is not None:
                            adapter_cfg.update(recipe)
                            caller_picks_quantization = False
                    if full_finetuning:
                        raise ValueError(
                            "Unsloth MLX: full_finetuning=True cannot be "
                            "combined with importing a PEFT LoRA adapter; "
                            "training the unfrozen base would move weights "
                            "the adapter save does not capture. Load "
                            "without full_finetuning, or merge the adapter "
                            "first."
                        )
                base_model_id = adapter_cfg.get("base_model_name_or_path", "")
                if base_model_id:
                    print(f"Unsloth: Detected LoRA adapter, loading base model '{base_model_id}'...")
                    active_pipeline_group, active_tensor_group = _mlx_active_distributed_groups(
                        pipeline_group,
                        tensor_group,
                    )
                    if active_pipeline_group is not None or active_tensor_group is not None:
                        raise ValueError(
                            "Unsloth: MLX distributed loading for LoRA adapter "
                            "repos is not supported yet. Merge/export the adapter "
                            "into an MLX model before distributed inference."
                        )
                    adapter_quant_policy = adapter_cfg.get("base_quantization_policy") or {}
                    adapter_quant_map = (
                        adapter_cfg.get("base_resolved_quantization_map")
                        or adapter_cfg.get("base_quantization_map")
                    )
                    adapter_base_revision = _adapter_base_revision(adapter_cfg)
                    # Remap here so the recursive load, metadata download and _hf_repo all use one base repo.
                    base_model_id, adapter_base_revision, _adapter_base_bnb = (
                        _remap_unsloth_bnb_hub_id_for_mlx(base_model_id, adapter_base_revision)
                    )
                    if _adapter_base_bnb is not None:
                        print(
                            f"Unsloth: adapter base '{_adapter_base_bnb}' is bitsandbytes "
                            f"4-bit; loading base '{base_model_id}' for MLX instead."
                        )
                    adapter_requires_runtime_quant = _adapter_needs_runtime_quantization(
                        adapter_cfg,
                        adapter_quant_policy,
                    )
                    adapter_has_quant_metadata = (
                        adapter_quant_policy.get("enabled")
                        or adapter_quant_map
                        or adapter_cfg.get("base_quantization_config") is not None
                    )
                    adapter_mlx_quant_config = None
                    if adapter_has_quant_metadata:
                        if adapter_requires_runtime_quant and adapter_quant_map:
                            adapter_mlx_quant_config = _quant_config_from_resolved_map(
                                adapter_quant_map
                            )
                        if adapter_requires_runtime_quant and adapter_quant_policy.get("has_callable_predicate") and adapter_mlx_quant_config is None:
                            raise ValueError(
                                "Unsloth: This adapter was saved after loading with a "
                                "custom quant_predicate and its resolved quantization "
                                "map cannot be replayed exactly. Reload the matching "
                                "base model with the same quant_predicate and apply the "
                                "adapter manually, or export a standalone merged model."
                            )
                        if full_finetuning or load_in_16bit:
                            raise ValueError(
                                "Unsloth: This adapter was saved against a quantized "
                                "base model. load_in_16bit=True/full_finetuning=True "
                                "would change the adapter base weights; load without "
                                "those overrides or retrain the adapter."
                            )
                        if adapter_requires_runtime_quant and adapter_mlx_quant_config is None:
                            adapter_mlx_quant_config = {
                                "bits": adapter_quant_policy.get("bits"),
                                "group_size": adapter_quant_policy.get("group_size"),
                                "mode": adapter_quant_policy.get("mode"),
                                "quantize_modules": adapter_quant_policy.get("quantize_modules"),
                            }
                        if caller_supplied_quant_config:
                            actual_quant_config = _adapter_actual_quant_config(
                                adapter_cfg, adapter_quant_map
                            )
                            expected_quantize_modules = None
                            if actual_quant_config is not None:
                                expected_quantize_modules = actual_quant_config.get("quantize_modules")
                            elif adapter_mlx_quant_config is not None:
                                expected_quantize_modules = adapter_mlx_quant_config.get("quantize_modules")
                            elif adapter_quant_policy.get("quantize_modules") is not None:
                                expected_quantize_modules = adapter_quant_policy.get("quantize_modules")
                            requested_adapter_config = {
                                "bits": quantization_spec.bits,
                                "group_size": quantization_spec.group_size,
                                "mode": quantization_spec.mode,
                                "quantize_modules": quantization_spec.quantize_modules,
                            }
                            expected_source = (
                                actual_quant_config
                                or adapter_mlx_quant_config
                                or adapter_quant_policy
                            )
                            expected_adapter_config = {
                                "bits": expected_source.get("bits"),
                                "group_size": expected_source.get("group_size"),
                                "mode": expected_source.get("mode"),
                                "quantize_modules": (
                                    tuple(expected_quantize_modules)
                                    if expected_quantize_modules is not None
                                    else None
                                ),
                            }
                            if requested_adapter_config != expected_adapter_config:
                                raise ValueError(
                                    "Unsloth: This adapter was saved with base "
                                    f"quantization {expected_adapter_config!r}, but "
                                    f"the load request resolved to {requested_adapter_config!r}. "
                                    "Use the saved base quantization policy or retrain "
                                    "the adapter for the requested base quantization."
                                )
                    # Without a usable MLX config, a bnb-4bit base must not reload in full precision.
                    if _adapter_base_bnb is not None and adapter_mlx_quant_config is None:
                        adapter_mlx_quant_config = {
                            "bits": 4,
                            "group_size": _MLX_QUANT_MODE_DEFAULTS["affine"][0],
                            "mode": "affine",
                        }
                    _reload_base_load_in_4bit = _adapter_base_prefers_native_prequant(
                        adapter_cfg,
                        adapter_requires_runtime_quant=adapter_requires_runtime_quant,
                        adapter_mlx_quant_config=adapter_mlx_quant_config,
                        adapter_base_is_bnb=_adapter_base_bnb is not None,
                    )
                    # Reload the base via FastMLXModel.from_pretrained: mlx_lm.load is text-only and would break VLM adapters.
                    _base_quant_flags = (
                        {
                            "load_in_4bit": load_in_4bit,
                            "load_in_8bit": load_in_8bit,
                            "load_in_16bit": load_in_16bit,
                            "load_in_fp8": load_in_fp8,
                            "load_in_mxfp4": load_in_mxfp4,
                            "load_in_nvfp4": load_in_nvfp4,
                            **{
                                _qk: _qv
                                for _qk, _qv in (
                                    ("q_bits", q_bits),
                                    ("q_group_size", q_group_size),
                                    ("q_mode", q_mode),
                                    ("mlx_quantization_config", mlx_quantization_config),
                                    ("quantization_config", quantization_config),
                                    ("quant_predicate", quant_predicate),
                                    ("quantize_modules", quantize_modules),
                                )
                                if _qv is not None
                            },
                            **({"force_requantize": True} if force_requantize else {}),
                        }
                        if caller_picks_quantization
                        else {
                            "load_in_4bit": _reload_base_load_in_4bit,
                            "load_in_8bit": False,
                            "load_in_16bit": False,
                            "load_in_fp8": False,
                            "load_in_mxfp4": False,
                            "load_in_nvfp4": False,
                            "quantize_embeddings": bool(adapter_quant_policy.get("quantize_embeddings")),
                        }
                    )
                    if (
                        adapter_mlx_quant_config is not None
                        and caller_picks_quantization
                    ):
                        _caller_quant_override = _peft_import_quant_override(_base_quant_flags)
                        if _caller_quant_override:
                            adapter_mlx_quant_config = None
                        else:
                            _base_quant_flags.pop("mlx_quantization_config", None)
                            _base_quant_flags.pop("quantization_config", None)
                    elif adapter_mlx_quant_config is not None:
                        _base_quant_flags.pop("mlx_quantization_config", None)
                        _base_quant_flags.pop("quantization_config", None)
                    model, tokenizer = FastMLXModel.from_pretrained(
                        base_model_id,
                        max_seq_length=max_seq_length,
                        chat_template=chat_template,
                        _adapter_dir=local_path,
                        dtype=dtype,
                        **_base_quant_flags,
                        full_finetuning=full_finetuning,
                        token=token,
                        trust_remote_code=trust_remote_code,
                        text_only=text_only,
                        patch_mode=patch_mode,
                        revision=adapter_base_revision,
                        random_state=random_state,
                        float32_mixed_precision=float32_mixed_precision,
                        pipeline_group=pipeline_group,
                        tensor_group=tensor_group,
                        **(
                            {"mlx_quantization_config": adapter_mlx_quant_config}
                            if adapter_mlx_quant_config is not None
                            else {}
                        ),
                    )
                    _validate_mlx_adapter_base(model, adapter_cfg)
                    if adapter_cfg.get("_unsloth_peft_import"):
                        from .utils import attach_and_bind_peft_adapter
                        attach_and_bind_peft_adapter(
                            model, local_path, adapter_cfg,
                        )
                        adapter_weights_file = os.path.join(
                            local_path, "adapters.safetensors",
                        )
                    else:
                        _saved_lora_paths = _normalize_mlx_lora_module_paths(
                            adapter_cfg.get("unsloth_mlx_lora_module_paths"),
                        )
                        _fs_prebind = {}
                        _fs_cfg_map = dict(
                            adapter_cfg.get("full_state_modules") or {}
                        )
                        if _fs_cfg_map:
                            from mlx.utils import tree_flatten as _tf
                            _params0 = dict(_tf(model.parameters()))
                            for _p in _fs_cfg_map:
                                for _t in ("weight", "bias"):
                                    _bare_v = _params0.get(f"{_p}.{_t}")
                                    for _k in (
                                        f"{_p}.{_t}",
                                        f"{_p}.embedding.{_t}",
                                        f"{_p}.linear.{_t}",
                                    ):
                                        _v = _params0.get(_k, _bare_v)
                                        if _v is not None:
                                            _fs_prebind[_k] = tuple(_v.shape)
                        adapter_weights_file = os.path.join(local_path, "adapters.safetensors")
                        _tensor_lora_shapes = _saved_mlx_lora_tensor_shapes(
                            adapter_weights_file,
                        )
                        if _saved_lora_paths:
                            _unbacked_paths = sorted(
                                path for path in _saved_lora_paths
                                if set(_tensor_lora_shapes.get(path, ())) != {"a", "b"}
                            )
                            if _unbacked_paths:
                                raise RuntimeError(
                                    "Unsloth MLX: saved LoRA module paths have no "
                                    "complete A/B tensor pair; refusing to load a "
                                    f"partial adapter ({_unbacked_paths[:5]!r})."
                                )
                        else:
                            _validate_pathless_switch_adapter(
                                model,
                                _tensor_lora_shapes,
                                adapter_cfg,
                                adapter_weights_file,
                            )
                        if _saved_lora_paths:
                            if not full_finetuning:
                                model.freeze()
                            _apply_lora_at_paths(
                                model, _saved_lora_paths, adapter_cfg,
                                adapter_weights_file=adapter_weights_file,
                            )
                            _missing_before_load = _warn_missing_adapter_keys(
                                model, adapter_weights_file,
                            )
                            if _missing_before_load:
                                raise RuntimeError(
                                    "Unsloth MLX: saved LoRA tensors are missing "
                                    "or shape-incompatible with the exact module "
                                    "paths; refusing to load a partial adapter "
                                    f"({_missing_before_load[:5]!r})."
                                )
                            model.load_weights(adapter_weights_file, strict=False)
                        else:
                            model = _load_pathless_mlx_adapter(
                                model, local_path, adapter_weights_file,
                                adapter_cfg, full_finetuning,
                            )
                            if os.path.exists(adapter_weights_file):
                                _missing_after_load = _warn_missing_adapter_keys(
                                    model, adapter_weights_file,
                                )
                                if _missing_after_load:
                                    _preview = ", ".join(_missing_after_load[:5])
                                    if len(_missing_after_load) > 5:
                                        _preview += (
                                            f", ... (+{len(_missing_after_load) - 5} more)"
                                        )
                                    raise RuntimeError(
                                        "Unsloth MLX: load_adapters succeeded but "
                                        f"{len(_missing_after_load)} saved LoRA "
                                        "tensor(s) are missing or shape-incompatible "
                                        "with the live module tree "
                                        f"({_preview}). Refusing to return a "
                                        "partially loaded adapter."
                                    )
                    # mlx-lm's load_adapters never freezes the base unlike get_peft_model, so a fresh MLXTrainer would full-finetune it at a LoRA learning rate.
                    if not full_finetuning and not adapter_cfg.get(
                        "_unsloth_peft_import"
                    ):
                        from .utils import iter_mlx_lora_modules
                        _lora_modules = list(iter_mlx_lora_modules(model))
                        if _lora_modules:
                            model.freeze()
                            model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
                            # Unfreeze `m` per DoRA module so an unrelated base parameter named `m` is never unfrozen.
                            for _lora_name, _lora_module in _lora_modules:
                                if type(_lora_module).__name__.startswith("DoRA"):
                                    _lora_module.unfreeze(keys=["m"], recurse=False)
                    # Restore saved non-adapter trainables only after the freeze above, which would undo them.
                    if os.path.exists(adapter_weights_file):
                        _unfreeze_saved_mlx_non_adapter_parameters(
                            model, adapter_weights_file,
                        )
                    if adapter_cfg.get("unsloth_peft_converted"):
                        model._unsloth_peft_converted = True
                    _fs_map = dict(adapter_cfg.get("full_state_modules") or {})
                    if _fs_map and not adapter_cfg.get("_unsloth_peft_import"):
                        from .utils import _mark_full_state_modules
                        _mark_full_state_modules(
                            model, _fs_map, adapter_weights_file,
                            expected_shapes=_fs_prebind,
                            trainable_paths=adapter_cfg.get(
                                "full_state_trainable"
                            ),
                        )
                    model = _eval_mlx_model_after_adapter_reload(model)
                    loaded_model_config = getattr(model, "_config", None)
                    is_vlm_model = bool(getattr(model, "_is_vlm_model", False))
                    processor = getattr(model, "_processor", None)

                    with _temporary_hf_token_env(token):
                        base_allow_patterns = None
                        if _mlx_distributed_requested(pipeline_group, tensor_group):
                            base_allow_patterns = _mlx_lm_metadata_allow_patterns()
                        base_local = str(
                            _mlx_download(
                                base_model_id,
                                revision=adapter_base_revision,
                                allow_patterns=base_allow_patterns,
                            )
                        )
                    base_config_path = os.path.join(base_local, "config.json")
                    if os.path.exists(base_config_path):
                        with open(base_config_path, "r") as f:
                            config_data = json.load(f)
                    if loaded_model_config is not None:
                        model._config = loaded_model_config
                    else:
                        model._config = config_data
                    model._hf_repo = base_model_id
                    model._src_path = base_local
                    model._unsloth_base_revision = adapter_base_revision
                    model._unsloth_base_commit_hash = (
                        # The adapter's base_model_commit_hash may not exist in the remapped repo.
                        _infer_snapshot_commit(base_local)
                        if _adapter_base_bnb is not None
                        else (
                            adapter_cfg.get("base_model_commit_hash")
                            or _infer_snapshot_commit(base_local)
                        )
                    )
                    model._is_vlm_model = is_vlm_model
                    if processor is not None:
                        model._processor = processor
                    model.max_seq_length = max_seq_length
                    model._unsloth_full_finetuning = bool(full_finetuning)
                    if adapter_quant_policy:
                        model._unsloth_quantization_policy = adapter_quant_policy
                        model._unsloth_quantization_config = adapter_cfg.get(
                            "base_quantization_config"
                        )
                        model._unsloth_quantized_source = adapter_cfg.get(
                            "base_quantized_source"
                        )
                    _patch_mlx_saving(model, tokenizer)
                    return _finish_load(model, tokenizer)
            except Exception as e:
                # Preserve Unsloth-tagged Value/Import/RuntimeError so adapter-config failures are not swallowed into the base-model fallback.
                _msg = str(e)
                _is_unsloth = (
                    "Unsloth:" in _msg or "Unsloth MLX:" in _msg
                )
                if _is_unsloth and isinstance(
                    e, (ValueError, ImportError, RuntimeError)
                ):
                    raise
                # Preserve the Unsloth MLX RuntimeError from _apply_lora_at_paths.
                if isinstance(e, RuntimeError) and "Unsloth MLX:" in str(e):
                    raise
                # If a LoRA/DoRA artifact was declared, refuse the base-model fallback for any other exception.
                _is_lora_adapter = False
                if isinstance(adapter_cfg, dict):
                    _peft_type = str(adapter_cfg.get("peft_type", "")).upper()
                    _ft_type = str(adapter_cfg.get("fine_tune_type", "")).lower()
                    _is_lora_adapter = (
                        _peft_type == "LORA"
                        or _ft_type in {"lora", "dora"}
                    )
                if _is_lora_adapter:
                    raise RuntimeError(
                        "Unsloth MLX: failed to load the LoRA adapter declared "
                        f"in adapter_config.json ({type(e).__name__}: {e}); "
                        "refusing to silently fall back to a base model load."
                    ) from e
                print(f"Unsloth: LoRA adapter detection failed ({e}), falling back to standard load.")

        model_type = config_data.get("model_type", "")
        _ensure_qwen4_mlx_lm_layout(model_type)
        _keep_qwen4_ngram_tables_resident(model_type)

        is_vlm = False
        force_vlm_text_path = bool(
            text_only is True and _prefer_vlm_loader_for_text(config_data, model_type)
            or text_only is not False and _mlx_vlm_only_text_model(config_data, model_type)
        )

        mlx_lm_vision = _mlx_lm_serves_images(config_data, model_type)
        mlx_lm_images = (
            text_only is not True and mlx_lm_vision
            and _resolve_mlx_vlm_model_class(model_type) is None
        )

        detached_vision = {}
        if force_vlm_text_path:
            is_vlm = True
        elif text_only is True or mlx_lm_images:
            is_vlm = False
        elif text_only is False:
            is_vlm = True
        else:
            is_vlm = _is_vlm(config_data)
        drop_vision = bool(drop_vision_weights and is_vlm)
        leave_media = (
            is_vlm and text_only is not False and not drop_vision and not full_finetuning and not distributed_requested
            and os.environ.get("UNSLOTH_MLX_READ_MEDIA_WEIGHTS", "0") != "1"
        )

        extra_kwargs = {"trust_remote_code": bool(trust_remote_code)}
        if token:
            extra_kwargs["token"] = token

        if is_vlm:
            # VLM path via mlx-vlm
            try:
                from mlx_vlm import load as vlm_load
            except ImportError:
                raise ImportError(
                    "Unsloth: mlx-vlm is required for Vision Language Models. "
                    "Install via: pip install mlx-vlm\n"
                    "Or pass text_only=True to load as text-only via mlx-lm."
                )
            filled_config_data = _mlx_vlm_rope_backfill(model_name, config_data)
            if filled_config_data is not config_data:
                config_data = filled_config_data
                vlm_config_override_data = dict(config_data)
            vlm_load = _bind_mlx_vlm_processor_loader(
                vlm_load,
                allow_remote_code=trust_remote_code,
            )

            if text_only is False and not _is_vlm(config_data):
                warnings.warn(
                    f"text_only=False but '{model_name}' does not appear to be a VLM. "
                    f"Attempting mlx_vlm.load() anyway — this may fail.",
                    stacklevel=2,
                )

            if patch_mode == "patched":
                install_mlx_compile_patches()
            _ensure_vlm_processor_inputs_patched()
            _ensure_vlm_prompt_utils_patched()
            _ensure_exact_verify_sums_promoted()
            _ensure_verify_qk_norm_matches_decode()
            _ensure_xing4_0_sliced_hyper_connection_base(model_type)
            _ensure_mistral4_yarn_scale(config_data)
            _ensure_mistral5_gradients(model_type)
            _ensure_deepseek_v4_causal_pools(model_type)
            if model_type == "falcon_h1" and (falcon_h1 := _resolve_mlx_vlm_model_class(model_type)):
                _ensure_falcon_h1_key_multiplier(falcon_h1)
            _ensure_minicpmo_mlx_sanitize(model_type)
            _ensure_minicpmv4_7_text_positions(model_type)
            _ensure_audio_conv_sanitize(model_type)
            _ensure_qwen3_omni_audio_per_clip(model_type)
            _ensure_deepseek_v4_pool_overlap(model_type)
            _ensure_omlx_layout(model_type)
            _ensure_native_vlm_weight_names(model_type)
            if model_type == "gpt_oss":
                _ensure_gpt_oss_yarn_range(_resolve_mlx_vlm_model_class(model_type))
            _ensure_vlm_checkpoint_quantization()
            from .generate import install_overlapped_prefill

            install_overlapped_prefill()

            quant_state = _ensure_quantization_compatible(
                config_data, quantization_spec, model_name,
            )
            want_runtime_quant = quantization_spec.enabled and quant_state != "compatible"
            quantization_spec, want_runtime_quant = _resolve_distributed_runtime_quantization(
                model_name,
                quantization_spec,
                distributed_requested=distributed_requested,
                want_runtime_quant=want_runtime_quant,
            )

            if quantization_spec.enabled and quant_state == "compatible":
                warnings.warn(
                    f"Unsloth: '{model_name}' is already quantized — "
                    "using existing compatible MLX quantization.",
                    stacklevel=2,
                )
            offload = _settle_offload(offload, want_runtime_quant, _OFFLOAD_RUNTIME_QUANT)

            if want_runtime_quant:
                import mlx.core as mx
                from mlx_vlm.utils import load_config as _vlm_load_config
                _patch_deepseek_ocr_transformers_import_compat(model_type)
            from .utils import (
                normalize_mlx_chat_template,
                normalize_vlm_processor_chat_template,
            )

            vlm_config_view_owner = None
            if local_path and not distributed_requested:
                local_path, config_data = _materialize_mlx_vlm_config_override(
                    local_path,
                    config_data,
                    normalize_tokenizer_config=True,
                )
                vlm_config_view_owner = _MLXVLMConfigViewOwner(
                    local_path,
                    original_local_path,
                )

            load_streams = _any_thread_streams() if leave_media else []

            def _run_with_vlm_config_view(operation, *args, **kwargs):
                with _default_streams(load_streams):
                    if vlm_config_view_owner is None:
                        return operation(*args, **kwargs)
                    return vlm_config_view_owner.call(operation, *args, **kwargs)

            _patch_torch_free_image_processor_lookup()
            if want_runtime_quant:
                print(f"Unsloth: Loading {model_name} via mlx-vlm (VLM, "
                      f"runtime {quantization_spec.bits}-bit {quantization_spec.mode} quantization)...")
                vlm_load_target = local_path or model_name
                with _temporary_hf_token_env(token):
                    try:
                        model, processor = _run_with_vlm_config_view(
                            vlm_load,
                            vlm_load_target,
                            lazy=True,
                            revision=revision,
                            **extra_kwargs,
                        )
                    except TypeError as error:
                        # Bypasses the extra-weight filter's guard.
                        _raise_if_incomplete_mlx_config(
                            model_name, model_type, str(error), error,
                            library="mlx-vlm",
                        )
                        raise
                    except ValueError as error:
                        # Pre-quantized load bypasses the extra-weight filter, so the QK-norm version gap is surfaced here too.
                        _raise_if_qk_norm_version_gap(model_type, str(error), error)
                        raise
                    vlm_cfg = _run_with_vlm_config_view(
                        _vlm_load_config,
                        vlm_load_target,
                    )
                if drop_vision:
                    detached_vision = _detach_vision_modules(model)
                model, vlm_cfg = _run_with_vlm_config_view(
                    _apply_mlx_quantization,
                    model, vlm_cfg, quantization_spec,
                    is_vlm=True, user_predicate=quant_predicate,
                )
                _record_detached_quantization(model, detached_vision, quantization_spec, quant_predicate)
                model._config = _with_packed_quantization(model, vlm_cfg)
                if leave_media:
                    _leave_media_weights_unread(model, local_path, force_vlm_text_path)
                    _leave_ngram_tables_unread(model, local_path)
                _run_with_vlm_config_view(
                    lambda: _eval_in_chunks(_resident_parameters(model)),
                )
            elif distributed_requested:
                if text_only is False and not _is_vlm(config_data):
                    raise ValueError(
                        "Unsloth: distributed MLX VLM inference requires a "
                        f"supported mlx-vlm architecture. '{model_name}' does "
                        f"not appear to be a VLM (model_type={model_type!r})."
                    )
                active_pipeline_group, active_tensor_group = _mlx_active_distributed_groups(
                    pipeline_group,
                    tensor_group,
                )
                mode = "tensor" if active_tensor_group is not None else "pipeline"
                print(f"Unsloth: Loading {model_name} via mlx-vlm (distributed {mode} VLM)...")
                model, processor = _run_with_vlm_config_view(
                    _load_mlx_vlm_distributed,
                    model_name,
                    model_type,
                    pipeline_group=active_pipeline_group,
                    tensor_group=active_tensor_group,
                    hf_token=token,
                    revision=revision,
                    config_override_data=vlm_config_override_data,
                    allow_remote_code=trust_remote_code,
                )
            else:
                print(f"Unsloth: Loading {model_name} via mlx-vlm (VLM)...")
                # Lazy-load when converting dtype so weights materialize once.
                vlm_kwargs = dict(extra_kwargs)
                vlm_kwargs["revision"] = revision
                if target_dtype is not None or drop_vision or leave_media:
                    vlm_kwargs["lazy"] = True
                model, processor = _run_with_vlm_config_view(
                    _load_mlx_vlm_with_extra_weight_filter,
                    local_path or model_name,
                    model_type,
                    vlm_load,
                    vlm_kwargs,
                    hf_token=token,
                )
                if drop_vision:
                    detached_vision = _detach_vision_modules(model)
                elif leave_media:
                    _leave_media_weights_unread(model, local_path, force_vlm_text_path)
                _apply_offload(
                    model, original_local_path or local_path, offload, target_dtype, max_seq_length,
                )
                if leave_media:  # after `offload`, which replaces the tables it takes
                    _leave_ngram_tables_unread(model, local_path)
                if (drop_vision or leave_media) and target_dtype is None:
                    _eval_in_chunks(_resident_parameters(model))

            processor = _run_with_vlm_config_view(
                _repair_degraded_vlm_processor,
                processor,
                local_path or model_name,
                model_type,
                token=token,
                trust_remote_code=trust_remote_code,
            )
            processor = _run_with_vlm_config_view(
                _complete_mlx_vlm_processor_runtime,
                processor, local_path or model_name, config_data.get("eos_token_id"),
            )

            if target_dtype is not None:
                _run_with_vlm_config_view(
                    _convert_mlx_dtype,
                    model,
                    target_dtype,
                    model_type=model_type,
                    default_dtype=dtype is None,
                )
            elif want_runtime_quant:
                _run_with_vlm_config_view(
                    lambda: _eval_in_chunks(_resident_parameters(model)),
                )
            _run_with_vlm_config_view(_fix_gemma3_text_rmsnorm_fp32, model)

            adapter_template = None
            if chat_template is None:
                adapter_template = _mlx_lora_chat_template(adapter_dir, local_path, model_name, revision, token)
            parts = [part for part in (processor, getattr(processor, "tokenizer", None)) if part is not None]
            if adapter_template and all(getattr(part, "chat_template", None) != adapter_template for part in parts):
                for part in parts:
                    part.chat_template = adapter_template
            processor = _run_with_vlm_config_view(
                normalize_vlm_processor_chat_template,
                processor,
                chat_template=chat_template,
                model_name=model_name,
                model_path=local_path,
                model_type=model_type,
                strict=False,
            )
            model._unsloth_vision_freed = _run_with_vlm_config_view(
                _settle_detached_vision, model, detached_vision, target_dtype, model_type
            )
            _protect_muse_glimmer_vision(model, config_data)
            if full_finetuning and getattr(model, "_unsloth_vision_released", False):
                raise ValueError(
                    "Unsloth: drop_vision_weights=True cannot be combined with "
                    "full_finetuning=True; the saved model would have no vision "
                    "tower. Use LoRA, or load without drop_vision_weights."
                )
            if force_vlm_text_path:
                print(
                    "Unsloth: Loading a text model through mlx-vlm; "
                    "keeping the model on the mlx-vlm path and returning its tokenizer."
                )
                _mark_text_only_vlm(model, model_type)
            model._is_vlm_model = True
            model._unsloth_supports_images = _model_supports_images(model)
            model._unsloth_modality_model_type = model_type
            from .utils import _get_processor_tokenizer
            for target in (processor, _get_processor_tokenizer(processor)):
                target._unsloth_supports_images = model._unsloth_supports_images
                target._unsloth_modality_model_type = model_type
            model._processor = processor
            for fixup in _VLM_MODEL_FIXUPS:
                _run_with_vlm_config_view(fixup, model)
            if not force_vlm_text_path and patch_mode == "patched":
                from .utils import bind_legacy_image_processor
                _run_with_vlm_config_view(bind_legacy_image_processor, model, processor)

            model._config = _with_packed_quantization(model, getattr(model, "_config", config_data))
            model._hf_repo = model_name
            model._src_path = original_local_path or local_path
            # The mlx-vlm patched dir, if any: saved adapters must not copy the unpatched config.
            model._config_src_path = local_path or original_local_path
            model._unsloth_base_revision = revision
            model._unsloth_base_commit_hash = _run_with_vlm_config_view(
                _infer_snapshot_commit,
                original_local_path or local_path,
            )
            model.max_seq_length = max_seq_length
            model._unsloth_patch_mode = patch_mode
            model._unsloth_full_finetuning = bool(full_finetuning)
            if quant_state == "compatible":
                model._unsloth_quantization_config = _run_with_vlm_config_view(
                    _get_existing_mlx_quantization,
                    config_data,
                )
                model._unsloth_quantization_policy = quantization_spec.to_metadata()
                model._unsloth_quantized_source = "mlx_config"
            _run_with_vlm_config_view(_patch_mixed_precision_set_dtype, model)

            public_target = processor
            if force_vlm_text_path:
                public_target = _run_with_vlm_config_view(
                    normalize_mlx_chat_template,
                    getattr(processor, "tokenizer", processor),
                    chat_template=chat_template,
                    model_name=model_name,
                    model_type=model_type,
                    is_vlm=False,
                    strict=False,
                )
                model._tokenizer = public_target

            _run_with_vlm_config_view(_patch_mlx_saving, model, public_target)
            if vlm_config_view_owner is not None:
                vlm_config_view_owner.transfer_to(model)
            return _finish_load(model, public_target)
        else:
            # Text path via mlx-lm (original behavior); error messages name the repo the user passed, not the dequant scratch dir.
            display_name = _prequant_model_name or model_name
            quant_state = _ensure_quantization_compatible(
                config_data, quantization_spec, display_name,
            )
            want_runtime_quant = quantization_spec.enabled and quant_state != "compatible"
            quantization_spec, want_runtime_quant = _resolve_distributed_runtime_quantization(
                model_name,
                quantization_spec,
                distributed_requested=distributed_requested,
                want_runtime_quant=want_runtime_quant,
            )

            offload = _settle_offload(offload, want_runtime_quant, _OFFLOAD_RUNTIME_QUANT)
            if want_runtime_quant:
                print(
                    f"Unsloth: Loading {model_name} via mlx-lm "
                    f"(runtime {quantization_spec.bits}-bit {quantization_spec.mode} quantization)..."
                )
            else:
                print(f"Unsloth: Loading {display_name} via mlx-lm...")
                if quantization_spec.enabled and quant_state == "compatible":
                    warnings.warn(
                        f"Unsloth: '{display_name}' is already quantized — "
                        "using existing compatible MLX quantization.",
                        stacklevel=2,
                    )
            _ensure_safe_text_wrapper_sanitize(model_type)
            _ensure_qwen3_5_mtp_norm_sanitize()

            mlx_load_kwargs = dict(
                tokenizer_config=extra_kwargs if extra_kwargs else None,
                return_config=True,
                revision=revision,
            )
            if mlx_lm_vision and not mlx_lm_images:
                mlx_load_kwargs["model_config"] = {"vision_config": None}
            if target_dtype is not None or want_runtime_quant:
                mlx_load_kwargs["lazy"] = True
            if _mlx_distributed_requested(pipeline_group, tensor_group):
                mlx_load_kwargs["lazy"] = True
                model, tokenizer, config = _load_mlx_lm_distributed(
                    model_name,
                    model_type,
                    mlx_load_kwargs,
                    pipeline_group=pipeline_group,
                    tensor_group=tensor_group,
                    hf_token=token,
                )
            else:
                model, tokenizer, config = _load_mlx_lm_with_strict_fallback(
                    model_name,
                    model_type,
                    mlx_load,
                    mlx_load_kwargs,
                    hf_token=token,
                    adapter_dir=adapter_dir,
                )
                _apply_offload(
                    model, original_local_path or local_path, offload, target_dtype, max_seq_length,
                )

            if want_runtime_quant:
                model, config = _apply_mlx_quantization(
                    model,
                    config,
                    quantization_spec,
                    is_vlm=False,
                    user_predicate=quant_predicate,
                )
                print(
                    f"Unsloth: Quantized text model to "
                    f"{quantization_spec.bits}-bit {quantization_spec.mode}."
                )

            if target_dtype is not None:
                _convert_mlx_dtype(model, target_dtype, model_type=model_type, default_dtype=dtype is None)
            elif want_runtime_quant:
                _eval_in_chunks(model.parameters())
            from .utils import normalize_mlx_chat_template

            tokenizer = normalize_mlx_chat_template(
                tokenizer,
                chat_template=chat_template,
                model_name=model_name,
                model_type=model_type,
                is_vlm=False,
                strict=False,
            )
            if chat_template is not None and getattr(tokenizer, "has_chat_template", None) is False:
                tokenizer.has_chat_template = True  # mlx-lm looked before the template was set
            model._is_vlm_model = False
            if mlx_lm_images:
                from mlx_lm.processors import load_processor
                tokenizer._unsloth_image_processor = load_processor(model, config)
                model._unsloth_supports_images = True
                model._unsloth_modality_model_type = model_type

            model._config = config
            if dequant_temp_dir is not None:
                # Point save/reload at the real repo, not the deleted temp dir.
                model._hf_repo = _prequant_model_name
                model._src_path = _prequant_src_path
                model._config_src_path = _prequant_src_path
                model._unsloth_base_revision = revision
                model._unsloth_base_commit_hash = _infer_snapshot_commit(
                    _prequant_src_path
                )
            else:
                model._hf_repo = model_name
                model._src_path = original_local_path or local_path
                model._config_src_path = local_path or original_local_path
                model._unsloth_base_revision = revision
                model._unsloth_base_commit_hash = _infer_snapshot_commit(
                    original_local_path or local_path
                )
            model.max_seq_length = max_seq_length
            model._unsloth_patch_mode = patch_mode
            model._unsloth_full_finetuning = bool(full_finetuning)
            if quant_state == "compatible":
                # Repacked GPTQ keeps quant_method, as native AWQ does, so an adapter reload replays it.
                model._unsloth_quantization_config = (
                    {**config_data["quantization"], "quant_method": hf_prequant_method}
                    if dequant_temp_dir is not None
                    else _get_existing_mlx_quantization(config_data)
                )
                model._unsloth_quantization_policy = quantization_spec.to_metadata()
                model._unsloth_quantized_source = "mlx_config"
            _patch_mixed_precision_set_dtype(model)

            _patch_mlx_saving(model, tokenizer)

            if dequant_temp_dir is not None:
                # For merged saves, as for a bitsandbytes folder.
                from .hub_names import source_shapes
                object.__setattr__(model, "_unsloth_base_shapes", source_shapes(dequant_temp_dir))
                _eval_in_chunks(model.parameters())
                shutil.rmtree(dequant_temp_dir, ignore_errors=True)
            return _finish_load(model, tokenizer)

    @staticmethod
    @seed_default_lora_init(backend="mlx")
    @holds_layouts
    def get_peft_model(
        model,
        r=16,
        target_modules=None,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_rslora=False,
        init_lora_weights=True,
        use_gradient_checkpointing="mlx",
        random_state=None,
        max_seq_length=2048,
        train_vision=False,
        train_projector=False,
        finetune_vision_layers=None,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        finetune_last_n_layers=None,
        modules_to_save=None,
        # Appended last, never inserted: positional callers keep binding.
        use_dora=False,
        **kwargs,  # Accept and ignore GPU-only kwargs
    ):
        """Apply LoRA to the language model and optionally vision parts; no-op if loaded with full_finetuning=True."""
        _warn_block_swap(kwargs)
        _refuse_offloaded(model, "LoRA training", needs_vision=False)
        # {} is the GPU default and means no LoftQ.
        loftq_config = kwargs.pop("loftq_config", None)
        if loftq_config:
            raise NotImplementedError(
                "Unsloth: loftq_config is not supported for MLX LoRA yet."
            )
        qat_scheme = kwargs.pop("qat_scheme", None)
        if qat_scheme not in (None, False):
            # Before the full_finetuning early return, else QAT is silently dropped.
            from .qat import validate_mlx_qat_request
            validate_mlx_qat_request(
                model, qat_scheme, lora_dropout=lora_dropout, use_dora=use_dora,
            )
        if bias not in (None, False, "none"):
            print(
                "Unsloth: bias is not supported for MLX LoRA yet - "
                "ignoring bias={!r}.".format(bias)
            )
        if type(use_rslora) is not bool:
            raise TypeError("Unsloth: use_rslora must be True or False.")
        if type(use_dora) is not bool:
            raise TypeError("Unsloth: use_dora must be True or False.")
        _validate_mlx_init_lora_weights(init_lora_weights)

        if getattr(model, "_unsloth_full_finetuning", False):
            _refuse_offloaded(model, "full fine-tuning")
            print(
                "Unsloth: full_finetuning=True — skipping LoRA, training "
                "all model parameters directly."
            )
            return model
        import numbers
        if isinstance(r, bool) or not isinstance(r, numbers.Integral) or r < 1:
            raise ValueError(f"Unsloth: r must be a positive integer, got {r!r}.")
        # numpy integers (a sweep config) are valid ranks; a plain int keeps the saved adapter config JSON serializable.
        r = int(r)
        # These PEFT options choose which weights train, or how. Dropping one trains a different adapter.
        from .peft_interop import _PEFT_REJECTED_KEYS
        unsupported = [
            name for name in ("layers_to_transform", "layers_pattern", "rank_pattern", "alpha_pattern",
                              "exclude_modules", *_PEFT_REJECTED_KEYS)
            if kwargs.get(name) is not False and kwargs.get(name) not in (None, [], {})
        ]
        if unsupported:
            hint = (" To train only the last N layers, use finetune_last_n_layers. To train chosen layers, "
                    "name them by path in target_modules, for example 'layers.3.self_attn.q_proj'."
                    if {"layers_to_transform", "layers_pattern"} & set(unsupported) else "")
            raise NotImplementedError(
                f"Unsloth: {', '.join(unsupported)} not supported for MLX LoRA yet.{hint}"
            )
        try:
            importlib.import_module("mlx_lm.tuner.lora")
        except ImportError:
            raise ImportError(
                "Unsloth: mlx-lm is required for LoRA on Apple Silicon. "
                "Install via: pip install unsloth-zoo[mlx]"
            )

        targets_defaulted = target_modules is None

        # finetune_vision_layers (None = use train_vision arg; bool overrides it)
        vision_flag = "train_vision"
        if finetune_vision_layers is not None:
            train_vision = bool(finetune_vision_layers)
            vision_flag = "finetune_vision_layers"
        if getattr(model, "_unsloth_vision_released", False):
            for flag, requested in ((vision_flag, train_vision), ("train_projector", train_projector)):
                if requested:
                    raise ValueError(
                        f"Unsloth: {flag}=True, but this model's vision weights were "
                        "released (drop_vision_weights=True), so there is no vision "
                        f"tower or projector to train. Set {flag}=False, or reload "
                        "without drop_vision_weights."
                    )

        # Expand `all-linear` inside mixed lists too, or every layer adapter is dropped.
        _requested_target_modules = target_modules
        target_modules = _expand_target_regex(model, target_modules)
        if isinstance(_requested_target_modules, str) and not target_modules:
            _raise_no_lora_targets(target_modules, model, _requested_target_modules)
        if isinstance(target_modules, str):
            _expand_all_linear = target_modules == "all-linear"
            _kept_targets = []
        elif isinstance(target_modules, (list, tuple, set, frozenset)):
            _tm_entries = list(target_modules)
            _expand_all_linear = "all-linear" in _tm_entries
            # dedup, keep order; the sentinel itself is never a module name.
            _kept_targets = list(dict.fromkeys(
                m for m in _tm_entries if m != "all-linear"
            ))
        else:
            _expand_all_linear = False
            _kept_targets = []

        if _expand_all_linear:
            target_modules = _collect_all_linear_target_names(model)
            # PEFT parity: `all-linear` excludes the output layer, so the head is trained explicitly by listing `lm_head` in target_modules.
            from .utils import describe_output_head
            _hd = describe_output_head(model)
            _head_path = _hd.path or _hd.candidate_path
            if _head_path:
                _head_leaf = _head_path.split(".")[-1]
                target_modules = [m for m in target_modules if m != _head_leaf]
            if not target_modules:
                # No Linear modules found; fall back to the canonical default.
                target_modules = [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                ]
            # Re-add the co-requested names (embed_tokens, lm_head or an extra module) that the all-linear expansion does not cover.
            target_modules = target_modules + [
                m for m in _kept_targets if m not in target_modules
            ]

        if target_modules is None:
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ]

        # Filter by finetune_attention_modules / finetune_mlp_modules whatever the source or container type of target_modules, so the flags apply.
        if isinstance(target_modules, (list, tuple, set, frozenset)) and len(target_modules) > 0:
            _ATTN = {
                "q_proj", "k_proj", "v_proj", "o_proj",
                "qkv", "qkv_proj", "Wqkv", "in_proj",
                "c_attn", "out_proj",
            }
            _MLP = {
                "gate_proj", "up_proj", "down_proj",
                "fc1", "fc2", "w1", "w2", "w3",
            }
            filtered = []
            for m in target_modules:
                role = _linear_role(m) if "." in str(m) else None
                if (m in _ATTN or role == "attention") and not finetune_attention_modules:
                    continue
                if (m in _MLP or role == "mlp") and not finetune_mlp_modules:
                    continue
                filtered.append(m)
            target_modules = filtered

        # CPT partition: embed_tokens becomes a full module, lm_head a LoRA target (or full module via modules_to_save), everything else a layer target.
        (target_modules, _cpt_full_specs, _cpt_lm_head_lora_path,
         _cpt_head_desc) = _partition_cpt_targets(
            model, target_modules, modules_to_save,
        )
        # Descriptor-rooted at `model`; the VLM branch strips its own prefix.
        _cpt_lm_head_keys = (
            {_cpt_lm_head_lora_path} if _cpt_lm_head_lora_path else set()
        )
        lora_config = {
            "rank": r,
            "alpha": lora_alpha,
            "dropout": lora_dropout,
            "scale": lora_alpha / (math.sqrt(r) if use_rslora else r),
            "use_dora": bool(use_dora),
        }

        is_vlm = getattr(model, "_is_vlm_model", False)

        if use_dora:
            if lora_dropout:
                print(
                    "Unsloth: DoRA with lora_dropout > 0 trains normally in "
                    "MLX format, but peft applies DoRA dropout inside the "
                    "magnitude correction while mlx-lm leaves the base "
                    "undropped, so continuing this adapter under peft would "
                    "not reproduce the same training. Use lora_dropout=0 to "
                    "keep the two equivalent."
                )
            if init_lora_weights is False:
                # Seeded norm is the adapted norm only while lora_b is zero.
                raise ValueError(
                    "Unsloth MLX: DoRA does not support "
                    "init_lora_weights=False; the magnitude vector is "
                    "seeded from the base weight and would not match the "
                    "randomized adapter. Use init_lora_weights=True (or "
                    "'gaussian'), or train with use_dora=False."
                )
            from .utils import iter_mlx_lora_modules

            existing = sorted({
                type(module).__name__
                for _name, module in iter_mlx_lora_modules(model)
                if not type(module).__name__.startswith("DoRA")
            })
            if existing:
                raise ValueError(
                    "Unsloth MLX: DoRA cannot be added to a model that "
                    f"already carries {', '.join(existing)} adapter "
                    "modules; the saved adapter records a single type for "
                    "the whole tree, so the mixed result would be stamped "
                    "'dora' and reload the plain-LoRA modules as DoRA. "
                    "Reload the base model before requesting DoRA, or train "
                    "with use_dora=False."
                )
            if is_vlm and (train_vision or train_projector or kwargs.get("_extra_language_paths")):
                raise ValueError(
                    "Unsloth MLX: DoRA is not supported for vision or "
                    "projector towers or extra language projections outside decoder layers; those wrap as plain LoRA, and the "
                    "saved adapter records a single adapter type for the "
                    "whole tree, so the mixed result reloads as all-DoRA. "
                    "Target only language decoder layers, or use use_dora=False."
                )

        # Re-wrapping saves an unreloadable tree; match wrapper class, since some bases have their own lora_a / lora_b.
        from .utils import iter_mlx_lora_modules
        kept = [
            (name, module) for name, module in iter_mlx_lora_modules(model)
            if _is_lora_wrapper(module)
        ] if hasattr(model, "named_modules") else []
        has_adapters = len(kept) > 0
        # The call that added the adapters records its request; reuse refuses any difference, like the PEFT path.
        def _leaves(targets):
            # Qualified names select differently from bare leaves, so they are compared as given.
            if isinstance(targets, str):
                return targets
            return sorted({str(t) for t in targets or ()})
        peft_request = {
            "target_modules": None if targets_defaulted else _leaves(_requested_target_modules),
            "modules_to_save": _leaves(modules_to_save),
            "finetune_language_layers": bool(finetune_language_layers),
            "finetune_attention_modules": bool(finetune_attention_modules),
            "finetune_mlp_modules": bool(finetune_mlp_modules),
            "finetune_last_n_layers": finetune_last_n_layers,
            "train_vision": bool(train_vision),
            "train_projector": bool(train_projector),
        }
        if has_adapters:
            _raise_on_kept_adapter_mismatch([module for _name, module in kept], lora_config)
            recorded = getattr(model, "_unsloth_mlx_peft_request", None)
            if isinstance(recorded, dict):
                changed = {
                    key: (recorded.get(key), value) for key, value in peft_request.items()
                    if recorded.get(key) != value
                }
                if changed:
                    raise TypeError(
                        "Unsloth: Your model already has LoRA adapters. Your new parameters are different: "
                        + ", ".join(f"{key} was {old!r}, now {new!r}" for key, (old, new) in changed.items())
                        + ". Pass the same arguments as before, or reload the base model."
                    )
            missing, matched = [], 0
            # Kept wrappers the request selects; one it leaves out would otherwise train anyway.
            selected_ids, scoped, projector = set(), [], []
            if not finetune_language_layers:
                # Language adapters train only when the language group is on.
                scoped += list(_mlx_language_layers(model.language_model if is_vlm else model))
            explicit = not targets_defaulted and isinstance(target_modules, (list, tuple, set, frozenset))
            # On wrapped layers the all-linear walk sees each kept base as `linear`; every kept leaf is linear.
            requested = set(target_modules or ()) | (
                {name.rpartition(".")[2] for name, _module in kept} if _expand_all_linear else set()
            )
            if finetune_language_layers and (explicit or targets_defaulted):
                language = model.language_model if is_vlm else model
                language_missing, language_matched = _uncovered_language_targets(
                    language, requested, finetune_last_n_layers,
                    layer_keys=(
                        _read_without_kept_wrappers(language, lambda view: _language_layer_keys(
                            view, finetune_attention_modules, finetune_mlp_modules,
                        ))
                        if targets_defaulted else None
                    ),
                    selected_ids=selected_ids,
                )
                scoped += list(_mlx_language_layers(language))
                missing += language_missing
                matched += language_matched
            if explicit:
                missing += sorted(_cpt_lm_head_keys - {name for name, _module in kept})
            if is_vlm and (train_vision or train_projector):
                _warn_text_only_towers(model, vision_flag, train_vision, train_projector, stacklevel=3)
                vision_owner, _attr, vision_path, vision_module = _resolve_vision_group(model)
                # The same refusals a fresh call makes for a group it cannot find.
                if train_vision and vision_module is None:
                    _raise_vision_unresolved(vision_flag, model)
                projector = (
                    _resolve_projector_group(model, vision_owner, vision_module, vision_path)
                    if train_projector else []
                )
                if train_projector and not projector:
                    _raise_projector_unresolved(model, vision_path, vision_module)
                # The projector pass adapts every linear in each connector.
                missing += [
                    f"{path}.{name}" if name else path
                    for _owner, _attr, path, module in projector
                    for name in _uncovered_targets([module], None)
                ]
                vision_path = vision_path if train_vision else None
                # By identity: a tower read through a property is registered under another name.
                kept_ids = {id(module) for _name, module in kept}
                for flag, path, group in (
                    (vision_flag, vision_path, vision_module if vision_path else None),
                    ("train_projector", projector[0][2] if projector else None, projector[0][3] if projector else None),
                ):
                    if group is not None and not any(
                        id(module) in kept_ids for _name, module in group.named_modules()
                    ):
                        missing.append(f"{flag} ({path})")
                if train_vision and vision_module is not None and (explicit or targets_defaulted):
                    # The tower pass adapts each named (or, by default, each role-selected) projection.
                    nested = [attr for owner, attr, _p, _m in projector if owner is vision_module]
                    wanted = (
                        set(_read_without_kept_wrappers(vision_module, lambda view: _vision_projection_paths(
                            view, finetune_attention_modules, finetune_mlp_modules, skip_subtrees=nested,
                        )))
                        if targets_defaulted else requested
                    )
                    # The default tower walk also adapts pointwise convolutions.
                    vision_missing, vision_matched = _uncovered_targets(
                        [vision_module], wanted, nested, exact=targets_defaulted, with_matched=True,
                        include_convolutions=targets_defaulted, selected_ids=selected_ids, root_path=vision_path,
                    )
                    scoped.append(vision_module)
                    # Each enabled tower must select something, as the fresh tower pass requires.
                    if vision_matched == 0:
                        _raise_group_empty(
                            vision_flag, "vision tower", vision_path, vision_module,
                            None if targets_defaulted else target_modules,
                        )
                    missing += [f"{vision_path}.{name}" for name in vision_missing]
                    matched += vision_matched
                matched += len(projector)
            # A request that selects nothing is refused, as a fresh call refuses it.
            if ((explicit or targets_defaulted) and matched == 0 and not _cpt_lm_head_keys and not _cpt_full_specs
                    and (finetune_language_layers or train_vision or train_projector)):
                _raise_no_lora_targets(target_modules, model, _requested_target_modules)
            if (not (finetune_language_layers or train_vision or train_projector)
                    and not _cpt_full_specs and not _cpt_lm_head_keys):
                if is_vlm:
                    raise ValueError(
                        "Unsloth: no trainable LoRA targets — every layer-group flag is off "
                        "(finetune_language_layers=False, finetune_vision_layers=False, train_projector=False). "
                        "Enable at least one."
                    )
                warnings.warn(
                    "Unsloth: finetune_language_layers=False on a text-only model — no LoRA will be "
                    "trained; the model has no trainable parameters.",
                    stacklevel=2,
                )
            # Projectors and an lm_head adapter train whole when requested.
            selected_ids.update(id(m) for *_rest, group in projector for _n, m in group.named_modules())
            selected_ids.update(id(module) for name, module in kept if name in _cpt_lm_head_keys)
            projector_ids = {id(m) for *_rest, group in projector for _n, m in group.named_modules()}
            scoped_ids = {id(m) for root in scoped for _n, m in root.named_modules()} - projector_ids
            extra = sorted(
                name for name, module in kept if id(module) in scoped_ids and id(module) not in selected_ids
            )
            if extra:
                missing.append(f"kept adapters outside the request: {extra[:5]}{' ...' if len(extra) > 5 else ''}")
            if missing:
                raise TypeError(
                    "Unsloth: Your model already has LoRA adapters. Your new parameters are different. "
                    f"{missing} have no adapter yet, and kept adapters are not extended. "
                    "Pass the adapter's own target_modules and tower flags, or reload the base model."
                )
            if qat_scheme not in (None, False):
                from .qat import validate_mlx_qat_targets
                from mlx_lm.tuner.lora import LoRALinear
                language_ids = {id(m) for _, m in model.language_model.named_modules()} if is_vlm else set()
                language_targets, tower_targets = [], []
                for name, module in kept:
                    targets = language_targets if not is_vlm or id(module) in language_ids else tower_targets
                    targets.append((name, module.linear if isinstance(module, LoRALinear) else module))
                validate_mlx_qat_targets(language_targets, qat_scheme, tower_targets)

        restore_model(model, include_shared=True)
        if has_adapters:
            print("Unsloth: Already have LoRA adapters! We shall skip this step.")
            # Refreeze the base: a stock mlx-lm adapter load leaves it trainable.
            kept_full = set(getattr(model, "_unsloth_cpt_full_module_weight_keys", None) or ())
            if _cpt_full_specs:
                # Merged, not replaced: a kept full module still needs its scoped learning rate.
                model._unsloth_cpt_full_module_weight_keys = (
                    kept_full | _full_module_weight_keys(model, _cpt_full_specs)
                )
            _fix_missing_no_grad(model)
            import mlx.utils
            trained_before = {k for k, _v in mlx.utils.tree_flatten(model.trainable_parameters())}
            model.freeze()
            # Every group flag off trains no adapter, as a fresh text-only call adds none.
            if finetune_language_layers or train_vision or train_projector or _cpt_lm_head_keys:
                model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
                _unfreeze_dora_magnitudes(model)
            _unfreeze_full_modules(_cpt_full_specs)
            modules = dict(model.named_modules())
            # Earlier full modules and reloaded tensors keep their trainability: a frozen snapshot stays frozen.
            reloaded = set(getattr(model, "_unsloth_reloaded_parameter_keys", None) or ())
            owners = {"": model, **modules}
            for key in (kept_full | reloaded) & trained_before:
                parts = key.split(".")
                for split in range(len(parts) - 1, -1, -1):
                    owner = owners.get(".".join(parts[:split]))
                    if owner is not None:
                        owner.unfreeze(keys=[".".join(parts[split:])], recurse=False, strict=False)
                        break
            # Reloaded PEFT full-state modules: modules_to_save always train, the rest only if their base did.
            from .utils import _full_state_base_module
            names = {id(module): name for name, module in modules.items()}
            # The base's dtype, not the kept adapters' (a float16 adapter can sit on a float32 base).
            import mlx.core as mx
            # Under a kept wrapper only its base (`linear` / `conv` / `embedding`) is base model.
            wrapper_prefixes = tuple(f"{name}." for name, _module in kept)
            base_prefixes = tuple(f"{p}{base}." for p in wrapper_prefixes for base in ("linear", "conv", "embedding"))
            float16_model = any(
                v.dtype == mx.float16 for k, v in mlx.utils.tree_flatten(model.parameters())
                if not k.startswith(wrapper_prefixes) or k.startswith(base_prefixes)
            )
            for path, origin in dict(getattr(model, "_unsloth_full_state_modules", None) or {}).items():
                module = modules.get(path)
                if module is None:
                    continue
                target = module if origin == "modules_to_save" else _full_state_base_module(module)
                prefix = f"{names.get(id(target), path)}."
                if origin == "modules_to_save" or any(k.startswith(prefix) for k in trained_before):
                    # Float32 master with a float16 output, as on reload: Adam's eps is 0 in float16.
                    _restore_float16_full_module(target, float16_model, trainable=True)
                    target.unfreeze()
        elif is_vlm:
            tower_targets = [] if qat_scheme not in (None, False) else None
            _vlm_group_lora(
                model, lora_config, target_modules, vision_flag=vision_flag,
                train_vision=train_vision, train_projector=train_projector,
                targets_defaulted=targets_defaulted,
                finetune_attention_modules=finetune_attention_modules,
                finetune_mlp_modules=finetune_mlp_modules, dry_run=True, found=tower_targets,
                projector_paths=kwargs.get("_projector_paths"),
            )

            # Keys are rooted at `model`, but the LoRA call targets `model.language_model`, so the `language_model.` prefix is dropped.
            _vlm_lm_head_keys = {
                p[len("language_model."):] if p.startswith("language_model.") else p
                for p in _cpt_lm_head_keys
            }
            extra_paths = kwargs.get("_extra_language_paths")
            if extra_paths:
                _lora_walk_module(model, "language_model", lora_config, (), match_paths=extra_paths, dry_run=True)
            language_lora_count = 0
            language_lora_keys = set()
            if (finetune_language_layers and (
                target_modules is None or (isinstance(target_modules, list) and len(target_modules) > 0)
            )) or _vlm_lm_head_keys:
                lm = model.language_model
                num_layers = len(_mlx_language_layers(lm))
                if finetune_last_n_layers is not None and num_layers > 0:
                    num_layers = max(1, min(int(finetune_last_n_layers), num_layers))
                language_lora_keys = (
                    _language_lora_keys(
                        lm, target_modules, targets_defaulted,
                        finetune_attention_modules, finetune_mlp_modules)
                    if finetune_language_layers else None
                )
                language_layer_keys = (
                    _selected_layer_keys(lm, target_modules, targets_defaulted,
                                         finetune_attention_modules, finetune_mlp_modules)
                    if finetune_language_layers else None
                )
                language_lora_keys = set(language_lora_keys or set()) | _vlm_lm_head_keys
                linear_to_lora_layers(
                    lm, num_layers,
                    {**lora_config, "keys": language_lora_keys,
                     "layer_keys": language_layer_keys,
                     "qat_scheme": qat_scheme, "qat_towers": tower_targets}, dry_run=True,
                )
            elif tower_targets is not None:
                from .qat import validate_mlx_qat_targets
                validate_mlx_qat_targets((), qat_scheme, tower_targets)

            # Scopes embedding_learning_rate to exactly these tensors.
            model._unsloth_cpt_full_module_weight_keys = (
                _full_module_weight_keys(model, _cpt_full_specs)
                if _cpt_full_specs else set()
            )

            _fix_missing_no_grad(model)
            _fix_gemma4_kv_sharing(model)
            model.freeze()

            if len(language_lora_keys) > 0:
                _seed_mlx_random_state(random_state)
                language_lora_count = linear_to_lora_layers(
                    lm,
                    num_layers=num_layers,
                    config={**lora_config, "keys": language_lora_keys,
                            "layer_keys": language_layer_keys},
                )

            if extra_paths:
                language_lora_count += _lora_walk_module(model, "language_model", lora_config, (), match_paths=extra_paths)

            # LoRA is used instead of unfreezing raw weights because many projectors are QuantizedLinear and MLX cannot backprop into quantized weights.
            (vision_lora_count, projector_lora_count) = _vlm_group_lora(
                model, lora_config, target_modules, vision_flag=vision_flag,
                train_vision=train_vision, train_projector=train_projector,
                targets_defaulted=targets_defaulted,
                finetune_attention_modules=finetune_attention_modules,
                finetune_mlp_modules=finetune_mlp_modules, dry_run=False,
                projector_paths=kwargs.get("_projector_paths"),
            )

            if (
                language_lora_count == 0
                and vision_lora_count == 0
                and projector_lora_count == 0
                and not _cpt_full_specs
            ):
                if not finetune_language_layers and not train_vision and not train_projector:
                    raise ValueError(
                        "Unsloth: no trainable LoRA targets — every layer-group "
                        "flag is off (finetune_language_layers=False, "
                        "finetune_vision_layers=False, train_projector=False). "
                        "Enable at least one. To LoRA only MLP modules of the "
                        "language model, set finetune_language_layers=True, "
                        "finetune_attention_modules=False, finetune_mlp_modules=True."
                    )
                if isinstance(target_modules, list) and len(target_modules) == 0:
                    _raise_empty_target_modules()
                _raise_no_lora_targets(target_modules, model, _requested_target_modules)

            model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
            if use_dora:
                _unfreeze_dora_magnitudes(model)
            _unfreeze_full_modules(_cpt_full_specs)
        else:
            # No tower to adapt, and nothing to name in an error either.
            for flag, requested in (
                (vision_flag, train_vision), ("train_projector", train_projector),
            ):
                if requested:
                    warnings.warn(
                        f"Unsloth: {flag}=True, but this model has no vision "
                        "path — it was loaded as text-only, so there is no "
                        f"vision tower or projector to adapt. Set {flag}=False, "
                        "or load the model with text_only=False if it is a VLM.",
                        stacklevel=2,
                    )

            # Scopes embedding_learning_rate to exactly these tensors.
            model._unsloth_cpt_full_module_weight_keys = (
                _full_module_weight_keys(model, _cpt_full_specs)
                if _cpt_full_specs else set()
            )

            # _fix_missing_no_grad handles modules created with __new__ without __init__ (e.g. Gemma4 AudioRelativePosition...).
            _fix_missing_no_grad(model)

            num_layers = len(_mlx_language_layers(model))
            if finetune_last_n_layers is not None and num_layers > 0:
                num_layers = max(1, min(int(finetune_last_n_layers), num_layers))
            # Layer LoRA keys plus the lm_head key (a root module, not a layer).
            language_lora_keys = (
                _language_lora_keys(
                    model, target_modules, targets_defaulted,
                    finetune_attention_modules, finetune_mlp_modules)
                if finetune_language_layers else None
            )
            language_layer_keys = (
                _selected_layer_keys(model, target_modules, targets_defaulted,
                                     finetune_attention_modules, finetune_mlp_modules)
                if finetune_language_layers else None
            )
            if _cpt_lm_head_keys or _cpt_full_specs:
                # Empty layer targets are valid here (full modules or an lm_head adapter still train); never fall through to auto-discovery.
                language_lora_keys = set(language_lora_keys or set()) | _cpt_lm_head_keys
                _apply_layer_lora = len(language_lora_keys) > 0
            else:
                # Non-CPT: keys=None still means mlx-lm auto-discovery.
                if (finetune_language_layers and language_lora_keys is not None
                        and len(language_lora_keys) == 0):
                    _raise_no_lora_targets(target_modules, model, _requested_target_modules)
                _apply_layer_lora = finetune_language_layers and (
                    language_lora_keys is None or len(language_lora_keys) > 0
                )
            if qat_scheme not in (None, False) and not _apply_layer_lora:
                from .qat import validate_mlx_qat_targets
                validate_mlx_qat_targets((), qat_scheme)
            if _apply_layer_lora:
                # Seed mx.random right before LoRA init (as mlx_lm/tuner/lora.py train does), or lazy state advances leak into lora_a sampling.
                _seed_mlx_random_state(random_state)
                language_lora_count = linear_to_lora_layers(
                    model,
                    num_layers=num_layers,
                    config={**lora_config, "keys": language_lora_keys,
                            "layer_keys": language_layer_keys,
                            "qat_scheme": qat_scheme},
                )
                if language_lora_count == 0:
                    _raise_no_lora_targets(target_modules, model, _requested_target_modules)
            elif not _cpt_full_specs and not finetune_language_layers:
                warnings.warn(
                    "Unsloth: finetune_language_layers=False on a text-only "
                    "model — no LoRA will be applied; the model has no "
                    "trainable parameters.",
                    stacklevel=2,
                )

            model.freeze()
            model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
            if use_dora:
                _unfreeze_dora_magnitudes(model)
            _unfreeze_full_modules(_cpt_full_specs)

        if not has_adapters:
            _apply_mlx_lora_initialization(model, init_lora_weights)
            # Instance attribute, not a module-tree child: a dict assigned normally joins the parameter tree.
            object.__setattr__(model, "_unsloth_mlx_peft_request", peft_request)
        # Adapters are invisible to a cached weight fusion.
        _disable_fused_input_projections(model)

        if qat_scheme not in (None, False):
            from .qat import apply_mlx_qat
            apply_mlx_qat(model)

        # Gradient checkpointing: "mlx"/True -> apply; False/"none" -> skip.
        if isinstance(use_gradient_checkpointing, str):
            _apply_gc = use_gradient_checkpointing.lower() not in ("false", "none", "")
        else:
            _apply_gc = bool(use_gradient_checkpointing)

        if _apply_gc:
            from .utils import apply_gradient_checkpointing
            apply_gradient_checkpointing(model)

        if hasattr(model, "trainable_parameters") and hasattr(model, "parameters"):
            import mlx.utils
            trainable = sum(v.size for _, v in mlx.utils.tree_flatten(model.trainable_parameters()))
            total = sum(v.size for _, v in mlx.utils.tree_flatten(model.parameters()))
            pct = 100.0 * trainable / total if total > 0 else 0
            print(
                f"Unsloth: LoRA applied — {trainable:,} trainable params "
                f"({pct:.2f}% of {total:,} total)"
            )
        return model


# Aliases for backward compat
FastLanguageModel = FastMLXModel
FastModel = FastMLXModel
