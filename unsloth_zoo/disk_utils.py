# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Never import torch at module level: this must stay importable where torch is broken or absent."""

import os
import shutil

__all__ = [
    "KAGGLE_TMP",
    "KAGGLE_WORKING",
    "GGUF_BITS_PER_WEIGHT",
    "is_kaggle_environment",
    "is_colab_environment",
    "free_bytes",
    "logical_numel",
    "model_16bit_bytes",
    "gguf_bits_per_weight",
    "estimate_gguf_export_bytes",
    "kaggle_tmp_redirect",
]

KAGGLE_TMP = "/tmp"
KAGGLE_WORKING = "/kaggle/working"

_FALSE = ("0", "false", "no", "off", "")
_TRUE = ("1", "true", "yes", "on")

# Slack for tokenizer files, config, llama.cpp's build tree and the filesystem reserve.
DISK_SLACK_BYTES = 2 * 1024**3


def is_kaggle_environment():
    """KAGGLE_KERNEL_RUN_TYPE and /kaggle/working; not KAGGLE_* (CLI) or bare /kaggle (Colab)."""
    override = os.environ.get("UNSLOTH_IS_KAGGLE", None)
    if override is not None:
        return str(override).strip().lower() in _TRUE
    if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "").strip():
        return False
    try:
        return os.path.isdir(KAGGLE_WORKING)
    except Exception:
        return False


def is_colab_environment():
    """Kaggle kernels export COLAB_* too, so True only means a hosted notebook."""
    for key in os.environ:
        if key.startswith("COLAB_"):
            return True
    return False


def free_bytes(path):
    """Bytes free on path's filesystem (nearest existing ancestor), or None (0 blocks callers)."""
    try:
        probe = os.path.abspath(os.path.expanduser(str(path)))
    except Exception:
        return None
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    try:
        return shutil.disk_usage(probe).free
    except Exception:
        return None


def _is_uint8(param):
    return str(getattr(param, "dtype", "")) == "torch.uint8"


def _shape_numel(shape):
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


def logical_numel(param, name = ""):
    """Logical element count; numel() is wrong for packed storage."""
    try:
        shape = getattr(param, "_original_shape", None)
        if shape is not None:
            return _shape_numel(shape)
    except Exception:
        pass
    if name and _is_uint8(param):
        if name.endswith("_scales"):
            return 0
        if name.endswith("_blocks"):
            try:
                return int(param.numel()) * 2
            except Exception:
                return 0
    try:
        shape = getattr(getattr(param, "quant_state", None), "shape", None)
        if shape is not None:
            return _shape_numel(shape)
    except Exception:
        pass
    try:
        return int(param.numel())
    except Exception:
        return 0


def _packed_gguf_numel(model):
    found = {}
    try:
        for module in model.modules():
            params = getattr(module, "_parameters", None)
            packed = params.get("weight_packed") if isinstance(params, dict) else None
            if packed is not None and _is_uint8(packed) and hasattr(module, "in_features"):
                found[id(packed)] = int(module.out_features) * int(module.in_features)
    except Exception:
        return {}
    return found


def model_logical_numel(model):
    """Total logical parameters, or 0 if unmeasurable; MXFP4 packing is only identifiable by parameter name."""
    packed = _packed_gguf_numel(model)
    try:
        return sum(packed.get(id(p)) or logical_numel(p, n) for n, p in model.named_parameters())
    except Exception:
        pass
    try:
        return sum(logical_numel(p) for p in model.parameters())
    except Exception:
        return 0


def model_16bit_bytes(model):
    return model_logical_numel(model) * 2


# Effective bpw incl. embedding/output; mixed types round up: underestimating costs the export.
GGUF_BITS_PER_WEIGHT = {
    "f32": 32.0,
    "f16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,
    "q6_k": 6.6,
    "q5_1": 6.0,
    "q5_k_m": 5.7,
    "q5_k_s": 5.5,
    "q5_0": 5.5,
    "q4_1": 5.0,
    "q4_k_m": 4.9,
    "q4_k_s": 4.6,
    "q4_0": 4.5,
    "iq4_nl": 4.5,
    "iq4_xs": 4.25,
    "mxfp4": 4.25,
    "q3_k_l": 4.3,
    "q3_k_m": 3.9,
    "iq3_m": 3.7,
    "q2_k_l": 3.7,
    "q3_k_s": 3.5,
    "iq3_s": 3.5,
    "q2_k": 3.4,
    "iq3_xxs": 3.1,
    "q3_k_xs": 3.1,
    "iq2_m": 2.7,
    "iq2_s": 2.5,
    "iq2_xs": 2.31,
    "iq2_xxs": 2.06,
    "iq1_m": 1.75,
    "iq1_s": 1.56,
}

GGUF_QUANT_ALIASES = {
    "not_quantized": "f16",
    "fast_quantized": "q8_0",
    "quantized": "q4_k_m",
    "q4_k": "q4_k_m",
    "q5_k": "q5_k_m",
    "none": "f16",
}


def gguf_bits_per_weight(quantization_type):
    """Unknown types fall back to q8_0, since guessing too small lets an export run out of disk."""
    name = str(quantization_type or "f16").strip().lower()
    name = GGUF_QUANT_ALIASES.get(name, name)
    return GGUF_BITS_PER_WEIGHT.get(name, GGUF_BITS_PER_WEIGHT["q8_0"])


def estimate_gguf_export_bytes(
    model = None,
    quantization_methods = (),
    first_conversion = "f16",
    needs_merge = True,
    n_parameters = None,
    base_cache_copy = False,
):
    """Peak bytes on one filesystem, or 0 if unmeasurable; the merge and all GGUFs coexist, so every copy counts."""
    if n_parameters is None:
        n_parameters = model_logical_numel(model) if model is not None else 0
    n_parameters = int(n_parameters or 0)
    if n_parameters <= 0:
        return 0

    if isinstance(quantization_methods, str):
        quantization_methods = [quantization_methods]
    methods = [m for m in (quantization_methods or []) if m is not None]

    total = 0
    if needs_merge:
        total += n_parameters * 2
    if base_cache_copy:
        total += n_parameters * 2

    first = str(first_conversion or "f16").strip().lower()
    first = GGUF_QUANT_ALIASES.get(first, first)

    # save_to_gguf runs no second pass for a method equal to the initial conversion.
    resolved = []
    for method in methods:
        name = str(method).strip().lower()
        resolved.append(GGUF_QUANT_ALIASES.get(name, name))
    quant_only = [m for m in dict.fromkeys(resolved) if m != first]

    total += int(n_parameters * gguf_bits_per_weight(first) / 8)
    for method in quant_only:
        total += int(n_parameters * gguf_bits_per_weight(method) / 8)

    return total + DISK_SLACK_BYTES


def _format_gb(n_bytes):
    return f"{n_bytes / 1024**3:.1f}GB"


def kaggle_tmp_redirect(
    save_directory,
    need_bytes = 0,
    what = "export",
    subdirectory = "unsloth_saves",
):
    """Moves only relative Kaggle working paths; UNSLOTH_KAGGLE_USE_TMP=1 moves if /tmp is roomier, 0 never moves."""
    if not is_kaggle_environment():
        return save_directory, None

    flag = os.environ.get("UNSLOTH_KAGGLE_USE_TMP", "").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return save_directory, None
    always = flag in _TRUE

    path = str(save_directory)
    if os.path.isabs(path):
        return save_directory, None

    resolved = os.path.abspath(path)
    working = os.path.abspath(KAGGLE_WORKING)
    try:
        inside = os.path.commonpath([resolved, working]) == working
    except Exception:
        # commonpath raises on different Windows drives.
        inside = False
    if not inside:
        return save_directory, None

    free_working = free_bytes(working)
    free_tmp = free_bytes(KAGGLE_TMP)
    if free_tmp is None or free_working is None:
        return save_directory, None
    if free_tmp <= free_working:
        return save_directory, None
    if not always:
        if need_bytes <= 0:
            return save_directory, None
        if free_working >= need_bytes:
            return save_directory, None
        if free_tmp < need_bytes:
            # /tmp cannot hold it either: keep the caller's path so its own guard raises the real error.
            return save_directory, None

    relative = os.path.relpath(resolved, working)
    target = os.path.join(KAGGLE_TMP, subdirectory, relative)
    try:
        os.makedirs(target, exist_ok = True)
    except Exception:
        return save_directory, None

    message = (
        f"Unsloth: Kaggle's working directory only has {_format_gb(free_working or 0)} free, "
        f"so the {what} goes to {target} instead ({_format_gb(free_tmp)} free). "
        f"/tmp is scratch space: it is NOT saved as kernel output, so copy or push "
        f"anything you want to keep before the session ends."
    )
    return target, message
