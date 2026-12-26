# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""On CUDA unified memory, copying an mmap view to the GPU is far slower than a pread buffer."""

import functools
import os

__all__ = ["pread_backend_kwargs", "safetensors_supports_backend"]

PREAD_ENV = "UNSLOTH_SAFETENSORS_PREAD"


def _env():
    value = (os.environ.get(PREAD_ENV) or "").strip().lower()
    if value in ("0", "off", "false", "no"):
        return False
    if value in ("1", "on", "true", "yes"):
        return True
    return None


@functools.lru_cache(maxsize = None)
def safetensors_supports_backend():
    # Another library may wrap safetensors.safe_open as (*args, **kwargs).
    try:
        from safetensors._safetensors_rust import safe_open

        text = getattr(safe_open, "__text_signature__", None) or ""
        if text:
            return "backend" in text
    except Exception:
        pass
    try:
        from packaging.version import Version

        import safetensors

        return Version(safetensors.__version__) >= Version("0.8.0rc1")
    except Exception:
        return False


_UMA = None


def _unified_memory_now():
    """Never creates a CUDA context."""
    global _UMA
    forced = os.environ.get("UNSLOTH_FORCE_UMA")
    if forced in ("0", "1"):
        return forced == "1"
    if _UMA is not None:
        return _UMA
    from .integrated_device import _cuda_context_exists, _is_hip_build, device_is_integrated_part

    if not _cuda_context_exists() or _is_hip_build():
        return False
    try:
        import torch

        count = torch.cuda.device_count()
        _UMA = count > 0 and all(device_is_integrated_part(i) for i in range(count))
    except Exception:
        return False
    return _UMA


def pread_backend_kwargs(device = "cpu"):
    """For opens whose tensors are each read once and copied to the GPU; host tensors should keep mmap."""
    value = _env()
    if value is False or str(device) != "cpu":
        return {}
    if value is None and not _unified_memory_now():
        return {}
    return {"backend": "pread"} if safetensors_supports_backend() else {}
