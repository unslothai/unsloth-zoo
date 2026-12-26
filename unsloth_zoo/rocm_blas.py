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

"""ROCm RDNA GEMM backend choice (rocBLAS vs hipBLASLt).

UNSLOTH_ROCM_PREFER_ROCBLAS: ``1`` rocBLAS, ``0`` hipBLASLt, unset = rocBLAS at import, then hipBLASLt for training
only where measured faster (gfx1151, Linux, HIP >= 7.13, LoRA on 16-bit or quantized models; not full finetuning,
ROCm 7.12 or Windows). generate() of a quantized model runs on rocBLAS again, it is slower on hipBLASLt.
A TORCH_BLAS_PREFER_HIPBLASLT / TORCH_BLAS_PREFER_CUBLASLT pin always wins."""

import contextlib
import os
import sys

try:
    from .rocm_build import is_rocm_torch, rocm_version
except ImportError:  # loaded by file path (tests)
    import importlib.util as _importlib_util

    _spec = _importlib_util.spec_from_file_location(
        "_unsloth_zoo_rocm_build", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rocm_build.py")
    )
    _rocm_build = _importlib_util.module_from_spec(_spec)
    _spec.loader.exec_module(_rocm_build)
    is_rocm_torch, rocm_version = _rocm_build.is_rocm_torch, _rocm_build.rocm_version

__all__ = [
    "RDNA_ARCHES",
    "HIPBLASLT_TRAINING_ARCHES",
    "prefer_rocblas_flag",
    "user_pinned",
    "import_backend",
    "training_backend",
    "set_blas_backend",
    "apply_training_blas_backend",
    "generation_blas",
    "ROCM_BLAS_STATE",
]

ENV = "UNSLOTH_ROCM_PREFER_ROCBLAS"
USER_PINS = ("TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT")
# RDNA2/3/3.5/4; CDNA (MI, gfx9xx) is excluded on purpose.
RDNA_ARCHES = frozenset({
    "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036",
    "gfx1100", "gfx1101", "gfx1102", "gfx1103",
    "gfx1150", "gfx1151", "gfx1152", "gfx1200", "gfx1201",
})
# The graphics part of older Ryzen processors (Vega), often visible beside a Radeon card.
VEGA_IGPU_ARCHES = frozenset({"gfx902", "gfx909", "gfx90c"})
# Measured archs only; widen with evidence.
HIPBLASLT_TRAINING_ARCHES = frozenset({"gfx1151"})
HIPBLASLT_TRAINING_MIN_HIP = (7, 13)
# user_pinned is read before the import block's own TORCH_BLAS_PREFER_* setdefaults.
ROCM_BLAS_STATE = {}


def prefer_rocblas_flag(environ = None):
    """True / False for an explicit UNSLOTH_ROCM_PREFER_ROCBLAS, None when unset or unrecognised."""
    value = (environ if environ is not None else os.environ).get(ENV)
    if value is None:
        return None
    value = value.strip().lower()
    if value in ("1", "on", "true", "yes"):
        return True
    if value in ("0", "off", "false", "no"):
        return False
    return None


def user_pinned(environ = None):
    return _user_pinned(environ if environ is not None else os.environ)


def _user_pinned(environ):
    return any(k in environ for k in USER_PINS)


def import_backend(arch, environ = None):
    """Backend to select when unsloth_zoo is imported: "rocblas", "hipblaslt" or None (leave torch alone)."""
    environ = environ if environ is not None else os.environ
    if arch not in RDNA_ARCHES or _user_pinned(environ):
        return None
    return "hipblaslt" if prefer_rocblas_flag(environ) is False else "rocblas"


def _version_at_least(version, minimum):
    try:
        parts = str(version).split("+")[0].split(".")
        return (int(parts[0]), int(parts[1])) >= tuple(minimum)
    except Exception:
        return False


def training_backend(arch, environ = None, user_pinned = None, hip_version = None, platform = None,
                     full_finetuning = False, quantized = False):
    """Backend to select when a model is prepared for training, or None (keep the import-time choice)."""
    environ = environ if environ is not None else os.environ
    if user_pinned is None:
        user_pinned = _user_pinned(environ)
    if arch not in RDNA_ARCHES or user_pinned:
        return None
    flag = prefer_rocblas_flag(environ)
    if flag is False:
        return "hipblaslt"
    if flag is not None:
        return None
    platform = sys.platform if platform is None else platform
    if (arch in HIPBLASLT_TRAINING_ARCHES and platform.startswith("linux") and not full_finetuning and not quantized
            and _version_at_least(hip_version, HIPBLASLT_TRAINING_MIN_HIP)):
        return "hipblaslt"
    return None


def set_blas_backend(torch_module, backend):
    """True only if preferred_blas_library() reads the backend back: Windows ROCm torch ignores the setter."""
    setter = getattr(getattr(torch_module, "backends", None), "cuda", None)
    setter = getattr(setter, "preferred_blas_library", None)
    if not callable(setter):
        return False
    want = "cublaslt" if backend == "hipblaslt" else "cublas"
    try:
        setter(want)
        got = str(setter()).rsplit(".", 1)[-1].lower()
    except Exception:
        return False
    return got == want


def _warn_not_applied(backend):
    import warnings
    warnings.warn(
        f"Unsloth: {ENV} asked for {backend}, but this torch build ignores the runtime BLAS setter. "
        f"Set TORCH_BLAS_PREFER_HIPBLASLT={'1' if backend == 'hipblaslt' else '0'} before starting Python instead.",
        stacklevel = 2,
    )


def _arch_name(props):
    return str(getattr(props, "gcnArchName", "") or "").split(":")[0].strip()


def _model_cards(model):
    """Indices of the cards a model's weights are on."""
    try:
        return sorted({p.device.index for p in model.parameters() if p.device.type == "cuda"})
    except Exception:
        return []


def visible_archs(torch_module):
    """The chips of all visible cards of a ROCm torch."""
    try:
        if not is_rocm_torch(torch_module):
            return set()
        cuda = torch_module.cuda
        return {_arch_name(cuda.get_device_properties(i)) for i in range(int(cuda.device_count()))}
    except Exception:
        return set()


def rocm_arch(torch_module, cards = None):
    """Arch for the process-wide BLAS choice over `cards`, unset: every visible one. "" if any is not RDNA, else an
    unmeasured arch if any, so the hipBLASLt training default needs every one of them measured. The graphics of an
    older Ryzen, if only visible, does not count beside another card."""
    try:
        if not is_rocm_torch(torch_module):
            return ""
        cuda = torch_module.cuda
        count = getattr(cuda, "device_count", None)
        count = max(int(count()), 1) if callable(count) else 1
        archs = sorted({_arch_name(cuda.get_device_properties(i)) for i in cards or range(count)})
        if not cards:
            archs = [arch for arch in archs if arch not in VEGA_IGPU_ARCHES] or archs
    except Exception:
        return ""
    if len(archs) == 1:
        return archs[0]
    if not archs or any(arch not in RDNA_ARCHES for arch in archs):
        return ""
    unmeasured = [arch for arch in archs if arch not in HIPBLASLT_TRAINING_ARCHES]
    return (unmeasured or archs)[0]


def _is_quantized(model):
    if model is None:
        return False
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        return True
    return getattr(getattr(model, "config", None), "quantization_config", None) is not None


def apply_training_blas_backend(torch_module = None, model = None, full_finetuning = False):
    """Called from prepare_model_for_training. Returns the backend selected, or None."""
    if torch_module is None:
        torch_module = sys.modules.get("torch")
        if torch_module is None:
            return None
    ROCM_BLAS_STATE["arch"] = rocm_arch(torch_module, _model_cards(model))
    quantized = ROCM_BLAS_STATE["quantized"] = _is_quantized(model)
    backend = training_backend(ROCM_BLAS_STATE["arch"], user_pinned = ROCM_BLAS_STATE.get("user_pinned"),
                               hip_version = rocm_version(torch_module),
                               full_finetuning = full_finetuning,
                               # An older unsloth does not enter generation_blas: its GRPO would generate slower.
                               quantized = quantized and not generation_blas.wired)
    ROCM_BLAS_STATE["training"] = backend
    if backend is None:
        # The default switch is process-wide: undo it for out-of-scope training.
        if ROCM_BLAS_STATE.pop("auto_switched", False):
            set_blas_backend(torch_module, "rocblas")
        return None
    applied = set_blas_backend(torch_module, backend)
    ROCM_BLAS_STATE["applied"] = applied
    if applied and prefer_rocblas_flag() is None:
        ROCM_BLAS_STATE["auto_switched"] = True
    if not applied and prefer_rocblas_flag() is False:
        _warn_not_applied(backend)
    if applied and os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
        print(f"Unsloth: ROCm {ROCM_BLAS_STATE['arch']} training GEMMs use {backend} "
              f"(set {ENV}=1 for rocBLAS).")
    return backend if applied else None


_GENERATING = [0]


@contextlib.contextmanager
def _rocblas_for_generation():
    torch_module = sys.modules.get("torch")
    _GENERATING[0] += 1
    try:
        if _GENERATING[0] == 1:
            set_blas_backend(torch_module, "rocblas")
        yield
    finally:
        _GENERATING[0] -= 1
        if _GENERATING[0] == 0 and ROCM_BLAS_STATE.get("auto_switched"):
            set_blas_backend(torch_module, "hipblaslt")


def generation_blas():
    """Scope of one generate(): rocBLAS if our default moved a quantized model to hipBLASLt, else nothing changes."""
    if _GENERATING[0] or (ROCM_BLAS_STATE.get("auto_switched") and ROCM_BLAS_STATE.get("quantized")):
        return _rocblas_for_generation()
    return contextlib.nullcontext()


# Set by unsloth when its generate enters the scope.
generation_blas.wired = False
