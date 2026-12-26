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

"""Before cuBLASLt 13.11 (cublasLtGetVersion() 131100) a bf16/fp16 GEMM with the bias inside loses precision on RTX 50 class GPUs. Compute capability 12.0: vLLM adds the bias as a second op. 12.1 (RTX Spark, DGX Spark), where some products without a bias are wrong too: PyTorch's bf16 reduced precision reduction is off, which costs nothing there."""

import ctypes
import importlib.util
import os
import sys

import torch

_FIXED_IN = 131100
_VLLM_LINEAR = "vllm.model_executor.layers.linear"
_affected = False
_module = None


def _cublaslt_version():
    try:
        if sys.platform == "win32":
            find = ctypes.windll.kernel32.GetModuleHandleW
            find.restype, find.argtypes = ctypes.c_void_p, [ctypes.c_wchar_p]
            handle = find("cublasLt64_13.dll")
            if not handle:
                return None
            library = ctypes.CDLL("cublasLt64_13.dll", handle = handle)
        else:
            library = ctypes.CDLL("libcublasLt.so.13", mode = os.RTLD_NOLOAD | os.RTLD_NOW)
        return int(library.cublasLtGetVersion())
    except Exception:
        return None


def _is_affected(capability = (12, 0)):
    return any(
        tuple(torch.cuda.get_device_capability(i)) == capability for i in range(torch.cuda.device_count())
    ) and (_cublaslt_version() or 0) < _FIXED_IN


def _add_bias(out, bias):
    # torch.compile fuses an add of the same shape after x @ W.T back into one GEMM, so 2-D outputs are lifted to 3-D.
    return (out.unsqueeze(0) + bias).squeeze(0) if out.dim() == 2 else out + bias


def _patch():
    global _module
    if _module is None or not _affected:
        return
    method, _module = _module.UnquantizedLinearMethod, None
    original = method.apply

    def apply(self, layer, x, bias = None):
        if (
            bias is None
            or bias.dtype not in (torch.bfloat16, torch.float16)
            # One row is right as it is; compiled code must not branch on the row count.
            or (not torch.compiler.is_compiling() and x.numel() == x.shape[-1])
        ):
            return original(self, layer, x, bias)
        return _add_bias(original(self, layer, x, None), bias)

    method.apply = apply


def _guarded(step):
    try:
        step()
    except Exception as error:
        print(f"Unsloth: could not work around the cuBLAS bias bug on this GPU ({error!r}).")


def _cuda_started():
    global _affected
    _affected = _affected or _is_affected()
    _patch()


def _imported(module):
    global _module
    _module = module
    _guarded(_patch)


def _reduction_off():
    if not _is_affected((12, 1)):
        return
    matmul = torch.backends.cuda.matmul
    # Anything but PyTorch's default is the user's choice.
    if matmul.allow_bf16_reduced_precision_reduction and getattr(
        matmul, "allow_bf16_reduced_precision_reduction_split_k", True
    ):
        matmul.allow_bf16_reduced_precision_reduction = False


class _AfterImport:
    def find_spec(self, name, path = None, target = None):
        if name != _VLLM_LINEAR:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.loader is not None:
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                _imported(module)

            spec.loader.exec_module = exec_module
        return spec


def _is_wanted():
    if os.environ.get("UNSLOTH_BIASED_LINEAR_FIX", "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    return int((torch.version.cuda or "0").split(".")[0]) >= 13


def register_reduction():
    """Any process that imports unsloth_zoo, and vLLM's workers; the GPU is checked only once CUDA starts."""
    if _is_wanted():
        torch.cuda._lazy_call(lambda: _guarded(_reduction_off))


def register():
    """Checks the GPU only once CUDA starts, and patches only once vLLM's linear module has finished importing: earlier, forked workers and circular imports break."""
    if not _is_wanted():
        return
    register_reduction()
    if _VLLM_LINEAR in sys.modules:
        _imported(sys.modules[_VLLM_LINEAR])
    else:
        sys.meta_path.insert(0, _AfterImport())
    torch.cuda._lazy_call(lambda: _guarded(_cuda_started))
