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

"""vLLM plugin: linear layers with a bias on compute capability 12.0 (RTX 50, RTX PRO Blackwell).

cuBLASLt 13 before 13.11 can add the partial sums of x @ W.T + bias onto the bias in bf16 / fp16 and lose them. With 64 or
more sequences decoded at once, Qwen2.5 log-probs were up to 17 nats off. x @ W.T alone is right, so the bias is added by a
second op. UNSLOTH_BIASED_LINEAR_FIX=0 opts out."""

import ctypes
import importlib.util
import os
import sys

import torch

_FIXED_IN = 131100  # cublasLtGetVersion() of cuBLAS 13.11, the first one measured without the bug
_VLLM_LINEAR = "vllm.model_executor.layers.linear"
_affected = False
_module = None  # vLLM's linear module: imported, not patched yet


def _cublaslt_version():
    """Version of the cuBLASLt 13 this process has loaded, or None."""
    try:
        library = ctypes.CDLL("libcublasLt.so.13", mode = os.RTLD_NOLOAD | os.RTLD_NOW)
        return int(library.cublasLtGetVersion())
    except Exception:
        return None


def _is_affected():
    return (_cublaslt_version() or 0) < _FIXED_IN and any(
        tuple(torch.cuda.get_device_capability(i)) == (12, 0) for i in range(torch.cuda.device_count())
    )


def _add_bias(out, bias):
    # Not right behind the GEMM: torch.compile fuses x @ W.T followed by an add of the same shape back into one GEMM.
    return (out.unsqueeze(0) + bias).squeeze(0) if out.dim() == 2 else out + bias


def _patch():
    # Needs both, in either order: vLLM's linear module fully imported, and CUDA started on an affected card.
    global _module
    if _module is None or not _affected:
        return
    method, _module = _module.UnquantizedLinearMethod, None
    original = method.apply

    def apply(self, layer, x, bias = None):
        if (
            bias is None
            or bias.dtype not in (torch.bfloat16, torch.float16)
            # One row is right as it is, and one op is faster. Compiled code must not depend on the row count.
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


class _AfterImport:
    """Hands over vLLM's linear module once it is complete. vLLM can start CUDA while it is still importing, so
    importing the module at that moment would be circular."""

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


def register():
    """vLLM calls this in every engine and worker process (spawned, Ray). The card is looked at when the process itself
    starts CUDA: starting it here would be too early for processes that fork."""
    if os.environ.get("UNSLOTH_BIASED_LINEAR_FIX", "1").strip().lower() in ("0", "false", "off", "no"):
        return
    if int((torch.version.cuda or "0").split(".")[0]) < 13:
        return
    if _VLLM_LINEAR in sys.modules:
        _imported(sys.modules[_VLLM_LINEAR])
    else:
        sys.meta_path.insert(0, _AfterImport())
    torch.cuda._lazy_call(lambda: _guarded(_cuda_started))
