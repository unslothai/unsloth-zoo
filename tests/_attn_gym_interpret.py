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

"""Test helper: run the vendored gather_attn Triton kernels on CPU tensors under TRITON_INTERPRET=1.

Import only in a process started with TRITON_INTERPRET=1 (the kernels must be decorated as
interpreted functions). ``cpu_gather_attn()`` registers the CUDA implementations of the custom ops
for CPU, reports a datacenter Blackwell device and makes ``torch.cuda.device`` a no-op, so the
fused path (including its schedule choice) runs as it would on SM100."""

from __future__ import annotations

import contextlib
import os
from types import SimpleNamespace

import torch

assert os.environ.get("TRITON_INTERPRET") == "1", "start this process with TRITON_INTERPRET=1"


def _patch_interpreter_bf16_dot():
    """The interpreter stores bf16 as raw uint16 and its tl.dot multiplies those integers; widen first."""
    import numpy as np
    import triton.language as tl
    from triton.runtime import interpreter

    builder = interpreter.InterpreterBuilder
    if getattr(builder.create_dot, "_unsloth_bf16", False):
        return
    real = builder.create_dot

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        def widen(x):
            if x.dtype.scalar == tl.bfloat16:
                data = interpreter._convert_float(x.data, tl.bfloat16, tl.float32, None).view(np.float32)
                return interpreter.TensorHandle(data, tl.float32)
            return x
        return real(self, widen(a), widen(b), d, input_precision, max_num_imprecise_acc)

    create_dot._unsloth_bf16 = True
    builder.create_dot = create_dot


try:
    _patch_interpreter_bf16_dot()
    INTERPRETER_UNAVAILABLE = None
except Exception as error:  # another Triton's interpreter internals: the worker reports a skip
    INTERPRETER_UNAVAILABLE = f"{type(error).__name__}: {error}"


@contextlib.contextmanager
def cpu_gather_attn(capability = (10, 0)):
    """Fused gather_attn on CPU tensors, interpreted, as if on a GPU of ``capability``."""
    from _attn_gym_compile_cases import cpu_ops

    props = SimpleNamespace(
        shared_memory_per_block_optin = 232448, major = capability[0], minor = capability[1],
        multi_processor_count = 148, name = "interpreted",
    )
    saved = (torch.cuda.get_device_capability, torch.cuda.get_device_properties)
    torch.cuda.get_device_capability = lambda *a, **k: capability
    torch.cuda.get_device_properties = lambda *a, **k: props
    old_env = os.environ.get("UNSLOTH_ATTN_GYM_AUTOTUNE")
    os.environ["UNSLOTH_ATTN_GYM_AUTOTUNE"] = "0"
    try:
        with cpu_ops():
            yield
    finally:
        torch.cuda.get_device_capability, torch.cuda.get_device_properties = saved
        if old_env is None:
            os.environ.pop("UNSLOTH_ATTN_GYM_AUTOTUNE", None)
        else:
            os.environ["UNSLOTH_ATTN_GYM_AUTOTUNE"] = old_env
