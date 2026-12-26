# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Import only under TRITON_INTERPRET=1."""

from __future__ import annotations

import contextlib
import os
from types import SimpleNamespace

import torch

assert os.environ.get("TRITON_INTERPRET") == "1", "start this process with TRITON_INTERPRET=1"


def _patch_interpreter_bf16_dot():
    """The interpreter's tl.dot multiplies bf16 as raw uint16."""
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
except Exception as error:
    INTERPRETER_UNAVAILABLE = f"{type(error).__name__}: {error}"


@contextlib.contextmanager
def cpu_gather_attn(capability = (10, 0)):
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
