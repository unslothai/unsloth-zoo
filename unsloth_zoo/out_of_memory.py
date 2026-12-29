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

"""One answer to "did the GPU run out of memory": PyTorch and the driver raise different errors for it."""

import re
import sys

import torch

__all__ = ["is_out_of_memory", "out_of_memory_errors"]

_OUT_OF_MEMORY = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


# What a full card says, not any text with these words: a user's message or a host limit must not start a retry.
_FULL_CARD = re.compile(
    r"^(?:[\w.]+: )*(?:Triton Error \[)?(?:CUDA|HIP|XPU|NPU|MPS)(?: backend| driver)?(?: error)?\]?:?(?: +Code: \d+, \w+:)? "
    r"[Oo]ut of memory\b"
    r"|\A\s*out of memory\s*\Z"  # cudaGetErrorString alone
    r"|\b(?:cudaErrorMemoryAllocation|hipErrorOutOfMemory|CUDA_ERROR_OUT_OF_MEMORY)\b"
    r"|\b(?:CU|HIP)[A-Z]+_(?:STATUS_)?ALLOC_FAILED\b",
    re.MULTILINE,
)


def is_out_of_memory(error):
    """PyTorch's allocator raises OutOfMemoryError. The driver (a kernel load, a stream, a graph) raises
    torch.AcceleratorError "CUDA error: out of memory", a plain RuntimeError before torch 2.8, and a library
    such as cuBLAS "CUBLAS_STATUS_ALLOC_FAILED". Other errors, such as an illegal address, are no reason to try again."""
    if isinstance(error, _OUT_OF_MEMORY):
        return True
    if not isinstance(error, RuntimeError) or torch.compiler.is_dynamo_compiling():
        return False  # Dynamo cannot trace the search
    return _FULL_CARD.search(str(error)) is not None


def out_of_memory_errors():
    """`except out_of_memory_errors():` catches both. Python evaluates it only once something was raised."""
    if torch.compiler.is_dynamo_compiling():
        return (_OUT_OF_MEMORY,)  # nothing runs while tracing, and torch 2.6 cannot trace sys.exc_info
    error = sys.exc_info()[1]
    if is_out_of_memory(error):
        return (_OUT_OF_MEMORY, type(error))
    return (_OUT_OF_MEMORY,)
