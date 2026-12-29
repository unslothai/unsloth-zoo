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

import functools

import torch

from unsloth_zoo.out_of_memory import is_out_of_memory

__all__ = ["install_kernel_load_retry"]

_ATTR = "_unsloth_loads_again"


def _loads_again(init_handles):
    @functools.wraps(init_handles)
    def _init_handles(self):
        if self.module is not None:
            return
        for last in (False, True):
            try:
                return init_handles(self)
            except RuntimeError as error:
                if not is_out_of_memory(error):
                    raise
                if hasattr(self, "_run"):
                    self._run = None  # Triton 3.5+ would take the kernel for loaded and launch None
                if last or torch.cuda.is_current_stream_capturing():
                    # PyTorch's own error: an older unsloth retries a step or a decode only after that one.
                    raise torch.cuda.OutOfMemoryError(
                        f"CUDA out of memory. Triton could not load the kernel {self.name} ({error})"
                    ) from error
            # Triton's memory is not PyTorch's: only PyTorch's own allocations give back the cache by themselves.
            torch.cuda.empty_cache()

    setattr(_init_handles, _ATTR, True)
    return _init_handles


def install_kernel_load_retry():
    if not torch.backends.cuda.is_built():  # also true for ROCm
        return False
    try:
        from triton.compiler.compiler import CompiledKernel
    except Exception:
        return False
    init_handles = getattr(CompiledKernel, "_init_handles", None)
    if init_handles is None:
        return False
    if not getattr(init_handles, _ATTR, False):
        CompiledKernel._init_handles = _loads_again(init_handles)
    return True
