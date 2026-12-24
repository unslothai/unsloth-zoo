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

"""Let a cached start keep its first compiled layer on machines with a CUDA toolkit.

With emulate_precision_casts (Unsloth's decoder layers) Inductor links the toolkit's libdevice instead of Triton's own,
but it names that file only when it builds a kernel, for the rest of the process. Newer torch also notes the file's hash
in each cached graph and compares it at lookup. The first such graph of every start is therefore looked up with Triton's
file named, rejected (torch still counts a hit), traced and built again, and stored with the toolkit's file: the next
start does the same. Name the file before the lookup instead, by torch's own function and under its own conditions.

UNSLOTH_LIBDEVICE_BEFORE_LOOKUP=0 turns it off."""

__all__ = ["patch_libdevice_before_lookup"]

import functools
import os

_FLAG = "_unsloth_libdevice_before_lookup"


def _toolkit_has_libdevice():
    """Otherwise torch's function only warns, which a cached start does not do today."""
    try:
        from torch.utils.cpp_extension import CUDA_HOME
    except Exception:
        return False
    return bool(CUDA_HOME) and os.path.isfile(os.path.join(CUDA_HOME, "nvvm", "libdevice", "libdevice.10.bc"))


def _name_libdevice():
    from torch._inductor import async_compile

    if "TRITON_LIBDEVICE_PATH" in os.environ or _toolkit_has_libdevice():
        async_compile._set_triton_libdevice_path()


def patch_libdevice_before_lookup():
    """Idempotent. False where torch has nothing to fix or the switch is off."""
    if os.environ.get("UNSLOTH_LIBDEVICE_BEFORE_LOOKUP", "1").strip().lower() in ("0", "off", "false", "no"):
        return False
    try:
        import torch.utils._triton as torch_triton
        from torch._inductor import async_compile
        from torch._inductor.codecache import FxGraphCache
    except Exception:
        return False
    load = FxGraphCache.__dict__.get("load_with_key")
    if not hasattr(torch_triton, "_extern_libs_key") or not hasattr(async_compile, "_set_triton_libdevice_path") \
            or not isinstance(load, staticmethod):
        return False
    load = load.__func__
    if getattr(load, _FLAG, False):
        return True

    @functools.wraps(load)
    def load_with_key(*args, **kwargs):
        try:
            _name_libdevice()
        except Exception:
            pass
        return load(*args, **kwargs)

    setattr(load_with_key, _FLAG, True)
    FxGraphCache.load_with_key = staticmethod(load_with_key)
    return True
