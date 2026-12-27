# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""With emulate_precision_casts, newer torch rejects each start's first cached graph if libdevice is set late."""

__all__ = ["patch_libdevice_before_lookup"]

import functools
import os

_FLAG = "_unsloth_libdevice_before_lookup"


def _toolkit_has_libdevice():
    """Without the file torch's function warns, which a cached start must not start doing."""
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
