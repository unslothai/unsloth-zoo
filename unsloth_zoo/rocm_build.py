# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = ["is_rocm_torch", "rocm_version"]


def is_rocm_torch(torch_mod = None):
    """Falls back to a +rocm tag in torch.__version__ for builds that leave torch.version.hip unset."""
    if torch_mod is None:
        try:
            import torch as torch_mod
        except Exception:
            return False
    if getattr(getattr(torch_mod, "version", None), "hip", None):
        return True
    # Never str() a TorchVersion: Dynamo cannot trace its C str() under fullgraph.
    version = getattr(torch_mod, "__version__", None)
    if type(version) is not str:
        version = getattr(getattr(torch_mod, "version", None), "__version__", None)
    if type(version) is not str:
        version = str(version or "")
    return "rocm" in version.lower()


def rocm_version(torch_mod = None):
    if torch_mod is None:
        try:
            import torch as torch_mod
        except Exception:
            return None
    hip = getattr(getattr(torch_mod, "version", None), "hip", None)
    if hip:
        return str(hip)
    version = getattr(torch_mod, "__version__", None)
    if type(version) is not str:
        version = getattr(getattr(torch_mod, "version", None), "__version__", None)
    if type(version) is not str:
        version = str(version or "")
    _, _, tag = version.lower().partition("+rocm")
    return tag or None
