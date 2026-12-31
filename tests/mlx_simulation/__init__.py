# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

# Unsloth Zoo
"""import unsloth: Apple Silicon"""

from __future__ import annotations


def simulate_mlx_on_torch(*, fake_apple_silicon: bool = True):
    import torch  # noqa: F401

    if fake_apple_silicon:
        _spoof_apple_silicon_platform()

    from .mlx_helpers.array_proxy import patch_tensor_with_mlx_methods
    patch_tensor_with_mlx_methods()

    from . import mlx_stub
    mlx_stub.inject_into_sys_modules()

    from . import mlx_utils_stub
    mlx_utils_stub.inject_into_sys_modules()

    from . import mlx_nn_stub
    mlx_nn_stub.inject_into_sys_modules()

    from . import mlx_optimizers_stub
    mlx_optimizers_stub.inject_into_sys_modules()

    from . import mlx_lm_stub
    mlx_lm_stub.inject_into_sys_modules()

    from . import mlx_vlm_stub
    mlx_vlm_stub.inject_into_sys_modules()


_PLATFORM_SPOOFED = False

_SPOOF_CONSUMERS = frozenset({
    "unsloth",                  # unsloth
    "unsloth_zoo.mlx.runtime",
})


def _spoof_apple_silicon_platform():
    global _PLATFORM_SPOOFED
    if _PLATFORM_SPOOFED:
        return
    _PLATFORM_SPOOFED = True

    import platform
    import sys

    def _scoped(real, fake):
        def spoofed():
            name = sys._getframe(1).f_globals.get("__name__", "")
            return fake if name in _SPOOF_CONSUMERS else real()
        return spoofed

    if not hasattr(platform, "_orig_system_for_mlx_shim"):
        platform._orig_system_for_mlx_shim = platform.system
        platform.system = _scoped(platform._orig_system_for_mlx_shim, "Darwin")
    if not hasattr(platform, "_orig_machine_for_mlx_shim"):
        platform._orig_machine_for_mlx_shim = platform.machine
        platform.machine = _scoped(platform._orig_machine_for_mlx_shim, "arm64")


def mlx_is_simulated() -> bool:
    """needs real mlx"""
    import sys

    module = sys.modules.get("mlx.core") or sys.modules.get("mlx")
    if module is None:
        return False
    origin = f"{getattr(module, '__name__', '')} {getattr(module, '__file__', '') or ''}"
    return "mlx_simulation" in origin


def snapshot_modules(is_owned):
    import sys

    return {name: module for name, module in sys.modules.items() if is_owned(name)}


def restore_modules(saved, is_owned):
    """import unsloth_zoo; from unsloth_zoo.mlx.trainer import"""
    import sys
    import types

    disturbed = sorted(name for name in sys.modules if is_owned(name))
    for name in disturbed:
        sys.modules.pop(name, None)
    sys.modules.update(saved)

    for name in sorted(set(disturbed) | set(saved), key = lambda n: (n.count("."), n)):
        parent_name, _, child = name.rpartition(".")
        if not parent_name:
            continue
        parent = sys.modules.get(parent_name)
        if parent is None:
            continue
        if not isinstance(vars(parent).get(child, parent), types.ModuleType):
            continue  # a package may export a function named like its submodule, as mlx_lm does with generate
        module = sys.modules.get(name)
        if module is not None:
            setattr(parent, child, module)
        elif hasattr(parent, child):
            try:
                delattr(parent, child)
            except AttributeError:
                pass
