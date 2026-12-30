# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "is_mlx_available",
]

import functools
import importlib.util
import os
import platform


@functools.cache
def is_mlx_available() -> bool:
    return (
        os.environ.get("UNSLOTH_FORCE_GPU_PATH", "0") != "1"
        and platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and importlib.util.find_spec("mlx") is not None
    )


_FOLDER_BUILDER = "datasets.packaged_modules.folder_based_builder.folder_based_builder"


# Both patch modules the folder builder has imported by then, so neither adds an import.
_DATASET_GUARDS = {
    "datasets_folder_metadata": "patch_datasets_folder_metadata_file_name",
    "datasets_brotli_parquet": "patch_datasets_brotli_parquet",
}


def _load_dataset_guard(name):
    """Loads one guard file alone: __init__ imports torch and GPU kernels MLX lacks."""
    import sys
    import types

    module_name = f"unsloth_zoo.mlx._guard_{name}"
    module = sys.modules.get(module_name)
    if module is None:
        root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "temporary_patches")
        spec = importlib.util.spec_from_file_location(module_name, os.path.join(root, f"{name}.py"))
        if spec is None:
            return None
        common_name = "unsloth_zoo.mlx.common"
        common = types.ModuleType(common_name)
        common.TEMPORARY_PATCHES = []
        previous = sys.modules.get(common_name)
        sys.modules[common_name] = common
        try:
            module = importlib.util.module_from_spec(spec)
            module.__package__ = "unsloth_zoo.mlx"
            spec.loader.exec_module(module)
        except Exception:
            return None
        finally:
            if previous is None:
                sys.modules.pop(common_name, None)
            else:
                sys.modules[common_name] = previous
        sys.modules[module_name] = module
    return getattr(module, _DATASET_GUARDS[name], None)


def _apply_dataset_guards():
    for name in _DATASET_GUARDS:
        try:
            patch = _load_dataset_guard(name)
            if patch is not None:
                patch()
        except Exception:
            pass


class _FolderBuilderGuardFinder:
    """Installed right after datasets loads its folder builder, so MLX startup skips datasets."""

    _unsloth_folder_guard = True

    def find_spec(self, fullname, path = None, target = None):
        if fullname != _FOLDER_BUILDER:
            return None
        import sys

        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = getattr(spec, "loader", None)
        exec_module = getattr(loader, "exec_module", None)
        if exec_module is None:
            return spec

        class _Loader:
            def __getattr__(self, name):
                return getattr(loader, name)

            def create_module(self, spec):
                return loader.create_module(spec)

            def exec_module(self, module):
                exec_module(module)
                _apply_dataset_guards()

        spec.loader = _Loader()
        return spec


def install_mlx_security_patches():
    """Device-independent guards the GPU and CPU paths get from temporary_patches; idempotent."""
    import sys

    if _FOLDER_BUILDER in sys.modules:
        _apply_dataset_guards()
        return
    if not any(getattr(finder, "_unsloth_folder_guard", False) for finder in sys.meta_path):
        sys.meta_path.insert(0, _FolderBuilderGuardFinder())
