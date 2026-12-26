# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""NVRTC finds its builtins DLL through PATH, not os.add_dll_directory; run before the first NVRTC kernel."""

from __future__ import annotations

import glob
import os
import sys
from typing import Callable, Optional

__all__ = ["expose_torch_lib_to_nvrtc"]


def _torch_lib_dir() -> Optional[str]:
    """Must not import torch."""
    try:
        from importlib.util import find_spec

        spec = find_spec("torch")
    except (ImportError, ValueError):
        return None
    for root in (spec.submodule_search_locations or ()) if spec else ():
        lib = os.path.join(root, "lib")
        if os.path.isdir(lib):
            return lib
    return None


def _loads_by_name(name: str, environ = os.environ) -> bool:
    """Looked up on disk, never loaded: a load probe could run a DLL planted in the current folder."""
    dirs = [os.path.dirname(exe) for exe in (sys.executable, getattr(sys, "_base_executable", None)) if exe]
    root = environ.get("SystemRoot") or environ.get("windir")
    if root:
        dirs += [os.path.join(root, "System32"), os.path.join(root, "System"), root]
    dirs += [entry for entry in environ.get("PATH", "").split(os.pathsep) if entry]
    for folder in dirs:
        try:
            if os.path.isfile(os.path.join(os.path.expandvars(folder.strip('"')), name)):
                return True
        except (OSError, ValueError, TypeError):
            continue
    return False


def expose_torch_lib_to_nvrtc(
    platform: str = sys.platform,
    torch_lib_dir: Callable[[], Optional[str]] = _torch_lib_dir,
    loads_by_name: Callable[[str], bool] = _loads_by_name,
    environ = os.environ,
) -> bool:
    """Returns True when PATH changed; never raises."""
    if platform != "win32":
        return False
    try:
        lib = torch_lib_dir()
        if not lib:
            return False
        builtins = sorted(glob.glob(os.path.join(lib, "nvrtc-builtins64_*.dll")))
        if not builtins:
            return False
        path = environ.get("PATH", "")
        norm = os.path.normcase(os.path.normpath(lib))
        if any(
            os.path.normcase(os.path.normpath(entry)) == norm
            for entry in path.split(os.pathsep)
            if entry
        ):
            return False
        if all(loads_by_name(os.path.basename(dll)) for dll in builtins):
            return False
        environ["PATH"] = lib + (os.pathsep + path if path else "")
        return True
    except Exception:
        return False
