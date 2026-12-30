# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Studio's server loads these files by path for its memory estimate, without importing the package."""

import pathlib
import subprocess
import sys

import pytest

PACKAGE = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo"

_LOAD = """
import importlib.util, sys

class NoPackage:
    def find_spec(self, name, path = None, target = None):
        if name.split(".")[0] in ("unsloth", "unsloth_zoo"):
            raise ImportError(f"{name} was imported while the file loads")

sys.meta_path.insert(0, NoPackage())
spec = importlib.util.spec_from_file_location("_alone", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
assert callable(getattr(module, sys.argv[2]))
"""


@pytest.mark.parametrize(
    "file, function",
    [
        ("block_swap.py", "estimate_training_reserve_bytes"),
        ("device_map_planner.py", "_lora_training_bytes"),
    ],
)
def test_the_file_loads_without_the_package(file, function):
    out = subprocess.run(
        [sys.executable, "-c", _LOAD, str(PACKAGE / file), function],
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert out.returncode == 0, out.stderr[-2000:]
