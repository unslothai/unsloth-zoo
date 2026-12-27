# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib.util
import os
import pathlib
import sys

_NAME = "_unsloth_zoo_tests_conftest"


def bootstrap() -> None:
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    if _NAME in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        _NAME, pathlib.Path(__file__).resolve().with_name("conftest.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[_NAME] = module
    spec.loader.exec_module(module)
