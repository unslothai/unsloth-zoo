# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import types

from conftest import _GUARDED_BARE_MODULES, _is_from_pytest_tmp


def _module(path):
    module = types.ModuleType("moe_utils")
    if path is not None:
        module.__file__ = path
    return module


def test_moe_utils_is_the_guarded_bare_name():
    assert "moe_utils" in _GUARDED_BARE_MODULES


def test_a_copy_from_a_pytest_temp_directory_is_a_leak(tmp_path_factory):
    real = tmp_path_factory.mktemp("compile_location") / "moe_utils.py"
    assert _is_from_pytest_tmp(_module(str(real)))


def test_the_ci_lane_compile_folder_is_not_a_leak():
    # These copies stay valid all job.
    assert not _is_from_pytest_tmp(
        _module("/home/runner/work/unsloth-zoo/unsloth-zoo/.lanes/compiled-pyproject/moe_utils.py")
    )


def test_the_default_compiled_cache_is_not_a_leak():
    assert not _is_from_pytest_tmp(_module("unsloth_compiled_cache/moe_utils.py"))


def test_a_module_with_no_file_is_not_reported():
    assert not _is_from_pytest_tmp(_module(None))
    assert not _is_from_pytest_tmp(None)


# Apple Silicon gets a bare bitsandbytes module (issue 1217).

from conftest import _GUARDED_MODULES, _is_module_stub, _is_unsloth_stub


def _stub_module(name, marked):
    module = types.ModuleType(name)
    if marked:
        module.IS_UNSLOTH_STUB = True
    return module


def test_the_bitsandbytes_names_are_guarded():
    assert "bitsandbytes.nn" in _GUARDED_MODULES


def test_the_zoo_stub_is_not_a_leak():
    stub = _stub_module("bitsandbytes.nn", marked = True)
    assert _is_module_stub(stub)
    assert _is_unsloth_stub(stub)


def test_an_unmarked_substitute_is_still_a_leak():
    assert not _is_unsloth_stub(_stub_module("bitsandbytes.functional", marked = False))
    assert not _is_unsloth_stub(None)


def test_the_real_wheel_is_not_a_stub():
    assert not _is_unsloth_stub(_module("/usr/lib/python3/bitsandbytes/nn/__init__.py"))
