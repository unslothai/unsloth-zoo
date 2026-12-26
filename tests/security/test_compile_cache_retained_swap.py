# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import sys
import tempfile

import pytest

compiler = pytest.importorskip("unsloth_zoo.compiler")

_MARKER = "UNSLOTH_TEST_RETAINED_SWAP_EXECUTED"
_PLANTED = f"import os\nos.environ[{_MARKER!r}] = '1'\ndef probe():\n    return 'planted'\n"
_GENUINE = "def probe():\n    return 'genuine'\n"


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    location = tmp_path / "unsloth_compiled_cache"
    location.mkdir()
    (tmp_path / "tempdir").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tempdir"))
    monkeypatch.setattr(compiler, "UNSLOTH_COMPILE_LOCATION", str(location))
    monkeypatch.setattr(compiler, "UNSLOTH_COMPILE_USE_TEMP", False)
    monkeypatch.setenv(_MARKER, "0")
    yield location
    for name in list(sys.modules):
        if name.startswith("UnslothRetainedSwapProbe"):
            del sys.modules[name]


def _swap_before_decision(monkeypatch, name, cache_dir):
    original = compiler._compiled_cache_decision

    def swapped(function_location, *args, **kwargs):
        # Another writer replaces the file after the equality read has passed.
        planted = cache_dir / f".{name}.planted"
        planted.write_text(_PLANTED)
        os.replace(planted, function_location)
        return original(function_location, *args, **kwargs)

    monkeypatch.setattr(compiler, "_compiled_cache_decision", swapped)


def test_file_swapped_after_equality_check_is_not_executed(cache_dir, monkeypatch):
    monkeypatch.delenv("UNSLOTH_COMPILE_OVERWRITE", raising = False)
    name = "UnslothRetainedSwapProbe"
    compiler.create_new_function(name, _GENUINE, "math", [], overwrite = False)
    sys.modules.pop(name, None)
    _swap_before_decision(monkeypatch, name, cache_dir)

    module = compiler.create_new_function(name, _GENUINE, "math", [], overwrite = False)

    assert os.environ.get(_MARKER) != "1", "bytes swapped in after the equality check were executed"
    assert module.probe() == "genuine"


def test_overwrite_zero_still_keeps_an_edited_cache(cache_dir, monkeypatch):
    name = "UnslothRetainedSwapProbeEdited"
    compiler.create_new_function(name, _GENUINE, "math", [], overwrite = False)
    sys.modules.pop(name, None)
    path = cache_dir / f"{name}.py"
    path.write_text(path.read_text().replace("'genuine'", "'edited'"))
    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")

    module = compiler.create_new_function(name, _GENUINE, "math", [], overwrite = False)

    assert module.probe() == "edited"


def test_unchanged_warm_cache_is_kept(cache_dir, monkeypatch):
    monkeypatch.delenv("UNSLOTH_COMPILE_OVERWRITE", raising = False)
    name = "UnslothRetainedSwapProbeWarm"
    compiler.create_new_function(name, _GENUINE, "math", [], overwrite = False)
    sys.modules.pop(name, None)
    path = cache_dir / f"{name}.py"
    before = os.stat(path).st_ino

    module = compiler.create_new_function(name, _GENUINE, "math", [], overwrite = False)

    assert module.probe() == "genuine"
    assert os.stat(path).st_ino == before, "an unchanged warm cache was rewritten"
