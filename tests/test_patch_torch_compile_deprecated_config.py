# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

torch = pytest.importorskip("torch")
import torch._dynamo.config as dynamo_config

from unsloth_zoo.patching_utils import patch_torch_compile


class _DeprecatedEntry:
    deprecated = True

    def __init__(self, entry):
        self._entry = entry

    def __getattr__(self, name):
        return getattr(self._entry, name)


def test_deprecated_dynamo_key_is_not_written(monkeypatch, request):
    key = "numpy_default_float"
    assert key in dynamo_config._config
    # pytest 9.2 monkeypatch undo deletes keys.
    patched = dynamo_config.patch({key: "float64", "recompile_limit": 8})
    patched.__enter__()
    request.addfinalizer(lambda: patched.__exit__(None, None, None))
    monkeypatch.setitem(dynamo_config._config, key, _DeprecatedEntry(dynamo_config._config[key]))

    patch_torch_compile(debug = False, O3 = False, ignore_errors = True)

    assert getattr(dynamo_config, key) == "float64"
    assert dynamo_config.recompile_limit == 1024

