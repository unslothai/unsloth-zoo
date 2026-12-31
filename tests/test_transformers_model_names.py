# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

models = pytest.importorskip("transformers.models")


def test_the_model_names_are_those_of_dir_without_its_cost(monkeypatch):
    from unsloth_zoo.hf_utils import _transformers_model_module_names

    expected = tuple(dir(models))
    monkeypatch.setattr(type(models), "__dir__", lambda self: pytest.fail("looks up every name in a list"))
    names = _transformers_model_module_names.__wrapped__()
    monkeypatch.undo()
    assert names == expected and "qwen3" in names
