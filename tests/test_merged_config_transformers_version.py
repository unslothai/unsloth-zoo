# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


from __future__ import annotations

import importlib.util
import json
import logging
import sys
import types

import pytest

if importlib.util.find_spec("bitsandbytes") is None:
    from importlib.machinery import ModuleSpec
    _bnb = types.ModuleType("bitsandbytes")
    _bnb.__spec__ = ModuleSpec("bitsandbytes", loader=None, is_package=True)
    _bnb.__path__ = []
    _bnb_nn = types.ModuleType("bitsandbytes.nn")
    _bnb_nn.__spec__ = ModuleSpec("bitsandbytes.nn", loader=None)
    for _cls in ("Linear8bitLt", "Linear4bit", "Int8Params", "Params4bit"):
        setattr(_bnb_nn, _cls, type(_cls, (object,), {}))
    _bnb.nn = _bnb_nn
    sys.modules["bitsandbytes"] = _bnb
    sys.modules["bitsandbytes.nn"] = _bnb_nn

from unsloth_zoo.saving_utils import _remove_transformers_version  # noqa: E402


def _write(path, version):
    config = {"model_type": "llama"}
    if version is not None:
        config["transformers_version"] = version
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


@pytest.mark.parametrize("version", ["4.57.2.post1", "4.57.3", "4.57.3.dev0", "4.57.6", "5.0.0.dev0", "5.17.0"])
def test_version_without_the_4_57_2_crash_is_kept(tmp_path, version):
    path = _write(tmp_path / "config.json", version)
    _remove_transformers_version(path)
    assert json.loads(path.read_text())["transformers_version"] == version


@pytest.mark.parametrize("version", ["4.56.2", "4.57.1", "4.57.2", "4.57.2.dev0", "4.57.2rc1", "not-a-version"])
def test_version_that_crashes_transformers_4_57_2_is_dropped(tmp_path, version):
    path = _write(tmp_path / "config.json", version)
    _remove_transformers_version(path)
    assert "transformers_version" not in json.loads(path.read_text())


def test_reloaded_llama_tokenizer_gets_no_mistral_regex_warning(tmp_path):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from packaging.version import Version
    if Version(transformers.__version__).release < (5,):
        pytest.skip("transformers 4.57.3-4.57.6 warn for every locally saved tokenizer")
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    # transformers' Mistral regex check runs only above 100k vocab.
    vocab = {f"t{i}": i for i in range(100_001)}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="t0"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    PreTrainedTokenizerFast(tokenizer_object=backend).save_pretrained(tmp_path)
    _remove_transformers_version(_write(tmp_path / "config.json", transformers.__version__))

    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger = logging.getLogger("transformers")
    logger.addHandler(handler)
    # unsloth_zoo import can lower transformers verbosity and hide the warning.
    verbosity = transformers.logging.get_verbosity()
    transformers.logging.set_verbosity_warning()
    try:
        AutoTokenizer.from_pretrained(str(tmp_path))
    finally:
        transformers.logging.set_verbosity(verbosity)
        logger.removeHandler(handler)
    assert not any("incorrect regex pattern" in r.getMessage() for r in records)
