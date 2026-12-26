# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Compiled modules live outside transformers, so copied relative imports must be absolute."""

import importlib
import inspect

import pytest

from unsloth_zoo.compiler import _absolute_relative_imports

LOCATION = "transformers.models.musicgen.modeling_musicgen"


def test_function_local_relative_imports_become_absolute():
    source = (
        "def __init__(self):\n"
        "    from ..auto.modeling_auto import AutoModelForTextEncoding\n"
        "    from . import configuration_musicgen\n"
        "    from .configuration_musicgen import MusicgenConfig\n"
        "    from transformers import AutoModel\n"
    )
    out = _absolute_relative_imports(source, LOCATION)
    assert "from transformers.models.auto.modeling_auto import AutoModelForTextEncoding" in out
    assert "    from transformers.models.musicgen import configuration_musicgen" in out
    assert "from transformers.models.musicgen.configuration_musicgen import MusicgenConfig" in out
    assert "from transformers import AutoModel" in out
    assert _absolute_relative_imports(out, LOCATION) == out
    assert "from ." not in out


def test_the_real_musicgen_init_resolves():
    transformers = pytest.importorskip("transformers")
    cls = getattr(transformers, "MusicgenForConditionalGeneration", None)
    if cls is None:
        pytest.skip("transformers has no MusicGen")
    out = _absolute_relative_imports(inspect.getsource(cls.__init__), LOCATION)
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("from ") and " import " in line:
            module = line[len("from ") :].split(" import ")[0]
            assert not module.startswith(".")
            importlib.import_module(module)


def test_rnn_modules_are_not_compiled():
    import re
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "unsloth_zoo" / "compiler.py").read_text(encoding = "utf-8")
    pattern = "(?:LSTM|GRU|RNN)" in source
    assert pattern and "+ rnn_modules" in source
    transformers = pytest.importorskip("transformers")
    lstm = getattr(transformers.models.encodec.modeling_encodec, "EncodecLSTM", None)
    if lstm is None:
        pytest.skip("transformers has no EnCodec")
    assert re.search(r"\bnn\.(?:LSTM|GRU|RNN)\(", inspect.getsource(lstm))
