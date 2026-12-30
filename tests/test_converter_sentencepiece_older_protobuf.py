# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The generated converter reads tokenizer.model where sentencepiece was built for a newer protobuf, as on Colab."""

import os
import subprocess
import sys
from importlib.metadata import distributions

import pytest

from unsloth_zoo import gguf_tokenizers_compat
from unsloth_zoo.gguf_tokenizers_compat import patch_converter_source_for_sentencepiece_protobuf

# Installed, not importable: Unsloth blocks sentencepiece in its own process on Windows, not in the converter's.
needs_packages = pytest.mark.skipif(
    not all(any(distributions(name = name)) for name in ("sentencepiece", "transformers")),
    reason = "sentencepiece or transformers is not installed")

# llama.cpp's converters of XLM-RoBERTa and T5 import the file like this.
CONVERTER = b"""import os, sys
import gguf
early = [name for name in sys.modules if name.startswith(("sentencepiece", "google.protobuf"))]
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
from sentencepiece import SentencePieceProcessor
from sentencepiece import sentencepiece_model_pb2 as model
from google.protobuf.internal import api_implementation
proto = model.ModelProto()
proto.pieces.add().piece = "a"
print("OK", model.__name__, api_implementation.Type(), early, proto.SerializeToString().hex())
"""
OLDER_PROTOBUF = b"""import importlib.machinery, sys
class Older:
    def find_spec(self, name, path = None, target = None):
        if name == "sentencepiece.sentencepiece_model_pb2": return importlib.machinery.ModuleSpec(name, self)
    def create_module(self, spec): return None
    def exec_module(self, module): raise RuntimeError("Detected incompatible Protobuf Gencode/Runtime versions")
sys.meta_path.insert(0, Older())
"""


def _run(tmp_path, source):
    (tmp_path / "gguf.py").write_text("", encoding = "utf-8")
    script = tmp_path / "convert.py"
    script.write_bytes(source)
    env = dict(os.environ, PYTHONPATH = os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")]))
    env.pop("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", None)
    return subprocess.run([sys.executable, str(script)], capture_output = True, text = True, encoding = "utf-8",
                          errors = "replace", env = env, timeout = 600)


@needs_packages
@pytest.mark.skipif(sys.platform == "win32", reason = "the converter leaves sentencepiece alone on Windows")
def test_refused_file_is_replaced_by_the_one_of_transformers(tmp_path):
    assert _run(tmp_path, OLDER_PROTOBUF + CONVERTER).returncode != 0
    out = _run(tmp_path, patch_converter_source_for_sentencepiece_protobuf(OLDER_PROTOBUF + CONVERTER))
    assert out.returncode == 0 and "OK transformers.utils.sentencepiece_model_pb2" in out.stdout, out.stderr[-1500:]


@needs_packages
def test_working_pair_runs_as_without_the_patch(tmp_path):
    """Same file, same protobuf backend, and nothing of either package loaded before the converter asks for it."""
    before = _run(tmp_path, CONVERTER)
    if before.returncode != 0:
        pytest.skip(reason = "the installed sentencepiece does not fit the installed protobuf, so there is no working pair")
    after = _run(tmp_path, patch_converter_source_for_sentencepiece_protobuf(CONVERTER))
    assert "OK sentencepiece.sentencepiece_model_pb2" in before.stdout
    assert after.returncode == 0 and after.stdout == before.stdout, after.stderr[-1500:]


def test_windows_gets_no_import_hook(monkeypatch):
    before = list(sys.meta_path)
    monkeypatch.setattr(sys, "platform", "win32")
    assert gguf_tokenizers_compat._unsloth_sentencepiece_protobuf() is False
    assert sys.meta_path == before


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"])
def test_patch_is_applied_once_and_keeps_the_line_ends(eol):
    source = CONVERTER.replace(b"\n", eol)
    once = patch_converter_source_for_sentencepiece_protobuf(source)
    assert once != source and patch_converter_source_for_sentencepiece_protobuf(once) == once
    assert once.count(b"\n") == once.count(eol)
    assert once.count(b"try: _unsloth_sentencepiece_protobuf()") == 1
    compile(once, "convert.py", "exec")


def test_the_download_step_applies_it():
    import inspect

    from unsloth_zoo import llama_cpp

    assert "patch_converter_source_for_sentencepiece_protobuf(patched_content)" in inspect.getsource(
        llama_cpp._download_convert_hf_to_gguf_cached)
