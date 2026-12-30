# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The generated converter reads tokenizer.model where sentencepiece was built for a newer protobuf, as on Colab."""

import os
import subprocess
import sys

import pytest

pytest.importorskip("sentencepiece")
pytest.importorskip("transformers")

from unsloth_zoo.gguf_tokenizers_compat import patch_converter_source_for_sentencepiece_protobuf  # noqa: E402

# llama.cpp's converters of XLM-RoBERTa, T5 and InternLM2 import the file like this.
CONVERTER = b"""import os
import gguf
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
from sentencepiece import SentencePieceProcessor
from sentencepiece import sentencepiece_model_pb2 as model
proto = model.ModelProto()
proto.pieces.add().piece = "a"
print("OK", model.__name__, len(proto.SerializeToString()) > 0)
"""
OLDER_PROTOBUF = b"""import importlib.abc, sys
class Older(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path = None, target = None):
        if name == "sentencepiece.sentencepiece_model_pb2":
            raise RuntimeError("Detected incompatible Protobuf Gencode/Runtime versions")
sys.meta_path.insert(0, Older())
"""


def _run(tmp_path, source):
    (tmp_path / "gguf.py").write_text("")
    script = tmp_path / "convert.py"
    script.write_bytes(source)
    env = dict(os.environ, PYTHONPATH = os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, str(script)], capture_output = True, text = True, env = env, timeout = 600)


@pytest.mark.skipif(sys.platform == "win32", reason = "the converter leaves sentencepiece alone on Windows")
def test_refused_file_is_replaced_by_the_one_of_transformers(tmp_path):
    patched = patch_converter_source_for_sentencepiece_protobuf(OLDER_PROTOBUF + CONVERTER)
    out = _run(tmp_path, patched)
    assert out.returncode == 0 and "OK transformers.utils.sentencepiece_model_pb2" in out.stdout, out.stderr[-1500:]


def test_working_pair_keeps_its_own_file(tmp_path):
    if _run(tmp_path, CONVERTER).returncode != 0:
        pytest.skip("this sentencepiece does not fit the installed protobuf")
    out = _run(tmp_path, patch_converter_source_for_sentencepiece_protobuf(CONVERTER))
    assert out.returncode == 0 and "OK sentencepiece.sentencepiece_model_pb2" in out.stdout, out.stderr[-1500:]


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"])
def test_patch_is_applied_once_and_keeps_the_line_ends(eol):
    source = CONVERTER.replace(b"\n", eol)
    once = patch_converter_source_for_sentencepiece_protobuf(source)
    assert once != source and patch_converter_source_for_sentencepiece_protobuf(once) == once
    assert once.count(b"\n") == once.count(eol)
    compile(once, "convert.py", "exec")


def test_the_download_step_applies_it():
    import inspect

    from unsloth_zoo import llama_cpp

    assert "patch_converter_source_for_sentencepiece_protobuf(patched_content)" in inspect.getsource(
        llama_cpp._download_convert_hf_to_gguf_cached)
