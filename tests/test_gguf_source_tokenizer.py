# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A model loaded from a GGUF goes back to GGUF with the tokenizer fields of that file, except for tokens the user added
or replaced."""

import json
import os
import subprocess
import sys

import pytest

from unsloth_zoo import llama_cpp

gguf = pytest.importorskip("gguf")

_BASE = """\
class TextModel:
    def get_vocab_base_pre(self, tokenizer):
        if tokenizer == "known":
            return "llama-bpe"
        raise NotImplementedError("BPE pre-tokenizer was not recognized - update get_vocab_base_pre()")
"""
_ENTRYPOINT = b"""\
import json, os, sys
import gguf
from conversion.base import TextModel
if __name__ == "__main__":
    model = TextModel()
    model.dir_model = sys.argv[1]
    writer = gguf.GGUFWriter(sys.argv[2], "llama")
    fields = json.loads(sys.argv[3])
    if "pre" in fields:
        writer.add_tokenizer_pre(model.get_vocab_base_pre(fields.pop("pre")))
    for key, value in fields.items():
        writer.add_key_value("tokenizer.ggml." + key, value, *{
            "tokens": (gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING),
            "merges": (gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.STRING),
            "scores": (gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.FLOAT32),
            "token_type": (gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32),
        }.get(key, (gguf.GGUFValue.get_type(value) if hasattr(gguf, "GGUFValue") and hasattr(gguf.GGUFValue, "get_type")
                    else gguf.GGUFValueType.get_type(value),)))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
"""


def _convert(tmp_path, fields, name, source = None, config = None):
    (tmp_path / "conversion").mkdir(exist_ok = True)
    (tmp_path / "conversion" / "__init__.py").write_text("")
    (tmp_path / "conversion" / "base.py").write_text(_BASE)
    if config is not None:
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(config), encoding = "utf-8")
    patched, status = llama_cpp._patch_source_tokenizer(_ENTRYPOINT)
    assert status == "applied" and llama_cpp._patched_content_parses(patched)
    script, out = tmp_path / "convert_gguf_entrypoint.py", tmp_path / name
    script.write_bytes(patched)
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_GGUF_SOURCE_TOKENIZER"}
    env["PYTHONIOENCODING"] = "utf-8"
    if source is not None:
        env["UNSLOTH_GGUF_SOURCE_TOKENIZER"] = str(source)
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path), str(out), json.dumps(fields)], capture_output = True, text = True,
        encoding = "utf-8", env = env,
    )
    return result, out


def _read(path):
    fields = gguf.GGUFReader(str(path)).fields
    return {k[len("tokenizer.ggml."):]: v.contents() for k, v in fields.items() if k.startswith("tokenizer.ggml.")}


_SOURCE = {
    "model": "llama", "pre": "known", "add_bos_token": True, "add_space_prefix": False, "eos_token_id": 1,
    "tokens": ["<unk>", "</s>", "\u2581a", "b", "  ", "\u00f5", "[PAD6]"],
    "scores": [0.0, 0.0, -1.0, -2.0, -1000.0, -1000.0, -1000.0],
    "token_type": [3, 3, 1, 1, 4, 4, 5],
}


def _source(tmp_path):
    result, out = _convert(tmp_path, _SOURCE, "source.gguf")
    assert result.returncode == 0, result.stderr
    return out


def _written(**changes):
    # What the converter makes of the saved folder: one score, guessed types, other spellings, no space prefix.
    return {
        "model": "llama", "pre": "unknown", "eos_token_id": 1,
        "tokens": ["<unk>", "</s>", "\u2581a", "b", "\u2581\u2581", "\ufffd", "[PAD6]"],
        "scores": [-1000.0] * 7, "token_type": [2, 3, 1, 1, 1, 4, 1], **changes,
    }


def test_the_source_fields_come_back(tmp_path):
    source = _source(tmp_path)
    result, out = _convert(tmp_path, _written(), "out.gguf", source)
    assert result.returncode == 0, result.stderr
    assert _read(out) == _read(source)


def test_tokens_of_the_user_stay(tmp_path):
    source = _source(tmp_path)
    written = _written(eos_token_id = 7)
    written["tokens"] = written["tokens"][:6] + ["<mine>", "<|im_end|>"]
    written["scores"] = [-1000.0] * 8
    written["token_type"] = [2, 3, 1, 1, 1, 4, 4, 3]
    _, out = _convert(tmp_path, written, "out.gguf", source)
    got, want = _read(out), _read(source)
    assert got["tokens"] == want["tokens"][:6] + ["<mine>", "<|im_end|>"]
    assert got["token_type"] == want["token_type"][:6] + [4, 3]
    assert got["scores"] == want["scores"] + [-1000.0]
    assert got["eos_token_id"] == 7 and got["add_space_prefix"] is False


def test_an_unknown_token_that_is_not_text_comes_back(tmp_path):
    # Phi-4: the GGUF names it U+FFFD and control, the converter spells it byte by byte and as an ordinary token.
    fields = {**_SOURCE, "tokens": ["\ufffd", *_SOURCE["tokens"][1:]]}
    _, source = _convert(tmp_path, fields, "source.gguf")
    written = _written()
    written["tokens"][0], written["token_type"][0] = "\u00ef\u00bf\u00bd", 1
    _, out = _convert(tmp_path, written, "out.gguf", source)
    assert _read(out) == _read(source)


@pytest.mark.parametrize("rebuilt", ["\ufffd", "\u00ef\u00bf\u00bd"])
def test_tokens_that_are_not_text_keep_their_bytes(tmp_path, rebuilt):
    tokens = [t.encode("utf-8") for t in _SOURCE["tokens"]]
    tokens[5] = b"\xe2\x96"
    source = tmp_path / "source.gguf"
    writer = gguf.GGUFWriter(str(source), "llama")
    writer.add_token_list(tokens)
    writer.add_token_types(_SOURCE["token_type"])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    written = _written(pre = "known")
    written["tokens"][5] = rebuilt
    result, out = _convert(tmp_path, written, "out.gguf", source)
    assert result.returncode == 0, result.stderr
    field = gguf.GGUFReader(str(out)).fields["tokenizer.ggml.tokens"]
    assert [bytes(field.parts[i]) for i in field.data] == tokens


def test_another_tokenizer_is_left_alone(tmp_path):
    written = _written(pre = "known")
    written["tokens"][2] = "other"
    _, out = _convert(tmp_path, written, "out.gguf", _source(tmp_path))
    got = _read(out)
    assert got["tokens"] == written["tokens"] and got["scores"] == written["scores"]


def test_another_tokenizer_does_not_get_the_pre_tokenizer_name(tmp_path):
    result, source = _convert(tmp_path, {k: v for k, v in _SOURCE.items() if k != "pre"}, "source.gguf")
    assert result.returncode == 0, result.stderr
    writer = gguf.GGUFWriter(str(source), "llama")
    writer.add_tokenizer_pre("minimax-m2")
    writer.add_token_list(_SOURCE["tokens"])
    writer.add_token_types(_SOURCE["token_type"])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    written = _written(pre = "known")
    written["tokens"][2] = "other"
    _, out = _convert(tmp_path, written, "out.gguf", source)
    assert _read(out)["pre"] == "llama-bpe"
    result, _ = _convert(tmp_path, {**written, "pre": "unknown"}, "out.gguf", source)
    assert result.returncode != 0 and "BPE pre-tokenizer was not recognized" in result.stderr


def test_a_model_class_that_checks_the_pre_tokenizer_still_can(tmp_path):
    entry = _ENTRYPOINT.replace(b"    model = TextModel()", b"""\
    class Checked(TextModel):
        def get_vocab_base_pre(self, tokenizer):
            assert super().get_vocab_base_pre(tokenizer) == "llama-bpe"
            return "checked"
    model = Checked()""")
    _source(tmp_path)  # writes the converter package
    script = tmp_path / "checked.py"
    script.write_bytes(llama_cpp._patch_source_tokenizer(entry)[0])
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"unsloth_gguf_pre": "minimax-m2"}))
    out = tmp_path / "out.gguf"
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path), str(out), json.dumps(_written(pre = "known"))],
        capture_output = True, text = True, encoding = "utf-8",
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "UNSLOTH_GGUF_SOURCE_TOKENIZER": ""},
    )
    assert result.returncode == 0, result.stderr
    assert _read(out)["pre"] == "minimax-m2"


def test_a_replaced_token_the_source_cannot_spell_stays(tmp_path):
    _, source = _convert(tmp_path, {**_SOURCE, "tokens": ["\ufffd", *_SOURCE["tokens"][1:]]}, "source.gguf")
    written = _written()
    written["tokens"][0], written["token_type"][0] = "<mine>", 3
    _, out = _convert(tmp_path, written, "out.gguf", source)
    assert _read(out)["tokens"][0] == "<mine>" and _read(out)["token_type"][0] == 3


@pytest.mark.parametrize("index", [3, 4])
def test_an_existing_token_made_the_end_token_is_control(tmp_path, index):
    written = _written(eos_token_id = index)
    written["token_type"][index] = 3
    _, out = _convert(tmp_path, written, "out.gguf", _source(tmp_path))
    want = list(_SOURCE["token_type"])
    want[index] = 3
    assert _read(out)["eos_token_id"] == index and _read(out)["token_type"] == want


def test_an_existing_word_made_special_is_control(tmp_path):
    written = _written()
    written["token_type"][3] = 3
    _, out = _convert(tmp_path, written, "out.gguf", _source(tmp_path))
    assert _read(out)["token_type"] == [3, 3, 1, 3, 4, 4, 5]


@pytest.mark.parametrize("special, want", [(True, 3), (False, 4)])
def test_a_user_defined_token_is_control_only_if_the_tokenizer_says_so(tmp_path, special, want):
    # The converter also writes control for a token that only looks special.
    written = _written()
    written["token_type"][4] = 3
    source = _source(tmp_path)
    (tmp_path / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": 4, "special": special}]}))
    _, out = _convert(tmp_path, written, "out.gguf", source)
    assert _read(out)["token_type"][4] == want


@pytest.mark.parametrize("index", [3, 5])
def test_a_hole_in_the_rebuilt_tokenizer_is_not_a_replaced_token(tmp_path, index):
    # Gemma 3: transformers drops <0x09>, the converter writes [PAD247].
    written = _written()
    written["tokens"][index], written["token_type"][index] = f"[PAD{index}]", 5
    source = _source(tmp_path)
    _, out = _convert(tmp_path, written, "out.gguf", source)
    assert _read(out) == _read(source)


def test_fields_only_the_converter_writes_stay(tmp_path):
    # Older GGUFs do not say that accents are composed first; llama.cpp needs to know. The space scheme is a guess.
    written = _written(**{"normalizer.nfc": True, "metaspace.prepend_scheme": "first"})
    _, out = _convert(tmp_path, written, "out.gguf", _source(tmp_path))
    assert _read(out)["normalizer.nfc"] is True and "metaspace.prepend_scheme" not in _read(out)


def test_a_saved_folder_alone_keeps_the_pre_tokenizer_name(tmp_path):
    result, out = _convert(tmp_path, _written(), "out.gguf", config = {"unsloth_gguf_pre": "minimax-m2"})
    assert result.returncode == 0, result.stderr
    assert _read(out)["pre"] == "minimax-m2"


@pytest.mark.parametrize("config", [None, {}, {"unsloth_gguf_pre": ""}, {"unsloth_gguf_pre": 3}])
def test_a_model_not_loaded_from_a_gguf_converts_as_before(tmp_path, config):
    result, _ = _convert(tmp_path, _written(), "out.gguf", config = config)
    assert result.returncode != 0 and "BPE pre-tokenizer was not recognized" in result.stderr
    _, out = _convert(tmp_path, _written(pre = "known"), "out.gguf", config = config)
    assert _read(out)["pre"] == "llama-bpe" and _read(out)["scores"] == [-1000.0] * 7


@pytest.mark.parametrize("decoder, model, used", [
    ("ByteLevel", False, "gpt2"), ("ByteLevel", True, "sentencepiece"), ("Sequence", False, "sentencepiece"),
])
def test_phi_4_mini_does_not_need_a_sentencepiece_model(tmp_path, decoder, model, used):
    # The converter knows Phi-4-mini by the class name GPT2Tokenizer; one read from a GGUF saves TokenizersBackend.
    package = tmp_path / "conversion"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "base.py").write_text(_BASE)
    (package / "phi.py").write_text(
        "from .base import TextModel\nclass Phi3MiniModel(TextModel):\n"
        "    def set_vocab(self): print('sentencepiece')\n    def _set_vocab_gpt2(self): print('gpt2')\n"
    )
    (tmp_path / "tokenizer.json").write_text(json.dumps({"decoder": {"type": decoder}}))
    if model:
        (tmp_path / "tokenizer.model").write_text("")
    entry = b"import os, sys\nimport gguf\nif __name__ == \"__main__\":\n    from conversion.phi import Phi3MiniModel\n" \
        b"    m = Phi3MiniModel()\n    m.dir_model = sys.argv[1]\n    m.set_vocab()\n"
    script = tmp_path / "entry.py"
    script.write_bytes(llama_cpp._patch_source_tokenizer(entry)[0])
    out = subprocess.run([sys.executable, str(script), str(tmp_path)], capture_output = True, text = True)
    assert out.stdout.split() == [used], out.stderr


def test_the_patch_is_idempotent_and_keeps_line_endings():
    once, _ = llama_cpp._patch_source_tokenizer(_ENTRYPOINT)
    assert llama_cpp._patch_source_tokenizer(once) == (once, "already-applied")
    crlf, _ = llama_cpp._patch_source_tokenizer(_ENTRYPOINT.replace(b"\n", b"\r\n"))
    assert b"\n" not in crlf.replace(b"\r\n", b"")
    assert llama_cpp._patch_source_tokenizer(b"x = 1\n") == (b"x = 1\n", "pattern-missing")
    assert llama_cpp._patch_source_tokenizer(_ENTRYPOINT, "monolith") == (_ENTRYPOINT, "not-package")


def test_the_cpu_export_runs_the_patched_converter(tmp_path, monkeypatch):
    # It ran llama.cpp's own script, so none of Unsloth's converter patches reached a CPU export.
    from types import SimpleNamespace

    from unsloth_zoo.cpu import loader

    script = tmp_path / "llama.cpp" / "convert_hf_to_gguf.py"
    script.parent.mkdir()
    script.write_text("")
    pins, used = [], []

    def patch():
        pins.append(os.environ.get("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR"))
        return "patched.py", None, None

    def convert(prefix, merged, converter_location, **kwargs):
        used.append(converter_location)
        return [prefix + ".gguf"], None

    monkeypatch.delenv("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR", raising = False)
    monkeypatch.delenv("UNSLOTH_LLAMA_CPP_CONVERTER_TAG", raising = False)
    monkeypatch.setattr(loader, "_merged_copy", lambda *a: (SimpleNamespace(save_pretrained = lambda d: None), False))
    monkeypatch.setattr(llama_cpp, "install_llama_cpp", lambda **k: ("quantize", str(script)))
    monkeypatch.setattr(llama_cpp, "_download_convert_hf_to_gguf", patch)
    monkeypatch.setattr(llama_cpp, "convert_to_gguf", convert)
    loader.save_pretrained_gguf(None, str(tmp_path / "m"), quantization_method = "f16")
    assert used == ["patched.py"] and pins == [str(script.parent)]
    assert "UNSLOTH_LLAMA_CPP_SCRIPTS_DIR" not in os.environ
