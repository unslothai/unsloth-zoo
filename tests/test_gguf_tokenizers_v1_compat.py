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

"""gguf-py reads tokenizers 1.x (tokenizer.json format 2.0) through Unsloth's converter prelude, and 0.x files
and tokenizers exactly as before."""
import json
import subprocess
import sys

import pytest

gguf = pytest.importorskip("gguf")
from gguf.vocab import SpecialVocab  # noqa: E402

from unsloth_zoo.gguf_tokenizers_compat import (  # noqa: E402
    GGUF_TOKENIZERS_V1_MARKER,
    install_gguf_tokenizers_v1_compat,
    patch_converter_source_for_tokenizers_v1,
)

VOCAB = {"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4}
ADDED = [{"id": i, "content": t, "special": True, "single_word": False, "lstrip": False, "rstrip": False,
          "normalized": False} for t, i in (("<unk>", 0), ("<s>", 1), ("</s>", 2))]


def _v1_post(bos_and_eos):
    single = [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}]
    pair = [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "<s>", "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}]
    if bos_and_eos:
        single.append({"SpecialToken": {"id": "</s>", "type_id": 0}})
        pair = pair[:2] + [{"SpecialToken": {"id": "</s>", "type_id": 0}}] + pair[2:] + [{"SpecialToken": {"id": "</s>", "type_id": 1}}]
    return {"type": "TemplateProcessing", "single": single, "pair": pair,
            "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}, "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}}}


def _v2_post(bos_and_eos):
    # Shape tokenizers 1.0.0 writes (format 2.0): ids instead of SpecialToken names, seq instead of Sequence.
    single = [{"ids": [1], "type_id": 0}, {"seq": "A", "type_id": 0}]
    pair = [{"ids": [1], "type_id": 0}, {"seq": "A", "type_id": 0}, {"ids": [1], "type_id": 1}, {"seq": "B", "type_id": 1}]
    if bos_and_eos:
        single.append({"ids": [2], "type_id": 0})
        pair = pair[:2] + [{"ids": [2], "type_id": 0}] + pair[2:] + [{"ids": [2], "type_id": 1}]
    return {"type": "TemplateProcessing", "single": single, "pair": pair}


def _write(tmp_path, version, post, sequence = False):
    if sequence:
        post = {"type": "Sequence", "processors": [{"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}, post]}
    tok = {"version": version, "added_tokens": ADDED, "post_processor": post,
           "model": {"type": "BPE", "vocab": VOCAB, "merges": []}}
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>"}))
    return tmp_path


def _flags(path):
    sv = SpecialVocab(path, load_merges = False, n_vocab = len(VOCAB))
    return {k: sv.add_special_token.get(k) for k in ("bos", "eos", "sep")}


@pytest.fixture(autouse = True)
def _restore_gguf_vocab():
    import gguf.vocab as vocab
    saved = (vocab.json, vocab.LlamaHfVocab.__init__, vocab.__dict__.get("_unsloth_tokenizers_v1_compat"),
             vocab.LlamaHfVocab.__dict__.get("_unsloth_tokenizers_v1_compat"))
    yield
    vocab.json, vocab.LlamaHfVocab.__init__ = saved[0], saved[1]
    for obj, value in ((vocab, saved[2]), (vocab.LlamaHfVocab, saved[3])):
        if value is None:
            try:
                delattr(obj, "_unsloth_tokenizers_v1_compat")
            except AttributeError:
                pass
        else:
            setattr(obj, "_unsloth_tokenizers_v1_compat", value)


@pytest.mark.parametrize("bos_and_eos", [False, True])
@pytest.mark.parametrize("sequence", [False, True])
def test_v2_template_matches_v1_after_compat(tmp_path, bos_and_eos, sequence):
    v1_dir, v2_dir = tmp_path / "v1", tmp_path / "v2"
    v1_dir.mkdir()
    v2_dir.mkdir()
    v1 = _flags(_write(v1_dir, "1.0", _v1_post(bos_and_eos), sequence))
    _write(v2_dir, "2.0", _v2_post(bos_and_eos), sequence)
    assert v1["bos"] is True
    # Stock gguf-py cannot read the 2.0 template: add_bos_token goes missing.
    assert _flags(v2_dir) != v1
    assert install_gguf_tokenizers_v1_compat() is True
    assert _flags(v2_dir) == v1


@pytest.mark.parametrize("bos_and_eos", [False, True])
def test_v1_files_read_identically_with_compat(tmp_path, bos_and_eos):
    path = _write(tmp_path, "1.0", _v1_post(bos_and_eos))
    before = _flags(path)
    raw = json.loads((path / "tokenizer.json").read_text())
    install_gguf_tokenizers_v1_compat()
    assert _flags(path) == before
    import gguf.vocab as vocab
    with open(path / "tokenizer.json") as f:
        assert vocab.json.load(f) == raw


def test_multi_id_or_unknown_special_left_alone():
    import gguf.vocab as vocab
    install_gguf_tokenizers_v1_compat()
    tok = {"version": "2.0", "added_tokens": ADDED, "model": {"type": "BPE", "vocab": VOCAB},
           "post_processor": {"type": "TemplateProcessing", "single": [{"ids": [1, 2], "type_id": 0}, {"ids": [99], "type_id": 0}, {"seq": "A", "type_id": 0}]}}
    out = vocab.json.loads(json.dumps(tok))
    assert out["post_processor"]["single"][:2] == tok["post_processor"]["single"][:2]
    assert out["post_processor"]["single"][2] == {"Sequence": {"id": "A", "type_id": 0}}


def test_kill_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_TOKENIZERS_V1_COMPAT", "0")
    import gguf.vocab as vocab
    before = vocab.json
    assert install_gguf_tokenizers_v1_compat() is False
    assert vocab.json is before


class _Fake:
    def __init__(self, fast, backend):
        self._fast, self.backend_tokenizer = fast, (object() if backend else None)

    @property
    def is_fast(self):
        return self._fast


@pytest.mark.parametrize("fast,backend,ok", [(True, True, True), (False, True, True), (False, False, False)])
def test_llama_hf_vocab_accepts_rust_backend_only(monkeypatch, fast, backend, ok):
    import transformers
    import gguf.vocab as vocab
    seen = {}

    def fake_init(self, *a, **k):
        tok = transformers.AutoTokenizer.from_pretrained("x")
        seen["is_fast"] = tok.is_fast
        assert tok.is_fast

    monkeypatch.setattr(vocab.LlamaHfVocab, "__init__", fake_init)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: _Fake(fast, backend)))
    orig = transformers.AutoTokenizer.__dict__["from_pretrained"]
    install_gguf_tokenizers_v1_compat()
    if ok:
        vocab.LlamaHfVocab.__new__(vocab.LlamaHfVocab).__init__()
        assert seen["is_fast"] is True
    else:
        with pytest.raises(AssertionError):
            vocab.LlamaHfVocab.__new__(vocab.LlamaHfVocab).__init__()
    # Restored after the call.
    assert transformers.AutoTokenizer.__dict__["from_pretrained"] is orig


def test_converter_source_patch_is_idempotent_and_runs(tmp_path):
    src = b"import argparse\nimport gguf\nfrom enum import IntEnum\nprint('ok', gguf.vocab._unsloth_tokenizers_v1_compat)\n"
    once = patch_converter_source_for_tokenizers_v1(src)
    assert GGUF_TOKENIZERS_V1_MARKER.encode() in once
    assert patch_converter_source_for_tokenizers_v1(once) == once
    assert patch_converter_source_for_tokenizers_v1(b"print(1)\n") == b"print(1)\n"
    crlf = patch_converter_source_for_tokenizers_v1(src.replace(b"\n", b"\r\n"))
    assert b"\r\n" in crlf and b"\n" not in crlf.replace(b"\r\n", b"")
    script = tmp_path / "conv.py"
    script.write_bytes(once)
    out = subprocess.run([sys.executable, str(script)], capture_output = True, text = True, timeout = 120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok True"


def test_piece_normalizer_metaspace_keeps_prepend_scheme(tmp_path):
    def write(d, version, metaspace_in_pre):
        d.mkdir()
        tok = {"version": version, "added_tokens": ADDED, "post_processor": None,
               "model": {"type": "BPE", "vocab": VOCAB, "merges": []}}
        if metaspace_in_pre:
            tok["pre_tokenizer"] = {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first", "split": False}
        else:
            # What tokenizers 1.0.0 writes for a Mistral v0.2 tokenizer.
            tok["pre_tokenizer"] = None
            tok["piece_normalizer"] = {"prepend": "first", "replacement": "\u2581", "type": "Metaspace", "whitespace_match": "only_space"}
        (d / "tokenizer.json").write_text(json.dumps(tok))
        return SpecialVocab(d, load_merges = False, n_vocab = len(VOCAB)).metaspace_prepend_scheme \
            if hasattr(SpecialVocab(d, load_merges = False, n_vocab = len(VOCAB)), "metaspace_prepend_scheme") else "n/a"
    v1 = write(tmp_path / "v1", "1.0", True)
    if v1 == "n/a":
        pytest.skip("this gguf-py does not record metaspace prepend_scheme")
    assert v1 == "first"
    assert write(tmp_path / "v2a", "2.0", False) is None
    install_gguf_tokenizers_v1_compat()
    assert write(tmp_path / "v2b", "2.0", False) == "first"
    # A Metaspace already in pre_tokenizer is left alone.
    import gguf.vocab as vocab
    tok = {"pre_tokenizer": {"type": "Metaspace", "prepend_scheme": "always"}, "piece_normalizer": {"type": "Metaspace", "prepend_scheme": "first"}}
    assert vocab.json.loads(json.dumps(tok))["pre_tokenizer"] == tok["pre_tokenizer"]


@pytest.mark.parametrize("template", [False, True])
def test_byte_level_post_processor_restored_for_v2(tmp_path, template):
    # tokenizers 1.x has no ByteLevel post-processor: a Qwen-style file saves post_processor null, a Llama 3 style
    # Sequence[ByteLevel, TemplateProcessing] saves only the template.
    decoder = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    v1_post = {"type": "Sequence", "processors": [dict(decoder), _v1_post(False)]} if template else dict(decoder)
    v2_post = _v2_post(False) if template else None
    flags = {}
    for name, version, post in (("v1", "1.0", v1_post), ("v2", "2.0", v2_post)):
        d = tmp_path / name
        d.mkdir()
        _write(d, version, post)
        tok = json.loads((d / "tokenizer.json").read_text())
        tok["decoder"] = decoder
        (d / "tokenizer.json").write_text(json.dumps(tok))
        flags[name] = d
    v1 = _flags(flags["v1"])
    if v1["eos"] is False:
        # gguf-py versions that read the ByteLevel post-processor as add_bos / add_eos False.
        assert _flags(flags["v2"]) != v1
    install_gguf_tokenizers_v1_compat()
    assert _flags(flags["v2"]) == v1
    assert _flags(flags["v1"]) == v1
