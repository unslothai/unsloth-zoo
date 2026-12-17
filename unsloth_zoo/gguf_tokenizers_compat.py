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

"""Let llama.cpp's gguf-py read tokenizers written by tokenizers 1.x, without changing 0.x behaviour.

tokenizers 1.x saves tokenizer.json as format 2.0. gguf-py only understands the 1.0 layout, so on a 1.x
tokenizer a GGUF export:
  - loses tokenizer.ggml.add_bos_token / add_eos_token / add_sep_token, because TemplateProcessing entries
    are now {"ids": [1], "type_id": 0} / {"seq": "A", "type_id": 0} instead of
    {"SpecialToken": {"id": "<s>", ...}} / {"Sequence": {"id": "A", ...}};
  - loses tokenizer.ggml.metaspace.prepend_scheme, because Metaspace moved from pre_tokenizer to piece_normalizer;
  - fails outright for SentencePiece-style BPE tokenizers (LlamaHfVocab), which assert tokenizer.is_fast while
    transformers reports is_fast False for a 1.x Rust tokenizer (no offsets).

GGUF_TOKENIZERS_V1_PRELUDE is self-contained source that the generated converter runs right after `import gguf`
(the converter is a separate process). install_gguf_tokenizers_v1_compat() runs the same code in this process.
Both only rewrite 2.0-shaped entries and only relax the assert for a tokenizer that still has a Rust backend, so
tokenizers 0.x files and tokenizers are read exactly as before. UNSLOTH_GGUF_TOKENIZERS_V1_COMPAT=0 turns it off.
"""

__all__ = [
    "GGUF_TOKENIZERS_V1_MARKER",
    "GGUF_TOKENIZERS_V1_PRELUDE",
    "install_gguf_tokenizers_v1_compat",
    "patch_converter_source_for_tokenizers_v1",
]

import inspect
import re

GGUF_TOKENIZERS_V1_MARKER = "# unsloth: tokenizers 1.x gguf-py compat"


# Self-contained (imports inside): its source is also pasted into the generated converter.
def _unsloth_gguf_tokenizers_v1_compat():
    import json as _json, os as _os, sys as _sys
    if _os.environ.get("UNSLOTH_GGUF_TOKENIZERS_V1_COMPAT", "1") == "0": return False
    _vocab = _sys.modules.get("gguf.vocab")
    if _vocab is None:
        try: import gguf.vocab as _vocab
        except Exception: return False
    if getattr(_vocab, "_unsloth_tokenizers_v1_compat", False): return True

    def _names(tokenizer):
        table = {}
        model = tokenizer.get("model") if isinstance(tokenizer.get("model"), dict) else {}
        vocab = model.get("vocab")
        if isinstance(vocab, dict):
            for piece, index in vocab.items():
                if isinstance(index, int): table.setdefault(index, piece)
        elif isinstance(vocab, list):
            for index, entry in enumerate(vocab):
                if isinstance(entry, (list, tuple)) and entry and isinstance(entry[0], str): table[index] = entry[0]
        for added in tokenizer.get("added_tokens") or ():
            if isinstance(added, dict) and isinstance(added.get("id"), int) and isinstance(added.get("content"), str):
                table[added["id"]] = added["content"]
        return table

    def _convert(items, names):
        out = []
        for entry in items:
            if not isinstance(entry, dict) or "SpecialToken" in entry or "Sequence" in entry:
                out.append(entry); continue
            if "seq" in entry:
                out.append({"Sequence": {"id": entry["seq"], "type_id": entry.get("type_id", 0)}}); continue
            ids = entry.get("ids")
            if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], int) and ids[0] in names:
                out.append({"SpecialToken": {"id": names[ids[0]], "type_id": entry.get("type_id", 0)}}); continue
            # A multi-id or unknown special: gguf-py could not read it in 1.0 form either, so keep it as is.
            out.append(entry)
        return out

    def _metaspaces(node):
        if isinstance(node, dict):
            if node.get("type") == "Metaspace" and ("prepend_scheme" in node or "prepend" in node): yield node
            for value in node.values(): yield from _metaspaces(value)
        elif isinstance(node, list):
            for value in node: yield from _metaspaces(value)

    def _has_type(node, kind):
        if isinstance(node, dict):
            return node.get("type") == kind or any(_has_type(value, kind) for value in node.values())
        return isinstance(node, list) and any(_has_type(value, kind) for value in node)

    def _to_v1(tokenizer):
        try:
            if not isinstance(tokenizer, dict): return tokenizer
            # 1.x moved Metaspace from pre_tokenizer to piece_normalizer; gguf-py reads prepend_scheme from the former.
            piece = tokenizer.get("piece_normalizer")
            if piece and not any(True for _ in _metaspaces(tokenizer.get("pre_tokenizer"))):
                found = next(_metaspaces(piece), None)
                if found is not None:
                    pre = tokenizer.get("pre_tokenizer")
                    found = dict(found)
                    # 2.0 spells it "prepend" ({"type": "Metaspace", "prepend": "first", ...}).
                    if "prepend_scheme" not in found: found["prepend_scheme"] = found.get("prepend")
                    tokenizer["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": ([pre] if isinstance(pre, dict) else []) + [found]}
            post = tokenizer.get("post_processor")
            # 1.x has no ByteLevel post-processor (only TemplateProcessing), so byte-level BPE files lose the one
            # gguf-py reads as add_bos / add_eos False; every 0.x byte-level tokenizer.json carried it.
            if str(tokenizer.get("version", "")).startswith("2") and _has_type(tokenizer.get("decoder"), "ByteLevel") \
                    and not _has_type(post, "ByteLevel"):
                byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
                if not isinstance(post, dict):
                    post = byte_level
                else:
                    post = {"type": "Sequence", "processors": [byte_level] + (post["processors"] if isinstance(post.get("processors"), list) else [post])}
                tokenizer["post_processor"] = post
            if not isinstance(post, dict): return tokenizer
            processors = post.get("processors") if isinstance(post.get("processors"), list) else [post]
            names = None
            for processor in processors:
                if not isinstance(processor, dict): continue
                for key in ("single", "pair"):
                    items = processor.get(key)
                    if not isinstance(items, list) or not any(isinstance(e, dict) and ("ids" in e or "seq" in e) for e in items): continue
                    if processor.get("type") is None: processor["type"] = "TemplateProcessing"
                    if names is None: names = _names(tokenizer)
                    processor[key] = _convert(items, names)
        except Exception:
            pass
        return tokenizer

    class _Json:
        def __getattr__(self, name): return getattr(_json, name)
        @staticmethod
        def load(fp, *args, **kwargs): return _to_v1(_json.load(fp, *args, **kwargs))
        @staticmethod
        def loads(text, *args, **kwargs): return _to_v1(_json.loads(text, *args, **kwargs))
    _vocab.json = _Json()

    _cls = getattr(_vocab, "LlamaHfVocab", None)
    if _cls is not None and not getattr(_cls, "_unsloth_tokenizers_v1_compat", False):
        _init = _cls.__init__
        def __init__(self, *args, **kwargs):
            try:
                import transformers as _tf
                _auto = _tf.AutoTokenizer
                _orig = _auto.__dict__.get("from_pretrained")
            except Exception:
                return _init(self, *args, **kwargs)
            _bound = _auto.from_pretrained
            def from_pretrained(*a, **k):
                tok = _bound(*a, **k)
                # 1.x Rust tokenizers report is_fast False (no offsets) yet serve tokenizer.json, which is all
                # LlamaHfVocab needs; a real slow tokenizer has no backend and still trips the assert.
                if not getattr(tok, "is_fast", True) and getattr(tok, "backend_tokenizer", None) is not None:
                    tok.__class__ = type(tok.__class__.__name__, (tok.__class__,), {"is_fast": property(lambda s: True)})
                return tok
            _auto.from_pretrained = from_pretrained
            try: return _init(self, *args, **kwargs)
            finally:
                if _orig is None:
                    try: del _auto.from_pretrained
                    except AttributeError: pass
                else: _auto.from_pretrained = _orig
        __init__.__wrapped__ = _init
        _cls.__init__ = __init__
        _cls._unsloth_tokenizers_v1_compat = True
    _vocab._unsloth_tokenizers_v1_compat = True
    return True


try:
    GGUF_TOKENIZERS_V1_PRELUDE = GGUF_TOKENIZERS_V1_MARKER + "\n" + inspect.getsource(_unsloth_gguf_tokenizers_v1_compat) \
        + "try: _unsloth_gguf_tokenizers_v1_compat()\nexcept Exception: pass\n"
except (OSError, TypeError):
    GGUF_TOKENIZERS_V1_PRELUDE = None


def install_gguf_tokenizers_v1_compat():
    """Apply the gguf-py tokenizers 1.x compat to this process. Returns True when active."""
    try:
        return bool(_unsloth_gguf_tokenizers_v1_compat())
    except Exception:
        return False


_IMPORT_GGUF = re.compile(rb"(^import gguf[ \t]*\r?\n)", re.MULTILINE)


def patch_converter_source_for_tokenizers_v1(content):
    """Insert the prelude after the converter's first `import gguf`. Idempotent; returns the bytes unchanged when
    the marker is already there or there is no `import gguf` line."""
    if GGUF_TOKENIZERS_V1_PRELUDE is None or GGUF_TOKENIZERS_V1_MARKER.encode("utf-8") in content:
        return content
    match = _IMPORT_GGUF.search(content)
    if match is None:
        return content
    eol = b"\r\n" if match.group(1).endswith(b"\r\n") else b"\n"
    prelude = GGUF_TOKENIZERS_V1_PRELUDE.encode("utf-8").replace(b"\n", eol)
    return content[:match.end()] + prelude + eol + content[match.end():]
