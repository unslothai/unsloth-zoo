# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Let llama.cpp's gguf-py read tokenizers written by tokenizers 1.x (format 2.0); 0.x files are read as before."""

__all__ = [
    "GGUF_TOKENIZERS_V1_MARKER",
    "GGUF_TOKENIZERS_V1_PRELUDE",
    "SENTENCEPIECE_PROTOBUF_MARKER",
    "install_gguf_tokenizers_v1_compat",
    "patch_converter_source_for_sentencepiece_protobuf",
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
                    if "prepend_scheme" not in found: found["prepend_scheme"] = found.get("prepend")
                    tokenizer["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": ([pre] if isinstance(pre, dict) else []) + [found]}
            post = tokenizer.get("post_processor")
            # 1.x drops the ByteLevel post-processor gguf-py reads as add_bos/add_eos False; 0.x byte-level files all had it.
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
                # 1.x Rust tokenizers report is_fast False but keep a backend_tokenizer; slow ones have none and still trip the assert.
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
    try:
        return bool(_unsloth_gguf_tokenizers_v1_compat())
    except Exception:
        return False


_IMPORT_GGUF = re.compile(rb"(^import gguf[ \t]*\r?\n)", re.MULTILINE)


def _insert_after_import_gguf(content, prelude, marker):
    if prelude is None or marker.encode("utf-8") in content:
        return content
    match = _IMPORT_GGUF.search(content)
    if match is None:
        return content
    eol = b"\r\n" if match.group(1).endswith(b"\r\n") else b"\n"
    return content[:match.end()] + prelude.encode("utf-8").replace(b"\n", eol) + eol + content[match.end():]


def patch_converter_source_for_tokenizers_v1(content):
    """Insert the prelude after the converter's first `import gguf`. Idempotent."""
    return _insert_after_import_gguf(content, GGUF_TOKENIZERS_V1_PRELUDE, GGUF_TOKENIZERS_V1_MARKER)


SENTENCEPIECE_PROTOBUF_MARKER = "# unsloth: sentencepiece built for a newer protobuf"


# Pasted into the generated converter too.
def _unsloth_sentencepiece_protobuf():
    # sentencepiece 0.2.3 refuses protobuf below 7.36.1 (Colab has 6.33.6); Transformers ships its file for older ones.
    # Acts only when the file is imported: llama.cpp picks the protobuf backend right before, for XLM-RoBERTa and T5.
    import sys
    if sys.platform == "win32": return False

    class Finder:
        @classmethod
        def find_spec(cls, name, path = None, target = None):
            if name != "sentencepiece.sentencepiece_model_pb2": return None
            found = (finder.find_spec(name, path, target) for finder in list(sys.meta_path) if finder is not cls)
            spec = next(filter(None, found), None)
            run = getattr(getattr(spec, "loader", None), "exec_module", None)
            if run is None: return spec

            def exec_module(module):
                try: run(module)
                except Exception:
                    try: from transformers.utils import sentencepiece_model_pb2_new as older
                    except Exception:
                        try: from transformers.utils import sentencepiece_model_pb2 as older
                        except Exception: older = None
                    if older is None: raise
                    sys.modules[name] = older
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, Finder)
    return True


try:
    SENTENCEPIECE_PROTOBUF_PRELUDE = "\n".join((
        SENTENCEPIECE_PROTOBUF_MARKER, inspect.getsource(_unsloth_sentencepiece_protobuf).rstrip("\n"),
        "try: _unsloth_sentencepiece_protobuf()", "except Exception: pass", ""))
except (OSError, TypeError):
    SENTENCEPIECE_PROTOBUF_PRELUDE = None


def patch_converter_source_for_sentencepiece_protobuf(content):
    """Insert the prelude after the converter's first `import gguf`. Idempotent."""
    return _insert_after_import_gguf(content, SENTENCEPIECE_PROTOBUF_PRELUDE, SENTENCEPIECE_PROTOBUF_MARKER)
