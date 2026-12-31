# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import re
import shutil
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file

from unsloth_zoo import llama_cpp

# Runs the real converter classes without a tokenizer, and records the largest array that is quantized at once.
_DRIVER = b"""\
if __name__ == "__main__":
    import json
    from conversion.gemma import Gemma3NModel, Gemma4Model
    from conversion.llama import LlamaModel
    from conversion.qwen import Qwen3MoeModel
    logging.basicConfig(level = logging.INFO, stream = sys.stdout)
    if "--quiet" not in sys.argv: logger.setLevel(logging.DEBUG)
    largest, grouped = [0], gguf.quants._apply_over_grouped_rows
    def watched(func, arr, *args, **kwargs):
        largest[0] = max(largest[0], arr.nbytes)
        return grouped(func, arr, *args, **kwargs)
    gguf.quants._apply_over_grouped_rows = watched
    kinds = {"q8_0": "MOSTLY_Q8_0", "bf16": "MOSTLY_BF16", "f16": "MOSTLY_F16", "f32": "ALL_F32"}
    for case in json.loads(Path(sys.argv[1]).read_text(encoding = "utf-8")):
        cls = {"llama": LlamaModel, "qwen3moe": Qwen3MoeModel, "gemma3n": Gemma3NModel, "gemma4": Gemma4Model}[case["class"]]
        cls.set_vocab = lambda self: None
        largest[0] = 0
        print("CASE", case["id"], flush = True)
        with torch.inference_mode():
            cls(Path(case["model"]), getattr(gguf.LlamaFileType, kinds[case["kind"]]), Path(case["out"]), **case["options"]).write()
        print("LARGEST", largest[0], flush = True)
"""
_ROWS, _KINDS = 640, ("q8_0", "bf16", "f16", "f32")
_BASE = {
    "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 32,
    "intermediate_size": 96, "rms_norm_eps": 1e-6, "vocab_size": _ROWS, "max_position_embeddings": 128, "rope_theta": 10000.0,
}


def _model(path, architecture, config, tensors, dtype):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"architectures": [architecture], **_BASE, **config}), encoding = "utf-8")
    save_file({k: (torch.randn(*shape) * 0.05).to(dtype) for k, shape in tensors.items()}, str(path / "model.safetensors"), {"format": "pt"})
    return str(path)


def _models(root):
    torch.manual_seed(3407)
    attention = {"model.layers.0.self_attn.q_proj.weight": (64, 64), "model.layers.0.self_attn.k_proj.weight": (64, 64)}
    tables = {"model.embed_tokens.weight": (_ROWS, 64), "lm_head.weight": (_ROWS, 64), "model.norm.weight": (64,), **attention}
    out = {}
    for name, dtype in (("bf16", torch.bfloat16), ("f16", torch.float16), ("f32", torch.float32)):
        out[f"llama_{name}"] = "llama", _model(root / f"llama_{name}", "LlamaForCausalLM", {}, tables, dtype)
    # No quantized block fits 33 columns: these tensors become F16.
    odd = {"model.embed_tokens.weight": (_ROWS, 33), "model.norm.weight": (33,)}
    out["odd"] = "llama", _model(root / "odd", "LlamaForCausalLM", {}, odd, torch.bfloat16)
    experts = {f"model.layers.0.mlp.experts.{e}.{k}_proj.weight": (64, 64) for e in range(4) for k in ("gate", "up", "down")}
    moe = {"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64}
    out["moe"] = "qwen3moe", _model(root / "moe", "Qwen3MoeForCausalLM", moe, {**tables, **experts}, torch.bfloat16)
    # Gemma 3n: both tables are shorter than the vocabulary, and the converter pads them.
    text = {
        **_BASE, "hidden_size_per_layer_input": 32, "altup_num_inputs": 4, "altup_active_idx": 0, "num_kv_shared_layers": 0,
        "activation_sparsity_pattern": [0.95], "layer_types": ["sliding_attention"], "sliding_window": 16, "vocab_size_per_layer_input": _ROWS - 24,
    }
    p = "model.language_model."
    gemma = {p + "embed_tokens.weight": (_ROWS - 5, 64), p + "embed_tokens_per_layer.weight": (_ROWS - 24, 32)}
    out["gemma3n"] = "gemma3n", _model(root / "gemma3n", "Gemma3nForConditionalGeneration", {"text_config": text}, gemma, torch.bfloat16)
    # Gemma 4: the token table has rows past the tokenizer, and the converter drops them.
    text = {**text, "global_head_dim": 32, "num_global_key_value_heads": 2, "vocab_size_per_layer_input": _ROWS}
    text["rope_parameters"] = {k: {"rope_type": "proportional", "rope_theta": 10000.0, "partial_rotary_factor": 0.5} for k in ("full_attention", "sliding_attention")}
    gemma = {p + "embed_tokens.weight": (_ROWS, 64), p + "embed_tokens_per_layer.weight": (_ROWS, 256)}
    out["gemma4"] = "gemma4", _model(root / "gemma4", "Gemma4ForConditionalGeneration", {"text_config": text}, gemma, torch.bfloat16)
    vocab = {"model": {"vocab": {f"t{i}": i for i in range(_ROWS - 9)}}, "added_tokens": []}
    (root / "gemma4" / "tokenizer.json").write_text(json.dumps(vocab), encoding = "utf-8")
    return out


@pytest.fixture(scope = "module")
def converter(tmp_path_factory):
    """The converter that an export generates today, with its own conversion/ and gguf-py/."""
    root = tmp_path_factory.mktemp("converter")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UNSLOTH_LLAMA_CPP_CONVERTER_CACHE", str(root / "cache"))
        patch.setattr(llama_cpp, "LLAMA_CPP_DEFAULT_DIR", str(root / "install"))
        try:
            script = llama_cpp._download_convert_hf_to_gguf("unsloth_parts_test")[0]
        except Exception as error:
            pytest.skip(f"the converter could not be downloaded: {error}")
        finally:
            llama_cpp._download_convert_hf_to_gguf.cache_clear()
    if not os.path.isdir(os.path.join(os.path.dirname(script), "conversion")):
        pytest.skip("the converter came without its conversion package")
    return script


def _run(converter, name, change, cases, root, *flags):
    with open(converter, "rb") as f: content = f.read()
    head = content[: llama_cpp._MAIN_GUARD_PATTERN.search(content).start()]
    script = os.path.join(os.path.dirname(converter), f"{name}.py")
    with open(script, "wb") as f: f.write(change(head) + _DRIVER)
    out = root / name
    out.mkdir()
    for c in cases:  # what an export that was killed half way leaves behind
        if "split" not in c["id"]: (out / f"{c['id']}.gguf").write_bytes(b"GGUF" + b"\1" * 5000)
    todo = root / f"{name}.json"
    todo.write_text(json.dumps([{**c, "out": str(out / f"{c['id']}.gguf")} for c in cases]), encoding = "utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, script, str(todo), *flags], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env)
    assert result.returncode == 0, (result.stdout + result.stderr)[-6000:]
    logs = re.split(r"^CASE (\S+)\s*$", result.stdout, flags = re.MULTILINE)
    logs = {k: (v.count("parts of rows"), int(re.search(r"^LARGEST (\d+)", v, re.MULTILINE).group(1))) for k, v in zip(logs[1::2], logs[2::2])}
    files = {f.name: f.read_bytes() for f in out.iterdir()}
    return files, logs, result.stdout


def test_parts_give_the_same_file(converter, tmp_path):
    models = _models(tmp_path)
    cases = [dict(id = f"{m}-{k}", kind = k, model = models[m][1], options = {}, **{"class": models[m][0]}) for m in models for k in _KINDS]
    for way, options in (("temp", {"use_temp_file": True}), ("big", {"is_big_endian": True}), ("split", {"split_max_size": 100000}), ("eager", {"eager": True})):
        for k in ("q8_0", "bf16"):
            cases.append(dict(id = f"{way}-{k}", kind = k, model = models["llama_bf16"][1], options = options, **{"class": "llama"}))
    limit = 32768
    whole, logs, _ = _run(converter, "whole", lambda s: s.replace(b"limit = 1 << 29", b"limit = 1 << 60"), cases, tmp_path)
    parts, sliced, _ = _run(converter, "parts", lambda s: s.replace(b"limit = 1 << 29", b"limit = %d" % limit), cases, tmp_path)
    assert set(whole) == set(parts) and len(whole) > len(cases)  # the split ones have more than one file
    assert [name for name in whole if whole[name] != parts[name]] == []
    assert not any(n for n, _ in logs.values())
    # Tables over the limit: two for Llama and for Gemma, one for "odd"; --no-lazy keeps the converter's own path.
    expected = {c["id"]: 0 if c["id"].startswith("eager") else 1 if c["id"].startswith("odd") else 2 for c in cases}
    assert {k: n for k, (n, _) in sliced.items()} == expected
    for k in ("llama_bf16-q8_0", "gemma3n-q8_0", "gemma4-bf16", "temp-q8_0", "big-bf16", "split-q8_0"):
        assert sliced[k][1] <= 16384 < 32768 < logs[k][1], (k, sliced[k], logs[k])  # 64 rows of 64 columns are not a table


def test_a_converter_that_cannot_do_it_works_as_before(converter, tmp_path):
    cls, model = _models(tmp_path)["llama_bf16"]
    cases = [{"id": "x", "kind": "q8_0", "model": model, "options": {}, "class": cls}]
    normal, logs, text = _run(converter, "normal", lambda s: s, cases, tmp_path)
    assert logs["x"][0] == 0 and "converts each tensor at once" not in text  # below 512 MB nothing changes
    # Neither an older gguf-py nor a class that upstream changed may stop the export.
    loader = b"conversion.base.LazyTorchTensor.from_local_tensor"
    broken = {
        "old": (b"del gguf.lazy.LazyChunkedTensor\n", b""),
        "other": (b"import conversion.base\n_kept, conversion.base.ModelBase.prepare_tensors = conversion.base.ModelBase.prepare_tensors, len\n", b"conversion.base.ModelBase.prepare_tensors = _kept\n"),
        "loader": (b"import conversion.base\n_kept = conversion.base.LazyTorchTensor.__dict__['from_local_tensor']\n" + loader + b" = classmethod(lambda cls, t, name: None)\n", loader + b" = _kept\n"),
        "writer": (b"import gguf.lazy\ngguf.lazy.LazyChunkedTensor.tofile = lambda self, file: file.write(b'other')\n", b""),
        "no_to": (b"import conversion.base\nconversion.base.LazyTorchTensor.__getattr__, _kept = None, conversion.base.LazyTorchTensor.__getattr__\n", b"conversion.base.LazyTorchTensor.__getattr__ = _kept\n"),
    }
    for name, (before, after) in broken.items():
        change = lambda s: s.replace(llama_cpp._LARGE_TENSORS_MARKER, before + llama_cpp._LARGE_TENSORS_MARKER).replace(b"limit = 1 << 29", b"limit = 32768") + after
        files, logs, text = _run(converter, name, change, cases, tmp_path)
        assert text.count("converts each tensor at once") == 1 and logs["x"][0] == 0
        assert files == normal
        # After a failed export these would start a reinstall, or name this line as the reason.
        assert not llama_cpp._looks_like_converter_dep_error(text) and not llama_cpp._looks_like_gguf_skew(text)
        assert "Error" not in text and "Exception" not in text


def test_an_export_prints_what_it_printed_before(converter, tmp_path):
    cls, model = _models(tmp_path)["gemma3n"]
    cases = [{"id": "x", "kind": "q8_0", "model": model, "options": {}, "class": cls}]
    seen = []
    for name, limit in (("whole", b"1 << 60"), ("parts", b"32768")):
        _, _, text = _run(converter, name, lambda s: s.replace(b"limit = 1 << 29", b"limit = " + limit), cases, tmp_path, "--quiet")
        text = re.sub(r"^LARGEST .*$", "", text, flags = re.MULTILINE)
        seen.append(text.replace(str(tmp_path / name), "OUT").replace(repr(str(tmp_path / name))[1:-1], "OUT"))
    assert seen[0] == seen[1] and "per_layer_token_embd.weight" in seen[0]


def test_patching_twice_is_patching_once(converter, tmp_path, monkeypatch):
    with open(converter, "rb") as f: once = f.read()
    tree = tmp_path / "tree"
    shutil.copytree(os.path.dirname(converter), tree, ignore = shutil.ignore_patterns("__pycache__", "unsloth_*"))
    source = next(tree / n for n in llama_cpp.LLAMA_CPP_CONVERTER_FILENAMES if (tree / n).is_file())
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR", str(tree))
    before = once.replace(llama_cpp._LARGE_TENSORS_BLOCK, b"")
    assert once.count(llama_cpp._LARGE_TENSORS_MARKER) == 1 and llama_cpp._LARGE_TENSORS_MARKER not in before
    # Upstream's file, one that this version patched, and one that an older Unsloth patched.
    for content in (source.read_bytes(), once, before):
        source.write_bytes(content)
        for _ in range(2):  # the second time is another export after a restart
            llama_cpp._download_convert_hf_to_gguf.cache_clear()
            with open(llama_cpp._download_convert_hf_to_gguf("unsloth_parts_test")[0], "rb") as f: assert f.read() == once
    llama_cpp._download_convert_hf_to_gguf.cache_clear()


def test_the_patch_is_idempotent_and_keeps_line_ends():
    script = b"import gguf\nif __name__ == \"__main__\":\n    pass\n"
    patched, status = llama_cpp._patch_large_tensors(script)
    assert status == "applied" and llama_cpp._patched_content_parses(patched)
    assert llama_cpp._patch_large_tensors(patched) == (patched, "already-applied")
    crlf, _ = llama_cpp._patch_large_tensors(script.replace(b"\n", b"\r\n"))
    assert b"\n" not in crlf.replace(b"\r\n", b"") and crlf.replace(b"\r\n", b"\n") == patched
    assert llama_cpp._patch_large_tensors(b"import gguf\n") == (b"import gguf\n", "pattern-missing")
