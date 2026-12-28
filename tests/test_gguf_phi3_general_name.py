# SPDX-License-Identifier: AGPL-3.0-only
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PHI3 = {"<unk>": False, "<s>": False, "</s>": True, "<|endoftext|>": False, "<|user|>": True, "<|end|>": True,
    "<|placeholder6|>": False}


@pytest.fixture(scope = "module")
def llama_cpp():
    spec = importlib.util.spec_from_file_location("llama_cpp_phi3_general_name", ROOT / "unsloth_zoo" / "llama_cpp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _named(llama_cpp, tmp_path, folder, tokens, architecture = "LlamaForCausalLM", files = {}, **options):
    model = tmp_path / folder
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    for file, text in files.items(): (model / file).write_text(text)
    if tokens is not None:
        added = [dict(id = i, content = token, rstrip = rstrip) for i, (token, rstrip) in enumerate(tokens.items())]
        (model / "tokenizer.json").write_text(json.dumps(dict(added_tokens = added)))
    converter = tmp_path / "convert.py"
    converter.write_text(
        "import argparse\n"
        "p = argparse.ArgumentParser(); p.add_argument('--outfile'); p.add_argument('--model-name')\n"
        "a, _ = p.parse_known_args()\n"
        "open(a.outfile, 'wb').write(b'GGUF'); print(a.model_name, file = open('names.txt', 'a'))\n"
    )
    llama_cpp.convert_to_gguf("out", f"{tmp_path}/{folder}", converter_location = str(converter), **options)
    return (tmp_path / "names.txt").read_text().split("\n")[:-1]


@pytest.mark.parametrize("folder, name", [
    ("model", "Phi-3 model"),
    ("phi 3.5 chat", "Phi-3 phi 3.5 chat"),
    ("Phi-3.5-mini-instruct", "Phi-3.5-mini-instruct"),
    ("my_phi3", "my_phi3"),
    ("chat/", "Phi-3 chat"),
])
def test_llama_cpp_recognises_phi_3_by_its_name(llama_cpp, tmp_path, monkeypatch, folder, name):
    monkeypatch.chdir(tmp_path)
    assert _named(llama_cpp, tmp_path, folder, PHI3) == [name]


@pytest.mark.parametrize("tokens", [
    None,
    {"<s>": False, "</s>": False},
    {**PHI3, "<|user|>": False},
    {token: rstrip for token, rstrip in PHI3.items() if token != "</s>"},
    {token: rstrip for token, rstrip in PHI3.items() if token != "<unk>"},
    {**PHI3, "<|im_end|>": False},
], ids = ["no tokenizer.json", "Llama", "keeps whitespace", "Phi-4-mini", "no unk", "Dolphin"])
def test_other_models_keep_their_name(llama_cpp, tmp_path, monkeypatch, tokens):
    monkeypatch.chdir(tmp_path)
    assert _named(llama_cpp, tmp_path, "model", tokens) == ["None"]


@pytest.mark.parametrize("architecture, config, name", [
    ("LlamaForCausalLM", {}, "None"),
    ("LlamaForCausalLM", {"added_tokens_decoder": {"32000": {"content": "<|endoftext|>"}}}, "Phi-3 model"),
    ("Phi3ForCausalLM", {}, "Phi-3 model"),
])
def test_no_phi_3_name_when_the_converter_misses_its_tokens(llama_cpp, tmp_path, monkeypatch, architecture, config, name):
    # llama.cpp refuses to load a "phi-3" GGUF without <|endoftext|>.
    monkeypatch.chdir(tmp_path)
    files = {"tokenizer.model": "", "tokenizer_config.json": json.dumps(config)}
    assert _named(llama_cpp, tmp_path, "model", PHI3, architecture, files) == [name]
