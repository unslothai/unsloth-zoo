# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""On a Mac a LoRA folder opens with the tokenizer it was trained with, as on a GPU. Real mlx, no Metal needed."""

import json

import pytest

from mlx_simulation import mlx_is_simulated

mx = pytest.importorskip("mlx.core")
if mlx_is_simulated():
    pytest.skip(reason="Needs native MLX, not the torch shim", allow_module_level=True)
pytest.importorskip("mlx_lm")

from mlx.utils import tree_flatten

from unsloth_zoo.mlx.loader import FastMLXModel

BASE = "{% for m in messages %}<{{ m['content'] }}>{% endfor %}"
TRAINED = "{% for m in messages %}[{{ m['content'] }}]{% endfor %}"
CONFIG = dict(
    model_type="llama", architectures=["LlamaForCausalLM"], hidden_size=32, num_hidden_layers=1, intermediate_size=64,
    num_attention_heads=4, num_key_value_heads=4, rms_norm_eps=1e-6, vocab_size=20, tie_word_embeddings=False,
    max_position_embeddings=64, eos_token_id=2,
)


def _load(folder, **kwargs):
    return FastMLXModel.from_pretrained(str(folder), load_in_4bit=False, dtype="float32", **kwargs)


def _shown(tokenizer):
    return tokenizer.apply_chat_template([{"role": "user", "content": "w5"}], tokenize=False)


@pytest.fixture(params=[BASE, None], ids=["other_template", "no_template"])
def base(request, tmp_path):
    from mlx_lm.models import llama
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    folder = tmp_path / "base"
    folder.mkdir()
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, 16)}}
    words = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=words, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    tokenizer.chat_template = request.param
    tokenizer.save_pretrained(folder)
    (folder / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    weights = dict(tree_flatten(llama.Model(llama.ModelArgs.from_dict(CONFIG)).parameters()))
    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    return folder


@pytest.fixture
def lora(base, tmp_path):
    model, tokenizer = _load(base)
    model = FastMLXModel.get_peft_model(model, r=4, lora_alpha=4, use_gradient_checkpointing=False)
    tokenizer.chat_template = TRAINED
    tokenizer._tokenizer.eos_token = "w4"
    tokenizer._tokenizer.add_tokens(["<answer>"])
    folder = tmp_path / "lora"
    model.save_pretrained(str(folder))
    tokenizer.save_pretrained(str(folder))
    return folder


def test_a_lora_opens_with_its_own_tokenizer(lora):
    _, tokenizer = _load(lora)
    assert _shown(tokenizer) == "[w5]" and tokenizer.has_chat_template
    assert tokenizer.eos_token == "w4"
    assert {2, 4} <= set(tokenizer.eos_token_ids)  # the base model's end token still stops an answer
    assert tokenizer.encode("<answer>", add_special_tokens=False) == [16]


def test_a_template_of_the_caller_comes_first(lora):
    _, tokenizer = _load(lora, chat_template="{% for m in messages %}({{ m['content'] }}){% endfor %}")
    assert _shown(tokenizer) == "(w5)"
    assert tokenizer.eos_token == "w4"


def _only_the_template(folder, template):
    """The LoRA's folder with the tokenizer of its base and another chat template."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(folder.parent / "base"))
    tokenizer.chat_template = template
    for file in [*folder.glob("*token*"), *folder.glob("chat_template*")]:
        file.unlink()
    tokenizer.save_pretrained(str(folder))


def _count_tokenizer_loads(monkeypatch):
    import mlx_lm.utils

    paths, load = [], mlx_lm.utils.load_tokenizer
    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", lambda path, *a, **k: paths.append(path) or load(path, *a, **k))
    return paths


def test_another_template_alone_needs_no_second_tokenizer(lora, monkeypatch):
    _only_the_template(lora, TRAINED + "<think></think>")
    loads = _count_tokenizer_loads(monkeypatch)
    _, tokenizer = _load(lora)
    assert _shown(tokenizer) == "[w5]<think></think>" and tokenizer.has_chat_template
    assert len(loads) == 1


@pytest.mark.parametrize("form", ["files", "settings"])
def test_a_lora_keeps_all_its_named_templates(lora, form):
    named = {"default": TRAINED, "tool_use": "tools:" + TRAINED}
    _only_the_template(lora, named)
    if form == "settings":
        (lora / "chat_template.jinja").unlink(missing_ok=True)
        for file in (lora / "additional_chat_templates").glob("*"):
            file.unlink()
        settings = json.loads((lora / "tokenizer_config.json").read_text(encoding="utf-8"))
        settings["chat_template"] = [{"name": name, "template": text} for name, text in named.items()]
        (lora / "tokenizer_config.json").write_text(json.dumps(settings), encoding="utf-8")
    _, tokenizer = _load(lora)
    assert tokenizer.chat_template == named
    assert _shown(tokenizer) == "[w5]"


def test_a_lora_with_the_tokenizer_of_its_base_changes_nothing(base, lora, monkeypatch):
    template = (base / "chat_template.jinja").read_text() if (base / "chat_template.jinja").is_file() else None
    _only_the_template(lora, template)
    _, plain = _load(base)
    loads = _count_tokenizer_loads(monkeypatch)
    _, tokenizer = _load(lora)
    assert len(loads) == 1
    for name in ("chat_template", "eos_token_ids", "has_chat_template", "has_thinking", "has_tool_calling"):
        assert getattr(tokenizer, name) == getattr(plain, name), name
    assert tokenizer.get_vocab() == plain.get_vocab()


def test_a_folder_with_only_the_template_keeps_the_base_vocabulary(lora):
    (lora / "tokenizer.json").unlink()
    _, tokenizer = _load(lora)
    assert _shown(tokenizer) == "[w5]" and tokenizer.has_chat_template
    assert tokenizer.eos_token == "</s>"


def test_a_template_in_the_tokenizer_settings_is_read(lora):
    (lora / "chat_template.jinja").unlink(missing_ok=True)
    settings = json.loads((lora / "tokenizer_config.json").read_text(encoding="utf-8"))
    (lora / "tokenizer_config.json").write_text(json.dumps({**settings, "chat_template": TRAINED}), encoding="utf-8")
    assert _shown(_load(lora)[1]) == "[w5]"


def test_a_tokenizer_with_more_tokens_than_the_model_is_not_used(base, lora):
    from transformers import AutoTokenizer

    bigger = AutoTokenizer.from_pretrained(str(lora))
    bigger.add_tokens([f"<extra{i}>" for i in range(8)])
    bigger.save_pretrained(str(lora))
    with pytest.warns(UserWarning, match="more tokens than the model"):
        _, tokenizer = _load(lora)
    assert _shown(tokenizer) == "[w5]"
    assert max(tokenizer.get_vocab().values()) < CONFIG["vocab_size"]


def test_a_lora_without_a_tokenizer_opens_with_the_base_one(base, lora):
    for file in [*lora.glob("*token*"), *lora.glob("chat_template*")]:
        file.unlink()
    _, tokenizer = _load(lora)
    assert tokenizer.eos_token == "</s>"
    if tokenizer.has_chat_template:
        assert _shown(tokenizer) == "<w5>"
