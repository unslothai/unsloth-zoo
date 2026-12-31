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


@pytest.fixture
def byte_level(tmp_path):
    """DeepSeek-R1-Distill-Qwen's kind: the settings name a SentencePiece class, the vocabulary is byte level."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    words = Tokenizer(models.BPE())
    words.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    words.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=["<s>", "</s>", "<pad>"], show_progress=False)
    words.train_from_iterator(["Hello world, two  spaces"], trainer)
    folders = tmp_path / "base", tmp_path / "lora"
    for folder, pad in zip(folders, ("<pad>", "</s>")):
        PreTrainedTokenizerFast(
            tokenizer_object=words, bos_token="<s>", eos_token="</s>", pad_token=pad, chat_template=BASE,
        ).save_pretrained(folder)
        settings = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
        settings["tokenizer_class"] = "LlamaTokenizerFast"
        (folder / "tokenizer_config.json").write_text(json.dumps(settings), encoding="utf-8")
    (folders[0] / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    assert AutoTokenizer.from_pretrained(str(folders[1])).pad_token == "</s>"
    return folders


def _open(base, lora, **kwargs):
    from unsloth_zoo.mlx.loader import _load_mlx_lm_tokenizer

    return _load_mlx_lm_tokenizer(base, lora, {"trust_remote_code": False}, {"vocab_size": 400}, **kwargs)


def test_a_lora_folder_without_a_model_config_reads_text_as_its_base(byte_level):
    base, lora = byte_level
    plain, tokenizer = _open(base, None), _open(base, lora)
    text = "Hello world, two  spaces"
    assert tokenizer.pad_token == "</s>" != plain.pad_token
    assert tokenizer.encode(text) == plain.encode(text)
    assert tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)) == text
    assert tokenizer.name_or_path == plain.name_or_path  # the GGUF export reads the config.json there


def test_a_lora_keeps_what_mlx_lm_knows_about_its_model(byte_level, monkeypatch):
    """Muse Spark's stop tokens and answer format come from its config.json, which a LoRA folder may not have."""
    import mlx_lm.utils

    base, lora = byte_level
    load = mlx_lm.utils.load_tokenizer

    def with_defaults(path, *args, **kwargs):
        tokenizer = load(path, *args, **kwargs)
        if path == base:
            tokenizer.eos_token_ids = {1, 7}
            tokenizer._response_format = {"initial_state": "header"}
        return tokenizer

    monkeypatch.setattr(mlx_lm.utils, "load_tokenizer", with_defaults)
    tokenizer = _open(base, lora)
    assert tokenizer.pad_token == "</s>" and tokenizer.eos_token_ids == {1, 7}
    assert tokenizer._response_format == {"initial_state": "header"}


@pytest.mark.parametrize("saved, revision, expected", [
    ("earlier", None, "current"), ("earlier", "0" * 40, "earlier"), ("own", None, "own"), ("current", None, "current"),
])
def test_an_earlier_template_of_the_base_does_not_undo_its_repair(byte_level, monkeypatch, saved, revision, expected):
    from types import SimpleNamespace

    import huggingface_hub

    base, lora = byte_level
    texts = {"earlier": "old:" + BASE, "own": TRAINED, "current": BASE}
    (lora / "chat_template.jinja").write_text(texts[saved], encoding="utf-8")
    history, asked = {"c3": BASE, "c2": BASE, "c1": texts["earlier"], "c0": "oldest:" + BASE}, []

    class Hub:
        def __init__(self, token=None):
            assert token == "hf_test"

        def list_repo_commits(self, repo):
            asked.append(repo)
            return [SimpleNamespace(commit_id=name) for name in history]

        def get_paths_info(self, repo, names, revision, expand):
            changed = {"c3": "c2"}.get(revision, revision)
            return [SimpleNamespace(path=names[0], last_commit=SimpleNamespace(oid=changed))]

        def hf_hub_download(self, repo, name, revision, local_dir):
            asked.append(revision)
            with open(f"{local_dir}/{name}", "w", encoding="utf-8") as file:
                file.write(history[revision])

    monkeypatch.setattr(huggingface_hub, "HfApi", Hub)
    tokenizer = _open(base, lora, repo="org/base", revision=revision, hf_token="hf_test")
    assert tokenizer.chat_template == texts[expected] and tokenizer.pad_token == "</s>"
    assert asked == {("earlier", None): ["org/base", "c3", "c1"], ("own", None): ["org/base", "c3", "c1", "c0"]}.get(
        (saved, revision), [])


def test_a_chat_format_written_in_python_is_kept(byte_level):
    base, lora = byte_level
    settings = json.loads((base / "tokenizer_config.json").read_text(encoding="utf-8"))
    (base / "tokenizer_config.json").write_text(
        json.dumps({**settings, "chat_template_type": "deepseek_v32"}), encoding="utf-8")
    plain = _open(base, None)
    with pytest.warns(UserWarning, match="written in Python"):
        tokenizer = _open(base, lora)
    assert tokenizer._chat_template is plain._chat_template is not None


def test_code_in_a_lora_folder_does_not_run_without_consent(byte_level):
    base, lora = byte_level
    settings = json.loads((lora / "tokenizer_config.json").read_text(encoding="utf-8"))
    settings.update(tokenizer_class="Planted", auto_map={"AutoTokenizer": ["planted.Planted", None]})
    (lora / "tokenizer_config.json").write_text(json.dumps(settings), encoding="utf-8")
    (lora / "planted.py").write_text(f"open({str(lora / 'ran')!r}, 'w').close()\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="planted.py"):
        tokenizer = _open(base, lora)
    assert not (lora / "ran").exists() and tokenizer.pad_token == "<pad>"


def test_a_vision_lora_opens_with_its_template(tmp_path):
    pytest.importorskip("mlx_vlm")
    pytest.importorskip("torchvision")
    from huggingface_hub import snapshot_download

    try:
        base = snapshot_download("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration")
    except Exception as error:
        pytest.skip(reason=f"the tiny model cannot be downloaded: {error}")
    model, processor = _load(base)
    plain = processor.chat_template
    model = FastMLXModel.get_peft_model(model, r=4, use_gradient_checkpointing=False)
    for template in (TRAINED, plain):
        processor.chat_template = processor.tokenizer.chat_template = template
        folder = tmp_path / str(len(template))
        model.save_pretrained(str(folder))
        processor.save_pretrained(str(folder))
        opened = _load(folder)[1]
        assert opened.chat_template == opened.tokenizer.chat_template == template
