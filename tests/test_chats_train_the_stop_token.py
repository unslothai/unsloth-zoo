# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset, IterableDataset

import unsloth_zoo.dataset_utils as dataset_utils
from unsloth_zoo.dataset_utils import _ChatStops, sft_prepare_dataset, train_on_responses_only

trl_sft = pytest.importorskip("trl.trainer.sft_trainer")

CHAT = [
    {"role": "user", "content": "First question?"},
    {"role": "assistant", "content": "ANSWERONE."},
    {"role": "user", "content": "Second question?"},
    {"role": "assistant", "content": "ANSWERTWO."},
]


def _tokenizer(name):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception as e:
        pytest.skip(f"{name} unavailable: {e}")


def _prepare(tokenizer, rows, assistant_only = False, packing = False, max_length = 512):
    args = SimpleNamespace(
        max_length = max_length, max_seq_length = max_length, dataset_text_field = "text", dataset_num_proc = 1,
        remove_unused_columns = True, assistant_only_loss = assistant_only, completion_only_loss = None, packing = packing,
    )
    fields = trl_sft.DataCollatorForLanguageModeling.__dataclass_fields__
    completion = {"completion_only_loss": "prompt" in rows[0]} if "completion_only_loss" in fields else {}
    collator = trl_sft.DataCollatorForLanguageModeling(pad_token_id = 0, **completion)
    trainer = SimpleNamespace(model = None, data_collator = collator)
    data = sft_prepare_dataset(trainer, Dataset.from_list(rows), tokenizer, args, packing, None, "train")
    return data, collator


def _trained(tokenizer, data, collator):
    batch = collator([{k: v for k, v in data[0].items() if k != "token_type_ids"}])
    ids, labels = batch["input_ids"][0].tolist(), batch["labels"][0].tolist()
    return tokenizer.decode(ids), tokenizer.decode([label for label in labels if label != -100])


MESSAGES = [{"messages": CHAT}] * 3
COMPLETION = [{"prompt": CHAT[:1], "completion": CHAT[1:]}] * 3


@pytest.mark.parametrize("rows, assistant_only", [(MESSAGES, True), (COMPLETION, True), (COMPLETION, False)])
def test_every_gpt_oss_answer_trains_return(rows, assistant_only, capsys, monkeypatch):
    tokenizer = _tokenizer("unsloth/gpt-oss-20b")
    text, trained = _trained(tokenizer, *_prepare(tokenizer, rows, assistant_only))
    assert "ANSWERONE.<|end|>" in text and "ANSWERTWO.<|return|>" in text
    assert "ANSWERONE.<|return|>" in trained and "ANSWERTWO.<|return|>" in trained
    assert "First question" not in trained and ("Second question" not in trained) == assistant_only
    assert "3 earlier gpt-oss answers" in capsys.readouterr().out
    monkeypatch.setenv("UNSLOTH_TRAIN_TO_STOP", "0")
    text, trained = _trained(tokenizer, *_prepare(tokenizer, rows, assistant_only))
    assert "ANSWERONE.<|end|>" in trained and "ANSWERTWO.<|return|>" in trained
    assert "gpt-oss answer" not in capsys.readouterr().out


def test_gpt_oss_reasoning_calls_and_partial_answers_keep_their_end():
    tokenizer = _tokenizer("unsloth/gpt-oss-20b")
    text = (
        "<|start|>user<|message|>Q<|end|>"
        "<|start|>assistant<|channel|>analysis<|message|>THOUGHT<|end|>"
        "<|start|>assistant<|channel|>final<|message|>PART<|end|>"
        "<|start|>assistant<|channel|>final<|message|>REST<|end|>"
        "<|start|>user<|message|>Q<|end|>"
    )
    ids = tokenizer(text, add_special_tokens = False)["input_ids"]
    assert tokenizer.decode(_ChatStops(tokenizer).labels(ids)) == text.replace("REST<|end|>", "REST<|return|>")
    assert _ChatStops(tokenizer).labels(ids[:-8]) == ids[:-8]


@pytest.mark.parametrize("packing", [False, True])
def test_packed_and_cut_gpt_oss_rows_keep_their_labels(packing):
    tokenizer = _tokenizer("unsloth/gpt-oss-20b")
    data, collator = _prepare(tokenizer, MESSAGES, True, packing = packing, max_length = 120)
    row = data[0]
    assert len(row["input_ids"]) == len(row["labels"]) <= 120
    assert "ANSWERONE.<|return|>" in _trained(tokenizer, data, collator)[1]


GLM = ["unsloth/GLM-4.5-Air", "unsloth/GLM-4.7-Flash", "unsloth/GLM-5.3-Flash"]
CALL = {"role": "assistant", "content": "", "tool_calls": [
    {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": {"city": "Paris"}}}]}


def _text_rows(tokenizer, chat = CHAT):
    return [{"text": tokenizer.apply_chat_template(chat, tokenize = False)}] * 3


@pytest.mark.parametrize("name", GLM)
@pytest.mark.parametrize("kind", ["messages", "completion", "text"])
def test_every_glm_answer_ends_in_the_next_message_start(name, kind, capsys, monkeypatch):
    tokenizer = _tokenizer(name)
    rows = {"messages": MESSAGES, "completion": COMPLETION, "text": _text_rows(tokenizer)}[kind]
    data, collator = _prepare(tokenizer, rows)
    text, trained = _trained(tokenizer, data, collator)
    assert text.endswith("ANSWERTWO.<|user|>") and trained.endswith("ANSWERTWO.<|user|>")
    assert "<|endoftext|>" not in text and text.count("<|user|>") == 3
    assert "no end after the last answer, so <|user|>" in capsys.readouterr().out
    ids = data[0]["input_ids"]
    masked = lambda: tokenizer.decode([
        label for label in train_on_responses_only(None, tokenizer = tokenizer, return_function = True)({"input_ids": [ids]})["labels"][0]
        if label != -100
    ])
    kept = masked()
    assert "ANSWERONE.<|user|>" in kept and kept.endswith("ANSWERTWO.<|user|>") and "question" not in kept
    monkeypatch.setenv("UNSLOTH_TRAIN_TO_STOP", "0")
    assert "ANSWERONE.<|user|>" not in masked()
    text = _trained(tokenizer, *_prepare(tokenizer, rows))[0]
    assert text.endswith("ANSWERTWO.<|endoftext|>" if kind == "text" else "ANSWERTWO.")


@pytest.mark.parametrize("kind", ["messages", "text"])
def test_a_glm_tool_call_ends_in_observation(kind):
    tokenizer = _tokenizer(GLM[0])
    chat = CHAT[:1] + [CALL]
    data, _ = _prepare(tokenizer, [{"messages": chat}] * 2 if kind == "messages" else _text_rows(tokenizer, chat))
    assert tokenizer.decode(data[0]["input_ids"]).endswith("</tool_call><|observation|>")


ENDS_ITSELF = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}<|endoftext|>{% endfor %}"


@pytest.mark.parametrize("rows, own, end", [
    (MESSAGES, {"continue_final_message": True}, "ANSWERTWO."),
    (MESSAGES, {"chat_template": ENDS_ITSELF}, "ANSWERTWO.<|endoftext|>"),
    (COMPLETION, {"chat_template": ENDS_ITSELF}, "ANSWERTWO.<|endoftext|>"),
])
def test_a_row_with_its_own_template_arguments_keeps_its_end(rows, own, end, mlx_utils):
    tokenizer = _tokenizer(GLM[0])
    rows = [{**row, "chat_template_kwargs": own} for row in rows]
    data, _ = _prepare(tokenizer, rows)
    assert tokenizer.decode(data[0]["input_ids"]).endswith(end)
    if "prompt" in rows[0]:
        ids, _ = mlx_utils._tokenize_mlx_prompt_completion_row(tokenizer, rows[0], append_eos = False)
        assert tokenizer.decode(ids).endswith(end)
    else:
        assert mlx_utils.collect_mlx_texts(tokenizer, rows[0])[0].endswith(end)


def test_plain_text_for_glm_still_ends_in_eos():
    tokenizer = _tokenizer(GLM[0])
    data, _ = _prepare(tokenizer, [{"text": "A page of a book."}] * 2)
    assert tokenizer.decode(data[0]["input_ids"]).endswith("A page of a book.<|endoftext|>")


def test_the_models_stop_tokens_decide():
    tokenizer = _tokenizer(GLM[0])
    render = lambda messages: tokenizer.apply_chat_template(messages, tokenize = False)
    for eos, wanted in ((tokenizer.convert_tokens_to_ids("<|user|>"), "<|user|>"), ([tokenizer.eos_token_id], "<|endoftext|>")):
        model = SimpleNamespace(generation_config = SimpleNamespace(eos_token_id = eos))
        assert _ChatStops(tokenizer, render, model).answer[0] == wanted


def test_a_token_that_opens_every_message_is_no_stop():
    from tokenizers.processors import TemplateProcessing
    tokenizer = _tokenizer("unsloth/Qwen3-0.6B")
    tokenizer.chat_template = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}\n{% endfor %}"
    data, _ = _prepare(tokenizer, MESSAGES)
    ids = data[0]["input_ids"]
    assert tokenizer.decode(ids).endswith("ANSWERTWO.\n<|im_end|>")
    labels = train_on_responses_only(
        None, instruction_part = "<|im_start|>user\n", response_part = "<|im_start|>assistant\n", tokenizer = tokenizer, return_function = True,
    )({"input_ids": [ids]})["labels"][0]
    assert tokenizer.convert_tokens_to_ids("<|im_start|>") not in labels
    # A tokenizer that adds eos itself.
    eos = tokenizer.eos_token
    tokenizer._tokenizer.post_processor = TemplateProcessing(single = f"$A {eos}", special_tokens = [(eos, tokenizer.eos_token_id)])
    data, _ = _prepare(tokenizer, _text_rows(tokenizer))
    assert tokenizer.decode(data[0]["input_ids"]).endswith("ANSWERTWO.\n<|im_end|>")


def test_other_chats_stay_as_they_are(capsys, monkeypatch):
    tokenizer = _tokenizer("unsloth/Qwen3-0.6B")
    data, _ = _prepare(tokenizer, MESSAGES)
    assert "labels" not in data.column_names and "Unsloth: Your chat template" not in capsys.readouterr().out
    monkeypatch.setenv("UNSLOTH_TRAIN_TO_STOP", "0")
    assert _prepare(tokenizer, MESSAGES)[0][:] == data[:]
    glm = _tokenizer("unsloth/GLM-4.5-Air")
    monkeypatch.delenv("UNSLOTH_TRAIN_TO_STOP")
    data, _ = _prepare(glm, [{"messages": CHAT[:3]}])
    assert glm.decode(data[0]["input_ids"]).rstrip().endswith("Second question?")


def test_vision_collator_ends_the_last_glm_answer():
    from unsloth_zoo.vision_utils import UnslothVisionDataCollator
    tokenizer = _tokenizer("unsloth/GLM-4.5-Air")

    class Processor:
        image_token = None
        chat_template, image_processor = tokenizer.chat_template, SimpleNamespace(size = {})
        apply_chat_template = staticmethod(tokenizer.apply_chat_template)

        def __init__(self):
            self.tokenizer = tokenizer

        def __call__(self, text, **kwargs):
            kwargs = {k: v for k, v in kwargs.items() if k in ("padding", "return_tensors", "add_special_tokens", "padding_side")}
            return dict(tokenizer(text, **kwargs))

    model = SimpleNamespace(
        config = SimpleNamespace(vision_config = SimpleNamespace(patch_size = 14), model_type = "x"), max_seq_length = 512,
        get_input_embeddings = lambda: SimpleNamespace(weight = torch.zeros(1)),
    )
    collator = UnslothVisionDataCollator(model, Processor())
    wrap = lambda chat: [{**m, "content": [{"type": "text", "text": m["content"]}]} for m in chat]
    own = {"messages": wrap(CHAT), "chat_template_kwargs": {"continue_final_message": True}}
    assert tokenizer.decode(collator([own])["input_ids"][0]).endswith("ANSWERTWO.")
    for row in ({"messages": wrap(CHAT)}, {"prompt": wrap(CHAT[:1]), "completion": wrap(CHAT[1:])}):
        batch = collator([row])
        assert tokenizer.decode(batch["input_ids"][0]).endswith("ANSWERTWO.<|user|>")
        assert batch["labels"][0].tolist()[-1] == tokenizer.convert_tokens_to_ids("<|user|>")


@pytest.fixture
def mlx_utils():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()
    import unsloth_zoo.mlx.utils as utils
    return utils


def test_mlx_chats_train_the_stop_token(mlx_utils):
    row = COMPLETION[0]
    glm, gpt_oss = _tokenizer("unsloth/GLM-4.5-Air"), _tokenizer("unsloth/gpt-oss-20b")
    ids, labels = mlx_utils._tokenize_mlx_prompt_completion_row(glm, row, append_eos = False)
    assert ids[-1] == labels[-1] == glm.convert_tokens_to_ids("<|user|>") and glm.eos_token_id not in ids
    ids, labels = mlx_utils._tokenize_mlx_prompt_completion_row(gpt_oss, row, append_eos = False)
    assert "ANSWERONE.<|end|>" in gpt_oss.decode(ids)
    assert "ANSWERONE.<|return|>" in gpt_oss.decode([label for label in labels if label != -100])


@pytest.mark.parametrize("name, switch, end", [
    ("unsloth/GLM-4.5-Air", "1", "ANSWERTWO.<|user|>"), ("unsloth/GLM-4.5-Air", "0", "ANSWERTWO."), ("unsloth/Qwen3-0.6B", "1", "<|im_end|>\n"),
])
def test_mlx_rows_end_the_last_answer(mlx_utils, monkeypatch, name, switch, end):
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig
    monkeypatch.setenv("UNSLOTH_TRAIN_TO_STOP", switch)
    tokenizer = _tokenizer(name)
    model = SimpleNamespace(_config = {}, trainable_parameters = dict, named_modules = list, modules = list)
    for rows in (_text_rows(tokenizer), MESSAGES):
        trainer = MLXTrainer(model, tokenizer, Dataset.from_list(rows), args = MLXTrainingConfig(append_eos = False))
        assert tokenizer.decode(trainer.train_dataset[0]["input_ids"]).endswith(end)


def test_the_chats_rendered_to_find_the_end_are_no_dataset_rows(monkeypatch):
    import sys
    import types

    drops = types.SimpleNamespace(_probing = types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "unsloth._template_drops", drops)
    tokenizer, seen = _tokenizer("unsloth/Qwen3-0.6B"), []

    def render(messages):
        seen.append(drops._probing.on)
        return tokenizer.apply_chat_template(messages, tokenize = False)

    _ChatStops(tokenizer, render)
    assert seen and all(seen) and not drops._probing.on
