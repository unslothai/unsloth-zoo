# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Assistant calls and answers are trained; tool results, user and system turns are masked."""

from types import SimpleNamespace

import pytest

from unsloth_zoo.dataset_utils import sft_prepare_dataset, train_on_responses_only

transformers = pytest.importorskip("transformers")
datasets = pytest.importorskip("datasets")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two integers.",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        },
    }
]


def _call(a, b):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": "multiply", "arguments": {"a": a, "b": b}}}],
    }


CONVERSATION = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "What is 77 * 88? USERQ_1"},
    _call(77, 88),
    {"role": "tool", "name": "multiply", "content": "TOOLOUT_9137"},
    {"role": "assistant", "content": "FINALANS_5521"},
    {"role": "user", "content": "And 12 * 13? USERQ_2"},
    _call(12, 13),
    {"role": "tool", "name": "multiply", "content": "TOOLOUT_4242"},
    {"role": "assistant", "content": "FINALANS_7777"},
]


def _tokenizer(repo):
    try:
        return transformers.AutoTokenizer.from_pretrained(repo)
    except Exception as e:
        pytest.skip(f"cannot load {repo}: {e}")


def _assert_trajectory_masks(trained):
    assert '"a": 77' in trained and '"b": 88' in trained, trained
    assert '"a": 12' in trained and '"b": 13' in trained, trained
    assert "FINALANS_5521" in trained and "FINALANS_7777" in trained, trained
    assert "TOOLOUT" not in trained, trained
    assert "USERQ" not in trained, trained
    assert "You are helpful" not in trained, trained


def _trained_text(tokenizer, input_ids, labels):
    return tokenizer.decode([t for t, label in zip(input_ids, labels) if label != -100])


@pytest.mark.parametrize("repo", ["Qwen/Qwen3-0.6B", "unsloth/Qwen3-0.6B", "unsloth/Llama-3.2-1B-Instruct"])
def test_train_on_responses_only_trains_tool_calls(repo):
    tokenizer = _tokenizer(repo)
    text = tokenizer.apply_chat_template(CONVERSATION, tools = TOOLS, tokenize = False)
    input_ids = tokenizer(text, add_special_tokens = False)["input_ids"]
    labels = train_on_responses_only(None, tokenizer = tokenizer, return_function = True)(
        {"input_ids": [input_ids]}
    )["labels"][0]
    _assert_trajectory_masks(_trained_text(tokenizer, input_ids, labels))


def test_gpt_oss_role_marker_is_not_cut_to_shared_opener():
    # "<|start|>assistant" used to resolve to bare "<|start|>", so every turn counted as a response.
    tokenizer = _tokenizer("unsloth/gpt-oss-20b")
    text = tokenizer.apply_chat_template(CONVERSATION, tools = TOOLS, tokenize = False)
    input_ids = tokenizer(text, add_special_tokens = False)["input_ids"]
    labels = train_on_responses_only(
        None,
        tokenizer = tokenizer,
        return_function = True,
        instruction_part = "<|start|>user<|message|>",
        response_part = "<|start|>assistant",
    )({"input_ids": [input_ids]})["labels"][0]
    trained = _trained_text(tokenizer, input_ids, labels)
    _assert_trajectory_masks(trained)
    assert "<|call|>" in trained  # the model must learn to end a tool call


GPT_OSS_PARTS = dict(
    instruction_part = "<|start|>user<|message|>",
    response_part = "<|start|>assistant<|channel|>final<|message|>",
)


@pytest.mark.parametrize("last_response_only", [False, True])
@pytest.mark.parametrize("end", [3, None])  # ends in a tool call, or in an answer
def test_gpt_oss_notebook_markers_train_what_auto_detection_trains(end, last_response_only):
    tokenizer = _tokenizer("unsloth/gpt-oss-20b")
    text = tokenizer.apply_chat_template(CONVERSATION[:end], tools = TOOLS, tokenize = False)
    input_ids = tokenizer(text, add_special_tokens = False)["input_ids"]

    def labels(**parts):
        return train_on_responses_only(
            None, tokenizer = tokenizer, return_function = True, last_response_only = last_response_only, **parts
        )({"input_ids": [input_ids]})["labels"][0]

    trained = labels(**GPT_OSS_PARTS)
    assert trained == labels()
    if not last_response_only: assert "<|call|>" in _trained_text(tokenizer, input_ids, trained)
    # Any other marker keeps its literal meaning: only the final channel.
    literal = labels(**{**GPT_OSS_PARTS, "instruction_part": "<|start|>user"})
    assert "<|call|>" not in _trained_text(tokenizer, input_ids, literal)


GPT_OSS_ASSISTANT = {**GPT_OSS_PARTS, "response_part": "<|start|>assistant"}


@pytest.mark.parametrize("parts", [GPT_OSS_PARTS, GPT_OSS_ASSISTANT, {}], ids = ["notebook", "assistant", "auto"])
def test_every_gpt_oss_answer_is_trained_to_stop(parts):
    tokenizer = _tokenizer("unsloth/gpt-oss-20b")
    mask = train_on_responses_only(None, tokenizer = tokenizer, return_function = True, **parts)
    text = tokenizer.apply_chat_template(CONVERSATION, tools = TOOLS, tokenize = False)
    input_ids = tokenizer(text, add_special_tokens = False)["input_ids"]
    labels = mask({"input_ids": [input_ids]})["labels"][0]
    # The first answer is history, so it is read as <|end|>, which stops nothing, and trained as <|return|>, which stops.
    assert "FINALANS_5521<|end|>" in text and "FINALANS_7777<|return|>" in text
    end, stop = tokenizer.convert_tokens_to_ids(["<|end|>", "<|return|>"])
    assert [(token, label) for token, label in zip(input_ids, labels) if label not in (-100, token)] == [(end, stop)]
    trained = tokenizer.decode([label for label in labels if label != -100])
    assert "FINALANS_5521<|return|>" in trained and "FINALANS_7777<|return|>" in trained


def test_gpt_oss_only_stops_after_the_last_message_of_a_turn():
    tokenizer = _tokenizer("unsloth/gpt-oss-20b")
    mask = train_on_responses_only(None, tokenizer = tokenizer, return_function = True, **GPT_OSS_ASSISTANT)
    turn = (
        "<|channel|>analysis<|message|>THOUGHT<|end|>", "<|channel|>final<|message|>PART<|end|>",
        "<|channel|>final <|constrain|>json<|message|>{}<|end|>",
    )
    question = "<|start|>user<|message|>Q<|end|>"
    text = question + "".join("<|start|>assistant" + message for message in turn)
    want = "".join(turn[:2]) + turn[2].replace("<|end|>", "<|return|>")

    def trained(text, **own):
        labels = mask({"input_ids": [tokenizer(text, add_special_tokens = False)["input_ids"]], **own})["labels"][0]
        return tokenizer.decode([label for label in labels if label != -100])

    assert trained(text) == trained(text + question) == want
    # Reasoning without an answer is not one, and a target the dataset masks stays masked.
    assert trained(question + "<|start|>assistant" + turn[0] + question) == turn[0]
    masked = tokenizer(text, return_tensors = "np", add_special_tokens = False)["input_ids"]
    masked[0, -1] = -100
    assert trained(text, labels = masked) == want.removesuffix("<|return|>")


def test_gpt_oss_stops_survive_packing_and_pickling():
    import pickle

    tokenizer = _tokenizer("unsloth/gpt-oss-20b")
    make = lambda **own: train_on_responses_only(None, tokenizer = tokenizer, return_function = True, **own, **GPT_OSS_PARTS)
    ids = tokenizer(tokenizer.apply_chat_template(CONVERSATION, tools = TOOLS, tokenize = False), add_special_tokens = False)["input_ids"]
    alone = make()({"input_ids": [ids]})["labels"][0]
    assert alone.count(tokenizer.convert_tokens_to_ids("<|return|>")) == 2
    packed = {"input_ids": [ids + ids]}
    for batch in (packed, {**packed, "seq_lengths": [[len(ids)] * 2]}):
        assert pickle.loads(pickle.dumps(make()))(batch)["labels"][0] == alone + alone
    last = make(last_response_only = True)({"input_ids": [ids]})["labels"][0]
    assert tokenizer.decode([label for label in last if label != -100]) == "FINALANS_7777<|return|>"


def _prepare(tokenizer, chat_template = None, fallback = False, assistant_only_loss = True, text = None, max_length = 4096, return_dataset = False):
    rows = [{"messages": CONVERSATION, "tools": TOOLS}] * 2
    if text is not None:
        rows = [dict(row, text = text) for row in rows]
    trainer = SimpleNamespace(
        chat_template = chat_template,
        _unsloth_assistant_mask_fallback = fallback,
        data_collator = None,
    )
    args = SimpleNamespace(
        max_length = max_length,
        dataset_text_field = "text",
        dataset_num_proc = None,
        assistant_only_loss = assistant_only_loss,
        completion_only_loss = None,
        packing = False,
    )
    dataset = sft_prepare_dataset(
        trainer, datasets.Dataset.from_list(rows), tokenizer, args, False, None, "train"
    )
    if return_dataset:
        return dataset
    row = dataset[0]
    if "labels" in row:
        labels = row["labels"]
    elif "assistant_masks" in row:
        labels = [t if m else -100 for t, m in zip(row["input_ids"], row["assistant_masks"])]
    else:
        labels = list(row["input_ids"])
    return row["input_ids"], labels


def test_messages_dataset_assistant_only_loss_with_trl_training_template():
    chat_template_utils = pytest.importorskip("trl.chat_template_utils")
    if not hasattr(chat_template_utils, "get_training_chat_template"):
        pytest.skip("TRL without get_training_chat_template")
    tokenizer = _tokenizer("Qwen/Qwen3-0.6B")
    training_template = chat_template_utils.get_training_chat_template(tokenizer)
    input_ids, labels = _prepare(tokenizer, chat_template = training_template)
    _assert_trajectory_masks(_trained_text(tokenizer, input_ids, labels))


@pytest.mark.parametrize(
    "repo", ["unsloth/Qwen3-0.6B", "unsloth/Llama-3.2-1B-Instruct", "unsloth/gpt-oss-20b"]
)
def test_messages_dataset_assistant_only_loss_marker_fallback(repo):
    tokenizer = _tokenizer(repo)
    input_ids, labels = _prepare(tokenizer, fallback = True)
    _assert_trajectory_masks(_trained_text(tokenizer, input_ids, labels))


def test_messages_dataset_without_assistant_only_loss_trains_everything():
    tokenizer = _tokenizer("unsloth/Qwen3-0.6B")
    input_ids, labels = _prepare(tokenizer, assistant_only_loss = False)
    expected = tokenizer.apply_chat_template(CONVERSATION, tools = TOOLS, tokenize = True, return_dict = True)["input_ids"]
    assert input_ids == list(expected)
    assert all(label != -100 for label in labels)


@pytest.mark.parametrize("repo", ["unsloth/Qwen3-0.6B", "unsloth/Llama-3.2-1B-Instruct"])
def test_messages_dataset_assistant_only_loss_without_generation_markers(repo):
    # TRL < 1.7 sets no training template: no {% generation %} must still mask by markers.
    tokenizer = _tokenizer(repo)
    input_ids, labels = _prepare(tokenizer, chat_template = None, fallback = False)
    _assert_trajectory_masks(_trained_text(tokenizer, input_ids, labels))


def test_assistant_only_loss_reads_messages_beside_a_text_column():
    tokenizer = _tokenizer("unsloth/Qwen3-0.6B")
    text = tokenizer.apply_chat_template(CONVERSATION, tools = TOOLS, tokenize = False)
    input_ids, labels = _prepare(tokenizer, fallback = True, text = text)
    _assert_trajectory_masks(_trained_text(tokenizer, input_ids, labels))
    input_ids, labels = _prepare(tokenizer, assistant_only_loss = False, text = "plain text row")
    # Without assistant_only_loss text wins; plain-text rows end in one EOS, as in TRL (#2558).
    assert input_ids[-1] == tokenizer.eos_token_id and input_ids.count(tokenizer.eos_token_id) == 1
    assert tokenizer.decode(input_ids[:-1]).endswith("plain text row")


def test_rows_truncated_before_any_assistant_token_are_dropped(monkeypatch):
    tokenizer = _tokenizer("unsloth/Qwen3-0.6B")
    long_system = {"role": "system", "content": "Be careful. " * 400}
    rows = [
        {"messages": [long_system] + CONVERSATION[1:], "tools": TOOLS},
        {"messages": CONVERSATION, "tools": TOOLS},
    ]
    monkeypatch.setattr(datasets.Dataset, "from_list", classmethod(lambda cls, _: _ORIGINAL_FROM_LIST(rows)))
    dataset = _prepare(tokenizer, fallback = True, max_length = 1024, return_dataset = True)
    assert len(dataset) == 1
    row = dataset[0]
    assert any(row["assistant_masks"]) if "assistant_masks" in row else any(l != -100 for l in row["labels"])


_ORIGINAL_FROM_LIST = datasets.Dataset.from_list


@pytest.mark.parametrize("fallback", [True, False])
def test_assistant_only_loss_refuses_a_formatting_func(fallback):
    tokenizer = _tokenizer("unsloth/Qwen3-0.6B")
    trainer = SimpleNamespace(chat_template = None, _unsloth_assistant_mask_fallback = fallback, data_collator = None)
    args = SimpleNamespace(
        max_length = 4096, dataset_text_field = "text", dataset_num_proc = None,
        assistant_only_loss = True, completion_only_loss = None, packing = False,
    )
    rows = datasets.Dataset.from_list([{"messages": CONVERSATION, "tools": TOOLS}] * 2)
    formatting = lambda row: tokenizer.apply_chat_template(row["messages"], tokenize = False)
    with pytest.raises(ValueError, match = "assistant_only_loss"):
        sft_prepare_dataset(trainer, rows, tokenizer, args, False, formatting, "train")


def test_named_template_set_does_not_break_marker_detection():
    tokenizer = _tokenizer("unsloth/Llama-3.2-1B-Instruct")
    tokenizer.chat_template = {"default": tokenizer.chat_template, "tool_use": tokenizer.chat_template}
    input_ids, labels = _prepare(tokenizer, chat_template = None, fallback = False)
    _assert_trajectory_masks(_trained_text(tokenizer, input_ids, labels))


def _prepare_args(**overrides):
    args = dict(
        max_length = 4096, dataset_text_field = "text", dataset_num_proc = None,
        assistant_only_loss = True, completion_only_loss = None, packing = False,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def test_messages_truncation_honours_keep_end_and_no_limit():
    tokenizer = _tokenizer("unsloth/Qwen3-0.6B")
    rows = datasets.Dataset.from_list([{"messages": CONVERSATION, "tools": TOOLS}] * 2)
    full = tokenizer.apply_chat_template(CONVERSATION, tools = TOOLS, tokenize = True, return_dict = True)["input_ids"]
    trainer = lambda: SimpleNamespace(chat_template = None, _unsloth_assistant_mask_fallback = True, data_collator = None)
    tail = sft_prepare_dataset(
        trainer(), rows, tokenizer, _prepare_args(max_length = 64, truncation_mode = "keep_end"), False, None, "train"
    )[0]["input_ids"]
    assert list(tail) == list(full)[-64:]
    whole = sft_prepare_dataset(trainer(), rows, tokenizer, _prepare_args(max_length = None), False, None, "train")
    assert list(whole[0]["input_ids"]) == list(full)


@pytest.mark.parametrize(
    "repo", ["trl-internal-testing/tiny-Gemma3ForConditionalGeneration", "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"]
)
def test_text_only_messages_dataset_with_a_processor(repo):
    # Gemma 3 / Qwen-VL load with a processor, even for text-only data.
    try:
        processor = transformers.AutoProcessor.from_pretrained(repo)
    except Exception as e:
        pytest.skip(f"cannot load {repo}: {e}")
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is 2 plus 2?"},
        {"role": "assistant", "content": "FINALANS_5521"},
    ]
    trainer = SimpleNamespace(chat_template = None, data_collator = None)
    args = SimpleNamespace(
        max_length = 512, dataset_text_field = "text", dataset_num_proc = None,
        assistant_only_loss = False, completion_only_loss = None, packing = False,
    )
    dataset = sft_prepare_dataset(
        trainer, datasets.Dataset.from_list([{"messages": messages}] * 2), processor, args, False, None, "train"
    )
    parts = [{**m, "content": [{"type": "text", "text": m["content"]}]} for m in messages]
    expected = processor.apply_chat_template(parts, tokenize = True, return_dict = True)["input_ids"]
    if expected and isinstance(expected[0], list):
        expected = expected[0]
    assert dataset[0]["input_ids"] == list(expected)
    assert "FINALANS_5521" in processor.tokenizer.decode(dataset[0]["input_ids"])
    assert trainer.data_collator is None  # TRL's collator stays in place
