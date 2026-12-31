# SPDX-License-Identifier: AGPL-3.0-only

from types import SimpleNamespace

import pytest

from unsloth_zoo.dataset_utils import train_on_responses_only

THINK = (
    "{%- set ns = namespace(last = 0) %}"
    "{%- for m in messages %}{%- if m.role == 'user' and '<tool_response>' not in m.content %}{%- set ns.last = loop.index0 %}{%- endif %}{%- endfor %}"
    "{%- for m in messages %}"
    "{%- if m.role != 'assistant' %}{{ '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}"
    "{%- else %}{%- set text, why = m.content, m.reasoning_content or '' %}"
    "{%- if '</think>' in text %}"
    "{%- set why = text.split('</think>')[0].split('<think>')[-1].strip() %}{%- set text = text.split('</think>')[-1].lstrip() %}{%- endif %}"
    "{{ '<|im_start|>assistant\n' }}"
    "{%- if why and loop.index0 > ns.last %}{{ '<think>\n' + why + '\n</think>\n\n' }}{%- else %}EMPTY{%- endif %}"
    "{{ text + '<|im_end|>\n' }}{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{%- endif %}"
)
QWEN3 = THINK.replace("EMPTY", "")
GLM = THINK.replace("EMPTY", "{{ '<think></think>\n' }}")
GEMMA4 = QWEN3.replace("<think>", "<|channel>thought").replace("\n</think>\n\n", "\n<channel|>")
KEEPS = QWEN3.replace("loop.index0 > ns.last", "true")
PREFILLS = QWEN3.replace("prompt %}{{ '<|im_start|>assistant\n", "prompt %}{{ '<|im_start|>assistant\n<think>\n")
PREFILLS_EMPTY = GLM.replace("prompt %}{{ '<|im_start|>assistant\n", "prompt %}{{ '<|im_start|>assistant\n<think></think>\n")


def _tokenizer(template):
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(BPE({c: i for i, c in enumerate(pre_tokenizers.ByteLevel.alphabet())}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|channel>", "<channel|>"]
    return PreTrainedTokenizerFast(tokenizer_object = backend, additional_special_tokens = specials,
        eos_token = "<|im_end|>", chat_template = template)


def _user(text): return {"role": "user", "content": text}
def _answer(text, why = None, inline = False):
    if inline: return {"role": "assistant", "content": f"<think>{why}</think>{text}"}
    return {"role": "assistant", "content": text, **({"reasoning_content": why} if why else {})}


def _trained(template, *chats, packing = "bfd"):
    from itertools import groupby

    tokenizer = _tokenizer(template)
    documents = [tokenizer(tokenizer.apply_chat_template(chat, tokenize = False), add_special_tokens = False).input_ids for chat in chats]
    trainer = SimpleNamespace(args = SimpleNamespace(packing = len(chats) > 1, packing_strategy = packing))
    masker = train_on_responses_only(
        trainer, "<|im_start|>user\n", "<|im_start|>assistant\n", tokenizer = tokenizer, return_function = True)
    row = {"input_ids": [sum(documents, [])]}
    if packing == "bfd": row["seq_lengths"] = [[len(x) for x in documents]]
    groups = groupby(zip(row["input_ids"][0], masker(row)["labels"][0]), key = lambda pair: pair[1] != -100)
    return [tokenizer.decode([token for token, _ in group]).replace("<|im_end|>", "") for kept, group in groups if kept]


CHAT = [_user("Q1"), _answer("A1", "why1"), _user("Q2"), _answer("A2", "why2"), _user("Q3"), _answer("A3", "why3")]
INLINE = [_user("Q1"), _answer("A1", "why1", True), _user("Q2"), _answer("A2", "why2", True)]
DIRECT = [_user("Q1"), _answer("A1"), _user("Q2"), _answer("A2")]


@pytest.mark.parametrize("template, last", [
    (QWEN3, "<think>\nwhy3\n</think>\n\nA3"),
    (GLM, "<think>\nwhy3\n</think>\n\nA3"),
    (GEMMA4, "<|channel>thought\nwhy3\n<channel|>A3"),
], ids = ["Qwen3", "GLM", "Gemma 4"])
def test_an_answer_that_lost_its_reasoning_is_not_trained(template, last):
    assert _trained(template, CHAT) == [last]


def test_reasoning_typed_into_the_content():
    assert _trained(QWEN3, INLINE) == ["<think>\nwhy2\n</think>\n\nA2"]


@pytest.mark.parametrize("template, empty", [(QWEN3, ""), (GLM, "<think></think>\n")], ids = ["Qwen3", "GLM"])
def test_a_chat_without_reasoning_trains_every_answer(template, empty):
    assert _trained(template, DIRECT) == [empty + "A1", empty + "A2"]


def test_every_step_after_the_last_question_is_trained():
    tool = {"role": "tool", "content": "R"}
    chat = [_user("Q1"), _answer("C1", "w1"), tool, _answer("A1", "w2"), _user("Q2"), _answer("C2", "w3"), tool, _answer("A2")]
    assert _trained(QWEN3, chat) == ["<think>\nw3\n</think>\n\nC2", "A2"]


@pytest.mark.parametrize("result", [
    {"role": "tool", "content": "R"},
    _user("<tool_response>\nR\n</tool_response>"),
], ids = ["own role", "as a user turn"])
def test_calls_before_a_reasoned_answer_are_trained(result):
    chat = [_user("Q1"), _answer("A1", "w1"), _user("Q2"), _answer("C1"), result, _answer("C2"), result, _answer("A2", "w2")]
    assert _trained(QWEN3, chat) == ["C1", "C2", "<think>\nw2\n</think>\n\nA2"]


def test_packed_chats_are_judged_one_by_one():
    assert _trained(QWEN3, DIRECT, INLINE, DIRECT) == ["A1", "A2", "<think>\nwhy2\n</think>\n\nA2", "A1", "A2"]


def test_packing_that_hides_where_a_chat_starts_trains_every_answer():
    assert _trained(QWEN3, DIRECT, INLINE, packing = "wrapped") == ["A1", "A2", "A1", "<think>\nwhy2\n</think>\n\nA2"]


@pytest.mark.parametrize("streaming, padding_free", [(False, True), (True, True), (False, False)])
def test_a_chat_the_collator_cuts_before_its_first_trained_answer_is_dropped(streaming, padding_free):
    trainer = _trainer(QWEN3, [CHAT, DIRECT])
    chat, direct = trainer.train_dataset["input_ids"][:]
    trainer.args.max_length = 40
    assert max(len(chat) - 40, 0) and chat.index(trainer.processing_class.convert_tokens_to_ids("<think>")) >= 40 < len(direct)
    trainer.data_collator = type("DataCollatorForLanguageModeling", (), {"max_length": 40, "padding_free": padding_free, "__module__": "trl.trainer.sft_trainer"})()
    if streaming: trainer.train_dataset, trainer.eval_dataset = trainer.train_dataset.to_iterable_dataset(), None
    train_on_responses_only(trainer, "<|im_start|>user\n", "<|im_start|>assistant\n")
    trained = [trainer.processing_class.decode([label for label in row["labels"] if label != -100]) for row in trainer.train_dataset]
    assert len(trained) == 2 - padding_free and "A1" in trained[-1] and "A2" in trained[-1]


def test_tokens_left_out_of_the_loss_do_not_hide_the_lost_reasoning():
    row = _train(_trainer(GLM, [CHAT]), mask_out_tokens = ["</think>"])[0]
    assert "A1" not in row and "A2" not in row and "why3" in row and "A3" in row and "</think>" not in row


def test_raw_text_is_one_chat_per_row():
    from datasets import Dataset

    trainer = _trainer(QWEN3, [CHAT], packing = True, eval_packing = False, max_length = 500)
    trainer.train_dataset = trainer.eval_dataset = Dataset.from_dict(
        {"text": [trainer.processing_class.apply_chat_template(CHAT, tokenize = False)]})
    train_on_responses_only(trainer, "<|im_start|>user\n", "<|im_start|>assistant\n")
    for split in (trainer.train_dataset, trainer.eval_dataset):
        trained = trainer.processing_class.decode([label for label in split["labels"][0] if label != -100])
        assert "A1" not in trained and "why3" in trained


def test_an_end_token_that_is_also_the_pad_token_is_no_padding():
    trainer = _trainer(QWEN3, [CHAT, CHAT, CHAT])
    tokenizer = trainer.processing_class
    tokenizer.pad_token = tokenizer.eos_token
    rows = trainer.train_dataset["input_ids"][:]
    answer = tokenizer.convert_tokens_to_ids("<|im_start|>")
    end = [i for i, token in enumerate(rows[0]) if token == answer][2] - 1
    while rows[0][end - 1] != tokenizer.eos_token_id: end -= 1
    trainer.args.max_length = end
    trainer.train_dataset = trainer.eval_dataset = type(trainer.train_dataset).from_dict({"input_ids": [rows[0], rows[1], rows[2][:end]]})
    assert len(_train(trainer)) == 2


@pytest.mark.parametrize("streaming", [False, True])
def test_evaluation_can_be_packed_when_training_is_not(streaming):
    trainer = _trainer(QWEN3, [CHAT], packing = False, eval_packing = True)
    trainer.eval_dataset = trainer.eval_dataset.map(lambda row: {"input_ids": row["input_ids"] * 2})
    if streaming:
        trainer.train_dataset, trainer.eval_dataset = (split.to_iterable_dataset() for split in (trainer.train_dataset, trainer.eval_dataset))
    train_on_responses_only(trainer, "<|im_start|>user\n", "<|im_start|>assistant\n")
    trained, evaluated = (trainer.processing_class.decode([label for label in next(iter(split))["labels"] if label != -100])
        for split in (trainer.train_dataset, trainer.eval_dataset))
    assert "A1" not in trained and evaluated.count("A1") == 2


@pytest.mark.parametrize("template, earlier", [
    (KEEPS, "<think>\nwhy{}\n</think>\n\nA{}"),
    (PREFILLS, "A{}"),
    (PREFILLS_EMPTY, "<think></think>\nA{}"),
], ids = ["keeps the reasoning", "prompt opens it", "prompt turns it off"])
def test_templates_that_leave_no_wrong_lesson_train_every_answer(template, earlier):
    assert _trained(template, CHAT)[:2] == [earlier.replace("{}", str(i)) for i in (1, 2)]


def _trainer(template, chats, **args):
    from datasets import Dataset

    tokenizer = _tokenizer(template)
    texts = [tokenizer.apply_chat_template(chat, tokenize = False) for chat in chats]
    rows = Dataset.from_dict({"input_ids": tokenizer(texts, add_special_tokens = False).input_ids})
    return SimpleNamespace(train_dataset = rows, eval_dataset = rows, processing_class = tokenizer, args = SimpleNamespace(**args))


def _train(trainer, **own):
    train_on_responses_only(trainer, "<|im_start|>user\n", "<|im_start|>assistant\n", **own)
    assert not any(name.startswith("_unsloth") for name in trainer.train_dataset.column_names)
    return [trainer.processing_class.decode([label for label in row if label != -100]) for row in trainer.train_dataset["labels"]]


@pytest.mark.parametrize("num_proc", [1, 2])
def test_one_line_says_how_many_answers_are_left_out(capfd, num_proc):
    trained = _train(_trainer(QWEN3, [CHAT, DIRECT, INLINE]), num_proc = num_proc)
    assert ["A1" in row for row in trained] == [False, True, False]
    lines = [line for line in capfd.readouterr().out.splitlines() if "will not be trained" in line]
    assert len(lines) == 1 and "6 earlier answers in 4 rows" in lines[0] and "UNSLOTH_TRAIN_ALL_ANSWERS=1" in lines[0]


@pytest.mark.parametrize("template, chats", [(QWEN3, [DIRECT]), (KEEPS, [CHAT]), (PREFILLS, [CHAT])])
def test_nothing_is_said_when_nothing_is_left_out(capfd, template, chats):
    assert all("A1" in row for row in _train(_trainer(template, chats)))
    assert "will not be trained" not in capfd.readouterr().out


def test_the_switch_trains_every_answer(monkeypatch, capfd):
    monkeypatch.setenv("UNSLOTH_TRAIN_ALL_ANSWERS", "1")
    assert _trained(QWEN3, CHAT) == ["A1", "A2", "<think>\nwhy3\n</think>\n\nA3"]
    assert "will not be trained" not in capfd.readouterr().out


def test_last_response_only_is_unchanged(capfd):
    assert _train(_trainer(QWEN3, [CHAT]), last_response_only = True) == ["<think>\nwhy3\n</think>\n\nA3<|im_end|>"]
    assert "will not be trained" not in capfd.readouterr().out


def test_a_question_marker_may_start_with_the_end_of_the_answer():
    trainer = _trainer(QWEN3, [CHAT, DIRECT])
    train_on_responses_only(trainer, "<|im_end|>\n<|im_start|>user\n", "<|im_start|>assistant\n")
    trained = [trainer.processing_class.decode([label for label in row if label != -100]) for row in trainer.train_dataset["labels"]]
    assert "A1" not in trained[0] and "A2" not in trained[0] and "why3" in trained[0] and "A1" in trained[1]


def test_a_pickled_masker_still_leaves_them_out():
    import pickle

    tokenizer = _tokenizer(QWEN3)
    masker = train_on_responses_only(None, "<|im_start|>user\n", "<|im_start|>assistant\n", tokenizer = tokenizer, return_function = True)
    copy = pickle.loads(pickle.dumps(masker))
    row = {"input_ids": [tokenizer(tokenizer.apply_chat_template(CHAT, tokenize = False), add_special_tokens = False).input_ids]}
    assert copy.finds_lost_reasoning and copy(row) == masker(row) and list(copy(row)) == ["labels"]
    assert copy.reasoning_opener == masker.reasoning_opener == "<think>"


def test_a_pickled_masker_still_knows_that_rows_are_packed():
    import pickle

    tokenizer = _tokenizer(QWEN3)
    masker = train_on_responses_only(SimpleNamespace(args = SimpleNamespace(packing = True)), "<|im_start|>user\n",
        "<|im_start|>assistant\n", tokenizer = tokenizer, return_function = True)
    row = {"input_ids": [tokenizer("".join(tokenizer.apply_chat_template(chat, tokenize = False) for chat in (DIRECT, CHAT)), add_special_tokens = False).input_ids]}
    copy = pickle.loads(pickle.dumps(masker))
    assert copy(row) == masker(row) == pickle.loads(pickle.dumps(copy))(row)


@pytest.mark.parametrize("side, mask", [("right", True), ("right", False), ("right", None), ("left", True), ("left", False)])
def test_a_padded_chat_is_not_a_cut_one(side, mask):
    trainer = _trainer(QWEN3, [CHAT, DIRECT])
    tokenizer = trainer.processing_class
    tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    rows = trainer.train_dataset["input_ids"][:]
    trainer.args.max_length = max(len(row) for row in rows)
    tokenizer.padding_side = side
    batch = tokenizer.pad({"input_ids": rows}, padding = "max_length", max_length = trainer.args.max_length)
    trainer.train_dataset = trainer.eval_dataset = type(trainer.train_dataset).from_dict(
        {"input_ids": batch["input_ids"], **({} if mask is False else {"attention_mask": batch["attention_mask"] if mask else [[1] * len(batch["input_ids"][0]), None]})})
    trained = _train(trainer)
    assert len(trained) == 2 and "A1" in trained[1] and "A2" in trained[1]


@pytest.mark.parametrize("others, kept", [
    ([CHAT, CHAT], False),
    ([CHAT, CHAT, DIRECT], True),
    ([CHAT, CHAT, DIRECT[:2]], True),
    ([DIRECT, DIRECT], True),
], ids = ["all reason", "one does not", "one plain answer", "none reasons"])
def test_a_chat_cut_before_its_reasoning_is_judged_by_the_whole_split(capfd, others, kept):
    trainer = _trainer(QWEN3, [*others, CHAT])
    rows = trainer.train_dataset["input_ids"][:]
    cut = rows[-1].index(trainer.processing_class.convert_tokens_to_ids("<think>"))
    trainer.args.max_length = cut
    trainer.train_dataset = trainer.train_dataset.map(lambda row, i: {"input_ids": row["input_ids"][:cut] if i == len(others) else row["input_ids"]}, with_indices = True)
    if DIRECT in others or DIRECT[:2] in others: assert max(len(row) for row, chat in zip(rows, others) if chat != CHAT) < cut
    trained = _train(trainer)
    assert len(trained) == len(others) + kept
    assert ("1 row that max_length cuts" in capfd.readouterr().out) != kept


@pytest.mark.parametrize("template, opener", [
    (QWEN3, "<think>"), (GEMMA4, "<|channel>thought"), (KEEPS, None),
], ids = ["Qwen3", "Gemma 4", "keeps it"])
def test_the_masker_tells_what_text_opens_reasoning(template, opener):
    masker = train_on_responses_only(
        None, "<|im_start|>user\n", "<|im_start|>assistant\n", tokenizer = _tokenizer(template), return_function = True)
    assert (masker.finds_lost_reasoning, masker.reasoning_opener) == (opener is not None, opener)
