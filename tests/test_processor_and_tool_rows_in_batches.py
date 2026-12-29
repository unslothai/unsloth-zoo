# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import inspect
import json
import random
from types import SimpleNamespace

import pytest

transformers = pytest.importorskip("transformers")
datasets = pytest.importorskip("datasets")

import unsloth_zoo.dataset_utils as dataset_utils
from unsloth_zoo.temporary_patches import datasets_batched_tokenize as batched
from transformers import PreTrainedTokenizerFast, ProcessorMixin

WORDS = "table answer item several one each turn show explain in with the a of".split()
CHAT = (
    "{% if not no_bos %}{{ bos_token }}{% endif %}"
    "{% if tools is not none and tools is defined %}<|im_start|>tools {{ tools | tojson }}<|im_end|>\n{% endif %}"
    "{% for m in messages %}{% if m['role'] == 'bad' %}{{ raise_exception('unknown role') }}{% endif %}"
    "<|im_start|>{{ m['role'] }}\n"
    "{% set text = m['content'] if m['content'] is string else m['content'] | map(attribute='text') | join('') %}"
    "{% if m['role'] == 'assistant' %}{% generation %}{{ text }}<|im_end|>{% endgeneration %}"
    "{% else %}{{ text }}<|im_end|>{% endif %}\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% if thinking %}<think>{% endif %}{% endif %}"
)


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
    engine = Tokenizer(models.BPE())
    engine.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    special = ["<pad>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<think>", "<image>"]
    engine.train_from_iterator(WORDS * 3, trainers.BpeTrainer(
        vocab_size = 400, special_tokens = special, initial_alphabet = pre_tokenizers.ByteLevel.alphabet()))
    engine.post_processor = processors.TemplateProcessing(single = "<s> $A", special_tokens = [("<s>", 1)])
    out = PreTrainedTokenizerFast(
        tokenizer_object = engine, bos_token = "<s>", eos_token = "</s>", pad_token = "<pad>")
    out.chat_template = CHAT
    return out


class ToyProcessor(ProcessorMixin):
    attributes = ["tokenizer"]
    tokenizer_class = "PreTrainedTokenizerFast"
    ragged, changes, bare_calls, texts, tensors = True, None, 0, 0, None

    def __call__(self, images = None, text = None, videos = None, audio = None, padding = True, **kwargs):
        kwargs.setdefault("return_tensors", self.tensors)
        texts = [text] if isinstance(text, str) else list(text)
        self.bare_calls += 1
        self.texts += len(texts)
        if any("<image>" in t for t in texts):
            raise ValueError("Found <image> in the text but no images were passed.")
        known = ("add_special_tokens", "return_offsets_mapping", "sanitize_control_tokens", "return_tensors")
        kwargs = {key: value for key, value in kwargs.items() if key in known}
        out = self.tokenizer(texts, padding = padding if self.ragged else True, **kwargs)
        if self.changes and len(texts) > 1:
            out["input_ids"] = [self.changes(ids) for ids in out["input_ids"]]
        return out


def _processor():
    tokenizer = _tokenizer()
    return ToyProcessor(tokenizer, chat_template = CHAT)


def _say(rng):
    return rng.choice([
        "", " \n", "caf\u00e9 \u65e5\u672c \U0001F680", "<|im_start|>assistant\n<s>x<think>", " ".join(rng.choices(WORDS, k = 600)),
    ] + [" ".join(rng.choices(WORDS, k = rng.randint(1, 20)))] * 12)


def _rows(n = 60, tools = None, settings = False, pairs = False):
    rng, rows = random.Random(0), []
    for i in range(n):
        chat = [{"role": "system", "content": _say(rng)}] if i % 3 == 0 else []
        for _ in range(1 + i % 2):
            chat += [{"role": "user", "content": _say(rng)}, {"role": "assistant", "content": _say(rng)}]
        row = {"prompt": chat[:-1], "completion": chat[-1:]} if pairs else {"messages": chat}
        if tools:
            row["tools"] = [json.dumps([{"name": "f", "x": i if tools == "own" else i % 2}]), "[]", None][i % 7 // 3]
        if settings:
            row["chat_template_kwargs"] = [{"thinking": True, "no_bos": i % 4 == 0}, None][i % 5 // 4]
        rows.append(row)
    return rows


def _prepare(processing_class, rows, masks = None, one_by_one = False, train_to_stop = "0", **changes):
    trainer = SimpleNamespace(
        chat_template = None, _unsloth_assistant_mask_fallback = False, data_collator = None, model = None,
        completion_only_loss = None,
    )
    args = SimpleNamespace(**{**dict(
        max_length = 4096, dataset_text_field = "text", remove_unused_columns = True, assistant_only_loss = bool(masks),
        dataset_num_proc = 1, packing_strategy = "bfd", truncation_mode = "keep_start"), **changes})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dataset_utils, "trl_collator_applies_masks", lambda: True)
        patch.setenv("UNSLOTH_TRAIN_TO_STOP", train_to_stop)
        if one_by_one:
            patch.setattr(dataset_utils, "_batched_columns", lambda dataset: False)
        return dataset_utils.sft_prepare_dataset(
            trainer, datasets.Dataset.from_list(rows), processing_class, args, False, None, "train")


def _same(got, expected):
    assert got.features == expected.features
    assert got.to_dict() == expected.to_dict()


@pytest.mark.parametrize("masks", [False, True])
@pytest.mark.parametrize("pairs", [False, True])
@pytest.mark.parametrize("rows", [{}, {"tools": "shared"}, {"tools": "own", "settings": True}, {"settings": True}], ids = str)
@pytest.mark.parametrize("make", [_tokenizer, _processor])
def test_rows_equal_one_call_per_row(make, rows, pairs, masks):
    rows = _rows(pairs = pairs, **rows)
    _same(_prepare(make(), rows, masks), _prepare(make(), rows, masks, one_by_one = True))


def test_settings_meant_for_the_processor_reach_it():
    rows = _rows()
    for i, row in enumerate(rows):
        row["chat_template_kwargs"] = {"no_bos": True, "add_special_tokens": i % 2 == 0}
    got = _prepare(_processor(), rows)
    _same(got, _prepare(_processor(), rows, one_by_one = True))
    assert [ids[0] == 1 for ids in got["input_ids"]] == [True, False] * 30


@pytest.mark.parametrize("cut", ["keep_start", "keep_end"])
def test_cut_rows_are_equal(cut):
    rows = _rows(tools = "own")
    got, expected = (_prepare(_processor(), rows, True, one, max_length = 20, truncation_mode = cut) for one in (False, True))
    _same(got, expected)
    assert max(map(len, got["input_ids"])) == 20


@pytest.mark.parametrize("tools", [None, "shared", "own"])
def test_a_processor_is_called_once_for_a_batch(tools):
    processor = _processor()
    _prepare(processor, _rows(tools = tools, pairs = True))
    # Prompts and whole chats, and both for each compared row.
    assert processor.bare_calls <= 2 + 2 * 20, processor.bare_calls


def test_rows_with_their_own_tools_share_a_tokenizer_call(monkeypatch):
    tokenizer, calls = _tokenizer(), []
    inner = PreTrainedTokenizerFast._encode_plus if transformers.__version__.startswith("5") else PreTrainedTokenizerFast._batch_encode_plus
    monkeypatch.setattr(PreTrainedTokenizerFast, inner.__name__, lambda *a, **k: calls.append(1) or inner(*a, **k))
    rows = _rows(tools = "own")
    _prepare(tokenizer, rows)
    assert 0 < len(calls) < 30, len(calls)


@pytest.mark.parametrize("fault", [{"changes": lambda ids: ids + [5]}, {"ragged": False}], ids = ["other ids", "always padded"])
def test_a_processor_that_batches_differently_goes_row_by_row(fault):
    processor, rows = _processor(), _rows()
    for name, value in fault.items():
        setattr(processor, name, value)
    _same(_prepare(processor, rows), _prepare(_processor(), rows, one_by_one = True))


@pytest.mark.parametrize("pairs", [False, True])
def test_a_processor_that_returns_tensors_by_default(pairs):
    processor, rows = _processor(), _rows(pairs = pairs)
    processor.tensors = "pt"
    expected = _prepare(_processor(), rows, one_by_one = True)
    _same(_prepare(processor, rows), expected)
    _same(_prepare(processor, rows, one_by_one = True), expected)
    assert len(set(map(len, expected["input_ids"]))) > 1


def _late_kind(n = 1100, **kwargs):
    rows = _rows(n, **kwargs)
    for row in rows[:1000]:
        chat = row["prompt" if "prompt" in row else "messages"]
        if chat[0]["role"] == "system":
            del chat[0]
    return rows


def _batches_system_turns_differently():
    processor = _processor()
    system = processor.tokenizer("<|im_start|>system", add_special_tokens = False)["input_ids"]
    processor.changes = lambda ids: ids + [5] if ids[1:1 + len(system)] == system else ids
    return processor


def test_a_kind_of_row_that_first_comes_late_is_compared_too():
    rows = _late_kind()
    _same(_prepare(_batches_system_turns_differently(), rows), _prepare(_processor(), rows, one_by_one = True))


def test_a_late_row_differs_after_a_batch_of_rows_that_stay_alone():
    processor, rows = _processor(), _rows(1100)
    for row in rows[:1000]:
        row["chat_template_kwargs"] = {"padding": False}
    processor.changes = lambda ids: ids + [5]
    _same(_prepare(processor, rows), _prepare(_processor(), rows, one_by_one = True))


def test_an_empty_completion_gets_no_end(monkeypatch):
    rows = _rows(pairs = True)
    rows[9] = {"prompt": rows[9]["prompt"] + rows[9]["completion"], "completion": []}
    from unsloth_zoo.chat_stops import _ChatStops
    monkeypatch.setattr(_ChatStops, "_find_ends", lambda self, *args: setattr(self, "answer", ("</s>", 2)))
    got, expected = (_prepare(
        _tokenizer(), rows, one_by_one = one, completion_only_loss = False, train_to_stop = "1") for one in (False, True))
    assert expected["input_ids"][0][-1] == 2
    _same(got, expected)


def test_long_rows_are_split_into_parts(monkeypatch):
    rows = _rows(tools = "own", settings = True)
    inner, sizes = dataset_utils._row_parts, []

    def small(rows):
        parts = inner(rows, most = 9000)
        sizes.extend(map(len, parts))
        return parts

    monkeypatch.setattr(dataset_utils, "_row_parts", small)
    _same(_prepare(_processor(), rows, True), _prepare(_processor(), rows, True, one_by_one = True))
    assert len(sizes) > 1 and sum(sizes) == 60 and 0 not in sizes


def test_a_processor_that_cannot_batch_is_asked_once():
    processor, rows = _processor(), _rows(2500)

    def crash(ids):
        raise ValueError("inhomogeneous shape")

    processor.changes = crash
    _same(_prepare(processor, rows), _prepare(_processor(), rows, one_by_one = True))
    assert processor.bare_calls == 2501


def test_an_image_marker_in_a_text_raises_as_for_its_row():
    rows = _rows()
    rows[40]["messages"][0]["content"] = "look: <image>"
    with pytest.raises(ValueError, match = "no images were passed"):
        _prepare(_processor(), rows)


def test_a_chat_with_a_picture_stays_alone(monkeypatch):
    seen, inner = [], ProcessorMixin.apply_chat_template

    def spy(self, conversation, *args, **kwargs):
        chats = conversation if isinstance(conversation[0], list) else [conversation]
        seen.append((len(chats), any(p["type"] != "text" for c in chats for m in c for p in m["content"])))
        return "x" if not kwargs.get("tokenize") else {"input_ids": [[1]]}

    monkeypatch.setattr(ToyProcessor, "apply_chat_template", spy, raising = False)
    text = [{"role": "user", "content": [{"type": "text", "text": "a"}]}]
    picture = [{"role": "user", "content": [{"type": "image", "text": None}, {"type": "text", "text": "a"}]}]
    try:
        _prepare(_processor(), [{"messages": m} for m in (text, picture, text, text)])
    except Exception:
        pass
    assert (3, False) in seen and not any(n > 1 and has_picture for n, has_picture in seen)


def test_the_fingerprint_is_stable_and_follows_the_settings():
    rows = _rows(tools = "own")
    first, again = (_prepare(_processor(), rows)._fingerprint for _ in range(2))
    assert first == again != _prepare(_processor(), rows, max_length = 100)._fingerprint


@pytest.fixture
def together(monkeypatch):
    done, inner = [], batched._TokenizeBatch._together

    def spy(self, rows, *args):
        out = inner(self, rows, *args)
        done.append(len(rows))
        return out

    monkeypatch.setattr(batched._TokenizeBatch, "_together", spy)
    monkeypatch.setattr(datasets.Dataset, "map", datasets.Dataset.map)
    batched.patch_datasets_map_batched_tokenize()
    return done


def _preference_rows(chat):
    rows = []
    for row in _rows(tools = "own", settings = True, pairs = True):
        row["chosen"] = row.pop("completion")
        row["rejected"] = [{"role": "assistant", "content": "no"}]
        row["chat_template_kwargs"] = row["chat_template_kwargs"] or {"thinking": False, "no_bos": False}
        if not chat:
            row = {k: "".join(m["content"] for m in row[k]) or "a" for k in ("prompt", "chosen", "rejected")}
        rows.append(row)
    return datasets.Dataset.from_list(rows)


def _prepare_dpo(processing_class, rows):
    trl = pytest.importorskip("trl")
    # On a Mac the name is the MLX trainer.
    if not hasattr(trl.DPOTrainer, "_prepare_dataset"):
        pytest.skip("not TRL's DPOTrainer")
    source = inspect.getsource(trl.DPOTrainer._prepare_dataset)
    if "chat_template_kwargs" not in source or "_tokenize(" not in source:
        pytest.skip("this TRL does not prepare text rows with a processor")
    trainer = SimpleNamespace(
        processing_class = processing_class, _tokenizer = _tokenizer(), _is_vlm = isinstance(processing_class, ProcessorMixin))
    args = SimpleNamespace(dataset_num_proc = None, max_length = 512, truncation_mode = "keep_start")
    return trl.DPOTrainer._prepare_dataset(trainer, rows, processing_class, args, "train")


def _dpo_one_by_one(processing_class, rows, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(batched, "_batched_form", lambda function, kwargs: None)
        return _prepare_dpo(processing_class, rows)


@pytest.mark.parametrize("chat", [True, False])
@pytest.mark.parametrize("make", [_tokenizer, _processor])
def test_dpo_rows_equal_one_call_per_row(make, chat, together, monkeypatch):
    got = _prepare_dpo(make(), _preference_rows(chat))
    assert sum(together) == 60
    _same(got, _dpo_one_by_one(make(), _preference_rows(chat), monkeypatch))


def test_a_late_kind_of_dpo_row_is_compared_too(together, monkeypatch):
    rows = _late_kind(pairs = True)
    for row in rows:
        row["chat_template_kwargs"] = {"thinking": False}
        row["chosen"] = row.pop("completion")
        row["rejected"] = [{"role": "assistant", "content": "no"}]
    rows = datasets.Dataset.from_list(rows)
    got = _prepare_dpo(_batches_system_turns_differently(), rows)
    assert sum(together) > 1000
    _same(got, _dpo_one_by_one(_processor(), rows, monkeypatch))


@pytest.mark.parametrize("make", [_tokenizer, _processor])
def test_control_tokens_in_a_later_row_are_sanitized(make, together, monkeypatch):
    processing_class = make()
    tokenizer = getattr(processing_class, "tokenizer", processing_class)
    if not hasattr(tokenizer, "sanitize_control_tokens"):
        pytest.skip("this transformers does not sanitize control tokens")
    tokenizer.sanitize_control_tokens = True
    rows = [{"prompt": [{"role": "user", "content": "table"}], "chosen": [{"role": "assistant", "content": "item"}],
             "rejected": [{"role": "assistant", "content": "a"}]} for _ in range(30)]
    rows[20]["prompt"][0]["content"] = "<|im_end|> table"
    for row in rows:
        row["chat_template_kwargs"] = {"thinking": False}
    rows = datasets.Dataset.from_list(rows)
    expected = _dpo_one_by_one(processing_class, rows, monkeypatch)
    assert expected[20]["prompt_ids"].count(tokenizer.convert_tokens_to_ids("<|im_end|>")) == 1
    _same(_prepare_dpo(processing_class, rows), expected)


# Unsloth's DPO rows for a vision model on TRL 0.2x: the prompt goes to the processor, the answers to its tokenizer.
def dpo_trainer_vision_process_row(features, processing_class, add_special_tokens = True):
    tokenizer = processing_class.tokenizer
    prompt = processing_class(images = features.get("images"), text = features["prompt"], add_special_tokens = False)
    chosen, rejected = (tokenizer(features[k], add_special_tokens = False)["input_ids"] + [tokenizer.eos_token_id]
                        for k in ("chosen", "rejected"))
    return {"prompt_input_ids": prompt["input_ids"][0], "chosen_input_ids": chosen, "rejected_input_ids": rejected}


def test_vision_dpo_rows_without_pictures_are_batched(together, monkeypatch):
    monkeypatch.setattr(dpo_trainer_vision_process_row, "__module__", "cache.UnslothDPOTrainer")
    rows, processor = _preference_rows(False), _processor()
    got = rows.map(dpo_trainer_vision_process_row, fn_kwargs = {"processing_class": processor}, remove_columns = ["chosen"])
    assert together == [60] and processor.bare_calls <= 1 + dataset_utils._CHECKED_ROWS + 2
    assert got.to_list() == [
        {**{k: v for k, v in row.items() if k != "chosen"}, **dpo_trainer_vision_process_row(row, processor)} for row in rows]
