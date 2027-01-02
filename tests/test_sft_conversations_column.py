# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""SFT on a ShareGPT `conversations` column trains the same tokens as the same chats in `messages`."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import unsloth_zoo.dataset_utils as dataset_utils
from unsloth_zoo.dataset_utils import sft_prepare_dataset, train_on_responses_only

transformers = pytest.importorskip("transformers")
datasets = pytest.importorskip("datasets")

NAME = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TEXTS = [(f"What is {i} plus {i}?", f"It is {2 * i}.") for i in range(12)]


@pytest.fixture(scope = "module")
def tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained(NAME)
    except Exception as e:
        pytest.skip(reason = f"offline runner, tokenizer download failed: {e}")


@pytest.fixture(autouse = True)
def _keep_mask_columns(monkeypatch):
    monkeypatch.setattr(dataset_utils, "trl_collator_applies_masks", lambda: True)


def _rows(column = "messages", role = "role", content = "content", user = "user", assistant = "assistant", **extra):
    return [
        {column: [{role: user, content: q}, {role: assistant, content: a}], **{k: v(i) for k, v in extra.items()}}
        for i, (q, a) in enumerate(TEXTS)
    ]


def _prepare(processing_class, rows, formatting_func = None, packing = False, **options):
    dataset = rows if isinstance(rows, (datasets.Dataset, datasets.IterableDataset)) else datasets.Dataset.from_list(rows)
    trainer = SimpleNamespace(
        chat_template = None, _unsloth_assistant_mask_fallback = True, data_collator = None,
        model = None, completion_only_loss = None,
    )
    args = SimpleNamespace(**{**dict(
        max_length = 4096, dataset_text_field = "text", remove_unused_columns = True, assistant_only_loss = False,
        dataset_num_proc = None, packing_strategy = "bfd", truncation_mode = "keep_start",
    ), **options})
    return sft_prepare_dataset(trainer, dataset, processing_class, args, packing, formatting_func, "train")


def _ids(*args, **kwargs):
    return [list(row["input_ids"]) for row in _prepare(*args, **kwargs)]


SHAPES = [
    ("from", "value", "user", "assistant"), ("from", "value", "human", "gpt"), ("from", "value", "Human", "GPT"),
    ("role", "content", "user", "assistant"), ("role", "content", "human", "gpt"), ("role", "value", "input", "output"),
]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("shape", SHAPES, ids = "-".join)
def test_conversations_train_as_messages(tokenizer, shape, stream):
    expected = _ids(tokenizer, _rows())
    assert "What is 3 plus 3?<|im_end|>\n<|im_start|>assistant\nIt is 6.<|im_end|>" in tokenizer.decode(expected[3])
    data = datasets.Dataset.from_list(_rows("conversations", *shape, id = str, weight = float))
    assert _ids(tokenizer, data.to_iterable_dataset() if stream else data) == expected


@pytest.mark.parametrize("shape", SHAPES[1:4], ids = "-".join)
def test_a_system_column_becomes_the_system_turn(tokenizer, shape):
    system = lambda i: f"Rule {i}." if i % 2 else None
    messages = _rows()
    for i, row in enumerate(messages):
        if system(i): row["messages"].insert(0, {"role": "system", "content": system(i)})
    rows = _rows("conversations", *shape, system = system)
    expected = _ids(tokenizer, messages)
    if rows[0]["system"] is None: rows[0]["system"] = ""
    assert _ids(tokenizer, rows) == expected


@pytest.mark.parametrize("stream", [False, True])
def test_names_and_system_text_that_come_late(tokenizer, stream):
    late = lambda rows: datasets.Dataset.from_list(rows).to_iterable_dataset() if stream else rows
    for keys in (("from", "value"), ("role", "content")):
        rows = _rows("conversations", *keys)
        rows[-1] = _rows("conversations", *keys, "human", "gpt")[-1]
        assert _ids(tokenizer, late(rows)) == _ids(tokenizer, _rows())
    rows, messages = _rows("conversations", system = lambda i: "Be brief." if i == 11 else None), _rows()
    messages[-1]["messages"].insert(0, {"role": "system", "content": "Be brief."})
    assert _ids(tokenizer, late(rows)) == _ids(tokenizer, messages)


@pytest.mark.parametrize("shape", SHAPES[1:5], ids = "-".join)
def test_assistant_only_loss_and_responses_only(tokenizer, shape):
    rows = _rows("conversations", *shape)
    expected = _prepare(tokenizer, _rows(), assistant_only_loss = True)
    out = _prepare(tokenizer, rows, assistant_only_loss = True)
    assert out["input_ids"] == expected["input_ids"] and out["assistant_masks"] == expected["assistant_masks"]
    mask = train_on_responses_only(
        None, tokenizer = tokenizer, return_function = True,
        instruction_part = "<|im_start|>user\n", response_part = "<|im_start|>assistant\n",
    )
    labels = mask({"input_ids": _ids(tokenizer, rows)})["labels"]
    assert tokenizer.decode([t for t in labels[3] if t != -100]).startswith("It is 6.<|im_end|>")


def test_a_processor_reads_them_too(tokenizer):
    class Processor:
        chat_template = tokenizer.chat_template
        image_processor = object()

        def __init__(self): self.tokenizer = tokenizer

        def apply_chat_template(self, messages, **kwargs):
            # Processor templates index content parts.
            one = lambda chat: [{**m, "content": "".join(p["text"] for p in m["content"])} for m in chat]
            return tokenizer.apply_chat_template([one(c) for c in messages] if isinstance(messages[0], list) else one(messages), **kwargs)

    expected = _ids(tokenizer, _rows())
    assert _ids(Processor(), _rows("conversations", *SHAPES[1])) == expected
    parts = _rows("conversations")
    for row in parts:
        for turn in row["conversations"]: turn["content"] = [{"type": "text", "text": turn["content"]}]
    assert _ids(Processor(), parts) == expected


def test_tool_turns_are_linked(tokenizer):
    call = {"name": "add", "arguments": {"a": 1, "b": 2}}
    tools = json.dumps([{"type": "function", "function": {"name": "add", "description": "Adds.", "parameters": {"type": "object", "properties": {}}}}])
    rows = [{"conversations": [
        {"from": "human", "value": "1 + 2?"}, {"from": "function_call", "value": json.dumps(call)},
        {"from": "observation", "value": "3"}, {"from": "gpt", "value": "Three."},
    ], "tools": tools}]
    text = tokenizer.decode(_ids(tokenizer, rows)[0])
    assert '<tool_call>\n{"name": "add", "arguments": ' in text and "<tool_response>\n3\n</tool_response>" in text
    assert "Adds." in text and "Three.<|im_end|>" in text


def test_rows_that_are_not_understood_stop(tokenizer):
    with pytest.raises(TypeError, match = "narrator"):
        _prepare(tokenizer, _rows("conversations", "from", "value", "narrator", "gpt"))
    late = _rows("conversations", "from", "value", "human", "gpt")
    late[-1]["conversations"][0]["from"] = "narrator"
    with pytest.raises(TypeError, match = "narrator"):
        _prepare(tokenizer, late)
    for first in ({"value": None}, {"from": None}):
        rows = _rows("conversations", *SHAPES[1])
        rows[0]["conversations"][0].update(first)
        with pytest.raises(RuntimeError, match = "non text"):
            _prepare(tokenizer, rows)
    # LLaVA rows need a vision collator: their <image> is no text to learn.
    for rows in (_rows("conversations", *SHAPES[1], image = lambda i: "a.png"), [{"conversations": ["a", "b"]}], [{"conversations": []}]):
        with pytest.raises(RuntimeError, match = "formatting_func"):
            _prepare(tokenizer, rows)


def test_the_helpers_keep_the_cache_key_of_standardized_data():
    for name in ("_normalize_role_alias", "_link_tool_turns", "_tool_calls_from_text"):
        assert getattr(dataset_utils, name).__module__ == dataset_utils.__name__


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("column", ["messages", "conversations"])
def test_a_named_chat_column_trains_as_chats(tokenizer, column, stream):
    def check(rows, expected, *args, **options):
        data = datasets.Dataset.from_list(rows)
        out = _prepare(tokenizer, data.to_iterable_dataset() if stream else data, *args, dataset_text_field = column, **options)
        assert list(out) == list(expected)

    expected = _prepare(tokenizer, _rows())
    shapes = SHAPES if column == "conversations" else [SHAPES[0], SHAPES[3]]
    for shape in shapes:
        rows = _rows(column, *shape)
        check(rows, expected)
        check(rows, _prepare(tokenizer, _rows(), assistant_only_loss = True), assistant_only_loss = True)
        check([dict(row, text = "plain") for row in rows], expected)
        other = "messages" if column == "conversations" else "conversations"
        check([dict(row, **{other: _rows()[0]["messages"][::-1]}) for row in rows], expected)
        if column == "conversations":
            check([dict(row, prompt = None, completion = None, messages = None) for row in rows], expected)
        check([dict(row, prompt = None, completion = None) for row in rows], expected)
        check([dict(row, prompt = None, completion = None, text = "plain") for row in rows], expected)
        said = [f"From {q}" for q, _ in TEXTS]
        says = lambda batch: [f"From {turns[0][shape[1]]}" for turns in batch[column]]
        check(rows, _prepare(tokenizer, [{"text": text} for text in said]), says)
    pair = {"prompt": "One plus", "completion": " one"}
    check([dict(row, **pair) for row in rows], _prepare(tokenizer, [pair] * len(rows)))
    done = _prepare(tokenizer, [dict(row, input_ids = [1, 2]) for row in rows], dataset_text_field = column)
    assert done["input_ids"][:] == [[1, 2]] * len(rows)
    text = [tokenizer.apply_chat_template(row["messages"], tokenize = False) for row in _rows()]
    check([{column: t} for t in text], _prepare(tokenizer, [{"text": t} for t in text]))


@pytest.mark.parametrize("column", ["messages", "conversations"])
def test_an_empty_pair_in_the_users_own_rows(tokenizer, column):
    rows = [dict(row, prompt = None, completion = None) for row in _rows(column)]
    out = _prepare(tokenizer, datasets.IterableDataset.from_generator(lambda: iter(rows)), dataset_text_field = column)
    assert list(out) == list(_prepare(tokenizer, _rows())) and "prompt" in rows[0]


def test_pairs_of_text_beside_chats_stay_text(tokenizer, monkeypatch):
    trl = pytest.importorskip("trl")
    # TRL looks at one of the columns it knows, in the order of a set.
    monkeypatch.setattr(trl, "is_conversational", lambda row: isinstance(row.get("messages", row["prompt"]), list))
    pair = {"prompt": "One plus", "completion": " one"}
    assert _ids(tokenizer, [dict(row, **pair) for row in _rows()]) == _ids(tokenizer, [pair] * len(TEXTS))


def test_other_columns_keep_their_place(tokenizer, monkeypatch):
    def never(*args, **kwargs): raise AssertionError("conversations must not be read")
    monkeypatch.setattr(dataset_utils, "_conversations_as_messages", never)
    rows = _rows("conversations", *SHAPES[1], text = lambda i: f"plain {i}")
    plain = _ids(tokenizer, [{"text": row["text"]} for row in rows])
    assert _ids(tokenizer, rows) == plain
    bare = [{"conversations": row["conversations"]} for row in rows]
    assert _ids(tokenizer, bare, lambda b: [f"plain {i}" for i in range(len(b["conversations"]))]) == plain
    both = [dict(row, **messages) for row, messages in zip(bare, _rows())]
    assert _ids(tokenizer, both) == _ids(tokenizer, _rows())


_CPU = r"""
import json, sys
from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
install_cpu_training_defaults()
import datasets, transformers, trl

name, rows = sys.argv[1], json.load(sys.stdin)
tokenizer = transformers.AutoTokenizer.from_pretrained(name)
def ids(data, stream = False, formatting_func = None, **options):
    data = datasets.Dataset.from_list(data)
    model = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
        vocab_size = len(tokenizer), hidden_size = 8, intermediate_size = 16, num_hidden_layers = 1,
        num_attention_heads = 2, num_key_value_heads = 1))
    args = trl.SFTConfig(output_dir = sys.argv[2], use_cpu = True, bf16 = False, report_to = [], max_steps = 1, max_length = 256,
                         per_device_train_batch_size = 2, **options)
    trainer = trl.SFTTrainer(model = model, args = args, train_dataset = data.to_iterable_dataset() if stream else data,
                             eval_dataset = data, processing_class = tokenizer, formatting_func = formatting_func)
    return [[list(r["input_ids"]) for r in d] for d in (trainer.train_dataset, trainer.eval_dataset)]
out = {k: ids(v) for k, v in rows.items()}
out["stream"], out["packed"] = ids(rows["from-human"], stream = True), ids(rows["from-human"], packing = True)
out["packed messages"] = ids(rows["messages"], packing = True)
formatted = lambda row: "From " + row["conversations"][0]["value"]
human, both = rows["from-human"], [dict(row, **chat) for row, chat in zip(rows["from-human"], rows["messages"])]
out["formatted"] = [ids(human, formatting_func = formatted), ids(human, True, formatted), ids(both, formatting_func = formatted),
                    ids(human, formatting_func = formatted, dataset_text_field = "body")]
out["beside messages"], out["beside a prompt"] = ids(both), ids([dict(row, prompt = "hint") for row in human])
pairs = [{"prompt": "One plus", "completion": " one"}] * 4
out["pairs"], out["beside pairs"] = ids(pairs), ids([dict(row, **pair) for row, pair in zip(human, pairs)])
named = dict(dataset_text_field = "conversations")
for name in ("from-user", "from-human", "role-user", "role-human"): out["named " + name] = ids(rows[name], **named)
out["named, streamed"], out["named beside text"] = ids(human, stream = True, **named), ids([dict(row, text = "plain") for row in human], **named)
out["named beside messages"] = ids([dict(row, messages = row["conversations"][:1]) for row in rows["role-user"]], **named)
chats = dict(dataset_text_field = "messages")
out["named messages"] = ids(rows["messages"], **chats)
for name in ("from-user", "from-human", "role-user"):
    beside = [dict(row, conversations = other["conversations"][:1]) for row, other in zip(rows["messages"], rows[name])]
    out["named messages beside " + name] = ids(beside, **chats)
out["named messages beside both, streamed"] = ids([dict(row, text = "plain") for row in beside], stream = True, **chats)
out["formatted"] += [ids(human, formatting_func = formatted, **named),
                     ids(rows["role-user"], formatting_func = lambda row: "From " + row["conversations"][0]["content"], **named),
                     ids([{"messages": row["conversations"]} for row in human], **chats,
                         formatting_func = lambda row: "From " + row["messages"][0]["value"])]
out["late names"] = ids(rows["from-user"][:-1] + human[-1:], stream = True)
out["refused"] = []
for name in ("from", "value"):
    bad = json.loads(json.dumps(human))
    bad[0]["conversations"][0][name] = None
    try: ids(bad)
    except Exception as e: out["refused"].append(str(e))
print("RESULT" + json.dumps(out))
"""


def test_the_cpu_trainer_trains_every_turn(tokenizer, tmp_path):
    rows = {"messages": _rows(), "text": [{"text": "plain text"}] * 4}
    rows.update({f"{shape[0]}-{shape[2]}": _rows("conversations", *shape) for shape in SHAPES[:5]})
    rows["beside text"] = [dict(row, text = "plain text") for row in _rows("conversations", *SHAPES[1])][:4]
    path = str(Path(dataset_utils.__file__).parents[1])
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": os.pathsep.join([path, os.environ.get("PYTHONPATH", "")])}
    # A folder, not NAME: conftest's per-test empty HF_HOME would make the subprocess download NAME again.
    folder = str(tmp_path / "tokenizer")
    tokenizer.save_pretrained(folder)
    run = subprocess.run([sys.executable, "-c", _CPU, folder, str(tmp_path)], input = json.dumps(rows), capture_output = True,
                         text = True, env = env, timeout = 600)
    if "No module named 'trl'" in run.stderr:
        pytest.skip(reason = "TRL is not installed, as on a Mac")
    assert "RESULT" in run.stdout, run.stderr[-3000:]
    out = json.loads(run.stdout.split("RESULT")[1].splitlines()[0])
    expected, text, packed = out.pop("messages"), out.pop("text"), out.pop("packed messages")
    assert "It is 6.<|im_end|>" in tokenizer.decode(expected[0][3]) and expected[0] == expected[1]
    assert out.pop("beside text") == text and out.pop("packed") == packed
    assert out.pop("beside pairs") == out.pop("pairs") and len(out.pop("refused")) == 2
    for both in out.pop("formatted"):
        assert [tokenizer.decode(row) for row in both[0]] == [f"From {q}<|im_end|>" for q, _ in TEXTS] and both[0] == both[1]
    assert {k: v == expected for k, v in out.items()} == dict.fromkeys(out, True)


@pytest.fixture
def mlx_utils():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()
    import unsloth_zoo.mlx.utils as utils
    return utils


@pytest.mark.parametrize("shape", SHAPES, ids = "-".join)
def test_mlx_reads_the_same_text(tokenizer, mlx_utils, shape):
    from unsloth_zoo.mlx.trainer import _chatml_rows

    columns = ["conversations"] + ["messages"] * (shape[0] == "from")
    for column in columns:
        for row, other in zip(_rows(), _rows(column, *shape)):
            expected = mlx_utils.collect_mlx_texts(tokenizer, row)
            assert "plus" in expected[0] and mlx_utils.collect_mlx_texts(tokenizer, other) == expected
    assert list(_chatml_rows(_rows("conversations", *shape), tokenizer)) == list(_chatml_rows(_rows(), tokenizer))


@pytest.mark.parametrize("shape", SHAPES, ids = "-".join)
def test_mlx_trains_the_named_chat_column(tokenizer, mlx_utils, shape):
    from unsloth_zoo.mlx.trainer import _chatml_rows

    config = SimpleNamespace(dataset_text_field = "conversations")
    rows = [dict(row, text = "plain", messages = other["messages"][:1]) for row, other in zip(_rows("conversations", *shape), _rows())]
    for row, chat in zip(rows, _rows()):
        text = mlx_utils.collect_mlx_texts(tokenizer, row, dataset_text_field = "conversations")
        assert text == mlx_utils.collect_mlx_texts(tokenizer, chat)
    assert list(_chatml_rows(rows, tokenizer, config = config)) == list(_chatml_rows(_rows(), tokenizer))


def test_mlx_reads_chats_without_torch(mlx_utils, monkeypatch):
    # Apple Silicon installs have no torch, which dataset_utils imports.
    for name in ("torch", "unsloth_zoo.dataset_utils"): monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delitem(sys.modules, "unsloth_zoo.sharegpt_turns")
    expected = _rows()[0]["messages"]
    assert mlx_utils._row_chat(_rows()[0]) == expected
    for shape in SHAPES: assert mlx_utils._row_chat(_rows("conversations", *shape)[0]) == expected


def test_mlx_checks_only_the_chats_it_trains(tokenizer, mlx_utils):
    from unsloth_zoo.mlx.trainer import _chatml_rows
    unused = [{"from": "narrator", "value": None}]
    ids = tokenizer("Hi there")["input_ids"]
    for extra in ({"labels": [-100] + ids[1:]}, {"completion_mask": [0] + [1] * (len(ids) - 1)}):
        row = {"input_ids": ids, **extra}
        assert list(_chatml_rows([{**row, "conversations": unused}], tokenizer)) == list(_chatml_rows([row], tokenizer))
    with pytest.raises(TypeError, match = "narrator"):
        list(_chatml_rows([{"conversations": unused}], tokenizer))


def test_mlx_does_not_repeat_a_merged_system_prompt(tokenizer, mlx_utils):
    rows = _rows("conversations", *SHAPES[1], system = lambda i: "Be brief. ")
    for row in rows: row["conversations"][0]["value"] = " Be brief.\n" + row["conversations"][0]["value"]
    standard = dataset_utils.standardize_data_formats(datasets.Dataset.from_list(rows))
    assert [mlx_utils._row_chat(row) for row in rows] == standard["conversations"][:]


def test_mlx_text_keys_and_missing_text(mlx_utils):
    expected = _rows()[0]["messages"]
    assert mlx_utils._row_chat(_rows("conversations", "from", "text", "human", "gpt")[0]) == expected
    row = _rows("conversations", *SHAPES[1])[0]
    row["conversations"][1]["value"] = None
    with pytest.raises(RuntimeError, match = "non text"):
        mlx_utils._row_chat(row)


def test_mlx_system_column_tools_and_unknown_roles(tokenizer, mlx_utils):
    row = _rows("conversations", *SHAPES[1], system = lambda i: "Be brief.")[3]
    text = mlx_utils.collect_mlx_texts(tokenizer, row)[0]
    assert text.startswith("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWhat is 3 plus 3?")
    row["conversations"][1]["from"] = "narrator"
    with pytest.raises(TypeError, match = "narrator"):
        mlx_utils.collect_mlx_texts(tokenizer, row)
    turns = [{"from": "human", "value": "?"}, {"from": "function_call", "value": '{"name": "add", "arguments": {"a": 1}}'},
             {"from": "observation", "value": "3"}, {"from": "gpt", "value": "Three."}]
    text = mlx_utils.collect_mlx_texts(tokenizer, {"conversations": turns})[0]
    assert "<tool_call>" in text and "<tool_response>\n3" in text and "Three." in text
