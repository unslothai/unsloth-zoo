# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import unsloth_zoo.dataset_utils as dataset_utils

transformers = pytest.importorskip("transformers")
datasets = pytest.importorskip("datasets")

NAME = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TEXTS = [(f"What is {i} plus {i}?", f"It is {2 * i}.") for i in range(6)]
OWN_NAMES = (
    "{% for m in messages %}{% if m['role'] == 'human' %}Q: {{ m['content'] }}\n"
    "{% elif m['role'] == 'gpt' %}A: {{ m['content'] + eos_token }}\n{% endif %}{% endfor %}"
)
BY_OPTION = OWN_NAMES.replace("== 'human'", "== 'user' or seen and m['role'] == 'developer'").replace("'gpt'", "'assistant'")
NEEDS_TOOLS = "{% if not tools %}{{ raise_exception('no tools') }}{% endif %}" + BY_OPTION
ANY_ROLE = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"


def _chats(user = "user", assistant = "assistant", role = "role", content = "content", odd = None):
    return [
        [{role: odd if odd and i == 3 else user, content: q}, {role: assistant, content: a}]
        for i, (q, a) in enumerate(TEXTS)
    ]


def _rows(**columns):
    return [dict(zip(columns, row)) for row in zip(*columns.values())]


def _pairs(chats, n = 1):
    return _rows(prompt = [chat[:n] for chat in chats], completion = [chat[n:] for chat in chats])


NONE = [None] * len(TEXTS)
PLAIN, NAMED = _chats(), _chats("human", "gpt")
SHAREGPT = _chats("human", "gpt", "from", "value")
LATE = PLAIN[:-1] + NAMED[-1:]
CALLS = [[
    {"role": "human", "content": q}, {"role": "function_call", "content": '{"name": "add", "arguments": {"a": 1}}'},
    {"role": "observation", "content": "Seen."}, {"role": "gpt", "content": a},
] for q, a in TEXTS]
LINKED = [[
    {"role": "user", "content": q}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call00001", "type": "function", "function": {"name": "add", "arguments": '{"a": 1}'}}]},
    {"role": "tool", "content": "Seen.", "tool_call_id": "call00001"}, {"role": "assistant", "content": a},
] for q, a in TEXTS]

TWO_CALLS = [chat[:3] + chat[1:] for chat in CALLS]
TWO_LINKED = [chat[:3] + json.loads(json.dumps(chat[1:]).replace("call00001", "call00002")) for chat in LINKED]
SAME = {
    "human and gpt": (_rows(messages = NAMED), _rows(messages = PLAIN)),
    "other case": (_rows(messages = _chats("User", "Assistant")), _rows(messages = PLAIN)),
    "input and output": (_rows(messages = _chats("input", "output")), _rows(messages = PLAIN)),
    "only in the last row": (_rows(messages = LATE), _rows(messages = PLAIN)),
    "from and value": (_rows(messages = SHAREGPT), _rows(messages = PLAIN)),
    "from, user names": (_rows(messages = _chats("user", "assistant", "from", "value")), _rows(messages = PLAIN)),
    "pair": (_pairs(NAMED), _pairs(PLAIN)),
    "pair, last row": (_pairs(LATE), _pairs(PLAIN)),
    "calls": (_rows(messages = CALLS), _rows(messages = LINKED)),
    "pair, cut after the call": (_pairs(CALLS, 2), _pairs(LINKED, 2)),
    "pair, a call in each half": (_pairs(TWO_CALLS, 3), _pairs(TWO_LINKED, 3)),
    "text beside conversations": (
        _rows(text = [q + a for q, a in TEXTS], conversations = _chats(odd = "narrator")), _rows(text = [q + a for q, a in TEXTS])),
    "messages of None": (_rows(messages = NONE, conversations = SHAREGPT), _rows(messages = PLAIN)),
    "pair of None": (_rows(prompt = NONE, completion = NONE, conversations = PLAIN), _rows(messages = PLAIN)),
}
OPTION_STOPS = {}
for name, template in (("option", BY_OPTION), ("option and tools", NEEDS_TOOLS)):
    extra = {
        "tools": [[{"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}]] * len(TEXTS),
        "chat_template_kwargs": [{"chat_template": template, "seen": True}] * len(TEXTS),
    }
    hidden = [{"chat_template": template, "seen": i != 3} for i in range(len(TEXTS))]
    SAME[name] = _rows(messages = _chats("developer"), **extra), _rows(messages = PLAIN, **extra)
    SAME[f"{name}, calls"] = _rows(messages = CALLS, **extra), _rows(messages = LINKED, **extra)
    OPTION_STOPS[name] = _rows(messages = _chats("developer"), **{**extra, "chat_template_kwargs": hidden}), "developer"
    OPTION_STOPS[f"{name}, pair"] = _rows(**{k: [row[k] for row in _pairs(_chats(odd = "narrator"))] for k in ("prompt", "completion")}, **extra), "narrator"
LATER = [[{"role": "developer", "content": "Be kind."}] + chat for chat in PLAIN]
LATER[3] = LATER[3][1:] + [{"role": "developer", "content": "Be short."}] + PLAIN[0]
OPTION_STOPS["first turn only"] = _rows(
    messages = LATER, chat_template_kwargs = [{"chat_template": BY_OPTION.replace("seen and", "loop.first and")}] * len(TEXTS),
), "developer.*Be short"
QUESTION_OR_ANSWER = (
    "{% for m in messages %}{% if m['role'] == 'user' %}Q: {{ m['content'] }}\n"
    "{% else %}A: {{ m['content'] + eos_token }}\n{% endif %}{% endfor %}"
)
for knows, user, assistant in ((("human",), "human", "gpt"), (("gpt", "human"), "human", "gpt"), (("input",), "input", "output")):
    template = QUESTION_OR_ANSWER.replace("== 'user'", "== 'human'" if "human" in knows else "== 'input'")
    if "gpt" in knows: template = template.replace("{% else %}", "{% elif m['role'] == 'gpt' %}")
    for kind, make in (("messages", lambda chats: _rows(messages = chats)), ("pair", _pairs)):
        SAME[f"template with {' and '.join(knows)}, {kind}"] = tuple(
            [{**row, "chat_template_kwargs": {"chat_template": t}} for row in make(chats)]
            for chats, t in ((_chats(user, assistant), template), (PLAIN, QUESTION_OR_ANSWER))
        )
# Without `tool_calls` in the template, a call keeps its own name and is not lost.
SAME["calls, template without calls"] = tuple(
    _rows(messages = chats, chat_template_kwargs = [{"chat_template": ANY_ROLE}] * len(TEXTS))
    for chats in (CALLS, [[{**turn, "role": {"human": "user", "gpt": "assistant"}.get(turn["role"], turn["role"])} for turn in chat] for chat in CALLS])
)
STOPS = {
    **OPTION_STOPS,
    "messages": (_rows(messages = _chats(odd = "narrator")), "narrator"),
    "late after human": (_rows(messages = _chats("human", "gpt", odd = "narrator")), "narrator"),
    "pair": (_pairs(_chats(odd = "narrator")), "narrator"),
    "conversations": (_rows(conversations = _chats(odd = "narrator")), "narrator"),
    "conversations from": (_rows(conversations = _chats("user", "assistant", "from", "value", "narrator")), "narrator"),
    "developer": (_rows(messages = _chats(odd = "developer")), "developer"),
}


@pytest.fixture(scope = "module")
def tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained(NAME)
    except Exception as e:
        pytest.skip(reason = f"offline runner, tokenizer download failed: {e}")


def _with_template(tokenizer, template):
    tokenizer = copy.deepcopy(tokenizer)
    tokenizer.chat_template = template
    return tokenizer


def _gpu(tokenizer, rows, stream = False):
    data = datasets.Dataset.from_list(rows)
    trainer = SimpleNamespace(
        chat_template = None, _unsloth_assistant_mask_fallback = True, data_collator = None,
        model = None, completion_only_loss = None,
    )
    args = SimpleNamespace(
        max_length = 4096, dataset_text_field = "text", remove_unused_columns = True, assistant_only_loss = False,
        dataset_num_proc = None, packing_strategy = "bfd", truncation_mode = "keep_start",
    )
    data = data.to_iterable_dataset() if stream else data
    out = dataset_utils.sft_prepare_dataset(trainer, data, tokenizer, args, False, None, "train")
    return [(list(row["input_ids"]), list(row.get("completion_mask") or ())) for row in out]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", SAME)
def test_gpu_trains_every_turn(tokenizer, name, stream):
    rows, plain = SAME[name]
    expected = _gpu(tokenizer, plain)
    assert len(expected) == len(TEXTS) and all(a in tokenizer.decode(ids) for (_, a), (ids, _) in zip(TEXTS, expected))
    assert _gpu(tokenizer, rows, stream) == expected


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", STOPS)
def test_gpu_names_a_role_that_is_left_out(tokenizer, name, stream):
    rows, role = STOPS[name]
    with pytest.raises((ValueError, TypeError), match = role):
        _gpu(tokenizer, rows, stream)


def test_a_template_that_shows_the_role_keeps_it(tokenizer):
    shown = tokenizer.decode(_gpu(_with_template(tokenizer, ANY_ROLE), STOPS["messages"][0])[3][0])
    assert shown.startswith("<|narrator|>What is 3 plus 3?")
    own = _with_template(tokenizer, OWN_NAMES)
    assert tokenizer.decode(_gpu(own, _rows(messages = NAMED))[3][0]).startswith("Q: What is 3 plus 3?\nA: It is 6.")


def test_a_template_with_other_keys_stops(tokenizer):
    keys = _with_template(tokenizer, OWN_NAMES.replace("'role'", "'from'").replace("'content'", "'value'"))
    for template in (keys, *(_with_template(tokenizer, text) for text in (OWN_NAMES, QUESTION_OR_ANSWER.replace("'user'", "'human'")))):
        with pytest.raises(ValueError, match = "user"):
            _gpu(template, _rows(conversations = SHAREGPT))


@pytest.mark.parametrize("stream", [False, True])
def test_gpu_stops_at_messages_after_a_row_of_none(tokenizer, stream):
    rows = _rows(messages = [None] + PLAIN[1:], conversations = SHAREGPT)
    with pytest.raises(ValueError, match = "`messages` is None in the first row.*What is 1 plus 1"):
        _gpu(tokenizer, rows, stream)


def test_the_stop_token_follows_a_renamed_answer(tokenizer):
    template = (
        "{% for m in messages %}{% if m['role'] == 'user' %}<|im_start|>{{ m['content'] }}"
        "{% elif m['role'] == 'assistant' %}<|im_end|>{{ m['content'] }}{% endif %}{% endfor %}"
    )
    open_end = _with_template(tokenizer, template)
    expected = _gpu(open_end, _pairs(PLAIN))
    assert expected[0][0][-1] != tokenizer("It is 0.")["input_ids"][-1]
    assert _gpu(open_end, _pairs(NAMED)) == expected


_CPU = r"""
import json, sys
from unsloth_zoo.cpu.trainer import install_cpu_training_defaults
install_cpu_training_defaults()
import datasets, transformers, trl

name, cases = sys.argv[1], json.load(sys.stdin)
tokenizer = transformers.AutoTokenizer.from_pretrained(name)
model = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
    vocab_size = len(tokenizer), hidden_size = 8, intermediate_size = 16, num_hidden_layers = 1,
    num_attention_heads = 2, num_key_value_heads = 1))
def ids(rows, stream):
    data = datasets.Dataset.from_list(rows)
    args = trl.SFTConfig(output_dir = sys.argv[2], use_cpu = True, bf16 = False, report_to = [], max_steps = 1, max_length = 256)
    try:
        trainer = trl.SFTTrainer(model = model, args = args, processing_class = tokenizer,
                                 train_dataset = data.to_iterable_dataset() if stream else data)
        return [[list(row["input_ids"]), list(row.get("completion_mask") or ())] for row in trainer.train_dataset]
    except (ValueError, TypeError) as e:
        return str(e)
print("RESULT" + json.dumps({k: [ids(rows, False), ids(rows, True)] for k, rows in cases.items()}))
"""


def test_cpu_trains_every_turn_or_names_the_role(tokenizer, tmp_path):
    cases = {f"same {k}": rows for k, (rows, _) in SAME.items()}
    cases.update({f"plain {k}": plain for k, (_, plain) in SAME.items()})
    cases.update({f"stops {k}": rows for k, (rows, _) in STOPS.items()})
    cases["first None"] = _rows(messages = [None] + PLAIN[1:], conversations = SHAREGPT)
    path = str(Path(dataset_utils.__file__).parents[1])
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": os.pathsep.join([path, os.environ.get("PYTHONPATH", "")])}
    run = subprocess.run([sys.executable, "-c", _CPU, NAME, str(tmp_path)], input = json.dumps(cases), capture_output = True,
                         text = True, env = env, timeout = 600)
    if "No module named 'trl'" in run.stderr:
        pytest.skip(reason = "TRL is not installed, as on a Mac")
    assert "RESULT" in run.stdout, run.stderr[-3000:]
    out = json.loads(run.stdout.split("RESULT")[1].splitlines()[0])
    wrong = []
    for name in SAME:
        expected = out[f"plain {name}"][0]
        assert all(a in tokenizer.decode(ids) for (_, a), (ids, _) in zip(TEXTS, expected)) and len(expected) == len(TEXTS)
        wrong += [(name, kind) for kind, got in zip(("data", "stream"), out[f"same {name}"]) if got != expected]
    for name, (_, role) in STOPS.items():
        wrong += [(name, kind) for kind, got in zip(("data", "stream"), out[f"stops {name}"]) if not re.search(role, str(got))]
    assert wrong == [] and all("None in the first row" in str(got) for got in out["first None"])


@pytest.fixture
def mlx_utils():
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()
    import unsloth_zoo.mlx.utils as utils
    return utils


def _mlx(tokenizer, rows, route):
    from unsloth_zoo.mlx.trainer import _chatml_rows
    import unsloth_zoo.mlx.utils as utils
    if route == "distillation": return [dict(row) for row in _chatml_rows(rows, tokenizer)]
    return [utils.collect_mlx_texts(tokenizer, row) for row in rows]


@pytest.mark.parametrize("route", ["texts", "distillation"])
def test_mlx_trains_every_turn_or_names_the_role(tokenizer, mlx_utils, route):
    for name, (rows, plain) in SAME.items():
        # Distillation trains the chat, not the text beside it.
        if route == "distillation" and "text" in rows[0]: continue
        expected = _mlx(tokenizer, plain, route)
        assert len(expected) == len(TEXTS) and _mlx(tokenizer, rows, route) == expected, name
    for name, (rows, role) in STOPS.items():
        with pytest.raises((ValueError, TypeError), match = role):
            _mlx(tokenizer, rows, route)
    own = _with_template(tokenizer, OWN_NAMES)
    assert "Q: What is 3 plus 3?\nA: It is 6." in str(_mlx(own, _rows(messages = NAMED), "texts")[3][0])
    with pytest.raises(ValueError, match = "user"):
        _mlx(own, _rows(conversations = SHAREGPT), route)


@pytest.mark.parametrize("route", ["texts", "distillation"])
@pytest.mark.parametrize("column", ["messages", "conversations"])
def test_mlx_names_a_row_without_a_chat(tokenizer, mlx_utils, column, route):
    rows = _rows(**{column: PLAIN[:3] + [None] + PLAIN[4:]}, id = [f"row-{i}" for i in range(len(TEXTS))])
    with pytest.raises(ValueError, match = f"`{column}`.*row-3"):
        _mlx(tokenizer, rows, route)
    assert mlx_utils.collect_mlx_texts(tokenizer, {column: None, "text": "plain"}) == ["plain"]


def test_mlx_label_masks_follow_the_names(tokenizer, mlx_utils):
    pairs = [mlx_utils._tokenize_mlx_prompt_completion_row(tokenizer, row) for row in _pairs(NAMED)]
    assert pairs == [mlx_utils._tokenize_mlx_prompt_completion_row(tokenizer, row) for row in _pairs(PLAIN)]
    marked = _with_template(tokenizer, (
        "{% for m in messages %}{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] + eos_token }}"
        "{% endgeneration %}{% elif m['role'] == 'user' %}{{ m['content'] }}{% endif %}{% endfor %}"))
    for named, plain in zip(_rows(messages = NAMED), _rows(messages = PLAIN)):
        expected = mlx_utils._tokenize_mlx_assistant_messages_row(marked, plain)
        assert -100 in expected[1] and expected[1][-1] != -100
        assert mlx_utils._tokenize_mlx_assistant_messages_row(marked, named) == expected
