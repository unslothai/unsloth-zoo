# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Batched chat template calls match per-row token ids, masks, row order and errors; CPU-only."""

import json
from types import SimpleNamespace

import pytest

import unsloth_zoo.dataset_utils as dataset_utils
from unsloth_zoo.dataset_utils import sft_prepare_dataset

transformers = pytest.importorskip("transformers")
datasets = pytest.importorskip("datasets")

TOOLS = [{"type": "function", "function": {"name": "mul", "description": "Multiply.", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}}]


def _tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
    except Exception as e:
        pytest.skip(reason = f"offline runner, tokenizer download failed: {e}")


def _conversation(i):
    return [
        {"role": "user", "content": f"Question {i}: what is {i} plus {i}? " * (1 + i % 3)},
        {"role": "assistant", "content": f"The answer is {2 * i}. " * (1 + i % 4)},
    ]


@pytest.fixture(autouse = True)
def _keep_mask_columns(monkeypatch):
    # TRL >= 1.7 turns the mask columns into labels inside sft_prepare_dataset; these tests read the masks.
    monkeypatch.setattr(dataset_utils, "trl_collator_applies_masks", lambda: True)


def _prepare(tokenizer, rows, assistant_only_loss = False, max_length = 4096):
    dataset = rows if isinstance(rows, (datasets.Dataset, datasets.IterableDataset)) else datasets.Dataset.from_list(rows)
    trainer = SimpleNamespace(
        chat_template = None, _unsloth_assistant_mask_fallback = True, data_collator = None,
        model = None, completion_only_loss = None,
    )
    args = SimpleNamespace(
        max_length = max_length, dataset_text_field = "text", remove_unused_columns = True,
        assistant_only_loss = assistant_only_loss, dataset_num_proc = 1, packing_strategy = "bfd",
        truncation_mode = "keep_start",
    )
    return sft_prepare_dataset(trainer, dataset, tokenizer, args, False, None, "train")


class _Counter:
    def __init__(self, tokenizer, monkeypatch):
        self.calls = 0
        original = tokenizer.apply_chat_template
        def counted(*args, **kwargs):
            self.calls += 1
            return original(*args, **kwargs)
        monkeypatch.setattr(tokenizer, "apply_chat_template", counted)


def test_messages_rows_share_one_template_call_per_batch(monkeypatch):
    tokenizer = _tokenizer()
    rows = [{"messages": _conversation(i)} for i in range(64)]
    expected = [tokenizer.apply_chat_template(r["messages"], tokenize = True, return_dict = True)["input_ids"] for r in rows]
    counter = _Counter(tokenizer, monkeypatch)
    out = _prepare(tokenizer, rows)
    assert out["input_ids"] == [list(x)[:4096] for x in expected]
    assert counter.calls == 1, counter.calls


def test_prompt_completion_rows_share_template_calls(monkeypatch):
    tokenizer = _tokenizer()
    rows = [{"prompt": _conversation(i)[:1], "completion": _conversation(i)[1:]} for i in range(64)]
    counter = _Counter(tokenizer, monkeypatch)
    out = _prepare(tokenizer, rows)
    assert counter.calls == 2, counter.calls
    for row, ids, mask in zip(rows, out["input_ids"], out["completion_mask"]):
        full = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize = True, return_dict = True)["input_ids"]
        prompt = tokenizer.apply_chat_template(row["prompt"], tokenize = True, add_generation_prompt = True, return_dict = False)
        assert ids == list(full)
        assert mask == [0] * len(prompt) + [1] * (len(full) - len(prompt))


@pytest.mark.parametrize("assistant_only_loss", [False, True])
def test_rows_with_tools_or_template_kwargs_match_one_call_per_row(assistant_only_loss):
    tokenizer = _tokenizer()
    rows = []
    for i in range(24):
        rows.append({
            "messages": _conversation(i),
            "tools": json.dumps(TOOLS) if i % 3 == 1 else None,
            "chat_template_kwargs": {"enable_thinking": False} if i % 4 == 2 else None,
        })
    out = _prepare(tokenizer, rows, assistant_only_loss = assistant_only_loss)
    assert len(out) == len(rows)
    for row, ids in zip(rows, out["input_ids"]):
        kwargs = dict(row["chat_template_kwargs"] or {})
        tools = json.loads(row["tools"]) if row["tools"] else None
        full = tokenizer.apply_chat_template(row["messages"], tools = tools, tokenize = True, return_dict = True, **kwargs)
        assert ids == list(full["input_ids"])


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("prompt_completion", [False, True])
def test_empty_tool_lists_match_no_tools(as_json, prompt_completion):
    # Like Llama 3.2, enter the tool branch whenever tools is not None.
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["<unk>", "<pad>", "<eos>", "tool", "query", "answer", "mul", "<bos>"]
    backend = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object = backend, pad_token = "<pad>", eos_token = "<eos>",
        unk_token = "<unk>", bos_token = "<bos>",
        chat_template = (
            "{% if tools is not none %}tool {% for t in tools %}{{ t.function.name }} {% endfor %}{% endif %}"
            "{% for m in messages %}{{ m.content }} {% endfor %}"
        ),
    )
    user = {"role": "user", "content": "query"}
    reply = {"role": "assistant", "content": "answer"}
    row = {"prompt": [user], "completion": [reply]} if prompt_completion else {"messages": [user, reply]}
    rows = [
        dict(row, tools = json.dumps(tools) if as_json and tools is not None else tools)
        for tools in (None, [], TOOLS)
    ]
    data = _prepare(tokenizer, rows)
    assert list(data["input_ids"]) == [[4, 5], [4, 5], [3, 6, 4, 5]]
    if prompt_completion:
        assert list(data["completion_mask"]) == [[0, 1], [0, 1], [0, 0, 0, 1]]


def test_a_failing_row_raises_the_row_by_row_error():
    tokenizer = _tokenizer()
    rows = [{"messages": _conversation(i)} for i in range(8)]
    rows[5]["messages"] = []
    # transformers 4.x raises IndexError for an empty conversation, 5.x a ValueError: expect what one row raises.
    with pytest.raises(Exception) as expected:
        tokenizer.apply_chat_template([], tokenize = True, return_dict = True)
    with pytest.raises(expected.type) as raised:
        _prepare(tokenizer, rows)
    assert str(raised.value) == str(expected.value)


def test_prompt_completion_rows_decode_json_string_tools():
    tokenizer = _tokenizer()
    rows = [{
        "prompt": _conversation(i)[:1], "completion": _conversation(i)[1:],
        "tools": json.dumps(TOOLS) if i % 2 else None,
    } for i in range(6)]
    out = _prepare(tokenizer, rows)
    assert len(out) == len(rows)
    for row, ids, mask in zip(rows, out["input_ids"], out["completion_mask"]):
        tools = json.loads(row["tools"]) if row["tools"] else None
        full = tokenizer.apply_chat_template(
            row["prompt"] + row["completion"], tools = tools, tokenize = True, return_dict = True,
        )["input_ids"]
        prompt = tokenizer.apply_chat_template(
            row["prompt"], tools = tools, tokenize = True, add_generation_prompt = True, return_dict = False,
        )
        assert ids == list(full)
        assert mask == [0] * len(prompt) + [1] * (len(full) - len(prompt))


@pytest.mark.parametrize("streaming", [False, True])
def test_prompt_completion_rows_drop_arrow_none_keys(streaming):
    """Arrow pads tool_calls with None in other messages; Llama 3's template takes len() of any present key."""
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("trl-internal-testing/tiny-LlamaForCausalLM-3.2")
    except Exception as e:
        pytest.skip(reason = f"offline runner, tokenizer download failed: {e}")
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "mul", "arguments": {"a": 3}}}]}
    rows = [
        {"prompt": [{"role": "user", "content": "Hi there"}], "completion": [{"role": "assistant", "content": "Hello!"}]},
        {"prompt": [{"role": "user", "content": "3 times 3?"}], "completion": [call]},
    ]
    pc = datasets.Dataset.from_list(rows)
    assert pc[0]["completion"][0]["tool_calls"] is None
    messages = _prepare(tokenizer, [{"messages": r["prompt"] + r["completion"]} for r in rows])
    if streaming:
        pc = pc.to_iterable_dataset()
    out = list(_prepare(tokenizer, pc))
    assert [r["input_ids"] for r in out] == list(messages["input_ids"])


def test_prompt_completion_vlm_rows_wrap_string_content():
    """Processor templates index content parts: plain string content must be wrapped, as in the messages branch."""
    try:
        processor = transformers.AutoProcessor.from_pretrained("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration")
    except Exception as e:
        pytest.skip(reason = f"processor unavailable (offline or no torchvision): {e!r:.200}")
    rows = [{"prompt": [{"role": "user", "content": "Hi there"}], "completion": [{"role": "assistant", "content": "Hello!"}]}]
    messages = _prepare(processor, [{"messages": r["prompt"] + r["completion"]} for r in rows])
    out = _prepare(processor, rows)
    assert list(out["input_ids"]) == list(messages["input_ids"])
    ids = out[0]["input_ids"]
    assert processor.tokenizer.decode(ids).endswith("<|im_start|>assistant\nHello!<|im_end|>\n")
