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

"""UnslothVisionDataCollator renders a row's `tools` column into the chat template (tool-calling VLM SFT)."""

from __future__ import annotations

import json

import pytest
import torch

from unsloth_zoo.vision_utils import UnslothVisionDataCollator

TOOLS = [{"type": "function", "function": {"name": "zoom_image", "description": "Zoom into a region",
          "parameters": {"type": "object", "properties": {"box": {"type": "array"}}, "required": ["box"]}}}]
CALL = '<tool_call>{"name": "zoom_image", "arguments": {"box": [0, 0, 32, 32]}}</tool_call>'


class _FakeTokenizer:
    pad_token_id = 0
    padding_side = "right"

    def convert_tokens_to_ids(self, tokens):
        return 0


class _ToolTemplateProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.image_processor = object()
        self.template_kwargs = []

    def apply_chat_template(self, messages, tokenize = False, add_generation_prompt = False, **kwargs):
        self.template_kwargs.append(kwargs)
        text = " ".join(m["content"][0]["text"] for m in messages)
        if kwargs.get("tools") is not None:
            text = "TOOLS " + " ".join(t["function"]["name"] for t in kwargs["tools"]) + " " + text
        return text

    def __call__(self, text, padding = True, padding_side = "right", return_tensors = "pt", **kwargs):
        rows = [[i + 1 for i, _ in enumerate(t.split())] for t in text]
        width = max(map(len, rows))
        return {
            "input_ids": torch.tensor([r + [0] * (width - len(r)) for r in rows]),
            "attention_mask": torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows]),
        }


def _make_collator():
    collator = UnslothVisionDataCollator.__new__(UnslothVisionDataCollator)
    collator.processor = _ToolTemplateProcessor()
    collator.formatting_func = None
    collator.max_seq_length = None
    collator.truncation = False
    collator.ignore_index = -100
    collator.completion_only_loss = True
    collator.pad_to_multiple_of = None
    collator.padding_token_ids = torch.tensor([0])
    collator.train_on_responses_only = None
    collator.assistant_single_content = False
    collator.image_size = 224
    collator.patch_size = 14
    collator.snap_to_patch_size = False
    collator.size_func = lambda x: x
    return collator


def _msg(role, text):
    return {"role": role, "content": [{"type": "text", "text": text}]}


def _example(layout, **extra):
    if layout == "messages":
        return {"messages": [_msg("user", "zoom"), _msg("assistant", CALL)], "images": [], **extra}
    return {"prompt": [_msg("user", "zoom")], "completion": [_msg("assistant", CALL)], "images": [], **extra}


def _rendered_tools(collator):
    return [kw.get("tools") for kw in collator.processor.template_kwargs]


@pytest.mark.parametrize("layout", ["messages", "prompt_completion"])
@pytest.mark.parametrize("tools", [TOOLS, json.dumps(TOOLS)], ids = ["list", "json"])
def test_row_tools_reach_the_template(layout, tools):
    collator = _make_collator()
    collator([_example(layout, tools = tools)])
    rendered = _rendered_tools(collator)
    assert rendered and all(t == TOOLS for t in rendered)


@pytest.mark.parametrize("layout", ["messages", "prompt_completion"])
@pytest.mark.parametrize("tools", [None, [], ""], ids = ["none", "empty", "empty_str"])
def test_rows_without_tools_pass_no_tools(layout, tools):
    collator = _make_collator()
    extra = {} if tools is None else {"tools": tools}
    collator([_example(layout, **extra)])
    assert all("tools" not in kw for kw in collator.processor.template_kwargs)


def test_tools_are_per_row():
    collator = _make_collator()
    collator([_example("messages", tools = TOOLS), _example("messages")])
    rendered = _rendered_tools(collator)
    assert rendered == [TOOLS, None]


def test_real_processor_renders_the_schema():
    transformers = pytest.importorskip("transformers")
    try:
        processor = transformers.AutoProcessor.from_pretrained("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration")
    except Exception as e:
        pytest.skip(reason = f"no Hub access for the tiny Qwen3-VL processor (offline CI): {e}")
    if not hasattr(processor, "image_processor"):
        pytest.skip(reason = "this transformers predates Qwen3-VL: AutoProcessor returned a bare tokenizer")
    collator = _make_collator()
    collator.processor = processor
    collator.padding_token_ids = torch.tensor([processor.tokenizer.pad_token_id])
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "zoom"}]},
                {"role": "assistant", "content": [{"type": "text", "text": CALL}]}]
    with_tools = collator._apply_chat_template(messages, example = {"tools": TOOLS}, tokenize = False)
    without = collator._apply_chat_template(messages, example = {}, tokenize = False)
    assert "zoom_image" in with_tools.split(CALL)[0] and "zoom_image" not in without.split(CALL)[0]
    assert with_tools == processor.apply_chat_template(messages, tools = TOOLS, tokenize = False)
