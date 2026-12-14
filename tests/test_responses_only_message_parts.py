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

"""Templates that write each part of the answer as its own message (Inkling, Muse Glimmer): the auto-detected response
marker must open reasoning and tool-call parts too, and the tool result after a call must stay masked."""

import pytest

from unsloth_zoo.dataset_utils import get_chat_template_parts, train_on_responses_only


def _tokenizer(specials):
    # Byte-level BPE without merges: offline, and every character keeps its own offsets.
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(BPE({c: i for i, c in enumerate(pre_tokenizers.ByteLevel.alphabet())}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object = backend, additional_special_tokens = list(specials))


# Inkling shape: no eos; every part of the answer is a <|message_model|> message typed by its content token.
INKLING_SPECIALS = (
    "<|message_user|>", "<|message_model|>", "<|message_tool|>", "<|content_text|>", "<|content_thinking|>",
    "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>",
)
INKLING = (
    "{%- for m in messages %}"
    "{%- if m['role'] == 'user' %}{{ '<|message_user|><|content_text|>' + m['content'] + '<|end_message|>' }}"
    "{%- elif m['role'] == 'tool' %}{{ '<|message_tool|><|content_text|>' + m['content'] + '<|end_message|>' }}"
    "{%- else %}"
    "{%- if m['reasoning_content'] is defined and m['reasoning_content'] %}"
    "{{ '<|message_model|><|content_thinking|>' + m['reasoning_content'] + '<|end_message|>' }}{%- endif %}"
    "{%- if m['tool_calls'] is defined and m['tool_calls'] %}{%- for c in m['tool_calls'] %}"
    "{{ '<|message_model|><|content_invoke_tool_json|>' + c['function']['name'] + '<|end_message|>' }}"
    "{%- endfor %}{%- endif %}"
    "{%- if m['content'] %}{{ '<|message_model|><|content_text|>' + m['content'] + '<|end_message|>' }}{%- endif %}"
    "{{ '<|content_model_end_sampling|>' }}"
    "{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|message_model|>' }}{%- endif %}"
)

# Inkling 2 as shipped: the same, but add_generation_prompt adds nothing.
INKLING_NO_PROMPT = INKLING.replace("{%- if add_generation_prompt %}{{ '<|message_model|>' }}{%- endif %}", "")

# Inkling as first shipped: an empty text message is rendered before a tool call.
INKLING_EMPTY_TEXT = INKLING.replace(
    "{%- if m['tool_calls'] is defined and m['tool_calls'] %}{%- for c",
    "{%- if m['tool_calls'] is defined and m['tool_calls'] %}"
    "{{ '<|message_model|><|content_text|>' + m['content'] + '<|end_message|>' }}{%- for c",
)

# Muse Glimmer shape: every part is an assistant message addressed to its recipient (self, a tool, or user).
GLIMMER_SPECIALS = ("<|start|>", "<|message|>", "<|eot|>", "<|eom|>")
GLIMMER = (
    "{%- for m in messages %}"
    "{%- if m['role'] == 'user' %}{{ '<|start|>user<|message|>' + m['content'] + '<|eot|>' }}"
    "{%- elif m['role'] == 'tool' %}{{ '<|start|>tool<|message|>' + m['content'] + '<|eot|>' }}"
    "{%- else %}"
    "{%- if m['reasoning_content'] is defined and m['reasoning_content'] %}"
    "{{ '<|start|>assistant to=self<|message|>' + m['reasoning_content'] + '<|eom|>' }}{%- endif %}"
    "{%- if m['tool_calls'] is defined and m['tool_calls'] %}{%- for c in m['tool_calls'] %}"
    "{{ '<|start|>assistant to=' + c['function']['name'] + '<|message|>CALLARGS<|eot|>' }}"
    "{%- endfor %}{%- endif %}"
    "{%- if m['content'] %}{{ '<|start|>assistant to=user<|message|>' + m['content'] + '<|eot|>' }}{%- endif %}"
    "{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|start|>assistant' }}{%- endif %}"
)

MSGS = [
    {"role": "user", "content": "Q1 alpha"},
    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "lookupfn", "arguments": {}}}]},
    {"role": "tool", "content": "TOOLRESULT"},
    {"role": "assistant", "content": "ANSWERONE"},
    {"role": "user", "content": "Q2 bravo"},
    {"role": "assistant", "reasoning_content": "REASONTWO", "content": "ANSWERTWO"},
]


def _trained(tok, ins, res):
    text = tok.apply_chat_template(MSGS, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    fn = train_on_responses_only(None, instruction_part=ins, response_part=res, tokenizer=tok, return_function=True)
    labels = fn({"input_ids": [ids]})["labels"][0]
    def flags(sub):
        s = text.index(sub)
        e = s + len(sub)
        return [labels[j] != -100 for j, (a, b) in enumerate(offs) if b > a and a < e and b > s]

    return (lambda sub: all(flags(sub))), (lambda sub: not any(flags(sub)))


@pytest.mark.parametrize("template, specials, header", [
    (INKLING, INKLING_SPECIALS, "<|message_model|>"),
    (INKLING_NO_PROMPT, INKLING_SPECIALS, "<|message_model|>"),
    (INKLING_EMPTY_TEXT, INKLING_SPECIALS, "<|message_model|>"),
    (GLIMMER, GLIMMER_SPECIALS, "<|start|>assistant"),
], ids=["inkling", "inkling-no-generation-prompt", "inkling-empty-text-before-call", "muse-glimmer"])
def test_reasoning_and_tool_call_parts_are_trained(template, specials, header):
    tok = _tokenizer(specials)
    tok.chat_template = template
    ins, res = get_chat_template_parts(tok)
    assert res == header, res
    trained, masked = _trained(tok, ins, res)
    assert trained("lookupfn") and trained("REASONTWO") and trained("ANSWERONE") and trained("ANSWERTWO")
    assert masked("Q1 alpha") and masked("Q2 bravo") and masked("TOOLRESULT")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
