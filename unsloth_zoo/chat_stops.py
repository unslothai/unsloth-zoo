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

"""No torch import: Apple Silicon installs have none."""

import contextlib
import os
import sys


def _added_tokens(tokenizer):
    try:
        return getattr(tokenizer, "added_tokens_decoder", None) or {}
    except NotImplementedError:
        return {}


def _response_tokenizer(processor):
    inner = getattr(processor, "tokenizer", processor)
    # The Mistral wrapper owns apply_chat_template. Its inner engine does not.
    tok = processor if hasattr(inner, "instruct_tokenizer") else inner
    instruct = getattr(getattr(tok, "tokenizer", None), "instruct_tokenizer", None)
    if instruct is None:
        return tok, {}
    if hasattr(tok, "all_special_tokens"):
        return tok, dict(zip(tok.all_special_tokens, tok.all_special_ids))
    vocab = instruct.tokenizer
    ids = getattr(vocab, "special_ids", None)
    if ids is None:
        ids = getattr(vocab, "_control_tokens", None) or tok._all_special_ids()
    return tok, {vocab.id_to_piece(i): i for i in ids}


def _trains_to_stop():
    return os.environ.get("UNSLOTH_TRAIN_TO_STOP", "1").strip().lower() not in ("0", "false", "no", "off")
pass


@contextlib.contextmanager
def _not_the_users_chats():
    """Unsloth warns when a template leaves out text of the dataset. The chats rendered here are not from it."""
    probing = getattr(sys.modules.get("unsloth._template_drops"), "_probing", None)
    before = getattr(probing, "on", False)
    if probing is not None: probing.on = True
    try: yield
    finally:
        if probing is not None: probing.on = before


def _ends_its_own_way(own):
    # A row's chat_template_kwargs: another template, or an answer left open on purpose.
    return bool(own) and any(own.get(k) for k in ("chat_template", "continue_final_message", "add_generation_prompt"))


class _ChatStops:
    def __init__(self, tokenizer, render = None, model = None):
        self.answer = self.call = self.harmony = None  # answer, call: the (text, id) the template leaves out
        if not _trains_to_stop(): return
        added = _added_tokens(tokenizer)
        ids = {str(token): i for i, token in added.items()}
        # gpt-oss: a kept answer ends in <|end|>, which stops nothing; the model must write <|return|>.
        if all(token in ids for token in ("<|start|>", "<|channel|>", "<|end|>", "<|return|>", "<|call|>")):
            header = tokenizer("<|start|>assistant<|channel|>final", add_special_tokens = False).input_ids
            self.harmony = header, ids["<|end|>"], ids["<|return|>"]
        if render is None or getattr(tokenizer, "chat_template", render) is None: return
        with _not_the_users_chats(): self._find_ends(tokenizer, render, model, added)

    def _find_ends(self, tokenizer, render, model, added):
        special = {str(token): i for i, token in added.items() if getattr(token, "special", False)}
        for wrap in (lambda text: text, lambda text: [{"type": "text", "text": text}]):
            user = {"role": "user", "content": wrap("Hi")}
            answer = {"role": "assistant", "content": wrap("Hello.")}
            try: text = render([user, answer])
            except Exception: continue
            break
        else: return
        if not isinstance(text, str) or not text.rstrip().endswith("Hello."): return
        reply = text[text.find("Hi") + 2 :]
        # GLM-4.5 and later write nothing after an answer: the model stops by writing the next message's start.
        def opens_next(chat, message):
            text, longer = render(chat), render(chat + [message])
            rest = longer[len(text):].lstrip() if longer.startswith(text) else ""
            return max((t for t in special if t and rest.startswith(t)), key = len, default = None)
        try: token = opens_next([user, answer], user)
        except Exception: return
        # A token that opens the answer too, like <|im_start|>, stops nothing: such chats stay as they are.
        if token is None or token in reply: return
        stops = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        stops = [stops] if isinstance(stops, int) else stops
        eos = getattr(tokenizer, "eos_token", None), getattr(tokenizer, "eos_token_id", None)
        if not stops or special[token] in stops: self.answer = token, special[token]
        elif eos[0] and eos[1] is not None: self.answer = eos
        else: return
        # The token before the answer tells a rendered chat from plain text.
        self.header = max((t for t in special if t and t in reply), key = text.rfind, default = None)
        self.call = self.answer
        call = {"role": "assistant", "content": wrap(""), "tool_calls": [
            {"id": "call00001", "type": "function", "function": {"name": "f", "arguments": {"x": "y"}}}]}
        try: token = opens_next([user, call], {"role": "tool", "content": wrap("z"), "tool_call_id": "call00001"})
        except Exception: return
        if token and token not in reply and (not stops or special[token] in stops): self.call = token, special[token]

    def end(self, messages, own = None):
        if self.answer is None or not messages or not isinstance(messages[-1], dict): return None
        if _ends_its_own_way(own): return None
        if messages[-1].get("role") != "assistant": return None
        return self.call if messages[-1].get("tool_calls") else self.answer

    def end_of_text(self, text, own = None):
        if self.answer is None or not self.header or not isinstance(text, str) or _ends_its_own_way(own): return ""
        head = text.rfind(self.header)
        if head <= max(text.rfind(self.answer[0]), text.rfind(self.call[0])) or not text[head + len(self.header):].strip(): return ""
        return (self.call if text.rstrip().endswith("</tool_call>") else self.answer)[0]

    def labels(self, row, masks = None):
        header, end, stop = self.harmony
        if not isinstance(row, list): row = list(row)
        labels, i = row.copy(), 0
        try:
            while True:
                i = row.index(header[0], i)
                if row[i : i + len(header)] == header:
                    i = row.index(end, i)
                    if row[i + 1 : i + 3] != header[:2]: labels[i] = stop
                i += 1
        except ValueError:
            return labels if masks is None else [x if m else -100 for x, m in zip(labels, masks)]
pass


def _tell_chat_stops(stops, dataset = None):
    switch = "Set the environment variable UNSLOTH_TRAIN_TO_STOP=0 to train the chats as the template writes them."
    if stops.answer is not None:
        print(f"Unsloth: Your chat template writes no end after the last answer, so {stops.answer[0]} was added there: the model learns to stop. {switch}")
    if stops.harmony is None or dataset is None: return
    from datasets import Dataset
    if not isinstance(dataset, Dataset) or "labels" not in dataset.column_names: return
    import pyarrow as pa, pyarrow.compute as pc
    changed = 0
    for batch in dataset.with_format("arrow").iter(10_000):
        labels, ids = (pc.list_flatten(pa.chunked_array(batch.column(name))) for name in ("labels", "input_ids"))
        changed += pc.sum(pc.and_(pc.equal(labels, stops.harmony[2]), pc.not_equal(labels, ids))).as_py() or 0
    if changed:
        print(f"Unsloth: {changed:,} earlier gpt-oss answer{'s' * (changed != 1)} in your chats {'are' if changed != 1 else 'is'} trained to end in <|return|>, where the model stops, not in <|end|>. {switch}")
pass
