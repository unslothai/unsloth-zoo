# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""ShareGPT turns as role / content messages. No torch import: Apple Silicon installs have none."""

import json as _json

from .chat_stops import _not_the_users_chats


def _normalize_role_alias(role):
    """Module level, not a closure: `dataset.map(num_proc = ...)` has to pickle it."""
    # All Unsloth Zoo code licensed under LGPLv3
    return role.strip().lower()
pass


_ROLE_KEY_NAMES = ("role", "from")
_CONTENT_KEY_NAMES = ("content", "value", "text")
# Columns that may hold a row's system prompt, first present wins; Studio reads the same three.
_SYSTEM_COLUMN_NAMES = ("system", "system_prompt", "system_instruction")


# ShareGPT's tool roles. Not `tool`: there the call before it is plain text, which templates may miss.
_TOOL_ROLE_NAMES = ("function_call", "observation")


# ShareGPT's role names and the ones chat templates know.
_CHAT_ROLE_ALIASES = {
    "system" : "system", "user" : "user", "human" : "user", "input" : "user",
    "assistant" : "assistant", "gpt" : "assistant", "output" : "assistant",
}


def _single_text(content):
    """In chats with images the turns are lists of parts."""
    # All Unsloth Zoo code licensed under LGPLv3
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict) and isinstance(content[0].get("text"), str):
        return content[0]["text"]
    return content
pass


def _tool_calls_from_text(text):
    """ShareGPT's function_call text, one JSON call or a list of them, as OpenAI tool_calls."""
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        calls = _json.loads(text)
        calls = calls if isinstance(calls, list) else [calls]
        functions = []
        for call in calls:
            arguments = call.get("arguments")
            if arguments is None:
                if "parameters" in call: raise ValueError
                arguments = {}
            if not isinstance(_json.loads(arguments) if isinstance(arguments, str) else arguments, dict):
                raise ValueError
            if not isinstance(arguments, str):
                # A string: Arrow would give each call the argument names of all others.
                arguments = _json.dumps(arguments, ensure_ascii = False)
            if not isinstance(call["name"], str) or not call["name"].strip():
                raise ValueError
            functions.append({"name" : call["name"], "arguments" : arguments})
        if not functions:
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        raise ValueError(
            f"Unsloth: A `function_call` turn must be JSON with a `name` and `arguments`, but found {text[:200]!r}. "
            f"Fix these rows or leave them out with `dataset.filter`."
        ) from None
    return functions
pass


def _link_tool_turns(convo):
    """Turns function_call into assistant tool_calls and observation into tool turns, linked by id in order."""
    # All Unsloth Zoo code licensed under LGPLv3
    n_calls = 0
    after_call = False
    has_call = False
    for i, turn in enumerate(convo):
        has_call = has_call or bool(turn.get("tool_calls"))
        if turn["role"] in _TOOL_ROLE_NAMES: turn["content"] = _single_text(turn["content"])
        if turn["role"] in ("observation", "tool"):
            call = "function_call" if turn["role"] == "observation" else "tool_calls"
            if not (after_call if call == "function_call" else has_call):
                raise ValueError(
                    f"Unsloth: A result turn has no `{call}` turn before it: {turn['content'][:200]!r}. "
                    f"Fix these rows or leave them out with `dataset.filter`."
                )
            continue
        after_call = turn["role"] == "function_call"
        if not after_call:
            continue
        # Nine letters or digits, as Mistral's templates require.
        calls = [
            {"id" : f"call{n_calls + j:05d}", "type" : "function", "function" : function}
            for j, function in enumerate(_tool_calls_from_text(turn["content"]), 1)
        ]
        n_calls += len(calls)
        turn.update(role = "assistant", content = "", tool_calls = calls)
        results = []
        for later in convo[i + 1:]:
            if later["role"] != "observation": break
            results.append(later)
        # One result for several calls belongs to no single one.
        if len(results) == len(calls):
            for result, call in zip(results, calls): result["tool_call_id"] = call["id"]
    for turn in convo:
        if turn["role"] == "observation": turn["role"] = "tool"
pass


def _is_other_role_name(role):
    """True for a role that `standardize_data_formats` renames: most chat templates leave such a turn out."""
    # All Unsloth Zoo code licensed under LGPLv3
    if type(role) is not str: return False
    name = _normalize_role_alias(role)
    return name in _TOOL_ROLE_NAMES or _CHAT_ROLE_ALIASES.get(name, role) != role
pass


def _standardize_turns(turns, row):
    """One row's turns as `standardize_data_formats` writes them, or `turns` itself if they need nothing."""
    # All Unsloth Zoo code licensed under LGPLv3
    if not all(isinstance(turn, dict) for turn in turns): return turns
    sharegpt = any(turn.get("role") is None and turn.get("from") is not None for turn in turns)
    if not sharegpt and not any(
        _is_other_role_name(turn.get("role")) or (turn.get("content") is None and turn.get("value") is not None)
        for turn in turns
    ): return turns
    messages = []
    for turn in turns:
        turn = {key : value for key, value in turn.items() if value is not None}
        role = turn.pop("from", None)
        role = turn.pop("role", role)
        name = _normalize_role_alias(role) if type(role) is str else role
        if sharegpt and name not in _CHAT_ROLE_ALIASES and name not in (*_TOOL_ROLE_NAMES, "tool"):
            raise TypeError(f"Unsloth: {[name]} are not in aliases. Please update aliases.")
        text = turn.pop("text", None) if sharegpt else None
        content = turn.pop("value", text)
        if content is None:
            if sharegpt and "content" not in turn and "tool_calls" not in turn:
                raise RuntimeError("Unsloth: Cannot standardize non text datasets!")
            content = ""
        role = name if name in _TOOL_ROLE_NAMES else _CHAT_ROLE_ALIASES.get(name, role)
        messages.append({"role" : role, "content" : content, **turn})
    if any(message["role"] in _TOOL_ROLE_NAMES for message in messages): _link_tool_turns(messages)
    system = next((row[name] for name in _SYSTEM_COLUMN_NAMES if name in row), None) if sharegpt else None
    if isinstance(system, str) and system.strip() and not any(message["role"] == "system" for message in messages):
        # to_sharegpt with a merged_prompt may already have put the system text here.
        first = messages[0]["content"]
        if isinstance(first, str) and first.lstrip().startswith(system.strip()): return messages
        messages.insert(0, {"role" : "system", "content" : system})
    return messages
pass


def _standardize_named_turns(row):
    """For a stream's `map`: the ten rows looked at first do not show which role names come later."""
    # All Unsloth Zoo code licensed under LGPLv3
    turns = row["conversations"]
    if not turns or not any(
        isinstance(turn, dict) and any(_is_other_role_name(turn.get(key)) for key in _ROLE_KEY_NAMES) for turn in turns
    ): return {"conversations" : turns}
    return {"conversations" : _standardize_turns(turns, row)}
pass


_TEMPLATE_ROLES = ("system", "user", "assistant", "tool")


class _ChatReader:
    # All Unsloth Zoo code licensed under LGPLv3
    def __init__(self, render, template):
        self.render, self.template = render, template
        # Dicts, not sets: they pickle in one order, so `dataset.map` finds its cache again.
        self.checked = dict.fromkeys(("system", "tool"), True)
        self.shown = dict.fromkeys(_TEMPLATE_ROLES, True)
        self.options, self.others = "", {}

    def __call__(self, turns, renamed = False, row = None):
        known = self.checked if renamed else self.shown
        for turn in turns:
            if not isinstance(turn, dict) or turn.get("role") not in known: return self._read(turns, renamed, row or {})
        return turns

    def _read(self, turns, renamed, row):
        if not all(isinstance(turn, dict) for turn in turns): return turns
        own = row.get("chat_template_kwargs") or {}
        options = repr((row.get("tools"), own))
        if options != self.options: self.options, self.others = options, {}
        if any(turn.get("role") is None and turn.get("from") is not None for turn in turns):
            turns, renamed = [_role_and_content(turn) for turn in turns], True
        template = str(own.get("chat_template") or self.template or "")
        names = [turn.get("role") for turn in turns]
        quotes = lambda name: f"'{name}'" in template or f'"{name}"' in template
        aliases = [i for i, name in enumerate(names) if self._means_another(name)]
        # All or none: a template may know `human` and read every other name as the answer.
        keep = any(quotes(names[i]) for i in aliases) and \
            not any(turns[i].get("content") and self._leaves_out(turns, i, row) for i in aliases)
        if not keep and (aliases or any(
            type(name) is str and _normalize_role_alias(name) in _TOOL_ROLE_NAMES and self._leaves_out(turns, i, row)
            for i, name in enumerate(names)
        )): turns, renamed = self._renamed(turns, row), True
        known = self.checked if renamed else self.shown
        for i, turn in enumerate(turns):
            role = turn.get("role")
            if role in known or not (turn.get("content") or turn.get("tool_calls")): continue
            if role == "user" and quotes("human") and not quotes("user") or self._leaves_out(turns, i, row):
                raise ValueError(
                    f"Unsloth: Your chat template leaves out turns with the role {role!r}, so they would not be trained, "
                    f"for example: {str(turn.get('content') or turn['tool_calls'])[:200]!r}. Rename the role, leave these "
                    f"rows out with `dataset.filter`, or use a chat template that reads `role` and `content` and knows it."
                )
        return turns

    def _renamed(self, turns, row):
        messages = _standardize_turns(turns, {})
        call = next((i for i, turn in enumerate(messages) if turn.get("tool_calls")), None)
        if call is None: return messages
        if "tool_calls" not in self.others:
            without = {key : value for key, value in messages[call].items() if key != "tool_calls"}
            self.others["tool_calls"] = self._same_without(messages, call, row, without)
        if not self.others["tool_calls"]: return messages
        # The template shows no `tool_calls`: where it shows the turn under its own name, the call is not lost.
        tools = [i for i, turn in enumerate(turns) if _normalize_role_alias(str(turn.get("role"))) in _TOOL_ROLE_NAMES]
        if any(self._leaves_out(turns, i, row) for i in tools): return messages
        return [turn if i in tools else _standardize_turns([turn], {})[0] for i, turn in enumerate(turns)]

    @staticmethod
    def _means_another(name):
        return type(name) is str and _CHAT_ROLE_ALIASES.get(_normalize_role_alias(name), name) != name

    def _leaves_out(self, turns, i, row):
        role = turns[i].get("role")
        # gpt-oss reads `developer` in the first turn only.
        place = role, min(i, 2)
        if place in self.others: return self.others[place]
        left_out = self._same_without(turns, i, row)
        if left_out is not None and (turns[i].get("content") or turns[i].get("tool_calls")):
            if role not in _TEMPLATE_ROLES: self.others[place] = left_out
            elif not left_out: self.checked[role] = True
        return left_out

    def _same_without(self, turns, i, row, other = None):
        known, text = (self.checked, self.shown), None
        # `render` may come back here for the same turns.
        self.checked = self.shown = {**self.shown, **{turn.get("role") : True for turn in turns}}
        try:
            with _not_the_users_chats():
                for start in ([], [{"role" : "user", "content" : "Hi"}]):
                    try:
                        text = self.render(start + turns, row)
                        return text == self.render(start + turns[:i] + [other][:other is not None] + turns[i + 1:], row)
                    except Exception: continue
            return None if text is None else False
        finally:
            self.checked, self.shown = known
pass


def _read_pair(read, prompt, completion):
    # All Unsloth Zoo code licensed under LGPLv3
    if not (isinstance(prompt, list) and isinstance(completion, list)):
        return tuple(read(half) if isinstance(half, list) else half for half in (prompt, completion))
    chat = prompt + completion
    turns = read(chat)
    return (prompt, completion) if turns is chat else (turns[:len(prompt)], turns[len(prompt):])
pass


def _role_and_content(turn):
    # All Unsloth Zoo code licensed under LGPLv3
    turn = {key : value for key, value in turn.items() if value is not None}
    if "role" not in turn and "from" in turn: turn["role"] = turn.pop("from")
    if "content" not in turn:
        key = next((key for key in ("value", "text") if key in turn), None)
        if key is not None: turn["content"] = turn.pop(key)
    return turn
pass
