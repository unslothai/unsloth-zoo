# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "train_on_responses_only",
    "get_chat_template_parts",
    "is_trl_padding_free_collator",
    "sft_prepare_dataset",
    "standardize_data_formats",
    "patch_torchcodec_audio_decoder",
]

from typing import Union, Callable, Optional, List, Dict
import contextlib as _contextlib
import copy as _copy
import functools as _functools
import itertools as _itertools
import json as _json
import os
from bisect import bisect_left as _bisect_left
from types import SimpleNamespace as _SimpleNamespace
try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch": raise
    torch = None  # Optional on Apple Silicon.
from .prompt_completion_boundary import _find_run, _prompt_completion_boundary
from .sharegpt_turns import (
    _CONTENT_KEY_NAMES, _ROLE_KEY_NAMES, _SYSTEM_COLUMN_NAMES, _TOOL_ROLE_NAMES,
    _is_other_role_name, _link_tool_turns, _normalize_role_alias, _standardize_named_turns, _tool_calls_from_text,
)
from .chat_stops import _ChatStops, _added_tokens, _response_tokenizer, _tell_chat_stops
# The datasets cache key of standardize_data_formats holds these names and their module.
_normalize_role_alias.__module__ = _link_tool_turns.__module__ = _tool_calls_from_text.__module__ = __name__

def _iterable_batch_size(dataset, default = 1000):
    """A fresh streaming dataset's _ex_iterable has no batch_size; the default matches datasets' own map default."""
    return getattr(getattr(dataset, "_ex_iterable", None), "batch_size", None) or default


def _longest_common_sublist(lists):
    if not lists: return []

    min_len = min(len(lst) for lst in lists)
    if min_len == 0: return []

    def has_common_sublist(length):
        common = set()
        first = lists[0]
        for i in range(len(first) - length + 1):
            sub = tuple(first[i:i + length])
            common.add(sub)
        pass

        for lst in lists[1:]:
            current = set()
            for i in range(len(lst) - length + 1):
                sub = tuple(lst[i:i + length])
                if sub in common:
                    current.add(sub)
            common = current
            if not common:
                return False, []
        pass
        return True, list(common.pop())
    pass

    left, right = 1, min_len
    result = []

    while left <= right:
        mid = left + (right - left) // 2
        exists, sublist = has_common_sublist(mid)
        if exists:
            result = sublist
            left = mid + 1
        else:
            right = mid - 1
    pass

    return result
pass


def _without_dummy_prefix(ids, text, tokenizer):
    """Drop a bare leading SentencePiece dummy-prefix piece from a standalone tokenization.

    transformers 5 SentencePiece tokenizers prepend a lone "\u2581" to text that starts with a byte-fallback
    character (Zephyr "\n<|assistant|>\n" -> "\u2581", "<0x0A>", "<", ...). Mid-text, after the previous turn,
    the marker never carries it, so a core that keeps it matches nothing. Text that starts with a space keeps it.
    """
    if len(ids) < 2 or text.startswith(" "):
        return ids
    try:
        first = tokenizer.convert_ids_to_tokens(ids[0])
    except Exception:
        return ids
    return ids[1:] if first == "\u2581" else ids
pass


def _find_common_token_ids(component, tokenizer, force_match = False):
    """Returns (core, optional_left, optional_right); callers must treat an empty core as "no match"."""
    right_text = ""
    if   component.endswith (" "): right_text = " "
    elif component.endswith("\n"): right_text = "\n"
    left_text = ""
    if   component.startswith (" "): left_text = " "
    elif component.startswith("\n"): left_text = "\n"
    stripped = component.strip()
    
    all_input_ids = []
    if not force_match:
        for left in range(3):
            for right in range(3):
                text = left*left_text + stripped + right*right_text
                x = tokenizer(text, add_special_tokens = False).input_ids
                all_input_ids.append(_without_dummy_prefix(x, text, tokenizer))

                text = left*"\n" + stripped + right*"\n"
                x = tokenizer(text, add_special_tokens = False).input_ids
                all_input_ids.append(_without_dummy_prefix(x, text, tokenizer))
    else:
        x = tokenizer(component, add_special_tokens = False).input_ids
        all_input_ids.append(_without_dummy_prefix(x, component, tokenizer))
    pass

    substring = _longest_common_sublist([x + [0] for x in all_input_ids])

    # [0] may be a real token (Mistral); fixes https://github.com/unslothai/unsloth/issues/1290
    if substring == [0] and len(all_input_ids[0]) == 1:
        single_token = all_input_ids[0][0]
        if all(single_token in x for x in all_input_ids):
            substring = [single_token]
    pass

    # Keep original when substring is input_ids + [0]: no newlines/spaces in template (Phi-4).
    if (len(set(str(x) for x in all_input_ids)) == 1) and \
        (len(all_input_ids[0]) + 1 == len(substring)) and \
        (all_input_ids[0] == substring[:-1]):

        substring = all_input_ids[0]
    pass

    # The [0] sentinel means substring may not occur in original.
    original = all_input_ids[0] if force_match else _without_dummy_prefix(tokenizer(component, add_special_tokens = False).input_ids, component, tokenizer)
    where = -1
    for j in range(len(original)):
        if original[j : j + len(substring)] == substring:
            where = j
            break
    if where == -1:
        # An unverified core (bare [0] or glued, e.g. Phi-3 [32010, 0]) would match every <unk>/<pad>.
        return [], [], []
    optional_left  = original[:where]
    optional_right = original[where+len(substring):]
    start, end = _stable_marker_edges(component, original, tokenizer)
    new_start, new_end = max(where, start), min(where + len(substring), end)
    if new_end > new_start and (new_start, new_end) != (where, where + len(substring)):
        added = _added_tokens(tokenizer)
        if not any(str(added.get(i, "")).strip() for i in original[new_start:new_end]):
            # Plain text sheds only leading newlines (Llama-3 ".\n\n" hides "\n\n###"), never down to one token: "Q:" -> "Q" hits user text.
            new_end = where + len(substring)
            lead = tokenizer.decode(original[where:new_start])
            if lead.strip() or "\n" not in lead or new_end - new_start < 2: new_start = where
        if (new_start, new_end) != (where, where + len(substring)):
            substring      = original[new_start:new_end]
            optional_left  = original[:new_start]
            optional_right = original[new_end:]
    return substring, optional_left, optional_right
pass


def _token_spaces(token, tokenizer):
    piece = str(tokenizer.convert_ids_to_tokens(token))
    count = len(piece) - len(piece.lstrip("\u0120\u2581 "))
    return count, count == len(piece)
pass


def _free_final_spaces(marker, part, tokenizer):
    """(marker, spaces): "Assistant: " + "Yes" is ":", " Yes", so the final spaces leave the marker's tokens."""
    core, left, right = marker
    spaces = len(part) - len(part.rstrip(" "))
    end, width = len(core), 0
    while not right and end > 1 and width < spaces:
        count, blank = _token_spaces(core[end - 1], tokenizer)
        if not blank: break
        end, width = end - 1, width + count
    if not width or width != spaces: return marker, 0
    joined = _without_dummy_prefix(tokenizer(part + "a", add_special_tokens = False).input_ids, part, tokenizer)
    whole, short = left + core, left + core[:end]
    if joined[:len(whole)] == whole or joined[:len(short)] != short: return marker, 0
    return (core[:end], left, []), spaces
pass


def _find_marker(marker, ids, spaces, tokenizer, follows = None):
    """(starts, those without the final spaces or the newline that the marker's tokens leave out)."""
    core, found, unspaced, i = marker[0], [], [], -1
    while core:
        try: i = ids.index(core[0], i + 1)
        except ValueError: break
        end = i + len(core)
        if ids[i:end] != core: continue
        found.append(i)
        width, blank = 0, True
        while blank and width < spaces and end < len(ids):
            count, blank = _token_spaces(ids[end], tokenizer)
            width, end = width + count, end + 1
        if width < spaces or (follows and not follows(ids, i)): unspaced.append(i)
    return found, unspaced
pass


def _follows_newline(marker, tokenizer):
    """For a plain-text marker that dropped its leading newline: a check that `ids` have it before position i."""
    core, left, _ = marker
    lead = tokenizer.decode(left) if left else ""
    if "\n" not in lead: return None
    added = _added_tokens(tokenizer)
    if any(str(added.get(i, "")).strip() for i in core): return None
    ends = _functools.lru_cache(maxsize = 1 << 16)(lambda before: tokenizer.decode(list(before)).endswith(lead))
    return lambda ids, i: i > 0 and (ends((ids[i - 1],)) or ends(tuple(ids[max(0, i - len(lead)) : i])))
pass


def _tell_apart(marker, part, other, tokenizer):
    """Only the newline tells "\\nUser:" from "\\nSuperUser:": keep it when one marker holds the text of the other."""
    core, left, right = marker
    if (part.strip() in other or other.strip() in part) and _follows_newline(marker, tokenizer):
        return left + core, [], right
    return marker
pass


_MARKER_EDGE_PROBES = ("\\", "{", "a", "A", "1", "(", ".", "<", "}", ">", "\n")


def _stable_marker_edges(component, original, tokenizer):
    """(start, end) of the part of `original` that keeps its ids whatever text touches it."""
    n = len(original)
    start, end = 0, n
    if n == 0:
        return start, end
    try:
        for c in _MARKER_EDGE_PROBES:
            # Normalized like `original`, or a dropped dummy-prefix piece offsets every comparison.
            right = _without_dummy_prefix(tokenizer(component + c, add_special_tokens = False).input_ids, component + c, tokenizer)
            k = 0
            while k < min(n, len(right)) and right[k] == original[k]: k += 1
            end = min(end, k)
            left = tokenizer(c + component, add_special_tokens = False).input_ids
            k = 0
            while k < min(n, len(left)) and left[len(left) - 1 - k] == original[n - 1 - k]: k += 1
            start = max(start, n - k)
    except Exception:
        return 0, n
    return start, end
pass


import threading as _threading
# Per thread: concurrent detections for other tokenizers must not see one thread's validation.
_validating_parts = _threading.local()
# Shortened response marker -> the full one, per chat template.
_SHORTENED_MARKERS = {}

def get_chat_template_parts(tokenizer, *, _contextual = None):
    """Auto-detect (instruction_part, response_part) from the tokenizer's chat template."""
    # All Unsloth Zoo code licensed under LGPLv3
    import re
    from collections import Counter
    from os.path import commonprefix

    tok, native_tokens = _response_tokenizer(tokenizer)
    if "[INST]" in native_tokens and "[/INST]" in native_tokens:
        return "[INST]", "[/INST]"
    render_tok = tokenizer if getattr(tokenizer, "chat_template", None) is not None else tok

    # Sentinels survive Jinja |trim and never collide with real tokens
    U, A = "⁠USERPROBE7q⁠", "⁠ASSTPROBE4z⁠"
    render = lambda msgs, gen: render_tok.apply_chat_template(msgs, tokenize = False, add_generation_prompt = gen)
    starts = lambda text, n: [m.start() for m in re.finditer(re.escape(n), text)]
    ends   = lambda text, n: [m.end()   for m in re.finditer(re.escape(n), text)]
    eos = getattr(tok, "eos_token", "") or ""
    bos = getattr(tok, "bos_token", "") or ""
    try:    added = set(tok.get_added_vocab().keys())
    except Exception: added = set()
    # An empty string would make strip_shared loop forever, and None would break sorting by len.
    specials = sorted({str(s) for s in (set(getattr(tok, "all_special_tokens", []) or []) | added) if s}, key = len, reverse = True)

    def strip_lead(s, *prefixes):
        changed = True
        while changed:
            changed = False
            for p in prefixes:
                if p and s.startswith(p): s, changed = s[len(p):], True
        return s

    def strip_shared(a, b):
        # Drop leading special-tokens/whitespace common to both until roles differ
        while True:
            wa, wb = re.match(r"\s+", a), re.match(r"\s+", b)
            if wa and wb and wa.group() == wb.group():
                a, b = a[wa.end():], b[wb.end():]
                continue
            t = next((s for s in specials if a.startswith(s)), None)
            if t and b.startswith(t):
                a, b = a[len(t):], b[len(t):]
                continue
            break
        return a, b

    def gap_mode(from_ends, to_starts):
        # Most common text between adjacent content blocks
        out = []
        for e in from_ends:
            nxt = [s for s in to_starts if s >= e]
            if nxt: out.append(full[e : min(nxt)])
        return Counter(out).most_common(1)[0][0] if out else ""

    _str, _lst = (lambda s: s), (lambda s: [{"type": "text", "text": s}])
    def _convo(uwrap, awrap):
        return [{"role": "user", "content": uwrap(U)}, {"role": "assistant", "content": awrap(A)}] * 3
    uwrap, awrap, full = None, None, ""
    for _uw, _aw in ((_str, _str), (_lst, _lst), (_lst, _str)):
        try: rendered = render(_convo(_uw, _aw), False)
        except Exception: continue
        if starts(rendered, U) and starts(rendered, A):
            uwrap, awrap, full = _uw, _aw, rendered; break
    if uwrap is None:
        if getattr(render_tok, "chat_template", None) is None:
            raise ValueError("Unsloth: No chat_template to auto-detect from - pass instruction_part and response_part.")
        raise ValueError("Unsloth: Could not auto-detect chat template structure - pass instruction_part and response_part.")
    convo = _convo(uwrap, awrap)
    instr_gap = gap_mode(ends(full, A), starts(full, U))
    resp_gap  = gap_mode(ends(full, U), starts(full, A))

    # If add_generation_prompt is a no-op, force an empty header, or a shared tail like [/INST] is taken as one.
    end_user = convo[:-1]
    tail = lambda s: s[s.rfind(U) + len(U):] if U in s else ""
    _gen_on, _gen_off = render(end_user, True), render(end_user, False)
    asst_header = "" if _gen_on == _gen_off else strip_shared(tail(_gen_on), tail(_gen_off))[0]
    # A plain-text turn terminator (Apriel "<|end|>") survives strip_shared and would be glued onto the header.
    if asst_header and tail(_gen_off) and tail(_gen_on).startswith(tail(_gen_off)) and \
        tail(_gen_on)[len(tail(_gen_off)):].strip():
        asst_header = tail(_gen_on)[len(tail(_gen_off)):]
    user_term = tail(_gen_off)
    _rest = user_term
    while _rest:
        _t = next((s for s in specials if _rest.startswith(s)), None) or \
             (re.match(r"\s+", _rest) and re.match(r"\s+", _rest).group())
        if not _t: break
        _rest = _rest[len(_t):]
    if _rest: user_term = ""

    if asst_header and resp_gap.endswith(asst_header) and len(asst_header) < len(resp_gap):
        # Header template (Llama/Gemma/Qwen/Phi-4): terminator is the resp_gap prefix
        response_part, instruction_part = asst_header, strip_lead(instr_gap, resp_gap[:-len(asst_header)])
    elif asst_header and asst_header == resp_gap:
        # Terminator leaked into the gen-diff (Phi-3): strip eos from the instruction marker so it stays trainable.
        response_part, instruction_part = strip_shared(asst_header, instr_gap)
        instruction_part = strip_lead(instruction_part, " ", "\t", eos, bos)
    else:
        # Drop end tokens shared by both gaps, but keep newlines: a bare marker could match inside message content.
        _p = -1
        if asst_header:
            _q = 0
            while _q < len(resp_gap):
                _r = resp_gap[_q:]
                if _q and (_r.startswith(asst_header) or asst_header.startswith(_r)) and \
                    any(s in _r for s in specials):
                    _p = _q; break
                _t = next((s for s in specials if _r.startswith(s)), None) or \
                     (re.match(r"\s+", _r) and re.match(r"\s+", _r).group())
                if not _t: break
                _q += len(_t)
        _lead = resp_gap[:_p] if _p > 0 else ""
        if _lead and instr_gap.startswith(_lead) and any(s in _lead for s in specials):
            resp_gap, instr_gap = resp_gap[_p:], instr_gap[_p:]
        elif not asst_header:
            _open = strip_lead(full, bos).lstrip()
            _open = next((s for s in specials if _open.startswith(s)), None)
            while True:
                _t = next((s for s in specials if resp_gap.startswith(s)), None)
                if not _t or _t == _open or not instr_gap.startswith(_t): break
                if len(_t) >= len(resp_gap) or len(_t) >= len(instr_gap): break
                resp_gap, instr_gap = resp_gap[len(_t):], instr_gap[len(_t):]
        response_part    = strip_lead(resp_gap, " ", "\t", eos, bos)
        instruction_part = strip_lead(instr_gap, " ", "\t", eos, bos)
        # bos can itself open every user turn (Hunyuan "<|eos|><|startoftext|>"): keep it then.
        if not instruction_part.strip():
            instruction_part = strip_lead(instr_gap, " ", "\t", eos)

    _first_user = full[:full.find(U)]
    # GLM-4-0414 uses EOS to open even the first user turn.
    if eos and not instruction_part.strip():
        marker = instr_gap.lstrip(" \t")
        if marker.startswith(eos) and _first_user.endswith(marker):
            instruction_part = marker
    suffix = full[full.rfind(A) + len(A):]
    if suffix.strip() and instr_gap.startswith(suffix):
        user_header = instr_gap[len(suffix):]
        if user_header.strip() and _first_user.endswith(user_header) and instruction_part.endswith(user_header) and \
            (any(user_header.startswith(s) for s in specials) or suffix[-1].isspace()):
            instruction_part = user_header
    _k = 0
    while _k < len(instruction_part):
        _rem = instruction_part[_k:]
        if _first_user.endswith(_rem) and any(s in _rem for s in specials):
            # Only drop runs holding an end token; a bare leading newline is an anchor.
            if _k and any(s in instruction_part[:_k] for s in specials): instruction_part = _rem
            break
        _t = next((s for s in specials if _rem.startswith(s)), None) or \
             (re.match(r"\s+", _rem) and re.match(r"\s+", _rem).group())
        if not _t: break
        _k += len(_t)

    # Command A Vision puts an image token inside the turn terminator.
    if user_term and response_part.startswith(user_term) and len(user_term) < len(response_part):
        try:
            with_image = render([
                {"role": "user", "content": [{"type": "text", "text": U}, {"type": "image"}]},
                {"role": "assistant", "content": awrap(A)},
            ], False)
            if response_part not in with_image and response_part[len(user_term):] in with_image:
                response_part = response_part[len(user_term):]
                instruction_part = strip_lead(instruction_part, user_term)
        except Exception:
            pass

    mt = re.search(r"<([^\s/>]+)>\s*</\1>\s*$", response_part) or \
         re.search(r"</([^\s/>]+)>\s*$", response_part)
    if mt and mt.start() > 0:
        tag = mt.group(1)
        scaffold = response_part[mt.start():]
        header = response_part[:mt.start()]
        opener = f"<{tag}>"
        for i, reasoned in enumerate((
            {"content": awrap(f"<{tag}>rZ9</{tag}>{A}")},
            {"content": awrap(A), "reasoning_content": "rZ9"},
            {"content": awrap(A), "reasoning": "rZ9"},
        )):
            try:
                filled = render([{"role": "user", "content": uwrap(U)}, {"role": "assistant", **reasoned}], False)
            except Exception:
                continue
            pos = filled.rfind(header)
            after = filled[pos + len(header):] if pos != -1 else ""
            if pos == -1 or (i and "rZ9" not in after) or after.startswith(scaffold):
                continue
            response_part = header
            # Keep the prefilled opener only if every assistant turn opens with it (Qwen3-Thinking drops it from history).
            if i and scaffold.startswith(opener):
                try:
                    many = render([{"role": "user", "content": uwrap(U)}, {"role": "assistant", **reasoned}] * 3, False)
                    if all(t.count(header) == 3 and all(t.startswith(opener, s + len(header)) for s in starts(t, header))
                           for t in (full, many)):
                        response_part = header + opener
                except Exception:
                    pass
            break

    # Last assistant header may differ (ERNIE-4.5-Thinking <think></think>): use the shared prefix.
    _a_starts = starts(full, A)
    _resp_gaps = [full[e : min(s for s in _a_starts if s >= e)] for e in ends(full, U) if any(s >= e for s in _a_starts)]
    _off = resp_gap.find(response_part) if response_part else -1
    if _resp_gaps and _off != -1 and response_part not in _resp_gaps[-1] and _resp_gaps[-1].startswith(resp_gap[:_off]):
        a_, b_ = resp_gap[_off:], _resp_gaps[-1][_off:]
        k = 0
        while k < min(len(a_), len(b_)) and a_[k] == b_[k]:
            k += 1
        while k > 0 and not a_[k - 1].isspace() and not any(a_[:k].endswith(s) for s in specials):
            k -= 1
        shared = a_[:k]
        if shared.strip() and shared not in instr_gap and all(shared in g for g in _resp_gaps):
            response_part = shared

    if asst_header and tail(_gen_off) and response_part.startswith(tail(_gen_off) + asst_header) and \
        any(asst_header.startswith(s) for s in specials) and not instruction_part.startswith(asst_header):
        response_part = asst_header
    elif asst_header and not response_part.startswith(asst_header):
        shared = commonprefix((response_part, asst_header))
        cut = max((shared.rfind(s) + len(s) for s in specials if s in shared), default = 0)
        if cut and not instruction_part.startswith(shared[:cut]):
            asst_header = shared[:cut]
        elif response_part.endswith(asst_header) and any(asst_header.startswith(s) for s in specials) and \
            not instruction_part.startswith(asst_header):
            response_part = asst_header

    if response_part != asst_header and response_part.startswith(asst_header) and "<|channel|>" not in response_part \
        and not getattr(_validating_parts, "on", False):
        _fn, _orig_response = "fnPROBE8w", response_part
        try:
            _call = render_tok.apply_chat_template(
                [{"role": "user", "content": uwrap(U)},
                 {"role": "assistant", "content": "",
                  "tool_calls": [{"type": "function", "function": {"name": _fn, "arguments": {}}}]}],
                tools = [{"type": "function", "function": {
                    "name": _fn, "description": "Probe.", "parameters": {"type": "object", "properties": {}}}}],
                tokenize = False,
            )
            _call = _call[_call.rfind(U) + len(U):]
            _before = _call[:_call.find(_fn)] if _fn in _call else ""
            # Inkling v1 renders an empty text message before the call.
            if asst_header and asst_header in _before: _before = _before[_before.rfind(asst_header):]
            if _before and response_part not in _before:
                # A special token shared with the user marker separates turns only when that marker starts with it.
                _instr = instruction_part.lstrip()
                _R, _TN, _S = "⁠RESULTPROBE5m⁠", "⁠TOOLNAMEPROBE2x⁠", "⁠SYSTEMPROBE7q⁠"
                _full = ""
                # Templates that check a result's name against its call get the call's name instead.
                for _sys, _name, _rw in [(a, b, c) for c in (_str, _lst) for a, b in
                                         ((True, _TN), (True, _fn), (False, _TN), (False, _fn))]:
                    try:
                        _full = render_tok.apply_chat_template(
                            ([{"role": "system", "content": uwrap(_S)}] if _sys else []) +
                            [{"role": "user", "content": uwrap(U)},
                             {"role": "assistant", "content": "", "tool_calls": [
                                 {"type": "function", "id": "call0", "function": {"name": _fn, "arguments": {}}}]},
                             {"role": "tool", "tool_call_id": "call0", "name": _name, "content": _rw(_R)},
                             {"role": "assistant", "content": awrap(A)}, {"role": "user", "content": uwrap(U)}],
                            tools = [{"type": "function", "function": {
                                "name": _fn, "description": "Probe.", "parameters": {"type": "object", "properties": {}}}}],
                            tokenize = False,
                        )
                        if all(x in _full for x in (U, _R, A)) and \
                            (not _sys or (_S in _full and not _full[:_full.find(_S)].endswith(_orig_response))): break
                        _full = ""
                    except Exception:
                        continue
                def _opens_other(m):
                    for i in starts(_full, m):
                        nxt = [(p, x) for x in (U, _R, _TN, _S, A, _fn) for p in [_full.find(x, i + len(m))] if p != -1]
                        if nxt and min(nxt)[1] in (U, _R, _TN, _S): return True
                    return False
                def _distinct(m):
                    m = m.lstrip()
                    lead = next((t for t in specials if m.startswith(t)), None)
                    return not _instr.startswith(m) and not _opens_other(m) and \
                        (lead is None or not _instr.startswith(lead) or instruction_part.startswith(lead))
                # Plain text ("Assistant:") cannot tell a real turn from typed text: keep a special-token anchor.
                if asst_header and _before.startswith(asst_header) and _distinct(asst_header) and \
                    any(t in asst_header for t in specials):
                    response_part = asst_header
                else:
                    _k = max((k for k in range(1, len(response_part))
                              if response_part[:k] in _before and
                              any(response_part[:k].endswith(s) for s in specials) and
                              _distinct(response_part[:k])), default = 0)
                    if _k: response_part = response_part[:_k]
                if response_part != _orig_response:
                    try:
                        _validating_parts.on = True
                        _ids = tok(_full, add_special_tokens = False).input_ids
                        _mask = train_on_responses_only(
                            None, instruction_part = strip_lead(instruction_part, " ", "\t").rstrip(" \t"),
                            response_part = strip_lead(response_part, " ", "\t").rstrip(" \t"),
                            tokenizer = tokenizer, return_function = True,
                        )
                        _labels = _mask({"input_ids": [_ids]})["labels"][0]
                        _kept = tok.decode([i for i, l in zip(_ids, _labels) if l != -100])
                        if not _full or A not in _kept or any(x in _kept for x in (U, _R, _TN, _S)):
                            response_part = _orig_response
                    except Exception:
                        response_part = _orig_response
                    finally:
                        _validating_parts.on = False
        except Exception:
            response_part = _orig_response
        if response_part.strip() != _orig_response.strip():
            key = getattr(render_tok, "chat_template", None) or type(render_tok)
            _SHORTENED_MARKERS[(str(key), response_part.strip())] = _orig_response

    # Do not strip bos here: it can double as the turn opener (SmolLM2 bos == <|im_start|>).
    instruction_part = strip_lead(instruction_part, " ", "\t").rstrip(" \t")
    response_part    = strip_lead(response_part, " ", "\t").rstrip(" \t")
    if not instruction_part or not response_part:
        raise ValueError("Unsloth: Auto-detection produced an empty marker - pass instruction_part and response_part.")

    probe_ids = tok(full, add_special_tokens = False).input_ids
    if _contextual is not None: _contextual[None] = full[full.find(A):]
    def count_matches(core):
        if not core: return 0
        return sum(probe_ids[i : i + len(core)] == core for i in range(len(probe_ids) - len(core) + 1))
    def validate(part, part_name):
        counts = []
        for cand in (part, " " + part, "\n" + part):
            n = count_matches(_find_common_token_ids(cand, tok, True)[0])
            if n >= 2: return cand
            counts.append((cand, n))
        # SentencePiece may fuse a dummy space into the first piece only at text start.
        prefix = tok("\n", add_special_tokens = False).input_ids
        joined = tok("\n" + part, add_special_tokens = False).input_ids
        core = joined[len(prefix):]
        if joined[:len(prefix)] == prefix and count_matches(core) >= 2:
            if _contextual is not None:
                _contextual[part] = (core, [], [])
            return part
        for cand, n in counts[:2]:
            if n >= 1: return cand
        raise ValueError(f"Unsloth: Could not reliably auto-detect {part_name} (detected {repr(part)}) - pass instruction_part and response_part.")
    return validate(instruction_part, "instruction_part"), validate(response_part, "response_part")
pass


def _model_forward_parameter_names(model):
    """Named parameters of `model.forward`, walking through wrappers whose own forward hides the signature."""
    import inspect as _inspect
    names = set()
    for _ in range(6):
        if model is None: break
        forward = getattr(model, "forward", None)
        if forward is not None:
            try:
                names.update(
                    name for name, p in _inspect.signature(forward).parameters.items()
                    if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
                )
            except (TypeError, ValueError): pass
        unwrap = getattr(model, "get_base_model", None)
        nxt = None
        if callable(unwrap):
            try: nxt = unwrap()
            except Exception: nxt = None
        if nxt is None or nxt is model:
            nxt = getattr(model, "_orig_mod", None) or getattr(model, "base_model", None)
        model = None if nxt is model else nxt
    names.discard("self")
    return names


def _labels_are_token_level(dataset, sample):
    """True / False / None (cannot tell). A null first row must not make a token-level column look absent."""
    features = getattr(dataset, "features", None)
    feature = None
    try:
        if features is not None: feature = features["labels"]
    except (KeyError, TypeError): feature = None
    if feature is not None:
        if isinstance(feature, (list, tuple)) or hasattr(feature, "feature"): return True
        if type(feature).__name__ in ("Value", "ClassLabel"): return False
        return None  # Unknown feature: ambiguous, so the caller keeps the column.
    # No usable features: an in-memory dict-of-lists, or an IterableDataset.
    value = sample.get("labels") if isinstance(sample, dict) else None
    if value is None:
        # Capped so a streaming or huge split is not walked whole.
        try:
            for i, row in enumerate(dataset):
                if i >= 100: break
                if not isinstance(row, dict): break
                value = row.get("labels")
                if value is not None: break
        except Exception: value = None
    if value is None: return None
    # A string/bytes labels value is a class name, never supervision.
    if isinstance(value, (str, bytes)): return False
    try:
        len(value)
        return True
    except TypeError:
        return False


def _case_variants(trainer, keys):
    """Fixed case variants cover a later split that arrives after the signature is already cached."""
    found = set(keys)
    for key in keys:
        found.update((key.upper(), key.title(), key[:1].upper() + key[1:]))
    lowered = {k.lower() for k in keys}
    splits = [getattr(trainer, "train_dataset", None), getattr(trainer, "eval_dataset", None)]
    while splits:
        split = splits.pop()
        if isinstance(split, dict):
            splits.extend(split.values())
            continue
        try: names = getattr(split, "column_names", None) or ()
        except Exception: continue
        if isinstance(names, dict): names = [n for v in names.values() for n in v or ()]
        found.update(n for n in names if isinstance(n, str) and n.lower() in lowered)
    return found


def _configured_label_names(trainer):
    """Read the resolved `trainer.label_names` too: TRL's RewardTrainer sets it directly, not through args."""
    names = set()
    for source in (getattr(getattr(trainer, "args", None), "label_names", None),
                   getattr(trainer, "label_names", None)):
        try: names.update(n for n in source or () if isinstance(n, str))
        except TypeError: pass
    return names


def _keep_media_columns(trainer, keys):
    """Stop `remove_unused_columns` stripping media before the collator sees it."""
    try:
        existing = getattr(trainer, "_signature_columns", None)
        names = sorted(k for k in _case_variants(
            trainer, {k for k in keys if isinstance(k, str)}))
        if existing is None:
            # Seeding stops Trainer deriving the signature, so add forward's parameters. Leave out `index`, as HF does.
            declared = _model_forward_parameter_names(getattr(trainer, "model", None))
            # Supervision may be consumed by `compute_loss` without being declared by `forward`.
            declared |= _configured_label_names(trainer)
            trainer._signature_columns = sorted(set(names) | declared | {
                "label", "label_ids", "input_ids", "attention_mask",
                "labels", "completion_mask", "assistant_masks", "token_type_ids",
            })
        else:
            trainer._signature_columns = list(existing) + [
                n for n in names if n not in existing]
    except Exception:
        pass


# Missing suffixes train VLM rows as text silently; include modern (.avif) and older spellings.
_MEDIA_SUFFIXES = (
    ".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".apng", ".gif", ".bmp", ".dib",
    ".webp", ".avif", ".tif", ".tiff", ".svg", ".heic", ".heif", ".heics",
    ".jp2", ".j2k", ".jxl", ".ppm", ".pgm", ".pnm", ".pbm",
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".mpg", ".mpeg", ".m4v",
    ".ogv", ".3gp", ".3g2", ".wmv", ".flv", ".m2ts", ".mts",
    ".wav", ".mp3", ".flac", ".ogg", ".oga", ".m4a", ".aac", ".opus",
    ".wma", ".aiff", ".aif", ".aifc", ".amr", ".mka", ".weba",
)

def _looks_like_media_value(value, _depth = 0):
    """True if a string, or any string in a nested list, names a media file by extension or data URI."""
    if isinstance(value, (list, tuple)):
        return _depth < 4 and \
            any(_looks_like_media_value(v, _depth + 1) for v in value)
    if not isinstance(value, str): return False
    text = value.strip().lower()
    if text.startswith(("data:image/", "data:video/", "data:audio/")): return True
    for sep in ("?", "#"):
        text = text.split(sep, 1)[0]
    return text.endswith(_MEDIA_SUFFIXES)


# Raw text companions the vision collator reads; an image alone leaves nothing to tokenize.
_RAW_TEXT_COMPANION_COLUMNS = frozenset((
    "text", "texts", "prompt", "prompts", "question", "questions",
    "caption", "captions", "instruction", "instructions", "input", "inputs",
    "query", "queries", "answer", "answers", "output", "outputs",
    "completion", "completions", "response", "responses", "content",
))


def _holds_raw_text(value, _depth = 0):
    """A string, or a nest of them, that no collator can stack into a tensor."""
    if isinstance(value, str): return True
    if isinstance(value, (list, tuple)):
        return _depth < 4 and any(_holds_raw_text(v, _depth + 1) for v in value)
    if isinstance(value, dict):
        return _depth < 4 and any(_holds_raw_text(v, _depth + 1) for v in value.values())
    return False


class _MediaAwareCollator:
    """Chooses the collator per batch, as later splits may hold media. Module level so `spawn` workers can pickle it."""
    def __init__(self, text, media, media_keys, ambiguous_keys = (),
                 companion_keys = ()):
        self.text = text
        self.media = media
        # Kept for the media collator, stripped on the text path; lowercased because _keep tests key.lower().
        self.companion_keys = frozenset(
            k.lower() if isinstance(k, str) else k for k in companion_keys)
        # Ambiguous keys are judged by value, since folding matches url by name alone.
        self.ambiguous_keys = frozenset(ambiguous_keys)
        self.media_keys = frozenset(media_keys) - self.ambiguous_keys

    # Images sit in typed content parts, so conversation columns route to the media collator.
    _CONVERSATION_KEYS = frozenset((
        "messages", "conversations", "conversation", "chat",
    ))

    def _has_media(self, features):
        for feature in features or ():
            keys = feature.keys() if isinstance(feature, dict) else ()
            for k in keys:
                if not isinstance(k, str): continue
                lowered = k.lower()
                if lowered in self.ambiguous_keys:
                    if _looks_like_media_value(feature.get(k)): return True
                    continue
                if lowered in self.media_keys: return True
                if lowered in self._CONVERSATION_KEYS and \
                    isinstance(feature.get(k), (list, tuple)): return True
        return False

    def __call__(self, features):
        if self._has_media(features):
            return self.media(features)
        # Media-only columns are dropped from text batches; ambiguous or companion names only when they hold raw text.
        maybe = self.ambiguous_keys | self.companion_keys
        def _keep(key, value):
            if not isinstance(key, str): return True
            lower = key.lower()
            if lower in self.media_keys: return False
            return not (lower in maybe and _holds_raw_text(value))
        stripped = [
            {k: v for k, v in f.items() if _keep(k, v)}
            if isinstance(f, dict) else f
            for f in features or ()
        ]
        return self.text(stripped)

    def __getattr__(self, attribute):
        # Only for undefined names; text is set in __init__, so this cannot recurse.
        if attribute.startswith("__"): raise AttributeError(attribute)
        return getattr(self.__dict__["text"], attribute)
pass


def is_trl_padding_free_collator(collator):
    """Whether this is TRL's padding-free collator, matched by MRO name because TRL is optional at runtime."""
    return bool(getattr(collator, "padding_free", False)) and any(
        cls.__name__ == "DataCollatorForLanguageModeling" and cls.__module__.startswith("trl.")
        for cls in type(collator).__mro__
    )
pass


# Formats whose rows hand back the stored integers unchanged; anything else uses the per-row scan.
_ARROW_LABEL_SCAN_FORMATS = (None, "python", "numpy", "np", "torch", "pt")

def _any_per_row(flags, offsets):
    import numpy as np
    rows = np.zeros(len(offsets) - 1, dtype = bool)
    # reduceat over non-empty rows only: an empty segment would return its start element.
    nonempty = offsets[1:] != offsets[:-1]
    if flags.size:
        rows[nonempty] = np.logical_or.reduceat(flags, offsets[:-1][nonempty])
    return rows
pass


def _fully_masked_rows_from_arrow(dataset, batch_size = 10_000):
    """Fully masked `labels` row indices via Arrow, or None when the column needs the per-row scan."""
    try:
        import numpy as np
        import pyarrow as pa
        fmt = getattr(dataset, "format", None)
        if not isinstance(fmt, dict) or fmt.get("type") not in _ARROW_LABEL_SCAN_FORMATS: return None
        shown = fmt.get("columns")
        if shown is not None and "labels" not in shown and not fmt.get("output_all_columns", False):
            return None
        dropped = []
        start = 0
        for table in dataset.select_columns(["labels"]).with_format("arrow").iter(batch_size = batch_size):
            column = table.column("labels")
            n = len(column)
            if n == 0: continue
            column = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
            if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)): return None
            if not pa.types.is_signed_integer(column.type.value_type): return None
            values = column.values
            if values.null_count: return None
            offsets = np.asarray(column.offsets, dtype = np.int64)
            first, last = int(offsets[0]), int(offsets[-1])
            kept = np.asarray(values.slice(first, last - first)) != -100
            masked = ~_any_per_row(kept, offsets - first)
            if column.null_count:
                masked &= np.asarray(column.is_valid())
            dropped.extend((np.flatnonzero(masked) + start).tolist())
            start += n
        return dropped
    except Exception:
        return None
pass


class _KeepUnlistedRows:
    # A class so it pickles to num_proc workers.
    def __init__(self, dropped):
        self.dropped = frozenset(dropped)

    def __call__(self, batch, indices):
        dropped = self.dropped
        return [index not in dropped for index in indices]
pass


_LEFT_OUT = "_unsloth_left_out"  # per row: (answers left out, no reasoning and not cut, cut by max_length before any reasoning)
_told_lost_reasoning = []

def _tell_lost_reasoning(counts, where = "", cut = 0):
    answers, rows = sum(counts), sum(1 for count in counts if count)
    if not answers and not cut: return
    _told_lost_reasoning.append(True)
    cut = f" and {cut:,} row{'s' * (cut != 1)} that max_length cuts before any reasoning" if cut else ""
    print(
        f"Unsloth: {answers:,} earlier answer{'s' * (answers != 1)} in {rows:,} row{'s' * (rows != 1)}{where}{cut} will not be trained: "
        "the chat template removed their reasoning, so they would teach the model to answer without it. To train every answer, "
        "give each one its own row that ends there, or set the environment variable UNSLOTH_TRAIN_ALL_ANSWERS=1 to train them as they are."
    )
pass


def _rows_holding(dataset, pair):
    import numpy as np
    first, second = pair
    try:
        rows = 0
        for table in dataset.select_columns("input_ids").with_format("arrow").iter(batch_size = 1000):
            for column in table["input_ids"].chunks:
                ids, ends = column.flatten().to_numpy(), np.cumsum(column.value_lengths().to_numpy())
                at = np.flatnonzero((ids[:-1] == first) & (ids[1:] == second))
                row = np.searchsorted(ends, at, side = "right")
                rows += len(np.unique(row[at + 1 < ends[row]]))
        return rows
    except Exception:
        return 0
pass


class _ResponseMasker:
    """Pickles as its arguments and rebuilds the masking closure on load, for spawn DataLoader workers."""

    def __init__(self, function, arguments, finds_lost_reasoning = False, packing = False):
        self.function = function
        self.arguments = arguments
        self.packing = packing
        self.finds_lost_reasoning = finds_lost_reasoning
        # Only a row holding this text can have answers left out.
        self.reasoning_opener = None
        self.response_part = None

    def __call__(self, *args, **kwargs):
        return self.function(*args, **kwargs)

    def __reduce__(self):
        return (_rebuild_response_masker, (self.arguments, self.packing))
pass


def _rebuild_response_masker(arguments, packing = False):
    trainer = _SimpleNamespace(args = _SimpleNamespace(packing = True)) if packing else None
    _validating_parts.quiet = True
    try: return train_on_responses_only(trainer, **arguments)
    finally: _validating_parts.quiet = False
pass


@_contextlib.contextmanager
def rank_zero_first(dataset):
    """If file-backed, rank 0 runs first so other ranks load its cache; it reaches the barrier even on error."""
    try:
        import torch.distributed as dist
        active = (
            dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
            and bool(getattr(dataset, "cache_files", None))
        )
    except Exception:
        active = False
    if not active:
        yield
        return
    is_main = dist.get_rank() == 0
    if not is_main:
        dist.barrier()
    try:
        yield
    finally:
        if is_main:
            dist.barrier()
pass


def rank_zero_first_prepare(prepare):
    if getattr(prepare, "_unsloth_rank_zero_first", False):
        return prepare

    @_functools.wraps(prepare)
    def prepare_rank_zero_first(*args, **kwargs):
        dataset = args[0] if args else kwargs.get("dataset")
        with rank_zero_first(dataset):
            return prepare(*args, **kwargs)

    prepare_rank_zero_first._unsloth_rank_zero_first = True
    return prepare_rank_zero_first
pass


_FORGED_PROBE_CHATS = (
    [
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "reasoning_content": "Thinking it over", "content": "Hello friend"},
        {"role": "user", "content": "And again"},
        {"role": "assistant", "content": "Sure thing"},
    ],
    [
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "reasoning": "Thinking it over", "content": "Hello friend"},
        {"role": "user", "content": "And again"},
        {"role": "assistant", "content": "Sure thing"},
    ],
    [
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "Hello friend"},
        {"role": "user", "content": "And again"},
        {"role": "assistant", "content": "Sure thing"},
    ],
    [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "Hello friend"},
        {"role": "user", "content": "And again"},
        {"role": "assistant", "content": "Sure thing"},
    ],
    [
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "Hello friend"},
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "And again"},
        {"role": "assistant", "content": "Sure thing"},
    ],
)
_FORGED_PROBE_TOOLS = [{"type": "function", "function": {
    "name": "get_time", "description": "Current time",
    "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}, "required": ["zone"]},
}}]
_FORGED_PROBE_CALL = {"role": "assistant", "content": "", "tool_calls": [{
    "type": "function", "id": "call00001", "function": {"name": "get_time", "arguments": {"zone": "UTC"}},
}]}
# Tool turns show which plain added tokens a template puts before a turn.
_FORGED_PROBE_TOOL_CHATS = (
    [{"role": "user", "content": "Hi there"}, _FORGED_PROBE_CALL, {"role": "user", "content": "And again"},
     {"role": "assistant", "content": "Sure thing"}],
    [{"role": "user", "content": "Hi there"}, _FORGED_PROBE_CALL,
     {"role": "tool", "tool_call_id": "call00001", "name": "get_time", "content": "noon"},
     {"role": "assistant", "content": "Sure thing"}, {"role": "user", "content": "And again"},
     {"role": "assistant", "content": "Sure thing"}],
)

def _forged_marker_rule(processor, tokenizer, special_ids, added_tokens, candidates, stop_ids, header_ids = (), role_stops = ()):
    """Returns (openers, anchor ids, filler id); a marker's own header tokens start message text, so anchor nothing."""
    try:
        anchors = set(special_ids) - (set(header_ids) - set(candidates))
        # Media delimiters sit inside a message, never right before a turn.
        anchors -= {i for i, t in added_tokens.items() if any(
            k in str(getattr(t, "content", "")).lower() for k in ("image", "vision", "video", "audio"))}
        # Role stops can be plain added tokens (Phi-4-mini "<|tool|>"), so they count as openers too.
        openers = {i for i in candidates if i is not None and (i in special_ids or i in role_stops)}
        render_tok = processor if getattr(processor, "chat_template", None) is not None else tokenizer
        if not openers or getattr(render_tok, "chat_template", None) is None: return (), frozenset(), None
        filler = next((i for i in tokenizer(" .", add_special_tokens = False).input_ids[::-1]
                       if i not in anchors and i not in stop_ids), None)
        if filler is None: return (), frozenset(), None
        rows, scaffold_rows, rendered = [], [], 0
        for chat in _FORGED_PROBE_CHATS + _FORGED_PROBE_TOOL_CHATS:
            kwargs = {} if chat in _FORGED_PROBE_CHATS else {"tools": _FORGED_PROBE_TOOLS}
            text = None
            # Some processors want structured user (or all) content.
            for roles in ((), ("user",), ("user", "system", "assistant", "tool")):
                shaped = [{**m, "content": [{"type": "text", "text": m["content"]}]}
                          if m["role"] in roles and isinstance(m.get("content"), str) and m["content"] else m for m in chat]
                try:
                    text = render_tok.apply_chat_template(shaped, tokenize = False, **kwargs)
                    break
                except Exception:
                    continue
            if not isinstance(text, str): continue
            row = list(tokenizer(text, add_special_tokens = False).input_ids)
            # A part opener right after unclosed reasoning is no turn boundary.
            (scaffold_rows if any("reasoning_content" in m or "reasoning" in m for m in chat) else rows).append(row)
            rendered += chat in _FORGED_PROBE_CHATS
        def before(row, i):
            k = i - 1
            while k >= 0 and row[k] not in anchors and not tokenizer.decode([row[k]]).strip(): k -= 1
            return k
        # Content-type scaffold anchors nothing unless a template also puts it right before an opener.
        def after(row, i):
            k = i + 1
            while k < len(row) and not tokenizer.decode([row[k]]).strip(): k += 1
            return k
        scaffold, precedes = set(), set()
        for row in rows + scaffold_rows:
            for i, token in enumerate(row):
                if token in openers:
                    if (k := after(row, i)) < len(row): scaffold.add(row[k])
                    if (k := before(row, i)) >= 0: precedes.add(row[k])
        anchors -= scaffold - precedes - openers - set(candidates)
        for row in rows:
            for i, token in enumerate(row):
                if token in openers and (k := before(row, i)) >= 0 and \
                    row[k] in added_tokens and row[k] not in openers:
                    anchors.add(row[k])
        for row in rows:
            for i, token in enumerate(row):
                if token in openers and (k := before(row, i)) >= 0 and row[k] not in anchors:
                    openers.discard(token)
        if not rendered or not openers: return (), frozenset(), None
        # A checked opener never follows another; a rejected one (Mistral's "[/INST]") still opens a turn.
        return tuple(sorted(openers)), frozenset(anchors - openers), filler
    except Exception:
        return (), frozenset(), None
pass


def train_on_responses_only(
    trainer,
    instruction_part  = None,
    response_part     = None,
    force_match       = True,
    tokenizer         = None,
    return_function   = False,
    num_proc          = None,
    last_response_only = False,
    mask_out_tokens   = None,  # e.g. ["</think>"] - also mask these inside kept responses
):
    """Mask instruction labels to -100; multi-token mask_out_tokens match only if they tokenize the same in context.

    Qwen3, GLM-4.5 and Gemma 4 templates keep the reasoning only after the last question of a chat. In a chat that reasons,
    the answers before it are not trained: they would teach the model to answer without reasoning. To train every answer, give
    each one its own row that ends there. UNSLOTH_TRAIN_ALL_ANSWERS=1 (environment variable) trains them as they are.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    _auto_parts = False
    contextual = {}
    final_spaces = {}
    if trainer is not None:
        try:
            from unsloth_zoo.mlx.trainer import (
                MLXTrainer,
                train_on_responses_only as _mlx_train_on_responses_only,
            )
        except ImportError:
            MLXTrainer = None
        if MLXTrainer is not None and isinstance(trainer, MLXTrainer):
            return _mlx_train_on_responses_only(
                trainer,
                instruction_part=instruction_part,
                response_part=response_part,
                force_match=force_match,
                tokenizer=tokenizer,
                return_function=return_function,
                num_proc=num_proc,
                last_response_only=last_response_only,
                mask_out_tokens=mask_out_tokens,
            )

    if tokenizer is None and trainer is not None:
        tokenizer = trainer.processing_class if hasattr(trainer, "processing_class") else trainer.tokenizer
    # Kept as given, before auto-detection: a pickled masker is rebuilt from these.
    _given_instruction_part, _given_response_part = instruction_part, response_part
    # Keep the original object: a chat template may live only on the VLM processor.
    processor = tokenizer
    tokenizer, native_tokens = _response_tokenizer(processor)
    _internal = (getattr(_validating_parts, "on", False) or getattr(_validating_parts, "override", False)) and \
        instruction_part is not None and response_part is not None
    if  _internal or not hasattr(tokenizer, "_unsloth_input_part") or \
        not hasattr(tokenizer, "_unsloth_output_part"):

        if instruction_part is None and response_part is None:
            instruction_part, response_part = get_chat_template_parts(processor, _contextual = contextual)
            _auto_parts = True
            print(f"Unsloth: Auto-detected instruction_part = {repr(instruction_part)} and response_part = {repr(response_part)}")
        elif instruction_part is None or response_part is None:
            raise ValueError("Unsloth: Give both instruction_part and response_part, or neither to auto-detect!")
        pass
    elif (instruction_part is not None or response_part is not None) and \
        (hasattr(tokenizer, "_unsloth_input_part") or hasattr(tokenizer, "_unsloth_output_part")):

        raise ValueError("Unsloth: Your tokenizer already has instruction and response parts set - do not give custom ones!")
    else:
        instruction_part = tokenizer._unsloth_input_part
        response_part    = tokenizer._unsloth_output_part
    pass

    _detected_parts = _adopted = False
    reasoning_header = []
    if not _auto_parts and not getattr(_validating_parts, "on", False):
        try:
            _seen = {}
            _detected = get_chat_template_parts(processor, _contextual = _seen)
            _detected_parts = (_detected[0].strip(), _detected[1].strip()) == (instruction_part.strip(), response_part.strip())
            if _detected_parts and force_match and not native_tokens:
                _probe_text = _seen.pop(None)
                _probe_ids = tokenizer(_probe_text, add_special_tokens = False).input_ids
                _parts = []
                def _count(marker, spaces):
                    at, wrong = _find_marker(marker, _probe_ids, spaces, tokenizer, _follows_newline(marker, tokenizer))
                    return len(at) - len(wrong)
                for given, found, other, found_other in zip(
                    (instruction_part, response_part), _detected, (response_part, instruction_part), _detected[::-1]):
                    marker, spaces = _free_final_spaces(_find_common_token_ids(given, tokenizer, True), given, tokenizer)
                    core = _seen.get(found) or _find_common_token_ids(found, tokenizer, True)
                    marker = _tell_apart(marker, given, other, tokenizer)
                    core = _tell_apart(core, found, found_other, tokenizer)
                    if _count(marker, spaces) < _count(core, 0):
                        contextual[found] = core
                        tail = given[len(given.rstrip()):]
                        tail = tail[:len(tail) - len(tail.lstrip(" "))]
                        final_spaces[found] = len(tail) if found + tail in _probe_text else 0
                        given = found
                    _parts.append(given)
                _adopted = response_part != _detected[1]
                instruction_part, response_part = _parts
            if response_part.strip() == "</think>" and _detected[1].strip().endswith("<think>"):
                header = _detected[1].strip().removesuffix("<think>").rstrip()
                # Without eos_token or get_added_vocab the detected header can include the previous turn's EOS.
                eos_id = getattr(tokenizer, "eos_token_id", None)
                if eos_id is not None and not getattr(tokenizer, "eos_token", None):
                    header = header.removeprefix(tokenizer.decode([eos_id])).lstrip()
                renderer = processor if getattr(processor, "chat_template", None) else tokenizer
                probe = renderer.apply_chat_template([
                    {"role": "user", "content": "Q"},
                    {"role": "assistant", "reasoning_content": "rZ9 ", "content": " aZ9"},
                ], tokenize = False, add_generation_prompt = False)
                if "rZ9</think>aZ9" in probe:
                    reasoning_header = tokenizer(header, add_special_tokens = False).input_ids
        except Exception:
            pass

    # mistral-common encodes typed special tokens as ordinary text.
    if native_tokens:
        for part in (instruction_part, response_part):
            key = part if force_match else part.strip()
            if key in native_tokens:
                contextual[part] = ([native_tokens[key]], [], [])
    Q_must, Q_left, Q_right = contextual.get(instruction_part) or _find_common_token_ids(instruction_part, tokenizer, force_match)
    A_must, A_left, A_right = contextual.get(response_part) or _find_common_token_ids(response_part, tokenizer, force_match)

    Q_spaces = A_spaces = 0
    skip_spaces = final_spaces.get(response_part, 0)
    if force_match and not native_tokens and not _auto_parts:
        Q, A = (Q_must, Q_left, Q_right), (A_must, A_left, A_right)
        free_Q, Q_spaces = (Q, 0) if instruction_part in contextual else _free_final_spaces(Q, instruction_part, tokenizer)
        free_A, A_spaces = (A, 0) if response_part in contextual else _free_final_spaces(A, response_part, tokenizer)
        # "### " and "### Q: " must not become the same tokens.
        shared = min(len(free_Q[0]), len(free_A[0]))
        if (Q_spaces or A_spaces) and free_Q[0][:shared] != free_A[0][:shared]:
            (Q_must, Q_left, Q_right), (A_must, A_left, A_right) = free_Q, free_A
            skip_spaces = skip_spaces or A_spaces
        else: Q_spaces = A_spaces = 0

    # "1### Response:" in a question is not the marker "\n### Response:".
    if force_match:
        Q_must, Q_left, Q_right = _tell_apart((Q_must, Q_left, Q_right), instruction_part, response_part, tokenizer)
        A_must, A_left, A_right = _tell_apart((A_must, A_left, A_right), response_part, instruction_part, tokenizer)
    A_follows = _follows_newline((A_must, A_left, A_right), tokenizer) if force_match else None
    Q_follows = _follows_newline((Q_must, Q_left, Q_right), tokenizer) if force_match else None
    checked_markers = []
    if Q_spaces or A_spaces or Q_follows or A_follows:
        checked_markers = [((Q_must,), Q_spaces, Q_follows), ((A_must,), A_spaces, A_follows)]

    if len(Q_must) == 0 or len(A_must) == 0:
        _empty = "instruction_part" if len(Q_must) == 0 else "response_part"
        _retry = "" if force_match else ", or try force_match = True"
        raise ValueError(
            f"Unsloth: {_empty} could not be resolved to a stable token sequence, so it "
            "cannot be matched against your dataset - it tokenizes to nothing, or no "
            "stable core could be recovered from it. Pass a different marker, pass "
            f"neither to auto-detect both{_retry}."
        )
    pass

    # Edge trimming can cut a marker to the opener all roles share (gpt-oss "<|start|>"), matching every turn.
    if A_must == Q_must[:len(A_must)] and A_right:
        A_must, A_right = A_must + A_right, []
    if Q_must == A_must[:len(Q_must)] and Q_right:
        Q_must, Q_right = Q_must + Q_right, []

    A_first = A_must[0]
    len_A_must = len(A_must)
    A_left_reversed = A_left[::-1]
    A_right_forward = A_right
    alternate_header = None
    if (_auto_parts or _adopted) and response_part.endswith("\n") and not A_right and len_A_must > 1:
        double = tokenizer(response_part + "\n", add_special_tokens = False).input_ids
        if double[:len(A_left)] == A_left: double = double[len(A_left):]
        if double[:-1] == A_must[:-1] and double[-1] != A_must[-1]:
            alternate_header = double
            if A_follows: checked_markers.append(((double,), 0, A_follows))

    Q_first = Q_must[0]
    len_Q_must = len(Q_must)
    Q_left_reversed = Q_left[::-1]
    Q_right_forward = Q_right

    message_start = []
    for q, a in zip(Q_must, A_must):
        if q != a: break
        message_start.append(q)
    added_tokens = {} if native_tokens else _added_tokens(tokenizer)
    special_ids  = {i for i, t in added_tokens.items() if getattr(t, "special", False)}
    special_ids.update(getattr(tokenizer, "all_special_ids", None) or [])
    if not all(i in special_ids for i in message_start) or \
        not any(getattr(added_tokens.get(i), "content", "").strip() for i in message_start):
        message_start = []
    bos_token_id = getattr(tokenizer, "bos_token_id", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)

    # Special tokens opening every conversation start a new packed sample, like a bos (GLM-4.x "[gMASK]<sop>").
    sample_start = []
    try:
        _render_tok = processor if getattr(processor, "chat_template", None) is not None else tokenizer
        if getattr(_render_tok, "chat_template", None) is not None:
            _probe = "⁠SAMPLEPROBE⁠"
            _text  = _render_tok.apply_chat_template([{"role": "user", "content": _probe}], tokenize = False)
            _text  = _text[:_text.find(_probe)] if _probe in _text else ""
            for i in (tokenizer(_text, add_special_tokens = False).input_ids if _text else []):
                if i not in special_ids or not getattr(added_tokens.get(i), "content", "").strip(): break
                # Only what precedes every role opens a sample.
                if i in (Q_first, A_first) or (message_start and i == message_start[0]): break
                sample_start.append(i)
    except Exception:
        sample_start = []
    # Only a prefix no marker already handles, and never one that begins a role marker.
    if not sample_start or sample_start[0] in (A_first, Q_first, bos_token_id, eos_token_id) or \
        (message_start and sample_start[0] == message_start[0]):
        sample_start = []

    boundary_first = {A_first}
    if bos_token_id is not None: boundary_first.add(bos_token_id)
    if eos_token_id is not None: boundary_first.add(eos_token_id)
    if message_start: boundary_first.add(message_start[0])
    if sample_start:  boundary_first.add(sample_start[0])
    token_ids = native_tokens or {getattr(t, "content", None): i for i, t in added_tokens.items()}
    role_stop_ids = {token_ids[t] for t in ("<|observation|>", "<|tool|>", "<|system|>", "<|im_system|>", "<|message_tool|>", "[TOOL_RESULTS]", "<｜tool▁outputs▁begin｜>",
        "<｜tool▁output▁begin｜>") if t in token_ids}
    if token_ids.get("<|message_user|>") == Q_first: role_stop_ids.add(Q_first)
    role_stop_ids -= boundary_first
    boundary_first |= role_stop_ids
    inner_stop_ids = tuple(boundary_first | {Q_first})
    response_ends = {eos_token_id}

    # Mistral / DeepSeek: the answer after a tool result has no assistant marker.
    resume_ids = [token_ids[t] for t in
        ("[/TOOL_RESULTS]", "<｜tool▁outputs▁end｜>", "<｜tool▁output▁end｜>") if t in token_ids]
    resume_stop_ids = frozenset(inner_stop_ids) | {token_ids.get(t) for t in
        ("[TOOL_RESULTS]", "<｜tool▁outputs▁begin｜>", "<｜tool▁output▁begin｜>", "<｜tool▁outputs▁end｜>")}
    # Resume only when the marker is the template's own assistant opener, not one inside the answer ("</think>").
    if resume_ids and not _auto_parts:
        try:
            _auto_A = get_chat_template_parts(processor)[1].strip()
            _given_A = response_part.strip()
            if not (_auto_A.startswith(_given_A) or _given_A.startswith(_auto_A)): resume_ids = []
        except Exception:
            pass
    r1_outputs = (token_ids.get("<｜tool▁outputs▁begin｜>"), token_ids.get("<｜tool▁outputs▁end｜>"))
    _template = getattr(processor, "chat_template", None) or getattr(tokenizer, "chat_template", None)
    r1_template = r1_outputs[1] is not None and "<｜tool▁outputs▁end｜>" in str(_template or "")
    result_wrappers = []
    if (_auto_parts or _detected_parts) and eos_token_id is not None:
        template_text = str(_template or "")
        for opening, closing in (
            ("<｜tool▁outputs▁begin｜>", "<｜tool▁outputs▁end｜>"),
            ("\n\n<function_results>", "\n</function_results>\n\n"),
        ):
            if closing.strip() in token_ids or closing.strip() not in template_text:
                continue
            if closing == "<｜tool▁outputs▁end｜>" and "<｜tool▁output▁end｜>" in template_text:
                closing = "<｜tool▁output▁end｜>" + closing
            prefix = tokenizer(opening, add_special_tokens = False).input_ids[:-1]
            tail = tokenizer(closing, add_special_tokens = False).input_ids[1:]
            if len(prefix) >= 3 and len(tail) >= 3:
                joins = [tokenizer(closing + opening, add_special_tokens = False).input_ids[1:-1]]
                if closing.endswith("\n\n"):
                    joins.append(tokenizer(closing.rstrip() + opening, add_special_tokens = False).input_ids[1:-1])
                merged = tokenizer(closing + "<", add_special_tokens = False).input_ids[1:]
                result_wrappers.append((prefix, tail, joins, merged))
    # Harmony (gpt-oss): the marker is the final channel, but a tool call is the model's output too.
    harmony_call = None
    # Per-part templates: parts join only when the turn ends with a special token no inner part ends with.
    part_spans, turn_end_ids = False, {eos_token_id}
    if not native_tokens and (_auto_parts or _detected_parts):
        _render_tok = processor if getattr(processor, "chat_template", None) is not None else tokenizer
        _probe = "⁠PARTPROBE⁠"
        _str, _lst = (lambda s: s), (lambda s: [{"type": "text", "text": s}])
        _calls = [{"type": "function", "id": f"call{i}", "function": {"name": f, "arguments": {}}}
                  for i, f in enumerate(("fnPartA", "fnPartB"))]
        _tools = [{"type": "function", "function": {"name": f, "description": "Probe.",
            "parameters": {"type": "object", "properties": {}}}} for f in ("fnPartA", "fnPartB")]
        _probe2 = "⁠PARTPROBE2⁠"
        def _render(_reply, _sentinels, _after):
            for _uw, _aw in ((_str, _str), (_lst, _lst), (_lst, _str)):
                _msgs = [{"role": "user", "content": _uw(_probe)},
                         {"role": "assistant", **_reply, "content": _aw(_reply["content"])}]
                if _after: _msgs.append({"role": "user", "content": _uw(_probe2)})
                for _kw in ({}, {"tools": _tools}):
                    try:
                        _out = _render_tok.apply_chat_template(_msgs, tokenize = False, **_kw)
                    except Exception:
                        continue
                    if all(x in _out for x in _sentinels): return _out[_out.find(_probe):]
            return ""
        _ins = instruction_part.strip()
        for closing in ("</assistant>", "<|end_of_msg|>"):
            if closing not in token_ids or closing not in str(_template):
                continue
            plain = _render({"content": "aZ9"}, (_probe, "aZ9"), False)
            if plain.rstrip().endswith(closing):
                response_ends.add(token_ids[closing])
                boundary_first.add(token_ids[closing])
                inner_stop_ids = tuple(boundary_first | {Q_first})
        _found, _inner, _single = [], set(), []
        for _reply, _marks in (({"reasoning_content": "rZ9", "content": "aZ9"}, ("rZ9", "aZ9")),
                               ({"reasoning": "rZ9", "content": "aZ9"}, ("rZ9", "aZ9")),
                               ({"content": "", "tool_calls": _calls}, ("fnPartA", "fnPartB")),
                               ({"content": "aZ9", "tool_calls": _calls}, ("aZ9", "fnPartA", "fnPartB"))):
            _text = _render(_reply, (_probe,) + _marks, False)
            _hist = _render(_reply, (_probe,) + _marks + (_probe2,), True)
            if not _text or not _hist: continue
            _last = max(_marks, key = _text.rfind)
            if _text.count(response_part) < 2:
                _hist = _hist[_hist.rfind(_last) + len(_last) : _hist.find(_probe2)]
                if _ins and _ins in _hist: _hist = _hist[:_hist.rfind(_ins)]
                _single.extend((_text[_text.rfind(_last) + len(_last):], _hist))
                continue
            _part_ids = set()
            for _t in (_text, _hist[:_hist.find(_probe2)]):
                _at = _t.find(response_part)
                while (_at := _t.find(response_part, _at + 1)) != -1:
                    _seg = _t[:_at]
                    _seg = _seg[max(_seg.rfind(x) + len(x) for x in (_probe, response_part) + _marks if x in _seg):]
                    _part_ids |= set(tokenizer(_seg, add_special_tokens = False).input_ids) if _seg else set()
            _hist = _hist[_hist.rfind(_last) + len(_last) : _hist.find(_probe2)]
            if _ins and _ins in _hist: _hist = _hist[:_hist.rfind(_ins)]
            _ends = [_text[_text.rfind(_last) + len(_last):], _hist]
            _found.extend({i for i in (tokenizer(t, add_special_tokens = False).input_ids if t else [])
                           if i in special_ids} for t in _ends)
            _inner |= _part_ids
        if _found:
            _plain = _render({"content": "aZ9"}, (_probe, "aZ9"), False), _render({"content": "aZ9"}, (_probe, "aZ9", _probe2), True)
            if all(_plain):
                _hist = _plain[1][_plain[1].rfind("aZ9") + 3 : _plain[1].find(_probe2)]
                if _ins and _ins in _hist: _hist = _hist[:_hist.rfind(_ins)]
                _single.extend((_plain[0][_plain[0].rfind("aZ9") + 3:], _hist))
            for _end in _single:
                _found.append({i for i in tokenizer(_end, add_special_tokens = False).input_ids if i in special_ids} if _end else set())
        _found = [t - _inner for t in _found]
        if _found and all(_found) and eos_token_id not in _inner:
            part_spans = True
            turn_end_ids |= set().union(*_found)

    if getattr(_validating_parts, "nojoin", False): part_spans = False
    if part_spans and not getattr(_validating_parts, "joincheck", False):
        _validating_parts.joincheck = True
        try:
            _call = lambda names: [{"type": "function", "id": f"call{i}", "function": {"name": n, "arguments": {}}}
                                   for i, n in enumerate(names)]
            _schemas = [{"type": "function", "function": {"name": n, "description": "Probe.",
                         "parameters": {"type": "object", "properties": {}}}} for n in ("fnJoinA", "fnJoinB")]
            _u = {"role": "user", "content": "⁠JOINQ⁠"}
            _checks = [
                ([_u, {"role": "assistant", "content": "", "tool_calls": _call(["fnJoinA"])},
                  {"role": "assistant", "content": "LASTq"}], ("LASTq",), ("fnJoinA",)),
                ([_u, {"role": "assistant", "content": "", "tool_calls": _call(["fnJoinA", "fnJoinB"])},
                  {"role": "assistant", "content": "LASTq"}], ("LASTq",), ("fnJoinA", "fnJoinB")),
                ([_u, {"role": "assistant", "content": "ONEq"}, {"role": "assistant", "content": "TWOq"}], ("TWOq",), ("ONEq",)),
                ([_u, {"role": "assistant", "content": "LEADq", "tool_calls": _call(["fnJoinA", "fnJoinB"])}],
                 ("LEADq", "fnJoinA", "fnJoinB"), ()),
                ([_u, {"role": "assistant", "content": "LEADq", "tool_calls": _call(["fnJoinA", "fnJoinB"])}, _u],
                 ("LEADq", "fnJoinA", "fnJoinB"), ()),
                ([_u, {"role": "assistant", "reasoning_content": "RSNq", "content": "ANSq"}], ("RSNq", "ANSq"), ()),
                ([_u, {"role": "assistant", "reasoning": "RSNq", "content": "ANSq"}, _u], ("RSNq", "ANSq"), ()),
            ]
            _preset = hasattr(tokenizer, "_unsloth_input_part")
            _masker = lambda: train_on_responses_only(
                None, tokenizer = processor, return_function = True, last_response_only = True,
                **({} if _preset else dict(instruction_part = instruction_part, response_part = response_part)))
            _mask = _masker()
            _validating_parts.nojoin = True
            try: _mask_plain = _masker()
            finally: _validating_parts.nojoin = False
            _render_tok = processor if getattr(processor, "chat_template", None) is not None else tokenizer
            def _render(msgs):
                for _kw in ({}, {"tools": _schemas}):
                    try: return _render_tok.apply_chat_template(msgs, tokenize = False, **_kw)
                    except Exception: continue
            # Multi-call templates end call parts mid-turn; single-call ones must split call and reply.
            _multi = str(_render(_checks[3][0])).count("fnJoin") >= 2
            for _n, (_msgs, _keep, _drop) in enumerate(_checks):
                if _n < 2 and _multi: _drop = ()
                _out = _render(_msgs)
                if not isinstance(_out, str) or not all(x in _out for x in _keep + _drop): continue
                _ids = tokenizer(_out, add_special_tokens = False).input_ids
                _kept, _plain = (tokenizer.decode([i for i, l in zip(_ids, m({"input_ids": [_ids]})["labels"][0]) if l != -100])
                                 for m in (_mask, _mask_plain))
                if not all(x in _kept for x in _keep) or any(x in _kept and x not in _plain for x in _drop):
                    part_spans = False
                    break
        except Exception:
            part_spans = False
        finally:
            _validating_parts.joincheck = False

    # Unjoinable parts under the shortened marker would leave last_response_only with the turn's last part only.
    _full_marker = _SHORTENED_MARKERS.get((str(_template or type(tokenizer)), response_part.strip()))
    if last_response_only and not part_spans and (_auto_parts or _detected_parts) and _full_marker and \
        _full_marker.strip() != response_part.strip() and not getattr(_validating_parts, "on", False):
        _was_override, _validating_parts.override = getattr(_validating_parts, "override", False), True
        try:
            _result = train_on_responses_only(
                trainer, instruction_part = instruction_part, response_part = _full_marker, force_match = force_match,
                tokenizer = processor, return_function = return_function, num_proc = num_proc,
                last_response_only = last_response_only, mask_out_tokens = mask_out_tokens,
            )
        finally:
            _validating_parts.override = _was_override
        # A pickled masker re-detects parts the caller did not give; presets reject explicit parts.
        if isinstance(_result, _ResponseMasker) and _given_response_part is None:
            _result.arguments.update(instruction_part = None, response_part = None)
        return _result

    def _ends_turn(row, start, end):
        # A terminator may sit inside the span's trailing run of added or whitespace tokens.
        k = end - 1
        while k >= start and (_forged_is_blank(int(row[k])) or int(row[k]) in special_ids or int(row[k]) in added_tokens):
            if int(row[k]) in turn_end_ids: return True
            k -= 1
        return False
    if (_auto_parts or _detected_parts) and "<|call|>" in token_ids and "<|start|>" in token_ids:
        _assistant = tokenizer("<|start|>assistant", add_special_tokens = False).input_ids
        if _assistant and _assistant[0] == token_ids["<|start|>"] and A_must[:len(_assistant)] == _assistant:
            harmony_call = (token_ids["<|call|>"], token_ids["<|start|>"], _assistant)
    # gpt-oss: an answer kept as history ends in <|end|>, which stops nothing. The model has to write <|return|> there.
    harmony_final = None
    if all(token in token_ids for token in ("<|start|>", "<|channel|>", "<|end|>", "<|return|>", "<|call|>")):
        harmony_final = tokenizer("<|start|>assistant<|channel|>final", add_special_tokens = False).input_ids
    harmony_reasoning = untrained_reasoning = None
    if harmony_final and A_must[:len(harmony_final)] == harmony_final and \
        os.environ.get("UNSLOTH_TRAIN_GPT_OSS_REASONING", "1").strip().lower() not in ("0", "false", "no", "off"):
        opening, final = harmony_final[:-1], harmony_final[-1]
        analysis, commentary = (tokenizer(f"<|channel|>{name}", add_special_tokens = False).input_ids for name in ("analysis", "commentary"))
        if harmony_call is not None and (_auto_parts or _given_response_part is None):
            harmony_reasoning = (opening, (analysis[1], commentary[1]), final)
            if not getattr(_validating_parts, "on", False) and not getattr(_validating_parts, "quiet", False):
                print("Unsloth: Answers with reasoning are trained from their reasoning on. Set the environment variable "
                      "UNSLOTH_TRAIN_GPT_OSS_REASONING=0 to train only the final answers.")
        elif not return_function:
            untrained_reasoning = analysis[:2]

    # GLM: the start of the next message ends an earlier answer.
    next_starts = ()
    if not getattr(_validating_parts, "on", False):
        _render_tok = processor if getattr(processor, "chat_template", None) is not None else tokenizer
        if getattr(_render_tok, "chat_template", None) is not None:
            _stops = _ChatStops(tokenizer, lambda messages: _render_tok.apply_chat_template(messages, tokenize = False))
            if _stops.answer is not None: next_starts = {_stops.answer[1], _stops.call[1]} - {eos_token_id}

    # Gemma 4 and FunctionGemma put tool results inside the model's turn; a response span must not train on them.
    tool_result_ids = [
        (token_ids[opener], token_ids[closer], token_ids.get(turn))
        for opener, closer, turn in (
            ("<|tool_response>", "<tool_response|>", "<|turn>"),
            ("<start_function_response>", "<end_function_response>", "<start_of_turn>"),
        )
        if opener in token_ids and closer in token_ids
    ]

    # Typed marker text gets the real special id; a turn opens only at row start or after an anchor token.
    candidates = {A_first, Q_first} | ({message_start[0]} if message_start else set()) | role_stop_ids
    think_id = token_ids.get("<think>")
    if reasoning_header and think_id is not None and A_first == token_ids.get("</think>") and A_first in special_ids:
        # Even a short instruction_part needs the template's role opener to identify assistant turns.
        candidates.add(reasoning_header[0])
    else:
        reasoning_header = []
    # Native controls cannot be forged by typing their spelling into a message.
    if native_tokens: candidates.difference_update(native_tokens.values())
    forged_openers, forged_anchor_ids, forged_filler = _forged_marker_rule(
        processor, tokenizer, special_ids, added_tokens,
        candidates,
        boundary_first | {Q_first},
        set(A_must) | set(Q_must) | set(message_start),
        role_stops = role_stop_ids,
    )
    if forged_filler is None and checked_markers:
        forged_filler = next((i for i in tokenizer(" .", add_special_tokens = False).input_ids[::-1]
                              if i not in Q_must and i not in A_must), None)
    forged_tool_pairs = tuple((o, c) for o, c, _ in tool_result_ids)
    # Gemma serializes tool strings between escape tokens: a closer inside one is quoted text.
    tool_escape_id = token_ids.get('<|"|>', token_ids.get("<escape>"))
    tool_call_closers = {token_ids[t] for t in ("<tool_call|>", "<end_function_call>") if t in token_ids}

    def _tool_close(row, start, opener, closer):
        # Fast path: take the first closer when nothing between it and the opener can be quoted or structural.
        try: first = row.index(closer, start + 1)
        except ValueError: first = None
        if first is not None:
            segment = row[start + 1 : first]
            if (tool_escape_id is None or segment.count(tool_escape_id) % 2 == 0) and \
                _tool_after_brace(row[first - 1]) and \
                opener not in segment and not any(o in segment for o in forged_openers):
                return first
        # A result closes right after its "}" outside quotes; if quotes are unbalanced, use the first closer after a "}".
        inside = False
        for i in range(start + 1, len(row)):
            token = row[i]
            if token == tool_escape_id: inside = not inside
            elif inside: continue
            elif token == closer and _tool_after_brace(row[i - 1]): return i
            elif token in forged_openers or token == opener: break
        if tool_escape_id is None: return None
        for j in range(start + 1, len(row)):
            if row[j] == closer and _tool_after_brace(row[j - 1]):
                return j if row[start + 1 : j].count(tool_escape_id) % 2 else None
        return None

    def _tool_ranges(row):
        ranges = {}
        for opener, closer in forged_tool_pairs:
            if opener not in row: continue
            n_row, pos = len(row), 0
            while True:
                try: start = row.index(opener, pos)
                except ValueError: break
                pos = start + 1
                k = start + 1
                # The template writes a result right after the model's call (or the previous result).
                b = start - 1
                while b >= 0 and row[b] not in forged_anchor_ids and _forged_is_blank(row[b]): b -= 1
                # Native results on the assistant message follow the model's own header.
                if (b < 0 or row[b] not in tool_call_closers and row[b] != closer) and \
                    row[max(start - len_A_must, 0) : start] != A_must and \
                    (b < 0 or row[max(b + 1 - len_A_must, 0) : b + 1] != A_must): continue
                while k < n_row and row[k] not in forged_anchor_ids and _forged_is_blank(row[k]): k += 1
                # A turn right after the opener means the call went unanswered.
                if k < n_row and row[k] in forged_openers: continue
                # A real result reads "response:name{...}"; a tag typed in a message does not.
                try: real = tokenizer.decode(row[k : k + 12]).lstrip().startswith("response:")
                except Exception: real = False
                if not real: continue
                end = _tool_close(row, start, opener, closer)
                if end is None: continue
                ranges[start] = end
                pos = end + 1
        return ranges

    tool_brace = {}
    def _tool_after_brace(token):
        brace = tool_brace.get(token)
        if brace is None:
            try: brace = tokenizer.decode([token]).rstrip().endswith("}")
            except Exception: brace = False
            tool_brace[token] = brace
        return brace
    forged_stop_ids = frozenset(inner_stop_ids) | frozenset(forged_openers)
    forged_blank = {}
    check_think_closer = reasoning_header and A_first in forged_openers and reasoning_header[0] in forged_openers
    think_marker = A_must + A_right if check_think_closer and force_match else A_must
    turn_anchors = {bos_token_id, eos_token_id, getattr(tokenizer, "pad_token_id", None)}
    glm_role_stops = ()
    glm_line_headers = ()
    if Q_first == eos_token_id == token_ids.get("<|user|>") and A_first == token_ids.get("<|assistant|>"):
        glm_role_stops = (token_ids.get("<|observation|>"), token_ids.get("<|system|>"))
        glm_line_headers = tuple(t for t, part in ((Q_first, instruction_part), (A_first, response_part))
                                 if part.startswith(("<|user|>\n", "<|assistant|>\n")))
    need_visible_end = check_think_closer or glm_role_stops

    def _forged_is_blank(token):
        blank = forged_blank.get(token)
        if blank is None:
            try: blank = not tokenizer.decode([token]).strip()
            except Exception: blank = False
            forged_blank[token] = blank
        return blank

    def _forged_positions(row, tool_ranges, visible):
        hits = []
        for opener in forged_openers:
            i = -1
            while True:
                try: i = row.index(opener, i + 1)
                except ValueError: break
                hits.append(i)
        forged = set()
        for i in hits:
            # A terminal GLM result and a quoted header tokenize identically. Respect explicit markers on ties.
            if row[i] in glm_role_stops and i + 1 < visible and tokenizer.decode([row[i + 1]]).startswith("\n"):
                following = bare = None
                for j in range(i + 1, visible):
                    t = row[j]
                    if t not in forged_stop_ids:
                        continue
                    if t == bos_token_id or (sample_start and row[j : j + len(sample_start)] == sample_start):
                        break
                    if t in glm_line_headers and j + 1 < visible and row[j + 1] not in sample_start and \
                        not tokenizer.decode([row[j + 1]]).startswith("\n"):
                        if bare is not None:
                            break
                        if t == A_first:
                            forged.add(j)
                            if len_A_must == 1 and (not force_match or _given_response_part is not None):
                                bare = j
                        continue
                    following = t
                    break
                # Prefer the complete header over a name in a log, but allow an optional newline.
                if bare is not None and following != A_first:
                    forged.discard(bare)
                    continue
                if _given_response_part is None or following not in (None, eos_token_id):
                    continue
            # A tool delimiter in a quoted log cannot introduce a real assistant turn.
            anchors = turn_anchors if check_think_closer and row[i] == reasoning_header[0] else forged_anchor_ids
            k = i - 1
            while k >= 0:
                token = row[k]
                if token in anchors: break
                if not _forged_is_blank(token):
                    forged.add(i)
                    break
                k -= 1
        # Qwen4's special </think> can follow ordinary text, but only within assistant reasoning.
        if check_think_closer:
            turn_end = None
            for i in sorted(hits):
                if row[i] == reasoning_header[0]:
                    if i in forged:
                        continue
                    turn_end, closer = i, None
                    j = i + len(reasoning_header)
                    if row[i:j] != reasoning_header:
                        continue
                    while j < len(row) and _forged_is_blank(row[j]):
                        j += 1
                    if j == len(row) or row[j] != think_id:
                        continue
                    try:
                        turn_end = row.index(eos_token_id, j, visible)
                    except ValueError:
                        turn_end = visible
                    cursor, depth, unquoted_outer = j + 1, 0, False
                elif row[i] == A_first and turn_end is not None:
                    forged.add(i)
                    if i >= turn_end or row[i : i + len_A_must] != A_must:
                        continue
                    if closer == j + 1:
                        continue
                    after = i + len_A_must
                    if len(think_marker) > len_A_must:
                        if row[i : i + len(think_marker)] == think_marker:
                            after = i + len(think_marker)
                        elif closer is not None and row[closer : closer + len(think_marker)] == think_marker:
                            continue
                    depth += row[cursor:i].count(think_id)
                    cursor = i + 1
                    nested = depth > 0
                    if nested:
                        depth -= 1
                    quoted = False
                    if i != j + 1:
                        # Qwen4 trims both fields. Matching quotes can still straddle the real delimiter.
                        left = tokenizer.decode(row[i - 1:i])[-1:]
                        right = tokenizer.decode(row[after:after + 1])[:1] if after < visible else ""
                        if left.isspace() or right.isspace():
                            continue
                        quoted = left in ("`", '"', "'") and right in (left, "")
                        if (quoted or nested) and (unquoted_outer or turn_end == visible):
                            continue
                    unquoted_outer = not (quoted or nested)
                    if closer is not None:
                        forged.add(closer)
                    closer = i
                    forged.discard(i)
        for start, end in tool_ranges.items():
            # A closed tool result is the tool's text: no turn starts or ends inside it.
            for stop_id in forged_stop_ids:
                i = start
                while True:
                    try: i = row.index(stop_id, i + 1, end)
                    except ValueError: break
                    forged.add(i)
        return forged

    torch_Tensor = getattr(torch, "Tensor", None)

    mask_out_sequences = []
    if mask_out_tokens:
        if isinstance(mask_out_tokens, str): mask_out_tokens = [mask_out_tokens]
        for token_string in mask_out_tokens:
            if token_string in native_tokens:
                mask_out_sequences.append([native_tokens[token_string]])
                continue
            bare   = tokenizer(token_string,       add_special_tokens = False).input_ids
            spaced = tokenizer(" " + token_string, add_special_tokens = False).input_ids
            # Qwen3 " </think>" = [220, 151668]: matching it would also mask the space.
            if any(spaced[i : i + len(bare)] == bare for i in range(len(spaced) - len(bare) + 1)):
                spaced = None
            for ids in (bare, spaced):
                if ids and ids not in mask_out_sequences:
                    mask_out_sequences.append(ids)
    pass
    mask_out_lookup = {}
    for ids in mask_out_sequences:
        mask_out_lookup.setdefault(ids[0], []).append((ids, len(ids), [-100] * len(ids)))
    mask_out_groups  = tuple(mask_out_lookup.items())
    mask_out_firsts  = frozenset(mask_out_lookup) if len(mask_out_lookup) > 4 else None

    _args = getattr(trainer, "args", None)
    _packing = getattr(_args, "packing", False)
    _response_loss_masks = ("attention_mask",)
    def _train_on_responses_only(examples, count = False, packed = _packing):
        # Leave the original LazyBatch unread so Dataset.map can reuse its Arrow columns.
        if isinstance(examples, LazyBatch):
            examples = examples.copy()
        result = _mask_documents(examples, packed)
        if not count and any(left_out := [row[0] for row in result.pop(_LEFT_OUT, ())]) and not _told_lost_reasoning:
            worker = None if torch is None else torch.utils.data.get_worker_info()
            if worker is None or worker.id == 0: _tell_lost_reasoning(left_out, " of this batch")
        # Pretokenized rows can be padded inside a response: attention_mask 0 is never a target.
        for key in _response_loss_masks:
            masks = examples.get(key) if hasattr(examples, "get") else None
            if masks is None: continue
            if key == "attention_mask" and getattr(masks, "ndim", 2) != 2:
                # Datasets returns unequal-length NumPy masks as a 1-D object array of token rows.
                if masks.ndim != 1 or getattr(getattr(masks, "dtype", None), "kind", None) != "O": continue
            if hasattr(masks, "tolist"): masks = masks.tolist()
            for labels, mask in zip(result["labels"], masks):
                if mask is None: continue
                if hasattr(mask, "tolist"): mask = mask.tolist()
                if not isinstance(mask, (list, tuple)) or len(mask) != len(labels):
                    if key == "attention_mask": continue
                    raise ValueError(f"Unsloth: {key} must have one entry per input token.")
                width = mask.count(0)
                if not width: continue
                first = mask.index(0)
                stop = first + width
                if stop == len(mask) or mask[first:stop].count(0) == width:
                    labels[first:stop] = -100 if type(labels) is torch_Tensor else [-100] * width
                else:
                    for i in range(first, len(mask)):
                        if mask[i] == 0: labels[i] = -100
        return result
    pass

    def _row_attention(examples, r, n):
        masks = examples.get("attention_mask")
        if masks is None or getattr(masks, "ndim", 2) not in (1, 2) or r >= len(masks):
            return None
        mask = masks[r]
        if hasattr(mask, "tolist"):
            mask = mask.tolist()
        return mask if isinstance(mask, (list, tuple)) and len(mask) == n else None

    def _mask_documents(examples, packed):
        # Packed rows (TRL's seq_lengths): mask each document alone, as if unpacked.
        seq_lengths_ = examples.get("seq_lengths") if hasattr(examples, "get") else None
        if seq_lengths_ is None:
            # Such a packed row does not say where a chat starts, so another chat's answers could be left out.
            return _train_on_rows(examples, whole_chats = not packed)
        input_ids_ = examples["input_ids"]
        use_tensors = type(input_ids_) is torch_Tensor
        rows_ = input_ids_.tolist() if hasattr(input_ids_, "tolist") else input_ids_
        old_ = examples.get("labels")
        if old_ is not None and hasattr(old_, "tolist"):
            old_ = old_.tolist()
        docs, doc_labels, splits, doc_masks = [], [], [], []
        for r, (row, lengths) in enumerate(zip(rows_, seq_lengths_)):
            # None: an unpacked row beside packed ones (concatenate_datasets fills the column).
            if lengths is None:
                lengths = [len(row)]
            lengths = [int(x) for x in (lengths.tolist() if hasattr(lengths, "tolist") else lengths)]
            if sum(lengths) != len(row):
                lengths = [len(row)]
            start = 0
            mask = _row_attention(examples, r, len(row)) if need_visible_end else None
            for length in lengths:
                docs.append(row[start : start + length])
                if need_visible_end:
                    doc_masks.append(None if mask is None else mask[start : start + length])
                if old_ is not None:
                    doc_labels.append(None if old_[r] is None else old_[r][start : start + length])
                start += length
            splits.append(len(lengths))
        batch = {"input_ids": docs}
        if doc_masks:
            batch["attention_mask"] = doc_masks
        if old_ is not None:
            batch["labels"] = doc_labels
        result = _train_on_rows(batch)
        masked, left_out = result["labels"], result.get(_LEFT_OUT)
        out, row_left_out, i = [], [], 0
        for count in splits:
            out.append([t for doc in masked[i : i + count] for t in doc])
            if left_out: row_left_out.append(tuple(sum(column) for column in zip(*left_out[i : i + count])))
            i += count
        labels = torch.tensor(out, dtype = torch.int64) if use_tensors else out
        return {"labels": labels, _LEFT_OUT: row_left_out} if left_out else {"labels": labels}
    pass

    lost_reasoning = reasoning_head = max_length = collator_cut = None
    def _find_lost_reasoning():
        """How reasoning opens and closes, if the template drops it from earlier answers and a new chat is asked the same way."""
        render_tok = processor if getattr(processor, "chat_template", None) is not None else tokenizer
        for field, as_list in _itertools.product(("reasoning_content", "reasoning", "thinking", None), (False, True)):
            wrap = lambda text: [{"type": "text", "text": text}] if as_list else text
            answer = {"role": "assistant", "content": wrap("aZ9"), field: "rZ9"} if field else \
                {"role": "assistant", "content": wrap("<think>\nrZ9\n</think>\n\naZ9")}
            chat = [{"role": "user", "content": wrap("qZ9")}, answer] * 2
            render = lambda messages, **own: render_tok.apply_chat_template(
                messages, tokenize = False, enable_thinking = True, thinking = True, **own)
            try:
                text, asked = render(chat), render(chat[:1], add_generation_prompt = True)
                if text.count("rZ9") != 1 or text.find("rZ9") < text.find("aZ9") or not text.startswith(asked): continue
                ids = tokenizer(text, add_special_tokens = False).input_ids
                labels = [-100] + _train_on_rows({"input_ids": [ids]}, exclude = False)["labels"][0]
                start = [i for i in range(len(ids)) if labels[i] == -100 != labels[i + 1]][1]
                while _forged_is_blank(ids[start]): start += 1
                opener, reason, rest = tokenizer.decode(ids[start:]).partition("rZ9")
            except Exception:
                continue
            opener, closer = opener.strip(), rest.partition("aZ9")[0].strip()
            if not reason or not closer or closer in asked[asked.rfind("qZ9"):]: continue
            # The head up to the opener's last added token is the same in every row.
            head = tokenizer(opener, add_special_tokens = False).input_ids
            while head and head[-1] not in added_tokens: head.pop()
            if head[:1] != ids[start : start + 1]: head = ids[start : start + 1]
            return head, opener, closer, token_ids.get(closer)
        return None

    def _reasons(row, start):
        head, opener, closer, closer_id = lost_reasoning
        while start < len(row) and _forged_is_blank(row[start]): start += 1
        if row[start : start + len(head)] != head: return False
        if closer_id is not None and [token_ids.get(opener)] == head:
            start += 1
            while start < len(row) and _forged_is_blank(row[start]): start += 1
            return start < len(row) and row[start] != closer_id
        text = tokenizer.decode(row[start : start + 64])
        return text.startswith(opener) and not text[len(opener):].lstrip().startswith(closer)

    def _asks(row, end, start):
        # Qwen writes a tool result as a user turn, which is no question. A marker can start with the end of the answer.
        end = max(end - len(tokenizer(instruction_part, add_special_tokens = False).input_ids), 0)
        turns = tokenizer.decode(row[end : start]).split(instruction_part.strip())[1:]
        return not all(turn.lstrip().startswith("<tool_response>") for turn in turns)

    def _padded(examples, r, row):
        masks = examples.get("attention_mask") if hasattr(examples, "get") else None
        if masks is not None and masks[r] is not None: return 0 in masks[r]
        pad = tokenizer.pad_token_id
        # One <eos> that is also the pad token can be the end of an answer.
        if pad == eos_token_id: return [pad, pad] in (row[:2], row[-2:])
        return pad is not None and pad in (row[1], row[-1])

    def _with_reasoning(row, spans):
        start_id, (opening, channels, final) = harmony_call[1], harmony_reasoning
        skip, size, end_id = len(harmony_call[2]), len(opening), token_ids["<|end|>"]
        stops = (end_id, token_ids["<|return|>"], harmony_call[0])
        def find(token, start, end):
            try: return row.index(token, start, end)
            except ValueError: return end
        starts, turns, k, i = [], [], 0, find(start_id, 0, len(row))
        while i < len(row):
            starts.append(i)
            i = find(start_id, i + 1, len(row))
        while k < len(starts):
            first = last = starts[k]
            k += 1
            if row[first : first + size] != opening or not any(row[first + size : first + size + 1] == [channel] for channel in channels): continue
            # An inner message ends in <|end|>; the final answer, <|call|> and <|return|> end the turn.
            while k < len(starts) and row[starts[k] - 1] == end_id and \
                row[starts[k] : starts[k] + skip] == opening[:skip] and row[last : last + size + 1] != opening + [final]:
                last = starts[k]
                k += 1
            limit = starts[k] if k < len(starts) else len(row)
            end = min(find(token, last + skip, limit) for token in stops)
            turns.append((first + skip, min(end + 1, limit)))
        if not turns: return spans
        return sorted(turns + [(a, b) for a, b in spans if not any(x <= a < y for x, y in turns)])

    def _train_on_rows(examples, whole_chats = True, exclude = True):
        input_ids_ = examples["input_ids"]
        use_tensors = False
        if type(input_ids_) is torch_Tensor:
            use_tensors = True
            input_ids_ = input_ids_.tolist()
        elif not isinstance(input_ids_, list) and hasattr(input_ids_, "tolist"):
            # Not `use_tensors`: `datasets` re-applies the numpy format on the way out, so return lists.
            input_ids_ = input_ids_.tolist()
        if "labels" in examples:
            # Under datasets.map(batched = True) "labels" can arrive as a plain list without .tolist().
            labels_ = examples["labels"]
            if type(labels_) is torch_Tensor or (
                not isinstance(labels_, list) and hasattr(labels_, "tolist")):
                labels_ = labels_.tolist()
            assert(len(labels_) == len(input_ids_))
        else:
            labels_ = [None]*len(input_ids_)

        all_labels = []
        left_out = []
        for r, (input_ids, old_labels) in enumerate(zip(input_ids_, labels_)):
            # Ragged torch / numpy rows stay tensors / arrays; marker matching needs lists.
            if hasattr(input_ids, "tolist"): input_ids = input_ids.tolist()
            elif isinstance(input_ids, tuple): input_ids = list(input_ids)
            if hasattr(old_labels, "tolist"): old_labels = old_labels.tolist()
            n = len(input_ids)
            labels = [-100] * n
            # Spans are found on a copy with forged markers made plain; labels copy the real ids.
            source_ids = input_ids
            forged, tool_ranges = (), {}
            if forged_openers:
                source_list = input_ids if type(input_ids) is list else list(input_ids)
                if forged_tool_pairs: tool_ranges = _tool_ranges(source_list)
                visible = n
                if need_visible_end:
                    mask = _row_attention(examples, r, n)
                    if mask is not None:
                        while visible and mask[visible - 1] == 0:
                            visible -= 1
                forged = _forged_positions(source_list, tool_ranges, visible)
            if checked_markers and forged_filler is not None:
                source_list = input_ids if type(input_ids) is list else list(input_ids)
                forged = set(forged).union(*(_find_marker(m, source_list, s, tokenizer, f)[1] for m, s, f in checked_markers))
            if forged:
                input_ids = list(input_ids)
                for i in forged: input_ids[i] = forged_filler

            use_old_labels = False
            if old_labels is not None:
                use_old_labels = True
                assert(n == len(old_labels))
            n_minus_1 = n - 1
            j = 0
            is_list = type(input_ids) is list
            # Cache only the next hit per ID. Padding can contain thousands of EOS tokens.
            stops = {}
            last_search = -1

            spans = []
            while j < n:
                if is_list:
                    try: j = input_ids.index(A_first, j)
                    except ValueError: break
                if input_ids[j] == A_first:
                    k = j + len_A_must
                    candidate = input_ids[j:k]
                    if candidate != A_must and candidate != alternate_header:
                        j += 1
                        continue

                    for optional_left in A_left_reversed:
                        if j < 1: break
                        if optional_left == input_ids[j-1]: j -= 1
                        else: break
                    pass
                    for optional_right in A_right_forward:
                        if k >= n: break
                        if optional_right == input_ids[k]: k += 1
                        else: break
                    pass
                    spaces = skip_spaces
                    while spaces and k < n:
                        count, blank = _token_spaces(input_ids[k], tokenizer)
                        if not blank or count > spaces: break
                        k, spaces = k + 1, spaces - count
                    assistant_k = k

                    j = assistant_k
                    # Keep the assistant's EOS, but never span another message/sample.
                    while j < n:
                        if is_list:
                            if j < last_search: stops.clear()
                            last_search = j
                            best = n_minus_1
                            for stop_id in inner_stop_ids:
                                i = stops.get(stop_id, -1)
                                if i < j:
                                    try: i = input_ids.index(stop_id, j)
                                    except ValueError: i = n
                                    stops[stop_id] = i
                                if i < best: best = i
                            j = best
                        token = input_ids[j]
                        if token in boundary_first:
                            if token in response_ends:
                                spans.append((assistant_k, j + 1))
                                break
                            if token == bos_token_id or token in role_stop_ids or \
                                (message_start and token == message_start[0] and \
                                 input_ids[j : j + len(message_start)] == message_start) or \
                                (sample_start and token == sample_start[0] and \
                                 input_ids[j : j + len(sample_start)] == sample_start) or \
                                (token == A_first and input_ids[j : j + len_A_must] == A_must):
                                spans.append((assistant_k, j))
                                # Revisit the boundary so a following assistant is not skipped.
                                j -= 1
                                break
                            pass
                        pass
                        if (j == n_minus_1) or \
                            ((token == Q_first) and \
                             (input_ids[j : (k := j + len_Q_must)] == Q_must)):

                            for optional_left in Q_left_reversed:
                                if j < 1: break
                                if optional_left == input_ids[j-1]: j -= 1
                                else: break
                            pass
                            for optional_right in Q_right_forward:
                                if k >= n: break
                                if optional_right == input_ids[k]: k += 1
                                else: break
                            pass
                            user_j = j
                            if user_j != n_minus_1:
                                # Outer j += 1 lands on k, so an empty user turn cannot hide the next marker.
                                j = k - 1
                            else:
                                user_j = n
                                k = n
                            pass

                            spans.append((assistant_k, user_j))
                            break
                        pass
                        j += 1
                    pass
                pass
                j += 1
            pass

            if result_wrappers:
                row = input_ids if is_list else list(input_ids)
                # A resumed answer can itself be a tool call. Each new span ends strictly later.
                for _, end in spans:
                    if not end or row[end - 1] != eos_token_id:
                        continue
                    match = next((w for w in result_wrappers if row[end:end+len(w[0])] == w[0]), None)
                    if not match:
                        continue
                    prefix, tail, joins, merged = match
                    limit = end
                    while limit < n and row[limit] not in resume_stop_ids:
                        limit += 1
                    start = _after_tool_results(row, end + len(prefix), limit, tail, joins, merged)
                    if start < 0:
                        continue
                    if limit < n and row[limit] == eos_token_id:
                        limit += 1
                    if start < limit:
                        spans.append((start, limit))
                spans.sort()

            if not resume_ids: resume_id = None
            elif r1_template or (r1_outputs[0] is not None and r1_outputs[0] in input_ids): resume_id = r1_outputs[1]
            else: resume_id = next((i for i in resume_ids if i in input_ids), None)
            if resume_id is not None:
                for c in [i for i, t in enumerate(input_ids) if t == resume_id]:
                    j = c + 1
                    while j < n and input_ids[j] not in resume_stop_ids: j += 1
                    # The response marker owns this answer (response_part="</think>" keeps the reasoning masked).
                    if j < n and input_ids[j] == A_first and input_ids[j : j + len_A_must] == A_must: continue
                    if j < n and input_ids[j] == eos_token_id: j += 1
                    if j > c + 1: spans.append((c + 1, j))
                spans.sort()
            if harmony_call is not None and harmony_call[0] in input_ids:
                call_id, start_id, assistant_ids = harmony_call
                for c in [i for i, t in enumerate(input_ids) if t == call_id]:
                    s = c - 1
                    while s >= 0 and input_ids[s] != start_id: s -= 1
                    k = s + len(assistant_ids)
                    if s >= 0 and k < c and list(input_ids[s : k]) == assistant_ids:
                        spans.append((k, c + 1))
                spans.sort()
            if harmony_reasoning is not None:
                spans = _with_reasoning(input_ids if is_list else list(input_ids), spans)

            if part_spans and len(spans) > 1:
                joined = [spans[0]]
                for start, end in spans[1:]:
                    prev_start, prev_end = joined[-1]
                    if prev_end < start <= prev_end + len_A_must + len(A_right_forward) + skip_spaces and \
                        list(input_ids[prev_end : prev_end + len_A_must]) == A_must and \
                        not _ends_turn(input_ids, prev_start, prev_end):
                        joined[-1] = (prev_start, end)
                    else:
                        joined.append((start, end))
                spans = joined

            # Answers before the first reasoned one lost their reasoning: training on them teaches the model not to reason.
            if lost_reasoning and whole_chats:
                first = None
                for i, (start, _) in enumerate(spans):
                    if start < n and input_ids[start] != reasoning_head and not forged_blank.get(input_ids[start], True): continue
                    if _reasons(input_ids, start):
                        first = i
                        break
                plain = bool(spans) and first is None
                cut = plain and n == max_length and not _padded(examples, r, input_ids)
                first = first or 0
                while first and not _asks(input_ids, spans[first - 1][1], spans[first][0]): first -= 1
                left_out.append((first, int(plain and not cut), int(cut)))
                if first: spans = spans[first:] if not collator_cut or spans[first][0] < collator_cut else []

            # spans[-1:] is [] when no assistant turn was found, so such samples stay fully masked.
            apply_spans = spans[-1:] if last_response_only else spans
            for assistant_k, user_j in apply_spans:
                if not use_old_labels:
                    labels[assistant_k : user_j] = source_ids[assistant_k : user_j]
                else:
                    labels[assistant_k : user_j] = old_labels[assistant_k : user_j]
                if harmony_final and labels[user_j - 1] == token_ids["<|end|>"] and \
                    input_ids[user_j : user_j + 2] != harmony_final[:2]:
                    # The header lies just before the span; in joined parts it is the last one inside.
                    turn = input_ids[max(assistant_k - 16, 0) : user_j][::-1]
                    k = turn.index(harmony_final[0]) + 1 if harmony_final[0] in turn else 0
                    if turn[max(k - len(harmony_final), 0) : k] == harmony_final[::-1]:
                        labels[user_j - 1] = token_ids["<|return|>"]
                elif next_starts and user_j < n and input_ids[user_j] in next_starts:
                    labels[user_j] = (old_labels if use_old_labels else source_ids)[user_j]

            # An opener directly after a result's closer is the tool's next result, so it is masked as well.
            for opener, closer, turn in tool_result_ids:
                if opener not in input_ids: continue
                row = input_ids if is_list else list(input_ids)
                # An opener quoted inside a real result is the tool's text, not another result.
                starts = [i for i, t in enumerate(row) if t == opener]
                if tool_ranges:
                    range_starts = sorted(tool_ranges)
                    def _quoted(i):
                        r = _bisect_left(range_starts, i)
                        return r > 0 and i <= tool_ranges[range_starts[r - 1]]
                    starts = [i for i in starts if not _quoted(i)]
                stop = -1
                for start, limit in zip(starts, starts[1:] + [n]):
                    first = start if start == stop else start + 1
                    if start in tool_ranges: stop = tool_ranges[start] + 1
                    else:
                        try: stop = row.index(closer, start + 1, limit) + 1
                        except ValueError:
                            try: stop = row.index(turn, start + 1, limit)
                            except ValueError: stop = limit
                    labels[first : stop] = [-100] * (stop - first)

            input_ids = source_ids
            # Outside kept spans labels are already -100, so masking everywhere is safe.
            if exclude and mask_out_lookup:
                if mask_out_firsts is None:
                    hits = []
                    for first, group in mask_out_groups:
                        i = -1
                        while True:
                            try: i = input_ids.index(first, i + 1)
                            except ValueError: break
                            hits.append((i, group))
                else:
                    hits = [(i, mask_out_lookup[t]) for i, t in enumerate(input_ids) if t in mask_out_firsts]
                for i, group in hits:
                    for seq, seq_len, fill in group:
                        if seq_len == 1: labels[i] = -100
                        elif input_ids[i : i + seq_len] == seq: labels[i : i + seq_len] = fill
            pass

            all_labels.append(labels)
        pass
        labels = torch.tensor(all_labels, dtype = torch.int64) if use_tensors else all_labels
        return {"labels": labels, _LEFT_OUT: left_out} if left_out else {"labels": labels}
    pass
    if not last_response_only and not getattr(_validating_parts, "on", False) and \
        os.environ.get("UNSLOTH_TRAIN_ALL_ANSWERS", "0").strip().lower() not in ("1", "true", "yes", "on"):
        _told_lost_reasoning.clear()
        # gpt-oss: an earlier answer without its reasoning trains only its text, which does not teach to skip reasoning.
        lost_reasoning = None if harmony_reasoning is not None else _find_lost_reasoning()
        reasoning_head = lost_reasoning and lost_reasoning[0][0]
        if getattr(_args, "truncation_mode", None) != "keep_end":
            max_length = getattr(_args, "max_length", None) or getattr(_args, "max_seq_length", None)
        # TRL 1.0 - 1.7 cut the rows only in their collator, and only the padding-free one is kept below.
        collator = getattr(trainer, "data_collator", None)
        if is_trl_padding_free_collator(collator): collator_cut = getattr(collator, "max_length", None)
    if return_function:
        # Picklable: spawn DataLoader workers pickle the collator holding this masker, and a closure cannot be.
        masker = _ResponseMasker(_train_on_responses_only, dict(
            instruction_part   = _given_instruction_part,
            response_part      = _given_response_part,
            force_match        = force_match,
            tokenizer          = processor,
            return_function    = True,
            num_proc           = num_proc,
            last_response_only = last_response_only,
            mask_out_tokens    = mask_out_tokens,
        ), lost_reasoning is not None, bool(_packing))
        if lost_reasoning is not None: masker.reasoning_opener = lost_reasoning[1]
        masker.response_part = response_part
        return masker

    _num_proc_was_auto = num_proc is None or type(num_proc) is not int
    if _num_proc_was_auto:
        # Respects affinity and cgroup CPU / memory limits; cpu_count counts the whole host.
        from .dataset_num_proc import get_dataset_num_proc
        num_proc = get_dataset_num_proc(None)

    # Large auto num_proc caused Windows spawn loops (#3211/#3397), so small datasets stay in-process.
    _MIN_ROWS_FOR_MULTIPROC = 5_000
    def _effective_num_proc(dataset):
        # datasets >= 4.1 forks a pool even for num_proc = 1; None is in-process on every supported release.
        if num_proc is None or num_proc == 1: return None
        if not _num_proc_was_auto: return num_proc
        try:
            # Automatic counts need 4x the rows (20,000); other counts keep 5,000.
            if len(dataset) < _MIN_ROWS_FOR_MULTIPROC * (4 if getattr(num_proc, "automatic", False) else 1): return None
        except TypeError:
            return None
        return num_proc
    pass

    # remove_unused_columns = False: a custom `compute_loss` may need columns the model never declares.
    _keep_every_column = not getattr(
        getattr(trainer, "args", None), "remove_unused_columns", True)

    # transformers 5.0+ VLMs skip dataset prep in SFTTrainer.__init__, so tokenize before masking.
    def _maybe_tokenize_dataset(dataset):
        if dataset is None:
            return dataset, False
        sample = next(iter(dataset), None)
        if sample is None or "input_ids" in sample:
            return dataset, False
        # The response markers were tokenized with this tokenizer; any other could yield IDs that never match.
        _tok = tokenizer
        max_length = getattr(trainer.args, "max_length", None) or getattr(trainer.args, "max_seq_length", 2048)
        text_field = getattr(trainer.args, "dataset_text_field", "text")
        def _tokenize_fn(examples):
            texts = examples.get(text_field)
            if texts is None: texts = examples.get("text", [])
            # Under with_format("numpy") the column is an ndarray, so test presence, not truthiness.
            if not isinstance(texts, list) and hasattr(texts, "tolist"):
                texts = texts.tolist()
            return _tok(texts, truncation=True, max_length=max_length, padding=False)
        _map_kwargs = {"batched": True, "num_proc": _effective_num_proc(dataset)}
        if isinstance(dataset, IterableDataset):
            _map_kwargs = {"batched": True}
        # The collator cannot stack raw string columns; keep `labels` and anything `model.forward` declares.
        _raw_columns = getattr(dataset, "column_names", None) or list(sample.keys())
        # For plain text there are no pre-existing labels or masks to merge from Arrow.
        fuse = type(dataset) is Dataset and _raw_columns == [text_field] and dataset.format["type"] is None
        def _tokenize_and_mask(examples):
            batch = _tokenize_fn(examples)
            return {**batch, **_train_on_responses_only(batch, count = lost_reasoning is not None, packed = False)}
        if not isinstance(_raw_columns, dict):
            _keep = _model_forward_parameter_names(getattr(trainer, "model", None))
            # Labels consumed by a custom `compute_loss` are not declared by `forward`, so keep them too.
            _keep |= _configured_label_names(trainer)
            # Discard a scalar `labels` (a class id): `forward` declares the name, and masking calls len() on it.
            if _labels_are_token_level(dataset, sample) is False:
                _keep = _keep - {"labels"}
            else:
                _keep = _keep | {"labels"}
            # The raw text always goes, even when `forward` declares a `text` parameter.
            _keep -= {text_field, "text"}
            # This strip runs before the final keep-list, so it must honour remove_unused_columns = False itself.
            if _keep_every_column:
                _keep |= set(_raw_columns) - {text_field, "text"}
                # The union above re-adds a scalar `labels`, so discard it again.
                if _labels_are_token_level(dataset, sample) is False:
                    _keep -= {"labels"}
            _map_kwargs["remove_columns"] = [c for c in _raw_columns if c not in _keep]
        import warnings as _w
        with _w.catch_warnings():
            _w.filterwarnings("ignore", message=".*couldn't be hashed properly.*")
            with _tokenizer_threads(_map_kwargs.get("num_proc")):
                return dataset.map(_tokenize_and_mask if fuse else _tokenize_fn, **_map_kwargs), fuse
    pass

    # Rows with all labels -100 give NaN loss: cross_entropy(mean) computes 0/0.
    def _has_valid_labels(example):
        labels = example.get("labels")
        if labels is None: return True
        if type(labels) is torch_Tensor:
            return (labels != -100).any().item()
        return any(l != -100 for l in labels)
    pass

    def _diagnose_truncation(dataset, dropped, fatal):
        if getattr(trainer.args, "packing", False): return
        max_length = getattr(trainer.args, "max_length", None) or getattr(trainer.args, "max_seq_length", None)
        # Only rows at the length cap show truncation; short masked rows mean a wrong template or response_part.
        if max_length is None: return
        n_sampled = 0; n_trunc = 0
        for i in dropped[:100]:
            input_ids = dataset[int(i)].get("input_ids")
            if input_ids is None: continue
            if getattr(input_ids, "tolist", None): input_ids = input_ids.tolist()
            n_sampled += 1
            if len(input_ids) >= max_length: n_trunc += 1
        if n_sampled == 0 or n_trunc / n_sampled < 0.9: return
        ml = max_length
        message = (
            "Unsloth: train_on_responses_only masked all/most labels to -100.\n"
            f"The most likely cause is truncation: max_length={ml} cut off the response marker "
            f"{repr(response_part)} before masking could find it.\n"
            "Increase max_length to fit your responses, for example SFTConfig(max_length = max_seq_length).\n"
            "If your sequences are genuinely longer, raise max_seq_length when loading the model."
        )
        if fatal: raise ValueError(message)
        print("Unsloth: Warning: " + message)
    pass

    def _no_training_signal_message(dataset_name, how_many):
        return (
            f"Unsloth: train_on_responses_only masked every label to -100 in {dataset_name}"
            f"{how_many}, so there is nothing to train on. The response marker "
            f"{repr(response_part)} was not found in any sample - check that "
            "instruction_part and response_part match your chat template."
        )
    pass

    def _no_training_signal(dataset_name, how_many):
        return ValueError(_no_training_signal_message(dataset_name, how_many))
    pass

    # Streaming rows cannot be counted or filtered, so read a bounded prefix; iterating restarts the stream.
    _STREAM_SCAN_ROWS = 16

    def _check_streaming_labels(dataset, dataset_name):
        rows = 0
        try:
            # One row past the bound, to tell "the whole stream" from "a prefix".
            for row in _itertools.islice(iter(dataset), _STREAM_SCAN_ROWS + 1):
                rows += 1
                if rows > _STREAM_SCAN_ROWS: break
                labels = row.get("labels") if isinstance(row, dict) else None
                if labels is None: return
                if getattr(labels, "tolist", None): labels = labels.tolist()
                if any(l != -100 for l in labels): return
        except Exception:
            return  # unreadable stream: leave it as is
        if rows == 0: return
        # Only a stream that ended inside the prefix is provably all masked; responses may start later in a longer one.
        if rows <= _STREAM_SCAN_ROWS:
            raise _no_training_signal(dataset_name, "")
        print("Unsloth: Warning: " + _no_training_signal_message(
            dataset_name, f" (first {_STREAM_SCAN_ROWS} samples)",
        ) + "\nLater samples may still carry responses, so training continues.")
    pass

    def _filter_fully_masked(dataset, dataset_name="dataset"):
        if isinstance(dataset, IterableDataset):
            _check_streaming_labels(dataset, dataset_name)
            return dataset
        if "labels" not in dataset.column_names:
            return dataset
        # filter rewrites the whole Arrow table even when it drops nothing, so scan the labels column first.
        n_before = len(dataset)
        dropped = _fully_masked_rows_from_arrow(dataset)
        if dropped is None:
            dropped = []
            try:
                idx = 0
                for batch in dataset.select_columns(["labels"]).iter(batch_size = 1000):
                    for labels in batch["labels"]:
                        if labels is not None:
                            if getattr(labels, "tolist", None): labels = labels.tolist()
                            if not any(l != -100 for l in labels): dropped.append(idx)
                        idx += 1
            except Exception:
                # Datasets with a custom transform may need other columns; fall back.
                return dataset.filter(_has_valid_labels, num_proc = _effective_num_proc(dataset))
        if not dropped:
            return dataset
        if len(dropped) / n_before >= 0.9:
            _diagnose_truncation(dataset, dropped, fatal = len(dropped) == n_before)
        # Everything masked and not from truncation: the markers do not match the template.
        if len(dropped) == n_before:
            raise _no_training_signal(dataset_name, "")
        # filter (Arrow mask), not select(keep_indices): a keep list is one int per surviving row.
        if getattr(dataset, "_format_type", None) == "custom":
            # A custom transform can change labels per view: re-read them.
            dataset = dataset.filter(_has_valid_labels, num_proc = _effective_num_proc(dataset))
        else:
            dataset = dataset.filter(
                _KeepUnlistedRows(dropped),
                with_indices = True,
                batched = True,
                num_proc = _effective_num_proc(dataset),
            )
        n_removed = n_before - len(dataset)
        if n_removed > 0:
            print(
                f"Unsloth: Removed {n_removed} out of {n_before} samples from {dataset_name} "
                f"where all labels were -100 (no response marker found, usually truncation). "
                f"This prevents NaN loss during training."
            )
        return dataset
    pass

    # Vision collators rebuild labels at collate time, so dataset-level masking would be ignored.
    def _is_vision_collator(collator):
        if collator is None: return False
        if any(b.__name__ == "UnslothVisionDataCollator" for b in type(collator).__mro__): return True
        # Not `image_processor` alone: audio or video-only processors expose only their own half.
        _halves = ("image_processor", "video_processor", "feature_extractor",
                   "audio_processor", "qformer_tokenizer")
        for attr in ("processor", "tokenizer"):
            obj = getattr(collator, attr, None)
            if obj is not None and any(hasattr(obj, h) for h in _halves): return True
        return any(hasattr(collator, h) for h in _halves)
    pass

    # Only the floor: _derive_multimodal_columns adds the installed processor's own names.
    _MULTIMODAL_COLUMNS = frozenset((
        "pixel_values", "pixel_values_videos", "pixel_attention_mask",
        "image_grid_thw", "video_grid_thw", "image_sizes", "image_sizes_videos",
        "images", "image", "videos", "video", "audio", "audios",
        "token_type_ids_images", "input_features", "input_features_mask",
        "audio_values", "audio_attention_mask", "input_audio_embeds",
        "aspect_ratio_ids", "aspect_ratio_mask", "cross_attention_mask",
        # phi4_multimodal, pix2struct, kosmos-2.5
        "image_pixel_values", "audio_input_features", "audio_embed_sizes",
        "high_res_pixel_values", "flattened_patches",
        # Fuyu
        "image_patches", "image_patches_indices",
        # Integer side-cars whose dtype looks plain: Gemma 3 `num_crops`, Llama 3.2 Vision `num_tiles`.
        "num_crops", "num_tiles",
    ))

    # Text tokenizer names: a processor half repeating one must not make text-only rows be refused.
    _TEXT_COLUMNS = frozenset((
        "input_ids", "attention_mask", "token_type_ids", "position_ids",
        "labels", "label", "label_ids", "special_tokens_mask",
        "offset_mapping", "length",
    ))

    def _derive_multimodal_columns():
        """The non-text names this processor produces, read from each half's `model_input_names`."""
        _halves = ("image_processor", "video_processor", "feature_extractor",
                   "audio_processor", "qformer_tokenizer")
        names = set()
        holders = [getattr(processor, attr, None) for attr in _halves]
        # Only FuyuProcessor's own merged list names `image_patches_indices`, so take the processor's list too.
        if processor is not tokenizer: holders.append(processor)
        # With a `tokenizer =` override, the real multimodal processor is only on the collator.
        _coll = getattr(trainer, "data_collator", None)
        for attr in ("processor", "tokenizer"):
            held = getattr(_coll, attr, None)
            if held is None or held is processor or held is tokenizer: continue
            holders.append(held)
            holders += [getattr(held, a, None) for a in _halves]
        # `_is_vision_collator` also accepts a half held straight on the collator.
        holders += [getattr(_coll, a, None) for a in _halves]
        for holder in holders:
            if holder is None: continue
            try: names.update(getattr(holder, "model_input_names", None) or ())
            except Exception: pass
        names -= set(getattr(tokenizer, "model_input_names", None) or ())
        return frozenset(names - _TEXT_COLUMNS)
    pass

    # Unwrap a previous call's dispatcher before deriving columns, or a repeated call loses the media fallback.
    if isinstance(getattr(trainer, "data_collator", None), _MediaAwareCollator):
        trainer.data_collator = trainer.data_collator.media

    try:
        _MULTIMODAL_COLUMNS = _MULTIMODAL_COLUMNS | _derive_multimodal_columns()
    except Exception:
        pass

    # Keys and `type` tags a chat turn uses to point at media; `input_*` is the responses-API spelling.
    _MEDIA_KEYS = frozenset((
        "image", "images", "image_url", "video", "videos", "video_url",
        "audio", "audios", "audio_url", "input_audio", "pixel_values",
        "input_image", "input_video",
        "bytes", "path", "url",
    ))

    # Often plain provenance on a text corpus, so judged by value; `bytes` stays a hard reject.
    _AMBIGUOUS_MEDIA_KEYS = frozenset(("path", "url"))

    # Top-level names that only ever point at media: a URL or path string alone looks like text.
    _MEDIA_COLUMNS = frozenset((
        "image_url", "image_urls", "img_url", "img_urls", "image_link",
        "video_url", "video_urls", "audio_url", "audio_urls",
        "input_image", "input_images", "input_video", "input_videos",
        "input_audio", "input_audios",
        "image_path", "image_paths", "img_path", "img_paths",
        "video_path", "video_paths", "audio_path", "audio_paths",
        "image_file", "image_files", "video_file", "video_files",
        "audio_file", "audio_files", "image_bytes",
        "image_filename", "image_filenames", "video_filename", "video_filenames",
        "audio_filename", "audio_filenames",
        "img", "imgs", "image", "images", "video", "videos", "audio", "audios",
        "picture", "pictures", "photo", "photos",
        "bytes",
    ))

    # A name that only ever points at media does so nested in a turn too.
    _MEDIA_KEYS = _MEDIA_KEYS | _MEDIA_COLUMNS

    # Names that are media or ordinary text (`path`, `url`), so the value decides.
    _AMBIGUOUS_MEDIA_COLUMNS = frozenset((
        "path", "paths", "url", "urls", "uri", "file", "files",
        "file_path", "filepath", "file_name", "filename", "media", "source_url",
    ))

    _AMBIGUOUS_MEDIA_KEYS = _AMBIGUOUS_MEDIA_KEYS | _AMBIGUOUS_MEDIA_COLUMNS

    # `type` is included because chat parts put the modality in the value: {"type": "image", ...}.
    _VALUE_SCAN_KEYS = _AMBIGUOUS_MEDIA_KEYS | frozenset(("type",))


    def _feature_holds_strings(feature, _depth = 0):
        if feature is None or _depth >= 8: return False
        if isinstance(feature, (list, tuple)):
            return bool(feature) and \
                all(_feature_holds_strings(f, _depth + 1) for f in feature)
        inner = getattr(feature, "feature", None)        # Sequence/List/LargeList
        if inner is not None: return _feature_holds_strings(inner, _depth + 1)
        dtype = getattr(feature, "dtype", None)          # Value/ClassLabel
        return isinstance(dtype, str) and dtype.endswith("string")
    pass

    def _string_column_batches(split, name):
        """Batches of a string column, else None: reading an Image/audio column would decode every row."""
        features = getattr(split, "features", None)
        if not features: return None                     # an unresolved stream
        try:
            if not _feature_holds_strings(features.get(name)): return None
            len(split)                                   # map-style only
            return split.select_columns([name]).iter(batch_size = 1000)
        except Exception:
            return None
    pass

    def _column_holds_strings(split, name):
        features = getattr(split, "features", None)
        if not features: return False
        try:
            return _feature_holds_strings(features.get(name))
        except Exception:
            return False
    pass

    # Ambiguous string columns that could not be fully read; the refusal names them.
    _unscannable_media_columns = set()

    def _ambiguous_column_holds_media(split, name, rows):
        """Scans every row when possible: a sample can miss a `cat.jpg`, and the dtype is `string` either way."""
        batches = _string_column_batches(split, name)
        if batches is None:
            # Not strings, so the name alone cannot make the column media.
            if not _column_holds_strings(split, name):
                return any(_looks_like_media_value(row.get(name)) for row in rows)
            # Strings that cannot be read in full: guessing "text" could silently drop media, so refuse.
            _unscannable_media_columns.add(name)
            return True
        try:
            for batch in batches:
                if any(_looks_like_media_value(v) for v in batch[name]): return True
            return False
        except Exception:
            _unscannable_media_columns.add(name)
            return True
    pass

    def _column_is_all_strings(split, name):
        """`Value('string')` is nullable, and a None past the sample would crash the tokenizer mid-`map`."""
        batches = _string_column_batches(split, name)
        if batches is None: return True                  # the sample decided
        try:
            for batch in batches:
                if not all(isinstance(v, str) for v in batch[name]): return False
            return True
        except Exception:
            # The scan failed partway, so the unsampled rows are unproven: refuse.
            _unscannable_media_columns.add(name)
            return False
    pass

    def _has_media_column(names, rows, split = None):
        names = [n for n in names if isinstance(n, str) and n not in _TEXT_COLUMNS]
        if any(n.lower() in _MEDIA_COLUMNS for n in names): return True
        # An ambiguous name costs a scan, so only reach it if no name settled it.
        return any(n.lower() in _AMBIGUOUS_MEDIA_COLUMNS and
                   _ambiguous_column_holds_media(split, n, rows) for n in names)
    pass

    def _is_plain_text(value, _depth = 0):
        """True only for text/scalars and nests of them; `messages` turns can hold inline image parts."""
        if isinstance(value, str):
            # A string can itself be media: a `data:` URI or a filename such as "cat.jpg".
            return not _looks_like_media_value(value)
        if value is None: return True
        if isinstance(value, (bool, int, float)): return True
        if _depth >= 6: return False
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str): return False
                lower = key.lower()
                if lower in _AMBIGUOUS_MEDIA_KEYS:
                    if _looks_like_media_value(item): return False
                elif lower in _MEDIA_KEYS: return False
                if not _is_plain_text(item, _depth + 1): return False
            kind = value.get("type")
            if isinstance(kind, str) and kind.lower() in _MEDIA_KEYS: return False
            return True
        if isinstance(value, (list, tuple)):
            return all(_is_plain_text(v, _depth + 1) for v in value)
        return False
    pass

    def _configured_text_field():
        return getattr(getattr(trainer, "args", None),
                       "dataset_text_field", None) or "text"

    def _row_is_plain_text(row, schema_proven = frozenset()):
        # Schema-proven columns were judged on every row; a bare string in the text field is prose, even "cat.jpg".
        field = _configured_text_field()
        return all(_is_plain_text(v) for k, v in row.items()
                   if k not in _TEXT_COLUMNS and k not in schema_proven
                   and not (k == field and isinstance(v, str)))
    pass

    # Row 0 can be plain while a later row hides an image; the sample is bounded so huge splits stay cheap.
    _SCAN_ROWS = 16

    def _sample_rows(split):
        try: n = len(split)
        except Exception: n = None
        if n is None:
            # Streaming: a prefix is all that can be read without consuming it.
            return list(_itertools.islice(iter(split), _SCAN_ROWS))
        if n == 0: return []
        # Spread the sample over the whole split, first and last row included;
        # random access is cheap on Arrow.
        if n <= _SCAN_ROWS: idx = range(n)
        else: idx = sorted({i * (n - 1) // (_SCAN_ROWS - 1) for i in range(_SCAN_ROWS)})
        return [split[i] for i in idx]
    pass

    # Arrow types are uniform down a column, so the schema answers for every row without decoding images.
    _PLAIN_DTYPES = ("string", "large_string", "bool", "null", "int", "uint",
                     "float", "double", "decimal", "date", "time", "duration",
                     "timestamp")

    def _leaf_dtype_is_float(feature, _depth = 0):
        if feature is None or _depth >= 8: return False
        inner = getattr(feature, "feature", None)
        if inner is not None: return _leaf_dtype_is_float(inner, _depth + 1)
        dtype = getattr(feature, "dtype", None)
        return isinstance(dtype, str) and dtype.startswith(
            ("float", "double", "half", "bfloat"))

    def _leaf_dtype_is_narrow_int(feature, _depth = 0):
        """Sub-32-bit integers are raw buffers (int16 PCM, uint8 pixels); token ids arrive as int32/int64."""
        if feature is None or _depth >= 8: return False
        inner = getattr(feature, "feature", None)
        if inner is not None: return _leaf_dtype_is_narrow_int(inner, _depth + 1)
        dtype = getattr(feature, "dtype", None)
        return isinstance(dtype, str) and dtype.startswith(
            ("int8", "int16", "uint8", "uint16"))

    # Judged by name: bare base64 has no `data:` prefix, and 32-bit PCM has the dtype of token ids.
    _BASE64_MEDIA_COLUMNS = frozenset((
        "image_base64", "img_base64", "image_b64", "img_b64", "image_data",
        "audio_base64", "audio_b64", "video_base64", "video_b64",
        "images_base64", "image_bytes", "audio_bytes", "video_bytes",
    ))

    _RAW_SAMPLE_COLUMNS = frozenset((
        "speech", "speeches", "waveform", "waveforms", "pcm",
        "raw_audio", "raw_speech", "audio_array", "audio_arrays",
        "audio_values", "speech_values",
    ))

    def _leaf_dtype_is_numeric(feature, _depth = 0):
        if feature is None or _depth >= 8: return False
        inner = getattr(feature, "feature", None)
        if inner is not None: return _leaf_dtype_is_numeric(inner, _depth + 1)
        dtype = getattr(feature, "dtype", None)
        return isinstance(dtype, str) and dtype.startswith(
            ("int", "uint", "float", "double", "half", "bfloat"))

    def _is_numeric_array_feature(feature):
        """`Array2D` to `Array5D`, detected by shape rather than class name."""
        return (getattr(feature, "shape", None) is not None
                and isinstance(getattr(feature, "dtype", None), str))

    def _feature_is_plain_text(feature, _depth = 0, _seq_depth = 0):
        """True only when this type cannot hold media in any row; `_seq_depth` counts sequence nesting only."""
        if feature is None or _depth >= 8: return False
        if isinstance(feature, dict):                       # struct
            for key, value in feature.items():
                if not isinstance(key, str): return False
                lower = key.lower()
                # An ambiguous key is settled by the value scan below, not by name.
                if lower in _MEDIA_KEYS and lower not in _AMBIGUOUS_MEDIA_KEYS:
                    return False
                if not _feature_is_plain_text(value, _depth + 1, _seq_depth):
                    return False
            return True
        if isinstance(feature, (list, tuple)):
            return all(_feature_is_plain_text(f, _depth + 1, _seq_depth + 1)
                       for f in feature)
        # A multi-dimensional numeric block is a tensor (Array4D frames are video), whatever the column name.
        if _is_numeric_array_feature(feature): return False
        inner = getattr(feature, "feature", None)           # Sequence/List/LargeList
        if inner is not None:
            # Float or int16 sequences may be waveforms; wider integer sequences are pretokenized columns and stay plain.
            if _leaf_dtype_is_float(inner): return False
            if _leaf_dtype_is_narrow_int(inner): return False
            return _feature_is_plain_text(inner, _depth + 1, _seq_depth + 1)
        # Image's dtype is "PIL.Image.Image" and Audio/Video's a dict, so anything unrecognised stays unsafe.
        dtype = getattr(feature, "dtype", None)
        if not isinstance(dtype, str): return False
        # Token ids sit one sequence down; integers nested deeper are a tensor, such as quantised video.
        if _seq_depth >= 2 and dtype.startswith(("int", "uint")): return False
        return dtype.startswith(_PLAIN_DTYPES)
    pass

    def _feature_is_bare_string(feature, _depth = 0):
        """A string column, bare or in a list; its dtype cannot reveal media paths such as "cat.jpg"."""
        inner = getattr(feature, "feature", None)
        if inner is not None:
            return _depth < 3 and _feature_is_bare_string(inner, _depth + 1)
        if isinstance(feature, (list, tuple)):
            return (_depth < 3 and len(feature) == 1
                    and _feature_is_bare_string(feature[0], _depth + 1))
        dtype = getattr(feature, "dtype", None)
        return isinstance(dtype, str) and dtype.startswith(("string", "large_string"))

    def _feature_needs_a_value_scan(feature, _depth = 0):
        """Whether a nested key such as `path`/`url`/`type` needs its values read: media and text share its dtype."""
        if feature is None or _depth >= 8: return False
        if isinstance(feature, dict):
            return any(isinstance(k, str) and (k.lower() in _VALUE_SCAN_KEYS or
                                               _feature_needs_a_value_scan(v, _depth + 1))
                       for k, v in feature.items())
        if isinstance(feature, (list, tuple)):
            return any(_feature_needs_a_value_scan(f, _depth + 1) for f in feature)
        inner = getattr(feature, "feature", None)           # Sequence/List/LargeList
        if inner is not None: return _feature_needs_a_value_scan(inner, _depth + 1)
        return False
    pass

    def _column_values_are_plain_text(split, name):
        """Reads every row, since a sample can miss media; callers must gate on `_feature_is_plain_text` first."""
        try:
            len(split)                                   # map-style only
            batches = split.select_columns([name]).iter(batch_size = 1000)
            for batch in batches:
                if not all(_is_plain_text(v) for v in batch[name]): return False
            return True
        except Exception:
            # A stream cannot speak for unread rows; guessing "text" would silently drop a media column.
            _unscannable_media_columns.add(name)
            return False
    pass

    def _is_map_style(split):
        try:
            len(split)
            return True
        except Exception:
            return False
    pass

    def _columns_are_provably_text(split, names):
        """Returns (every column is text, columns the schema proved, which must not be re-judged by value)."""
        features = getattr(split, "features", None)
        if features:
            proven = set()
            try:
                for name, feature in features.items():
                    if name in _TEXT_COLUMNS: continue
                    # The column name is needed too: int32 PCM is indistinguishable from token ids by dtype alone.
                    if str(name).lower() in _BASE64_MEDIA_COLUMNS:
                        return False, proven
                    if str(name).lower() in _RAW_SAMPLE_COLUMNS and \
                        getattr(feature, "feature", None) is not None and \
                        _leaf_dtype_is_numeric(feature): return False, proven
                    if not _feature_is_plain_text(feature): return False, proven
                    # Scan bare strings only when map-style: refusing unscannable ones would refuse every streamed text column.
                    _scan = _feature_needs_a_value_scan(feature) or (
                        _feature_is_bare_string(feature) and _is_map_style(split))
                    # A bare-string text field is prose that may mention `cat.jpg`; a structured one can hold image parts.
                    if name == _configured_text_field() and _feature_is_bare_string(feature):
                        _scan = False
                    if _scan and not _column_values_are_plain_text(split, name):
                        return False, proven
                    # Bare strings stay out of `proven` so sampled rows are still checked for `data:` URIs.
                    if not _feature_is_bare_string(feature): proven.add(name)
                return True, proven
            except Exception:
                return False, proven
        # Without a schema, a sample cannot prove unread rows, so trust only the tokenizer's own columns.
        return not (set(names) - _TEXT_COLUMNS), set()
    pass

    def _has_custom_transform(split):
        """`with_transform` can decode strings into images at read time, so the schema proves nothing."""
        try:
            fmt = getattr(split, "format", None)
            kind = fmt.get("type") if isinstance(fmt, dict) else None
            return (kind or getattr(split, "_format_type", None)) == "custom"
        except Exception:
            return False
    pass

    def _split_views(dataset):
        """Per split: (column names, sampled rows, provably text, schema-proven columns, split)."""
        splits = list(dataset.values()) if isinstance(dataset, dict) else [dataset]
        views = []
        for split in splits:
            if split is None: continue
            names = getattr(split, "column_names", None)
            if isinstance(names, dict): names = None
            rows = []
            try:
                rows = [r for r in _sample_rows(split) if isinstance(r, dict)]
            except Exception:
                if not names: raise
                rows = []
            if not names:
                if not rows: raise ValueError("Unsloth: cannot read the dataset columns")
                names = list(rows[0].keys())
            provable, proven = _columns_are_provably_text(split, names)
            # A transform may decode media in unsampled rows, so clear `provable` too and name the columns in the error.
            if _has_custom_transform(split):
                provable, proven = False, set()
                _unscannable_media_columns.update(
                    n for n in names
                    if isinstance(n, str) and n not in _TEXT_COLUMNS)
            views.append((set(names), rows, provable, proven, split))
        return views
    pass

    # Scan once per split (`_collatable` asks twice); holding the dataset pins its id.
    _split_views_memo = {}
    _split_views_uncached = _split_views

    def _split_views(dataset):
        hit = _split_views_memo.get(id(dataset))
        if hit is None or hit[0] is not dataset:
            try:
                hit = (dataset, _split_views_uncached(dataset), None)
            except Exception as exc:
                hit = (dataset, None, exc)
            _split_views_memo[id(dataset)] = hit
        if hit[2] is not None: raise hit[2]
        return hit[1]
    pass

    def _dataset_is_pretokenized(dataset):
        """True when rows carry `input_ids` and only plain text; multimodal or unreadable rows return False."""
        if dataset is None:
            return False
        try:
            views = _split_views(dataset)
        except Exception:
            return False
        if not views: return False
        for names, rows, provable, proven, split in views:
            if "input_ids" not in names: return False
            if not names.isdisjoint(_MULTIMODAL_COLUMNS): return False
            if _has_media_column(names, rows, split): return False
            # A `messages` column can carry inline images that the strip below would throw away.
            if not provable: return False
            for row in rows:
                if not _row_is_plain_text(row, proven): return False
        return True
    pass

    def _split_is_raw_text_only(dataset):
        """True when a split has no `input_ids` but a text column of plain strings, not conversations."""
        if dataset is None:
            return False
        text_field = getattr(getattr(trainer, "args", None), "dataset_text_field", None) or "text"
        try:
            views = _split_views(dataset)
        except Exception:
            return False
        if not views: return False
        for names, rows, provable, proven, split in views:
            if "input_ids" in names: return False
            if not names.isdisjoint(_MULTIMODAL_COLUMNS): return False
            if _has_media_column(names, rows, split): return False
            # The column `_maybe_tokenize_dataset` would actually read.
            field = text_field if text_field in names else "text"
            if field not in names: return False
            if not provable: return False
            for row in rows:
                if not isinstance(row.get(field), str): return False
                if not _row_is_plain_text(row, proven): return False
            # The sample says these rows are text; the tokenizer reads every row.
            if not _column_is_all_strings(split, field): return False
        return True
    pass

    # Classified before either split is tokenized, so the packing refusal leaves the datasets unmutated.
    from transformers import DataCollatorForSeq2Seq, DataCollatorWithPadding
    import transformers as _transformers
    _PAD_DELEGATING_COLLATORS = tuple(_cls for _cls in (
        DataCollatorForSeq2Seq, DataCollatorWithPadding,
        getattr(_transformers, "DataCollatorForTokenClassification", None),
        getattr(_transformers, "DataCollatorForLanguageModeling", None),
        getattr(_transformers, "DataCollatorForMultipleChoice", None),
    ) if isinstance(_cls, type))
    # Read defensively: a trainer may have no `.args`.
    packing_enabled = getattr(getattr(trainer, "args", None), "packing", False)

    def _pads_through_a_processor(collator):
        """A pad-delegating collator holding a processor, which has no `.pad`."""
        source = getattr(collator, "tokenizer", None)
        if source is None: source = getattr(collator, "processor", None)
        return (source is not None and not hasattr(source, "pad")
                and isinstance(collator, _PAD_DELEGATING_COLLATORS))

    def _is_known_bypassed_collator(collator):
        if isinstance(collator, _PAD_DELEGATING_COLLATORS): return True
        # TRL's vision collator rebuilds labels; matched by name to not depend on the installed TRL version.
        return any(b.__name__ == "DataCollatorForVisionLanguageModeling"
                   for b in type(collator).__mro__)

    def _refuse_packing_that_will_not_happen(collator, raw_splits):
        """The swapped-in collator drops `seq_lengths`, so packed examples would silently attend to each other."""
        if not packing_enabled: return
        # `raw_splits` may be a callable: classifying splits costs whole column scans, so skip it with packing off.
        if callable(raw_splits): raw_splits = raw_splits()
        _how = ("tokenizes each row on its own" if raw_splits else
                "cannot rebuild the packed batch's `position_ids`")
        raise ValueError(
            f"Unsloth: `packing = True` is not supported here. `{type(collator).__name__}` "
            "holds a processor, so response-only masking is applied at the dataset level, "
            f"and that path {_how} -- packing would be silently dropped. Turn packing off, or "
            "build UnslothVisionDataCollator(..., train_on_responses_only = True, "
            "instruction_part = ..., response_part = ...) so masking runs at collate time."
        )

    def _refuse_packing_with_a_foreign_collator(collator):
        """Replacing a custom collator discards its packing; keeping it risks rebuilding `labels` over the mask."""
        if not packing_enabled or _is_known_bypassed_collator(collator): return
        raise ValueError(
            f"Unsloth: `{type(collator).__name__}` holds a processor and does not support "
            "response-only masking, and `packing = True` asks that same collator to build the "
            "packed batch. Both cannot be honoured: replacing it discards its packing, its "
            "`position_ids` and any block-attention inputs, while keeping it risks its "
            "`__call__` rebuilding `labels` over the mask just written. Turn packing off, or "
            "build UnslothVisionDataCollator(..., train_on_responses_only = True, "
            "instruction_part = ..., response_part = ...) so masking runs at collate time."
        )

    # Set when a foreign vision collator is let through to the text path below.
    _bypassed_vision_collator = False
    data_collator = getattr(trainer, "data_collator", None)
    if _is_vision_collator(data_collator):
        masking = getattr(data_collator, "train_on_responses_only", None)
        if callable(masking):
            if mask_out_tokens:
                raise ValueError(
                    f"Unsloth: your {type(data_collator).__name__} already masks responses, so "
                    "mask_out_tokens would be ignored. Pass it to the collator instead: "
                    "UnslothVisionDataCollator(..., mask_out_tokens = [...])."
                )
            return trainer
        is_unsloth = any(b.__name__ == "UnslothVisionDataCollator" for b in type(data_collator).__mro__)
        if not is_unsloth:
            # Text-only runs can trip `_is_vision_collator`, so judge the data; the swap also affects eval splits.
            _eval = getattr(trainer, "eval_dataset", None)
            _eval_splits = list(_eval.values()) if isinstance(_eval, dict) else [_eval]
            _train = getattr(trainer, "train_dataset", None)
            # Raw text is allowed for train too: TRL 0.22.2 leaves it untokenized under its vision collator.
            def _collatable(d):
                return _dataset_is_pretokenized(d) or _split_is_raw_text_only(d)
            if not (
                (_train is None or _collatable(_train))
                and all(_collatable(d) for d in _eval_splits if d is not None)
            ):
                # Cannot configure this collator, so refuse rather than silently leave responses unmasked.
                _hint = ""
                if _unscannable_media_columns:
                    _hint = (
                        f" Column(s) {sorted(_unscannable_media_columns)} may point at "
                        "images/videos/audio and this split cannot be read past its first "
                        "rows to tell, so they are assumed to be media - drop them with "
                        "`dataset.remove_columns([...])` if they are ordinary text."
                    )
                raise ValueError(
                    "Unsloth: Detected a vision data collator that does not support response-only "
                    "masking. Build UnslothVisionDataCollator(..., train_on_responses_only = True, "
                    "instruction_part = ..., response_part = ...) so masking runs at collate time."
                    + _hint
                )
            # Fall through to the dataset-level text path below.
            _refuse_packing_with_a_foreign_collator(data_collator)
            _refuse_packing_that_will_not_happen(
                data_collator,
                lambda: [d for d in [_train] + _eval_splits
                         if d is not None and not _dataset_is_pretokenized(d)])
            _bypassed_vision_collator = True
            print(
                f"Unsloth: `{type(data_collator).__name__}` holds a processor but the "
                "dataset is already tokenized, so response-only masking is applied at "
                "the dataset level (image handling is untouched)."
            )
        else:
            # Parts already on the collator's tokenizer must not be passed again: that hits the "already set" guard.
            coll_proc = getattr(data_collator, "processor", tokenizer)
            coll_tok, _ = _response_tokenizer(coll_proc)
            # The nested call re-reads auto-detected and preset parts; given ones are passed on.
            parts = {} if hasattr(coll_tok, "_unsloth_input_part") or _auto_parts else \
                dict(instruction_part = instruction_part, response_part = response_part)
            _nested = dict(force_match = force_match, tokenizer = coll_proc, return_function = True,
                           last_response_only = last_response_only, mask_out_tokens = mask_out_tokens)
            _validating_parts.quiet = True
            try:
                masker = train_on_responses_only(None, **_nested, **parts)
            except ValueError:
                # The collator's processor may not render text-only probes: keep the parts already resolved.
                if not _auto_parts or hasattr(coll_tok, "_unsloth_input_part"): raise
                masker = train_on_responses_only(
                    None, **_nested, instruction_part = instruction_part, response_part = response_part)
            finally: _validating_parts.quiet = False
            from .vision_utils import _own_collator
            # Another trainer may use the same collator and train on every token.
            trainer.data_collator = _own_collator(data_collator)
            trainer.data_collator.train_on_responses_only = masker
            print(f"Unsloth: Enabled response-only masking on trainer.data_collator, this trainer's own copy of your {type(data_collator).__name__} (image handling kept intact). To check the labels, call trainer.data_collator.")
            return trainer
    pass

    # A pad-delegating collator holding a processor is rebuilt below without packing, so refuse before mapping.
    if _pads_through_a_processor(getattr(trainer, "data_collator", None)):
        _refuse_packing_that_will_not_happen(trainer.data_collator, None)

    # Older TRL collators mask at batch time; the Seq2Seq replacement only pads, so mask before filtering.
    _replacing_trl_masks = (
        not packing_enabled and not is_trl_padding_free_collator(data_collator)
        and hasattr(data_collator, "completion_only_loss")
        and any(cls.__name__ == "DataCollatorForLanguageModeling" and cls.__module__.startswith("trl.")
                for cls in type(data_collator).__mro__)
    )
    if _replacing_trl_masks:
        _response_loss_masks += ("assistant_masks",)
        if data_collator.completion_only_loss:
            _response_loss_masks += ("completion_mask",)

    def _mask_split(dataset, dataset_name):
        # Arrow rows are pyarrow Tables, unreadable here and by a torch DataLoader: return python format.
        fmt = None if isinstance(dataset, IterableDataset) else getattr(dataset, "format", None)
        if isinstance(fmt, dict) and fmt.get("type") == "arrow":
            # `_format_columns`: format["columns"] lists every column when none were selected.
            dataset = dataset.with_format(
                None,
                columns = getattr(dataset, "_format_columns", fmt.get("columns")),
                output_all_columns = fmt.get("output_all_columns", False),
            )
        eval_packing = getattr(_args, "eval_packing", None)
        packed = {"packed": eval_packing} if dataset_name != "train_dataset" and eval_packing is not None else {}
        # Rank 0 first on a file-backed split: the other ranks then load its cached maps.
        with rank_zero_first(dataset):
            raw = dataset
            dataset, masked = _maybe_tokenize_dataset(dataset)
            # Counting would read a whole stream before training starts.
            if untrained_reasoning and dataset_name == "train_dataset" and not isinstance(dataset, IterableDataset):
                reasoning_rows.append(_rows_holding(dataset, untrained_reasoning))
            if dataset is not raw: packed = {"packed": False}
            if isinstance(dataset, IterableDataset):
                dataset = dataset.map(_train_on_responses_only, batch_size = _iterable_batch_size(dataset), batched = True,
                    **({"fn_kwargs": packed} if packed else {}))
                if collator_cut: dataset = dataset.filter(_has_valid_labels)
            elif not masked:
                own = {"fn_kwargs": {"count": True, **packed}} if lost_reasoning else {}
                dataset = dataset.map(_train_on_responses_only, batched = True, num_proc = _effective_num_proc(dataset), **own)
            if _LEFT_OUT in (getattr(dataset, "column_names", None) or ()):
                left_out = list(dataset.with_format(None)[_LEFT_OUT])
                dataset = dataset.remove_columns(_LEFT_OUT)
                left_out_counts.extend(row[0] for row in left_out if row and row[0])
                # A cut chat cannot show whether it reasons: drop it when some answers were left out and every other chat reasons.
                cut = [i for i, row in enumerate(left_out) if row and row[2]]
                if cut and any(row and row[0] for row in left_out) and not any(row and row[1] for row in left_out):
                    cut_counts.append(len(cut))
                    dataset = dataset.filter(_KeepUnlistedRows(cut), with_indices = True, batched = True)
            return _filter_fully_masked(dataset, dataset_name)
    pass

    left_out_counts, cut_counts, reasoning_rows = [], [], []
    # Map both splits before assigning: a raise on eval must not leave train half-masked for a retry.
    _new_train = _new_eval = None
    if hasattr(trainer, "train_dataset") and trainer.train_dataset is not None:
        if not hasattr(trainer.train_dataset, "map"):
            raise TypeError("Unsloth: train_on_responses_only does not work on lists!")
        _new_train = _mask_split(trainer.train_dataset, "train_dataset")
    pass

    if hasattr(trainer, "eval_dataset") and trainer.eval_dataset is not None:
        # DatasetDict subclasses dict, so use isinstance: `type(...) is dict` would miss it.
        if isinstance(trainer.eval_dataset, dict):
            # The caller keeps its own splits: a second trainer may train on all tokens.
            _new_eval = _copy.copy(trainer.eval_dataset)
            for key, value in trainer.eval_dataset.items():
                if not hasattr(value, "map"):
                    raise TypeError("Unsloth: train_on_responses_only does not work on lists!")
                _new_eval[key] = _mask_split(value, f"eval_dataset[{key}]")
        else:
            if not hasattr(trainer.eval_dataset, "map"):
                raise TypeError("Unsloth: train_on_responses_only does not work on lists!")
            _new_eval = _mask_split(trainer.eval_dataset, "eval_dataset")
        pass
    pass
    _tell_lost_reasoning(left_out_counts, cut = sum(cut_counts))
    if any(reasoning_rows):
        rows = sum(reasoning_rows)
        print(
            f"Unsloth: The reasoning of {rows:,} row{'s' * (rows != 1)} is not trained: your response_part keeps only the final answer. "
            "Leave instruction_part and response_part out to train it."
        )
    if _new_train is not None:
        trainer.train_dataset = _new_train
    if _new_eval is not None:
        trainer.eval_dataset = _new_eval
    pass

    # Collators that rebuild labels from a processor already returned above, so what is left here only pads.
    _collator = getattr(trainer, "data_collator", None)
    # TRL's padding-free collator builds position_ids; keep the instance so Unsloth's wrapper survives.
    _padding_free_collator = is_trl_padding_free_collator(_collator)
    # Processors have no `.pad`, so rebuild only collators that provably pad through one.
    _processor_backed = _pads_through_a_processor(_collator)
    # The processor repair is not packing-gated: such a collator fails either way.
    if hasattr(trainer, "data_collator") and (
        _processor_backed or _bypassed_vision_collator
        or (not isinstance(_collator, DataCollatorForSeq2Seq)
            and not packing_enabled and not _padding_free_collator)
    ):
        # Only a seq2seq collator's same-named attributes are sure to mean the same thing here.
        _same_class = _processor_backed and isinstance(_collator, DataCollatorForSeq2Seq)
        # Check for the fields: DataCollatorForTokenClassification does not subclass DataCollatorWithPadding.
        _padding_class = not _same_class and isinstance(
            _collator, _PAD_DELEGATING_COLLATORS
        ) and any(
            hasattr(_collator, _n)
            for _n in ("padding", "max_length", "pad_to_multiple_of")
        )
        # From TRL collators keep only `pad_to_multiple_of`; their other fields, e.g. `max_length`, differ in meaning.
        _trl_rounding = not _same_class and not _padding_class and any(
            _cls.__module__.startswith("trl.") and _cls.__name__ in (
                "DataCollatorForLanguageModeling",
                "DataCollatorForVisionLanguageModeling",
            )
            for _cls in type(_collator).__mro__
        )
        # Keep a custom `label_pad_token_id`: a loss may read the pad value.
        _names = ("model", "padding", "max_length", "pad_to_multiple_of",
                  "label_pad_token_id", "return_tensors") if _same_class else \
                 ("padding", "max_length", "pad_to_multiple_of",
                  "label_pad_token_id", "return_tensors")
        if _trl_rounding: _names = ("pad_to_multiple_of",)
        _kept = {
            name: getattr(_collator, name)
            for name in _names
            if (_same_class or _padding_class or _trl_rounding)
            and hasattr(_collator, name)
        }
        # Without `max_length`, inputs pad to `model_max_length` but labels only to the longest row.
        if _kept.get("padding") == "max_length" and _kept.get("max_length") is None:
            _model_max = getattr(tokenizer, "model_max_length", None)
            if isinstance(_model_max, int) and 0 < _model_max < int(1e20):
                _kept["max_length"] = _model_max
            else:
                _kept["padding"] = True
        _text_collator = DataCollatorForSeq2Seq(tokenizer = tokenizer, **_kept)
        # A processor-backed collator fails on every batch, so it cannot be the media fallback.
        _media_capable = _bypassed_vision_collator and not _processor_backed
        # Media rows need their prompt text, but the text collator cannot tensorize it and must strip it.
        _text_field = getattr(getattr(trainer, "args", None),
                              "dataset_text_field", None) or "text"
        _dispatch_keys = (_MEDIA_COLUMNS | _MULTIMODAL_COLUMNS
                          | _BASE64_MEDIA_COLUMNS | _AMBIGUOUS_MEDIA_COLUMNS
                          | _RAW_SAMPLE_COLUMNS)
        trainer.data_collator = _MediaAwareCollator(
            # Processed splits carry `pixel_values` and similar keys, which only `_MULTIMODAL_COLUMNS` names.
            _text_collator, _collator, _dispatch_keys, _AMBIGUOUS_MEDIA_COLUMNS,
            _RAW_TEXT_COMPANION_COLUMNS | {_text_field},
        ) if _media_capable else _text_collator
        if _media_capable:
            # `remove_unused_columns` would strip media, or `messages` holding it, before the collator dispatches.
            _keep_media_columns(
                trainer,
                _dispatch_keys
                | _MediaAwareCollator._CONVERSATION_KEYS
                # The vision collator needs the prompt that goes with the media.
                | _RAW_TEXT_COMPANION_COLUMNS
                | {_text_field},
            )

        # `tokenizer.pad` stacks every key it is handed, so a leftover raw or ragged column kills the first batch.
        import inspect as _inspect
        def _model_input_columns():
            names = {"input_ids", "attention_mask", "token_type_ids", "labels"}
            holders = [processor, tokenizer]
            holders += [getattr(processor, attr, None) for attr in
                        ("tokenizer", "image_processor", "feature_extractor",
                         "video_processor", "audio_processor")]
            for holder in holders:
                try: names.update(getattr(holder, "model_input_names", None) or ())
                except Exception: pass
            # Unwrap PEFT/compile wrappers: their own forward hides pixel_values.
            names.update(_model_forward_parameter_names(getattr(trainer, "model", None)))
            # Labels read by a custom `compute_loss` are not declared by `forward`.
            names.update(_configured_label_names(trainer))
            names.discard("self")
            # A `forward` declaring `text` must not keep a raw string column no collator can tensorize.
            names -= {getattr(getattr(trainer, "args", None),
                              "dataset_text_field", None) or "text", "text"}
            return names
        _keep_columns = _model_input_columns()
        _text_columns = {getattr(getattr(trainer, "args", None),
                                 "dataset_text_field", None) or "text", "text"}

        import numbers as _numbers
        def _is_tensorizable(value, _depth = 0):
            """Whether `tokenizer.pad(..., return_tensors = 'pt')` can stack this value."""
            if _depth >= 6: return False
            # str before Sequence: it is one, of one-character strings, forever.
            if isinstance(value, (str, bytes, bytearray, dict)) or value is None:
                return False
            # Use the dtype: iterating long arrays is slow, and `numbers` misses `np.int64`.
            kind = getattr(getattr(value, "dtype", None), "kind", None)
            if kind is not None: return kind in "biufc"
            if torch is not None and isinstance(value, torch.Tensor): return True
            if isinstance(value, _numbers.Number): return True
            try: items = list(value)
            except Exception: return False
            return all(_is_tensorizable(v, _depth + 1) for v in items)

        def _untensorizable_columns(dataset):
            """Judges columns by one sampled row; never names a column the model is fed."""
            try: row = next(iter(dataset), None)
            except Exception: return set()
            if not isinstance(row, dict): return set()
            return {k for k, v in row.items()
                    if k not in _keep_columns and not _is_tensorizable(v)}

        def _drop_raw_columns(dataset):
            if dataset is None or not hasattr(dataset, "remove_columns"): return dataset
            try:
                names = getattr(dataset, "column_names", None)
                if names is None: names = list(next(iter(dataset)).keys())
                if isinstance(names, dict): return dataset
                # The opt-out keeps the caller's columns, except those `tokenizer.pad` cannot stack.
                if _keep_every_column:
                    unusable = _text_columns | _untensorizable_columns(dataset)
                    if _replacing_trl_masks:
                        # tokenizer.pad cannot stack ragged masks.
                        unusable = unusable | {"assistant_masks", "completion_mask"}
                    # DataCollatorForSeq2Seq prefers `label` over `labels`, which would discard the response-only masks.
                    if "labels" in names and "label" in names:
                        unusable = unusable | {"label"}
                    drop = [c for c in names if c in unusable]
                else:
                    drop = [c for c in names if c not in _keep_columns]
            except Exception:
                return dataset
            if not drop: return dataset
            print(f"Unsloth: Dropping columns the model is not fed: {sorted(drop)}")
            return dataset.remove_columns(drop)
        if hasattr(trainer, "train_dataset"):
            trainer.train_dataset = _drop_raw_columns(trainer.train_dataset)
        _eval_now = getattr(trainer, "eval_dataset", None)
        if isinstance(_eval_now, dict):
            for _key in list(_eval_now.keys()):
                _eval_now[_key] = _drop_raw_columns(_eval_now[_key])
        elif _eval_now is not None:
            trainer.eval_dataset = _drop_raw_columns(_eval_now)
    pass

    # Eval-only trainers have no train split, and this check calls len() on it.
    from .training_utils import fix_zero_training_loss
    if getattr(trainer, "train_dataset", None) is not None:
        fix_zero_training_loss(None, tokenizer, trainer.train_dataset)
    return trainer
pass


# Reasoning text that chat templates read next to the content of an assistant turn.
_REASONING_KEY_NAMES = ("reasoning_content", "reasoning", "thinking")
# What OpenAI turns carry beside role and content.
_TOOL_KEY_NAMES = ("tool_calls", "tool_call_id", "name")


def _any_turn(dataset, key, in_arrow, in_turn):
    """Answer from Arrow via `in_arrow` when conclusive; otherwise decode rows, since `_indices` can hide a match."""
    found = _any_turn_in_arrow(dataset, key, in_arrow)
    if found is False or (found and dataset._indices is None):
        return found
    return any(in_turn(turn) for row in dataset.select_columns(["conversations"]) for turn in row["conversations"])
pass


def _any_turn_in_arrow(dataset, key, in_arrow):
    import pyarrow as pa
    from datasets.features.features import require_decoding

    if not isinstance(dataset, Dataset) or dataset.format["type"] is not None or require_decoding(dataset.features["conversations"]):
        return None
    found = False
    for rows in dataset.data.column("conversations").chunks:
        if not (pa.types.is_list(rows.type) or pa.types.is_large_list(rows.type)) or rows.null_count:
            return None
        turns = rows.flatten()
        if not pa.types.is_struct(turns.type) or turns.null_count or turns.type.get_field_index(key) < 0:
            return None
        answer = in_arrow(turns.field(key))
        if answer is None:
            return None
        found = found or answer
    return found
pass


def _any_list(values):
    import pyarrow as pa
    if pa.types.is_list(values.type) or pa.types.is_large_list(values.type):
        return values.null_count < len(values)
    return False if pa.types.is_null(values.type) or pa.types.is_string(values.type) else None
pass


def standardize_data_formats(
    dataset,
    tokenizer             = None,
    aliases_for_system    = ["system",],
    aliases_for_user      = ["user", "human", "input",],
    aliases_for_assistant = ["gpt", "assistant", "output",],
    batch_size            = 1000,
    num_proc              = None,
    include_system_column = True,
):
    """Standardize ShareGPT-style `conversations` to HF role/content turns; alias lists map source role names."""
    import collections
    import itertools

    # VLMs need list-valued content parts; text models use a plain string.
    is_vlm = False
    if tokenizer is not None:
        if hasattr(tokenizer, "image_processor") or hasattr(tokenizer, "tokenizer"):
            is_vlm = True

    column_names = set(next(iter(dataset)).keys())
    if "conversations" not in column_names:
        return dataset

    examples = itertools.islice(dataset, 10)
    uniques = collections.defaultdict(list)
    for example in examples:
        for message in example["conversations"]:
            for key, value in message.items():
                uniques[key].append(value)
    pass

    # Reasoning may start after the sampled rows, so the declared type decides.
    reasoning_keys = ()
    turn_features  = None
    names = set(str(key).strip().lower() for key in uniques)
    conventional_fields = not names.isdisjoint(_ROLE_KEY_NAMES) and not names.isdisjoint(_CONTENT_KEY_NAMES)
    if conventional_fields:
        turns = (getattr(dataset, "features", None) or {}).get("conversations")
        turn_features = turns[0] if isinstance(turns, list) else getattr(turns, "feature", None)
        reasoning_keys = () if is_vlm else _REASONING_KEY_NAMES
        if isinstance(turn_features, dict):
            reasoning_keys = tuple(
                key for key in reasoning_keys
                if getattr(turn_features.get(key), "dtype", None) in ("string", "large_string")
            )
        for key in reasoning_keys:
            if all(value is None or type(value) is str for value in uniques.get(key, ())):
                uniques.pop(key, None)
    pass

    # OpenAI turns: a call's content may be null, and the first call may come after the sample.
    tool_keys = ()
    has_calls = "role" in uniques and ("tool_calls" in uniques or "tool_calls" in (turn_features or ()))
    if has_calls:
        # A column of nulls is plain data.
        has_calls = any(isinstance(value, list) for value in uniques.get("tool_calls", ()))
        if not has_calls and not isinstance(dataset, IterableDataset):
            has_calls = _any_turn(dataset, "tool_calls", _any_list, lambda message: isinstance(message.get("tool_calls"), list))
    # A stream cannot be searched first, so each later conversation is checked for calls.
    late_calls = isinstance(dataset, IterableDataset) and "role" in uniques and not has_calls
    if has_calls:
        tool_keys = _TOOL_KEY_NAMES
        for key in tool_keys: uniques.pop(key, None)
        if any(type(value) is str for value in uniques.get("content", ())):
            uniques["content"] = [value for value in uniques["content"] if value is not None]
    pass

    # Null / numeric per-turn metadata (SlimOrca, OpenHermes-2.5 "weight") is never the role or the text.
    for key in list(uniques.keys()):
        values = uniques[key]
        if all(type(value) is str for value in values):
            continue
        # A null role / content column in the sample must raise, not hand its place to another field.
        if str(key).strip().lower() in _ROLE_KEY_NAMES + _CONTENT_KEY_NAMES:
            raise RuntimeError("Unsloth: Cannot standardize non text datasets!")
        if all(value is None or type(value) in (int, float, bool) for value in values):
            del uniques[key]
            continue
        raise RuntimeError("Unsloth: Cannot standardize non text datasets!")
    pass

    if len(uniques.keys()) != 2:
        raise RuntimeError(
            f"Unsloth: Cannot standardize this dataset. Each message in `conversations` must have "
            f"exactly 2 text fields (a role and its content), but found {len(uniques.keys())}: "
            f"{sorted(uniques.keys())}. Remove the extra fields first, for example with `dataset.map`."
        )
    pass

    first, second = uniques
    all_aliases = set(
        _normalize_role_alias(alias)
        for alias in (aliases_for_system + aliases_for_user + aliases_for_assistant)
    )
    # A caller who gives one of these roles another meaning decides for all of them.
    tool_roles = ("tool",) if tool_keys else _TOOL_ROLE_NAMES
    if not all_aliases.isdisjoint(tool_roles): tool_roles = ()
    all_aliases.update(tool_roles)

    # Message text like "assistant" must not hide an unknown role.
    named_role_keys = [key for key in uniques if str(key).strip().lower() in _ROLE_KEY_NAMES]
    if conventional_fields:
        role_key = named_role_keys[0]
    else:
        alias_keys = [
            key for key in uniques
            if all(_normalize_role_alias(value) in all_aliases for value in uniques[key])
        ]
        if len(alias_keys) == 1:
            role_key = alias_keys[0]
        elif len(alias_keys) == 2 and len(named_role_keys) == 1:
            role_key = named_role_keys[0]
        else:
            role_key = first if len(set(uniques[first])) < len(set(uniques[second])) else second
    content_key = second if first == role_key else first

    roles = {_normalize_role_alias(value) for value in uniques[role_key]}
    leftover_aliases = roles - all_aliases
    if leftover_aliases:
        raise TypeError(
            f"Unsloth: {list(leftover_aliases)} are not in aliases. Please update aliases."
        )
    pass

    # Normalizing can merge aliases kept apart (Human, human); refuse, don't silently relabel.
    aliases_mapping = {role: role for role in tool_roles}
    for group, role in (
        (aliases_for_system, "system"),
        (aliases_for_user, "user"),
        (aliases_for_assistant, "assistant"),
    ):
        for x in group:
            key = _normalize_role_alias(x)
            previous = aliases_mapping.get(key)
            if previous is not None and previous != role:
                raise TypeError(
                    f"Unsloth: the alias {x!r} normalizes to {key!r}, which is already "
                    f"mapped to {previous!r}, so it cannot also mean {role!r}. Alias "
                    f"lists are compared case insensitively and without surrounding "
                    f"whitespace; give each role aliases that differ by more than that."
                )
            aliases_mapping[key] = role
    if late_calls: aliases_mapping.setdefault("tool", "tool")

    system_column = None
    if include_system_column:
        system_column = next((name for name in _SYSTEM_COLUMN_NAMES if name in column_names), None)
        declared = (getattr(dataset, "features", None) or {}).get(system_column)
        if declared is not None and getattr(declared, "dtype", None) not in ("string", "large_string"):
            system_column = None
    if system_column is not None:
        print(
            f"Unsloth: Text in column `{system_column}` becomes the system turn of each conversation that has none. "
            f"If your own code already adds it, or your chat template has no system role, "
            f"pass `include_system_column = False`."
        )

    # Later rows of a non-iterable dataset cannot add columns to the turns, so look before the first batch fixes them.
    has_tool_turns = bool(tool_keys) or not roles.isdisjoint(tool_roles)
    if not has_tool_turns and tool_roles and "tools" in column_names and not isinstance(dataset, IterableDataset):
        is_tool_role = lambda value: type(value) is str and _normalize_role_alias(value) in tool_roles
        def any_tool_role(values):
            import pyarrow as pa
            if not (pa.types.is_string(values.type) or pa.types.is_large_string(values.type)): return None
            return any(map(is_tool_role, values.unique().to_pylist()))
        has_tool_turns = _any_turn(dataset, role_key, any_tool_role, lambda message: is_tool_role(message[role_key]))

    # The memo is capped so a dataset cannot grow it without bound.
    _ALIAS_MEMO_LIMIT = 64

    def _standardize_dataset(examples):
        convos = examples["conversations"]
        all_convos = []
        lookup = aliases_mapping.get
        for convo in convos:
            new_convo = []
            keep_keys = tool_keys
            if late_calls and any(isinstance(message.get("tool_calls"), list) for message in convo):
                keep_keys = _TOOL_KEY_NAMES
            for message in convo:
                raw_role = message[role_key]
                role = lookup(raw_role)
                if role is None:
                    if type(raw_role) is not str:
                        raise RuntimeError("Unsloth: Cannot standardize non text datasets!")
                    normalized_role = _normalize_role_alias(raw_role)
                    role = lookup(normalized_role)
                    if role is None:
                        raise TypeError(
                            f"Unsloth: {[normalized_role]} are not in aliases. Please update aliases."
                        )
                    if len(aliases_mapping) < _ALIAS_MEMO_LIMIT:
                        aliases_mapping[raw_role] = role
                    pass
                pass
                text = message[content_key]
                if text is None and keep_keys and message.get("tool_calls"): text = ""
                if type(text) is not str:
                    raise RuntimeError("Unsloth: Cannot standardize non text datasets!")
                x = {"role" : role, "content" : text}
                for key in keep_keys:
                    if message.get(key) is not None: x[key] = message[key]
                new_convo.append(x)
            pass
            if any(x["role"] in (*_TOOL_ROLE_NAMES, "tool") for x in new_convo):
                if not has_tool_turns and not isinstance(dataset, IterableDataset):
                    # The first batch of 1000 may have fixed the columns without tool_calls.
                    raise TypeError(
                        "Unsloth: Tool turns first appear after the sampled rows. Add a `tools` column to the dataset, "
                        "or move a row with tool turns to the front."
                    )
                _link_tool_turns(new_convo)
            if is_vlm:
                for x in new_convo: x["content"] = [ {"type" : "text", "text" : x["content"]} ]
            all_convos.append(new_convo)
        pass
        for key in reasoning_keys:
            for convo, new_convo in zip(convos, all_convos):
                for message, x in zip(convo, new_convo):
                    value = message.get(key)
                    if type(value) is str: x[key] = value
        # Last, since the reasoning pass above pairs old and new turns by position.
        if system_column is not None and system_column in examples:
            for convo, system in zip(all_convos, examples[system_column]):
                if not isinstance(system, str) or not system.strip() or not convo:
                    continue
                if any(x["role"] == "system" for x in convo):
                    continue
                # to_sharegpt with a merged_prompt may already have put the system text here.
                first = convo[0]["content"][0]["text"] if is_vlm else convo[0]["content"]
                if first.lstrip().startswith(system.strip()):
                    continue
                if is_vlm: system = [ {"type" : "text", "text" : system} ]
                convo.insert(0, {"role" : "system", "content" : system})
        return { "conversations" : all_convos, }
    pass

    dataset_map_kwargs = {
        'batched': True,
        'batch_size': batch_size,
    }

    if not isinstance(dataset, IterableDataset):
        # get_dataset_num_proc avoids num_proc=1, which is a Pool(1) on datasets >= 4.1.
        from .dataset_num_proc import environment_override, get_dataset_num_proc
        # Per-row work is tiny, so a pool mostly pickles shards: in-memory defaults stay in process.
        if (
            num_proc is None
            and not getattr(dataset, "cache_files", None)
            and not environment_override()[0]
        ):
            dataset_map_kwargs['num_proc'] = None
        else:
            dataset_map_kwargs['num_proc'] = get_dataset_num_proc(num_proc)
        dataset_map_kwargs['desc'] = "Unsloth: Standardizing formats"
        if (reasoning_keys or has_tool_turns) and isinstance(turn_features, dict):
            # Without explicit features the first batch fixes the type; if it lacks reasoning or calls, later batches lose them.
            text = Value("string")
            turn = {"role" : text, "content" : [ {"type" : text, "text" : text} ] if is_vlm else text}
            turn.update((key, turn_features[key]) for key in reasoning_keys)
            if tool_keys:
                turn.update((key, turn_features[key]) for key in tool_keys if key in turn_features)
            elif has_tool_turns:
                call = {"id" : text, "type" : text, "function" : {"name" : text, "arguments" : text}}
                turn.update(tool_calls = [call], tool_call_id = text)
            dataset_map_kwargs['features'] = Features({**dataset.features, "conversations" : [turn]})

    return dataset.map(
        _standardize_dataset,
        **dataset_map_kwargs
    )
pass


_MEDIA_COLUMN_NAMES = ("image", "images", "video", "videos", "audio", "audios")


def _first_conversation_turn(row):
    """The first turn of a text row's `conversations`, or None if these are no chat turns."""
    turns = row.get("conversations")
    if not isinstance(turns, list) or not turns or not isinstance(turns[0], dict): return None
    # LLaVA rows mark their pictures as plain text, which only a vision collator can place.
    if any(name in row for name in _MEDIA_COLUMN_NAMES): return None
    turn = turns[0]
    # TRL reads these two keys even where they hold None, and then trains rows without their turns.
    if turn.get("role") is None and "from" in turn and "value" in turn: return turn
    has = lambda names: any(turn.get(name) is not None for name in names)
    return turn if has(_ROLE_KEY_NAMES) and has(_CONTENT_KEY_NAMES + ("tool_calls",)) else None
pass


def _has_other_role_names(dataset, key):
    import itertools
    import pyarrow as pa

    in_turn = lambda turn: _is_other_role_name(turn.get(key))
    if isinstance(dataset, IterableDataset):
        return any(in_turn(turn) for row in itertools.islice(dataset, 10) for turn in row["conversations"])
    def in_arrow(values):
        if not (pa.types.is_string(values.type) or pa.types.is_large_string(values.type)): return None
        return any(map(_is_other_role_name, values.unique().to_pylist()))
    return _any_turn(dataset, key, in_arrow, in_turn)
pass


def _refuse_filled(row, names):
    for name in names:
        if row[name] is not None:
            raise ValueError(
                f"Unsloth: `{name}` is None in the first row, but not in this one: {str(row[name])[:200]}. Put all chats "
                f"into one column, or leave the rows without `{name}` out with `dataset.filter`."
            )
    return {}
pass


def _without_empty_columns(dataset, text_field):
    # All Unsloth Zoo code licensed under LGPLv3
    # A copy: a generator may hand out the user's own rows.
    first = dict(next(iter(dataset), {}))
    if "input_ids" in first or "labels" in first: return dataset
    has = lambda name: first.get(name) is not None
    pair = ["prompt", "completion"]
    if text_field in ("messages", "conversations") and has(text_field) and all(name in first and not has(name) for name in pair):
        dataset = _without_columns(dataset, pair)
        for name in pair: first.pop(name)
    if _first_conversation_turn(first) is None: return dataset
    if text_field == "conversations":
        if "messages" in first: dataset = dataset.remove_columns("messages")
        first.pop("messages", None)
        text_field = "text"
    if has("messages") or has(text_field) or (has("prompt") and has("completion")): return dataset
    names = [name for name in first if name in ("messages", "prompt", "completion", text_field) and first[name] is None]
    return _without_columns(dataset, names) if names else dataset
pass


def _without_columns(dataset, names):
    if isinstance(dataset, IterableDataset):
        return dataset.map(_refuse_filled, fn_kwargs = {"names" : names}, remove_columns = names)
    for name in names:
        if dataset.data.column(name).null_count < len(dataset.data):
            for value in dataset[name]: _refuse_filled({name : value}, [name])
    return dataset.remove_columns(names)
pass


def _conversations_as_messages(dataset, num_proc = None):
    """`conversations` as `messages`: role / content turns as they are, ShareGPT's keys and role names standardized."""
    # All Unsloth Zoo code licensed under LGPLv3
    first = next(iter(dataset))
    turn = _first_conversation_turn(first)
    if (
        turn.get("role") is None or "content" not in turn
        or any(name in first for name in _SYSTEM_COLUMN_NAMES)
        or _has_other_role_names(dataset, "role")
    ):
        dataset = standardize_data_formats(dataset, num_proc = num_proc)
    elif isinstance(dataset, IterableDataset):
        dataset = dataset.map(_standardize_named_turns)
    return dataset.rename_column("conversations", "messages")
pass


from datasets import (Dataset, Features, IterableDataset, Value,)
from datasets.formatting.formatting import LazyBatch
from .datasets_video_reader import patch_datasets_missing_video_reader
patch_datasets_missing_video_reader()
try:
    from trl.trainer.utils import ConstantLengthDataset
except:
    # TRL 0.20.0 removes ConstantLengthDataset
    ConstantLengthDataset = None


_TRL_COLLATOR_APPLIES_MASKS = None
def _trl_collator_mask_probe():
    global _TRL_COLLATOR_APPLIES_MASKS
    if _TRL_COLLATOR_APPLIES_MASKS is None:
        try:
            from trl.trainer.sft_trainer import DataCollatorForLanguageModeling as _TRLCollator
            collator = _TRLCollator(pad_token_id = 0)
            def masked(**row):
                return bool(collator([{"input_ids": [1, 2], **row}])["labels"][0, 0] == -100)
            _TRL_COLLATOR_APPLIES_MASKS = (
                masked(assistant_masks = [0, 1]),
                masked(completion_mask = [0, 1]) and not masked(labels = [-100, 2]),
            )
        except Exception:
            _TRL_COLLATOR_APPLIES_MASKS = (True, False)
    return _TRL_COLLATOR_APPLIES_MASKS
pass


def trl_collator_applies_masks():
    # TRL >= 1.7 builds labels from the mask columns in _prepare_dataset; its collator ignores them.
    return _trl_collator_mask_probe()[0]
pass


def trl_collator_ignores_labels(collator = None):
    # TRL 0.18: its collator applies completion_mask, never "labels"; other collators read only "labels".
    if not _trl_collator_mask_probe()[1]:
        return False
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling as _TRLCollator
    return collator is None or isinstance(collator, _TRLCollator)
pass

def _chat_template_batches_like_rows(processing_class, tokenizer):
    # Other backends (mistral-common) may not batch like one call per row.
    try:
        from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast, ProcessorMixin
    except Exception:
        return False
    return isinstance(tokenizer, (PreTrainedTokenizer, PreTrainedTokenizerFast)) and (
        tokenizer is processing_class or isinstance(processing_class, ProcessorMixin))
pass


def _is_conversation(messages):
    # apply_chat_template reads a list whose first item is a list as a batch.
    return isinstance(messages, list) and len(messages) != 0 and all(isinstance(m, dict) for m in messages)
pass


def _only_text(messages):
    return all(
        isinstance(part, dict) and part.get("type") == "text"
        for m in messages if isinstance(m.get("content"), (list, tuple)) for part in m["content"]
    )
pass


_SINGLE_CHAT_KWARGS = {
    "tools", "tokenize", "padding", "pad_to_multiple_of", "truncation", "max_length", "return_tensors", "return_dict", "documents",
    "return_assistant_tokens_mask", "sanitize_control_tokens", "tokenizer_kwargs", "processor_kwargs",
}


def _group_chats(rows, *chats):
    groups = {}
    for i, row in enumerate(rows):
        own = row.get("chat_template_kwargs") or {}
        if _SINGLE_CHAT_KWARGS.isdisjoint(own) and all(_is_conversation(chat[i]) for chat in chats):
            groups.setdefault(repr((row.get("tools"), own)), []).append(i)
    return [(_row_tools(rows[at[0]]) or None, rows[at[0]].get("chat_template_kwargs") or {}, at) for at in groups.values()]
pass


def _tokenize_chats(processing_class, chats, groups, shared_kwargs, assistant_masks, **kwargs):
    import inspect
    tokenizer = getattr(processing_class, "tokenizer", processing_class)
    is_processor = tokenizer is not processing_class
    no_padding = {}
    if is_processor:
        takes = inspect.signature(processing_class.apply_chat_template).parameters
        no_padding = {"processor_kwargs": {"padding": False}} if "processor_kwargs" in takes else {"padding": False}
    direct = assistant_masks or getattr(tokenizer, "sanitize_control_tokens", False) or not is_processor and len(groups) == 1
    ids, masks, texts = {}, {}, {}

    def keep(at, out):
        rows = out["input_ids"]
        row_masks = out["assistant_masks"] if assistant_masks else [None] * len(at)
        _check_batch_lengths(at, rows, row_masks)
        if is_processor and any(0 in mask for mask in out.get("attention_mask", ())):
            raise ValueError("Unsloth: the processor padded the rows")
        ids.update(zip(at, map(list, rows)))
        masks.update(zip(at, row_masks))

    for tools, own, at in groups:
        group = [chats[i] for i in at]
        settings = {"tools": tools, **own, **shared_kwargs}
        if direct or is_processor and own:
            keep(at, processing_class.apply_chat_template(
                group, tokenize = True, return_dict = True, return_assistant_tokens_mask = assistant_masks,
                **no_padding, **settings, **kwargs))
            bos = getattr(tokenizer, "bos_token_id", None)
            if is_processor and bos is not None and len({tuple(x == bos for x in ids[i][:2]) for i in at}) > 1:
                raise ValueError("Unsloth: only some of the chats start with BOS")
        else:
            rendered = processing_class.apply_chat_template(group, tokenize = False, **settings, **kwargs)
            _check_batch_lengths(at, rendered)
            texts.update(zip(at, rendered))
    # A processor adds special tokens only to a text without BOS, so the texts are split on that.
    bos_token = getattr(tokenizer, "bos_token", None)
    for bare in (False, True):
        at = [i for i in texts if (is_processor and not _starts_with_bos(texts[i], bos_token)) is bare]
        if at:
            special = {} if bare else {"add_special_tokens": False}
            if is_processor: special["return_tensors"] = None
            keep(at, processing_class(text = [texts[i] for i in at], padding = False, **special))
    at = sorted(ids)
    return at, [ids[i] for i in at], [masks[i] for i in at]
pass


def _batched_columns(dataset):
    # Batch columns match row reads only with no format set; IterableDataset stays row by row.
    return isinstance(dataset, Dataset) and getattr(dataset, "format", {}).get("type", None) is None
pass


def _rows_with_target(*masks):
    import numpy as np
    import pyarrow as pa
    offsets = target = None
    for mask in masks:
        column = mask.combine_chunks()
        if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)): break
        values = column.flatten()
        if column.null_count or values.null_count or not pa.types.is_integer(values.type): break
        ends = np.asarray(column.offsets, dtype = np.int64)
        ends = ends - ends[0]
        if offsets is not None and not np.array_equal(offsets, ends): break
        kept = np.asarray(values) != 0
        offsets, target = ends, kept if target is None else target & kept
    else:
        return _any_per_row(target, offsets).tolist()
    return [any(map(all, zip(*row))) for row in zip(*(mask.to_pylist() for mask in masks))]
pass


def _drop_rows_without_target(dataset, mask_columns):
    """A map-style Dataset losing no rows is returned as-is: a filter's indices mapping slows later maps."""
    if _batched_columns(dataset):
        kept = dataset.with_format("arrow").filter(_rows_with_target, batched = True, input_columns = mask_columns)
        kept = kept.with_format(None, columns = dataset._format_columns, output_all_columns = dataset._output_all_columns)
    elif len(mask_columns) == 1:
        column = mask_columns[0]
        kept = dataset.filter(lambda row: any(row[column]))
    else:
        kept = dataset.filter(lambda row: any(map(all, zip(*(row[x] for x in mask_columns)))))
    return dataset if isinstance(dataset, Dataset) and len(kept) == len(dataset) else kept
pass


# Rows with these hold placeholder tokens that must match them, so their tokens cannot be cut.
_MEDIA_INPUTS = ("pixel_values", "input_features", "input_values", "audio_values", "input_audio_embeds")


def _same_length(value, length):
    if value is None or isinstance(value, (str, bytes, dict)): return False
    try:
        return len(value) == length
    except TypeError:
        return False
pass


def _cut_token_row(row, cap, keep_end):
    length = len(row["input_ids"])
    if length <= cap: return {}
    cut = slice(length - cap, None) if keep_end else slice(cap)
    return {name: value[cut] for name, value in row.items() if _same_length(value, length)}
pass


def _cut_token_table(table, cap, keep_end):
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    lengths = np.asarray(pc.list_value_length(table["input_ids"].combine_chunks()))
    kept = np.minimum(lengths, cap)
    ends = np.cumsum(kept)
    for i, name in enumerate(table.column_names):
        column = table.column(i).combine_chunks()
        if isinstance(column, pa.ChunkedArray): column = column.chunk(0)
        if not pa.types.is_nested(column.type) or pa.types.is_struct(column.type): continue
        if column.null_count or not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)):
            rows = [
                (row[n - cap:] if keep_end else row[:cap]) if n > cap and _same_length(row, n) else row
                for row, n in zip(column.to_pylist(), lengths.tolist())
            ]
            table = table.set_column(i, name, pa.array(rows, type = pa.list_(column.type.value_type)))
            continue
        offsets = np.asarray(column.offsets, dtype = np.int64)
        if not np.array_equal(np.diff(offsets), lengths): continue
        starts = offsets[1:] - kept if keep_end else offsets[:-1]
        picked = np.repeat(starts - (ends - kept), kept) + np.arange(kept.sum())
        table = table.set_column(i, name, type(column).from_arrays(
            pa.array(np.concatenate([[0], ends]), type = pa.int64()).cast(
                pa.int64() if pa.types.is_large_list(column.type) else pa.int32()),
            column.values.take(pa.array(picked)),
        ))
    return table
pass


def _cut_row_has_target(row, cap, targets):
    if len(row["input_ids"]) != cap: return True
    columns = [
        [x != -100 for x in row[name]] if name == "labels" else row[name]
        for name in targets if row.get(name) is not None
    ]
    return len(columns) == 0 or any(map(all, zip(*columns)))
pass


def _cut_rows_with_target(input_ids, *columns, cap, targets):
    import pyarrow as pa
    import pyarrow.compute as pc
    masks = []
    for name, column in zip(targets, columns):
        if name == "labels":
            column = column.combine_chunks()
            column = pa.chunked_array([pa.ListArray.from_arrays(
                column.offsets.cast(pa.int32()), pc.not_equal(column.values, -100).cast(pa.int8()))])
        masks.append(column)
    at_cap = pc.equal(pc.list_value_length(input_ids), cap).to_pylist()
    return [found or not cut for found, cut in zip(_rows_with_target(*masks), at_cap)]
pass


def _longest_token_row(dataset):
    import pyarrow as pa
    import pyarrow.compute as pc
    column = dataset.data.column("input_ids")
    if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type) or
            pa.types.is_fixed_size_list(column.type)): return None
    lengths = pc.list_value_length(column)
    if dataset._indices is not None: lengths = lengths.take(dataset._indices.column(0))
    return pc.max(lengths).as_py() or 0
pass


def _cut_tokenized_rows(dataset, column_names, args, cap, targets):
    mode = getattr(args, "truncation_mode", None) or "keep_start"
    if not isinstance(cap, int) or cap <= 0 or mode not in ("keep_start", "keep_end"): return dataset
    if "input_ids" not in column_names or "seq_lengths" in column_names: return dataset
    if any(media in name for name in column_names for media in _MEDIA_INPUTS): return dataset
    fn_kwargs = {"cap": cap, "keep_end": mode == "keep_end"}
    target_kwargs = {"cap": cap, "targets": targets}
    if isinstance(dataset, IterableDataset):
        if dataset.__dict__.get("_unsloth_truncated_to", cap + 1) <= cap: return dataset
        dataset = dataset.map(_cut_token_row, fn_kwargs = fn_kwargs)
        return dataset.filter(_cut_row_has_target, fn_kwargs = target_kwargs) if targets else dataset
    if not isinstance(dataset, Dataset) or dataset._format_type == "custom": return dataset
    longest = _longest_token_row(dataset)
    if longest is None or longest <= cap: return dataset
    targets = target_kwargs["targets"] = [name for name in targets if name in dataset.features]
    from dataclasses import replace
    # A fixed width would refuse the shorter rows.
    features = dataset.features.copy()
    for name, feature in dataset.features.items():
        if getattr(feature, "length", -1) == longest: features[name] = replace(feature, length = -1)
    cut = dataset.with_format("arrow").map(
        _cut_token_table, batched = True, fn_kwargs = fn_kwargs, features = features,
        desc = f"Unsloth: Cutting rows to max_length = {cap}", **_map_to_disk_kwargs(dataset),
    )
    if targets:
        cut = cut.filter(
            _cut_rows_with_target, batched = True, input_columns = ["input_ids", *targets],
            fn_kwargs = target_kwargs,
        )
        if len(cut) == 0:
            raise ValueError(
                f"Unsloth: cutting the rows to `max_length = {cap}` left no token to train on in any of them. "
                "Raise `max_length`, or set `truncation_mode = \"keep_end\"` if the answers are at the end."
            )
    return cut.with_format(
        dataset._format_type, columns = dataset._format_columns,
        output_all_columns = dataset._output_all_columns, **dataset._format_kwargs,
    )
pass


def _after_tool_results(row, start, stop, tail, joins, merged):
    # A tool can quote the closer. Only resume after the last completed result.
    answer = -1
    core, limit = tail[:-1], stop - len(tail) + 1
    while start < limit:
        pos = _find_run(row, core, start, limit)
        if pos < 0:
            break
        join = next((j for j in joins if j and pos + len(j) <= stop and row[pos:pos+len(j)] == j), None)
        if join:
            answer = -1
            start = pos + len(join)
        elif row[pos:pos+len(tail)] == tail:
            answer = start = pos + len(tail)
        elif len(merged) == len(tail) and row[pos:pos+len(merged)] == merged:
            answer = start = pos + len(merged) - 1
        else:
            start = pos + 1
    return answer


def _check_batch_lengths(batch_rows, *columns):
    for column in columns:
        if len(column) != len(batch_rows):
            raise ValueError("Unsloth: batched chat template returned a different number of rows")
pass


_CHECKED_ROWS = 8


def _rows_to_check(rows, seen, first):
    def names(x): return frozenset(k for k, v in x.items() if v is not None)
    at = set(range(0, len(rows), -(-len(rows) // _CHECKED_ROWS))) if first and rows else set()
    for i, row in enumerate(rows):
        if len(seen) >= 64: break
        turns = [m for value in row.values() if isinstance(value, list) for m in value if isinstance(m, dict) and "role" in m]
        kinds = {(m["role"], m is turns[0], names(m), bool(m.get("content")), _only_text([m])) for m in turns}
        kinds.add((bool(row.get("tools")), names(row.get("chat_template_kwargs") or {})))
        if not kinds <= seen:
            seen |= kinds
            at.add(i)
    return sorted(at)
pass


def _row_parts(rows, most = 8_000_000):
    # Characters per tokenizer call: its output takes about 100 bytes a token until it is read.
    def size(x):
        if isinstance(x, str): return len(x)
        return sum(map(size, x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list)) else 0
    parts, total = [[]], 0
    for row in rows:
        length = size(row)
        if parts[-1] and total + length > most:
            parts.append([])
            total = 0
        parts[-1].append(row)
        total += length
    return parts
pass


def _batched_rows(tokenize_row, tokenize_rows, check = False):
    together, seen = True, set()

    def tokenize_batch(batch):
        nonlocal together
        columns = list(batch.keys())
        n = len(batch[columns[0]]) if columns else 0
        rows = [{column: batch[column][i] for column in columns} for i in range(n)]
        if together:
            try:
                results = [result for part in _row_parts(rows) for result in tokenize_rows(part)]
                if check and any(tokenize_row(rows[i]) != results[i] for i in _rows_to_check(rows, seen, not seen)):
                    raise ValueError("Unsloth: a batch gives other tokens than its rows")
            except Exception:
                together = False
        if not together:
            results = [tokenize_row(row) for row in rows]
        if not results:
            return {}
        return {key: [result[key] for result in results] for key in results[0]}
    return tokenize_batch
pass


def _row_tools(example):
    tools = example.get("tools")
    return _json.loads(tools) if isinstance(tools, str) else tools


_MAP_TO_DISK_DIR = None
# Windows cannot delete memory-mapped files still alive at atexit; the next run sweeps them.
_SWEEP_STALE_MAP_DIRS = __import__("os").name == "nt"


def _sweep_stale_map_dirs(parent):
    import os
    import re
    import shutil

    try:
        import psutil

        for name in os.listdir(parent):
            matched = re.match(r"unsloth_dataset_(\d+)_", name)
            if matched is None or int(matched.group(1)) == os.getpid():
                continue
            if not psutil.pid_exists(int(matched.group(1))):
                shutil.rmtree(os.path.join(parent, name), ignore_errors = True)
    except Exception:
        pass


@_contextlib.contextmanager
def _tokenizer_threads(num_proc):
    """Lend map() the tokenizer's threads when it has no workers and unsloth_zoo turned them off at import."""
    import os, sys

    zoo = sys.modules.get("unsloth_zoo")
    forked = sys.platform != "win32" and getattr(zoo, "_TOKENIZER_THREADS_PID", None) != os.getpid()
    if num_proc is not None or forked:
        yield
        return
    value = os.environ.get("TOKENIZERS_PARALLELISM")
    if value is None:
        # datasets' map(num_proc) leaves "false" in the process environment, unseen by os.environ.
        os.unsetenv("TOKENIZERS_PARALLELISM")
    if value != "False" or not getattr(zoo, "_TOKENIZER_THREADS_OFF", False):
        yield
        return
    # Unset, not "true": only then do tokenizers disable themselves in a process another thread forks.
    del os.environ["TOKENIZERS_PARALLELISM"]
    try:
        yield
    finally:
        os.environ["TOKENIZERS_PARALLELISM"] = "False"


def _tokenizer_has_threads():
    import os

    with _tokenizer_threads(None):
        value = os.environ.get("TOKENIZERS_PARALLELISM")
    return value is None or value.lower() not in ("", "off", "false", "f", "no", "n", "0")


def _map_to_disk_kwargs(dataset):
    """map() kwargs to memory-map an in-memory dataset's result from a temp file; by default only for large data."""
    global _MAP_TO_DISK_DIR
    import os

    mode = os.environ.get("UNSLOTH_DATASET_MAP_TO_DISK", "auto").strip().lower()
    if mode in ("0", "false", "off", "no"):
        return {}
    try:
        if not isinstance(dataset, Dataset) or dataset.cache_files:
            return {}
        source_bytes = int(dataset.data.nbytes)
        if mode not in ("1", "true", "on", "yes"):
            try:
                min_mb = float(os.environ.get("UNSLOTH_DATASET_MAP_TO_DISK_MIN_MB", "128"))
            except ValueError:
                min_mb = 128.0
            if source_bytes < min_mb * 2**20:
                return {}
        import shutil
        import tempfile
        import uuid

        if _MAP_TO_DISK_DIR is None or not os.path.isdir(_MAP_TO_DISK_DIR):
            parent = os.environ.get("UNSLOTH_DATASET_MAP_TO_DISK_DIR") or tempfile.gettempdir()
            if shutil.disk_usage(parent).free < 4 * source_bytes:
                return {}
            if _SWEEP_STALE_MAP_DIRS:
                _sweep_stale_map_dirs(parent)
            _MAP_TO_DISK_DIR = tempfile.mkdtemp(prefix = f"unsloth_dataset_{os.getpid()}_", dir = parent)
            import atexit

            atexit.register(shutil.rmtree, _MAP_TO_DISK_DIR, ignore_errors = True)
        elif shutil.disk_usage(_MAP_TO_DISK_DIR).free < 4 * source_bytes:
            return {}
        return {"cache_file_name": os.path.join(_MAP_TO_DISK_DIR, f"tokenized_{uuid.uuid4().hex}.arrow")}
    except Exception:
        return {}


_PACK_MAX_WORKERS = 8
_PACK_MIN_ROWS_FOR_WORKERS = 40_000


class _SameRowsWhenPacked(Dataset):
    def map(self, function = None, *args, num_proc = None, batch_size = 1000, **kwargs):
        from datasets import concatenate_datasets
        from datasets.fingerprint import Hasher
        dataset = _copy.copy(self)
        dataset.__class__ = Dataset
        # datasets reuses cached rows whatever worker count made them, so the fingerprint must change.
        dataset._fingerprint = Hasher.hash((self._fingerprint, "packed alike for any num_proc"))
        kwargs["batch_size"] = batch_size
        # Whole 8-batch units let 1, 2, 4 or 8 workers split shared on the same batch edges.
        shared = _PACK_MAX_WORKERS * (batch_size or 0)
        shared = len(dataset) // shared * shared if shared > 0 else 0
        dataset._unsloth_batches_aligned = True  # lets temporary_patches/datasets_same_rows.py pass this dataset's maps
        if not dataset.cache_files or not shared or shared < min(_PACK_MIN_ROWS_FOR_WORKERS, 1_000 * batch_size):
            return dataset.map(function, *args, **kwargs)
        workers = min(num_proc or 1, _PACK_MAX_WORKERS)
        workers = 1 << (workers.bit_length() - 1)
        parts = [dataset.select(range(shared))]
        if shared < len(dataset):
            parts.append(dataset.select(range(shared, len(dataset))))
        for part in parts:
            part._unsloth_batches_aligned = True
        parts[0] = parts[0].map(function, *args, num_proc = workers if workers > 1 else None, **kwargs)
        parts[1:] = [part.map(function, *args, **kwargs) for part in parts[1:]]
        return concatenate_datasets(parts)


def same_rows_when_packed(dataset):
    if type(dataset) is not Dataset:
        return dataset
    dataset = _copy.copy(dataset)
    dataset.__class__ = _SameRowsWhenPacked
    return dataset


_PACK_CACHE_FORMAT = 3


def _pack_cache_key(dataset, seq_length, strategy, map_kwargs):
    import pyarrow as pa
    import pyarrow.compute as pc
    import struct as _struct
    import xxhash

    table = dataset.data.table if hasattr(dataset.data, "table") else dataset.data
    digest = xxhash.xxh3_128()
    import datasets as _datasets, trl as _trl
    # batch_size sets the boundaries packing fills within; num_proc never changes the rows.
    settings = {k: v for k, v in (map_kwargs or {}).items() if k == "batch_size"}
    digest.update(_json.dumps([
        _PACK_CACHE_FORMAT, int(seq_length), str(strategy), settings, table.num_rows,
        [(f.name, str(f.type)) for f in table.schema],
        getattr(_trl, "__version__", ""), getattr(_datasets, "__version__", ""),
    ], default = str).encode())
    def _feed(array):
        if array.null_count:
            return False
        if pa.types.is_list(array.type) or pa.types.is_large_list(array.type):
            values = array.flatten()
            if not pa.types.is_integer(values.type) or values.null_count:
                return False
            # Chunk framing: unframed, [[7, 1], [9]] and chunks [[1, 7]] + [[9]] hash the same stream.
            digest.update(_struct.pack("<qq", len(array), len(values)))
            digest.update(pc.list_value_length(array).to_numpy(zero_copy_only = False).tobytes())
            digest.update(values.to_numpy(zero_copy_only = False).tobytes())
            return True
        if pa.types.is_integer(array.type):
            digest.update(_struct.pack("<q", len(array)))
            digest.update(array.to_numpy(zero_copy_only = False).tobytes())
            return True
        return False
    for name in table.column_names:
        digest.update(name.encode() + b"\0")
        for chunk in table.column(name).chunks:
            if not _feed(chunk):
                return None
    indices = getattr(dataset, "_indices", None)
    if indices is not None:
        digest.update(b"indices\0")
        for chunk in indices.column(0).chunks:
            digest.update(_struct.pack("<q", len(chunk)))
            digest.update(chunk.to_numpy(zero_copy_only = False).tobytes())
    return digest.hexdigest()


def _pack_cache_lookup(dataset, seq_length, strategy, map_kwargs):
    import os
    cache_dir = os.environ.get("UNSLOTH_PACK_CACHE_DIR", "")
    if not cache_dir or not isinstance(dataset, Dataset):
        return None, None
    # Newer TRL restores the input's format on the pack, which the key does not cover.
    if (getattr(dataset, "_format_type", None) is not None or getattr(dataset, "_format_kwargs", None)
            or getattr(dataset, "_format_columns", None) is not None):
        return None, None
    try:
        key = _pack_cache_key(dataset, seq_length, strategy, map_kwargs)
    except Exception:
        return None, None
    if key is None:
        return None, None
    path = os.path.join(cache_dir, f"packed_{key}")
    if os.path.isdir(path):
        try:
            from datasets import load_from_disk
            return load_from_disk(path), key
        except Exception:
            pass
    return None, key


def _pack_cache_store(packed, key):
    """Publish by atomic rename, so readers never see a partial entry."""
    import os
    import shutil
    import uuid
    from datasets import load_from_disk

    cache_dir = os.environ.get("UNSLOTH_PACK_CACHE_DIR", "")
    if not cache_dir or key is None or not isinstance(packed, Dataset):
        return packed
    path = os.path.join(cache_dir, f"packed_{key}")
    temp = os.path.join(cache_dir, f".tmp_packed_{key}_{os.getpid()}_{uuid.uuid4().hex}")
    try:
        os.makedirs(cache_dir, exist_ok = True)
        if not os.path.isdir(path):
            packed.save_to_disk(temp)
            try:
                os.rename(temp, path)
            except OSError:
                if not os.path.isdir(path):
                    raise
        return load_from_disk(path)
    except Exception:
        return packed
    finally:
        shutil.rmtree(temp, ignore_errors = True)


def _starts_with_bos(text, bos_token):
    if isinstance(text, (list, tuple)): text = text[0] if len(text) != 0 else None
    return bool(bos_token) and isinstance(text, str) and text.startswith(bos_token)


def _tokenize_one_bos(tokenizer, texts, bos_token, add_special_tokens, **kwargs):
    """Add no second BOS to rows that already start with one, decided per row since a dataset may mix both kinds."""
    has_bos = [_starts_with_bos(x, bos_token) for x in ([texts] if isinstance(texts, str) else texts)] \
        if add_special_tokens else []
    if not any(has_bos) or all(has_bos):
        return tokenizer(texts, add_special_tokens = add_special_tokens and not any(has_bos), **kwargs)
    merged = {}
    for flag in (True, False):
        index = [i for i, x in enumerate(has_bos) if x is flag]
        part = tokenizer([texts[i] for i in index], add_special_tokens = not flag, **kwargs)
        for key, rows in part.items():
            column = merged.setdefault(key, [None] * len(texts))
            for i, row in zip(index, rows): column[i] = row
    return merged


def _probe_formatter(formatting_func, dataset):
    """(first text, called per row?, error, reason): a formatting_func takes one row, as in TRL, or a batch."""
    def is_texts(out):
        return isinstance(out, (list, tuple)) and all(isinstance(x, str) for x in out)

    def call(example):
        try:
            return formatting_func(example), None
        except Exception as error:
            return None, error

    def told(out, error):
        if error is not None: return f"raised {type(error).__name__}({error})"
        return f"returned a list of {len(out)} texts" if is_texts(out) else f"returned `{type(out).__name__}`"

    def adds_brackets(row_text, batch_text):
        # JSON writes a column as a list without printing it.
        bare = lambda text: "".join(text.replace("[", "").replace("]", "").split())
        return batch_text.count("[") > row_text.count("[") and bare(batch_text) == bare(row_text)

    printed = []
    class Column(list):
        def __repr__(self):
            printed.append(True)
            return super().__repr__()
        def __getitem__(self, index):
            item = super().__getitem__(index)
            return Column(item) if isinstance(item, list) else item

    def batch_of(row, size):
        # The function may change its input in place.
        try: rows = [_copy.deepcopy(row) for _ in range(size)]
        except Exception: rows = [row] * size
        return {k: Column(r[k] for r in rows) for k in row}

    row_text, row_texts, batch_ran = None, 0, False
    for row in dataset:
        one, two = batch_of(row, 1), batch_of(row, 2)
        out, row_error = call(row)
        if isinstance(out, str): return out, True, None, None
        printed.clear()
        batch_out, batch_error = call(one)
        batched = is_texts(batch_out)
        if batched and batch_out:
            # A list from one row can be the letters of a string, so only the batch shows a batched function:
            # its list grows with the batch. One that joins its rows does not grow, but never prints a column.
            printed_column = bool(printed)
            twice, _ = call(two)
            if is_texts(out) and not (is_texts(twice) and len(twice) > len(batch_out)):
                if not out:
                    batch_ran = batch_ran or not printed_column
                    continue
                batched = len(out) != len(batch_out) or not (printed_column or adds_brackets(out[0], batch_out[0]))
            if batched: return batch_out[0], False, None, None
        if is_texts(out) and len(out) == 1:
            if not batched: return out[0], True, None, None
            row_text, row_texts = out[0], row_texts + 1
            if row_texts == 100: return row_text, True, None, None
        # No text for this row fits both kinds: the next row decides.
        if batched: batch_ran = True
        elif out or not is_texts(out): break
    else:
        return row_text, row_text is not None or not batch_ran, None, None

    reason = f"{told(out, row_error)} for one row and {told(batch_out, batch_error)} for a batch of one row"
    if batch_error is not None and (row_error is not None or is_texts(out)):
        error = row_error or batch_error
    else:
        error = ValueError(
            f"Unsloth: The `formatting_func` should return a string per row or a list of processed strings, but it {reason}."
        )
    return None, False, error, reason


def _init_data_collator(trainer):
    # TRL stores the collator only after dataset preparation.
    import sys
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_locals.get("self") is trainer and "data_collator" in frame.f_locals:
            return frame.f_locals["data_collator"]
        frame = frame.f_back


def _without_tensors(value):
    """Transformers 5.5.4 lets a processor return tensors by default."""
    return value.tolist() if hasattr(value, "tolist") else value
pass


class _LabelsWhereGiven:
    """transformers' language modeling collator, but rows that have labels keep them. Pickles for `spawn` workers."""
    def __init__(self, collator, labelled):
        self._collator, self._labelled = collator, labelled

    __class__ = property(lambda self: type(self._collator))

    def __getattr__(self, name):
        if name in ("_collator", "_labelled"): raise AttributeError(name)
        return getattr(self._collator, name)

    def __reduce__(self):
        return _LabelsWhereGiven, (self._collator, self._labelled)

    def __call__(self, rows, *args, **kwargs):
        return (self._labelled if "labels" in rows[0] else self._collator)(rows, *args, **kwargs)
pass


def _every_token_trains(batch):
    return {"labels": batch["input_ids"]}
pass


def _fit_training_collator(trainer, dataset, has_labels):
    """Fits a set that evaluate() prepares to the collator of the training, and tells if that added labels."""
    # All Unsloth Zoo code licensed under LGPLv3
    from transformers import DataCollatorForLanguageModeling, DataCollatorForSeq2Seq
    collator = trainer.data_collator
    trains_on_labels = "labels" in (getattr(getattr(trainer, "train_dataset", None), "column_names", None) or ())
    if not has_labels:
        # Such a collator only pads the labels that are there: without them there is no eval_loss.
        if not trains_on_labels and not isinstance(collator, DataCollatorForSeq2Seq): return dataset, False
        return dataset.map(_every_token_trains, batched = True), True
    if not trains_on_labels and type(collator) is DataCollatorForLanguageModeling and not collator.mlm:
        labelled = DataCollatorForSeq2Seq(collator.tokenizer, pad_to_multiple_of = collator.pad_to_multiple_of)
        trainer.data_collator = _LabelsWhereGiven(collator, labelled)
    return dataset, False
pass


def sft_prepare_dataset(
    self,
    dataset: Union[Dataset, IterableDataset],
    processing_class,
    args,
    packing: bool,
    formatting_func: Optional[Callable[[dict], str]],
    dataset_name: str,
) -> Union[Dataset, IterableDataset]:
    # All Unsloth Zoo code licensed under LGPLv3
    try:
        if isinstance(dataset, ConstantLengthDataset): return dataset
    except:
        pass

    map_kwargs = {}
    use_desc = isinstance(dataset, Dataset)
    # Imported here: this function's source is copied into the compiled trainer module.
    from unsloth_zoo.dataset_utils import _batched_columns, _iterable_batch_size, _row_tools, _response_tokenizer, _added_tokens
    from unsloth_zoo.dataset_utils import _starts_with_bos, _tokenize_one_bos, _drop_rows_without_target, _probe_formatter
    from unsloth_zoo.dataset_utils import _conversations_as_messages, _first_conversation_turn, _without_empty_columns, _without_tensors
    from unsloth_zoo.dataset_utils import _ChatStops, _tell_chat_stops, trl_collator_ignores_labels, trl_collator_applies_masks, _init_data_collator
    from unsloth_zoo.dataset_utils import _fit_training_collator
    from unsloth_zoo.plain_text_bos import _warn_plain_text_without_bos
    tokenizer, _ = _response_tokenizer(processing_class)
    is_vlm = tokenizer is not processing_class

    import sys as _sys
    _needs_token_type_ids = False
    # Split to avoid compiler substring match on masking_utils names
    _ccm = 'create_' + 'causal_mask_mapping'
    _model = getattr(self, '_unsloth_model_ref', None) or getattr(self, 'model', None)
    if _model is not None:
        for _m in (_model, getattr(_model, 'model', None)):
            if _m is None: continue
            _mod = _sys.modules.get(type(_m).__module__)
            if _mod is not None and hasattr(_mod, _ccm):
                _needs_token_type_ids = True
                break

    if not _needs_token_type_ids:
        for _base in type(processing_class).__mro__:
            _base_mod = getattr(_base, '__module__', '')
            if 'transformers.models.' in _base_mod:
                _modeling_mod = _base_mod.replace('.processing_', '.modeling_')
                _mod = _sys.modules.get(_modeling_mod)
                if _mod is not None and hasattr(_mod, _ccm):
                    _needs_token_type_ids = True
                    break
    if _needs_token_type_ids and hasattr(args, 'remove_unused_columns'):
        args.remove_unused_columns = False

    max_seq_length = getattr(args, "max_length", 0)
    if max_seq_length == 0: max_seq_length = getattr(args, "max_seq_length", 0)
    if max_seq_length == 0: max_seq_length = getattr(self, "max_seq_length", 0)
    if max_seq_length == 0: max_seq_length = getattr(self, "max_seq", 0)
    if max_seq_length == 0: raise RuntimeError("Unsloth: max_seq_length is 0! Please specify one!")
    dataset_text_field = getattr(args, "dataset_text_field", "text")
    do_truncation = max_seq_length != 0
    do_formatting_func = False
    do_tokenize = True
    do_prompt_completion = False
    do_messages = False

    if formatting_func is None: dataset = _without_empty_columns(dataset, dataset_text_field)
    from_other_keys = False
    # A list of the set would follow PYTHONHASHSEED and miss the datasets cache.
    _first_row = next(iter(dataset))
    source_column_names = list(_first_row.keys())
    column_names = set(source_column_names)
    _named = _first_row.get(dataset_text_field) if dataset_text_field in ("messages", "conversations") else None
    has_text = dataset_text_field in column_names and not (isinstance(_named, list) and _named and isinstance(_named[0], dict))
    used_column_names = ["input_ids"]
    if "attention_mask" in column_names:
        used_column_names.append("attention_mask")
    if _needs_token_type_ids:
        used_column_names.append("token_type_ids")

    # self.data_collator is never set here: TRL >= 1.7 also prepares the sets given to evaluate(), and training uses it.
    if "labels" in column_names or "input_ids" in column_names:
        if is_vlm and not hasattr(tokenizer, "pad"):
            raise RuntimeError(f"Unsloth: {processing_class.__class__} does not have .pad!")
        if "labels" in column_names:
            used_column_names.append("labels")
        else:
            used_column_names += [x for x in ("completion_mask", "assistant_masks") if x in column_names]
        do_tokenize = False
    elif "prompt" in column_names and "completion" in column_names:
        do_prompt_completion = True
        used_column_names.append("completion_mask")
    elif (not has_text or getattr(args, "assistant_only_loss", False)) and \
        formatting_func is None and "messages" in column_names and \
        isinstance(_first_messages := next(iter(dataset))["messages"], list) and \
        len(_first_messages) != 0 and isinstance(_first_messages[0], dict) and \
        ("role" in _first_messages[0] or "from" in _first_messages[0] and "value" in _first_messages[0]):
        # Text columns carry no assistant masks, so assistant_only_loss prefers "messages".
        do_messages = True
    elif not has_text and formatting_func is None and "messages" not in column_names and \
        _first_conversation_turn(next(iter(dataset))) is not None:
        dataset = _conversations_as_messages(dataset, getattr(args, "dataset_num_proc", None))
        source_column_names = list(next(iter(dataset)).keys())
        column_names = set(source_column_names)
        do_messages = from_other_keys = True
    elif not has_text or (formatting_func is not None and dataset_text_field == "text"):
        # As in TRL, the formatter wins over a text column that is already there.
        do_formatting_func = True
        if formatting_func is None:
            raise RuntimeError("Unsloth: You must specify a `formatting_func`")
    if formatting_func is not None and not do_formatting_func:
        _used = "prompt` and `completion" if do_prompt_completion else dataset_text_field if do_tokenize else \
            "labels" if "labels" in column_names else "input_ids"
        print(f"Unsloth: `formatting_func` is ignored for the {dataset_name} dataset, because its `{_used}` is used.")
    pass
    if do_tokenize and not do_messages and not do_prompt_completion and getattr(args, "assistant_only_loss", False):
        raise ValueError(
            "Unsloth: assistant_only_loss needs a conversational `messages` dataset and no formatting_func. "
            "Or use `train_on_responses_only` on your formatted text."
        )

    if do_tokenize:
        format_per_row = False
        if do_formatting_func:
            test_text, format_per_row, _formatter_error, _reason = _probe_formatter(formatting_func, dataset)
            if _formatter_error is not None:
                if not has_text: raise _formatter_error
                # Such as a function made for `dataset.map`, which already wrote the column.
                print(
                    f"Unsloth: `formatting_func` is ignored for the {dataset_name} dataset and its "
                    f"`{dataset_text_field}` column is used, because the function {_reason}."
                )
                do_formatting_func = False
                test_text = next(iter(dataset))[dataset_text_field]
                if isinstance(test_text, (list, tuple)):
                    test_text = test_text[0] if len(test_text) != 0 else None
        elif do_prompt_completion:
            _first_ex = next(iter(dataset))
            try:
                from trl import is_conversational as _sft_is_conversational
            except ImportError:
                def _sft_is_conversational(example):
                    for key in ("prompt", "completion", "messages"):
                        val = example.get(key)
                        if isinstance(val, list) and val and isinstance(val[0], dict):
                            if "role" in val[0] and "content" in val[0]:
                                return True
                    return False
            # Given more columns, TRL asks any one of them, by PYTHONHASHSEED.
            _is_conv = _sft_is_conversational({"prompt": _first_ex["prompt"]})
            if not _is_conv:
                if getattr(args, "assistant_only_loss", False):
                    raise ValueError(
                        "Unsloth: assistant_only_loss needs conversational prompt/completion messages, not plain strings."
                    )
                test_text = _first_ex["prompt"]
            else:
                test_text = None
        elif do_messages:
            test_text = None
        else:
            # No [0] on a str: that is its first character, so startswith(bos_token) would never match.
            test_text = next(iter(dataset))[dataset_text_field]
            if isinstance(test_text, (list, tuple)):
                test_text = test_text[0] if len(test_text) != 0 else None

        chat_template = getattr(processing_class, 'chat_template', '')
        if chat_template == '' and is_vlm:
            chat_template = getattr(tokenizer, 'chat_template', '')
        if chat_template is None:
            chat_template = ''

        add_special_tokens = True
        bos_token_1 = getattr(processing_class, 'bos_token', None)
        bos_token_2 = getattr(tokenizer, 'bos_token', None)
        bos_token = bos_token_1 or bos_token_2

        if bos_token is not None:
            add_special_tokens = bos_token not in chat_template
            if (test_text is not None and test_text.startswith(bos_token)) or not add_special_tokens:
                print("Unsloth: We found double BOS tokens - we shall remove one automatically.")
        pass

        _warn_plain_text_without_bos(processing_class, tokenizer, test_text, dataset_name)

        # Plain text gets an EOS, as TRL does, to mark document ends, unless it already ends in EOS or a special token.
        _text_eos = getattr(tokenizer, "eos_token", None)
        _text_ends = tuple(t for t in (getattr(tokenizer, "all_special_tokens", None) or []) if isinstance(t, str) and t)
        _text_ends += tuple(
            str(t) for t in _added_tokens(tokenizer).values()
            if getattr(t, "special", False) and str(t)
        )
        if _text_eos: _text_ends += (_text_eos,)
        _auto_eos = False
        if _text_eos:
            try:
                _probe = tokenizer("a", add_special_tokens = add_special_tokens)["input_ids"]
                _auto_eos = bool(_probe) and _probe[-1] == getattr(tokenizer, "eos_token_id", None)
            except Exception:
                pass

        text_stops = _ChatStops(tokenizer, None if do_messages or do_prompt_completion or not chat_template else
            lambda messages: processing_class.apply_chat_template(messages, tokenize = False), _model)
        if text_stops.end_of_text(test_text): _tell_chat_stops(text_stops)

        def _with_eos(text):
            if not _text_eos or not isinstance(text, str) or text.rstrip().endswith(_text_ends):
                return text
            if text_stops.answer is not None and (end := text_stops.end_of_text(text)): return text + end
            if _auto_eos and not _starts_with_bos(text, bos_token):
                return text
            return text + _text_eos

        # The tokenizer's own truncation keeps the start, so keep_end slices the end here.
        text_keep_end = do_truncation and isinstance(max_seq_length, int) and max_seq_length > 0 and \
            getattr(args, "truncation_mode", "keep_start") == "keep_end" and \
            not locals().get("_unsloth_wrapped_packing", False)
        text_cut = slice(-max_seq_length, None) if text_keep_end else None

        def _tokenize(example):
            if format_per_row:
                keys = list(example.keys())
                texts = []
                for row in zip(*(example[k] for k in keys)):
                    text = formatting_func(dict(zip(keys, row)))
                    if isinstance(text, (list, tuple)): texts.extend(text)
                    else: texts.append(text)
            else:
                texts = example[dataset_text_field] if not do_formatting_func else formatting_func(example)
            if do_formatting_func and isinstance(texts, (list, tuple)) and not texts:
                # Fast tokenizers refuse an empty batch.
                return {k: [] for k in _tokenize_one_bos(
                    tokenizer, ["a"], bos_token, add_special_tokens, return_token_type_ids = _needs_token_type_ids,
                )}
            texts = [_with_eos(t) for t in texts] if isinstance(texts, (list, tuple)) else _with_eos(texts)
            if text_keep_end:
                full = _tokenize_one_bos(
                    tokenizer, texts, bos_token, add_special_tokens, return_token_type_ids = _needs_token_type_ids,
                )
                if isinstance(texts, str):
                    return {k: v[text_cut] for k, v in full.items()}
                return {k: [row[text_cut] for row in v] for k, v in full.items()}
            return _tokenize_one_bos(
                tokenizer, texts, bos_token, add_special_tokens,
                truncation = do_truncation,
                max_length = max_seq_length,
                return_token_type_ids = _needs_token_type_ids,
            )
        pass

        # Spelled exactly as the edit unsloth applies here, so unsloth sees it as done.
        if not isinstance(dataset, IterableDataset):
            try:
                from unsloth_zoo.dataset_num_proc import get_dataset_num_proc as _unsloth_get_dataset_num_proc
            except ImportError:
                from unsloth.dataset_num_proc import get_dataset_num_proc as _unsloth_get_dataset_num_proc
            map_kwargs["num_proc"] = _unsloth_get_dataset_num_proc(
                getattr(args, "dataset_num_proc", None)
            )
        else:
            map_kwargs["batch_size"] = _iterable_batch_size(dataset)
        from unsloth_zoo.dataset_utils import _map_to_disk_kwargs, _tokenizer_has_threads, _tokenizer_threads
        _tokenize_map_kwargs = {**map_kwargs, **_map_to_disk_kwargs(dataset)}
        if getattr(tokenizer, "is_fast", False) and not isinstance(dataset, IterableDataset):
            from unsloth_zoo.dataset_num_proc import workers_that_pay
            # Its own threads fill every core, so workers help only without them or with much Python per row.
            _workers_help = do_messages or do_prompt_completion or do_formatting_func or not _tokenizer_has_threads()
            _tokenize_map_kwargs["num_proc"] = workers_that_pay(
                map_kwargs["num_proc"], dataset, 10_001 if _workers_help else float("inf"),
            )

        if do_messages or do_prompt_completion:
            assistant_only_loss = bool(getattr(args, "assistant_only_loss", False))
            training_chat_template = getattr(self, "chat_template", None)
            # No {% generation %} markers (or no TRL training template): assistant masks would be all zeros,
            # so mask with train_on_responses_only markers instead.
            import re as _re
            def _template_text(template):
                # Named template sets are picked per call: check them all.
                if isinstance(template, dict):
                    return "\n".join(v for v in template.values() if isinstance(v, str))
                return template or ""
            marker_masks = assistant_only_loss and (
                getattr(self, "_unsloth_assistant_mask_fallback", False) or
                _re.search(r"\{%-?\s*generation\s*-?%\}", _template_text(training_chat_template or chat_template)) is None
            )
            response_labels = None
            if marker_masks:
                from unsloth_zoo.dataset_utils import train_on_responses_only as _response_labels
                marker_kwargs = {}
                # Harmony (gpt-oss): auto-detection would keep only the final channel, not analysis/tool calls.
                if "<|channel|>" in _template_text(getattr(tokenizer, "chat_template", None)) and \
                    not hasattr(tokenizer, "_unsloth_output_part"):
                    marker_kwargs = dict(
                        instruction_part = "<|start|>user<|message|>",
                        response_part = "<|start|>assistant",
                    )
                response_labels = _response_labels(
                    None, tokenizer = processing_class, return_function = True, **marker_kwargs,
                )
            if assistant_only_loss:
                used_column_names.append("assistant_masks")
            from unsloth_zoo.dataset_utils import (
                _chat_template_batches_like_rows, _group_chats, _only_text, _tokenize_chats, _batched_rows,
                _check_batch_lengths, _prompt_completion_boundary,
            )
            _batch_map = _batched_columns(dataset)
            _batch_chat_template = _chat_template_batches_like_rows(processing_class, tokenizer)
            _check_rows = is_vlm or not column_names.isdisjoint(("tools", "chat_template_kwargs"))
            # Pixtral's processor returns padded tensors by default.
            _shared_template_kwargs = {"return_tensors": None} if is_vlm else {}
            if training_chat_template is not None:
                _shared_template_kwargs["chat_template"] = training_chat_template

            from unsloth_zoo.sharegpt_turns import _ChatReader, _read_pair

            def _with_parts(messages):
                if not is_vlm: return messages
                return [
                    {**message, "content": [{"type": "text", "text": message["content"]}]}
                    if isinstance(message, dict) and isinstance(message.get("content"), str) else message
                    for message in messages
                ]

            read_turns = _ChatReader(
                lambda messages, row: processing_class.apply_chat_template(_with_parts(messages), **{
                    **(row.get("chat_template_kwargs") or {}), **_shared_template_kwargs, "tools": _row_tools(row) or None, "tokenize": False,
                }),
                _template_text(training_chat_template or chat_template),
            )

            def _without_none(messages):
                # Arrow fills missing keys with None, which `is defined` template checks then index.
                return [
                    {k: v for k, v in message.items() if v is not None}
                    if isinstance(message, dict) else message
                    for message in messages
                ]

            def _clean_messages(messages, row = None):
                return _with_parts(read_turns(_without_none(messages), from_other_keys, row))

            def _clean_pair(row):
                halves = _without_none(row["prompt"]), _without_none(row["completion"])
                return map(_with_parts, _read_pair(lambda turns: read_turns(turns, row = row), *halves))

            stops = _ChatStops(tokenizer, lambda messages: processing_class.apply_chat_template(
                _clean_messages(messages), tokenize = False, **_shared_template_kwargs,
            ), _model)
            # A label can differ from its input only in a "labels" column, which masks still apply to.
            if not (assistant_only_loss or do_prompt_completion) or trl_collator_ignores_labels(): stops.harmony = None
            _stop_masks = "assistant_masks" if trl_collator_applies_masks() else None

            def _shared_calls(rows, *chats):
                if not _batch_chat_template: return []
                if is_vlm: chats = [[c if _only_text(c) else None for c in column] for column in chats]
                return _group_chats(rows, *chats)

            def _end_answer(messages, input_ids, masks, own = None):
                end = stops.end(messages, own)
                if end is not None:
                    input_ids = list(input_ids) + [end[1]]
                    if masks is not None: masks = list(masks) + [1]
                return input_ids, masks

        if do_prompt_completion:
            _eos_token = getattr(tokenizer, 'eos_token', None)

            def _pc_completion(example):
                _completion = example["completion"]
                if _eos_token and not _completion.endswith(_eos_token):
                    _completion = _completion + _eos_token
                return _completion

            # max_length None means no limit.
            pc_has_limit = isinstance(max_seq_length, int)
            pc_cut = slice(-max_seq_length, None) if pc_has_limit and max_seq_length > 0 and \
                getattr(args, "truncation_mode", "keep_start") == "keep_end" else slice(None, max_seq_length)

            def _pc_result(prompt_ids, pc_ids, pc_masks, labels):
                n_prompt = _prompt_completion_boundary(prompt_ids, pc_ids, realign = _is_conv)
                completion_mask = [0] * n_prompt + [1] * (len(pc_ids) - n_prompt)
                result = {"input_ids": pc_ids, "completion_mask": completion_mask}
                if assistant_only_loss:
                    if marker_masks:
                        result["assistant_masks"] = [int(x != -100) for x in labels]
                    else:
                        result["assistant_masks"] = list(pc_masks)
                if _is_conv and stops.harmony: result["labels"] = stops.labels(pc_ids, result.get(_stop_masks))
                # unsloth's sft_trainer_prepare_dataset requires this exact guard line: keep it verbatim.
                if pc_has_limit:
                    if do_truncation and max_seq_length > 0:
                        result = {k: v[pc_cut] for k, v in result.items()}
                if _needs_token_type_ids:
                    result["token_type_ids"] = [0] * len(result["input_ids"])
                return result

            def _tokenize_pc(example):
                pc_masks = None
                if _is_conv:
                    template_kwargs = {**(example.get("chat_template_kwargs") or {}), **_shared_template_kwargs}
                    # Llama renders tool instructions even for an empty list.
                    tools = _row_tools(example) or None
                    prompt, completion = _clean_pair(example)
                    prompt_ids = processing_class.apply_chat_template(
                        prompt, tokenize=True,
                        add_generation_prompt=True, return_dict=False,
                        tools=tools,
                        **template_kwargs,
                    )
                    prompt_ids = _without_tensors(prompt_ids)
                    if prompt_ids and isinstance(prompt_ids[0], list):
                        prompt_ids = prompt_ids[0]
                    pc_processed = processing_class.apply_chat_template(
                        prompt + completion,
                        return_dict=True, tokenize=True,
                        return_assistant_tokens_mask=assistant_only_loss and not marker_masks,
                        tools=tools,
                        **template_kwargs,
                    )
                    pc_processed = {k: _without_tensors(v) for k, v in pc_processed.items()}
                    if isinstance(pc_processed.get("input_ids", [None])[0], list):
                        pc_processed = {k: v[0] for k, v in pc_processed.items()}
                    pc_ids = pc_processed["input_ids"]
                    if assistant_only_loss and not marker_masks:
                        pc_masks = pc_processed["assistant_masks"]
                    pc_ids, pc_masks = _end_answer(completion, pc_ids, pc_masks, example.get("chat_template_kwargs"))
                else:
                    _completion = _pc_completion(example)
                    prompt_ids = _tokenize_one_bos(
                        tokenizer, example["prompt"], bos_token, add_special_tokens,
                    )["input_ids"]
                    pc_ids = _tokenize_one_bos(
                        tokenizer, example["prompt"] + _completion, bos_token, add_special_tokens,
                    )["input_ids"]
                labels = None
                if assistant_only_loss and marker_masks:
                    labels = response_labels({"input_ids": [pc_ids]})["labels"][0]
                return _pc_result(prompt_ids, pc_ids, pc_masks, labels)

            def _tokenize_pc_rows(rows):
                groups = []
                batch_rows = list(range(len(rows)))
                if _is_conv:
                    prompts, completions = zip(*map(_clean_pair, rows))
                    pcs = [prompt + completion for prompt, completion in zip(prompts, completions)]
                    groups = _shared_calls(rows, prompts, pcs)
                    if not groups: batch_rows = []
                results = [None] * len(rows)
                if batch_rows:
                    if _is_conv:
                        batch_rows, prompt_ids, _ = _tokenize_chats(
                            processing_class, prompts, groups, _shared_template_kwargs, False, add_generation_prompt=True,
                        )
                        _, pc_ids, pc_masks = _tokenize_chats(
                            processing_class, pcs, groups, _shared_template_kwargs, assistant_only_loss and not marker_masks,
                        )
                        if stops.answer is not None:
                            pc_ids, pc_masks = zip(*(
                                _end_answer(completions[i], *answer, rows[i].get("chat_template_kwargs"))
                                for i, *answer in zip(batch_rows, pc_ids, pc_masks)
                            ))
                    else:
                        prompt_ids = _tokenize_one_bos(
                            tokenizer, [rows[i]["prompt"] for i in batch_rows], bos_token, add_special_tokens,
                        )["input_ids"]
                        pc_ids = _tokenize_one_bos(
                            tokenizer, [rows[i]["prompt"] + _pc_completion(rows[i]) for i in batch_rows],
                            bos_token, add_special_tokens,
                        )["input_ids"]
                        pc_masks = [None] * len(batch_rows)
                    _check_batch_lengths(batch_rows, prompt_ids, pc_ids, pc_masks)
                    labels = [None] * len(batch_rows)
                    if assistant_only_loss and marker_masks:
                        labels = response_labels({"input_ids": pc_ids})["labels"]
                    for j, i in enumerate(batch_rows):
                        results[i] = _pc_result(prompt_ids[j], pc_ids[j], pc_masks[j], labels[j])
                for i, row in enumerate(rows):
                    if results[i] is None:
                        results[i] = _tokenize_pc(row)
                return results

            if use_desc:
                _tokenize_map_kwargs["desc"] = 'Unsloth: Tokenizing ["prompt"+"completion"]'
            import warnings as _w
            with _w.catch_warnings():
                _w.filterwarnings("ignore", message=".*couldn't be hashed properly.*")
                with _tokenizer_threads(_tokenize_map_kwargs.get("num_proc")):
                    dataset = dataset.map(
                        _batched_rows(_tokenize_pc, _tokenize_pc_rows, _check_rows) if _batch_map else _tokenize_pc,
                        batched=_batch_map,
                        remove_columns=source_column_names, **_tokenize_map_kwargs,
                    )
            # Prompt-history assistant turns are no target while completion_mask applies.
            if _is_conv: _tell_chat_stops(stops, dataset)
            pc_completion_only = getattr(self, "completion_only_loss", None)
            if pc_completion_only is None:
                pc_completion_only = getattr(args, "completion_only_loss", None)
            pc_completion_only = pc_completion_only is None or pc_completion_only
            target_masks = ["assistant_masks"] if assistant_only_loss else []
            if pc_completion_only: target_masks.append("completion_mask")
            if target_masks: dataset = _drop_rows_without_target(dataset, target_masks)
        elif do_messages:
            truncate_messages = do_truncation and isinstance(max_seq_length, int) and max_seq_length > 0 and \
                not locals().get("_unsloth_wrapped_packing", False)
            message_cut = slice(-max_seq_length, None) if truncate_messages and \
                getattr(args, "truncation_mode", "keep_start") == "keep_end" else slice(None, max_seq_length)

            def _messages_result(input_ids, masks, labels):
                result = {"input_ids": list(input_ids)}
                if assistant_only_loss:
                    if marker_masks:
                        result["assistant_masks"] = [int(x != -100) for x in labels]
                    else:
                        result["assistant_masks"] = list(masks)
                if stops.harmony: result["labels"] = stops.labels(input_ids, result.get(_stop_masks))
                if truncate_messages:
                    result = {k: v[message_cut] for k, v in result.items()}
                if _needs_token_type_ids:
                    result["token_type_ids"] = [0] * len(result["input_ids"])
                return result

            def _tokenize_messages(example):
                template_kwargs = {**(example.get("chat_template_kwargs") or {}), **_shared_template_kwargs}
                messages = _clean_messages(example["messages"], example)
                # Keep this in both map functions so datasets invalidates old tokenized rows.
                tools = _row_tools(example) or None
                processed = processing_class.apply_chat_template(
                    messages, tools = tools,
                    tokenize = True, return_dict = True,
                    return_assistant_tokens_mask = assistant_only_loss and not marker_masks,
                    **template_kwargs,
                )
                input_ids = _without_tensors(processed["input_ids"])
                if input_ids and isinstance(input_ids[0], list):
                    input_ids = input_ids[0]
                masks = labels = None
                if assistant_only_loss and not marker_masks:
                    masks = _without_tensors(processed["assistant_masks"])
                    if masks and isinstance(masks[0], list):
                        masks = masks[0]
                input_ids, masks = _end_answer(messages, input_ids, masks, example.get("chat_template_kwargs"))
                if assistant_only_loss and marker_masks:
                    labels = response_labels({"input_ids": [list(input_ids)]})["labels"][0]
                return _messages_result(input_ids, masks, labels)

            def _tokenize_messages_rows(rows):
                chats = [_clean_messages(row["messages"], row) for row in rows]
                groups = _shared_calls(rows, chats)
                results = [None] * len(rows)
                if groups:
                    batch_rows, input_ids, masks = _tokenize_chats(
                        processing_class, chats, groups, _shared_template_kwargs, assistant_only_loss and not marker_masks,
                    )
                    if stops.answer is not None:
                        input_ids, masks = zip(*(
                            _end_answer(chats[i], *answer, rows[i].get("chat_template_kwargs"))
                            for i, *answer in zip(batch_rows, input_ids, masks)
                        ))
                        input_ids = list(input_ids)
                    labels = [None] * len(batch_rows)
                    if assistant_only_loss and marker_masks:
                        labels = response_labels({"input_ids": input_ids})["labels"]
                    for j, i in enumerate(batch_rows):
                        results[i] = _messages_result(input_ids[j], masks[j], labels[j])
                for i, row in enumerate(rows):
                    if results[i] is None:
                        results[i] = _tokenize_messages(row)
                return results

            if use_desc: _tokenize_map_kwargs["desc"] = 'Unsloth: Tokenizing ["messages"]'
            import warnings as _w
            with _w.catch_warnings():
                _w.filterwarnings("ignore", message = ".*couldn't be hashed properly.*")
                with _tokenizer_threads(_tokenize_map_kwargs.get("num_proc")):
                    dataset = dataset.map(
                        _batched_rows(_tokenize_messages, _tokenize_messages_rows, _check_rows) if _batch_map else _tokenize_messages,
                        batched=_batch_map,
                        remove_columns=source_column_names, **_tokenize_map_kwargs,
                    )
            _tell_chat_stops(stops, dataset)
            if assistant_only_loss:
                dataset = _drop_rows_without_target(dataset, ["assistant_masks"])
        else:
            if use_desc: _tokenize_map_kwargs["desc"] = f'Unsloth: Tokenizing ["{dataset_text_field}"]'
            import warnings as _w
            with _w.catch_warnings():
                _w.filterwarnings("ignore", message=".*couldn't be hashed properly.*")
                with _tokenizer_threads(_tokenize_map_kwargs.get("num_proc")):
                    dataset = dataset.map(_tokenize, batched = True, remove_columns = source_column_names, **_tokenize_map_kwargs)
    pass

    if not do_tokenize and getattr(self, "data_collator", None) is not None:
        from unsloth_zoo.padded_rows import drop_padding, pads_rows
        if pads_rows(self.data_collator):
            completion_only_loss = getattr(self, "completion_only_loss", None)
            if completion_only_loss is None: completion_only_loss = getattr(args, "completion_only_loss", None)
            dataset = drop_padding(
                dataset, processing_class, self.data_collator, bool(completion_only_loss), not getattr(args, "remove_unused_columns", True),
            )
    column_names = set(next(iter(dataset), {}).keys())
    used_column_names = [x for x in used_column_names if x in column_names or x not in ("completion_mask", "assistant_masks")]
    # Labels made above still need the masks; those of the caller do not.
    own_labels = "labels" in column_names and "labels" not in used_column_names
    if own_labels: used_column_names.append("labels")
    if ("labels" not in column_names or own_labels) and not trl_collator_applies_masks():
        completion_only_loss = getattr(self, "completion_only_loss", None)
        if completion_only_loss is None:
            completion_only_loss = getattr(args, "completion_only_loss", None)
        if completion_only_loss is None:
            completion_only_loss = do_prompt_completion
        mask_columns = [x for x in ("completion_mask", "assistant_masks") if x in column_names]
        if not completion_only_loss and "completion_mask" in mask_columns:
            mask_columns.remove("completion_mask")
        if mask_columns:
            label_source = "labels" if own_labels else "input_ids"
            def _labels_row(input_ids, masks):
                # Unrolled for one or two masks: all(m) builds a list per token.
                if len(masks) == 1:
                    return [t if m else -100 for t, m in zip(input_ids, masks[0])]
                if len(masks) == 2:
                    return [t if a and b else -100 for t, a, b in zip(input_ids, masks[0], masks[1])]
                return [t if all(m) else -100 for t, *m in zip(input_ids, *masks)]
            def _build_labels(example):
                return {"labels": _labels_row(example[label_source], [example[x] for x in mask_columns])}
            def _build_labels_batched(batch):
                return {"labels": [
                    _labels_row(input_ids, masks)
                    for input_ids, *masks in zip(batch[label_source], *(batch[x] for x in mask_columns))
                ]}
            label_kwargs = {}
            if _batched_columns(dataset):
                label_kwargs["batched"] = True
            if isinstance(dataset, Dataset):
                label_kwargs["num_proc"] = map_kwargs.get("num_proc", None)
                label_kwargs["desc"] = f"Unsloth: Building labels for {dataset_name} dataset"
            keep_masks = trl_collator_ignores_labels()
            collator = getattr(self, "data_collator", None)
            if keep_masks and collator is None:
                collator = _init_data_collator(self)
            keep_masks = keep_masks and trl_collator_ignores_labels(collator)
            dataset = dataset.map(
                _build_labels_batched if label_kwargs.get("batched") else _build_labels,
                remove_columns = [] if keep_masks else mask_columns, **label_kwargs,
            )
            if not keep_masks:
                used_column_names = [x for x in used_column_names if x not in mask_columns]
            if not own_labels: used_column_names = used_column_names + ["labels"]
            column_names.add("labels")
    pass
    if getattr(self, "data_collator", None) is not None:
        dataset, labelled = _fit_training_collator(self, dataset, "labels" in column_names)
        if labelled:
            used_column_names.append("labels")
            column_names.add("labels")
    pass
    if not do_tokenize and not packing:
        from unsloth_zoo.dataset_utils import _cut_tokenized_rows
        completion_only_loss = getattr(self, "completion_only_loss", None)
        if completion_only_loss is None: completion_only_loss = getattr(args, "completion_only_loss", None)
        targets = [
            x for x in ("labels", "assistant_masks", "completion_mask")
            if x in column_names and (x != "completion_mask" or completion_only_loss)
        ]
        # Such a TRL collator reads no mask beside labels.
        if "labels" in targets and not trl_collator_applies_masks(): targets = ["labels"]
        dataset = _cut_tokenized_rows(dataset, column_names, args, max_seq_length, targets)
    if dataset_name == "train" and _model is not None:
        from unsloth_zoo.tokenizer_utils import warn_shared_output_rows
        warn_shared_output_rows(_model, tokenizer, dataset, self)
    if packing:
        try:
            # A presence probe: TRL exports pack_dataset only on some versions.
            pack_dataset  # noqa: F821
        except:
            print("Unsloth: Hugging Face's packing is currently buggy - we're disabling it for now!")
            return dataset

        if max_seq_length == 0:
            raise ValueError("When packing is enabled, `max_seq_length` can't be `None`.")

        if use_desc: map_kwargs["desc"] = f"Unsloth: Packing {dataset_name} dataset"
        from unsloth_zoo.dataset_utils import _pack_cache_lookup, _pack_cache_store, same_rows_when_packed
        dataset = same_rows_when_packed(dataset)
        _unsloth_packed, _unsloth_pack_key = _pack_cache_lookup(
            dataset.select_columns(used_column_names), max_seq_length,
            getattr(args, "packing_strategy", "bfd"), map_kwargs,
        )
        if _unsloth_packed is not None: return _unsloth_packed
        dataset = pack_dataset(  # noqa: F821 -- reached only past the probe above.
            dataset.select_columns(used_column_names),
            max_seq_length,
            getattr(args, "packing_strategy", "bfd"),
            map_kwargs,
        )
        if _unsloth_pack_key is not None: dataset = _pack_cache_store(dataset, _unsloth_pack_key)
    pass
    return dataset
pass


def patch_torchcodec_audio_decoder():
    """datasets' torchcodec AudioDecoder has __getitem__ but no __contains__, breaking '"array" in audio'."""
    try:
        from datasets.features._torchcodec import AudioDecoder
        if hasattr(AudioDecoder, '__contains__'):
            return

        AudioDecoder.__contains__ = lambda self, key: key in ("array", "sampling_rate")
        AudioDecoder.__iter__ = lambda self: iter(("array", "sampling_rate"))
        AudioDecoder.keys = lambda self: ("array", "sampling_rate")
        AudioDecoder.get = lambda self, key, default=None: (
            self[key] if key in ("array", "sampling_rate") else default
        )
    except (ImportError, AttributeError, RuntimeError):
        pass
