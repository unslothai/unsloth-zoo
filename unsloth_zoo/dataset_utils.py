# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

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
from bisect import bisect_left as _bisect_left
import torch

def _iterable_batch_size(dataset, default = 1000):
    """Batch size to re-use when mapping an IterableDataset.

    Only a dataset that has already been mapped carries one: a fresh streaming
    dataset holds an ArrowExamplesIterable, which has no `batch_size` at all, so
    reading it raised AttributeError before the first map could run. `default`
    matches datasets' own `map` default.
    """
    return getattr(getattr(dataset, "_ex_iterable", None), "batch_size", None) or default


def _longest_common_sublist(lists):
    """Longest common sublist among multiple lists (ties broken arbitrarily,
    empty list if none)."""
    if not lists: return []

    min_len = min(len(lst) for lst in lists)
    if min_len == 0: return []

    def has_common_sublist(length):
        """Return (exists, sublist) for a common sublist of `length`."""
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
    """Find the middle-most repeated token sequence for a chat component.

    Tokenizers may fold surrounding newlines/spaces into one token, so we probe
    variants (e.g. "\\n### User:\\n\\n") to find the stable common core.

    Returns (core, optional_left, optional_right). When no core can be located in
    the component's own tokenization the result is ([], [], []) - callers must
    treat an empty core as "no match" rather than as a matchable span.
    """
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

    # [0] sentinel: substring may not be a sublist, so track the match in where (loop j can be
    # unbound).
    original = all_input_ids[0] if force_match else _without_dummy_prefix(tokenizer(component, add_special_tokens = False).input_ids, component, tokenizer)
    where = -1
    for j in range(len(original)):
        if original[j : j + len(substring)] == substring:
            where = j
            break
    if where == -1:
        # A core not located in its own component tokenization is unverified (bare [0] or glued,
        # e.g. Phi-3 [32010, 0]); it matches every <unk>/<pad>, so report no core.
        return [], [], []
    optional_left  = original[:where]
    optional_right = original[where+len(substring):]
    # Edges may BPE-merge (aya-vision-32b): optional only if an added token anchors the core.
    start, end = _stable_marker_edges(component, original, tokenizer)
    new_start, new_end = max(where, start), min(where + len(substring), end)
    if new_end > new_start and (new_start, new_end) != (where, where + len(substring)):
        added = _added_tokens(tokenizer)
        if any(str(added.get(i, "")).strip() for i in original[new_start:new_end]):
            substring      = original[new_start:new_end]
            optional_left  = original[:new_start]
            optional_right = original[new_end:]
    return substring, optional_left, optional_right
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


def get_chat_template_parts(tokenizer, *, _contextual = None):
    """Auto-detect (instruction_part, response_part) from the tokenizer's chat
    template, so train_on_responses_only needs no manual markers."""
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
    # Keep only non-empty string tokens: "" would make strip_shared loop forever
    # and None would break sorting by len.
    specials = sorted({str(s) for s in (set(getattr(tok, "all_special_tokens", []) or []) | added) if s}, key = len, reverse = True)

    def strip_lead(s, *prefixes):
        # Remove any of the given leading strings, repeatedly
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

    # Clean assistant header = generation prompt. Diff the tails after the last user
    # turn; shared leading special-tokens are the turn terminator, so drop them.
    # A headerless template (e.g. Mistral [INST]) leaves add_generation_prompt a no-op, so the
    # two renders match and there is no header: force it empty to reach the headerless fallback
    # (otherwise the shared tail like [/INST] is mistaken for a header and pulls eos into the marker).
    end_user = convo[:-1]
    tail = lambda s: s[s.rfind(U) + len(U):] if U in s else ""
    _gen_on, _gen_off = render(end_user, True), render(end_user, False)
    asst_header = "" if _gen_on == _gen_off else strip_shared(tail(_gen_on), tail(_gen_off))[0]
    # The user turn's terminator can be plain text (Apriel "\n<|end|>\n", where <|end|> is not an
    # added token), which strip_shared keeps, gluing it onto the header. When the generation prompt
    # only appends to the terminator, the header is exactly what it appends.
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
        # Terminator leaked into the gen-diff (Phi-3): strip shared separators, then strip the
        # assistant turn terminator (eos/bos) off the instruction marker so a non-final assistant
        # turn's eos stays trainable, matching explicit markers.
        response_part, instruction_part = strip_shared(asst_header, instr_gap)
        instruction_part = strip_lead(instruction_part, " ", "\t", eos, bos)
    else:
        # Headerless template (Mistral [INST]/[/INST]): strip bos/eos separators here.
        # Strip eos alone, never eos+"\n": a turn-delimiting newline stays as the marker
        # anchor (e.g. "\n### Human:") instead of being glued to eos and dropped, which
        # left a bare marker that could match inside message content. strip_lead skips
        # empty prefixes, so an unset eos never strips a bare "\n".
        # Leading special tokens shared by both gaps are an end-of-message token closing both
        # the user and the assistant turn (gpt-oss "<|end|>", Inkling-2 "<|end_message|>"): they
        # belong to the previous turn, not to either role marker, so drop them. When the
        # generation prompt exposes the assistant header, it marks where the role marker starts
        # (gpt-oss "<|start|>assistant"). Otherwise peel shared special tokens one at a time,
        # stopping at a token that opens the conversation (a role opener such as "<|start|>").
        # Plain-text shared runs (a bare "\n") are kept as anchors.
        # The header may also run past the gap (Olmo-3-Think "<|im_start|>assistant\n<think>").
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

    # Command A Vision splits the terminator with an image: "<|END_TEXT|><|IMG_PATCH|><|END_OF_TURN_TOKEN|>".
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
            # Keep the opener out of the loss only when the generation prompt prefills it (Qwen4 "<think>", Qwen3.8
            # "<think>\n") and every turn opens with it, text and tokens (Qwen3-Thinking drops it from history).
            _hp = _gen_on.rfind(header)
            prefill = _gen_on[_hp + len(header):] if _hp != -1 else ""
            if scaffold.startswith(opener) and prefill.startswith(opener):
                try:
                    many = render([{"role": "user", "content": uwrap(U)}, {"role": "assistant", **reasoned}] * 3, False)
                    rows = [tok(t, add_special_tokens = False).input_ids for t in (full, many)]
                    for cand in dict.fromkeys((prefill, prefill.rstrip(), opener)):
                        if not cand.startswith(opener) or not all(t.count(header) == 3 and all(
                                t.startswith(cand, s + len(header)) for s in starts(t, header)) for t in (full, many)):
                            continue
                        core = _find_common_token_ids(header + cand, tok, True)[0]
                        if core and all(sum(r[k : k + len(core)] == core for k in range(len(r) - len(core) + 1)) == 3
                                        for r in rows):
                            response_part = header + cand
                            break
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
                # A special token shared with the user marker separates turns only when that marker starts with it (no leading "\n").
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

    # Only strip whitespace from header markers: do NOT strip bos here, since for some
    # tokenizers bos doubles as the turn opener (e.g. SmolLM2 bos == <|im_start|>) and
    # stripping it would leave an unanchored marker that matches inside user content.
    instruction_part = strip_lead(instruction_part, " ", "\t").rstrip(" \t")
    response_part    = strip_lead(response_part, " ", "\t").rstrip(" \t")
    if not instruction_part or not response_part:
        raise ValueError("Unsloth: Auto-detection produced an empty marker - pass instruction_part and response_part.")

    probe_ids = tok(full, add_special_tokens = False).input_ids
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
    """Every named parameter of `model.forward`, unwrapping PEFT / compile layers.

    A wrapper's own forward hides the real signature, so walk down to the base
    model. Used to decide what a dataset column must survive for: anything the
    model is actually fed.
    """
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
    """Is a raw split's `labels` column token-level supervision? True / False /
    None for "cannot tell".

    Judging by the first row's value alone is wrong twice over: a nullable
    token-level column whose first row is null looks like no column at all, and
    dropping it makes the masking pass rebuild labels from `input_ids`, silently
    un-masking exactly what the caller masked. So ask the FEATURE first, then
    the first NON-null row, then give up.

    Everything here is duck-typed rather than version-gated: `Sequence`, `List`
    and `LargeList` all expose their element type as `.feature`, a bare `[...]`
    is the other list spelling, and `Value` / `ClassLabel` are the scalar ones.
    """
    features = getattr(dataset, "features", None)
    feature = None
    try:
        if features is not None: feature = features["labels"]
    except (KeyError, TypeError): feature = None
    if feature is not None:
        if isinstance(feature, (list, tuple)) or hasattr(feature, "feature"): return True
        if type(feature).__name__ in ("Value", "ClassLabel"): return False
        return None  # some nested/unknown feature: ambiguous, and the caller keeps
    # No usable features: an in-memory dict-of-lists, or an IterableDataset.
    value = sample.get("labels") if isinstance(sample, dict) else None
    if value is None:
        # Scan for a non-null row, capped so a streaming or huge split is not walked whole.
        try:
            for i, row in enumerate(dataset):
                if i >= 100: break
                if not isinstance(row, dict): break
                value = row.get("labels")
                if value is not None: break
        except Exception: value = None
    if value is None: return None
    # A string/bytes labels value is a class name, never supervision; treat it as a raw column.
    if isinstance(value, (str, bytes)): return False
    try:
        len(value)
        return True
    except TypeError:
        return False


def _case_variants(trainer, keys):
    """`keys` plus the spellings the trainer's own splits actually use.

    `_has_media` matches by lowercasing a column name, but this whitelist held
    only the lowercase spellings, so `remove_unused_columns` stripped an `Image`
    or `IMAGE_URL` column before the dispatcher could see it and the batch went
    to the text collator that cannot encode it. The observed names are read from
    the splits the trainer holds; the fixed variants below cover a later split
    that only reaches us after the signature is already cached.
    """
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
    """Every supervision column the trainer itself will look for.

    Trainer resolves `args.label_names` once in `__init__` (defaulting to
    `find_labels(model)`) and every later derivation reads the RESOLVED
    `self.label_names`, so a trainer that fills or extends the attribute
    directly -- TRL's `RewardTrainer` sets it, and a custom `compute_loss`
    declares its targets there -- must be honoured too, or the keep-lists below
    drop a column the loss needs.
    """
    names = set()
    for source in (getattr(getattr(trainer, "args", None), "label_names", None),
                   getattr(trainer, "label_names", None)):
        try: names.update(n for n in source or () if isinstance(n, str))
        except TypeError: pass
    return names


def _keep_media_columns(trainer, keys):
    """Stop `remove_unused_columns` stripping media before the collator sees it.

    `_signature_columns` is cached lazily off the model's forward signature, so
    seeding it here is what a later split reads; the trainer only fills it when
    still None, and extending an existing list is additive.
    """
    try:
        existing = getattr(trainer, "_signature_columns", None)
        names = sorted(k for k in _case_variants(
            trainer, {k for k in keys if isinstance(k, str)}))
        if existing is None:
            # Seeding it stops the trainer deriving the signature later, so the
            # model's own forward parameters go in here: a declared
            # `position_ids` or a custom `sample_weight` outside a fixed list
            # would otherwise be removed before collation, silently changing
            # what the model is trained on.
            # `label`/`label_ids` are what HF always keeps; without them a seeded
            # list would drop the columns the loss itself needs. NOT `index`:
            # Trainer's derivation is `+= list(set(["label", "label_ids"] +
            # self.label_names))` on 4.57 through 5.14, so keeping `index` would
            # hand a metadata column to the collator and then to `forward`.
            declared = _model_forward_parameter_names(getattr(trainer, "model", None))
            # Trainer's own derivation does `+= list(set(["label", "label_ids"]
            # + self.label_names))`, so a custom trainer whose supervision is
            # consumed by `compute_loss` rather than declared by `forward` had
            # it dropped here and on every later split. It reads the RESOLVED
            # attribute, so seeding from `args.label_names` alone still lost a
            # trainer that fills `self.label_names` itself.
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
    """A string naming an image/video/audio file, by extension or data URI.

    A plural ambiguous column (`urls`, `paths`, `files`) holds a *list* of
    those strings per row, so recurse rather than call the row safe.
    """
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
    """The text collator, falling back to the caller's own when a batch has media.

    The bypass swaps the trainer-wide collator, and that swap outlives
    construction: `predict(test_dataset = ...)` and an `evaluate` override both
    build their dataloader from `trainer.data_collator`, so a multimodal split
    handed over later reached a collator that cannot process images and either
    failed or trained the modality away. Keeping the original and choosing per
    batch is the only thing that can answer for a split nobody has seen yet.

    Module level so a DataLoader worker under `spawn` can pickle it, which a
    closure or a `type()`-built class cannot.
    """
    def __init__(self, text, media, media_keys, ambiguous_keys = (),
                 companion_keys = ()):
        self.text = text
        self.media = media
        # Kept for the media collator, stripped on the text path; lowercased because _keep tests
        # key.lower(), and a mixed-case dataset_text_field (Body) never matched, so
        # DataCollatorForSeq2Seq died on its raw string.
        self.companion_keys = frozenset(
            k.lower() if isinstance(k, str) else k for k in companion_keys)
        # Split: ambiguous keys are judged by value, since folding matches url by name alone.
        self.ambiguous_keys = frozenset(ambiguous_keys)
        self.media_keys = frozenset(media_keys) - self.ambiguous_keys

    # Images sit in typed content parts, so no top-level key names them; route on the column
    # presence to the media collator, since the text collator cannot read conversations.
    _CONVERSATION_KEYS = frozenset((
        "messages", "conversations", "conversation", "chat",
    ))

    def _has_media(self, features):
        for feature in features or ():
            keys = feature.keys() if isinstance(feature, dict) else ()
            for k in keys:
                if not isinstance(k, str): continue
                lowered = k.lower()
                # Ambiguous names (path/url) are judged by value: name alone would send every plain
                # URL to vision.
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
        # Drops media-only columns from text batches (global whitelist keeps them): ambiguous or
        # companion names by value (raw strings only), media names on sight; media path needs them;
        # remove_unused_columns=False keeps tensor or number output.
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
    """Is this TRL's `DataCollatorForLanguageModeling` in padding-free mode?

    Such a collator flattens the batch, emits `position_ids` and consumes the
    `labels` column, so replacing it costs padding-free batching and any
    `torch_call` wrapper installed on the instance.

    Matched by MRO and module prefix rather than by importing TRL: the class is
    optional at runtime, and an unrelated collator that merely carries a truthy
    `padding_free` must not qualify.
    """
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
    """Fully masked `labels` row indices via Arrow; None unless a flat signed-int list column without null tokens."""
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
    # Batched with_indices filter predicate: reads no column; a class so it pickles to num_proc workers.
    def __init__(self, dropped):
        self.dropped = frozenset(dropped)

    def __call__(self, batch, indices):
        dropped = self.dropped
        return [index not in dropped for index in indices]
pass


class _ResponseMasker:
    """train_on_responses_only(return_function = True): the masking closure plus the arguments it was built
    from. Pickles as those arguments and rebuilds the closure on load, for spawn DataLoader workers."""

    def __init__(self, function, arguments):
        self.function = function
        self.arguments = arguments

    def __call__(self, *args, **kwargs):
        return self.function(*args, **kwargs)

    def __reduce__(self):
        return (_rebuild_response_masker, (self.arguments,))
pass


def _rebuild_response_masker(arguments):
    return train_on_responses_only(None, **arguments)
pass


@_contextlib.contextmanager
def rank_zero_first(dataset):
    """On a multi-rank run, rank 0 runs the body first and the other ranks after it, so their
    `map` calls load the Arrow cache rank 0 wrote instead of recomputing it (the window TRL's own
    `_prepare_dataset` runs in). Only for a file-backed split: an in-memory one writes no cache,
    so waiting would just serialise the ranks. Rank 0 reaches the barrier even when the body
    raises, so the other ranks run it and raise too instead of hanging at the barrier."""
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
    """Wrap a trainer's `_prepare_dataset(dataset, ...)` in `rank_zero_first(dataset)`."""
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
# Tool turns show which plain added tokens a template puts before a turn (FunctionGemma's "<end_function_call>").
_FORGED_PROBE_TOOL_CHATS = (
    [{"role": "user", "content": "Hi there"}, _FORGED_PROBE_CALL, {"role": "user", "content": "And again"},
     {"role": "assistant", "content": "Sure thing"}],
    [{"role": "user", "content": "Hi there"}, _FORGED_PROBE_CALL,
     {"role": "tool", "tool_call_id": "call00001", "name": "get_time", "content": "noon"},
     {"role": "assistant", "content": "Sure thing"}, {"role": "user", "content": "And again"},
     {"role": "assistant", "content": "Sure thing"}],
)

def _forged_marker_rule(processor, tokenizer, special_ids, added_tokens, candidates, stop_ids, header_ids = (), role_stops = ()):
    """Returns (openers, anchor ids, filler id). Only special tokens anchor a turn; Qwen3's "</think>" is plain.
    A marker's own header tokens (Llama's "<|end_header_id|>", Phi-4's "<|assistant|>") start message text,
    so they anchor nothing; a plain added token the template itself puts before a turn does."""
    try:
        anchors = set(special_ids) - (set(header_ids) - set(candidates))
        # Media delimiters ("<|vision_end|>", "<end_of_image>") sit inside a message, never right before a turn.
        anchors -= {i for i, t in added_tokens.items() if any(
            k in str(getattr(t, "content", "")).lower() for k in ("image", "vision", "video", "audio"))}
        # Role stops can be plain added tokens (Phi-4-mini "<|tool|>", special=False), so they count as openers too.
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
            # Some processors want structured user (or all) content, as in marker detection.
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
            # Reasoning chats only show scaffold: a part opener right after unclosed reasoning is no turn boundary.
            (scaffold_rows if any("reasoning_content" in m or "reasoning" in m for m in chat) else rows).append(row)
            rendered += chat in _FORGED_PROBE_CHATS
        def before(row, i):
            k = i - 1
            while k >= 0 and row[k] not in anchors and not tokenizer.decode([row[k]]).strip(): k -= 1
            return k
        # Content-type scaffold (Inkling "<|content_text|>") anchors nothing unless a template also puts it right before an opener.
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
    force_match       = True,  # Match newlines as well!
    tokenizer         = None,  # Optional
    return_function   = False,
    num_proc          = None,
    last_response_only = False, # Train only on the last assistant turn
    mask_out_tokens   = None,  # e.g. ["</think>"] - also mask these inside kept responses
):
    """Train only on responses by masking instruction labels to -100.

    With last_response_only=True, only the final assistant turn is unmasked;
    earlier assistant turns stay at -100 (never written, never copied from
    old_labels).

    mask_out_tokens re-masks the given token strings to -100 even inside kept
    response spans - e.g. mask_out_tokens=["</think>"] reproduces the Nemotron
    Ultra recipe of never training on the thinking closer. Each entry is matched
    as its tokenized id sequence (a leading-space variant is matched too when it
    merges into the string, as with SentencePiece/BPE "▁word" pieces). Atomic added tokens such as "</think>"
    always match exactly; multi-token strings match only where the in-context
    tokenization equals the standalone one.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    _auto_parts = False
    contextual = {}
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
    # As given (before auto-detect / the tokenizer's preset parts): what a pickled masker is rebuilt from.
    _given_instruction_part, _given_response_part = instruction_part, response_part
    # Keep the original object (may be a VLM processor) so auto-detect can read a
    # chat template that lives only on the processor; the matcher uses the inner one.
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

    _detected_parts = False
    reasoning_header = []
    if not _auto_parts and not getattr(_validating_parts, "on", False):
        try:
            _detected = get_chat_template_parts(processor)
            _detected_parts = (_detected[0].strip(), _detected[1].strip()) == (instruction_part.strip(), response_part.strip())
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
    if _auto_parts and response_part.endswith("\n") and not A_right and len_A_must > 1:
        double = tokenizer(response_part + "\n", add_special_tokens = False).input_ids
        if double[:-1] == A_must[:-1] and double[-1] != A_must[-1]:
            alternate_header = double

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

    # The special tokens every rendered conversation opens with act like a bos: they start a new
    # packed sample. GLM-4.x opens with "[gMASK]<sop>" (no bos_token, no assistant end token), so
    # without this the last answer of a row ran into the next sample's system prompt.
    sample_start = []
    try:
        _render_tok = processor if getattr(processor, "chat_template", None) is not None else tokenizer
        if getattr(_render_tok, "chat_template", None) is not None:
            _probe = "⁠SAMPLEPROBE⁠"
            _text  = _render_tok.apply_chat_template([{"role": "user", "content": _probe}], tokenize = False)
            _text  = _text[:_text.find(_probe)] if _probe in _text else ""
            for i in (tokenizer(_text, add_special_tokens = False).input_ids if _text else []):
                if i not in special_ids or not getattr(added_tokens.get(i), "content", "").strip(): break
                # Stop at the first role marker: only what precedes every role opens a sample.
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

    # Mistral / DeepSeek: the answer after a tool result follows the result closer with no assistant marker.
    resume_ids = [token_ids[t] for t in
        ("[/TOOL_RESULTS]", "<｜tool▁outputs▁end｜>", "<｜tool▁output▁end｜>") if t in token_ids]
    resume_stop_ids = frozenset(inner_stop_ids) | {token_ids.get(t) for t in
        ("[TOOL_RESULTS]", "<｜tool▁outputs▁begin｜>", "<｜tool▁output▁begin｜>", "<｜tool▁outputs▁end｜>")}
    # A response marker inside the answer (response_part="</think>") owns the post-tool answer too, even when
    # truncation cut it off, so resume only when the marker is the template's own assistant opener.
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
    if _auto_parts and eos_token_id is not None:
        for opening, closing in (
            ("<｜tool▁outputs▁begin｜>", "<｜tool▁outputs▁end｜>"),
            ("\n\n<function_results>", "\n</function_results>\n\n"),
        ):
            if closing.strip() in token_ids or closing.strip() not in str(_template or ""):
                continue
            prefix = tokenizer(opening, add_special_tokens = False).input_ids[:-1]
            tail = tokenizer(closing, add_special_tokens = False).input_ids[1:]
            if len(prefix) >= 3 and len(tail) >= 3:
                joins = [tokenizer(closing + opening, add_special_tokens = False).input_ids[1:-1]]
                if closing.endswith("\n\n"):
                    joins.append(tokenizer(closing.rstrip() + opening, add_special_tokens = False).input_ids[1:-1])
                merged = tokenizer(closing + "<", add_special_tokens = False).input_ids[1:]
                result_wrappers.append((prefix, tail, joins, merged))
    # Harmony (gpt-oss): the auto-detected marker is the final channel, but a tool call
    # "<|start|>assistant to=functions.x ... <|call|>" is the model's output too.
    harmony_call = None
    # Per-part templates (Inkling, Muse Glimmer) open each message with the response marker: consecutive parts join into one span
    # only when the turn ends with a special token no inner part ends with (Inkling <|content_model_end_sampling|>, Muse Glimmer <|eot|>).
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
            # Multi-call templates end call parts mid-turn: call then reply is one turn there; single-call ones must split them.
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
        # Clear the parts the caller did not give: a pickled masker re-detects them (presets reject explicit parts).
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
    if _auto_parts and "<|call|>" in token_ids and "<|start|>" in token_ids:
        _assistant = tokenizer("<|start|>assistant", add_special_tokens = False).input_ids
        if _assistant and _assistant[0] == token_ids["<|start|>"] and A_must[:len(_assistant)] == _assistant:
            harmony_call = (token_ids["<|call|>"], token_ids["<|start|>"], _assistant)

    # Gemma 4 and FunctionGemma render a tool result inside the model's own turn. Generation stops at the
    # opening marker and the tool writes the rest, so a response span must not train past it.
    tool_result_ids = [
        (token_ids[opener], token_ids[closer], token_ids.get(turn))
        for opener, closer, turn in (
            ("<|tool_response>", "<tool_response|>", "<|turn>"),
            ("<start_function_response>", "<end_function_response>", "<start_of_turn>"),
        )
        if opener in token_ids and closer in token_ids
    ]

    # Typed marker text tokenizes to the real special id and would end the reply early. A turn opens
    # only at row start or after a special token (blanks ok), never after text or inside a closed tool result.
    candidates = {A_first, Q_first} | ({message_start[0]} if message_start else set()) | role_stop_ids
    think_id = token_ids.get("<think>")
    if reasoning_header and think_id is not None and A_first == token_ids.get("</think>") and A_first in special_ids:
        # Even a short instruction_part ("user\n") needs the template's role opener to identify assistant turns.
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
    forged_tool_pairs = tuple((o, c) for o, c, _ in tool_result_ids)
    # Gemma serializes tool strings between escape tokens: a closer inside one is quoted text.
    tool_escape_id = token_ids.get('<|"|>', token_ids.get("<escape>"))
    tool_call_closers = {token_ids[t] for t in ("<tool_call|>", "<end_function_call>") if t in token_ids}

    def _tool_close(row, start, opener, closer):
        # Fast path: the first closer, when nothing between it and the opener can be quoted or structural.
        try: first = row.index(closer, start + 1)
        except ValueError: first = None
        if first is not None:
            segment = row[start + 1 : first]
            if (tool_escape_id is None or segment.count(tool_escape_id) % 2 == 0) and \
                _tool_after_brace(row[first - 1]) and \
                opener not in segment and not any(o in segment for o in forged_openers):
                return first
        # The template closes a result right after its "}": the first such closer outside quotes, before
        # any turn or result opener outside quotes. Quotes left unbalanced (an escape typed in the
        # result) never get there; then the first closer after a "}" is the result's own.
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
        """{opener index: closer index} of real tool results, found one after another."""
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
                # A turn right after the opener: the call went unanswered (results start "response:").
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

    torch_Tensor = torch.Tensor
    torch_int64  = torch.int64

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
    # Up to 4 first ids: one C-level list.index scan each per row; past that one set pass is cheaper.
    mask_out_lookup = {}
    for ids in mask_out_sequences:
        mask_out_lookup.setdefault(ids[0], []).append((ids, len(ids), [-100] * len(ids)))
    mask_out_groups  = tuple(mask_out_lookup.items())
    mask_out_firsts  = frozenset(mask_out_lookup) if len(mask_out_lookup) > 4 else None

    _response_loss_masks = ("attention_mask",)
    def _train_on_responses_only(examples):
        # Leave the original LazyBatch unread so Dataset.map can reuse its Arrow columns.
        if isinstance(examples, LazyBatch):
            examples = examples.copy()
        result = _mask_documents(examples)
        # Pretokenized rows can be padded inside a response: attention_mask 0 is never a target,
        # while an EOS that doubles as PAD keeps mask 1. Applied after packed rows are rejoined.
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

    def _mask_documents(examples):
        # Packed rows (TRL's seq_lengths): mask each document alone, as if unpacked.
        seq_lengths_ = examples.get("seq_lengths") if hasattr(examples, "get") else None
        if seq_lengths_ is None:
            return _train_on_rows(examples)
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
            mask = _row_attention(examples, r, len(row)) if check_think_closer else None
            for length in lengths:
                docs.append(row[start : start + length])
                if check_think_closer:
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
        masked = _train_on_rows(batch)["labels"]
        out, i = [], 0
        for count in splits:
            out.append([t for doc in masked[i : i + count] for t in doc])
            i += count
        return {"labels": torch.tensor(out, dtype = torch.int64) if use_tensors else out}
    pass

    def _train_on_rows(examples):
        input_ids_ = examples["input_ids"]
        use_tensors = False
        if type(input_ids_) is torch_Tensor:
            use_tensors = True
            input_ids_ = input_ids_.tolist()
        elif not isinstance(input_ids_, list) and hasattr(input_ids_, "tolist"):
            # `with_format("numpy")` hands back an ndarray. Slicing one and
            # comparing it to the marker list gives an array, and the `if` on
            # that raised "truth value ... is ambiguous" before a single row was
            # masked. Not `use_tensors`: numpy is a read-side format that
            # `datasets` re-applies on the way out, so lists are what to return.
            input_ids_ = input_ids_.tolist()
        if "labels" in examples:
            # Type-check labels the same way input_ids is above: under
            # datasets.map(batched = True) a "labels" column arrives as a plain
            # list of lists, which has no .tolist() and raised AttributeError.
            labels_ = examples["labels"]
            if type(labels_) is torch_Tensor or (
                not isinstance(labels_, list) and hasattr(labels_, "tolist")):
                labels_ = labels_.tolist()
            assert(len(labels_) == len(input_ids_))
        else:
            labels_ = [None]*len(input_ids_)

        all_labels = []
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
                if check_think_closer:
                    mask = _row_attention(examples, r, n)
                    if mask is not None:
                        while visible and mask[visible - 1] == 0:
                            visible -= 1
                forged = _forged_positions(source_list, tool_ranges, visible)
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

                            # Extend over optional tokens, backward then forward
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

            if part_spans and len(spans) > 1:
                joined = [spans[0]]
                for start, end in spans[1:]:
                    prev_start, prev_end = joined[-1]
                    if prev_end < start <= prev_end + len_A_must + len(A_right_forward) and \
                        list(input_ids[prev_end : prev_end + len_A_must]) == A_must and \
                        not _ends_turn(input_ids, prev_start, prev_end):
                        joined[-1] = (prev_start, end)
                    else:
                        joined.append((start, end))
                spans = joined

            # Apply labels (last assistant turn only when last_response_only).
            # spans[-1:] is [] when no assistant turn was found, so such samples
            # stay fully masked at -100.
            apply_spans = spans[-1:] if last_response_only else spans
            for assistant_k, user_j in apply_spans:
                if not use_old_labels:
                    labels[assistant_k : user_j] = source_ids[assistant_k : user_j]
                else:
                    labels[assistant_k : user_j] = old_labels[assistant_k : user_j]

            # A result runs through its closing marker, or up to the next turn when the call was never
            # answered. The model emits only the first opener: one directly after a result's closer is the
            # tool's next result (several calls in one turn), so it is masked as well.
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
            if mask_out_lookup:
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
        return { "labels" : torch.tensor(all_labels, dtype = torch.int64) if use_tensors else all_labels }
    pass
    if return_function:
        # Picklable: spawn DataLoader workers pickle the collator holding this masker (a local closure
        # cannot be pickled); the worker rebuilds it from the same arguments.
        return _ResponseMasker(_train_on_responses_only, dict(
            instruction_part   = _given_instruction_part,
            response_part      = _given_response_part,
            force_match        = force_match,
            tokenizer          = processor,
            return_function    = True,
            num_proc           = num_proc,
            last_response_only = last_response_only,
            mask_out_tokens    = mask_out_tokens,
        ))

    _num_proc_was_auto = num_proc is None or type(num_proc) is not int
    if _num_proc_was_auto:
        # Shared policy (affinity, cgroup CPU and memory, datasets' start method); cpu_count + 4 counted the whole host.
        from .dataset_num_proc import get_dataset_num_proc
        num_proc = get_dataset_num_proc(None)

    # Single-process small datasets (workers cost more than they save, and large auto
    # num_proc caused Windows spawn loops #3211/#3397); keep explicit user values.
    _MIN_ROWS_FOR_MULTIPROC = 5_000
    def _effective_num_proc(dataset):
        # `1` means "no multiprocessing" to everyone who passes it, but datasets
        # >= 4.1 pools for any num_proc >= 1, so returning it verbatim built a
        # Pool(1): one forked child holding a whole tokenizer, on a split over
        # _MIN_ROWS_FOR_MULTIPROC where the guard below no longer applies. That
        # left UNSLOTH_DATASET_NUM_PROC=0 -- the remedy the dead-worker message
        # recommends -- still forking. `None` is in-process on every supported
        # release, and is what datasets 3.x already did with `1`.
        if num_proc is None or num_proc == 1: return None
        if not _num_proc_was_auto: return num_proc  # honor explicit user value
        try:
            if len(dataset) < _MIN_ROWS_FOR_MULTIPROC: return None
        except TypeError:
            return None  # unknown length (e.g. IterableDataset)
        return num_proc
    pass

    # `remove_unused_columns = False` is the user asking for their columns to
    # survive, and HF's Trainer honours it: a custom `compute_loss` can pop a
    # `sample_weight` the model itself never declares, so the model-input
    # keep-lists below would delete the weighting the run depends on.
    _keep_every_column = not getattr(
        getattr(trainer, "args", None), "remove_unused_columns", True)

    # transformers 5.0+ VLMs skip dataset prep in SFTTrainer.__init__
    # (skip_prepare_dataset=True when _is_vlm), so tokenize before masking.
    def _maybe_tokenize_dataset(dataset):
        if dataset is None:
            return dataset, False
        # An empty split has no row to peek at and nothing to tokenize.
        sample = next(iter(dataset), None)
        if sample is None or "input_ids" in sample:
            return dataset, False
        # The already-unwrapped text tokenizer, and the `tokenizer =` override
        # when the caller gave one: the response markers were tokenized with it,
        # so encoding here with anything else yields IDs they can never match.
        _tok = tokenizer
        max_length = getattr(trainer.args, "max_length", None) or getattr(trainer.args, "max_seq_length", 2048)
        text_field = getattr(trainer.args, "dataset_text_field", "text")
        def _tokenize_fn(examples):
            texts = examples.get(text_field)
            if texts is None: texts = examples.get("text", [])
            # `or` boolean-tested the column, which under `with_format("numpy")`
            # is an ndarray and raises "truth value ... is ambiguous". Presence,
            # not truthiness, is the question, and the tokenizer wants a list.
            if not isinstance(texts, list) and hasattr(texts, "tolist"):
                texts = texts.tolist()
            return _tok(texts, truncation=True, max_length=max_length, padding=False)
        _map_kwargs = {"batched": True, "num_proc": _effective_num_proc(dataset)}
        if isinstance(dataset, IterableDataset):
            _map_kwargs = {"batched": True}
        # Drop the raw columns we just tokenized. Keeping them would hand the
        # collator a string column it cannot stack into a tensor. Two exceptions:
        # `labels`, which is already token-level and which the masking pass below
        # intersects with, so removing it would un-mask what the caller masked;
        # and anything `model.forward` declares, such as a per-row `sample_weight`
        # or a custom auxiliary target, which the tokenizer does not recreate and
        # which the later model-input keep-list never gets the chance to save.
        _raw_columns = getattr(dataset, "column_names", None) or list(sample.keys())
        # For plain text there are no pre-existing labels or masks to merge from Arrow.
        fuse = type(dataset) is Dataset and _raw_columns == [text_field] and dataset.format["type"] is None
        def _tokenize_and_mask(examples):
            batch = _tokenize_fn(examples)
            return {**batch, **_train_on_responses_only(batch)}
        if not isinstance(_raw_columns, dict):
            _keep = _model_forward_parameter_names(getattr(trainer, "model", None))
            # The label names too, as the keep-lists further down already do:
            # supervision consumed by a custom `compute_loss` is not declared by
            # `forward`, and `remove_columns` here deletes it for good, so those
            # later lists never get the chance to save it.
            _keep |= _configured_label_names(trainer)
            # `labels` only when it really is token-level. A raw split can carry
            # a SCALAR `labels` (a class id), and keeping that as supervision
            # sent an int into `_train_on_responses_only`, which calls
            # `len(old_labels)` on it: `TypeError: object of type 'int' has no
            # len()`. A scalar is metadata for the tokenized split and goes with
            # the other raw columns. This has to DISCARD rather than decline to
            # add: `_keep` already holds every name `forward` declares, and every
            # causal LM declares `labels`, so the scalar was kept regardless.
            # Ambiguity resolves to keeping: a kept scalar raises loudly at the
            # masking pass, while a dropped sequence corrupts the run in silence.
            if _labels_are_token_level(dataset, sample) is False:
                _keep = _keep - {"labels"}
            else:
                _keep = _keep | {"labels"}
            # The raw text always goes, whatever else asks for it: it was just
            # turned into `input_ids`, and a `forward` that happens to declare a
            # `text` parameter would otherwise keep the string column for the
            # collator to fail on.
            _keep -= {text_field, "text"}
            # This strip runs before the keep-list at the end of the function, so
            # it has to honour the opt-out itself or the column is already gone.
            # Only the text just tokenized still goes: it is the string the
            # collator cannot stack, and its tokens replace it.
            if _keep_every_column:
                _keep |= set(_raw_columns) - {text_field, "text"}
                # Minus the scalar `labels` again: this union re-added every raw
                # column, so it undid the discard above and sent an int into
                # `_train_on_responses_only`, which calls `len(old_labels)` on it.
                if _labels_are_token_level(dataset, sample) is False:
                    _keep -= {"labels"}
            _map_kwargs["remove_columns"] = [c for c in _raw_columns if c not in _keep]
        import warnings as _w
        with _w.catch_warnings():
            _w.filterwarnings("ignore", message=".*couldn't be hashed properly.*")
            with _tokenizer_threads(_map_kwargs.get("num_proc")):
                return dataset.map(_tokenize_and_mask if fuse else _tokenize_fn, **_map_kwargs), fuse
    pass

    # Drop samples with all labels -100 (no training signal). Happens when
    # truncation cuts off the response_part (e.g. long GPT-OSS reasoning
    # channels), which would give NaN loss from cross_entropy(mean)'s 0/0.
    def _has_valid_labels(example):
        labels = example.get("labels")
        if labels is None: return True
        if type(labels) is torch_Tensor:
            return (labels != -100).any().item()
        return any(l != -100 for l in labels)
    pass

    def _diagnose_truncation(dataset, dropped, fatal):
        # When (nearly) the whole dataset is masked away, the usual cause is
        # truncation: max_length cut off the response marker before masking found
        # it. Raise when nothing is left to train on, otherwise just warn so the
        # surviving rows still train (matching the old filter behaviour).
        if getattr(trainer.args, "packing", False): return
        max_length = getattr(trainer.args, "max_length", None) or getattr(trainer.args, "max_seq_length", None)
        # Truncation evidence is a row sitting at the length cap (max_length cut its
        # tail, including the response marker). Without a known cap, or for short rows,
        # a fully masked row is a wrong template / response_part, not truncation, so we
        # keep the generic error instead of telling users to raise max_length.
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

    # Streaming rows cannot be counted or filtered, and fix_zero_training_loss
    # skips them too, so read a bounded prefix instead. Iterating restarts the
    # stream, so no rows are consumed.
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
            return  # unreadable stream: leave it exactly as before
        if rows == 0: return
        # Only a stream that ENDED inside the prefix is provably all masked. A
        # longer one may be sorted or filtered so that responses start later, and
        # refusing it would block a run that trains fine, so only warn.
        if rows <= _STREAM_SCAN_ROWS:
            raise _no_training_signal(dataset_name, "")
        print("Unsloth: Warning: " + _no_training_signal_message(
            dataset_name, f" (first {_STREAM_SCAN_ROWS} samples)",
        ) + "\nLater samples may still carry responses, so training continues.")
    pass

    def _filter_fully_masked(dataset, dataset_name="dataset"):
        if isinstance(dataset, IterableDataset):
            # Cannot filter an IterableDataset efficiently, but a fully masked one
            # would otherwise train on no signal at all.
            _check_streaming_labels(dataset, dataset_name)
            return dataset
        if "labels" not in dataset.column_names:
            return dataset
        # filter rewrites the whole Arrow table even when it drops nothing, so scan the
        # labels column cheaply first; the common case (0 fully masked) returns as-is.
        n_before = len(dataset)
        # Track only the fully masked rows, so a huge clean corpus builds no per-row list.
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
            return dataset  # nothing fully masked
        # Most rows masked away across the WHOLE dataset usually means truncation.
        # Only fatal when no rows survive; otherwise warn and keep the valid rows.
        if len(dropped) / n_before >= 0.9:
            _diagnose_truncation(dataset, dropped, fatal = len(dropped) == n_before)
        # Everything masked and not from truncation: the markers do not match the
        # template at all, so fail clearly instead of returning an empty dataset.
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

    # Vision/processor collators (e.g. UnslothVisionDataCollator) rebuild labels
    # from the processor at collate time, so dataset-level masking is ignored and
    # replacing the collator would break image handling. Enable response masking on
    # the collator itself and skip the text dataset path.
    def _is_vision_collator(collator):
        if collator is None: return False
        if any(b.__name__ == "UnslothVisionDataCollator" for b in type(collator).__mro__): return True
        # A vision collator may hold the processor under .processor or the common .tokenizer field
        # (e.g. DataCollatorForSeq2Seq(tokenizer=processor)); any multimodal half marks it.
        # Not `image_processor` alone: a Whisper/audio or video-only processor exposes
        # `feature_extractor`/`audio_processor`/`video_processor` and nothing else, so it
        # missed every guard below and went straight to the collator repair, which drops
        # the modality columns. Same list `_derive_multimodal_columns` asks for outputs.
        _halves = ("image_processor", "video_processor", "feature_extractor",
                   "audio_processor", "qformer_tokenizer")
        for attr in ("processor", "tokenizer"):
            obj = getattr(collator, attr, None)
            if obj is not None and any(hasattr(obj, h) for h in _halves): return True
        return any(hasattr(collator, h) for h in _halves)
    pass

    # Processor outputs beside `input_ids`; a row with any of these needs its collator.
    # Only the floor: the real set is derived below from the installed processor.
    _MULTIMODAL_COLUMNS = frozenset((
        "pixel_values", "pixel_values_videos", "pixel_attention_mask",
        "image_grid_thw", "video_grid_thw", "image_sizes", "image_sizes_videos",
        "images", "image", "videos", "video", "audio", "audios",
        "token_type_ids_images", "input_features", "input_features_mask",
        "audio_values", "audio_attention_mask", "input_audio_embeds",
        "aspect_ratio_ids", "aspect_ratio_mask", "cross_attention_mask",
        # Processor-specific spellings: phi4_multimodal, pix2struct, kosmos-2.5.
        "image_pixel_values", "audio_input_features", "audio_embed_sizes",
        "high_res_pixel_values", "flattened_patches",
        # Fuyu keeps its preprocessed images here, beside `input_ids`.
        "image_patches", "image_patches_indices",
        # Integer side-cars whose dtype reads as plain, so only the name refuses:
        # Gemma 3 declares `num_crops`, Llama 3.2 Vision `num_tiles`.
        "num_crops", "num_tiles",
    ))

    # Names the text tokenizer owns; a processor half repeating one of these must
    # not turn every text-only row into a refusal.
    _TEXT_COLUMNS = frozenset((
        "input_ids", "attention_mask", "token_type_ids", "position_ids",
        "labels", "label", "label_ids", "special_tokens_mask",
        "offset_mapping", "length",
    ))

    def _derive_multimodal_columns():
        """The non-text names this processor actually produces.

        A hand list rots: Fuyu emits `image_patches`/`image_patches_indices` and
        every new model spells its own. Each processor half declares its outputs
        in `model_input_names`, so ask them and subtract the text half.
        """
        _halves = ("image_processor", "video_processor", "feature_extractor",
                   "audio_processor", "qformer_tokenizer")
        names = set()
        holders = [getattr(processor, attr, None) for attr in _halves]
        # The processor's own list merges text and vision (that is the only place
        # FuyuProcessor names `image_patches_indices`), so take it too.
        if processor is not tokenizer: holders.append(processor)
        # With the `tokenizer =` override `processor` is the unwrapped text
        # tokenizer, and the real multimodal processor is only on the collator.
        _coll = getattr(trainer, "data_collator", None)
        for attr in ("processor", "tokenizer"):
            held = getattr(_coll, attr, None)
            if held is None or held is processor or held is tokenizer: continue
            holders.append(held)
            holders += [getattr(held, a, None) for a in _halves]
        # `_is_vision_collator` also accepts a half held straight on the collator
        # (`collator.image_processor`), and that half names its own outputs too.
        holders += [getattr(_coll, a, None) for a in _halves]
        for holder in holders:
            if holder is None: continue
            try: names.update(getattr(holder, "model_input_names", None) or ())
            except Exception: pass
        names -= set(getattr(tokenizer, "model_input_names", None) or ())
        return frozenset(names - _TEXT_COLUMNS)
    pass

    # A previous call already swapped in the dispatcher, so unwrap it back to
    # the collator the caller actually built. Nothing below recognises the
    # wrapper: its attributes forward to the TEXT half, so `_is_vision_collator`
    # sees a plain text tokenizer and the swap at the end replaces the whole
    # dispatcher with a bare text collator -- and a later multimodal
    # `evaluate`/`predict` loses the media fallback. Restoring the original
    # instead makes a repeated call reproduce the first one. Before
    # `_derive_multimodal_columns` runs, which reads the collator's processor.
    if isinstance(getattr(trainer, "data_collator", None), _MediaAwareCollator):
        trainer.data_collator = trainer.data_collator.media

    try:
        _MULTIMODAL_COLUMNS = _MULTIMODAL_COLUMNS | _derive_multimodal_columns()
    except Exception:
        pass

    # Keys and `type` tags a chat turn uses to point at an image/video/audio.
    # `input_image`/`input_video` are the responses-API spelling of the same
    # parts, and `mlx/loader.py` already renders them as media.
    _MEDIA_KEYS = frozenset((
        "image", "images", "image_url", "video", "videos", "video_url",
        "audio", "audios", "audio_url", "input_audio", "pixel_values",
        "input_image", "input_video",
        "bytes", "path", "url",
    ))

    # The subset of those keys that is media only half the time: `meta = {"url":
    # ..., "path": "corpus/shard.jsonl"}` is ordinary provenance on a text corpus,
    # so refusing on the key name alone refuses a healthy text-only run. Judged by
    # value instead, exactly like `_AMBIGUOUS_MEDIA_COLUMNS` at the top level.
    # `bytes` stays a hard reject: raw binary is never text.
    _AMBIGUOUS_MEDIA_KEYS = frozenset(("path", "url"))

    # Top-level column names that only ever point at media. A pretokenized VLM
    # set often keeps its media as a plain URL/path string beside `input_ids`,
    # and a string value alone looks like text, so the name has to say so.
    _MEDIA_COLUMNS = frozenset((
        "image_url", "image_urls", "img_url", "img_urls", "image_link",
        "video_url", "video_urls", "audio_url", "audio_urls",
        "input_image", "input_images", "input_video", "input_videos",
        "input_audio", "input_audios",
        "image_path", "image_paths", "img_path", "img_paths",
        "video_path", "video_paths", "audio_path", "audio_paths",
        "image_file", "image_files", "video_file", "video_files",
        "audio_file", "audio_files", "image_bytes",
        # `*_filename` is as common a spelling as `*_path`, and only `image_`
        # was here: a `video_filename`/`audio_filename` column matched neither
        # list, so its plain string schema called the split text-only.
        "image_filename", "image_filenames", "video_filename", "video_filenames",
        "audio_filename", "audio_filenames",
        # Bare names, which `_MEDIA_KEYS` already treats as unambiguous media one
        # level down. A pretokenized set storing "cat.jpg" in a plain `img` column
        # looked like text on schema alone, so the value was never examined and the
        # images were dropped before training.
        "img", "imgs", "image", "images", "video", "videos", "audio", "audios",
        # `picture`/`photo` name an image as unambiguously as `image` does, and
        # neither list had them: a pretokenized set keeping "cat.jpg" under
        # `picture` read as text on schema alone and lost its images.
        "picture", "pictures", "photo", "photos",
        # `bytes` is already an unambiguous media key one level down, and the
        # top-level list did not have it: a flattened base64 payload in a
        # `bytes` column has a string schema, so it read as text and the
        # replacement collator dropped it.
        "bytes",
    ))

    # A name that only ever points at media points at media nested too: a turn
    # storing `{"image_path": "cat.jpg"}` is exactly the top-level column moved
    # one level down, and a nested string is what `_is_plain_text` calls text.
    _MEDIA_KEYS = _MEDIA_KEYS | _MEDIA_COLUMNS

    # Names that are media half the time and an ordinary text field the other
    # half (`path` is a source file, `url` a citation), so refusing on the name
    # would refuse good text runs. Ask the value instead.
    _AMBIGUOUS_MEDIA_COLUMNS = frozenset((
        "path", "paths", "url", "urls", "uri", "file", "files",
        "file_path", "filepath", "file_name", "filename", "media", "source_url",
    ))

    # Those names are ambiguous nested too: `{"file_path": "images/cat.jpg"}` in a
    # turn or a `meta` struct is the top-level column moved one level down, and
    # only `path`/`url` were value-scanned there, so every other spelling was
    # called text and its media dropped.
    _AMBIGUOUS_MEDIA_KEYS = _AMBIGUOUS_MEDIA_KEYS | _AMBIGUOUS_MEDIA_COLUMNS

    # Keys whose dtype cannot settle the column. `type` joins the ambiguous
    # media names because the chat-part convention puts the modality in the
    # value: `{"type": "image", "content": "cat.jpg"}` is all `string`.
    _VALUE_SCAN_KEYS = _AMBIGUOUS_MEDIA_KEYS | frozenset(("type",))


    def _feature_holds_strings(feature, _depth = 0):
        """True when this column's values are strings, or lists of them."""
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
        """The whole column in batches, or None when it must not be scanned.

        Reading a `datasets.Image`/audio column decodes every row (minutes and
        gigabytes on a real VLM set) to learn what its dtype already says, and
        `_columns_are_provably_text` refuses such a column anyway, so only ever
        scan a column the schema calls a string.
        """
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
        """Whether the schema says this column's values are strings."""
        features = getattr(split, "features", None)
        if not features: return False
        try:
            return _feature_holds_strings(features.get(name))
        except Exception:
            return False
    pass

    # Ambiguous string columns that could not be read past the sample. Named in
    # the refusal below, since dropping the column is the fix when it is text.
    _unscannable_media_columns = set()

    def _ambiguous_column_holds_media(split, name, rows):
        """Whether an ambiguous column points at media, over EVERY row when the
        split can be scanned: the 16-row sample misses a `cat.jpg` on row 5, and
        its dtype is `string` either way, so the schema cannot answer for it.
        Reading one string column is cheap - no image is ever decoded.
        """
        batches = _string_column_batches(split, name)
        if batches is None:
            # Not strings, so the name alone cannot make the column media.
            if not _column_holds_strings(split, name):
                return any(_looks_like_media_value(row.get(name)) for row in rows)
            # Strings this split will not hand over in full (streaming, or a
            # column a custom transform owns). The sample cannot speak for the
            # rows it never reads, and guessing "text" drops a media column
            # silently, so refuse instead.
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
        """Whether EVERY row of a text column really holds a string.

        `Value('string')` is nullable, so a `None` past the sample keeps the
        dtype and would reach the plain tokenizer, crashing the run mid-`map`
        instead of being refused here.
        """
        batches = _string_column_batches(split, name)
        if batches is None: return True                  # the sample decided
        try:
            for batch in batches:
                if not all(isinstance(v, str) for v in batch[name]): return False
            return True
        except Exception:
            # The scan blew up partway (a custom transform needing the columns
            # `select_columns` just removed), so only the sampled rows were ever
            # checked and the rest are unproven. Refuse, exactly as the ambiguous
            # media scan does, rather than call the failure a proof.
            _unscannable_media_columns.add(name)
            return False
    pass

    def _has_media_column(names, rows, split = None):
        """True when a top-level column points at media the text path would drop."""
        names = [n for n in names if isinstance(n, str) and n not in _TEXT_COLUMNS]
        if any(n.lower() in _MEDIA_COLUMNS for n in names): return True
        # An ambiguous name costs a scan, so only reach it if no name settled it.
        return any(n.lower() in _AMBIGUOUS_MEDIA_COLUMNS and
                   _ambiguous_column_holds_media(split, n, rows) for n in names)
    pass

    def _is_plain_text(value, _depth = 0):
        """True only for text/scalars and nests of them.

        A column name says nothing about its contents: `messages` holds a list of
        turns whose content can be inline image parts, and dropping that column
        would drop the images. So anything the text path cannot encode -- a dict
        naming media, a PIL image, bytes -- is not plain text.
        """
        # A `data:` URI names its own media type, so unlike an extensionless
        # http URL there is nothing to weigh: it is an image/video/audio payload
        # wherever it turns up, including a column no name list covers.
        if isinstance(value, str):
            # Suffix as well as data URI: `attachments = ["cat.jpg"]` is a media
            # reference the text path cannot encode, and a scan that only weighed
            # `data:` called the column proven and dropped it.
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
        # Tokenizer/model columns are numeric by construction; the rest is what
        # can smuggle in images. A column the schema already proved needs no
        # second opinion: it judged EVERY row, where re-reading it as a value is
        # strictly weaker and misreads the tensor/ndarray `with_format("torch")`
        # and `with_format("numpy")` hand back for an ordinary numeric column.
        # The configured text field, when it really is a bare string, is prose by
        # definition and is exempt from the filename-suffix test. Otherwise an
        # assistant answer that happens to read `cat.jpg` classified the whole
        # column as a media reference and the text bypass was refused with the
        # vision-collator error, for a split the tokenizer handles fine. Only a
        # bare string: a `messages`-style field holding a list of turns can still
        # carry inline image parts, so that one is scanned as before.
        field = _configured_text_field()
        return all(_is_plain_text(v) for k, v in row.items()
                   if k not in _TEXT_COLUMNS and k not in schema_proven
                   and not (k == field and isinstance(v, str)))
    pass

    # A one-row peek calls a mixed split text-only: row 0 holds plain `messages`
    # while a later row hides an inline image. Sample a small fixed number of rows
    # instead - bounded, so a huge or streaming split stays cheap.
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

    # A sample of any fixed size is guesswork: a 200-row split reads 16 positions,
    # so an image on row 5 goes unseen and the strip below drops it. Arrow types
    # are uniform down a column, so the schema answers for EVERY row at once, and
    # reading it is constant time - where scanning one `datasets.Image` column
    # exhaustively decodes each image (~1ms/row, ~94s per 100k rows).
    _PLAIN_DTYPES = ("string", "large_string", "bool", "null", "int", "uint",
                     "float", "double", "decimal", "date", "time", "duration",
                     "timestamp")

    def _leaf_dtype_is_float(feature, _depth = 0):
        """Does this feature bottom out in a float dtype?"""
        if feature is None or _depth >= 8: return False
        inner = getattr(feature, "feature", None)
        if inner is not None: return _leaf_dtype_is_float(inner, _depth + 1)
        dtype = getattr(feature, "dtype", None)
        return isinstance(dtype, str) and dtype.startswith(
            ("float", "double", "half", "bfloat"))

    def _leaf_dtype_is_narrow_int(feature, _depth = 0):
        """Does this feature bottom out in a sub-32-bit integer?

        That is a raw buffer, not tokens: int16 PCM, uint8 pixels. Token ids
        arrive as int32/int64 from every tokenizer, and the columns they land in
        are exempted by `_TEXT_COLUMNS` before this is ever asked.
        """
        if feature is None or _depth >= 8: return False
        inner = getattr(feature, "feature", None)
        if inner is not None: return _leaf_dtype_is_narrow_int(inner, _depth + 1)
        dtype = getattr(feature, "dtype", None)
        return isinstance(dtype, str) and dtype.startswith(
            ("int8", "int16", "uint8", "uint16"))

    # Column names that hold raw audio samples. 32-bit PCM is as much a waveform
    # as the 16-bit kind, so width cannot settle it and the name has to: the
    # wide-int allowance below exists for pretokenized token ids, and these are
    # not that.
    # Columns whose NAME says base64 media, whatever the value looks like. A bare
    # payload carries no `data:` prefix, so the value check cannot see it, and
    # base64-decoding to sniff magic bytes is neither cheap nor reliable. The
    # name is the evidence here, the same trade `_RAW_SAMPLE_COLUMNS` makes for
    # PCM.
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
        """Does this feature bottom out in any number at all?"""
        if feature is None or _depth >= 8: return False
        inner = getattr(feature, "feature", None)
        if inner is not None: return _leaf_dtype_is_numeric(inner, _depth + 1)
        dtype = getattr(feature, "dtype", None)
        return isinstance(dtype, str) and dtype.startswith(
            ("int", "uint", "float", "double", "half", "bfloat"))

    def _is_numeric_array_feature(feature):
        """`Array2D`/`Array3D`/`Array4D`/`Array5D`, by shape rather than name."""
        return (getattr(feature, "shape", None) is not None
                and isinstance(getattr(feature, "dtype", None), str))

    def _feature_is_plain_text(feature, _depth = 0, _seq_depth = 0):
        """True only when this column type cannot hold media in any row.

        `_seq_depth` counts sequence nesting only, so a struct holding a token
        column stays at the depth its sequence gives it.
        """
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
        # A multi-dimensional numeric block is a tensor, whatever the column is
        # called: `Array4D(float32)` under `frames` is video, and the leaf dtype
        # check below called it plain, so the column was marked proven, its
        # values never read, and the media dropped.
        if _is_numeric_array_feature(feature): return False
        inner = getattr(feature, "feature", None)           # Sequence/List/LargeList
        if inner is not None:
            # Same for a float sequence: `Sequence(float32)` under `speech` is a
            # waveform, and `Sequence(int16)` under the same name is the same
            # waveform stored as PCM. Wider integer sequences stay plain -- that
            # is the shape every pretokenized column has, and refusing them would
            # refuse the case this bypass exists for.
            if _leaf_dtype_is_float(inner): return False
            if _leaf_dtype_is_narrow_int(inner): return False
            return _feature_is_plain_text(inner, _depth + 1, _seq_depth + 1)
        # Value/ClassLabel name a primitive dtype. Image is "PIL.Image.Image" and
        # Audio/Video a dict, so anything unrecognised stays unsafe.
        dtype = getattr(feature, "dtype", None)
        if not isinstance(dtype, str): return False
        # A sequence OF sequences of integers is a numeric block, not tokens:
        # `Sequence(Sequence(int64))` under `frames` is quantised video, and the
        # wide-int allowance above waved it through on its leaf dtype alone,
        # marking the column proven so its values were never read. A pretokenized
        # column reaches its integers one sequence down; anything deeper is a
        # tensor by shape, exactly as `Array2D` is above.
        if _seq_depth >= 2 and dtype.startswith(("int", "uint")): return False
        return dtype.startswith(_PLAIN_DTYPES)
    pass

    def _feature_is_bare_string(feature, _depth = 0):
        """A `Value("string")`/`large_string`, bare or in a list of them.

        `Sequence(Value("string"))` too: `attachments = ["cat.jpg"]` advertises
        nothing in its dtype, so declaring it proven text skipped the value scan
        and the column was dropped, training silently without the media.
        """
        inner = getattr(feature, "feature", None)
        if inner is not None:
            return _depth < 3 and _feature_is_bare_string(inner, _depth + 1)
        if isinstance(feature, (list, tuple)):
            return (_depth < 3 and len(feature) == 1
                    and _feature_is_bare_string(feature[0], _depth + 1))
        dtype = getattr(feature, "dtype", None)
        return isinstance(dtype, str) and dtype.startswith(("string", "large_string"))

    def _feature_needs_a_value_scan(feature, _depth = 0):
        """Whether the dtypes alone cannot settle this column.

        Two all-string shapes decide at value level. A nested `path`/`url` is
        `string` for both a media reference and ordinary provenance. So is a
        `type` tag: `{"type": "image", "content": "cat.jpg"}` is an image part
        and `{"type": "text", ...}` is not, and calling the schema plain marked
        the column proven, which skips the tag check in `_row_is_plain_text` and
        drops the media silently.
        """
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
        """Whether EVERY row of a struct the schema could not settle is text.

        The 16-row sample misses a `cat.jpg` on row 5000 and the schema says
        `string` either way, so read the whole column - the same trade the
        top-level ambiguous columns already make. Callers gate on
        `_feature_is_plain_text` first, so no Image/Audio column is ever decoded.
        """
        try:
            len(split)                                   # map-style only
            batches = split.select_columns([name]).iter(batch_size = 1000)
            for batch in batches:
                if not all(_is_plain_text(v) for v in batch[name]): return False
            return True
        except Exception:
            # A stream cannot speak for the rows it never hands over; guessing
            # "text" would drop a media column silently, so refuse instead.
            _unscannable_media_columns.add(name)
            return False
    pass

    def _is_map_style(split):
        """Can this split be indexed and scanned, or is it a one-pass stream?"""
        try:
            len(split)
            return True
        except Exception:
            return False
    pass

    def _columns_are_provably_text(split, names):
        """`(every column is text, the columns the schema itself proved)`.

        The second half is threaded down to `_row_is_plain_text`, which must not
        re-judge a column the schema has already settled for every row.
        """
        features = getattr(split, "features", None)
        if features:
            proven = set()
            try:
                for name, feature in features.items():
                    if name in _TEXT_COLUMNS: continue
                    # Name plus shape, because `_feature_is_plain_text` never sees
                    # the column name and int32 PCM is indistinguishable from token
                    # ids by dtype alone.
                    if str(name).lower() in _BASE64_MEDIA_COLUMNS:
                        return False, proven
                    if str(name).lower() in _RAW_SAMPLE_COLUMNS and \
                        getattr(feature, "feature", None) is not None and \
                        _leaf_dtype_is_numeric(feature): return False, proven
                    if not _feature_is_plain_text(feature): return False, proven
                    # Bare strings too, not just the structs the schema cannot
                    # settle. A `data:image/...` URI identifies itself, and an
                    # unlisted column holding one on row 5000 is invisible to the
                    # 16 sampled rows that were the only value check a bare
                    # string got. The scan is a `startswith` per row.
                    #
                    # Map-style only, unlike the struct case. A struct advertises
                    # its own ambiguity with a `path`/`url`/`type` key, so a
                    # stream that cannot be scanned is right to be refused; a
                    # bare `string` advertises nothing, and refusing it would
                    # refuse every streamed text column there is.
                    _scan = _feature_needs_a_value_scan(feature) or (
                        _feature_is_bare_string(feature) and _is_map_style(split))
                    # Never the configured text field, when its schema says bare
                    # string. Its contents are prose the tokenizer will encode,
                    # so weighing them for filename suffixes refused a whole
                    # split over an assistant answer that read `cat.jpg`. The
                    # caller still proves the column is all strings separately;
                    # a STRUCTURED text field is not exempt and is scanned here
                    # as before, because a list of turns can hold image parts.
                    if name == _configured_text_field() and _feature_is_bare_string(feature):
                        _scan = False
                    if _scan and not _column_values_are_plain_text(split, name):
                        return False, proven
                    # A plain string column is NOT added: `proven` exists so a
                    # numeric column that `with_format` hands back as a tensor is
                    # not re-judged by value, and a string stays a string under
                    # every format. Leaving it out costs nothing -- the sampled
                    # rows are read either way -- and is what lets a `data:` URI
                    # in an unlisted column be seen at all.
                    if not _feature_is_bare_string(feature): proven.add(name)
                return True, proven
            except Exception:
                return False, proven
        # No schema (an unresolved stream): a sample cannot prove what the rows it
        # never reads hold, so trust only the tokenizer's own columns.
        return not (set(names) - _TEXT_COLUMNS), set()
    pass

    def _has_custom_transform(split):
        """Does this split rewrite its rows on the way out?

        `with_format("torch")`/`("numpy")` re-type a column and keep its meaning,
        which is why the schema is allowed to speak for every row. `with_transform`
        does not: a `Value("string")` column can be decoded into a PIL image at
        read time, so the schema describes the storage and not what the collator
        will see. Drop the proof and let the rows be judged on their values.
        """
        try:
            fmt = getattr(split, "format", None)
            kind = fmt.get("type") if isinstance(fmt, dict) else None
            return (kind or getattr(split, "_format_type", None)) == "custom"
        except Exception:
            return False
    pass

    def _split_views(dataset):
        """`(column names, sampled rows, provably text, schema-proven, split)` per split.

        `iter()` restarts a datasets IterableDataset, so peeking rows does not
        consume the stream (this is how `_maybe_tokenize_dataset` peeks too).
        """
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
            # `provable` too, not just `proven`. Clearing the proof alone still
            # left the schema saying "no media in storage", and that is only
            # checked against the 16 sampled rows: a transform that decodes an
            # image at row 5000 passed both and the column was dropped. The
            # whole-column scan cannot settle it either, since it reads through
            # `select_columns`, which a transform needing the other columns
            # breaks. So refuse, the way an unscannable stream already is -- and
            # name the columns, which is what makes that refusal actionable.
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
        """True when rows carry `input_ids` and nothing but plain text beside them,
        i.e. text tokenized up front where dataset-level masking is correct.
        Multimodal or unreadable rows return False, keeping the caller's old refusal
        (the text path swaps in a text collator and would drop the image handling).
        """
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
            # Columns look text-only, so check the values too: a `messages` column
            # can carry inline images that the strip below would throw away.
            if not provable: return False
            for row in rows:
                if not _row_is_plain_text(row, proven): return False
        return True
    pass

    def _split_is_raw_text_only(dataset):
        """True when a split carries no `input_ids` but a real string column.

        Applies to train and eval alike: proving every row of the text column is
        a string IS the evidence that the run is text-only, and it does not get
        stronger by the split's name. `_maybe_tokenize_dataset` below tokenizes
        such a split with the same text tokenizer. The column has to hold
        strings, not conversations: a list of turns needs a chat template, and
        its content can be inline images.
        """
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

    # Classified up here rather than beside the swap below, so the packing
    # refusal can run before either split is tokenized: it is a deterministic
    # configuration error, and raising it after a full preprocessing pass makes
    # a large corpus pay for the answer twice and leaves the datasets mutated.
    from transformers import DataCollatorForSeq2Seq, DataCollatorWithPadding
    import transformers as _transformers
    _PAD_DELEGATING_COLLATORS = tuple(_cls for _cls in (
        DataCollatorForSeq2Seq, DataCollatorWithPadding,
        getattr(_transformers, "DataCollatorForTokenClassification", None),
        getattr(_transformers, "DataCollatorForLanguageModeling", None),
        getattr(_transformers, "DataCollatorForMultipleChoice", None),
    ) if isinstance(_cls, type))
    # Read defensively: this now runs ahead of the early returns below, and a
    # trainer without `.args` used to reach one of them.
    packing_enabled = getattr(getattr(trainer, "args", None), "packing", False)

    def _pads_through_a_processor(collator):
        """A pad-delegating collator holding a processor, which has no `.pad`."""
        source = getattr(collator, "tokenizer", None)
        if source is None: source = getattr(collator, "processor", None)
        return (source is not None and not hasattr(source, "pad")
                and isinstance(collator, _PAD_DELEGATING_COLLATORS))

    def _is_known_bypassed_collator(collator):
        if isinstance(collator, _PAD_DELEGATING_COLLATORS): return True
        # TRL's vision collator rebuilds labels through its processor. Matched by
        # name so this does not depend on which TRL version is installed.
        return any(b.__name__ == "DataCollatorForVisionLanguageModeling"
                   for b in type(collator).__mro__)

    def _refuse_packing_that_will_not_happen(collator, raw_splits):
        """Nothing that takes this bypass gets packed.

        A raw split is tokenized row by row, so nothing concatenates the
        examples. A pretokenized one is no better off: either the rows were
        never packed, or they were and the plain DataCollatorForSeq2Seq the swap
        installs drops the `seq_lengths` the packed batch needs to rebuild
        `position_ids`, silently letting the packed examples attend to each
        other. That holds for the collators exempted just above, and for a
        packing subclass of one, because the exemption is about who pads.
        """
        if not packing_enabled: return
        # Built here, not by the caller: classifying every split costs whole
        # column scans, and with packing off the return above threw all of it
        # away. `predict`/`evaluate` reach this guard on each call.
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
        """The case with no right answer: `_is_vision_collator` matches one
        merely holding a processor, and a custom self-packing collator does
        exactly that. Replacing it discards its packing, its `position_ids` and
        any block-attention inputs; keeping it risks its `__call__` rebuilding
        `labels` over the mask. Both are silently wrong, so say so."""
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
            return trainer  # collator already masks responses; nothing to do
        is_unsloth = any(b.__name__ == "UnslothVisionDataCollator" for b in type(data_collator).__mro__)
        if not is_unsloth:
            # A text-only run on a multimodal model still carries a processor as its
            # `tokenizer`, so a plain text collator trips `_is_vision_collator`.
            # Discriminate on the data instead, over every split that gets collated:
            # the swap below is trainer-wide, so a train-only check would strip a
            # multimodal eval set of its image handling.
            _eval = getattr(trainer, "eval_dataset", None)
            _eval_splits = list(_eval.values()) if isinstance(_eval, dict) else [_eval]
            _train = getattr(trainer, "train_dataset", None)
            # The train split gets the same allowance as an eval one. Requiring
            # it to be PRE-tokenized refused the common case: TRL 0.22.2 hands
            # a plain text SFT on a multimodal checkpoint its own
            # `DataCollatorForVisionLanguageModeling` and leaves the dataset at
            # `["text"]`, tokenizing inside the collator. Nothing there is a
            # vision run, and `_split_is_raw_text_only` proves it over every
            # row, so refusing lost Gemma3_(4B), Gemma3N_(4B)-Conversational,
            # Gemma3_(27B)_A100 and Qwen_3_5_27B for a masking pass that is
            # exactly what the dataset path below does correctly.
            def _collatable(d):
                return _dataset_is_pretokenized(d) or _split_is_raw_text_only(d)
            if not (
                (_train is None or _collatable(_train))
                and all(_collatable(d) for d in _eval_splits if d is not None)
            ):
                # Cannot configure this collator, so refuse rather than silently
                # return with responses left unmasked.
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
            # Parts already on the collator's tokenizer: let the nested call read
            # them, since passing them again hits the "already set" guard.
            coll_proc = getattr(data_collator, "processor", tokenizer)
            coll_tok, _ = _response_tokenizer(coll_proc)
            # The nested call re-reads auto-detected and preset parts; given ones are passed on.
            parts = {} if hasattr(coll_tok, "_unsloth_input_part") or _auto_parts else \
                dict(instruction_part = instruction_part, response_part = response_part)
            _nested = dict(force_match = force_match, tokenizer = coll_proc, return_function = True,
                           last_response_only = last_response_only, mask_out_tokens = mask_out_tokens)
            try:
                data_collator.train_on_responses_only = train_on_responses_only(None, **_nested, **parts)
            except ValueError:
                # The collator's processor may not render text-only probes: keep the parts already resolved.
                if not _auto_parts or hasattr(coll_tok, "_unsloth_input_part"): raise
                data_collator.train_on_responses_only = train_on_responses_only(
                    None, **_nested, instruction_part = instruction_part, response_part = response_part)
            print(f"Unsloth: Enabled response-only masking on your {type(data_collator).__name__} (image handling kept intact).")
            return trainer
    pass

    # The other route to the same replacement: a pad-delegating collator holding
    # a processor is rebuilt around the text tokenizer below, which packs no more
    # than the swap above does. Refused here, before either split is mapped, and
    # after the block above so a collator that masks for itself is left alone.
    if _pads_through_a_processor(getattr(trainer, "data_collator", None)):
        _refuse_packing_that_will_not_happen(trainer.data_collator, None)

    # Older TRL collators mask at batch time; the Seq2Seq replacement only pads, so mask before filtering empty rows.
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
        # Rank 0 first on a file-backed split: the other ranks then load its cached maps.
        with rank_zero_first(dataset):
            dataset, masked = _maybe_tokenize_dataset(dataset)
            if masked:
                return _filter_fully_masked(dataset, dataset_name)
            if isinstance(dataset, IterableDataset):
                dataset = dataset.map(_train_on_responses_only, batch_size = _iterable_batch_size(dataset), batched = True)
            else:
                dataset = dataset.map(_train_on_responses_only, batched = True, num_proc = _effective_num_proc(dataset))
            return _filter_fully_masked(dataset, dataset_name)
    pass

    # Map both splits before assigning: a raise on eval must not leave train half-masked for a retry.
    _new_train = _new_eval = None
    if hasattr(trainer, "train_dataset") and trainer.train_dataset is not None:
        if not hasattr(trainer.train_dataset, "map"):
            raise TypeError("Unsloth: train_on_responses_only does not work on lists!")
        _new_train = _mask_split(trainer.train_dataset, "train_dataset")
    pass

    if hasattr(trainer, "eval_dataset") and trainer.eval_dataset is not None:
        # Eval datasets could be a dict! DatasetDict subclasses dict, so match on
        # isinstance: `type(...) is dict` sent it down the single-dataset path,
        # where column_names is a dict of splits and every per-split step no-ops.
        if isinstance(trainer.eval_dataset, dict):
            _new_eval = {}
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
    if _new_train is not None:
        trainer.train_dataset = _new_train
    if _new_eval is not None:
        if isinstance(_new_eval, dict) and isinstance(trainer.eval_dataset, dict):
            for key, value in _new_eval.items():
                trainer.eval_dataset[key] = value
        else:
            trainer.eval_dataset = _new_eval
    pass

    # Edit data collator to DataCollatorForSeq2Seq. Collators that rebuild labels
    # from a processor already returned above, so what is left here only pads.
    _collator = getattr(trainer, "data_collator", None)
    # TRL's padding-free collator preserves labels and builds position_ids.
    # Keep the instance so Unsloth's sequence-length wrapper survives too.
    _padding_free_collator = is_trl_padding_free_collator(_collator)
    # A collator holding a processor (DataCollatorForSeq2Seq/WithPadding) pads
    # through a `.pad` processors do not have, so it dies on the first batch;
    # rebuild it around the unwrapped text tokenizer. A collator holding no
    # padding object at all stays untouched (TRL's packing
    # DataCollatorForLanguageModeling takes a bare pad_token_id).
    # Holding the object is not proof it is padded through: a custom collator can
    # keep a processor for its own use and batch (and pack) everything itself, and
    # replacing that one throws its packing away. So only the classes that provably
    # delegate to `.pad` are repaired from the attribute; TRL's vision collator
    # calls its processor instead and is already covered by the bypass flag below.
    _processor_backed = _pads_through_a_processor(_collator)
    # That repair is not packing-gated like the swap: it fails either way. The
    # bypassed-collator case under packing already refused above, before
    # anything was mapped.
    if hasattr(trainer, "data_collator") and (
        _processor_backed or _bypassed_vision_collator
        or (not isinstance(_collator, DataCollatorForSeq2Seq)
            and not packing_enabled and not _padding_free_collator)
    ):
        # Keep the caller's settings when only swapping the tokenizer on a seq2seq
        # collator; for any other class this is a replacement, not a swap, and its
        # same-named attributes need not mean the same thing.
        _same_class = _processor_backed and isinstance(_collator, DataCollatorForSeq2Seq)
        # These are handed to `tokenizer.pad` with the same meaning by every
        # pad-delegating collator, not just DataCollatorWithPadding: a
        # DataCollatorForTokenClassification carrying `padding = "max_length"` is
        # a separate class, not a subclass, so an isinstance check on that one
        # class dropped its settings and silently turned the run into a
        # dynamically padded one. Ask whether the fields are there. Not only on
        # the processor repair: the plain swap of one built on a real tokenizer
        # replaces it too.
        _padding_class = not _same_class and isinstance(
            _collator, _PAD_DELEGATING_COLLATORS
        ) and any(
            hasattr(_collator, _n)
            for _n in ("padding", "max_length", "pad_to_multiple_of")
        )
        # TRL's text and vision collators do not pad through `tokenizer.pad`,
        # but their `pad_to_multiple_of` is the same rounding of the batch width
        # (what `SFTConfig.pad_to_multiple_of` sets). Only that field: their
        # other same-named ones, such as the vision collator's truncating
        # `max_length`, do not mean what DataCollatorForSeq2Seq reads.
        _trl_rounding = not _same_class and not _padding_class and any(
            _cls.__module__.startswith("trl.") and _cls.__name__ in (
                "DataCollatorForLanguageModeling",
                "DataCollatorForVisionLanguageModeling",
            )
            for _cls in type(_collator).__mro__
        )
        # `label_pad_token_id` means the same thing to DataCollatorForSeq2Seq as
        # it does to a DataCollatorForTokenClassification, so a caller who chose
        # a non-default one keeps it; dropping it padded unequal-length batches
        # with -100 instead and can break a loss that reads the pad value.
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
        # `padding = "max_length"` with no `max_length` makes `tokenizer.pad`
        # pad the inputs to `model_max_length`, but DataCollatorForSeq2Seq pads
        # the labels to the longest row, so the two widths differ. Pin the
        # tokenizer's real maximum; with no real one (the int(1e30) sentinel)
        # `tokenizer.pad` would not pad at all, so pad dynamically instead.
        if _kept.get("padding") == "max_length" and _kept.get("max_length") is None:
            _model_max = getattr(tokenizer, "model_max_length", None)
            if isinstance(_model_max, int) and 0 < _model_max < int(1e20):
                _kept["max_length"] = _model_max
            else:
                _kept["padding"] = True
        _text_collator = DataCollatorForSeq2Seq(tokenizer = tokenizer, **_kept)
        # Only when a media-capable collator was displaced. Everywhere else the
        # replacement is the whole point and there is nothing to fall back to.
        # Only when the displaced collator can actually take a media batch. The
        # `_processor_backed` repair replaces a collator whose "tokenizer" is a
        # processor with no `.pad`, and that object is broken for EVERY batch,
        # not just text: keeping it as the fallback would route a later media
        # batch straight back into the `processor.pad` AttributeError this
        # repair exists to remove. The bypass flag is the case where the
        # displaced collator is a working vision collator.
        _media_capable = _bypassed_vision_collator and not _processor_backed
        # The training text column is kept for the MEDIA path -- a raw
        # `{"text": ..., "image": ...}` row needs its prompt -- and stripped on
        # the text path with the other companions: the text collator is a
        # `DataCollatorForSeq2Seq`, which pads through `tokenizer.pad` and never
        # tokenizes, so a retained string kills the batch ("Unable to create
        # tensor ... Perhaps your features (`text` ...)"). The keep-list below
        # is what holds the column alive past `remove_unused_columns` for a
        # pretokenized split handed to a later `predict`/`evaluate`. Stripped by
        # VALUE like every other companion, so a tensorizable column that merely
        # shares the name stays.
        _text_field = getattr(getattr(trainer, "args", None),
                              "dataset_text_field", None) or "text"
        # Every media form the initial-split guard recognises, not just the two
        # sets: a later split storing `image_base64`, a `speech` waveform or an
        # ambiguous `path` matched nothing and went to the text collator.
        _dispatch_keys = (_MEDIA_COLUMNS | _MULTIMODAL_COLUMNS
                          | _BASE64_MEDIA_COLUMNS | _AMBIGUOUS_MEDIA_COLUMNS
                          | _RAW_SAMPLE_COLUMNS)
        trainer.data_collator = _MediaAwareCollator(
            # Both sets. `_MEDIA_COLUMNS` names what a user hands in, and a split
            # that has already been through the processor carries `pixel_values`
            # / `image_grid_thw` / `input_features` instead: those live only in
            # `_MULTIMODAL_COLUMNS`, so a processed `predict` batch matched
            # nothing and went to the text collator that cannot tensorize it.
            _text_collator, _collator, _dispatch_keys, _AMBIGUOUS_MEDIA_COLUMNS,
            _RAW_TEXT_COMPANION_COLUMNS | {_text_field},
        ) if _media_capable else _text_collator
        if _media_capable:
            # And the keys have to survive `remove_unused_columns`, which is on
            # by default. The trainer caches its signature columns from the
            # model's forward, so a later `evaluate`/`predict` split had its
            # media stripped BEFORE the collator ever ran and the dispatcher saw
            # text-only keys: the fallback it advertises could not fire at all.
            # Conversation keys too, though they are deliberately NOT dispatch
            # keys: `_has_media` matches them only when the value is a real
            # message list, and widening the dispatch set would drop that check.
            # Media in a raw VLM split can live only inside `messages`, so
            # without them the conversation was stripped before the dispatcher
            # ever saw it and the batch went to the text collator.
            _keep_media_columns(
                trainer,
                _dispatch_keys
                | _MediaAwareCollator._CONVERSATION_KEYS
                # The prompt that goes WITH the media: a raw `{"text": ...,
                # "image": ...}` row reached the vision collator with its text
                # already stripped, so it had nothing to tokenize.
                | _RAW_TEXT_COMPANION_COLUMNS
                | {_text_field},
            )

        # `tokenizer.pad(..., return_tensors = "pt")` stacks every key it is
        # handed, and only pads the few it knows, so any leftover column kills
        # the first batch: a raw `text`/`messages` cannot be tensorized, a
        # ragged `prompt_ids` is stacked unpadded, and a scalar `label` is taken
        # for the labels themselves. The trainer normally strips them, but not
        # when unused-column removal is off (token-type-id models above turn it
        # off). So keep only what the model is actually fed.
        import inspect as _inspect
        def _model_input_columns():
            # token_type_ids is why unused-column removal is off; the rest are
            # asked of the processor and the model so this cannot rot.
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
            # The label names too, exactly as `_keep_media_columns` does and
            # as Trainer's own signature derivation does. Supervision consumed
            # by a custom `compute_loss` is not declared by `forward`, so the
            # signature kept it while THIS list deleted it from the split.
            names.update(_configured_label_names(trainer))
            names.discard("self")
            # Same reason as the tokenizing strip above: a `forward` declaring
            # `text` must not keep a raw string column no collator can tensorize.
            names -= {getattr(getattr(trainer, "args", None),
                              "dataset_text_field", None) or "text", "text"}
            return names
        _keep_columns = _model_input_columns()
        _text_columns = {getattr(getattr(trainer, "args", None),
                                 "dataset_text_field", None) or "text", "text"}

        import numbers as _numbers
        def _is_tensorizable(value, _depth = 0):
            """Can `tokenizer.pad(..., return_tensors = 'pt')` stack this?

            It tensorizes every key it is handed, so under the opt-out a kept
            `messages`/`source`/string id fails the first batch before any
            custom `compute_loss` sees it. Numbers and nests of numbers survive,
            which is what a per-row `sample_weight` or auxiliary target is.
            """
            if _depth >= 6: return False
            # str before Sequence: it is one, of one-character strings, forever.
            if isinstance(value, (str, bytes, bytearray, dict)) or value is None:
                return False
            # Tensors and arrays answer at once, by their own dtype: iterating a
            # long one element-wise to reach the same answer is pure cost, and
            # `numbers` misses `np.int64`, which is not an `int` subclass.
            kind = getattr(getattr(value, "dtype", None), "kind", None)
            if kind is not None: return kind in "biufc"
            if isinstance(value, torch.Tensor): return True
            if isinstance(value, _numbers.Number): return True
            try: items = list(value)
            except Exception: return False
            return all(_is_tensorizable(v, _depth + 1) for v in items)

        def _untensorizable_columns(dataset):
            """Named from a sampled row, so a column is judged by what it holds.

            Nothing the model is fed is ever named here, however odd it looks:
            those columns are the collator's job, not a guess from one row.
            """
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
                # The opt-out keeps the caller's own columns, but only the ones
                # `tokenizer.pad(..., return_tensors = "pt")` can actually
                # stack. It tensorizes every key it is handed, so a surviving
                # `text`/`messages`/`source` dies on the first batch, before the
                # custom `compute_loss` the opt-out exists for ever runs. A
                # numeric `sample_weight` or auxiliary target still comes through.
                if _keep_every_column:
                    unusable = _text_columns | _untensorizable_columns(dataset)
                    if _replacing_trl_masks:
                        # tokenizer.pad cannot stack ragged masks.
                        unusable = unusable | {"assistant_masks", "completion_mask"}
                    # `label` is a reserved collator alias, not an extra column:
                    # DataCollatorForSeq2Seq reads `"label" if "label" in
                    # features[0] else "labels"`, so a numeric `label` beside the
                    # response-only `labels` we just built wins, and the masks are
                    # thrown away. Only when both are present: a set carrying
                    # `label` alone is supervising with it.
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

    # Check if all labels randomnly got masked to nothing - maybe wrong chat template?
    # Eval-only trainers have no train split, and this check calls len() on it.
    from .training_utils import fix_zero_training_loss
    if getattr(trainer, "train_dataset", None) is not None:
        fix_zero_training_loss(None, tokenizer, trainer.train_dataset)
    return trainer
pass


def _normalize_role_alias(role):
    """Module level, not a closure: `_standardize_dataset` is sent through
    `dataset.map(num_proc = ...)` and has to pickle."""
    # All Unsloth Zoo code licensed under LGPLv3
    return role.strip().lower()
pass


# Only ever used to break a tie no value can break, so unconventional names are unaffected.
_ROLE_KEY_NAMES = ("role", "from")
_CONTENT_KEY_NAMES = ("content", "value", "text")
# Reasoning text that chat templates read next to the content of an assistant turn.
_REASONING_KEY_NAMES = ("reasoning_content", "reasoning", "thinking")
# Dataset columns that hold a row's system prompt beside its turns, first present wins (Studio reads the same three).
_SYSTEM_COLUMN_NAMES = ("system", "system_prompt", "system_instruction")


# ShareGPT's tool roles beside human / gpt. Not `tool`: there the call before it is plain text, and templates that look
# for the call (Gemma 4) leave out its result.
_TOOL_ROLE_NAMES = ("function_call", "observation")
# What OpenAI turns carry beside role and content.
_TOOL_KEY_NAMES = ("tool_calls", "tool_call_id", "name")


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


def _turns_of(dataset):
    return (turn for row in dataset.select_columns(["conversations"]) for turn in row["conversations"])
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
    """Standardize ShareGPT and similar formats to user/assistant HF format.

    The alias lists map source role names onto "system"/"user"/"assistant".
    Text conversations keep reasoning_content / reasoning / thinking strings for the chat template.
    function_call turns become assistant tool_calls and observation turns tool results, unless the alias lists name
    them. OpenAI turns keep their tool_calls.
    A system, system_prompt or system_instruction column beside the turns becomes the system turn of each
    conversation that has none. include_system_column = False leaves it out. The column itself is kept.
    """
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

    # Reasoning is null on user turns and may start after the sample: the declared type decides, not the ten rows.
    reasoning_keys = ()
    turn_features  = None
    names = set(str(key).strip().lower() for key in uniques)
    if not names.isdisjoint(_ROLE_KEY_NAMES) and not names.isdisjoint(_CONTENT_KEY_NAMES):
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
            has_calls = any(isinstance(message.get("tool_calls"), list) for message in _turns_of(dataset))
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

    keys = list(uniques.keys())
    all_aliases = set(
        _normalize_role_alias(alias)
        for alias in (aliases_for_system + aliases_for_user + aliases_for_assistant)
    )
    # A caller who gives one of these roles another meaning decides for all of them.
    tool_roles = ("tool",) if tool_keys else _TOOL_ROLE_NAMES
    if not all_aliases.isdisjoint(tool_roles): tool_roles = ()
    all_aliases.update(tool_roles)

    # Cardinality ties on small datasets pick content; the alias check then rejects user text.
    alias_keys = [
        key for key in keys
        if set(_normalize_role_alias(value) for value in uniques[key]) <= all_aliases
    ]

    # Alias-only in both columns swaps roles silently; key names are the only tiebreak left.
    named_role_keys = [key for key in keys if str(key).strip().lower() in _ROLE_KEY_NAMES]

    if len(alias_keys) == 1:
        role_key    = alias_keys[0]
        content_key = keys[1] if keys[0] == role_key else keys[0]
    elif len(alias_keys) == 2 and len(named_role_keys) == 1:
        role_key    = named_role_keys[0]
        content_key = keys[1] if keys[0] == role_key else keys[0]
    else:
        length_first  = len(set(uniques[keys[0]]))
        length_second = len(set(uniques[keys[1]]))

        if length_first < length_second:
            role_key    = keys[0]
            content_key = keys[1]
        else:
            role_key    = keys[1]
            content_key = keys[0]
        pass
    pass

    roles = set(_normalize_role_alias(value) for value in uniques[role_key])
    leftover_aliases = (all_aliases | roles) - all_aliases
    if len(leftover_aliases) != 0:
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

    # Later rows of a plain dataset cannot add columns to the turns, so look before the first batch fixes them.
    has_tool_turns = bool(tool_keys) or not roles.isdisjoint(tool_roles)
    if not has_tool_turns and tool_roles and "tools" in column_names and not isinstance(dataset, IterableDataset):
        has_tool_turns = any(
            type(message[role_key]) is str and _normalize_role_alias(message[role_key]) in tool_roles
            for message in _turns_of(dataset)
        )

    # Normalise only on a miss; memo capped at _ALIAS_MEMO_LIMIT so a dataset cannot grow it.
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
                    # Rows past the ten-row sample get the same errors as the sampled rows.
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
        # A separate pass, so data without reasoning pays nothing per turn.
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
                # `to_sharegpt(merged_prompt = "{system}...", remove_unused_columns = False)` already put it here.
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
        # One num_proc policy, in dataset_num_proc: datasets uses multiprocess, and falling back to
        # num_proc=1 under memory pressure is a Pool(1) on datasets >= 4.1, which this exists to
        # avoid.
        from .dataset_num_proc import environment_override, get_dataset_num_proc
        # Per-row work is tiny, so a pool mostly pickles shards: in-memory defaults stay in process (as Studio's copy does).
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
            # Else the first batch fixes the type, and one without reasoning or calls drops them from all later batches.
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

def _chat_template_batches_like_rows(processing_class):
    # Processors and other backends (mistral-common) may not batch like one call per row.
    try:
        from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast
    except Exception:
        return False
    return isinstance(processing_class, (PreTrainedTokenizer, PreTrainedTokenizerFast))
pass


def _is_conversation(messages):
    # apply_chat_template reads a list whose first item is a list as a batch.
    return isinstance(messages, list) and len(messages) != 0 and all(isinstance(m, dict) for m in messages)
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
    """Drop rows with no token where all `mask_columns` are set; a map-style Dataset that loses no rows is returned as-is, since a no-op filter's indices mapping makes later maps gather row by row."""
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


# Prompt ids that must continue pc_ids after a skipped span; a shorter unmatched tail counts as a merge.
_PROMPT_COMPLETION_ANCHOR = 4


def _match_len(a, i, b, j, step = 64):
    # len of the common run a[i:], b[j:]; chunked slice compares instead of a per-id Python loop.
    n, k = min(len(a) - i, len(b) - j), 0
    while k + step <= n and a[i + k : i + k + step] == b[j + k : j + k + step]: k += step
    while k < n and a[i + k] == b[j + k]: k += 1
    return k
pass


def _z_function(s):
    # z[k] = length of the longest common prefix of s and s[k:] (z[0] = len(s)).
    n = len(s)
    z, l, r = [0] * n, 0, 0
    if n: z[0] = n
    for k in range(1, n):
        if k < r: z[k] = min(r - k, z[k - l])
        while k + z[k] < n and s[z[k]] == s[k + z[k]]: z[k] += 1
        if k + z[k] > r: l, r = k, k + z[k]
    return z
pass


def _after_tool_results(row, start, stop, tail, joins, merged):
    while start < stop:
        pos = _find_run(row, tail[:-1], start, stop - len(tail) + 1)
        if pos < 0:
            break
        join = next((j for j in joins if j and pos + len(j) <= stop and row[pos:pos+len(j)] == j), None)
        if join:
            start = pos + len(join)
        elif row[pos:pos+len(tail)] == tail:
            return pos + len(tail)
        elif len(merged) == len(tail) and row[pos:pos+len(merged)] == merged:
            return pos + len(merged) - 1
        else:
            start = pos + 1
    return -1


def _find_run(seq, run, start, stop):
    # First s in [start, stop) with seq[s : s + len(run)] == run, else -1.
    if not run or start >= stop:
        return -1
    first, width = run[0], len(run)
    while True:
        try:
            start = seq.index(first, start, stop)
        except ValueError:
            return -1
        if seq[start : start + width] == run:
            return start
        start += 1
pass


def _prompt_completion_boundary(prompt_ids, pc_ids, anchor = _PROMPT_COMPLETION_ANCHOR, realign = True):
    # "Answer: " + "two" tokenizes "Answer:", " two": start where they diverge (huggingface/trl#7463).
    # GPT-OSS drops tool-calling turns' analysis once a final answer follows: skip each deleted prompt span.
    # realign=False (plain strings, no template): keep the first divergence, as TRL does.
    p = prompt_ids if type(prompt_ids) is list else list(prompt_ids)
    q = pc_ids if type(pc_ids) is list else list(pc_ids)
    n = min(len(p), len(q))
    if q[:n] == p[:n]: return n
    i = j = _match_len(p, 0, q, 0)
    deleted = False
    while realign and i < len(p) and j < len(q):
        d = _find_run(p, q[j : j + anchor], i + 1, len(p) - anchor + 1) if len(q) - j >= anchor else -1
        if d < 0:
            break
        e = _match_len(p, d, q, j)
        i, j, deleted = d + e, j + e, True
    kind = "deleted" if deleted else "diverge"
    if deleted and i == len(p):
        # A merged id before a header can match a later turn's end: move there only if it agrees with more of the prompt's tail.
        ends, r = [], _find_run(q, p[-anchor:], j, len(q) - anchor + 1)
        while r >= 0:
            ends.append(r + anchor)
            r = _find_run(q, p[-anchor:], r + 1, len(q) - anchor + 1)
        if ends:
            p_rev, q_rev = p[::-1], q[::-1]
            if len(ends) <= 16:
                agree = lambda t: _match_len(p_rev, 0, q_rev, len(q) - t)
            else:
                z = _z_function(p_rev + [object()] + q_rev)
                agree = lambda t: z[len(p) + len(q) - t + 1]
            best = max(ends, key = agree)
            if agree(best) > agree(j): j = best
    # Short tail = merged token or prompt-only closers (Gemma 4 "<turn|>\n"); long = rewrite (Mistral v0.3 system):
    # start after the pc_ids match agreeing with most of the prompt's tail, not an earlier turn or an echo.
    tails = []
    if realign and len(p) - i >= anchor:
        r = _find_run(q, p[-anchor:], j, len(q) - anchor + 1)
        while r >= 0:
            tails.append(r)
            r = _find_run(q, p[-anchor:], r + 1, len(q) - anchor + 1)
    if tails:
        p_rev, q_rev = p[::-1], q[::-1]
        # Ids of the prompt's tail that pc_ids repeats just before tails[r] + anchor.
        if len(tails) <= 16:
            tail_match = lambda r: _match_len(p_rev, anchor, q_rev, len(q) - r)
        else:
            # Repetitive prompts give O(n) candidates: score all in one linear Z pass, not O(n) each.
            z = _z_function(p_rev + [object()] + q_rev)[len(p) + 1 :]
            tail_match = lambda r: z[len(q) - r - anchor]
        # A tail match past the prompt's remaining length must beat the best inside one by over anchor ids (echoing answers stay trained).
        best = max(tails, key = tail_match)
        inside = [r for r in tails if r + anchor <= j + len(p) - i]
        if inside and best not in inside:
            near = max(inside, key = tail_match)
            if best < near + anchor or tail_match(best) <= tail_match(near) + anchor: best = near
        kind, j = "unaligned", best + anchor
    if kind not in _PROMPT_COMPLETION_BOUNDARY_WARNED:
        _PROMPT_COMPLETION_BOUNDARY_WARNED.add(kind)
        if kind == "deleted":
            print(
                "Unsloth: Warning: the chat template renders earlier turns of the prompt differently once the "
                "completion is appended (for example GPT-OSS drops the analysis text of tool-calling turns when "
                "a final answer follows). The deleted text is skipped and the completion is trained from the end "
                "of the prompt's remaining tokens, so the prompt, tool calls and tool results stay masked."
            )
        elif kind == "unaligned":
            print(
                "Unsloth: Warning: the chat template renders earlier turns into different tokens once the completion "
                "is appended; the completion is trained from where the prompt's last tokens end. Check these labels."
            )
        else:
            print(
                "Unsloth: Warning: the tokenized prompt is not a prefix of the tokenized prompt + completion, "
                "usually because the prompt ends in a space or newline that merges with the completion's first "
                "token, or because the chat template renders the prompt alone differently. The completion is "
                "trained from where they diverge, as in TRL. To avoid it, end the prompt on a token boundary "
                "and start the completion with the whitespace instead (\"Answer:\" + \" two\")."
            )
    return j
pass
_PROMPT_COMPLETION_BOUNDARY_WARNED = set()


def _check_batch_lengths(batch_rows, *columns):
    for column in columns:
        if len(column) != len(batch_rows):
            raise ValueError("Unsloth: batched chat template returned a different number of rows")
pass


def _batched_rows(tokenize_row, tokenize_rows):
    # Any error in the batched pass reruns the batch row by row, so the raised error is main's.
    def tokenize_batch(batch):
        columns = list(batch.keys())
        n = len(batch[columns[0]]) if columns else 0
        rows = [{column: batch[column][i] for column in columns} for i in range(n)]
        try:
            results = tokenize_rows(rows)
        except Exception:
            results = [tokenize_row(row) for row in rows]
        if not results:
            return {}
        return {key: [result[key] for result in results] for key in results[0]}
    return tokenize_batch
pass


def _row_tools(example):
    tools = example.get("tools")
    return _json.loads(tools) if isinstance(tools, str) else tools


# Faster SFTTrainer prepare_dataset
_MAP_TO_DISK_DIR = None
# Windows cannot delete memory-mapped files still alive at atexit; the next run sweeps them.
_SWEEP_STALE_MAP_DIRS = __import__("os").name == "nt"


def _sweep_stale_map_dirs(parent):
    """Remove `unsloth_dataset_<pid>_*` dirs in `parent` whose process has exited."""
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
    """Lend a tokenizing map() without worker processes (`num_proc` None) the tokenizer's own threads, if unsloth_zoo
    turned them off at import."""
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
    # Unset, not "true": only then do the tokenizers turn themselves off in a process another thread forks meanwhile.
    del os.environ["TOKENIZERS_PARALLELISM"]
    try:
        yield
    finally:
        os.environ["TOKENIZERS_PARALLELISM"] = "False"


def _map_to_disk_kwargs(dataset):
    """`cache_file_name` for tokenizing an in-memory `Dataset` (from_dict / from_list / pandas).

    With no cache file to sit next to, `datasets` builds the mapped table in anonymous RAM and
    keeps it there for the whole run (about 5 bytes per token, more with labels). A file in a
    per-process temp dir makes it memory-mapped instead. The name is unique, so nothing is ever
    reused across runs; the dir is removed at exit. UNSLOTH_DATASET_MAP_TO_DISK=0 turns it off,
    =1 applies it whatever the size; the default (auto) only above
    UNSLOTH_DATASET_MAP_TO_DISK_MIN_MB (128) of source data and with 4x that free on disk.
    """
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
        # Packing fills within batches; whole 8-batch units let 1, 2, 4 or 8 workers split shared on the same batch edges.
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
    # batch_size sets the boundaries packing fills within; num_proc never changes the rows (same_rows_when_packed).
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
    # Newer TRL restores the input's format on the pack, which the key does not cover; never cache formatted input.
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
    """Publish by atomic rename, so readers never see a partial entry; a racing loser loads the winner's copy."""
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
    """No second BOS on a row already starting with one, decided per row: a dataset-wide flag left two BOS, or none, on mixed rows."""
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
    from unsloth_zoo.dataset_utils import _starts_with_bos, _tokenize_one_bos, _drop_rows_without_target
    from unsloth_zoo.plain_text_bos import _warn_plain_text_without_bos
    tokenizer, _ = _response_tokenizer(processing_class)
    is_vlm = tokenizer is not processing_class

    # Detect whether the model's module needs token_type_ids when training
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
        # Fallback: model not yet available, check processor class MRO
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

    # Get max length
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

    # remove_columns gets the row's key order: a list of the set follows PYTHONHASHSEED and misses the datasets cache.
    source_column_names = list(next(iter(dataset)).keys())
    column_names = set(source_column_names)
    used_column_names = ["input_ids"]
    if "attention_mask" in column_names:
        used_column_names.append("attention_mask")
    if _needs_token_type_ids:
        used_column_names.append("token_type_ids")

    # Skip tokenization if already tokenized; just set the data collator
    from transformers import DataCollatorForSeq2Seq, DataCollatorForLanguageModeling
    if "labels" in column_names:
        # Most likely forgot data collator!
        if is_vlm and not hasattr(tokenizer, "pad"):
            raise RuntimeError(f"Unsloth: {processing_class.__class__} does not have .pad!")
        self.data_collator = DataCollatorForSeq2Seq(tokenizer)
        used_column_names.append("labels")
        do_tokenize = False
    elif "input_ids" in column_names:
        if is_vlm and not hasattr(tokenizer, "pad"):
            raise RuntimeError(f"Unsloth: {processing_class.__class__} does not have .pad!")
        mask_columns = [x for x in ("completion_mask", "assistant_masks") if x in column_names]
        if mask_columns:
            used_column_names += mask_columns
        else:
            self.data_collator = DataCollatorForLanguageModeling(tokenizer, mlm = False)
        do_tokenize = False
    elif "prompt" in column_names and "completion" in column_names:
        # Prompt/completion dataset (used with completion_only_loss).
        # TRL's __init__ already set self.data_collator for completion_only_loss
        # before calling us -- we must NOT overwrite it here.
        do_prompt_completion = True
        used_column_names.append("completion_mask")
    elif (dataset_text_field not in column_names or getattr(args, "assistant_only_loss", False)) and \
        formatting_func is None and "messages" in column_names and \
        isinstance(_first_messages := next(iter(dataset))["messages"], list) and \
        len(_first_messages) != 0 and isinstance(_first_messages[0], dict) and \
        "role" in _first_messages[0]:
        # Text columns carry no assistant masks, so assistant_only_loss prefers "messages" even if text exists.
        do_messages = True
    elif dataset_text_field not in column_names:
        do_formatting_func = True
        if formatting_func is None:
            raise RuntimeError("Unsloth: You must specify a `formatting_func`")
    pass
    if do_tokenize and not do_messages and not do_prompt_completion and getattr(args, "assistant_only_loss", False):
        raise ValueError(
            "Unsloth: assistant_only_loss needs a conversational `messages` dataset and no formatting_func. "
            "Or use `train_on_responses_only` on your formatted text."
        )

    if do_tokenize:
        if do_formatting_func:
            test_text = formatting_func(next(iter(dataset)))
            if not isinstance(test_text, list):
                raise ValueError(
                    "Unsloth: The `formatting_func` should return a list of processed strings."
                )
            test_text = test_text[0]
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
            _is_conv = _sft_is_conversational(_first_ex)
            if not _is_conv:
                if getattr(args, "assistant_only_loss", False):
                    raise ValueError(
                        "Unsloth: assistant_only_loss needs conversational prompt/completion messages, not plain strings."
                    )
                test_text = _first_ex["prompt"]
            else:
                test_text = None  # chat template handles BOS
        elif do_messages:
            test_text = None  # chat template handles BOS
        else:
            # No [0] on a str: that is the first CHARACTER, so startswith(bos_token)
            # below could never match. Only unwrap when the field really is a list.
            test_text = next(iter(dataset))[dataset_text_field]
            if isinstance(test_text, (list, tuple)):
                test_text = test_text[0] if len(test_text) != 0 else None

        chat_template = getattr(processing_class, 'chat_template', '')
        if chat_template == '' and is_vlm:
            chat_template = getattr(tokenizer, 'chat_template', '')
        if chat_template is None:
            chat_template = ''

        # Literal BOS in the template: add none. Else _tokenize_one_bos drops duplicates per row.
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

        # Plain text gets an EOS (as TRL does), so the model learns where a document ends and packed documents stay
        # apart. Rows already ending in EOS or any special token (chat-formatted text, notebooks adding EOS_TOKEN)
        # are left alone.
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

        def _with_eos(text):
            if not _text_eos or not isinstance(text, str) or text.rstrip().endswith(_text_ends):
                return text
            if _auto_eos and not _starts_with_bos(text, bos_token):
                return text
            return text + _text_eos

        # The tokenizer's own truncation keeps the start, so keep_end slices the end here, as the other row layouts do.
        text_keep_end = do_truncation and isinstance(max_seq_length, int) and max_seq_length > 0 and \
            getattr(args, "truncation_mode", "keep_start") == "keep_end" and \
            not locals().get("_unsloth_wrapped_packing", False)
        text_cut = slice(-max_seq_length, None) if text_keep_end else None

        def _tokenize(example):
            texts = example[dataset_text_field] if not do_formatting_func else formatting_func(example)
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

        # Worker count via the shared policy; spelled exactly as the edit unsloth applies here, so unsloth sees it as done.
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
        # Tokenize an in-memory dataset into a temp file, not anonymous RAM; only these maps, not packing.
        from unsloth_zoo.dataset_utils import _map_to_disk_kwargs, _tokenizer_threads
        _tokenize_map_kwargs = {**map_kwargs, **_map_to_disk_kwargs(dataset)}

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
                _chat_template_batches_like_rows, _is_conversation, _batched_rows, _check_batch_lengths,
                _prompt_completion_boundary,
            )
            _batch_map = _batched_columns(dataset)
            _batch_chat_template = not is_vlm and _chat_template_batches_like_rows(processing_class)
            _shared_template_kwargs = {}
            if training_chat_template is not None:
                _shared_template_kwargs["chat_template"] = training_chat_template

            def _clean_messages(messages):
                # Arrow fills missing keys with None, which `is defined` template checks then index.
                messages = [
                    {k: v for k, v in message.items() if v is not None}
                    if isinstance(message, dict) else message
                    for message in messages
                ]
                if is_vlm:
                    # Processor templates index content parts, as TRL's prepare_multimodal_messages builds them.
                    messages = [
                        {**message, "content": [{"type": "text", "text": message["content"]}]}
                        if isinstance(message, dict) and isinstance(message.get("content"), str) else message
                        for message in messages
                    ]
                return messages

        if do_prompt_completion:
            _eos_token = getattr(tokenizer, 'eos_token', None)

            def _pc_completion(example):
                _completion = example["completion"]
                if _eos_token and not _completion.endswith(_eos_token):
                    _completion = _completion + _eos_token
                return _completion

            # max_length None is no limit; truncation_mode picks the kept side, as TRL and messages rows below do.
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
                    template_kwargs = dict(example.get("chat_template_kwargs") or {})
                    if training_chat_template is not None:
                        template_kwargs["chat_template"] = training_chat_template
                    # Match TRL. Llama renders tool instructions even for an empty list.
                    tools = _row_tools(example) or None
                    prompt = _clean_messages(example["prompt"])
                    completion = _clean_messages(example["completion"])
                    prompt_ids = processing_class.apply_chat_template(
                        prompt, tokenize=True,
                        add_generation_prompt=True, return_dict=False,
                        tools=tools,
                        **template_kwargs,
                    )
                    if prompt_ids and isinstance(prompt_ids[0], list):
                        prompt_ids = prompt_ids[0]
                    pc_processed = processing_class.apply_chat_template(
                        prompt + completion,
                        return_dict=True, tokenize=True,
                        return_assistant_tokens_mask=assistant_only_loss and not marker_masks,
                        tools=tools,
                        **template_kwargs,
                    )
                    if isinstance(pc_processed.get("input_ids", [None])[0], list):
                        pc_processed = {k: v[0] for k, v in pc_processed.items()}
                    pc_ids = pc_processed["input_ids"]
                    if assistant_only_loss and not marker_masks:
                        pc_masks = pc_processed["assistant_masks"]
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
                # Rows with per-row tools / template kwargs go row by row.
                batch_rows, batch_prompts, batch_pcs = [], [], []
                if _is_conv:
                    if _batch_chat_template:
                        for i, row in enumerate(rows):
                            if row.get("tools") is None and not row.get("chat_template_kwargs"):
                                prompt = _clean_messages(row["prompt"])
                                pc = prompt + _clean_messages(row["completion"])
                                if _is_conversation(prompt) and _is_conversation(pc):
                                    batch_rows.append(i)
                                    batch_prompts.append(prompt)
                                    batch_pcs.append(pc)
                else:
                    batch_rows = list(range(len(rows)))
                results = [None] * len(rows)
                if batch_rows:
                    if _is_conv:
                        prompt_ids = processing_class.apply_chat_template(
                            batch_prompts, tokenize=True,
                            add_generation_prompt=True, return_dict=False, tools=None,
                            **_shared_template_kwargs,
                        )
                        pc_processed = processing_class.apply_chat_template(
                            batch_pcs,
                            return_dict=True, tokenize=True,
                            return_assistant_tokens_mask=assistant_only_loss and not marker_masks, tools=None,
                            **_shared_template_kwargs,
                        )
                        pc_ids = pc_processed["input_ids"]
                        pc_masks = pc_processed["assistant_masks"] if assistant_only_loss and not marker_masks \
                            else [None] * len(batch_rows)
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
                with _tokenizer_threads(map_kwargs.get("num_proc")):
                    dataset = dataset.map(
                        _batched_rows(_tokenize_pc, _tokenize_pc_rows) if _batch_map else _tokenize_pc,
                        batched=_batch_map,
                        remove_columns=source_column_names, **_tokenize_map_kwargs,
                    )
            # Drop rows truncation left without a target, as TRL does.
            # Prompt-history assistant turns are no target while completion_mask applies.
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
                if truncate_messages:
                    result = {k: v[message_cut] for k, v in result.items()}
                if _needs_token_type_ids:
                    result["token_type_ids"] = [0] * len(result["input_ids"])
                return result

            def _tokenize_messages(example):
                template_kwargs = dict(example.get("chat_template_kwargs") or {})
                if training_chat_template is not None:
                    template_kwargs["chat_template"] = training_chat_template
                messages = _clean_messages(example["messages"])
                # Keep this in both map functions so datasets invalidates old tokenized rows.
                tools = _row_tools(example) or None
                processed = processing_class.apply_chat_template(
                    messages, tools = tools,
                    tokenize = True, return_dict = True,
                    return_assistant_tokens_mask = assistant_only_loss and not marker_masks,
                    **template_kwargs,
                )
                input_ids = processed["input_ids"]
                if input_ids and isinstance(input_ids[0], list):
                    input_ids = input_ids[0]
                masks = labels = None
                if assistant_only_loss:
                    if marker_masks:
                        labels = response_labels({"input_ids": [list(input_ids)]})["labels"][0]
                    else:
                        masks = processed["assistant_masks"]
                        if masks and isinstance(masks[0], list):
                            masks = masks[0]
                return _messages_result(input_ids, masks, labels)

            def _tokenize_messages_rows(rows):
                batch_rows, batch_messages = [], []
                if _batch_chat_template:
                    for i, row in enumerate(rows):
                        if row.get("tools") is None and not row.get("chat_template_kwargs"):
                            messages = _clean_messages(row["messages"])
                            if _is_conversation(messages):
                                batch_rows.append(i)
                                batch_messages.append(messages)
                results = [None] * len(rows)
                if batch_rows:
                    processed = processing_class.apply_chat_template(
                        batch_messages, tools = None,
                        tokenize = True, return_dict = True,
                        return_assistant_tokens_mask = assistant_only_loss and not marker_masks,
                        **_shared_template_kwargs,
                    )
                    input_ids = [list(x) for x in processed["input_ids"]]
                    masks = processed["assistant_masks"] if assistant_only_loss and not marker_masks \
                        else [None] * len(batch_rows)
                    _check_batch_lengths(batch_rows, input_ids, masks)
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
                with _tokenizer_threads(map_kwargs.get("num_proc")):
                    dataset = dataset.map(
                        _batched_rows(_tokenize_messages, _tokenize_messages_rows) if _batch_map else _tokenize_messages,
                        batched=_batch_map,
                        remove_columns=source_column_names, **_tokenize_map_kwargs,
                    )
            if assistant_only_loss:
                # Truncation can drop every assistant token; such a row has no target.
                dataset = _drop_rows_without_target(dataset, ["assistant_masks"])
        else:
            if use_desc: _tokenize_map_kwargs["desc"] = f'Unsloth: Tokenizing ["{dataset_text_field}"]'
            import warnings as _w
            with _w.catch_warnings():
                _w.filterwarnings("ignore", message=".*couldn't be hashed properly.*")
                with _tokenizer_threads(map_kwargs.get("num_proc")):
                    dataset = dataset.map(_tokenize, batched = True, remove_columns = source_column_names, **_tokenize_map_kwargs)

        # VLMs need .pad; switch the data collator
        # transformers' collator rebuilds labels from input_ids, dropping assistant masks: keep TRL's for messages.
        if is_vlm and not hasattr(processing_class, "pad") and not do_prompt_completion and not do_messages:
            data_collator = DataCollatorForLanguageModeling(tokenizer, mlm = False)
            self.data_collator = data_collator
        pass
    pass

    # Imported here: this function's source is copied into the compiled trainer module.
    from unsloth_zoo.dataset_utils import trl_collator_applies_masks, trl_collator_ignores_labels
    column_names = set(next(iter(dataset), {}).keys())
    if "labels" not in column_names and not trl_collator_applies_masks():
        completion_only_loss = getattr(self, "completion_only_loss", None)
        if completion_only_loss is None:
            completion_only_loss = getattr(args, "completion_only_loss", None)
        if completion_only_loss is None:
            completion_only_loss = do_prompt_completion
        mask_columns = [x for x in ("completion_mask", "assistant_masks") if x in column_names]
        if not completion_only_loss and "completion_mask" in mask_columns:
            mask_columns.remove("completion_mask")
        if mask_columns:
            def _labels_row(input_ids, masks):
                # Unrolled for one or two masks: `all(m)` built a list per token. Same truthiness as all().
                if len(masks) == 1:
                    return [t if m else -100 for t, m in zip(input_ids, masks[0])]
                if len(masks) == 2:
                    return [t if a and b else -100 for t, a, b in zip(input_ids, masks[0], masks[1])]
                return [t if all(m) else -100 for t, *m in zip(input_ids, *masks)]
            def _build_labels(example):
                return {"labels": _labels_row(example["input_ids"], [example[x] for x in mask_columns])}
            def _build_labels_batched(batch):
                return {"labels": [
                    _labels_row(input_ids, masks)
                    for input_ids, *masks in zip(batch["input_ids"], *(batch[x] for x in mask_columns))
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
                # TRL 0.18 stores its collator only in super().__init__; read __init__'s (dict eval comprehensions add a frame).
                import sys as _sys
                frame = _sys._getframe(1)
                while frame is not None and not (frame.f_locals.get("self") is self and "data_collator" in frame.f_locals):
                    frame = frame.f_back
                if frame is not None:
                    collator = frame.f_locals.get("data_collator")
                del frame
            keep_masks = keep_masks and trl_collator_ignores_labels(collator)
            dataset = dataset.map(
                _build_labels_batched if label_kwargs.get("batched") else _build_labels,
                remove_columns = [] if keep_masks else mask_columns, **label_kwargs,
            )
            if not keep_masks:
                used_column_names = [x for x in used_column_names if x not in mask_columns]
            used_column_names = used_column_names + ["labels"]
    pass
    if packing:
        # Use TRL's pack_dataset if available
        try:
            # A presence probe, not a use: TRL exports pack_dataset only on some
            # versions, and the bare name is what the except below is for.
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
    """Make datasets AudioDecoder dict-compatible for backwards compat.

    The datasets library with torchcodec backend returns AudioDecoder objects
    that support __getitem__ but not __contains__, breaking code like
    '"array" in audio'. This adds dict-like protocol methods.
    """
    try:
        from datasets.features._torchcodec import AudioDecoder
        if hasattr(AudioDecoder, '__contains__'):
            return  # Already patched or newer version

        AudioDecoder.__contains__ = lambda self, key: key in ("array", "sampling_rate")
        AudioDecoder.__iter__ = lambda self: iter(("array", "sampling_rate"))
        AudioDecoder.keys = lambda self: ("array", "sampling_rate")
        AudioDecoder.get = lambda self, key, default=None: (
            self[key] if key in ("array", "sampling_rate") else default
        )
    except (ImportError, AttributeError, RuntimeError):
        pass  # torchcodec not available or different datasets version


# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
