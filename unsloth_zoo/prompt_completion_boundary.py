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

"""Where a completion starts in prompt + completion ids. Imports no torch, so MLX can use it too."""

# Prompt ids that must continue pc_ids after a skipped span.
_PROMPT_COMPLETION_ANCHOR = 4


def _match_len(a, i, b, j, step = 64):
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


def _find_run(seq, run, start, stop):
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
        # A merged id before a header can match a later turn's end: move only if more of the prompt's tail agrees.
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
    # Start after the pc_ids match agreeing with most of the prompt's tail, not an earlier turn or an echo.
    tails = []
    if realign and len(p) - i >= anchor:
        r = _find_run(q, p[-anchor:], j, len(q) - anchor + 1)
        while r >= 0:
            tails.append(r)
            r = _find_run(q, p[-anchor:], r + 1, len(q) - anchor + 1)
    if tails:
        p_rev, q_rev = p[::-1], q[::-1]
        if len(tails) <= 16:
            tail_match = lambda r: _match_len(p_rev, anchor, q_rev, len(q) - r)
        else:
            z = _z_function(p_rev + [object()] + q_rev)[len(p) + 1 :]
            tail_match = lambda r: z[len(q) - r - anchor]
        # A match past the prompt's remaining length must win by over anchor ids, so echoing answers stay trained.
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
