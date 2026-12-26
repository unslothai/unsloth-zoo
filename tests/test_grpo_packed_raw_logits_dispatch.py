# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SRC = (ROOT / "unsloth_zoo" / "rl_replacements.py").read_text(encoding = "utf-8")
# Share one parse: nodes from separate parses never compare equal.
TREE = ast.parse(SRC)



def _mismatched_call(fn, torch):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hidden, vocab = 32, 128
    logits  = torch.randn(2, 8, vocab, device = dev, dtype = torch.float32)
    lm_head = torch.nn.Parameter(
        torch.randn(vocab, hidden, device = dev, dtype = torch.float32)
    )
    index   = torch.randint(0, vocab, (2, 8), device = dev)
    return lambda: fn(logits, lm_head, index, chunks = 4)


def test_the_width_mismatch_names_both_operands():
    """The matmul must raise: torch._check names no operand and Dynamo rejects a message."""
    torch = pytest.importorskip("torch")
    from unsloth_zoo.rl_replacements import (
        chunked_hidden_states_selective_log_softmax as fn,
    )
    with pytest.raises(RuntimeError) as excinfo:
        _mismatched_call(fn, torch)()
    message = str(excinfo.value)
    assert "Expected cond to be True" not in message, message
    assert "32" in message and "128" in message, message



def _packed_block():
    for node in ast.walk(TREE):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and \
                func.id == "chunked_hidden_states_selective_log_softmax":
            args = [a for a in node.args if isinstance(a, ast.Name)]
            if any(a.id == "_pack_tid" or a.id.startswith("_pack") for a in args):
                return node
    return None


def _enclosing_width_test(call_node):
    for node in ast.walk(TREE):
        if not isinstance(node, ast.If):
            continue
        if call_node not in list(ast.walk(node)):
            continue
        test = ast.dump(node.test)
        if "lm_head" in test and "shape" in test and "Compare" in test:
            return node
    return None


def test_the_packed_call_site_dispatches_on_width():
    call = _packed_block()
    assert call is not None, "packed call to the hidden-states helper not found"
    guard = _enclosing_width_test(call)
    assert guard is not None, (
        "the packed path calls chunked_hidden_states_selective_log_softmax "
        "without first comparing the tensor width against lm_head, so an "
        "unpatched forward returning real logits reaches the lm_head matmul"
    )


def test_the_packed_fallback_is_the_raw_logits_helper():
    call = _packed_block()
    guard = _enclosing_width_test(call)
    assert guard is not None
    names = {n.func.id for n in ast.walk(ast.Module(body = guard.orelse, type_ignores = []))
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "chunked_selective_log_softmax" in names, sorted(names)


def test_the_padded_path_still_dispatches():
    assert "new_hidden_states_chunk.shape[-1] == lm_head.shape[1]" in SRC


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
