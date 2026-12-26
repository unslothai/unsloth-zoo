# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The traced body must not read os.environ: fullgraph on torch 2.4 rejects it."""
import ast
import inspect
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import torch
import pytest

import unsloth_zoo.rl_replacements as rl_replacements
from unsloth_zoo.rl_replacements import chunked_hidden_states_selective_log_softmax

ROOT = Path(__file__).resolve().parents[1]


def _inputs(device, vocab = 512, batch = 2, seq = 32, hidden = 64, dtype = torch.float32):
    gen = torch.Generator().manual_seed(0)
    hidden_states = torch.randn(batch, seq, hidden, generator = gen, dtype = dtype).to(device)
    lm_head = torch.randn(vocab, hidden, generator = gen, dtype = dtype).to(device)
    index = torch.randint(0, vocab, (batch, seq), generator = gen).to(device)
    return hidden_states, lm_head, index


KWARGS = dict(chunks = 4, logit_softcapping = 20.0, temperature = 0.9)


def test_single_device_cpu_runs():
    hidden_states, lm_head, index = _inputs("cpu")
    out = chunked_hidden_states_selective_log_softmax(hidden_states, lm_head, index, **KWARGS)
    assert out.shape == index.shape
    assert out.device == hidden_states.device
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
def test_single_device_cuda_is_deterministic():
    hidden_states, lm_head, index = _inputs("cuda:0")
    a = chunked_hidden_states_selective_log_softmax(hidden_states, lm_head, index, **KWARGS)
    b = chunked_hidden_states_selective_log_softmax(hidden_states, lm_head, index, **KWARGS)
    assert torch.equal(a, b)
    assert a.device == hidden_states.device


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason = "needs 2 GPUs")
def test_head_on_another_device_matches_single_device():
    hidden_states, lm_head, index = _inputs("cuda:0")
    same = chunked_hidden_states_selective_log_softmax(hidden_states, lm_head, index, **KWARGS)

    split = chunked_hidden_states_selective_log_softmax(
        hidden_states, lm_head.to("cuda:1"), index, **KWARGS,
    )
    assert split.device == hidden_states.device, "result must come back on the caller's device"
    assert torch.equal(same, split)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason = "needs 2 GPUs")
def test_index_on_caller_device_is_accepted():
    hidden_states, lm_head, index = _inputs("cuda:0")
    out = chunked_hidden_states_selective_log_softmax(
        hidden_states, lm_head.to("cuda:1"), index, **KWARGS,
    )
    assert torch.isfinite(out).all()


def _run(hidden_states, lm_head, index, **kw):
    return chunked_hidden_states_selective_log_softmax(hidden_states, lm_head, index, **kw)


def test_row_cap_default_keeps_chunk_boundaries():
    hidden_states, lm_head, index = _inputs("cpu")
    a = _run(hidden_states, lm_head, index, **KWARGS)
    b = _run(hidden_states, lm_head, index, max_rows_per_chunk = 0, **KWARGS)
    assert torch.equal(a, b)


def test_row_cap_splits_further_without_changing_the_answer():
    # float32 input keeps loop splitting exact; lower precision changes the matmul shape.
    hidden_states, lm_head, index = _inputs("cpu", batch = 2, seq = 64)
    ref = _run(hidden_states, lm_head, index, **KWARGS)
    capped = _run(hidden_states, lm_head, index, max_rows_per_chunk = 8, **KWARGS)
    assert capped.shape == ref.shape
    assert torch.allclose(ref, capped, rtol = 0, atol = 1e-5)


def test_row_cap_never_reduces_chunk_count():
    hidden_states, lm_head, index = _inputs("cpu")
    ref = _run(hidden_states, lm_head, index, **KWARGS)
    big = _run(hidden_states, lm_head, index, max_rows_per_chunk = 100000, **KWARGS)
    assert torch.equal(ref, big)


def _function_source():
    src = (ROOT / "unsloth_zoo" / "rl_replacements.py").read_text(encoding = "utf-8")
    node = next(
        n for n in ast.parse(src).body
        if isinstance(n, ast.FunctionDef)
        and n.name == "chunked_hidden_states_selective_log_softmax"
    )
    return src, node


def test_the_body_never_touches_os_environ():
    src, node = _function_source()
    body_src = "\n".join(ast.get_source_segment(src, stmt) or "" for stmt in node.body)
    assert "os.environ" not in body_src, (
        "os.environ read inside the traced body of "
        "chunked_hidden_states_selective_log_softmax"
    )


def test_the_default_is_read_from_the_environment():
    assert "UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK" in inspect.getsource(
        rl_replacements.chunked_hidden_states_selective_log_softmax
    )
    script = textwrap.dedent("""
        import inspect
        import unsloth_zoo.rl_replacements as R
        f = R.chunked_hidden_states_selective_log_softmax
        f = getattr(f, "_torchdynamo_orig_callable", f)
        f = getattr(f, "__wrapped__", f)
        print("DEFAULT", inspect.signature(f).parameters["max_rows_per_chunk"].default)
    """)
    path = os.pathsep.join([str(ROOT)] + [p for p in [os.environ.get("PYTHONPATH")] if p])
    for value, expected in (("", "0"), ("64", "64"), ("not-a-number", "0")):
        env = dict(os.environ, PYTHONPATH = path)
        env.pop("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", None)
        if value:
            env["UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK"] = value
        r = subprocess.run([sys.executable, "-c", script], capture_output = True,
                           text = True, timeout = 600, env = env)
        assert f"DEFAULT {expected}" in r.stdout, (value, r.stdout[-1500:], r.stderr[-2000:])
