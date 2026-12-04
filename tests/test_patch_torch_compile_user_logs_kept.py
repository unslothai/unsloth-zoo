# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""patch_torch_compile(debug = False) keeps a user's TORCH_LOGS, TORCHDYNAMO_VERBOSE and
TORCHINDUCTOR_FORCE_DISABLE_CACHES (the user wins), and still undoes only what its own debug branch set."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# TORCH_LOGS is parsed when torch is imported, so each case runs in a fresh interpreter.
_CHILD = textwrap.dedent(
    """
    import json, os, sys
    sys.path.insert(0, {root!r})
    import torch
    import torch._logging._internal as li
    from unsloth_zoo import patching_utils
    assert patching_utils.__file__.startswith({root!r}), patching_utils.__file__
    for debug in {calls!r}:
        patching_utils.patch_torch_compile(debug = debug, O3 = False, ignore_errors = True)
    print("STATE", json.dumps({{
        "graph_breaks": li.log_state.is_artifact_enabled("graph_breaks"),
        "dynamo_level": li.log_state.log_qname_to_level.get("torch._dynamo"),
        "verbose": bool(torch._dynamo.config.verbose),
        "env": {{k: os.environ.get(k) for k in ("TORCH_LOGS", "TORCHDYNAMO_VERBOSE", "TORCHINDUCTOR_FORCE_DISABLE_CACHES")}},
    }}))
    """
)


def _state(env, calls = (False,)):
    run_env = {k: v for k, v in os.environ.items()
               if k not in ("TORCH_LOGS", "TORCHDYNAMO_VERBOSE", "TORCHINDUCTOR_FORCE_DISABLE_CACHES")}
    run_env.update(env)
    out = subprocess.run(
        [sys.executable, "-c", _CHILD.format(root = str(REPO_ROOT), calls = list(calls))],
        capture_output = True, text = True, env = run_env, timeout = 600,
    )
    line = [l for l in out.stdout.splitlines() if l.startswith("STATE ")]
    assert out.returncode == 0 and line, out.stderr[-3000:]
    return json.loads(line[-1][len("STATE "):])


def test_user_torch_logs_and_cache_env_are_kept():
    state = _state({
        "TORCH_LOGS": "graph_breaks,+dynamo",
        "TORCHDYNAMO_VERBOSE": "1",
        "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1",
    })
    assert state["graph_breaks"] is True
    assert state["dynamo_level"] == 10  # +dynamo = DEBUG
    assert state["verbose"] is True
    assert state["env"] == {
        "TORCH_LOGS": "graph_breaks,+dynamo",
        "TORCHDYNAMO_VERBOSE": "1",
        "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1",
    }


def test_default_stays_quiet():
    state = _state({})
    assert state["graph_breaks"] is False and state["verbose"] is False
    assert state["env"] == {"TORCH_LOGS": None, "TORCHDYNAMO_VERBOSE": None, "TORCHINDUCTOR_FORCE_DISABLE_CACHES": None}


@pytest.mark.parametrize("user", [None, "0"])
def test_debug_then_quiet_restores_what_debug_replaced(user):
    env = {} if user is None else {"TORCHINDUCTOR_FORCE_DISABLE_CACHES": user}
    state = _state(env, calls = (True, False))
    assert state["env"]["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] == user
    assert state["env"]["TORCHDYNAMO_VERBOSE"] is None
    assert state["verbose"] is False
