# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A compile worker count the user set is kept: UNSLOTH_COMPILE_THREADS, or TORCHINDUCTOR_COMPILE_THREADS set before
Unsloth Zoo is imported. patch_torch_compile used to pop the variable and the options dict to override it with up to
32 workers, so TORCHINDUCTOR_COMPILE_THREADS=1 (a single in-process worker, to debug a stuck compile) never applied.
vLLM's own import-time "1" is still not honoured. Fresh interpreters: the value is read at import; CPU only."""

import json
import os
import subprocess
import sys

import pytest

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_PROBE = r"""
import json, os, sys
if os.environ.get("_PROBE_FAKE_VLLM") == "1":
    import types
    sys.modules["vllm"] = types.ModuleType("vllm")
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"   # what vllm/env_override.py does at import
import unsloth_zoo.temporary_patches.common as common
if os.environ.get("_PROBE_LATE_THREADS"):
    os.environ["UNSLOTH_COMPILE_THREADS"] = os.environ["_PROBE_LATE_THREADS"]
from unsloth_zoo.patching_utils import patch_torch_compile
import torch._inductor.config as config
before = config.compile_threads
if os.environ.get("_PROBE_WIN32") == "1":
    sys.platform = "win32"
patch_torch_compile(debug = False)
import threading
seen = []
worker = threading.Thread(target = lambda: seen.append(config.compile_threads)); worker.start(); worker.join()
print(json.dumps({"before": before, "thread": seen[0], "env": os.environ.get("TORCHINDUCTOR_COMPILE_THREADS"), "config": config.compile_threads,
                  "options": common.get_torch_compile_options().get("compile_threads")}))
"""


def _probe(**env):
    full = {k: v for k, v in os.environ.items()
            if k not in ("TORCHINDUCTOR_COMPILE_THREADS", "UNSLOTH_COMPILE_THREADS", "UNSLOTH_FORCE_SINGLE_COMPILE_WORKER")}
    full.update(env, UNSLOTH_IS_PRESENT = "1", CUDA_VISIBLE_DEVICES = "", PYTHONPATH = _HERE)
    out = subprocess.run([sys.executable, "-c", _PROBE], env = full, capture_output = True, text = True, timeout = 600)
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def _auto():
    if sys.platform == "win32":
        return 1
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return min(32, max(4, cpus))


@pytest.mark.skipif(sys.platform == "win32", reason = "Windows always compiles with one worker")
def test_torchinductor_compile_threads_set_before_import_is_kept():
    got = _probe(TORCHINDUCTOR_COMPILE_THREADS = "1")
    assert (got["env"], got["config"], got["thread"], got["options"]) == ("1", 1, 1, 1), got


@pytest.mark.skipif(sys.platform == "win32", reason = "Windows always compiles with one worker")
def test_unsloth_compile_threads_is_kept():
    got = _probe(UNSLOTH_COMPILE_THREADS = "2")
    assert got["options"] == 2 and got["config"] == 2 and got["thread"] == 2 and got["env"] == "2", got


def test_windows_keeps_inductor_config_on_unsloth_compile_threads():
    got = _probe(UNSLOTH_COMPILE_THREADS = "2", _PROBE_WIN32 = "1")
    assert got["env"] is None and got["config"] == got["before"], got


def test_vllm_import_time_value_is_not_honoured():
    got = _probe(_PROBE_FAKE_VLLM = "1")
    assert got["options"] == _auto() and got["env"] is None, got


def test_unset_keeps_auto_detection():
    got = _probe()
    assert got["options"] == _auto() and got["env"] is None, got


def test_unsloth_compile_threads_set_after_import_is_ignored_everywhere():
    got = _probe(_PROBE_LATE_THREADS = "1")
    assert got["options"] == _auto() and got["env"] is None, got
