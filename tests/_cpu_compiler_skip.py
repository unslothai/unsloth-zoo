# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import json
import os
import re
import subprocess
import sys

import pytest

# Eager fallback would mask a missing compiler.
_PROBE = r"""
import json, sys
stage = "import"
try:
    import torch
    try:
        from torch._inductor.cpp_builder import get_cpp_compiler
    except ImportError:
        get_cpp_compiler = None
    stage = "compiler"
    if get_cpp_compiler is not None:
        get_cpp_compiler()
    else:
        torch.compile(lambda x: x + 1)(torch.ones(2))
except BaseException as e:
    chain, seen = [], set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        chain.append([type(e).__name__, str(e)])
        e = e.__cause__ or getattr(e, "inner_exception", None) or e.__context__
    print("PROBE " + json.dumps({"stage": stage, "chain": chain}))
    sys.exit(3)
"""
# torch 2.9 - 2.12 on Windows raises RuntimeError, not InvalidCxxCompiler.
_WINDOWS = re.compile(r"^Compiler: .* is not found\.$")
_probes = {}


def _report(stdout):
    lines = [x for x in (stdout or "").splitlines() if x.startswith("PROBE ")]
    if not lines:
        return None
    try:
        report = json.loads(lines[-1][len("PROBE "):])
    except ValueError:
        return None
    if not isinstance(report, dict) or not isinstance(report.get("chain"), list):
        return None
    return report


def missing_compiler(returncode, stdout):
    report = _report(stdout) if returncode == 3 else None
    if report is None or report.get("stage") != "compiler":
        return False
    for link in report["chain"]:
        if not (isinstance(link, list) and len(link) == 2 and all(isinstance(x, str) for x in link)):
            continue
        name, msg = link
        if name == "InvalidCxxCompiler" or (name == "RuntimeError" and _WINDOWS.match(msg.strip())):
            return True
    return False


def _probe(env):
    key = (sys.executable, os.getcwd()) + tuple(sorted((k, v) for k, v in env.items() if not k.startswith("PYTEST_")))
    if key not in _probes:
        try:
            proc = subprocess.run([sys.executable, "-c", _PROBE], capture_output = True, text = True,
                                  errors = "replace", env = env, timeout = 600)
            _probes[key] = (proc.returncode, proc.stdout)
        except subprocess.TimeoutExpired:
            _probes[key] = (None, "")
    return _probes[key]


def skip_without_cpu_inductor(env = None):
    returncode, stdout = _probe(dict(os.environ) if env is None else env)
    if missing_compiler(returncode, stdout):
        pytest.skip("CPU Inductor has no C++ compiler here (Inductor reported a missing compiler)")
