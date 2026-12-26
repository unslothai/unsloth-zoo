# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""The visual server starts without fork hooks and still ends with its parent."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from unsloth_zoo.diffusion_studio import visual_engine as V

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux process start")

# Reports how it was started, then stays until it is killed.
SERVER = r'''
import json, os, sys, time
json.dump({"argv": sys.argv[1:], "pid": os.getpid()}, open(sys.argv[1] + ".started", "w"))
print("READY 262144 4096", flush = True)
time.sleep(120)
'''

PARENT = r'''
import ctypes, importlib.util, sys, time
spec = importlib.util.spec_from_file_location("visual_engine", sys.argv[1])
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
if sys.argv[4] == "hook":
    # What OpenBLAS, OpenMP and others do: a handler that runs in the child of every fork.
    libc = ctypes.CDLL(None)
    libc.__register_atfork.argtypes = [ctypes.c_void_p] * 4
    libc.__register_atfork(None, None, ctypes.cast(libc.abort, ctypes.c_void_p), None)
server = V.VisualServer(sys.argv[3], server_bin = sys.argv[2], req_path = sys.argv[3] + ".json")
print("PID", server.p.pid, flush = True)
time.sleep(120)
'''


@pytest.fixture
def parent(tmp_path):
    script = tmp_path / "server"
    script.write_text(f"#!{sys.executable}\n{SERVER}", encoding = "utf-8")
    script.chmod(0o755)
    started = []

    def _start(mode):
        gguf = tmp_path / "Jürgen model.gguf"
        process = subprocess.Popen(
            [sys.executable, "-c", PARENT, V.__file__, str(script), str(gguf), mode],
            stdout = subprocess.PIPE, encoding = "utf-8",
        )
        started.append(process)
        line = process.stdout.readline().split()
        assert line and line[0] == "PID", f"the server did not start, exit code {process.wait(timeout = 30)}"
        pid = int(line[1])
        started.append(pid)
        return process, pid, json.loads(Path(f"{gguf}.started").read_text()), str(gguf)

    yield _start
    for item in started:
        try:
            item.kill() if hasattr(item, "kill") else os.kill(item, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


@pytest.mark.skipif(sys.version_info < (3, 10), reason = "Popen uses vfork, which skips fork hooks, since 3.10")
def test_a_fork_hook_that_crashes_does_not_stop_the_server(parent):
    _, pid, seen, gguf = parent("hook")
    assert seen == {"argv": [gguf], "pid": pid}  # the process we hold is the server itself


def test_the_server_ends_with_a_killed_parent(parent):
    process, pid, _, _ = parent("plain")
    assert _alive(pid)
    process.kill()
    process.wait(timeout = 30)
    limit = time.monotonic() + 30
    while _alive(pid) and time.monotonic() < limit:
        time.sleep(0.05)
    assert not _alive(pid)


def test_the_server_gets_the_default_signals(tmp_path):
    show = tmp_path / "show"
    show.write_text("#!/bin/sh\ngrep SigIgn /proc/self/status\n")
    show.chmod(0o755)
    out = subprocess.run(V._server_command([str(show)]), stdout = subprocess.PIPE, text = True, timeout = 60).stdout
    ignored = int(out.split()[1], 16)
    assert not ignored & (1 << (signal.SIGPIPE - 1) | 1 << (signal.SIGXFSZ - 1))


def test_a_server_that_cannot_run_says_why(tmp_path, capfd):
    broken = tmp_path / "server"
    broken.write_bytes(b"\x7fELF not a program")
    broken.chmod(0o755)
    with pytest.raises(RuntimeError, match = "exit code 1"):
        V.VisualServer("m.gguf", server_bin = str(broken))
    assert "cannot run" in capfd.readouterr().err
