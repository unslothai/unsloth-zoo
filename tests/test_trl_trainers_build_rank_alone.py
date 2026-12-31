# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""One of two ranks cannot import a TRL trainer: it still builds the others, and neither rank waits."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "gloo over a file store, Linux / macOS")

_WORKER = r"""
import datetime, json, os
import torch.distributed as dist
rank = int(os.environ["RANK"])
dist.init_process_group("gloo", init_method = os.environ["RENDEZVOUS"], rank = rank, world_size = 2, timeout = datetime.timedelta(seconds = 600))
from unsloth_zoo.compiler import create_new_function
from unsloth_zoo.utils import distributed_any, distributed_function, is_rank_alone, rank_alone
out = {}
for i in range(4):
    if rank == 1 and i == 1:
        continue
    module = create_new_function(f"UnslothMade{i}", f"def made{i}():\n    return {i}\n", "trl.trainer.utils", [], overwrite = False)
    out[i] = [module.__name__, getattr(module, f"made{i}")()]
with rank_alone():
    out["alone"] = [is_rank_alone(), distributed_any(rank == 1), distributed_function(1, lambda: rank)]
# The other modules, and all that follows, still go by rank 0.
out["model"] = create_new_function("UnslothModel", f"def made():\n    return {rank}\n", "torch.nn", []).made()
out["together"] = [is_rank_alone(), distributed_any(rank == 1), distributed_function(1, lambda: rank)]
print("RESULT " + json.dumps(out), flush = True)
os._exit(0)
"""


def test_a_rank_that_skips_a_trainer_builds_the_others(tmp_path):
    (tmp_path / "worker.py").write_text(_WORKER)
    procs = []
    for rank in range(2):
        env = dict(
            os.environ,
            RANK = str(rank), LOCAL_RANK = str(rank), WORLD_SIZE = "2",
            RENDEZVOUS = f"file://{tmp_path}/rendezvous",
            UNSLOTH_COMPILE_LOCATION = str(tmp_path / "cache"),
            UNSLOTH_IS_PRESENT = "1",
            UNSLOTH_ZOO_DISABLE_GPU_INIT = "1",
            CUDA_VISIBLE_DEVICES = "",
            PYTHONPATH = os.pathsep.join([ROOT, os.environ.get("PYTHONPATH", "")]),
        )
        procs.append(subprocess.Popen(
            [sys.executable, str(tmp_path / "worker.py")], cwd = tmp_path, env = env,
            stdout = open(tmp_path / f"{rank}.log", "w"), stderr = subprocess.STDOUT,
        ))
    end = time.monotonic() + 240
    try:
        while time.monotonic() < end and any(p.poll() is None for p in procs):
            if any(p.poll() not in (None, 0) for p in procs):
                break
            time.sleep(0.1)
        codes = [p.poll() for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
    logs = [(tmp_path / f"{rank}.log").read_text() for rank in range(2)]
    assert codes == [0, 0], "\n".join(log[-3000:] for log in logs)
    for rank, log in enumerate(logs):
        out = json.loads(log.split("RESULT ")[1].splitlines()[0])
        for i in range(4):
            assert out.get(str(i)) == (None if rank == 1 and i == 1 else [f"UnslothMade{i}", i])
        assert out["alone"] == [True, rank == 1, rank]
        assert out["model"] == 0 and out["together"] == [False, True, 0]


def test_a_kept_file_is_not_judged_while_another_rank_writes_it(tmp_path):
    from unsloth_zoo.compiler import _compiled_cache_decision
    from unsloth_zoo.utils import get_lock

    path = tmp_path / "UnslothMade.py"
    path.write_text("half")
    locked = threading.Event()

    def finish_writing():
        with get_lock(str(path)):
            locked.set()
            time.sleep(0.5)
            path.write_text("whole")

    writer = threading.Thread(target = finish_writing)
    writer.start()
    locked.wait(10)
    decision = _compiled_cache_decision(str(path), "whole", False)
    writer.join()
    assert decision == (False, hashlib.sha256(b"whole").hexdigest())


def test_a_kept_file_stays_when_the_lock_is_busy(tmp_path, monkeypatch):
    from unsloth_zoo.compiler import _compiled_cache_decision
    from unsloth_zoo.utils import get_lock

    path = tmp_path / "UnslothMade.py"
    path.write_text("edited by the user")
    monkeypatch.setenv("UNSLOTH_LOCK_TIMEOUT", "0")
    with get_lock(str(path)):
        decision = _compiled_cache_decision(str(path), "ours", False)
    assert decision == (False, hashlib.sha256(b"edited by the user").hexdigest())
