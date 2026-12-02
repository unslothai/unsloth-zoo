# SPDX-License-Identifier: AGPL-3.0-only

"""Mega-cache restarts with real CPU torch.compile: a non-zero rank's own graphs (a pipeline stage) and the first model of
a two-model process must hit the bundle after the local Inductor cache is wiped."""

import importlib.util
import json
import os
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch.compiler._cache")

_COMPILE_CACHE_PATH = Path(__file__).resolve().parents[1] / "unsloth_zoo" / "compile_cache.py"

_CHILD = textwrap.dedent('''
    import importlib.util, json, os, sys
    cc_path, mode, out = sys.argv[1:4]
    import torch
    spec = importlib.util.spec_from_file_location("zoo_compile_cache_per_rank", cc_path)
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    cc._environment_fingerprint = lambda: {"test": "per-rank"}
    from torch._dynamo.utils import counters

    def graph(tag):
        if tag == 0:
            return torch.compile(lambda x: torch.sin(x) * 2 + x.relu(), fullgraph = True)
        return torch.compile(lambda x: torch.logsumexp(x @ x.t(), dim = -1).tanh() - x.cos().sum(-1), fullgraph = True)

    def run(tag):
        before = counters["inductor"]["fxgraph_cache_hit"]
        graph(tag)(torch.randn(8, 8))
        return counters["inductor"]["fxgraph_cache_hit"] - before

    result = {}
    if mode == "pp":
        import torch.distributed as dist
        rank = int(os.environ["RANK"])
        dist.init_process_group("gloo", rank = rank, world_size = 2)
        cc.megacache_load("pp_stage_model", {}, {})
        result["hits"] = run(rank)
        dist.barrier()
        cc.megacache_save()
        dist.barrier()
        dist.destroy_process_group()
    else:
        cc.megacache_load("model_a", {}, {})
        result["a_hits"] = run(0)
        cc.megacache_load("model_b", {}, {})
        result["b_hits"] = run(1)
        cc.megacache_save()
    with open(out, "w") as file:
        json.dump(result, file)
''')


def _supported():
    spec = importlib.util.spec_from_file_location("zoo_compile_cache_probe_support", _COMPILE_CACHE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._mega_cache_supported()


pytestmark = pytest.mark.skipif(not _supported(), reason = "mega-cache needs torch >= 2.7")


def _env(tmp_path, run, rank, extra = None):
    env = dict(os.environ)
    for name in ("LOCAL_RANK", "RANK", "WORLD_SIZE", "UNSLOTH_MEGA_CACHE_RANK0_ONLY"):
        env.pop(name, None)
    env.update(
        UNSLOTH_MEGA_CACHE = "1",
        UNSLOTH_MEGA_CACHE_DIR = str(tmp_path / "mega"),
        # A fresh Inductor cache per run and rank: only the mega-cache bundle can produce a hit.
        TORCHINDUCTOR_CACHE_DIR = str(tmp_path / f"inductor_{run}_{rank}"),
        CUDA_VISIBLE_DEVICES = "",
    )
    env.update(extra or {})
    return env


def _run_pp(tmp_path, child, run, extra = None):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = str(sock.getsockname()[1])
    sock.close()
    procs, outs = [], []
    for rank in (0, 1):
        out = tmp_path / f"pp_{run}_{rank}.json"
        env = _env(tmp_path, run, rank, extra)
        env.update(RANK = str(rank), LOCAL_RANK = str(rank), WORLD_SIZE = "2", MASTER_ADDR = "127.0.0.1", MASTER_PORT = port)
        procs.append(subprocess.Popen([sys.executable, str(child), str(_COMPILE_CACHE_PATH), "pp", str(out)], env = env))
        outs.append(out)
    for proc in procs:
        assert proc.wait(timeout = 600) == 0
    return [json.loads(out.read_text())["hits"] for out in outs]


@pytest.fixture
def child(tmp_path):
    path = tmp_path / "child.py"
    path.write_text(_CHILD)
    return path


def test_non_zero_rank_graph_hits_after_restart(tmp_path, child):
    assert _run_pp(tmp_path, child, 1) == [0, 0]
    # Rank 1 compiled a graph rank 0 never did; it must come back from the bundle.
    assert _run_pp(tmp_path, child, 2) == [1, 1]


def test_rank0_only_kill_switch_restores_the_old_gate(tmp_path, child):
    extra = {"UNSLOTH_MEGA_CACHE_RANK0_ONLY": "1"}
    assert _run_pp(tmp_path, child, 1, extra) == [0, 0]
    assert _run_pp(tmp_path, child, 2, extra) == [1, 0]


def test_first_model_hits_before_the_second_registers(tmp_path, child):
    hits = []
    for run in (1, 2):
        out = tmp_path / f"ab_{run}.json"
        subprocess.run(
            [sys.executable, str(child), str(_COMPILE_CACHE_PATH), "ab", str(out)],
            env = _env(tmp_path, run, 0), check = True, timeout = 600,
        )
        hits.append(json.loads(out.read_text()))
    assert hits[0] == {"a_hits": 0, "b_hits": 0}
    # Model A runs before B registers, so it looks up the A-only key: it must find A's artifacts there.
    assert hits[1] == {"a_hits": 1, "b_hits": 1}
