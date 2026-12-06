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

"""mxfp4_grouped_mm_available keys an unindexed device by the current GPU, and a probe that cannot run here (a graph
capture, make_fx's proxy mode, a failure inside a trace) neither records its ops nor latches False. No GPU needed."""

import contextlib

import pytest
import torch

import unsloth_zoo.mxfp4_gemm as mg


@pytest.fixture
def env(monkeypatch):
    state = {"current": 0, "capturing": False, "calls": [], "verdict": lambda device: True}
    monkeypatch.setattr(mg, "_AVAILABLE", {})
    monkeypatch.setattr(mg, "_HAS_TRITON", True)
    monkeypatch.setattr(mg, "_triton_too_old", lambda: False)
    monkeypatch.setattr(mg, "is_rocm_torch", lambda *a, **k: True)     # skips the capability read
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["current"])
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state["capturing"])

    def probe(device):
        state["calls"].append(str(device))
        torch.ones(4).add(1).sum()        # ops a proxy mode would record
        return state["verdict"](device)

    monkeypatch.setattr(mg, "_probe", probe)
    return state


def test_unindexed_device_resolves_current_gpu(env):
    env["verdict"] = lambda device: str(device) == "cuda:0"
    assert mg.mxfp4_grouped_mm_available(torch.device("cuda")) is True
    assert mg.mxfp4_grouped_mm_available(torch.device("cuda", 0)) is True       # same GPU: no second probe
    env["current"] = 1
    assert mg.mxfp4_grouped_mm_available("cuda") is False                       # GPU 1 probed, not GPU 0's answer
    assert env["calls"] == ["cuda:0", "cuda:1"]
    assert mg._AVAILABLE == {"cuda:0": True, "cuda:1": False}


def test_capture_defers_the_probe(env):
    device = torch.device("cuda", 0)
    env["capturing"] = True
    assert mg.mxfp4_grouped_mm_available(device) is False
    assert env["calls"] == [] and mg._AVAILABLE == {}
    env["capturing"] = False
    assert mg.mxfp4_grouped_mm_available(device) is True and env["calls"] == ["cuda:0"]


def test_make_fx_records_no_probe_and_latches_nothing(env):
    from torch.fx.experimental.proxy_tensor import make_fx

    device = torch.device("cuda", 0)

    def f(x):
        return x * 2 if mg.mxfp4_grouped_mm_available(device) else x * 3

    graph = make_fx(f, tracing_mode = "fake")(torch.randn(3))
    assert env["calls"] == [] and mg._AVAILABLE == {}
    assert not [n for n in graph.graph.nodes if n.op == "call_function" and "ones" in str(n.target)]
    assert mg.mxfp4_grouped_mm_available(device) is True and env["calls"] == ["cuda:0"]


def _compiled_verdict(monkeypatch):
    # Dynamo saves the CUDA RNG state when torch.cuda.is_available(): trace the verdict mxfp4_grouped_mm_available
    # bakes in under a trace without claiming a GPU here.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch._dynamo.reset()
    return torch.compile(lambda x: x * 2 if mg._grouped_mm_available_outside_trace("cuda:0") else x * 3,
                         backend = "eager", fullgraph = True)


def test_failed_probe_inside_compile_is_not_latched(env, monkeypatch):
    device = torch.device("cuda", 0)
    fail = [True]

    def verdict(device):
        if fail[0]:
            raise RuntimeError("cannot run here")
        return True

    env["verdict"] = verdict
    f = _compiled_verdict(monkeypatch)
    assert torch.equal(f(torch.ones(2)), torch.full((2,), 3.0))
    assert env["calls"] == ["cuda:0"] and mg._AVAILABLE == {}
    fail[0] = False
    assert mg._grouped_mm_available_eager(device, "cuda:0") is True
    torch._dynamo.reset()


def test_passing_probe_inside_compile_is_kept(env, monkeypatch):
    device = torch.device("cuda", 0)
    f = _compiled_verdict(monkeypatch)
    assert torch.equal(f(torch.ones(2)), torch.full((2,), 2.0))
    assert mg._AVAILABLE == {"cuda:0": True}
    assert mg._grouped_mm_available_eager(device, "cuda:0") is True and env["calls"] == ["cuda:0"]
    torch._dynamo.reset()
