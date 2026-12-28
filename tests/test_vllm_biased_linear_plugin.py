# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "unsloth_zoo_downloads" / "biased_linear.py"


def _load():
    spec = importlib.util.spec_from_file_location("_biased_linear_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Ops(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        self.names.append(func.__name__.split(".")[0])
        return func(*args, **(kwargs or {}))


@pytest.fixture(autouse = True)
def _keep_the_reduction_setting():
    stock = torch._C._get_cublas_allow_bf16_reduced_precision_reduction()
    yield
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = stock


def test_vllm_finds_the_plugin():
    text = (ROOT / "pyproject.toml").read_text(encoding = "utf-8")
    group = text.partition('[project.entry-points."vllm.general_plugins"]')[2].partition("\n[")[0]
    assert '"unsloth_zoo_downloads.biased_linear:register"' in group


@pytest.mark.parametrize(
    "cuda, version, cards, env, split",
    [
        ("13.0", 130101, [(12, 0)], None, True),
        ("13.2", 130403, [(9, 0), (12, 0)], None, True),
        ("13.0", None, [(12, 0)], None, True),
        ("13.2", 131100, [(12, 0)], None, False),
        ("13.0", 130101, [(12, 0)], "0", False),
        ("13.0", 130101, [(9, 0), (10, 0), (10, 3), (12, 1)], None, False),
        ("13.0", 130101, [], None, False),
        ("12.8", None, [(12, 0)], None, False),
        (None, None, [(12, 0)], None, False),
    ],
)
def test_the_bias_is_a_second_op_only_where_the_bug_is(monkeypatch, capfd, cuda, version, cards, env, split):
    class UnquantizedLinearMethod:
        def apply(self, layer, x, bias = None):
            return F.linear(x, layer.weight, bias)

    module, stock = _load(), UnquantizedLinearMethod.apply
    monkeypatch.setitem(
        sys.modules, module._VLLM_LINEAR, types.SimpleNamespace(UnquantizedLinearMethod = UnquantizedLinearMethod)
    )
    started = []
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(cards))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = 0: cards[i])
    monkeypatch.setattr(torch.cuda, "_lazy_call", started.append)
    monkeypatch.setattr(module, "_cublaslt_version", lambda: version)
    monkeypatch.delenv("UNSLOTH_BIASED_LINEAR_FIX", raising = False)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_BIASED_LINEAR_FIX", env)
    module.register()
    assert UnquantizedLinearMethod.apply is stock, "the process has not started CUDA yet"
    for call in started:
        call()
    assert (UnquantizedLinearMethod.apply is not stock) is split
    assert capfd.readouterr() == ("", "")

    method = UnquantizedLinearMethod()
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        layer = types.SimpleNamespace(weight = torch.randn(8, 16, dtype = dtype) / 4)
        bias = torch.randn(8, dtype = dtype)
        for shape in ((5, 16), (2, 5, 16), (1, 16)):
            x = torch.randn(shape, dtype = dtype)
            with _Ops() as ops:
                out = method.apply(layer, x, bias)
            assert ("addmm" not in ops.names) is (split and dtype != torch.float32 and shape != (1, 16))
            want = F.linear(x, layer.weight, bias)
            assert out.shape == want.shape and out.dtype == dtype
            assert torch.allclose(out, want, atol = 0.1)
            assert torch.equal(method.apply(layer, x), F.linear(x, layer.weight))


@pytest.mark.parametrize(
    "version, cards, env, before, after",
    [
        (131000, [(12, 1)], None, True, False),
        (None, [(12, 1)], None, True, False),
        (131000, [(9, 0), (12, 1)], None, True, False),
        (131100, [(12, 1)], None, True, True),
        (131000, [(12, 0)], None, True, True),
        (131000, [(12, 1)], "0", True, True),
        # The user switched it off, and split K too.
        (131000, [(12, 1)], None, (False, False), (False, False)),
    ],
)
@pytest.mark.parametrize("entry", ["register", "register_reduction"])
def test_the_reduction_is_off_only_where_plain_products_are_wrong_too(
    monkeypatch, version, cards, env, before, after, entry
):
    matmul, name = torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"
    read = torch._C._get_cublas_allow_bf16_reduced_precision_reduction
    module, started = _load(), []
    monkeypatch.setitem(sys.modules, module._VLLM_LINEAR, types.SimpleNamespace(
        UnquantizedLinearMethod = type("UnquantizedLinearMethod", (), {"apply": lambda *args: None})
    ))
    monkeypatch.setattr(torch.version, "cuda", "13.5")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(cards))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i = 0: cards[i])
    monkeypatch.setattr(torch.cuda, "_lazy_call", started.append)
    monkeypatch.setattr(module, "_cublaslt_version", lambda: version)
    monkeypatch.delenv("UNSLOTH_BIASED_LINEAR_FIX", raising = False)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_BIASED_LINEAR_FIX", env)
    if isinstance(before, tuple) and not isinstance(read(), tuple):
        pytest.skip("this torch has no split K setting")
    setattr(matmul, name, before)
    want = read() if before == after else None
    getattr(module, entry)()
    assert getattr(matmul, name) is (before if before is True else before[0]), "CUDA has not started yet"
    for call in started:
        call()
    assert getattr(matmul, name) is (after if isinstance(after, bool) else after[0])
    assert want is None or read() == want


def test_importing_unsloth_zoo_registers_it():
    text = (ROOT / "unsloth_zoo" / "__init__.py").read_text(encoding = "utf-8")
    assert "from unsloth_zoo_downloads.biased_linear import register_reduction" in text


@pytest.mark.parametrize("shape", [(33, 384), (1, 33, 384)])
def test_torch_compile_does_not_fuse_the_bias_back(monkeypatch, shape):
    module = _load()
    import torch._dynamo
    from torch._inductor import config
    from torch._inductor.graph import GraphLowering

    weight, bias, seen = torch.randn(512, 384), torch.randn(512), []
    run = GraphLowering.run

    def spy(self, *args, **kwargs):
        seen.extend(str(node.target) for node in self.module.graph.nodes)
        return run(self, *args, **kwargs)

    monkeypatch.setattr(GraphLowering, "run", spy)
    # An earlier test in this process may have left torch.compile off, or its errors hidden.
    stance = getattr(torch.compiler, "set_stance", contextlib.nullcontext)("default")
    dynamo = torch._dynamo.config.patch(disable = False, suppress_errors = False)
    # A cache hit builds no graph to look at.
    with torch.no_grad(), stance, dynamo, config.patch(fx_graph_cache = False):
        torch.compile(lambda x: module._add_bias(F.linear(x, weight), bias), fullgraph = True)(torch.randn(shape))
    assert any("aten.mm" in name for name in seen)
    assert not any("addmm" in name for name in seen)


_LINEAR = """
import torch
if {during}: torch.cuda.start()
class UnquantizedLinearMethod:
    def apply(self, layer, x, bias = None): pass
"""
_MAIN = """
import json, sys, types
queue, started = [], []
def start():
    if not started:
        started.append(1)
        for call in queue: call()
sys.modules["torch"] = types.SimpleNamespace(
    version = types.SimpleNamespace(cuda = "13.0"), bfloat16 = 1, float16 = 2,
    cuda = types.SimpleNamespace(_lazy_call = lambda call: call() if started else queue.append(call), start = start,
                                 device_count = lambda: 1, get_device_capability = lambda i: (12, 0)))
import unsloth_zoo_downloads.biased_linear as plugin
plugin.register()
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
start()
print(json.dumps([UnquantizedLinearMethod.apply.__module__, len([f for f in sys.meta_path if type(f).__name__ == "_AfterImport"])]))
"""


@pytest.mark.parametrize("during", [True, False])
def test_cuda_may_start_while_vllm_is_importing(tmp_path, during):
    path = tmp_path / "vllm" / "model_executor" / "layers" / "linear.py"
    path.parent.mkdir(parents = True)
    (tmp_path / "vllm" / "__init__.py").touch()  # a regular package, so it shadows an installed vLLM
    path.write_text(textwrap.dedent(_LINEAR.format(during = during)), encoding = "utf-8")
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_BIASED_LINEAR_FIX"}
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(ROOT)])
    result = subprocess.run(
        [sys.executable, "-c", _MAIN], env = env, cwd = tmp_path, capture_output = True, text = True, timeout = 120
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ["unsloth_zoo_downloads.biased_linear", 0]
