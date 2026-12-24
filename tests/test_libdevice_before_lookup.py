# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth team. All rights reserved.

"""inductor_libdevice_order: Inductor looks a cached graph up with the libdevice it would build it with, so a cached
start keeps the first graph compiled with emulate_precision_casts."""

import os
import subprocess
import sys
import textwrap
import warnings

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo import inductor_libdevice_order as order

codecache = pytest.importorskip("torch._inductor.codecache")
import torch.utils._triton as torch_triton

AFFECTED = hasattr(torch_triton, "_extern_libs_key")
affected = pytest.mark.skipif(not AFFECTED, reason = "this torch does not note libdevice in cached graphs")


@pytest.fixture
def seen(monkeypatch, tmp_path):
    """Patches a stand-in lookup that records which libdevice Triton would use, on a machine with a toolkit."""
    import triton

    if "stub" in getattr(triton, "__name__", "") or "stub" in str(getattr(triton, "__file__", "")):
        pytest.skip("needs the real Triton: unsloth_zoo puts a stand-in in its place on hosts without a GPU backend")
    from triton import knobs
    import torch.utils.cpp_extension as cpp_extension

    folder = tmp_path / "nvvm" / "libdevice"
    folder.mkdir(parents = True)
    (folder / "libdevice.10.bc").write_bytes(b"toolkit")
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", str(tmp_path))
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setenv("TRITON_LIBDEVICE_PATH", "")
    monkeypatch.delenv("TRITON_LIBDEVICE_PATH")
    monkeypatch.setattr(knobs.nvidia, "libdevice_path", None)
    monkeypatch.delenv("UNSLOTH_LIBDEVICE_BEFORE_LOOKUP", raising = False)
    paths = []

    def load_with_key(key, *args, **kwargs):
        paths.append(knobs.nvidia.libdevice_path)
        return key, kwargs

    monkeypatch.setattr(codecache.FxGraphCache, "load_with_key", staticmethod(load_with_key))
    return paths


@affected
def test_named_before_the_lookup_only_with_eager_rounding(seen, tmp_path):
    import torch._inductor.config as config

    assert order.patch_libdevice_before_lookup() and order.patch_libdevice_before_lookup()
    with config.patch(emulate_precision_casts = False):
        assert codecache.FxGraphCache.load_with_key("a", x = 1) == ("a", {"x": 1})
    with config.patch(emulate_precision_casts = True):
        codecache.FxGraphCache.load_with_key("b")
    assert seen == [None, str(tmp_path / "nvvm" / "libdevice" / "libdevice.10.bc")]


@affected
def test_no_toolkit_changes_nothing_and_does_not_warn(seen, monkeypatch, tmp_path):
    import torch._inductor.config as config
    import torch.utils.cpp_extension as cpp_extension

    assert order.patch_libdevice_before_lookup()
    with config.patch(emulate_precision_casts = True), warnings.catch_warnings():
        warnings.simplefilter("error")
        for home in (None, str(tmp_path / "missing")):
            monkeypatch.setattr(cpp_extension, "CUDA_HOME", home)
            codecache.FxGraphCache.load_with_key("a")
    assert seen == [None, None] and "TRITON_LIBDEVICE_PATH" not in os.environ


def test_left_alone(seen, monkeypatch):
    before = codecache.FxGraphCache.load_with_key
    monkeypatch.setenv("UNSLOTH_LIBDEVICE_BEFORE_LOOKUP", "0")
    assert not order.patch_libdevice_before_lookup()
    monkeypatch.delenv("UNSLOTH_LIBDEVICE_BEFORE_LOOKUP")
    monkeypatch.delattr(torch_triton, "_extern_libs_key", raising = False)
    assert not order.patch_libdevice_before_lookup()
    assert codecache.FxGraphCache.load_with_key is before


_START = """
import sys, torch
import torch._functorch.config as functorch_config
from torch._dynamo.utils import counters
from unsloth_zoo.inductor_libdevice_order import patch_libdevice_before_lookup
if sys.argv[1] == "1": assert patch_libdevice_before_lookup()
functorch_config.enable_autograd_cache = True
f = torch.compile(lambda a, b: (a * b).exp().sum(-1), options = {"emulate_precision_casts": True})
torch.manual_seed(0)
x, y = (torch.randn(64, 64, device = "cuda", dtype = torch.bfloat16) for _ in "xy")
x.requires_grad_()
out = f(x, y)
out.sum().backward()
print("BUILT", counters["inductor"]["fxgraph_cache_miss"], out.sum().item(), x.grad.float().sum().item())
"""


@affected
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason = "needs an NVIDIA GPU")
def test_second_start_builds_nothing(tmp_path):
    if not order._toolkit_has_libdevice():
        pytest.skip("needs a CUDA toolkit")
    script = tmp_path / "start.py"
    script.write_text(textwrap.dedent(_START))
    env = {k: v for k, v in os.environ.items() if k not in ("TRITON_LIBDEVICE_PATH", "TORCH_COMPILE_DISABLE")}
    root = os.path.dirname(os.path.dirname(os.path.abspath(order.__file__)))
    env.update(TORCHINDUCTOR_CACHE_DIR = str(tmp_path / "i"), TRITON_CACHE_DIR = str(tmp_path / "t"), UNSLOTH_IS_PRESENT = "1",
               PYTHONPATH = os.pathsep.join([root, env.get("PYTHONPATH", "")]))
    lines = []
    for _ in range(2):
        run = subprocess.run([sys.executable, str(script), "1"], env = env, capture_output = True, text = True)
        lines += [x.split() for x in run.stdout.splitlines() if x.startswith("BUILT")]
        assert run.returncode == 0, run.stderr[-2000:]
    assert int(lines[0][1]) > 0 and lines[1][1] == "0" and lines[0][2:] == lines[1][2:]
