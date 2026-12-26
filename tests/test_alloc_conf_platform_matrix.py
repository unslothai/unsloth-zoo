# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import json
import os
import sys
import textwrap

import pytest
from _zoo_forkserver import run_python

# The child fakes Linux CUDA; Windows takes its own branch.
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux CUDA allocator matrix")

ROUNDUP = "roundup_power2_divisions:[32:256,64:128,256:64,>:32]"
_ALLOC_KEYS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")
_WIPE = _ALLOC_KEYS + (
    "WSL_DISTRO_NAME", "WSL_INTEROP", "UNSLOTH_VLLM_STANDBY", "UNSLOTH_DISABLE_ALLOC_FALLBACK",
    # If inherited, this skips the child's allocator block; hf_xet_fallback sets it.
    "UNSLOTH_ZOO_DISABLE_GPU_INIT",
)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_CHILD = textwrap.dedent(
    """
    import os, sys, types, json, importlib.metadata as _m, importlib.util, importlib.machinery
    # unsloth_zoo.__init__ requires find_spec("unsloth"); stub it so this fresh
    # subprocess is self-contained even when unsloth is not installed.
    try:
        _has_unsloth = importlib.util.find_spec("unsloth") is not None
    except Exception:
        _has_unsloth = False
    if not _has_unsloth:
        _u = types.ModuleType("unsloth")
        _u.__spec__ = importlib.machinery.ModuleSpec("unsloth", loader=None)
        _u.__path__ = []
        sys.modules["unsloth"] = _u
    _real = _m.version
    _fake_torch = os.environ.pop("_FAKE_TORCH_VERSION", "") or None
    def _version(name, *a, **k):
        if name == "torch" and _fake_torch is not None:
            return _fake_torch
        return _real(name, *a, **k)
    _m.version = _version
    _fake_release = os.environ.pop("_FAKE_KERNEL_RELEASE", "") or None
    if _fake_release and hasattr(os, "uname"):
        _real_uname = os.uname
        def _uname():
            u = _real_uname()
            return os.uname_result((u.sysname, u.nodename, _fake_release, u.version, u.machine))
        os.uname = _uname
    # Fake the device backend by injecting a stub unsloth_zoo.device_type BEFORE
    # unsloth_zoo import (faking torch.version.hip instead would make torch route
    # device_count() through amdsmi and crash on a CUDA box). DEVICE_TYPE_TORCH is
    # mapped to "cuda" so the rest of the import still runs on this box; only
    # DEVICE_TYPE / is_hip (which gate the fallback) are what the block reads.
    _fake_dev = os.environ.pop("_FAKE_DEVICE", "") or None
    if _fake_dev:
        _dt = types.ModuleType("unsloth_zoo.device_type")
        _dt.is_hip = lambda: _fake_dev == "hip"
        _dt.get_device_type = lambda: _fake_dev
        _dt.DEVICE_TYPE = _fake_dev
        _dt.DEVICE_TYPE_TORCH = "cuda"
        _dt.DEVICE_COUNT = 1
        _dt.ALLOW_PREQUANTIZED_MODELS = True
        sys.modules["unsloth_zoo.device_type"] = _dt
    import unsloth_zoo  # runs the import-time allocator block
    print("RESULT:" + json.dumps(
        {k: os.environ.get(k) for k in
         ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")}
    ))
    """
)


def _conf(*, torch_version, wsl=False, wsl_interop=False, windows=False,
          standby=False, opt_out=False, device="cuda", preset=None, kernel_release=None):
    env = {k: v for k, v in os.environ.items() if k not in _WIPE and k != "_FAKE_TORCH_VERSION"}
    env["_FAKE_TORCH_VERSION"] = torch_version
    # Pin the kernel so a real WSL host does not turn Linux cases into WSL ones.
    env["_FAKE_KERNEL_RELEASE"] = kernel_release or "6.8.0-1021-generic"
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("UNSLOTH_ALLOW_CPU", "1")
    env["PYTHONPATH"] = _REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    if wsl:
        env["WSL_DISTRO_NAME"] = "Ubuntu"
    if wsl_interop:
        env["WSL_INTEROP"] = "/run/WSL/1_interop"
    if standby:
        env["UNSLOTH_VLLM_STANDBY"] = "1"
    if opt_out:
        env["UNSLOTH_DISABLE_ALLOC_FALLBACK"] = "1"
    # On real ROCm an unfaked child detects hip.
    env["_FAKE_DEVICE"] = device
    for key, val in (preset or {}).items():
        env[key] = val
    # Windows cannot be faked on Linux (pathlib raises).
    assert not windows

    proc = run_python(_CHILD, env=env, cwd=_REPO_ROOT, timeout=300)
    lines = [l for l in (proc.stdout + proc.stderr).splitlines() if l.startswith("RESULT:")]
    if not lines:
        raise AssertionError(
            "child produced no RESULT.\nSTDOUT:\n{}\nSTDERR:\n{}".format(
                proc.stdout[-2000:], proc.stderr[-2000:]
            )
        )
    return json.loads(lines[-1][len("RESULT:"):])


class TestBoundary:
    @pytest.mark.parametrize("ver", ["2.6.0", "2.8.1", "2.9.1"])
    def test_le_2_9_uses_legacy_cuda_var(self, ver):
        conf = _conf(torch_version=ver)
        assert conf["PYTORCH_CUDA_ALLOC_CONF"] is not None, conf
        assert "expandable_segments:True" in conf["PYTORCH_CUDA_ALLOC_CONF"], conf
        assert "roundup_power2_divisions" in conf["PYTORCH_CUDA_ALLOC_CONF"], conf
        assert conf["PYTORCH_ALLOC_CONF"] is None, conf
        assert conf["PYTORCH_HIP_ALLOC_CONF"] is None, conf

    @pytest.mark.parametrize("ver", ["2.10.0", "2.13.0"])
    def test_ge_2_10_uses_unified_var(self, ver):
        conf = _conf(torch_version=ver)
        assert conf["PYTORCH_ALLOC_CONF"] == "expandable_segments:True", conf
        assert conf["PYTORCH_CUDA_ALLOC_CONF"] is None, conf
        assert conf["PYTORCH_HIP_ALLOC_CONF"] is None, conf


class TestWindowsWslFallback:
    def test_wsl_torch_2_9_roundup_on_legacy(self):
        conf = _conf(torch_version="2.9.1", wsl=True)
        assert conf["PYTORCH_CUDA_ALLOC_CONF"] == ROUNDUP, conf
        assert conf["PYTORCH_ALLOC_CONF"] is None, conf

    def test_wsl_torch_2_10_roundup_on_unified(self):
        conf = _conf(torch_version="2.10.0", wsl=True)
        assert conf["PYTORCH_ALLOC_CONF"] == ROUNDUP, conf
        assert conf["PYTORCH_CUDA_ALLOC_CONF"] is None, conf

    def test_wsl_interop_also_triggers(self):
        conf = _conf(torch_version="2.10.0", wsl_interop=True)
        assert conf["PYTORCH_ALLOC_CONF"] == ROUNDUP, conf

    @pytest.mark.parametrize("ver,key", [("2.9.1", "PYTORCH_CUDA_ALLOC_CONF"), ("2.10.0", "PYTORCH_ALLOC_CONF")])
    @pytest.mark.parametrize("release", ["6.6.87.2-microsoft-standard-WSL2", "5.15.153.1-microsoft-standard-WSL2"])
    def test_docker_on_wsl2_kernel_triggers(self, ver, key, release):
        # Docker on WSL2 sets no WSL_* variables (unslothai/unsloth#3511).
        conf = _conf(torch_version=ver, kernel_release=release)
        assert conf[key] == ROUNDUP, conf
        assert all("expandable_segments" not in (v or "") for v in conf.values()), conf

    @pytest.mark.parametrize("release", ["6.8.0-1021-azure", "6.10.14-linuxkit", "6.17.0-1007-aws"])
    def test_non_wsl_kernels_keep_expandable(self, release):
        conf = _conf(torch_version="2.10.0", kernel_release=release)
        assert conf["PYTORCH_ALLOC_CONF"] == "expandable_segments:True", conf

    def test_linux_2_10_no_fallback(self):
        conf = _conf(torch_version="2.10.0")
        assert conf["PYTORCH_ALLOC_CONF"] == "expandable_segments:True", conf
        assert "roundup" not in (conf["PYTORCH_ALLOC_CONF"] or ""), conf

    def test_windows_shares_wsl_branch_source_guard(self):
        src = os.path.join(_REPO_ROOT, "unsloth_zoo", "__init__.py")
        text = open(src).read()
        assert 'os.name == "nt"' in text
        assert "IS_WSL_OR_WINDOWS" in text
        assert "roundup_power2_divisions" in text


class TestUserPrecedence:
    def test_user_unified_backend_preserved_2_10(self):
        conf = _conf(torch_version="2.10.0", wsl=True,
                     preset={"PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync"})
        assert conf["PYTORCH_ALLOC_CONF"] == "backend:cudaMallocAsync", conf

    def test_user_legacy_backend_preserved_2_9(self):
        conf = _conf(torch_version="2.9.1", wsl=True,
                     preset={"PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"})
        assert conf["PYTORCH_CUDA_ALLOC_CONF"] == "backend:cudaMallocAsync", conf

    def test_promotion_gap_closed_2_10(self):
        conf = _conf(torch_version="2.10.0", wsl=True,
                     preset={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:128"})
        assert conf["PYTORCH_ALLOC_CONF"] == "max_split_size_mb:128", conf
        assert "expandable_segments" not in (conf["PYTORCH_ALLOC_CONF"] or ""), conf

    def test_user_only_expandable_on_wsl_replaced_by_roundup_2_10(self):
        conf = _conf(torch_version="2.10.0", wsl=True,
                     preset={"PYTORCH_ALLOC_CONF": "expandable_segments:True"})
        assert conf["PYTORCH_ALLOC_CONF"] == ROUNDUP, conf

    def test_explicit_empty_preserved_2_10(self):
        # An explicit empty value is a user opt-out.
        conf = _conf(torch_version="2.10.0", wsl=True,
                     preset={"PYTORCH_ALLOC_CONF": ""})
        assert conf["PYTORCH_ALLOC_CONF"] == "", conf

    def test_explicit_empty_legacy_preserved_2_9(self):
        conf = _conf(torch_version="2.9.1", wsl=True,
                     preset={"PYTORCH_CUDA_ALLOC_CONF": ""})
        assert conf["PYTORCH_CUDA_ALLOC_CONF"] == "", conf


class TestControls:
    def test_opt_out_disables_fallback_2_10(self):
        conf = _conf(torch_version="2.10.0", wsl=True, opt_out=True)
        assert conf["PYTORCH_ALLOC_CONF"] is None, conf
        assert conf["PYTORCH_CUDA_ALLOC_CONF"] is None, conf

    def test_standby_no_expandable_no_roundup(self):
        conf = _conf(torch_version="2.10.0", wsl=True, standby=True)
        for key, val in conf.items():
            assert "expandable_segments:True" not in (val or ""), (key, val)
            assert "roundup" not in (val or ""), (key, val)


class TestBackendIsolation:
    def test_hip_wsl_no_roundup(self):
        conf = _conf(torch_version="2.10.0", wsl=True, device="hip")
        for key, val in conf.items():
            assert "roundup" not in (val or ""), (key, val)
            assert "expandable_segments:True" not in (val or ""), (key, val)

    def test_xpu_wsl_no_roundup(self):
        conf = _conf(torch_version="2.10.0", wsl=True, device="xpu")
        for key, val in conf.items():
            assert "roundup" not in (val or ""), (key, val)

    def test_fake_cuda_control_still_fires(self):
        conf = _conf(torch_version="2.10.0", wsl=True, device="cuda")
        assert conf["PYTORCH_ALLOC_CONF"] == ROUNDUP, conf


class TestWslPromotionWithFallbackOptOut:
    # The opt-out skips the roundup strip, so promotion must drop expandable_segments.
    @pytest.mark.parametrize("legacy,expected", [
        ("expandable_segments:True,max_split_size_mb:128", "max_split_size_mb:128"),
        ("expandable_segments:True", None),
    ])
    def test_opt_out_promotion_strips_expandable(self, legacy, expected):
        conf = _conf(torch_version="2.10.0", wsl=True, opt_out=True,
                     preset={"PYTORCH_CUDA_ALLOC_CONF": legacy})
        assert conf["PYTORCH_ALLOC_CONF"] == expected, conf
        assert all("expandable_segments" not in (v or "") for v in conf.values()), conf

    def test_opt_out_docker_wsl_kernel_promotion(self):
        conf = _conf(torch_version="2.10.0", opt_out=True,
                     kernel_release="6.6.87.2-microsoft-standard-WSL2",
                     preset={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:64"})
        assert conf["PYTORCH_ALLOC_CONF"] == "max_split_size_mb:64", conf

    def test_linux_opt_out_promotion_keeps_expandable(self):
        conf = _conf(torch_version="2.10.0", opt_out=True,
                     preset={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:128"})
        assert conf["PYTORCH_ALLOC_CONF"] == "expandable_segments:True,max_split_size_mb:128", conf
