# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ctypes
import json
import os
import sys
import textwrap

import pytest
from _zoo_forkserver import run_python
from test_alloc_conf_platform_matrix import _CHILD, _REPO_ROOT, _WIPE, ROUNDUP

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason = "Linux CUDA allocator matrix")

_FAKE_DRIVER = textwrap.dedent(
    """
    import ctypes, json, os
    CALLS = []
    class FakeDriver:
        def __init__(self, codes, attribute = 1, count = 1):
            self.codes, self.attribute, self.count = codes, attribute, count
        def __getattr__(self, name):
            if not name.startswith("cu"): raise AttributeError(name)
            def call(*args):
                CALLS.append(name)
                if name == "cuMemCreate" and args[2]._obj.handle_types != 1: return 1
                if name == "cuDeviceGetCount": args[0]._obj.value = self.count
                if name == "cuDeviceGetAttribute": args[0]._obj.value = self.attribute
                return self.codes.get(name, 0)
            return call
    """
)

_PRELUDE = _FAKE_DRIVER + textwrap.dedent(
    """
    import torch
    _driver = FakeDriver(json.loads(os.environ.pop("_FAKE_CODES")))
    _real_cdll = ctypes.CDLL
    ctypes.CDLL = lambda name, *a, **k: _driver if name == "libcuda.so.1" else _real_cdll(name, *a, **k)
    _settings = []
    torch._C._accelerator_setAllocatorSettings = _settings.append
    _queued = []
    torch.cuda._lazy_call = _queued.append
    """
)


_CUDA_STARTS = """
_driver.codes.pop("cuDeviceGetCount", None)
# The CUDA 13 kernels of unsloth_zoo_downloads queue a call too.
_queued = [call for call in _queued if call.__module__ == "unsloth_zoo.integrated_device"]
for call in _queued: call()
print("STARTED:" + json.dumps([len(_queued), os.environ.get("PYTORCH_ALLOC_CONF"), _settings]))
"""


def _conf(codes, version = "2.14.0", started = False, **extra):
    env = {k: v for k, v in os.environ.items() if k not in _WIPE and k != "UNSLOTH_FORCE_EXPANDABLE_SEGMENTS"}
    env.update(
        _FAKE_TORCH_VERSION = version, _FAKE_KERNEL_RELEASE = "6.8.0-1021-generic", _FAKE_DEVICE = "cuda",
        _FAKE_CODES = json.dumps(codes), PYTHONPATH = _REPO_ROOT + os.pathsep + env.get("PYTHONPATH", ""),
    )
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("UNSLOTH_ALLOW_CPU", "1")
    env.update(extra)
    child = _PRELUDE + _CHILD + '\nprint("SETTINGS:" + json.dumps(_settings))\n' + (_CUDA_STARTS if started else "")
    proc = run_python(child, env = env, cwd = _REPO_ROOT, timeout = 300)
    found = {}
    for line in proc.stdout.splitlines():
        for tag in ("RESULT:", "SETTINGS:", "STARTED:"):
            if line.startswith(tag): found[tag] = json.loads(line[len(tag):])
    assert len(found) == 2 + started, (proc.stdout + proc.stderr)[-3000:]
    return found["RESULT:"], found["STARTED:" if started else "SETTINGS:"]


@pytest.mark.parametrize("version, key", [("2.8.0", "PYTORCH_CUDA_ALLOC_CONF"), ("2.14.0", "PYTORCH_ALLOC_CONF")])
@pytest.mark.parametrize("call", ["cuMemAddressReserve", "cuMemCreate"])
def test_refused_calls_turn_expandable_segments_off(version, key, call):
    conf, settings = _conf({call: 801}, version)
    assert conf[key] == ROUNDUP, conf
    assert settings == [ROUNDUP + ",expandable_segments:False"]


def test_a_user_value_loses_only_expandable_segments():
    conf, settings = _conf({"cuMemCreate": 801}, PYTORCH_ALLOC_CONF = "expandable_segments:True,max_split_size_mb:128")
    assert conf["PYTORCH_ALLOC_CONF"] == "max_split_size_mb:128", conf
    assert settings == ["max_split_size_mb:128,expandable_segments:False"]


def test_without_the_fallback_it_is_still_off():
    conf, settings = _conf({"cuMemCreate": 801}, UNSLOTH_DISABLE_ALLOC_FALLBACK = "1")
    assert conf["PYTORCH_ALLOC_CONF"] is None, conf
    assert settings == ["expandable_segments:False"]


@pytest.mark.parametrize("codes", [{}, {"cuMemCreate": 2}, {"cuDeviceGetCount": 3}])
def test_working_full_or_unstarted_driver_keeps_expandable_segments(codes):
    conf, settings = _conf(codes)
    assert conf["PYTORCH_ALLOC_CONF"] == "expandable_segments:True", conf
    assert settings == []


@pytest.mark.parametrize("code, value, settings", [
    (801, ROUNDUP, [ROUNDUP + ",expandable_segments:False"]), (0, "expandable_segments:True", []),
])
def test_a_driver_that_starts_after_the_import_is_asked_then(code, value, settings):
    # PYTORCH_NVML_BASED_CUDA_CHECK=1 (vLLM sets it) leaves the driver unstarted at import.
    conf, later = _conf({"cuDeviceGetCount": 3, "cuMemCreate": code}, started = True)
    assert conf["PYTORCH_ALLOC_CONF"] == "expandable_segments:True", conf
    assert later == [1, value, settings]


def test_force_env_wins():
    conf, settings = _conf({"cuMemCreate": 801}, UNSLOTH_FORCE_EXPANDABLE_SEGMENTS = "1")
    assert conf["PYTORCH_ALLOC_CONF"] == "expandable_segments:True", conf
    assert settings == []


@pytest.mark.parametrize(
    "codes, attribute, refused",
    [
        ({}, 1, False),
        ({}, 0, True),
        ({"cuMemAddressReserve": 801}, 1, True),
        ({"cuMemCreate": 801}, 1, True),
        ({"cuMemMap": 801}, 1, True),
        ({"cuMemSetAccess": 801}, 1, True),
        ({"cuMemSetAccess": 201}, 1, False),
        ({"cuDeviceGetCount": 3}, 1, None),
    ],
)
def test_probe_cleans_up_what_it_made(monkeypatch, codes, attribute, refused):
    from unsloth_zoo import integrated_device

    scope = {}
    exec(_FAKE_DRIVER, scope)
    driver = scope["FakeDriver"](codes, attribute)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: driver)
    monkeypatch.delenv(integrated_device.FORCE_ENV, raising = False)
    assert integrated_device.cuda_vmm_refused() is refused
    calls = scope["CALLS"]
    made = lambda name: name in calls and codes.get(name, 0) == 0
    assert calls.count("cuMemAddressFree") == made("cuMemAddressReserve")
    assert calls.count("cuMemRelease") == made("cuMemCreate")
    assert calls.count("cuMemUnmap") == made("cuMemMap")
    assert "cuInit" not in calls
