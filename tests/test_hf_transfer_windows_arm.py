# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tests the import default of HF_HUB_ENABLE_HF_TRANSFER; Windows ARM fails every download."""

from __future__ import annotations

import ast
import os
import sys
import types
from unittest import mock

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_INIT = os.path.join(_REPO_ROOT, "unsloth_zoo", "__init__.py")
_SOURCE = open(_INIT).read()
_TREE = ast.parse(_SOURCE)


def _statements():
    """The detector, the ``_windows_on_arm`` assignment and the enablement ``if``."""
    detect = assign = enable = None
    for node in _TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_detect_windows_on_arm":
            detect = node
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "_windows_on_arm"
                for t in node.targets
            )
        ):
            assign = node
        if isinstance(node, ast.If) and "HF_HUB_ENABLE_HF_TRANSFER" in ast.dump(node):
            enable = node
    assert detect is not None, "_detect_windows_on_arm not found in __init__.py"
    assert assign is not None, "_windows_on_arm assignment not found in __init__.py"
    assert enable is not None, "the hf_transfer enablement block not found"
    return detect, assign, enable


def _fake_ctypes(*, native_machine = None, call_fails = False, api_absent = False):
    """Stand in for ctypes so the IsWow64Process2 path can be driven on Linux."""
    mod = types.ModuleType("ctypes")

    class _UShort:
        def __init__(self, value = 0):
            self.value = value

    def _is_wow64_process2(_handle, _process, native):
        if call_fails:
            return 0
        native.value = native_machine
        return 1

    kernel32 = types.SimpleNamespace(GetCurrentProcess = lambda: 1)
    if not api_absent:
        kernel32.IsWow64Process2 = _is_wow64_process2

    mod.c_ushort = _UShort
    mod.byref = lambda obj: obj
    mod.windll = types.SimpleNamespace(kernel32 = kernel32)
    return mod


def _resolve(
    *, platform_name, machine, environ, offline = False, ctypes_module = None, hf_transfer_installed = True,
    hub_version = "0.34.0", modules = None,
):
    """Execute the enablement logic against a fake platform and return the env."""
    detect, assign, enable = _statements()
    env = dict(environ)
    namespace = {
        "sys": types.SimpleNamespace(platform = platform_name, modules = modules or {}),
        "platform": types.SimpleNamespace(machine = lambda: machine),
        "os": types.SimpleNamespace(environ = env),
        "_offline_env": offline,
        "_hf_transfer_installed": hf_transfer_installed,
    }
    supports_transfer = next(
        node for node in _TREE.body
        if isinstance(node, ast.FunctionDef) and node.name == "_hub_supports_hf_transfer"
    )
    body = [detect, assign, supports_transfer, enable]
    code = compile(ast.Module(body = body, type_ignores = []), _INIT, "exec")
    # The detector does import ctypes at call time, so swapping sys.modules is what lets a Linux box drive the Windows branch.
    patched = {"ctypes": ctypes_module} if ctypes_module is not None else {}
    with mock.patch.dict(sys.modules, patched), mock.patch("importlib.metadata.version", return_value = hub_version):
        if ctypes_module is None:
            sys.modules.pop("ctypes", None)
        exec(code, namespace)
    return env


class TestWindowsOnArm:
    def test_native_arm64_python_leaves_hf_transfer_off(self):
        env = _resolve(platform_name = "win32", machine = "ARM64", environ = {})
        assert "HF_HUB_ENABLE_HF_TRANSFER" not in env

    def test_aarch64_spelling_is_caught_too(self):
        env = _resolve(platform_name = "win32", machine = "aarch64", environ = {})
        assert "HF_HUB_ENABLE_HF_TRANSFER" not in env


class TestEmulatedX64:
    """The default python.org amd64 build on Windows ARM reports AMD64 on Python < 3.12 and the env names no host
    (ARCHITEW6432 is set only for 32-bit), so machine() alone leaves it broken."""

    _ARM64 = 0xAA64  # IMAGE_FILE_MACHINE_ARM64
    _AMD64 = 0x8664  # IMAGE_FILE_MACHINE_AMD64

    def test_native_machine_arm64_is_caught_despite_machine_saying_amd64(self):
        env = _resolve(
            platform_name = "win32",
            machine = "AMD64",
            environ = {},
            ctypes_module = _fake_ctypes(native_machine = self._ARM64),
        )
        assert "HF_HUB_ENABLE_HF_TRANSFER" not in env

    def test_a_real_x64_host_still_gets_hf_transfer(self):
        env = _resolve(
            platform_name = "win32",
            machine = "AMD64",
            environ = {},
            ctypes_module = _fake_ctypes(native_machine = self._AMD64),
        )
        assert env.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"

    def test_a_failed_call_falls_back_to_todays_behaviour(self):
        env = _resolve(
            platform_name = "win32",
            machine = "AMD64",
            environ = {},
            ctypes_module = _fake_ctypes(call_fails = True),
        )
        assert env.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"

    def test_windows_without_the_api_does_not_raise(self):
        # IsWow64Process2 needs Windows 10 1709+; older hosts must not raise at import and keep today's behaviour.
        env = _resolve(
            platform_name = "win32",
            machine = "AMD64",
            environ = {},
            ctypes_module = _fake_ctypes(api_absent = True),
        )
        assert env.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"

    def test_no_ctypes_at_all_does_not_raise(self):
        env = _resolve(platform_name = "win32", machine = "AMD64", environ = {})
        assert env.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"

    def test_a_native_arm64_host_never_reaches_the_api(self):
        # machine() already answers, so the ctypes path is not consulted; a fake reporting AMD64 must not flip the verdict.
        env = _resolve(
            platform_name = "win32",
            machine = "ARM64",
            environ = {},
            ctypes_module = _fake_ctypes(native_machine = self._AMD64),
        )
        assert "HF_HUB_ENABLE_HF_TRANSFER" not in env

    def test_linux_never_touches_the_windows_api(self):
        env = _resolve(
            platform_name = "linux",
            machine = "x86_64",
            environ = {},
            ctypes_module = _fake_ctypes(native_machine = self._ARM64),
        )
        assert env.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"


class TestEveryOtherPlatformIsUnchanged:
    @pytest.mark.parametrize(
        "platform_name,machine",
        [
            ("win32", "AMD64"),
            ("linux", "x86_64"),
            ("linux", "aarch64"),
            ("darwin", "arm64"),
            ("darwin", "x86_64"),
        ],
    )
    def test_hf_transfer_still_enabled(self, platform_name, machine):
        env = _resolve(platform_name = platform_name, machine = machine, environ = {})
        assert env.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"

    def test_x64_windows_stays_enabled_whatever_the_env_says(self):
        # machine() is the only signal; a leftover PROCESSOR_ARCHITEW6432 must not drag an x64 box into the guard.
        env = _resolve(
            platform_name = "win32",
            machine = "AMD64",
            environ = {"PROCESSOR_ARCHITEW6432": "ARM64"},
        )
        assert env.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"


class TestPrecedence:
    def test_an_explicit_choice_is_never_overridden(self):
        # An explicit HF_HUB_ENABLE_HF_TRANSFER set on Windows on ARM is kept; the guard only chooses the default.
        env = _resolve(
            platform_name = "win32",
            machine = "ARM64",
            environ = {"HF_HUB_ENABLE_HF_TRANSFER": "1"},
        )
        assert env["HF_HUB_ENABLE_HF_TRANSFER"] == "1"

    def test_an_explicit_zero_survives_on_x64(self):
        env = _resolve(
            platform_name = "win32",
            machine = "AMD64",
            environ = {"HF_HUB_ENABLE_HF_TRANSFER": "0"},
        )
        assert env["HF_HUB_ENABLE_HF_TRANSFER"] == "0"

    @pytest.mark.parametrize("hub_version", ["1.0.0rc7", "1.0.0", "2.4.0"])
    def test_modern_hub_leaves_hf_transfer_unset(self, hub_version):
        env = _resolve(platform_name = "linux", machine = "x86_64", environ = {}, hub_version = hub_version)
        assert "HF_HUB_ENABLE_HF_TRANSFER" not in env

    def test_offline_still_wins(self):
        env = _resolve(
            platform_name = "linux", machine = "x86_64", environ = {}, offline = True
        )
        assert "HF_HUB_ENABLE_HF_TRANSFER" not in env


class TestWiring:
    def test_the_guard_is_actually_read_by_the_enablement_block(self):
        # Isolated execution proves the logic; this pins that the file's enablement block reads the guard, so the two cannot drift apart.
        _, _, enable = _statements()
        assert "_windows_on_arm" in ast.dump(enable.test)
        assert "_offline_env" in ast.dump(enable.test)

    def test_no_later_statement_re_enables_the_variable(self):
        # Without this, appending os.environ[...] = "1" anywhere below would leave every test green while Windows on ARM is broken again.
        detect, assign, enable = _statements()
        for node in _TREE.body:
            if node in (detect, assign, enable):
                continue
            assert "HF_HUB_ENABLE_HF_TRANSFER" not in ast.dump(node), (
                f"line {node.lineno} of __init__.py also writes the variable"
            )

    def test_the_guard_is_defined_above_the_block_that_reads_it(self):
        # _statements() collects by node type, not source order, so it would happily execute an assignment that really sits below its use.
        detect, assign, enable = _statements()
        assert detect.lineno < assign.lineno < enable.lineno


class TestHfTransferNotInstalled:
    """huggingface_hub < 1.0 refuses every download when HF_HUB_ENABLE_HF_TRANSFER is on without
    hf_transfer (broke a test on transformers 4.57.6); leave the flag off."""

    def test_missing_hf_transfer_leaves_the_flag_off(self):
        env = _resolve(platform_name = "linux", machine = "x86_64", environ = {}, hf_transfer_installed = False)
        assert "HF_HUB_ENABLE_HF_TRANSFER" not in env

    @pytest.mark.parametrize("hub_loaded", [False, True])
    @pytest.mark.parametrize("value", ["1", "true"])
    def test_a_flag_without_the_package_is_turned_off(self, value, hub_loaded):
        constants = types.SimpleNamespace(HF_HUB_ENABLE_HF_TRANSFER = True)
        loaded = {"huggingface_hub.constants": constants} if hub_loaded else {}
        env = _resolve(
            platform_name = "linux", machine = "x86_64", environ = {"HF_HUB_ENABLE_HF_TRANSFER": value},
            hf_transfer_installed = False, modules = loaded,
        )
        assert env["HF_HUB_ENABLE_HF_TRANSFER"] == "0"
        assert constants.HF_HUB_ENABLE_HF_TRANSFER is not hub_loaded

    def test_hub_1_ignores_the_flag_so_it_stays(self):
        env = _resolve(
            platform_name = "linux", machine = "x86_64", environ = {"HF_HUB_ENABLE_HF_TRANSFER": "1"},
            hf_transfer_installed = False, hub_version = "1.0.0",
        )
        assert env["HF_HUB_ENABLE_HF_TRANSFER"] == "1"

    def test_installed_hf_transfer_still_turns_it_on(self):
        env = _resolve(platform_name = "linux", machine = "x86_64", environ = {})
        assert env.get("HF_HUB_ENABLE_HF_TRANSFER") == "1"


def _probe():
    """``_hf_transfer_importable`` from __init__.py, run against the real importlib."""
    import importlib.util

    node = next(
        n for n in _TREE.body if isinstance(n, ast.FunctionDef) and n.name == "_hf_transfer_importable"
    )
    namespace = {"_importlib_util": importlib.util}
    exec(compile(ast.Module(body = [node], type_ignores = []), _INIT, "exec"), namespace)
    return namespace["_hf_transfer_importable"]


def test_a_spec_less_hf_transfer_stub_reads_as_not_installed(monkeypatch):
    # find_spec raises ValueError for a sys.modules entry whose __spec__ is None; importing unsloth_zoo must not fail on such a stub.
    stub = types.ModuleType("hf_transfer")
    stub.__spec__ = None
    monkeypatch.setitem(sys.modules, "hf_transfer", stub)
    assert _probe()() is False


@pytest.mark.parametrize("group", ["dependencies", "core"])
def test_windows_x64_lists_hf_xet_and_hf_transfer_is_gone(group):
    # huggingface_hub 0.x leaves hf-xet out on Windows x64, so without this pin nothing there downloads in parallel.
    tomllib = pytest.importorskip("tomllib")
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    with open(os.path.join(_REPO_ROOT, "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)["project"]
    listed = project["dependencies"] if group == "dependencies" else project["optional-dependencies"][group]
    by_name = {canonicalize_name(r.name): r for r in map(Requirement, listed)}
    assert "hf-transfer" not in by_name
    marker = by_name["hf-xet"].marker
    assert marker.evaluate({"sys_platform": "win32", "platform_machine": "AMD64"})
    assert not marker.evaluate({"sys_platform": "linux", "platform_machine": "x86_64"})
