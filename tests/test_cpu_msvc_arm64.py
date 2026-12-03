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

"""Inductor on Windows on Arm needs the ARM64 MSVC (bin\\HostARM64\\ARM64, or the x64-hosted bin\\HostX64\\arm64
cross compiler): the x64 compiler that vcvars64.bat puts on PATH builds objects an ARM64 Python cannot link
(LNK4272 / LNK2019 / LNK1120), so CPU torch.compile was unavailable there."""

import os
import platform
import shutil
import subprocess
import sys
import sysconfig

import pytest


class _Run:
    """Records vswhere / vcvars calls; each vcvars call answers with the bin dir that target would put on PATH."""

    def __init__(self, install, msvc_bin, fail = ()):
        self.install, self.msvc_bin, self.fail = install, msvc_bin, fail
        self.components, self.calls, self.envs = [], [], []

    def __call__(self, args, **kwargs):
        if isinstance(args, list):  # vswhere
            self.components.append(args[args.index("-requires") + 1])
            return subprocess.CompletedProcess(args, 0, stdout = self.install + "\n")
        self.calls.append(args)
        self.envs.append(kwargs.get("env"))
        target = "x64"
        for name, folder in (("x64_arm64", os.path.join("HostX64", "arm64")), (" arm64", os.path.join("HostARM64", "ARM64"))):
            if name in args:
                target = folder
                break
        else:
            target = os.path.join("HostX64", "x64")
        if any(name in args for name in self.fail):
            return subprocess.CompletedProcess(args, 1, stdout = b"")
        out = f"PATH={os.path.join(self.msvc_bin, target)}\r\nINCLUDE=inc\r\nLIB=lib\r\n".encode("utf-16-le")
        return subprocess.CompletedProcess(args, 0, stdout = out)


def _setup(tmp_path, monkeypatch, machine, cl_on_path = None, fail = ()):
    from unsloth_zoo.cpu import loader
    root = tmp_path / "pf86"
    (root / "Microsoft Visual Studio" / "Installer").mkdir(parents = True)
    (root / "Microsoft Visual Studio" / "Installer" / "vswhere.exe").write_text("")
    install = tmp_path / "vs"
    build = install / "VC" / "Auxiliary" / "Build"
    build.mkdir(parents = True)
    for bat in ("vcvarsall.bat", "vcvars64.bat"):
        (build / bat).write_text("")
    msvc_bin = str(tmp_path / "msvc" / "bin")
    monkeypatch.setenv("ProgramFiles(x86)", str(root))
    for key in ("PATH", "INCLUDE", "LIB", "LIBPATH"):
        monkeypatch.setenv(key, os.environ.get(key, ""))
    from unsloth_zoo.cpu import runtime
    if machine is not None:
        monkeypatch.setattr(runtime, "cpu_machine", lambda: machine.lower())
    run = _Run(str(install), msvc_bin, fail)
    monkeypatch.setattr(subprocess, "run", run)

    def which(name, path = None):
        if name != "cl":
            return None
        if path is None:
            if cl_on_path is not None:
                return cl_on_path
            path = os.environ.get("PATH", "")
            if not path.startswith(msvc_bin):
                return None
        return os.path.join(path.split(os.pathsep)[0], "cl.exe")

    monkeypatch.setattr(shutil, "which", which)
    return loader, run


def test_arm64_loads_the_native_arm64_compiler(tmp_path, monkeypatch):
    loader, run = _setup(tmp_path, monkeypatch, "ARM64")
    assert loader._load_msvc_environment() is True
    assert run.components == ["Microsoft.VisualStudio.Component.VC.Tools.ARM64"]
    assert len(run.calls) == 1 and "vcvarsall.bat" in run.calls[0] and run.calls[0].split('"')[3].strip().startswith("arm64")
    assert os.environ["PATH"].endswith(os.path.join("HostARM64", "ARM64"))


def test_arm64_falls_back_to_the_x64_hosted_arm64_cross_compiler(tmp_path, monkeypatch):
    loader, run = _setup(tmp_path, monkeypatch, "ARM64", fail = (" arm64 ",))
    assert loader._load_msvc_environment() is True
    assert len(run.calls) == 2 and "x64_arm64" in run.calls[1]
    assert os.environ["PATH"].endswith(os.path.join("HostX64", "arm64"))


def test_arm64_ignores_an_x64_compiler_already_on_path(tmp_path, monkeypatch):
    x64 = os.path.join("C:", "VS", "bin", "HostX64", "x64", "cl.exe")
    loader, run = _setup(tmp_path, monkeypatch, "ARM64", cl_on_path = x64)
    assert loader._load_msvc_environment() is True
    assert run.calls and os.environ["PATH"].endswith(os.path.join("HostARM64", "ARM64"))


def test_x64_keeps_vcvars64_and_a_cl_on_path(tmp_path, monkeypatch):
    loader, run = _setup(tmp_path, monkeypatch, "AMD64")
    assert loader._load_msvc_environment() is True
    assert run.components == ["Microsoft.VisualStudio.Component.VC.Tools.x86.x64"]
    assert len(run.calls) == 1 and "vcvars64.bat" in run.calls[0]
    assert os.environ["PATH"].endswith(os.path.join("HostX64", "x64"))
    x64 = os.path.join("C:", "VS", "bin", "HostX64", "x64", "cl.exe")
    loader, run = _setup(tmp_path / "again", monkeypatch, "AMD64", cl_on_path = x64)
    assert loader._load_msvc_environment() is True and run.calls == []


def test_emulated_x64_python_on_arm_keeps_the_x64_compiler(tmp_path, monkeypatch):
    # platform.machine() names the physical CPU; the interpreter's build tag decides the compiler.
    from unsloth_zoo.cpu import runtime
    loader, run = _setup(tmp_path, monkeypatch, None)
    monkeypatch.setattr(platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(sysconfig, "get_platform", lambda: "win-amd64")
    monkeypatch.setattr(sys, "platform", "win32")
    runtime.cpu_machine.cache_clear()
    try:
        assert loader._load_msvc_environment() is True
    finally:
        monkeypatch.undo()
        runtime.cpu_machine.cache_clear()
    assert run.components == ["Microsoft.VisualStudio.Component.VC.Tools.x86.x64"]
    assert len(run.calls) == 1 and "vcvars64.bat" in run.calls[0]


@pytest.mark.skipif(sysconfig.get_platform() != "win-arm64",
                    reason = "a real Windows on Arm host only")
def test_windows_on_arm_compiles_a_cpu_kernel():
    from unsloth_zoo.cpu import loader
    root = os.environ.get("ProgramFiles(x86)") or r"C:\Program Files (x86)"
    vswhere = os.path.join(root, "Microsoft Visual Studio", "Installer", "vswhere.exe")
    found = subprocess.run([vswhere, "-latest", "-products", "*", "-requires",
                            "Microsoft.VisualStudio.Component.VC.Tools.ARM64", "-property", "installationPath"],
                           capture_output = True, text = True).stdout.strip() if os.path.isfile(vswhere) else ""
    if not found:
        pytest.skip("no Visual Studio with the ARM64 C++ tools")
    assert loader._load_msvc_environment() is True
    cl = shutil.which("cl")
    assert cl and os.path.basename(os.path.dirname(cl)).lower() == "arm64", cl
    assert loader._cpu_compile_unavailable() is None


@pytest.mark.parametrize("machine", ["ARM64", "AMD64"])
def test_vcvars_runs_without_vs_telemetry(tmp_path, monkeypatch, machine):
    # vcvarsall starts vctip.exe (telemetry), which outlives cmd holding the inherited stdout / stderr handles: our
    # captured pipes and any launcher's piped output stay open after Python exits (Start-Process -Wait hung).
    monkeypatch.delenv("VSCMD_SKIP_SENDTELEMETRY", raising = False)
    loader, run = _setup(tmp_path, monkeypatch, machine)
    assert loader._load_msvc_environment() is True
    assert run.calls and all(env is not None and env.get("VSCMD_SKIP_SENDTELEMETRY") == "1" for env in run.envs)
    assert run.envs[0]["ProgramFiles(x86)"] == os.environ["ProgramFiles(x86)"]  # the rest of the environment kept
    assert "VSCMD_SKIP_SENDTELEMETRY" not in os.environ


def test_stochastic_rounding_vcvars_runs_without_vs_telemetry(tmp_path, monkeypatch):
    from unsloth_zoo.cpu import stochastic_rounding_native as native
    monkeypatch.delenv("VSCMD_SKIP_SENDTELEMETRY", raising = False)
    _, run = _setup(tmp_path, monkeypatch, "AMD64")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")

    def text_run(args, **kwargs):
        done = run(args, **kwargs)
        if isinstance(args, str):
            done.stdout = done.stdout.decode("utf-16-le")
        return done

    monkeypatch.setattr(subprocess, "run", text_run)
    native._msvc_env.cache_clear()
    try:
        assert native._msvc_env() is not None
    finally:
        native._msvc_env.cache_clear()
    assert len(run.envs) == 1 and run.envs[0]["VSCMD_SKIP_SENDTELEMETRY"] == "1"
