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

"""llama.cpp source builds configure llama-server without its web UI (-DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF)
unless UNSLOTH_LLAMA_CPP_NO_UI=0 opts in. An opted-in build whose UI asset download fails (offline, firewall, HF outage)
retries once without it instead of failing. Most tests below opt in to exercise that retry."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest


def _load(name, rel):
    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(name, repo_root / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


llama_cpp = _load("llama_cpp_under_test_ui_fallback", "unsloth_zoo/llama_cpp.py")

NO_UI = ("-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF")

# Captured from a staging "llama.cpp build + smoke" failure.
UI_FAILURE_MAKE = (
    '-- UI: download dist.tar.gz.sha256 from b12372 failed: "HTTP response code said error"\n'
    "CMake Error at /tmp/llama.cpp/scripts/ui-assets.cmake:137 (message):\n"
    "  UI: no assets available\n"
    "make[2]: *** [tools/ui/CMakeFiles/llama-ui-assets.dir/build.make:70: tools/ui/CMakeFiles/llama-ui-assets] Error 1\n"
)
UI_FAILURE_MSBUILD = (
    'C:\\Program Files\\Microsoft Visual Studio\\2022\\BuildTools\\MSBuild\\Microsoft\\VC\\v170\\Microsoft.CppCommon.targets(254,5): '
    'error MSB8066: Custom build for \'...\' exited with code 1. [C:\\llama.cpp\\build\\tools\\ui\\llama-ui-assets.vcxproj]\n'
)
COMPILE_FAILURE = (
    '-- UI: download dist.tar.gz.sha256 from b12372 failed: "HTTP response code said error"\n'
    "src/llama.cpp:12:5: error: 'foo' was not declared in this scope\n"
    "make[2]: *** [src/CMakeFiles/llama.dir/build.make:76: src/CMakeFiles/llama.dir/llama.cpp.o] Error 1\n"
)


def _is_configure(c):
    return (c[0] if isinstance(c, list) else c.split()[0]) == "cmake" and "--build" not in c


def _is_build(c):
    return "--build" in c


def _prepare(monkeypatch, tmp_path, windows, gpu_support = False):
    folder = tmp_path / "llama.cpp"
    for d in ("src", "ggml", "common"):
        (folder / d).mkdir(parents = True)
    calls = {"check": 0}

    def fake_check(llama_cpp_folder = None):
        calls["check"] += 1
        if calls["check"] == 1:
            raise RuntimeError("no binaries yet")
        return str(folder / "llama-quantize"), str(folder / "convert_hf_to_gguf.py")

    monkeypatch.setattr(llama_cpp, "IS_WINDOWS", windows)
    monkeypatch.setattr(llama_cpp, "check_llama_cpp", fake_check)
    monkeypatch.setattr(llama_cpp, "_auto_install_enabled", lambda: True)
    monkeypatch.setattr(llama_cpp, "_maybe_install_llama_cpp_prebuilt", lambda *a, **k: None)
    monkeypatch.setattr(llama_cpp, "check_build_requirements", lambda: ([], "debian"))
    monkeypatch.setattr(llama_cpp, "do_we_need_sudo", lambda system_type = None: False)
    monkeypatch.setattr(llama_cpp, "check_pip", lambda: "pip")
    monkeypatch.setattr(llama_cpp, "_is_cmake_only_llama_cpp", lambda folder: True)
    monkeypatch.setattr(llama_cpp, "_find_lib_path", lambda name: None)
    monkeypatch.setattr(llama_cpp, "_find_visual_studio", lambda: ("Visual Studio 17 2022", None))
    monkeypatch.setattr(llama_cpp, "_find_openssl_root", lambda: None)
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_NO_UI", "0")
    return folder


def _run(monkeypatch, tmp_path, windows, failures, gpu_support = False, gpu_flags = None):
    """failures: outputs for successive cmake --build calls (None = success); every call is recorded."""
    folder = _prepare(monkeypatch, tmp_path, windows, gpu_support)
    if gpu_flags is not None:
        monkeypatch.setattr(llama_cpp, "_gpu_cmake_flags", lambda support: list(gpu_flags))
    commands = []
    failures = list(failures)

    def outcome(cmd):
        commands.append(cmd)
        if _is_build(cmd) and failures:
            return failures.pop(0)
        return None

    def fake_try_execute(command, *a, **k):
        out = outcome(command)
        if out is not None:
            raise RuntimeError(f"[FAIL] Command `{command}` failed with exit code 2\nstdout: {out}\n")
        return ""

    def fake_run(argv, **k):
        out = outcome(argv)
        return types.SimpleNamespace(returncode = 1 if out is not None else 0, stdout = out or "", stderr = "")

    monkeypatch.setattr(llama_cpp, "try_execute", fake_try_execute)
    monkeypatch.setattr(llama_cpp.subprocess, "run", fake_run)
    error = None
    try:
        llama_cpp.install_llama_cpp(llama_cpp_folder = str(folder), gpu_support = gpu_support)
    except RuntimeError as e:
        error = e
    configures = [c for c in commands if _is_configure(c)]
    builds = [c for c in commands if _is_build(c)]
    return error, configures, builds


def _has_no_ui(cmd):
    return all(flag in cmd for flag in NO_UI)


@pytest.mark.parametrize("windows, failure", [(False, UI_FAILURE_MAKE), (True, UI_FAILURE_MSBUILD), (True, UI_FAILURE_MAKE)])
def test_ui_asset_failure_retries_once_without_ui(monkeypatch, tmp_path, capsys, windows, failure):
    error, configures, builds = _run(monkeypatch, tmp_path, windows, [failure])
    assert error is None, error
    assert len(configures) == 2 and len(builds) == 2
    assert not any(flag in configures[0] for flag in NO_UI)  # default build keeps the embedded UI
    assert _has_no_ui(configures[1])
    assert "llama-server is built without its web UI" in capsys.readouterr().out


def test_retry_keeps_gpu_flags(monkeypatch, tmp_path):
    hip = ["-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1100"]
    error, configures, _ = _run(monkeypatch, tmp_path, False, [UI_FAILURE_MAKE], gpu_support = True, gpu_flags = hip)
    assert error is None, error
    assert all(f in configures[1] for f in hip) and _has_no_ui(configures[1])


@pytest.mark.parametrize("windows", [False, True])
def test_non_ui_failure_does_not_retry(monkeypatch, tmp_path, capsys, windows):
    error, configures, builds = _run(monkeypatch, tmp_path, windows, [COMPILE_FAILURE])
    assert error is not None and "FAILED building llama.cpp" in str(error)
    assert len(configures) == 1 and len(builds) == 1
    assert not any(flag in configures[0] for flag in NO_UI)
    assert "without its web UI" not in capsys.readouterr().out


@pytest.mark.parametrize("windows", [False, True])
def test_retry_happens_only_once(monkeypatch, tmp_path, windows):
    error, configures, builds = _run(monkeypatch, tmp_path, windows, [UI_FAILURE_MAKE, UI_FAILURE_MAKE])
    assert error is not None
    assert len(configures) == 2 and len(builds) == 2


@pytest.mark.parametrize("windows", [False, True])
def test_env_var_disables_ui_up_front(monkeypatch, tmp_path, capsys, windows):
    folder = _prepare(monkeypatch, tmp_path, windows)
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_NO_UI", "1")
    commands = []
    monkeypatch.setattr(llama_cpp, "try_execute", lambda command, *a, **k: commands.append(command) or "")
    monkeypatch.setattr(
        llama_cpp.subprocess, "run",
        lambda argv, **k: commands.append(argv) or types.SimpleNamespace(returncode = 0, stdout = "", stderr = ""),
    )
    llama_cpp.install_llama_cpp(llama_cpp_folder = str(folder), gpu_support = False)
    configures = [c for c in commands if _is_configure(c)]
    assert len(configures) == 1 and _has_no_ui(configures[0])
    assert "UNSLOTH_LLAMA_CPP_NO_UI=1 is set" in capsys.readouterr().out


def test_opting_in_keeps_the_ui(monkeypatch, tmp_path):
    error, configures, _ = _run(monkeypatch, tmp_path, False, [])
    assert error is None
    assert len(configures) == 1 and not any(flag in configures[0] for flag in NO_UI)


@pytest.mark.parametrize("windows", [False, True])
def test_default_build_has_no_ui(monkeypatch, tmp_path, capsys, windows):
    folder = _prepare(monkeypatch, tmp_path, windows)
    monkeypatch.delenv("UNSLOTH_LLAMA_CPP_NO_UI", raising = False)
    commands = []
    monkeypatch.setattr(llama_cpp, "try_execute", lambda command, *a, **k: commands.append(command) or "")
    monkeypatch.setattr(
        llama_cpp.subprocess, "run",
        lambda argv, **k: commands.append(argv) or types.SimpleNamespace(returncode = 0, stdout = "", stderr = ""),
    )
    llama_cpp.install_llama_cpp(llama_cpp_folder = str(folder), gpu_support = False)
    configures = [c for c in commands if _is_configure(c)]
    assert len(configures) == 1 and _has_no_ui(configures[0])
    out = capsys.readouterr().out
    assert "UNSLOTH_LLAMA_CPP_NO_UI=0 to keep it" in out and "=1 is set" not in out


@pytest.mark.parametrize("value, no_ui", [
    ("", True), ("1", True), ("yes", True), ("junk", True),
    ("0", False), ("false", False), (" OFF ", False), ("no", False),
])
def test_no_ui_env_values(monkeypatch, value, no_ui):
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_NO_UI", value)
    assert llama_cpp._llama_cpp_no_ui_requested() is no_ui


@pytest.mark.parametrize("text, expected", [
    (UI_FAILURE_MAKE, True),
    (UI_FAILURE_MSBUILD, True),
    ("FAILED: tools/ui/CMakeFiles/llama-ui-assets /b/tools/ui/CMakeFiles/llama-ui-assets\n", True),
    ("CMake Error at C:/llama.cpp/scripts/ui-assets.cmake:156 (message):\n", True),
    (COMPILE_FAILURE, False),
    ('-- UI: download dist.tar.gz from latest failed: "Timeout was reached"\n', False),
    ("[ 50%] Built target llama-ui-assets\n", False),
    ("", False),
])
def test_ui_failure_detection(text, expected):
    assert llama_cpp._is_llama_cpp_ui_failure(text) is expected


@pytest.mark.parametrize("env, failures, ok, n_configures", [
    ("0", [UI_FAILURE_MAKE], True, 2), ("0", [COMPILE_FAILURE], False, 1), (None, [], True, 1),
])
def test_macos_mlx_build_retries_without_ui(monkeypatch, tmp_path, env, failures, ok, n_configures):
    """The Apple Silicon (MLX) llama.cpp build in mlx/utils.py has no UI by default, and an opted-in one gets the same retry."""
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()
    import subprocess
    import unsloth_zoo.mlx.utils as mutils

    folder = tmp_path / "llama.cpp"
    folder.mkdir()
    (folder / "CMakeLists.txt").write_text("")
    if env is None:
        monkeypatch.delenv("UNSLOTH_LLAMA_CPP_NO_UI", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_LLAMA_CPP_NO_UI", env)
    commands, failures = [], list(failures)

    def fake_run(cmd, check = False, **k):
        commands.append(cmd)
        if _is_build(cmd) and failures:
            raise subprocess.CalledProcessError(2, cmd, output = failures.pop(0), stderr = "")
        return types.SimpleNamespace(returncode = 0, stdout = "", stderr = "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    if ok:
        mutils._install_llama_cpp_macos(str(folder))
    else:
        with pytest.raises(RuntimeError):
            mutils._install_llama_cpp_macos(str(folder))
    configures = [c for c in commands if c[0] == "cmake" and "--build" not in c]
    assert len(configures) == n_configures
    if env is None:
        assert _has_no_ui(configures[0]) and "-DGGML_METAL=ON" in configures[0]
        return
    assert not any(flag in configures[0] for flag in NO_UI)
    if ok:
        assert _has_no_ui(configures[1]) and "-DGGML_METAL=ON" in configures[1]


def test_webui_era_tree_gets_webui_flags(monkeypatch, tmp_path):
    """Trees between the HF bucket download (#22937) and the UI rename (#23064) name the options LLAMA_*_WEBUI."""
    folder = _prepare(monkeypatch, tmp_path, False)
    (folder / "CMakeLists.txt").write_text(
        'option(LLAMA_BUILD_WEBUI "llama: build the embedded Web UI for server" ON)\n'
        'option(LLAMA_USE_PREBUILT_WEBUI "llama: use prebuilt WebUI from HF Bucket when available" ON)\n'
    )
    failure = "CMake Error at /x/llama.cpp/scripts/webui-download.cmake:40 (message):\n"
    commands, failures = [], [failure]

    def fake_try_execute(command, *a, **k):
        commands.append(command)
        if _is_build(command) and failures:
            raise RuntimeError(failures.pop(0))
        return ""

    monkeypatch.setattr(llama_cpp, "try_execute", fake_try_execute)
    llama_cpp.install_llama_cpp(llama_cpp_folder = str(folder), gpu_support = False)
    configures = [c for c in commands if _is_configure(c)]
    assert len(configures) == 2
    assert "-DLLAMA_USE_PREBUILT_WEBUI=OFF" in configures[1] and "-DLLAMA_BUILD_WEBUI=OFF" in configures[1]
    assert "-DLLAMA_USE_PREBUILT_UI=OFF" not in configures[1]


def test_current_tree_gets_ui_flags(tmp_path):
    (tmp_path / "CMakeLists.txt").write_text('option(LLAMA_USE_PREBUILT_UI "llama: use prebuilt UI" ON)\n')
    assert llama_cpp._llama_cpp_no_ui_flags(str(tmp_path)) == list(NO_UI)
    assert llama_cpp._llama_cpp_no_ui_flags(str(tmp_path / "missing")) == list(NO_UI)
