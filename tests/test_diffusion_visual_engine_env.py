# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

import os

from unsloth_zoo.diffusion_studio import visual_engine as V


def test_linux_prepends_nvidia_wheels_and_excludes_torch_lib(monkeypatch):
    monkeypatch.setattr(V, "_bundled_cuda_lib_dirs", lambda: ["/wheel/nvidia/cu13/lib"])
    monkeypatch.setattr(V, "_torch_cuda_lib_dir", lambda: "/py/torch/lib")
    env = V._build_subprocess_env(
        "/opt/dg/llama-diffusion-gemma-visual-server",
        gpu = "3", maxtok = 4096,
        base_env = {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/sys/cuda"},
        os_name = "posix",
    )
    ld = env["LD_LIBRARY_PATH"].split(os.pathsep)
    assert ld[0] == "/opt/dg"
    assert "/wheel/nvidia/cu13/lib" in ld
    assert ld[-1] == "/sys/cuda"
    assert all("torch" not in p for p in ld)
    assert env["PATH"] == "/usr/bin"
    assert env["CUDA_VISIBLE_DEVICES"] == "3"
    assert env["NGL"] == "99"
    assert env["MAXTOK"] == "4096"


def test_explicit_ngl_is_forwarded():
    env = V._build_subprocess_env(
        "/dg/srv", gpu = "0", maxtok = 0, ngl = 8,
        base_env = {"PATH": "/usr/bin"}, os_name = "posix",
    )
    assert env["NGL"] == "8"


def test_ngl_zero_is_not_treated_as_unset():
    """0 means CPU-only, not unset."""
    env = V._build_subprocess_env(
        "/dg/srv", ngl = 0, base_env = {"PATH": "/usr/bin"}, os_name = "posix",
    )
    assert env["NGL"] == "0"


def test_env_ngl_is_honoured_when_caller_passes_none():
    env = V._build_subprocess_env(
        "/dg/srv", base_env = {"PATH": "/usr/bin", "NGL": "12"}, os_name = "posix",
    )
    assert env["NGL"] == "12"


def test_explicit_ngl_beats_env():
    env = V._build_subprocess_env(
        "/dg/srv", ngl = 4, base_env = {"PATH": "/usr/bin", "NGL": "99"}, os_name = "posix",
    )
    assert env["NGL"] == "4"


def test_garbage_env_ngl_falls_back_to_default():
    env = V._build_subprocess_env(
        "/dg/srv", base_env = {"PATH": "/usr/bin", "NGL": "all"}, os_name = "posix",
    )
    assert env["NGL"] == "99"


# Paths are colon-free because on Linux a ':' pathsep would split a Windows drive letter.
def test_windows_prepends_torch_lib_to_path_only(monkeypatch):
    monkeypatch.setattr(V, "_bundled_cuda_lib_dirs", lambda: ["/wheel/nvidia/cu13/lib"])
    monkeypatch.setattr(V, "_torch_cuda_lib_dir", lambda: "/py/torch/lib")
    env = V._build_subprocess_env(
        "/dg/llama-diffusion-gemma-visual-server.exe",
        gpu = "0", maxtok = 0,
        base_env = {"PATH": "/winpath"},
        os_name = "nt",
    )
    assert env["PATH"].startswith("/py/torch/lib" + os.pathsep)
    assert "/wheel/nvidia/cu13/lib" not in env.get("LD_LIBRARY_PATH", "")
    assert env["MAXTOK"] == "0"


def test_windows_without_torch_cudart_leaves_path_untouched(monkeypatch):
    monkeypatch.setattr(V, "_torch_cuda_lib_dir", lambda: None)
    env = V._build_subprocess_env(
        "/dg/srv.exe", base_env = {"PATH": "/winpath"}, os_name = "nt",
    )
    assert env["PATH"] == "/winpath"


def test_bundled_cuda_lib_dirs_finds_nvidia_next_to_install(tmp_path, monkeypatch):
    fake_file = tmp_path / "unsloth_zoo" / "diffusion_studio" / "visual_engine.py"
    fake_file.parent.mkdir(parents = True)
    fake_file.write_text("")
    for pkg in ("cu13", "cudnn"):
        (tmp_path / "nvidia" / pkg / "lib").mkdir(parents = True)
    monkeypatch.setattr(V, "__file__", str(fake_file))
    dirs = V._bundled_cuda_lib_dirs()
    assert str(tmp_path / "nvidia" / "cu13" / "lib") in dirs
    assert str(tmp_path / "nvidia" / "cudnn" / "lib") in dirs
    assert all("torch" not in d for d in dirs)
