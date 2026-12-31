# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

import pytest

from unsloth_zoo import llama_cpp

# A stand-in for llama-quantize: like the real one it prints its usage and exits with 1, and refuses flags it does not list.
_QUANTIZER = """\
import os, sys
here, args, listed = os.path.dirname(os.path.abspath(__file__)), sys.argv[1:], {listed}
with open(os.path.join(here, "calls.txt"), "a") as f: f.write(" ".join(args) + "\\n")
if args == ["--help"] or (not listed and "--max-buffer-size" in args):
    print("usage: llama-quantize [--help] [--dry-run]" + (" [--max-buffer-size]" if listed else ""))
    sys.exit(1)
if {fails}:
    print("unknown model architecture: 'new'" if {fails} == 2 else "broken file")
    sys.exit(1)
with open(args[-3], "wb") as f: f.write(b"GGUF")
print("main: quantized")
"""


def _quantizer(folder, listed = True, fails = 0):
    folder.mkdir(exist_ok = True)
    (folder / "fake.py").write_text(_QUANTIZER.format(listed = listed, fails = fails), encoding = "utf-8")
    if os.name == "nt":
        path = folder / "llama-quantize.bat"
        path.write_text(f'@"{sys.executable}" "%~dp0fake.py" %*\r\n', encoding = "utf-8")
    else:
        path = folder / "llama-quantize"
        path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$(dirname "$0")/fake.py" "$@"\n', encoding = "utf-8")
        path.chmod(0o755)
    return str(path)


def _calls(folder):
    return (folder / "calls.txt").read_text(encoding = "utf-8").splitlines()


@pytest.fixture(autouse = True)
def _ask_again():
    llama_cpp._lists_buffer_flag.cache_clear()
    yield
    llama_cpp._lists_buffer_flag.cache_clear()


@pytest.mark.parametrize("listed", [True, False])
def test_the_flag_is_passed_only_to_a_quantizer_that_lists_it(tmp_path, listed, capsys):
    folder, out = tmp_path / "with space", str(tmp_path / "out.gguf")
    quantizer = _quantizer(folder, listed)
    for _ in range(2):
        assert llama_cpp.quantize_gguf("in.gguf", out, "q4_k_m", quantizer, 3) == out
        printed = capsys.readouterr().out
        assert "main: quantized" in printed and "max-buffer-size" not in printed and "usage" not in printed
    run = ("--max-buffer-size 1024 " if listed else "") + f"in.gguf {out} q4_k_m 3"
    assert _calls(folder) == ["--help", run, run]  # asked once


def test_an_updated_quantizer_is_asked_again(tmp_path):
    folder, out = tmp_path / "q", str(tmp_path / "out.gguf")
    llama_cpp.quantize_gguf("in.gguf", out, "q8_0", _quantizer(folder, False), 3, False)
    quantizer = _quantizer(folder, True)
    os.utime(quantizer, (1, 1))
    llama_cpp.quantize_gguf("in.gguf", out, "q8_0", quantizer, 3, False)
    assert [c.startswith("--max-buffer-size 1024 ") for c in _calls(folder) if c != "--help"] == [False, True]


@pytest.mark.parametrize("old, new", [(True, False), (False, True)])
def test_a_newer_quantizer_gets_its_own_arguments(tmp_path, monkeypatch, old, new):
    first, second, out = tmp_path / "old", tmp_path / "new", str(tmp_path / "out.gguf")
    newer = _quantizer(second, new)
    monkeypatch.setattr(llama_cpp, "_newer_quantizer", lambda location: newer)
    llama_cpp.quantize_gguf("in.gguf", out, "q4_k_m", _quantizer(first, old, fails = 2), 3, False)
    for folder, listed in ((first, old), (second, new)):
        assert [c.startswith("--max-buffer-size 1024 ") for c in _calls(folder) if c != "--help"] == [listed]


def test_a_failure_reads_as_before(tmp_path):
    with pytest.raises(RuntimeError, match = "Failed to quantize in.gguf to q4_k_m") as error:
        llama_cpp.quantize_gguf("in.gguf", str(tmp_path / "out.gguf"), "q4_k_m", _quantizer(tmp_path / "q", fails = 1), 3, False)
    assert "broken file" in str(error.value) and "usage" not in str(error.value)


def test_a_quantizer_that_cannot_be_asked_runs_as_before(tmp_path, monkeypatch):
    def fails(*args, **kwargs): raise llama_cpp.subprocess.TimeoutExpired("llama-quantize", 60)
    quantizer = _quantizer(tmp_path / "q")
    assert llama_cpp._quantize_buffer_arguments(str(tmp_path / "none")) == ""
    monkeypatch.setattr(llama_cpp.subprocess, "run", fails)
    assert llama_cpp._quantize_buffer_arguments(quantizer) == ""
