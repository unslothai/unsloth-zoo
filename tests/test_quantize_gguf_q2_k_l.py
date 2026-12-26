# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace


def _load_llama_cpp_module():
    repo_root = Path(__file__).resolve().parents[1]
    module_path = repo_root / "unsloth_zoo" / "llama_cpp.py"
    spec = importlib.util.spec_from_file_location("llama_cpp_under_test", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _install_fake_subprocess_run(monkeypatch, llama_cpp):

    captured: dict[str, object] = {}

    def fake_run(cmd, *args, **kwargs):
        captured["cmd"] = cmd
        captured["args"] = args
        captured["kwargs"] = kwargs
        return SimpleNamespace(stdout="ok", returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(llama_cpp.subprocess, "run", fake_run)
    return captured


def _stub_output_exists(monkeypatch):

    monkeypatch.setattr(Path, "exists", lambda self: True)
    monkeypatch.setattr(Path, "stat", lambda self: SimpleNamespace(st_size=4096))


def test_q2_k_l_expands_to_q2_k_with_dynamic_recipe(monkeypatch):  # noqa: D401
    llama_cpp = _load_llama_cpp_module()
    captured = _install_fake_subprocess_run(monkeypatch, llama_cpp)
    _stub_output_exists(monkeypatch)

    llama_cpp.quantize_gguf(
        input_gguf="/tmp/in.gguf",
        output_gguf="/tmp/out.gguf",
        quant_type="q2_k_l",
        quantizer_location="/usr/bin/llama-quantize",
        n_threads=4,
        print_output=False,
    )

    cmd = captured["cmd"]
    assert isinstance(cmd, str), f"command should be a shell string (existing convention); got {type(cmd)!r}"
    assert "q2_k_l" not in cmd, f"q2_k_l leaked into llama-quantize command: {cmd!r}"
    assert " q2_k " in cmd, f"q2_k token missing: {cmd!r}"
    assert "--output-tensor-type Q6_K" in cmd, f"--output-tensor-type Q6_K missing: {cmd!r}"
    assert "--token-embedding-type Q6_K" in cmd, f"--token-embedding-type Q6_K missing: {cmd!r}"
    assert '--tensor-type "\\.ffn_down_exps=Q3_K"' in cmd, (
        f'--tensor-type "\\.ffn_down_exps=Q3_K" missing: {cmd!r}'
    )
    assert '--tensor-type "\\.ffn_down=Q3_K"' in cmd, (
        f'--tensor-type "\\.ffn_down=Q3_K" missing: {cmd!r}'
    )
    # llama-quantize parses option flags before the positional model paths.
    first_tt = cmd.index('--tensor-type "\\.ffn_down_exps=Q3_K"')
    assert first_tt < cmd.index("/tmp/in.gguf"), (
        f"--tensor-type must precede positional args: {cmd!r}"
    )
    assert "/tmp/in.gguf" in cmd
    assert "/tmp/out.gguf" in cmd
    assert " 4" in cmd, f"n_threads missing: {cmd!r}"


def test_q2_k_l_ffn_down_pattern_order_is_specific_first(monkeypatch):
    """llama-quantize --tensor-type is first match wins (src/llama-quant.cpp), so ffn_down_exps goes first."""

    llama_cpp = _load_llama_cpp_module()
    captured = _install_fake_subprocess_run(monkeypatch, llama_cpp)
    _stub_output_exists(monkeypatch)

    llama_cpp.quantize_gguf(
        input_gguf="/tmp/in.gguf",
        output_gguf="/tmp/out.gguf",
        quant_type="q2_k_l",
        quantizer_location="/usr/bin/llama-quantize",
        n_threads=4,
        print_output=False,
    )

    cmd = captured["cmd"]
    moe_idx = cmd.index('--tensor-type "\\.ffn_down_exps=Q3_K"')
    dense_idx = cmd.index('--tensor-type "\\.ffn_down=Q3_K"')
    assert moe_idx < dense_idx, (
        f"MoE pattern must come first (first-match-wins): {cmd!r}"
    )
    assert "blk." not in cmd, f"per-layer enumeration leaked into command: {cmd!r}"


def test_q2_k_l_is_case_insensitive(monkeypatch):

    llama_cpp = _load_llama_cpp_module()
    captured = _install_fake_subprocess_run(monkeypatch, llama_cpp)
    _stub_output_exists(monkeypatch)

    for variant in ("Q2_K_L", "q2_K_L", "  q2_k_l  "):
        captured.clear()
        llama_cpp.quantize_gguf(
            input_gguf="/tmp/in.gguf",
            output_gguf="/tmp/out.gguf",
            quant_type=variant,
            quantizer_location="/usr/bin/llama-quantize",
            n_threads=4,
            print_output=False,
        )
        cmd = captured["cmd"]
        assert " q2_k " in cmd, f"variant {variant!r}: expansion missing: {cmd!r}"
        assert "--output-tensor-type Q6_K" in cmd
        assert "--token-embedding-type Q6_K" in cmd
        assert '--tensor-type "\\.ffn_down_exps=Q3_K"' in cmd
        assert '--tensor-type "\\.ffn_down=Q3_K"' in cmd


def test_other_quant_types_are_untouched(monkeypatch):

    llama_cpp = _load_llama_cpp_module()
    captured = _install_fake_subprocess_run(monkeypatch, llama_cpp)
    _stub_output_exists(monkeypatch)

    for ftype in (
        "q2_k", "q3_k_s", "q3_k_m", "q3_k_l",  # q3_k_l is a real ftype, NOT a preset
        "q4_0", "q4_1", "q4_k_s", "q4_k_m",
        "q5_0", "q5_1", "q5_k_s", "q5_k_m",
        "q6_k", "q8_0", "bf16", "f16", "f32",
    ):
        captured.clear()
        llama_cpp.quantize_gguf(
            input_gguf="/tmp/in.gguf",
            output_gguf="/tmp/out.gguf",
            quant_type=ftype,
            quantizer_location="/usr/bin/llama-quantize",
            n_threads=4,
            print_output=False,
        )
        cmd = captured["cmd"]
        assert f" {ftype} " in cmd, f"ftype {ftype!r} not preserved: {cmd!r}"
        assert "--output-tensor-type" not in cmd, (
            f"ftype {ftype!r} accidentally picked up preset flags: {cmd!r}"
        )
        assert "--token-embedding-type" not in cmd, (
            f"ftype {ftype!r} accidentally picked up preset flags: {cmd!r}"
        )
        assert "--tensor-type" not in cmd, (
            f"ftype {ftype!r} accidentally picked up tensor-type override: {cmd!r}"
        )


def test_q2_k_l_print_output_path_logs_preset_expansion(capsys, monkeypatch):

    llama_cpp = _load_llama_cpp_module()
    _install_fake_subprocess_run(monkeypatch, llama_cpp)
    _stub_output_exists(monkeypatch)

    llama_cpp.quantize_gguf(
        input_gguf="/tmp/in.gguf",
        output_gguf="/tmp/out.gguf",
        quant_type="q2_k_l",
        quantizer_location="/usr/bin/llama-quantize",
        n_threads=4,
        print_output=True,
    )

    out = capsys.readouterr().out
    assert "Quantizing to q2_k_l" in out, out
    assert "Expanding Q2_K_L preset" in out, out
    assert "ffn_down" in out, out
    assert "output=Q6_K" in out, out
    assert "token_embd=Q6_K" in out, out
    assert "Q3_K" in out, out


def test_q2_k_l_error_message_keeps_original_preset_name(monkeypatch):

    llama_cpp = _load_llama_cpp_module()

    def failing_run(cmd, *args, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=cmd, output="boom")

    monkeypatch.setattr(subprocess, "run", failing_run)
    monkeypatch.setattr(llama_cpp.subprocess, "run", failing_run)

    try:
        llama_cpp.quantize_gguf(
            input_gguf="/tmp/in.gguf",
            output_gguf="/tmp/out.gguf",
            quant_type="q2_k_l",
            quantizer_location="/usr/bin/llama-quantize",
            n_threads=4,
            print_output=False,
        )
    except RuntimeError as exc:
        assert "q2_k_l" in str(exc), f"error msg should keep preset name: {exc}"
    else:
        raise AssertionError("expected RuntimeError")


def test_imatrix_flag_is_prepended_before_positional_args(tmp_path, monkeypatch):

    llama_cpp = _load_llama_cpp_module()
    captured = _install_fake_subprocess_run(monkeypatch, llama_cpp)
    _stub_output_exists(monkeypatch)

    imat = tmp_path / "imatrix.dat"
    imat.write_bytes(b"\x00")
    llama_cpp.quantize_gguf(
        input_gguf="/tmp/in.gguf",
        output_gguf="/tmp/out.gguf",
        quant_type="iq2_xxs",
        quantizer_location="/usr/bin/llama-quantize",
        n_threads=4,
        print_output=False,
        imatrix=str(imat),
    )

    cmd = captured["cmd"]
    assert "--imatrix" in cmd, f"--imatrix missing: {cmd!r}"
    assert str(imat) in cmd, f"imatrix path missing: {cmd!r}"
    assert cmd.index("--imatrix") < cmd.index("/tmp/in.gguf"), (
        f"--imatrix must precede positional args: {cmd!r}"
    )


def test_dense_layers_without_imatrix_data_are_kept_at_q8_0(tmp_path, monkeypatch):

    llama_cpp = _load_llama_cpp_module()
    _stub_output_exists(monkeypatch)
    imat = tmp_path / "imatrix.dat"
    imat.write_bytes(b"x")
    option = '--tensor-type "dense_[23]=Q8_0"'
    commands = []

    def fake_run(cmd, *args, **kwargs):
        commands.append(cmd)
        if "embedding.gguf" in cmd and option not in cmd:
            message = "Missing importance matrix for tensor dense_2.weight in a very low-bit quantization"
            raise subprocess.CalledProcessError(1, cmd, stderr=message)
        return SimpleNamespace(stdout="ok", returncode=0)

    monkeypatch.setattr(llama_cpp.subprocess, "run", fake_run)
    # Releases before May 2025 refuse the option, so other models must not get it.
    for name, runs in (("embedding.gguf", 2), ("chat.gguf", 1)):
        commands.clear()
        llama_cpp.quantize_gguf(
            input_gguf=f"/tmp/{name}",
            output_gguf="/tmp/out.gguf",
            quant_type="iq2_xxs",
            quantizer_location="/usr/bin/llama-quantize",
            n_threads=4,
            print_output=False,
            imatrix=str(imat),
        )
        assert len(commands) == runs, commands
        assert (option in commands[-1].split(f"/tmp/{name}")[0]) is (runs == 2), commands


def test_imatrix_none_or_blank_is_a_noop(tmp_path, monkeypatch):

    llama_cpp = _load_llama_cpp_module()
    captured = _install_fake_subprocess_run(monkeypatch, llama_cpp)
    _stub_output_exists(monkeypatch)

    for value in (None, "", "   "):
        captured.clear()
        llama_cpp.quantize_gguf(
            input_gguf="/tmp/in.gguf",
            output_gguf="/tmp/out.gguf",
            quant_type="q4_k_m",
            quantizer_location="/usr/bin/llama-quantize",
            n_threads=4,
            print_output=False,
            imatrix=value,
        )
        assert "--imatrix" not in captured["cmd"], f"imatrix={value!r}: {captured['cmd']!r}"


def test_imatrix_missing_file_raises(tmp_path):

    llama_cpp = _load_llama_cpp_module()
    missing = tmp_path / "nope.dat"
    try:
        llama_cpp.quantize_gguf(
            input_gguf="/tmp/in.gguf",
            output_gguf="/tmp/out.gguf",
            quant_type="iq2_xxs",
            quantizer_location="/usr/bin/llama-quantize",
            n_threads=4,
            print_output=False,
            imatrix=str(missing),
        )
    except FileNotFoundError as exc:
        assert "nope.dat" in str(exc), f"error should name the missing file: {exc}"
    else:
        raise AssertionError("expected FileNotFoundError for a missing imatrix")


def test_imatrix_windows_quotes_metacharacters(tmp_path, monkeypatch):

    llama_cpp = _load_llama_cpp_module()
    captured = _install_fake_subprocess_run(monkeypatch, llama_cpp)
    _stub_output_exists(monkeypatch)
    monkeypatch.setattr(llama_cpp, "IS_WINDOWS", True)

    imat = tmp_path / "a&b.dat"  # '&' is a cmd.exe command separator if left bare
    imat.write_bytes(b"\x00")
    llama_cpp.quantize_gguf(
        input_gguf="C:\\tmp\\in.gguf",
        output_gguf="C:\\tmp\\out.gguf",
        quant_type="iq2_xxs",
        quantizer_location="C:\\llama\\llama-quantize.exe",
        n_threads=4,
        print_output=False,
        imatrix=str(imat),
    )

    cmd = captured["cmd"]
    assert f'--imatrix "{imat}"' in cmd, f"imatrix path must be double-quoted on Windows: {cmd!r}"


def test_imatrix_quant_does_not_log_q2_k_l_preset(tmp_path, capsys, monkeypatch):
    """An imatrix makes _extra_flags non-empty; the preset log must still be gated on q2_k_l."""

    llama_cpp = _load_llama_cpp_module()
    _install_fake_subprocess_run(monkeypatch, llama_cpp)
    _stub_output_exists(monkeypatch)

    imat = tmp_path / "imatrix.dat"
    imat.write_bytes(b"\x00")
    llama_cpp.quantize_gguf(
        input_gguf="/tmp/in.gguf",
        output_gguf="/tmp/out.gguf",
        quant_type="iq2_xxs",
        quantizer_location="/usr/bin/llama-quantize",
        n_threads=4,
        print_output=True,
        imatrix=str(imat),
    )

    out = capsys.readouterr().out
    assert "Quantizing to iq2_xxs" in out, out
    assert "Expanding Q2_K_L preset" not in out, f"imatrix quant must not claim Q2_K_L expansion: {out!r}"


def test_imatrix_non_path_value_raises_cleanly(monkeypatch):
    """os.path.exists(True) would test file descriptor 1 and silently emit --imatrix "True"."""

    llama_cpp = _load_llama_cpp_module()
    _install_fake_subprocess_run(monkeypatch, llama_cpp)
    _stub_output_exists(monkeypatch)
    try:
        llama_cpp.quantize_gguf(
            input_gguf="/tmp/in.gguf",
            output_gguf="/tmp/out.gguf",
            quant_type="iq2_xxs",
            quantizer_location="/usr/bin/llama-quantize",
            n_threads=4,
            print_output=False,
            imatrix=True,
        )
    except FileNotFoundError as exc:
        assert "True" in str(exc), f"error should name the bogus value: {exc}"
    else:
        raise AssertionError("expected FileNotFoundError for a non-path imatrix value")


def test_imatrix_path_is_stripped(tmp_path, monkeypatch):

    llama_cpp = _load_llama_cpp_module()
    captured = _install_fake_subprocess_run(monkeypatch, llama_cpp)
    _stub_output_exists(monkeypatch)

    imat = tmp_path / "imatrix.dat"
    imat.write_bytes(b"\x00")
    llama_cpp.quantize_gguf(
        input_gguf="/tmp/in.gguf",
        output_gguf="/tmp/out.gguf",
        quant_type="iq2_xxs",
        quantizer_location="/usr/bin/llama-quantize",
        n_threads=4,
        print_output=False,
        imatrix=f"  {imat}  ",
    )
    cmd = captured["cmd"]
    assert f"--imatrix {imat}" in cmd or f'--imatrix "{imat}"' in cmd, cmd
    assert f"  {imat}  " not in cmd, f"padding must be stripped: {cmd!r}"
