# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest

from unsloth_zoo import compiler

PROBE_NAME = "UnslothCompileStampProbe"
PROBE_SOURCE = "def _unsloth_stamp_probe():\n    return 1\n"

TRL_LOCATION = "trl.trainer.sft_trainer"
NON_TRL_LOCATION = "transformers.models.qwen2.modeling_qwen2"

_OMIT = object()


def _emit(tmp_path, monkeypatch, overwrite=_OMIT, model_location=TRL_LOCATION, source=PROBE_SOURCE):
    """Omitting overwrite hits the default-argument call sites, not the overwrite=False path."""
    monkeypatch.setattr(compiler, "UNSLOTH_COMPILE_LOCATION", str(tmp_path))
    monkeypatch.setattr(compiler, "UNSLOTH_COMPILE_USE_TEMP", False)
    kwargs = {} if overwrite is _OMIT else {"overwrite": overwrite}
    compiler.create_new_function(
        PROBE_NAME,
        source,
        model_location,
        [],
        **kwargs,
    )
    return tmp_path / f"{PROBE_NAME}.py"


def _stamp_lines(path):
    header = path.read_text()
    header = header[: header.find("__UNSLOTH_VERSIONING__")]
    return [line.strip() for line in header.strip().strip('"').split("\n") if line.strip()]


def _rewrite_stamp(path, index, version):
    text = path.read_text()
    lines = _stamp_lines(path)
    assert len(lines) > index, lines
    old = lines[index]
    head, sep, tail = text.partition("__UNSLOTH_VERSIONING__")
    assert sep, "no version stamp written"
    return path.write_text(head.replace(f"\n{old}\n", f"\n{version}\n", 1) + sep + tail)


def _rewrite_trl_stamp(path, version):
    return _rewrite_stamp(path, 3, version)


def test_a_changed_trl_stamp_forces_a_recompile(tmp_path, monkeypatch):
    path = _emit(tmp_path, monkeypatch, overwrite=True)
    installed_trl = _stamp_lines(path)[3]
    _rewrite_trl_stamp(path, "0.0.1-stale")
    assert _stamp_lines(path)[3] == "0.0.1-stale"

    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    _emit(tmp_path, monkeypatch, overwrite=False)

    assert _stamp_lines(path)[3] == installed_trl


def test_an_unchanged_stamp_still_leaves_a_hand_edited_cache_alone(tmp_path, monkeypatch):
    path = _emit(tmp_path, monkeypatch, overwrite=True)
    marker = "# hand edited, do not clobber\n"
    path.write_text(path.read_text() + marker)

    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    _emit(tmp_path, monkeypatch, overwrite=False)

    assert marker in path.read_text()


def test_the_warning_names_the_library_that_moved(tmp_path, monkeypatch):
    path = _emit(tmp_path, monkeypatch, overwrite=True)
    stale_trl = _stamp_lines(path)[3]
    _rewrite_trl_stamp(path, "0.0.1-stale")

    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    # Not caplog: what it sees depends on process-wide logging state and earlier warnings.
    seen = []
    monkeypatch.setattr(compiler.logger, "warning_once", lambda message, *args: seen.append(message), raising=False)
    _emit(tmp_path, monkeypatch, overwrite=False)

    assert len(seen) == 1 and f"trl 0.0.1-stale -> {stale_trl}" in seen[0], seen


def test_a_default_overwrite_caller_is_invalidated_too(tmp_path, monkeypatch):
    path = _emit(tmp_path, monkeypatch, overwrite=True)
    installed_trl = _stamp_lines(path)[3]
    _rewrite_trl_stamp(path, "0.0.1-stale")

    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    _emit(tmp_path, monkeypatch)

    assert _stamp_lines(path)[3] == installed_trl


def test_the_transformers_half_reaches_default_callers_too(tmp_path, monkeypatch):
    path = _emit(tmp_path, monkeypatch, overwrite=True)
    installed_tf = _stamp_lines(path)[2]
    _rewrite_stamp(path, 2, "0.0.1-stale")

    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    _emit(tmp_path, monkeypatch)

    assert _stamp_lines(path)[2] == installed_tf


def test_an_unchanged_stamp_leaves_a_default_callers_cache_alone(tmp_path, monkeypatch):
    path = _emit(tmp_path, monkeypatch, overwrite=True)
    marker = "# hand edited, do not clobber\n"
    path.write_text(path.read_text() + marker)

    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    _emit(tmp_path, monkeypatch)
    _emit(tmp_path, monkeypatch)

    assert marker in path.read_text()


def test_a_stamp_that_predates_the_trl_entry_is_replaced(tmp_path, monkeypatch):
    path = _emit(tmp_path, monkeypatch, overwrite=True)
    installed_trl = _stamp_lines(path)[3]
    if installed_trl == "0":
        pytest.skip("trl is not installed, so a short stamp is not stale")
    text = path.read_text()
    head, sep, tail = text.partition("__UNSLOTH_VERSIONING__")
    path.write_text(head.replace(f"\n{installed_trl}\n", "\n", 1) + sep + tail)
    assert len(_stamp_lines(path)) == 3

    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    _emit(tmp_path, monkeypatch)

    assert _stamp_lines(path)[3] == installed_trl


def test_a_first_run_with_no_cache_still_writes_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    path = _emit(tmp_path, monkeypatch)

    assert path.is_file()
    assert len(_stamp_lines(path)) == 4


def test_a_trl_bump_leaves_a_non_trl_cache_alone(tmp_path, monkeypatch):
    path = _emit(tmp_path, monkeypatch, overwrite=True, model_location=NON_TRL_LOCATION)
    marker = "# hand edited, do not clobber\n"
    path.write_text(path.read_text() + marker)
    _rewrite_trl_stamp(path, "0.0.1-stale")

    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    _emit(tmp_path, monkeypatch, model_location=NON_TRL_LOCATION)

    assert marker in path.read_text()
    assert _stamp_lines(path)[3] == "0.0.1-stale"


def test_a_transformers_bump_still_reaches_a_non_trl_cache(tmp_path, monkeypatch):
    path = _emit(tmp_path, monkeypatch, overwrite=True, model_location=NON_TRL_LOCATION)
    installed_tf = _stamp_lines(path)[2]
    _rewrite_stamp(path, 2, "0.0.1-stale")

    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    _emit(tmp_path, monkeypatch, model_location=NON_TRL_LOCATION)

    assert _stamp_lines(path)[2] == installed_tf


def test_a_trl_body_is_invalidated_even_from_a_non_trl_location(tmp_path, monkeypatch):
    """A missed generated trainer body silently falls back to TRL's own trainer."""
    trl_body = 'def _unsloth_stamp_probe():\n    _tag_names = ["trl", "sft"]\n    return 1\n'
    path = _emit(
        tmp_path, monkeypatch, overwrite=True,
        model_location="somewhere.else.weird_trainer", source=trl_body,
    )
    installed_trl = _stamp_lines(path)[3]
    _rewrite_trl_stamp(path, "0.0.1-stale")

    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    _emit(
        tmp_path, monkeypatch,
        model_location="somewhere.else.weird_trainer", source=trl_body,
    )

    assert _stamp_lines(path)[3] == installed_trl


def test_a_relocated_experimental_trainer_is_still_invalidated(tmp_path, monkeypatch):
    location = "trl.experimental.bco.bco_trainer"
    path = _emit(tmp_path, monkeypatch, overwrite=True, model_location=location)
    installed_trl = _stamp_lines(path)[3]
    _rewrite_trl_stamp(path, "0.0.1-stale")

    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    _emit(tmp_path, monkeypatch, overwrite=False, model_location=location)

    assert _stamp_lines(path)[3] == installed_trl


def test_the_trl_marker_is_matched_as_a_whole_word(tmp_path, monkeypatch):
    ctrl_body = 'def _unsloth_stamp_probe():\n    ctrl = 1  # ctrl, not trl\n    return ctrl\n'
    path = _emit(
        tmp_path, monkeypatch, overwrite=True,
        model_location=NON_TRL_LOCATION, source=ctrl_body,
    )
    # The body's comment has a whole-word `trl`; strip it so only `ctrl` remains.
    path.write_text(path.read_text().replace("# ctrl, not trl", "# ctrl only"))
    _rewrite_trl_stamp(path, "0.0.1-stale")

    monkeypatch.setenv("UNSLOTH_COMPILE_OVERWRITE", "0")
    _emit(tmp_path, monkeypatch, model_location=NON_TRL_LOCATION, source=ctrl_body)

    assert _stamp_lines(path)[3] == "0.0.1-stale"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
