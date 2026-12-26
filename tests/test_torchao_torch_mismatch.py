# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import ast
from pathlib import Path

import pytest

UTILS = (Path(__file__).resolve().parents[1] / "unsloth_zoo"
         / "temporary_patches" / "utils.py")


def _load_helpers():
    """Importing the module runs the guard under test, which raises on a broken install."""
    tree = ast.parse(UTILS.read_text(encoding="utf-8"))
    wanted = {"_torchao_is_newer_than_torch", "_torchao_torch_mismatch_message"}
    ns: dict = {}
    for node in tree.body:
        keep = False
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            keep = True
        elif isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") == "_TORCHAO_TORCH_SYMBOLS"
                for t in node.targets):
            keep = True
        if keep:
            exec(compile(ast.Module([node], []), "<utils>", "exec"), ns)
    missing = wanted - set(ns)
    assert not missing, f"helpers not found in utils.py: {missing}"
    return ns


HELPERS = _load_helpers()
looks_like = HELPERS["_torchao_is_newer_than_torch"]
message_of = HELPERS["_torchao_torch_mismatch_message"]

REAL = ("cannot import name 'ScalingType' from 'torch.nn.functional' "
        "(/usr/local/lib/python3.12/dist-packages/torch/nn/functional.py)")


def test_the_error_seen_in_the_wild():
    assert looks_like(REAL) is True


@pytest.mark.parametrize("sym", ["ScalingType", "ScalingGranularity",
                                 "Float8Tensor"])
def test_the_other_torchao_symbols(sym):
    assert looks_like(
        f"cannot import name '{sym}' from 'torch.nn.functional'") is True


def test_the_unpack_move_is_left_alone():
    """Swallowing the Unpack move here would hide a different bug."""
    assert looks_like(
        "cannot import name 'Unpack' from 'transformers.processing_utils'"
    ) is False


def test_the_same_symbol_from_a_non_torch_module():
    assert looks_like("cannot import name 'ScalingType' from 'somelib.x'") is False


def test_a_non_import_error():
    assert looks_like("torchvision::nms does not exist") is False


def test_an_unrelated_missing_name_from_torch():
    assert looks_like(
        "cannot import name 'some_new_api' from 'torch.nn.functional'") is False


@pytest.mark.parametrize("bad", [None, 123, object()])
def test_non_string_input_does_not_raise(bad):
    assert looks_like(bad) in (True, False)


def test_the_message_names_both_versions():
    m = message_of(REAL)
    assert "torchao" in m and "torch " in m
    assert REAL.split(" (")[0] in m, "the original error must survive"
    assert "torchao<0.18" in m, "the user needs something to run"


def test_the_message_survives_missing_metadata(monkeypatch):
    import importlib.metadata as md
    monkeypatch.setattr(md, "version",
                        lambda *_a, **_k: (_ for _ in ()).throw(Exception("no")))
    m = message_of(REAL)
    assert "unknown" in m


def test_the_branch_runs_before_the_generic_reraise():
    src = UTILS.read_text(encoding="utf-8")
    guard = src.index("_torchao_is_newer_than_torch(e)")
    generic = src.index('elif "Unpack" not in e:')
    assert guard < generic, (
        "the torchao branch must precede the generic re-raise")


def test_the_branch_raises_runtimeerror_not_a_bare_exception():
    src = UTILS.read_text(encoding="utf-8")
    i = src.index("_torchao_is_newer_than_torch(e)")
    window = src[i:i + 200]
    assert "RuntimeError(_torchao_torch_mismatch_message(e))" in window


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
