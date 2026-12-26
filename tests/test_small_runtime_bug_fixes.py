# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import ast
import builtins
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "unsloth_zoo"


def _module(relative: str) -> ast.Module:
    return ast.parse((ROOT / relative).read_text(encoding = "utf-8"))


def _pushing_code() -> str:
    for node in ast.walk(_module("saving_utils.py")):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_PUSHING_CODE" for t in node.targets
        ):
            return node.value.value
    raise AssertionError("_PUSHING_CODE not found")


def test_the_low_disk_push_template_quotes_its_values():
    # The template is executed, so string values must be quoted.
    code = _pushing_code().format(repo_id = "me/model", revision = "main", use_temp_file = False)
    call = next(n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call))
    kwargs = {k.arg: k.value for k in call.keywords}
    assert isinstance(kwargs["revision"], ast.Constant) and kwargs["revision"].value == "main"
    assert isinstance(kwargs["repo_id"], ast.Constant) and kwargs["repo_id"].value == "me/model"
    code = _pushing_code().format(repo_id = "me/model", revision = None, use_temp_file = False)
    call = next(n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Call))
    assert {k.arg: k.value for k in call.keywords}["revision"].value is None


def test_the_sink_block_mask_call_matches_the_helper_signature():
    helper = next(
        n
        for n in ast.walk(_module("flex_attention/utils.py"))
        if isinstance(n, ast.FunctionDef) and n.name == "compiled_create_block_mask"
    )
    required = [a.arg for a in helper.args.args][: len(helper.args.args) - len(helper.args.defaults)]
    calls = [
        n
        for n in ast.walk(_module("flex_attention/attention_sink.py"))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "compiled_create_block_mask"
    ]
    assert calls
    for call in calls:
        assert len(call.args) == len(required), ast.unparse(call)


def test_vllm_supports_flashinfer_reports_a_failed_import_without_a_name_error():
    fn = next(
        n
        for n in ast.walk(_module("vllm_utils.py"))
        if isinstance(n, ast.FunctionDef) and n.name == "vllm_supports_flashinfer"
    )
    handler = next(n for n in ast.walk(fn) if isinstance(n, ast.ExceptHandler))
    bound = {"e"} | {a.arg for a in fn.args.args} | set(dir(builtins))
    used = {n.id for n in ast.walk(handler) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assert used <= bound, used - bound
