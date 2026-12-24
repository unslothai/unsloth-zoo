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

"""GRPO packed logp keeps its sliding-window length cap, except for models that split packed rows into one row per
document themselves (Unsloth's DeepSeek-V4.1 sets _unsloth_packed_rows_per_document) and models whose packed rows
unsloth has checked to keep the window (_unsloth_packed_rows_keep_window)."""

import ast
import inspect
import sys
from types import SimpleNamespace

import unsloth_zoo.rl_replacements as rr


def _gate():
    tree = ast.parse(inspect.getsource(rr))
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ("_pack_sw", "_pack_sw_ok"):
                found.setdefault(target.id, node)
    assert set(found) == {"_pack_sw", "_pack_sw_ok"}
    body = [found["_pack_sw"], found["_pack_sw_ok"]]
    code = compile(ast.Module(body = body, type_ignores = []), "gate", "exec")

    def run(model, maxseg):
        scope = {"unwrapped_model": model, "_pack_maxseg": maxseg}
        exec(code, {}, scope)
        return scope["_pack_sw_ok"]

    return run


def _model(window, per_document = None):
    model = SimpleNamespace(config = SimpleNamespace(sliding_window = window))
    if per_document is not None:
        model._unsloth_packed_rows_per_document = per_document
    return model


def test_sliding_window_still_caps_ordinary_models():
    gate = _gate()
    assert gate(_model(128), 100) is True
    assert gate(_model(128), 300) is False
    assert gate(_model(None), 300) is True
    assert gate(_model(128, per_document = False), 300) is False


def test_models_that_split_rows_per_document_skip_the_cap():
    assert _gate()(_model(128, per_document = True), 300) is True


def test_checked_models_skip_the_cap():
    model = _model(128)
    model.config._attn_implementation = "sdpa"
    model._unsloth_packed_rows_keep_window = False
    assert _gate()(model, 300) is False
    model._unsloth_packed_rows_keep_window = "sdpa"
    assert _gate()(model, 300) is True
    model.config._attn_implementation = "eager"  # switched after the check
    assert _gate()(model, 300) is False


def test_reference_rows_run_through_unsloths_uncompiled_forward(monkeypatch):
    calls = []
    model = lambda **inputs: calls.append(("plain", inputs)) or "plain"
    monkeypatch.delitem(sys.modules, "unsloth.utils.packing", raising = False)
    assert rr.grpo_packing_reference_forward(model, input_ids = 1) == "plain"
    assert rr.grpo_first_packed_batch_diff(model, None, None, None) is None  # `rows` is never called
    packing = SimpleNamespace(packing_reference_forward = lambda model, **inputs: calls.append(("once", inputs)) or "once")
    monkeypatch.setitem(sys.modules, "unsloth.utils.packing", packing)
    assert rr.grpo_packing_reference_forward(model, input_ids = 1) == "once"
    assert calls == [("plain", {"input_ids": 1}), ("once", {"input_ids": 1})]


def test_per_document_bins_cap_the_repadded_tokens():
    # The model re-pads a bin to (documents, longest): one long row beside short ones must not share a forward
    # sized for the flattened sum.
    lengths = [2000, 250, 250, 250, 250, 250, 250, 250]
    assert rr.grpo_packing_bins(lengths, 4096) == [(0, 8)]
    bins = rr.grpo_packing_bins(lengths, 4096, padded = True)
    assert bins == [(0, 2), (2, 8)]
    for lo, hi in bins:
        live = [n for n in lengths[lo:hi] if n > 0]
        assert len(live) * max(live) <= 4096
    # empty rows add no document
    assert rr.grpo_packing_bins([2000, 0, 0, 2000], 4000, padded = True) == [(0, 4)]
    assert rr.grpo_packing_bins([4097], 4096, padded = True) is None
    assert rr.grpo_packing_bins([], 4096, padded = True) == []


def test_per_document_forward_tokens_count_the_repadding():
    lengths = [2000, 250, 250, 250, 250, 250, 250, 250]
    assert rr.grpo_packing_forward_tokens(lengths, [(0, 8)]) == 3750
    assert rr.grpo_packing_forward_tokens(lengths, [(0, 8)], padded = True) == 16000
    assert rr.grpo_packing_forward_tokens(lengths, [(0, 2), (2, 8)], padded = True) == 4000
    assert rr.grpo_packing_forward_tokens([0, 0], [(0, 2)], padded = True) == 0


def _bin_plan():
    """The grad path's bin plan as written: flag -> bins -> _pack_T."""
    tree = ast.parse(inspect.getsource(rr))
    body = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("_pack_per_doc", "_pack_bins") and node.targets[0].id not in [
                b.targets[0].id for b in body if isinstance(b, ast.Assign)
            ]:
                body.append(node)
        if isinstance(node, ast.If) and "_pack_per_doc" in ast.unparse(node.test):
            body.append(node)
    assert len(body) == 3
    code = compile(ast.Module(body = body, type_ignores = []), "plan", "exec")

    def run(model, lengths, cap):
        scope = {
            "unwrapped_model": model, "_pack_lengths_cpu": lengths, "batch_size": 1, "_pack_L": cap,
            "_pack_T": sum(lengths), "grpo_packing_bins": rr.grpo_packing_bins,
            "grpo_packing_forward_tokens": rr.grpo_packing_forward_tokens,
        }
        exec(code, {}, scope)
        return scope["_pack_bins"], scope["_pack_T"]

    return run


def test_grad_path_bins_and_sizes_flagged_models_by_repadded_tokens():
    plan = _bin_plan()
    lengths = [2000, 250, 250, 250, 250, 250, 250, 250]
    assert plan(_model(128), lengths, 4096) == ([(0, 8)], 3750)
    assert plan(_model(128, per_document = True), lengths, 4096) == ([(0, 2), (2, 8)], 4000)
    # one bin: _pack_T is still the re-padded size, so an OOM / envelope mark compares like with like
    assert plan(_model(128, per_document = True), [8, 3, 3, 3], 64) == ([(0, 4)], 32)
