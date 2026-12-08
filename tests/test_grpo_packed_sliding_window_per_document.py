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
document themselves (Unsloth's DeepSeek-V4.1 sets _unsloth_packed_rows_per_document)."""

import ast
import inspect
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
