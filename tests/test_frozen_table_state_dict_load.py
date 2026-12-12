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

import warnings

import pytest
import torch
from safetensors.torch import load_file, save_file

from unsloth_zoo.frozen_table_store import UnslothFrozenTableEmbedding, bind_frozen_tables

ROWS, DIM = 4, 8


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = UnslothFrozenTableEmbedding(ROWS, DIM, dtype=torch.float32, table_name="emb")
        self.proj = torch.nn.Linear(DIM, 2)


@pytest.fixture
def two_tables(tmp_path):
    torch.manual_seed(0)
    paths, tables = [], []
    for name in ("a", "b"):
        table = torch.randn(ROWS, DIM)
        path = str(tmp_path / f"{name}.safetensors")
        save_file({"emb.weight": table}, path)
        paths.append(path)
        tables.append(table)
    return paths, tables


def _bound(path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "disk")
    model = _Tiny()
    bind_frozen_tables(model, path)
    return model


def _rows(model):
    with torch.no_grad():
        return model.emb(torch.arange(ROWS))


def test_other_table_is_refused_not_silently_dropped(two_tables, monkeypatch):
    (a, b), (ta, tb) = two_tables
    model = _bound(a, monkeypatch)
    assert torch.equal(_rows(model), ta)
    state = {**load_file(b), **{f"proj.{k}": v for k, v in model.proj.state_dict().items()}}
    with pytest.warns(UserWarning, match="bind_frozen_tables"), \
            pytest.raises(RuntimeError, match=r'Unexpected key\(s\) in state_dict: "emb\.weight"'):
        model.load_state_dict(state, strict=True)
    with pytest.warns(UserWarning, match="keeps reading the checkpoint rows it is bound to"):
        result = model.load_state_dict(state, strict=False)
    assert result.unexpected_keys == ["emb.weight"]
    assert torch.equal(_rows(model), ta)


def test_same_mapping_reloads(two_tables, monkeypatch):
    (a, _), (ta, _) = two_tables
    model = _bound(a, monkeypatch)
    result = model.load_state_dict(model.state_dict(), strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    assert torch.equal(_rows(model), ta)


def test_absent_table_keys_stay_valid(two_tables, monkeypatch):
    (a, _), (ta, _) = two_tables
    model = _bound(a, monkeypatch)
    new = {f"proj.{k}": torch.zeros_like(v) for k, v in model.proj.state_dict().items()}
    model.load_state_dict(new, strict=True)
    assert torch.count_nonzero(model.proj.weight) == 0
    assert torch.equal(_rows(model), ta)


def test_explicit_rebind_then_reload(two_tables, monkeypatch):
    (a, b), (_, tb) = two_tables
    model = _bound(a, monkeypatch)
    bind_frozen_tables(model, b)
    model.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(_rows(model), tb)


def test_unbound_table_with_keys_is_refused(two_tables):
    (_, b), _ = two_tables
    model = _Tiny()
    state = {**load_file(b), **{f"proj.{k}": v for k, v in model.proj.state_dict().items()}}
    with pytest.warns(UserWarning, match="not bound to a checkpoint"), pytest.raises(RuntimeError, match="emb.weight"):
        model.load_state_dict(state, strict=True)
    with pytest.warns(UserWarning, match="not bound to a checkpoint"):
        assert model.load_state_dict(load_file(b), strict=False).unexpected_keys == ["emb.weight"]


def test_copied_rows_from_another_storage_are_accepted(two_tables, monkeypatch):
    (a, _), (ta, _) = two_tables
    model = _bound(a, monkeypatch)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert not model.load_state_dict(state, strict=True).unexpected_keys
    assert torch.equal(_rows(model), ta)


@pytest.fixture
def big_tables(tmp_path):
    """Tables past the whole-compare size, so only the sampled rows are read."""
    torch.manual_seed(1)
    rows, dim = 4096, 64
    paths, tables = [], []
    for name in ("a", "b"):
        table = torch.randn(rows, dim).to(torch.bfloat16)
        path = str(tmp_path / f"big_{name}.safetensors")
        save_file({"emb.weight": table}, path)
        paths.append(path)
        tables.append(table)
    return paths, tables, rows, dim


def _big_model(path, rows, dim, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "disk")
    model = torch.nn.Module()
    model.emb = UnslothFrozenTableEmbedding(rows, dim, dtype=torch.bfloat16, table_name="emb")
    model.proj = torch.nn.Linear(dim, 2)
    bind_frozen_tables(model, path)
    return model


def test_trainer_resume_like_reload_from_saved_file_is_silent(big_tables, monkeypatch, tmp_path):
    (a, _), (ta, _), rows, dim = big_tables
    model = _big_model(a, rows, dim, monkeypatch)
    saved = str(tmp_path / "checkpoint-1.safetensors")
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, saved)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = model.load_state_dict(load_file(saved), strict=False)
    assert not result.unexpected_keys and not result.missing_keys
    with torch.no_grad():
        assert torch.equal(model.emb(torch.arange(rows)), ta)


def test_different_table_same_shape_is_refused(big_tables, monkeypatch):
    (a, b), (ta, _), rows, dim = big_tables
    model = _big_model(a, rows, dim, monkeypatch)
    state = {**load_file(b), **{f"proj.{k}": v for k, v in model.proj.state_dict().items()}}
    with pytest.warns(UserWarning, match="bind_frozen_tables"):
        assert model.load_state_dict(state, strict=False).unexpected_keys == ["emb.weight"]
    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match=r"emb\.weight"):
        model.load_state_dict(state, strict=True)
    with torch.no_grad():
        assert torch.equal(model.emb(torch.arange(rows)), ta)


def test_fingerprint_reads_only_sampled_rows():
    import unittest.mock as um
    from unsloth_zoo.frozen_table_store import _FINGERPRINT_ROWS, _same_sampled_rows

    big = torch.randn(1 << 16, 32)
    seen = []
    real = torch.Tensor.index_select

    def index_select(self, dim, index):
        out = real(self, dim, index)
        seen.append(out.numel())
        return out

    with um.patch.object(torch.Tensor, "index_select", index_select):
        assert _same_sampled_rows(big.clone(), big)
        other = big.clone()
        other[-1] += 1  # the last row is always sampled
        assert not _same_sampled_rows(other, big)
    assert len(seen) == 4 and max(seen) <= _FINGERPRINT_ROWS * 32


@pytest.mark.parametrize("default", [torch.bfloat16, torch.float16])
def test_fingerprint_rows_stay_in_range_under_a_low_precision_default_dtype(default):
    from unsloth_zoo.frozen_table_store import _fingerprint_index, _same_sampled_rows

    n = 262144
    old = torch.get_default_dtype()
    torch.set_default_dtype(default)
    try:
        idx = _fingerprint_index(n)
        assert idx.dtype == torch.long and int(idx[0]) == 0 and int(idx[-1]) == n - 1
        table = torch.zeros(n, 2, dtype=torch.bfloat16)
        assert _same_sampled_rows(table.clone(), table)
    finally:
        torch.set_default_dtype(old)
