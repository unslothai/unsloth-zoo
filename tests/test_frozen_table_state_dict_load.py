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

"""load_state_dict on a mmap'd frozen table: the bound mapping's own views load back, any other table tensor is
reported as an unexpected key (strict=True raises), never silently dropped while lookups keep the old rows."""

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
    assert torch.equal(_rows(model), ta)  # still the bound table, and the caller was told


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
    model.load_state_dict(new, strict=True)  # adapter / trainable weights only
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


def test_copied_view_of_same_rows_is_refused(two_tables, monkeypatch):
    (a, _), _ = two_tables
    model = _bound(a, monkeypatch)
    state = {k: v.clone() for k, v in model.state_dict().items()}  # same bytes, another storage
    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match=r"emb\.weight"):
        model.load_state_dict(state, strict=True)
