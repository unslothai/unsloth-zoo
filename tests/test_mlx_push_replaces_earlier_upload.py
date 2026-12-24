# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A merged MLX push replaces the weights and adapter an earlier push left in the repo. The Hub is a dict of branches;
upload_folder is the real one. push_to_hub_merged is read with ast: importing mlx/utils.py pulls in mlx."""

import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("huggingface_hub")
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, constants, hf_api
from huggingface_hub.utils import filter_repo_objects

UTILS = Path(__file__).resolve().parents[1] / "unsloth_zoo" / "mlx" / "utils.py"
INDEX = "model.safetensors.index.json"
SINGLE = ["model.safetensors"]
SHARDS = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
OTHER = {"README.md", "notes.txt", "checkpoint-5/adapter_config.json", "checkpoint-5/model.safetensors", "model-mtp.safetensors"}
ADAPTER = {"adapter_config.json", "adapters.safetensors", "adapter_model.safetensors", "adapter_model.bin"}
EARLIER = OTHER | ADAPTER | {
    "pytorch_model.bin", "pytorch_model.bin.index.json", "pytorch_model-00001-of-00002.bin", "hf_quant_config.json",
    "model.safetensors-00001-of-00002.safetensors", "model-00001.safetensors",
}


def _save(folder, weights, text = "new"):
    folder.mkdir(parents = True, exist_ok = True)
    for name in weights:
        (folder / name).write_text(text)
    (folder / INDEX).write_text(json.dumps({"weight_map": {str(i): name for i, name in enumerate(weights)}}))
    (folder / "config.json").write_text(text)


@pytest.fixture
def hub(monkeypatch):
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(hf_api, "is_xet_available", lambda: False, raising = False)  # upload_folder commits through create_commit
    state = SimpleNamespace(refs = {}, commits = [], refuse_deletes = False, ignored = ())

    def commit(ref, added, deleted):
        state.commits.append(ref)
        files = state.refs[ref]
        for name in deleted: del files[name]
        files.update(added)

    def create_commit(self, repo_id, operations, *, revision = None, create_pr = None, **kwargs):
        deleted = [op.path_in_repo for op in operations if isinstance(op, CommitOperationDelete)]
        if deleted and state.refuse_deletes: raise PermissionError("403")
        ref = revision or "main"
        added = {op.path_in_repo: Path(op.path_or_fileobj).read_text() for op in operations if isinstance(op, CommitOperationAdd)}
        added = {name: text for name, text in added.items() if state.refs[ref].get(name) != text}
        if not added and not deleted: return SimpleNamespace(pr_revision = None)  # nor does the Hub client open an empty one
        if create_pr:
            ref, state.refs["refs/pr/1"] = "refs/pr/1", dict(state.refs["main"])
        commit(ref, added, deleted)
        return SimpleNamespace(pr_revision = ref if create_pr else None)

    def upload_large_folder(self, repo_id, folder_path, *, repo_type, revision = None, allow_patterns = None,
                            ignore_patterns = None):
        # Like the real one, never sends a file again that it already committed from this folder, wherever to.
        names = [p.relative_to(folder_path).as_posix() for p in Path(folder_path).rglob("*") if p.is_file()]
        names = list(filter_repo_objects(names, allow_patterns = allow_patterns, ignore_patterns = ignore_patterns))
        sent = Path(folder_path) / ".cache" / "huggingface" / "upload"
        new = [n for n in names if not n.startswith(".cache") and n not in state.ignored and not (sent / n).exists()]
        sent.mkdir(parents = True, exist_ok = True)
        for name in new: (sent / name).touch()
        commit(revision or "main", {n: (Path(folder_path) / n).read_text() for n in new}, [])

    monkeypatch.setattr(HfApi, "create_commit", create_commit)
    monkeypatch.setattr(HfApi, "upload_large_folder", upload_large_folder, raising = False)  # gone in huggingface_hub 2.x
    monkeypatch.setattr(HfApi, "whoami", lambda self: {"name": "me"})
    monkeypatch.setattr(HfApi, "list_repo_files", lambda self, repo_id, *, revision = None, **k: list({"me/model": state.refs}[repo_id][revision or "main"]))
    return state


def _push(folder, **kwargs):
    nodes = [
        node for node in ast.parse(UTILS.read_text(encoding = "utf-8")).body
        if getattr(node, "name", None) == "push_to_hub_merged"
        or (isinstance(node, ast.Assign) and "_PUSH_MERGED_DEFAULT_" in getattr(node.targets[0], "id", ""))
    ]
    namespace = {
        "os": os, "Path": Path, "_ensure_hub_repo_visibility": lambda *args: None,
        "_MODEL_SIDECAR_SUFFIXES": (".json",),
        "save_merged_model": lambda model, tokenizer, path: _save(path, model),
    }
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(UTILS), "exec"), namespace)
    namespace["push_to_hub_merged"](kwargs.pop("model", None), None, folder, **{"repo_id": "me/model", **kwargs})


@pytest.mark.parametrize("before, after", [(SINGLE, SHARDS), (SHARDS, SINGLE)], ids = ["to_shards", "to_single"])
@pytest.mark.parametrize("kwargs, ref", [
    ({}, "main"),
    ({"revision": "dev"}, "dev"),
    ({"commit_message": "mine"}, "main"),
    ({"commit_message": "mine", "revision": "dev"}, "dev"),
    ({"create_pr": True}, "refs/pr/1"),
    ({"repo_id": "model"}, "main"),
], ids = ["large", "large_branch", "folder", "folder_branch", "pull_request", "no_owner"])
def test_only_the_new_weights_stay(hub, tmp_path, before, after, kwargs, ref):
    earlier = dict.fromkeys(EARLIER | {INDEX, *before}, "old")
    hub.refs = {"main": dict(earlier), "dev": dict(earlier)}
    _save(tmp_path / "out", after)
    _push(tmp_path / "out", **kwargs)
    assert hub.refs.pop(ref) == {
        **dict.fromkeys(OTHER, "old"), **dict.fromkeys(["config.json", *after], "new"),
        INDEX: (tmp_path / "out" / INDEX).read_text(),
    }
    assert all(files == earlier for files in hub.refs.values())
    assert hub.commits == [ref, ref]  # weights first, then the deletion


@pytest.mark.parametrize("implicit", [False, True])
@pytest.mark.parametrize("kwargs", [{}, {"commit_message": "mine"}], ids = ["large", "folder"])
def test_leftovers_in_the_folder_are_not_pushed(hub, tmp_path, kwargs, implicit):
    hub.refs = {"main": {}}
    out = tmp_path / "out"
    _save(out, SHARDS, "old")
    for name in ADAPTER | {"lora_adapter_before_merge_2/adapters.safetensors", "model-00001-of-00002.tmp.safetensors"}:
        (out / name).parent.mkdir(exist_ok = True)
        (out / name).write_text("leftover")
    _save(out, SINGLE)
    _push(out, model = SINGLE, _always_save = implicit, **kwargs)
    assert set(hub.refs["main"]) == {*SINGLE, INDEX, "config.json"}
    assert hub.commits == ["main"]  # never uploaded, rather than uploaded and deleted


@pytest.mark.parametrize("other", [SINGLE, SHARDS])
def test_a_folder_pushed_before_is_pushed_in_full_again(hub, tmp_path, other):
    hub.refs = {"main": {}, "dev": {}}
    _save(tmp_path / "a", SHARDS, "a")
    _save(tmp_path / "b", other, "b")
    (tmp_path / "a" / "hf_quant_config.json").write_text("a")  # belongs to a's weights, not to b's
    wanted = {p.name: p.read_text() for p in (tmp_path / "a").iterdir()}
    for name in ("a", "b", "a"):
        _push(tmp_path / name)
    _push(tmp_path / "a", revision = "dev")
    assert hub.refs == {"main": wanted, "dev": wanted}


def test_a_pull_request_that_only_deletes(hub, tmp_path):
    _save(tmp_path / "out", SINGLE)
    pushed = {p.name: p.read_text() for p in (tmp_path / "out").iterdir()}
    hub.refs = {"main": {**pushed, "adapter_config.json": "old"}}
    _push(tmp_path / "out", create_pr = True)
    assert hub.refs == {"main": {**pushed, "adapter_config.json": "old"}, "refs/pr/1": pushed}


def test_weights_missing_after_the_push_keep_the_earlier_ones(hub, tmp_path, capsys):
    hub.refs, hub.ignored = {"main": dict.fromkeys(SHARDS, "old")}, SINGLE
    _save(tmp_path / "out", SINGLE)
    _push(tmp_path / "out")
    assert set(SHARDS) < set(hub.refs["main"]) and "lacks model.safetensors" in capsys.readouterr().out


def test_a_refused_delete_names_the_files_and_keeps_the_push(hub, tmp_path, capsys):
    hub.refs, hub.refuse_deletes = {"main": {"model.safetensors": "old", "adapter_config.json": "old"}}, True
    _save(tmp_path / "out", SHARDS)
    _push(tmp_path / "out")
    assert hub.commits == ["main"] and set(SHARDS) < set(hub.refs["main"])
    assert "adapter_config.json, model.safetensors" in capsys.readouterr().out


def test_a_folder_whose_index_names_no_weights_deletes_nothing(hub, tmp_path):
    hub.refs = {"main": {"model.safetensors": "old"}}
    _save(tmp_path / "out", [])
    _push(tmp_path / "out")
    _push(tmp_path / "out", commit_message = "mine")
    assert hub.refs["main"]["model.safetensors"] == "old"
