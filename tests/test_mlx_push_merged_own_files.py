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

"""model.push_to_hub_merged(repo_id) on MLX saves into ./<repo_id>; files already there (an earlier
training output_dir or export) must stay out of the upload. An explicit save_directory is uploaded whole.
mlx/loader.py and mlx/utils.py import mlx, so they are read with ast."""

import ast
import fnmatch
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "unsloth_zoo" / "mlx"


def _function(path, name, namespace):
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body = [node], type_ignores = []), str(path), "exec"), namespace)
    return namespace[name]


def _uploaded(folder, allow_patterns):
    files = [
        os.path.relpath(os.path.join(r, f), folder).replace(os.sep, "/")
        for r, _d, fs in os.walk(folder) for f in fs
    ]
    if allow_patterns is None:
        return set(files)
    return {f for f in files if any(fnmatch.fnmatchcase(f, p) for p in allow_patterns)}


def _wire(monkeypatch, tmp_path):
    uploads = []

    def save_merged_model(model, tokenizer, path, **kwargs):
        path = Path(path)
        path.mkdir(parents = True, exist_ok = True)
        (path / "model.safetensors.index.json").write_text("{}")
        (path / "model.safetensors").write_text(model.weights)
        (path / "config.json").write_text("{}")

    class Api:
        def __init__(self, token = None):
            pass

        def upload_large_folder(self, folder_path, allow_patterns = None, **kwargs):
            uploads.append(_uploaded(folder_path, allow_patterns))

        upload_folder = upload_large_folder

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = Api
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    utils_ns = {
        "os": os,
        "_MODEL_SIDECAR_SUFFIXES": (".json", ".jinja", ".model", ".txt", ".py"),
        "Path": Path,
        "save_merged_model": save_merged_model,
        "_ensure_hub_repo_visibility": lambda api, repo_id, private: None,
        "_PUSH_MERGED_DEFAULT_COMMIT_MESSAGE": "default",
        "_PUSH_MERGED_DEFAULT_COMMIT_DESCRIPTION": "default",
    }
    push = _function(ROOT / "utils.py", "push_to_hub_merged", utils_ns)
    pkg = types.ModuleType("fakemlxpkg_own")
    pkg.__path__ = []
    utils_mod = types.ModuleType("fakemlxpkg_own.utils")
    utils_mod.push_to_hub_merged = push
    monkeypatch.setitem(sys.modules, "fakemlxpkg_own", pkg)
    monkeypatch.setitem(sys.modules, "fakemlxpkg_own.utils", utils_mod)
    loader_ns = {"__name__": "fakemlxpkg_own.loader", "__package__": "fakemlxpkg_own", "_refuse_offloaded": lambda *a: None}
    method = _function(ROOT / "loader.py", "_mlx_push_to_hub_merged", loader_ns)
    monkeypatch.chdir(tmp_path)
    return method, uploads


def _leftovers(folder):
    (folder / "checkpoint-500").mkdir(parents = True)
    (folder / "checkpoint-500" / "optimizer.pt").write_text("private")
    (folder / "model-q4_k_m[old].gguf").write_text("earlier export")
    (folder / "config.json").write_text("{}")  # rewritten by this push: must be uploaded
    (folder / "chat_template.jinja").write_text("t")  # sidecar a re-save skips: must be uploaded
    old = 1_000_000_000_000_000_000
    for p in folder.rglob("*"):
        if p.is_file():
            os.utime(p, ns = (old, old))


def test_implicit_push_uploads_only_this_push(monkeypatch, tmp_path):
    method, uploads = _wire(monkeypatch, tmp_path)
    _leftovers(tmp_path / "me" / "model")
    model = types.SimpleNamespace(weights = "w", _tokenizer = object())
    method(model, "me/model")
    method(model, "me/model", commit_message = "custom")  # upload_folder branch
    assert len(uploads) == 2
    for got in uploads:
        assert got == {"model.safetensors.index.json", "model.safetensors", "config.json", "chat_template.jinja"}, got


def test_explicit_save_directory_uploads_whole_folder(monkeypatch, tmp_path):
    method, uploads = _wire(monkeypatch, tmp_path)
    _leftovers(tmp_path / "out")
    model = types.SimpleNamespace(weights = "w", _tokenizer = object())
    method(model, "me/model", save_directory = "out")
    assert "checkpoint-500/optimizer.pt" in uploads[0] and "model.safetensors" in uploads[0]
