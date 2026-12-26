# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True, scope="module")
def _install_mlx_torch_shim():
    pytest.importorskip("torch")
    from mlx_simulation import simulate_mlx_on_torch
    simulate_mlx_on_torch()


def _export(monkeypatch, tmp_path, repo, **kwargs):
    import test_mlx_save_export_regressions as regressions
    import unsloth_zoo.mlx.utils as mutils
    assert Path(mutils.__file__).resolve() == ROOT / "unsloth_zoo" / "mlx" / "utils.py"
    regressions._stub_gguf_export(monkeypatch, tmp_path)
    out = tmp_path / "exports" / "out"
    kwargs.setdefault("quantization_method", ["q4_k_m", "bf16"])
    result = mutils.save_pretrained_gguf(types.SimpleNamespace(_hf_repo = repo), object(), out, **kwargs)
    return out, result


@pytest.mark.parametrize("repo, stem", [
    ("/models/Foo/", "Foo"),
    ("./Foo//", "Foo"),
    ("Foo/", "Foo"),
    ("/", "model"),
    (".", "model"),
    ("./", "model"),
    ("..", "model"),
])
def test_gguf_stays_inside_save_directory(monkeypatch, tmp_path, repo, stem):
    for _ in range(2):
        with monkeypatch.context() as patch:
            run = tmp_path / str(len(list(tmp_path.iterdir())))
            run.mkdir()
            out, result = _export(patch, run, repo)
        expected = [f"{stem}.BF16.gguf", f"{stem}.Q4_K_M.gguf"]
        assert [p.name for p in out.parent.iterdir()] == ["out"]
        assert sorted(p.name for p in out.iterdir()) == expected
        assert sorted(Path(f).name for f in result["gguf_files"]) == expected


@pytest.mark.parametrize("repo", [
    "org/Model-4bit", "Model", "/models/Foo", "./Foo.v1", "~/Foo", "org/a.gguf", "C:\\models\\Foo", ".hidden", "a b", None,
])
def test_normal_names_are_unchanged(monkeypatch, tmp_path, repo):
    out, _ = _export(monkeypatch, tmp_path, repo)
    stem = repo.split("/")[-1] if repo else "model"
    assert sorted(p.name for p in out.iterdir()) == [f"{stem}.BF16.gguf", f"{stem}.Q4_K_M.gguf"]


def test_push_uploads_the_export_of_a_trailing_slash_path(monkeypatch, tmp_path):
    import huggingface_hub
    import test_mlx_save_export_regressions as regressions
    import unsloth_zoo.mlx.utils as mutils

    uploaded = []

    class FakeApi:
        def __init__(self, token = None):
            pass

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id):
            uploaded.append(path_in_repo)

    regressions._stub_gguf_export(monkeypatch, tmp_path)
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(mutils, "_ensure_hub_repo_visibility", lambda *args: None)
    model = types.SimpleNamespace(_hf_repo = "/models/Foo/")
    mutils.push_to_hub_gguf(model, object(), tmp_path / "out", "me/repo", quantization_method = "q8_0")
    assert uploaded == ["Foo.Q8_0.gguf"]


def test_imatrix_that_the_export_would_overwrite_is_still_refused(monkeypatch, tmp_path):
    imatrix = tmp_path / "exports" / "out" / "Foo.Q4_K_M.gguf"
    imatrix.parent.mkdir(parents = True)
    imatrix.write_bytes(b"imatrix")
    with pytest.raises(RuntimeError, match = "is also where this export writes"):
        _export(monkeypatch, tmp_path, "/models/Foo/", quantization_method = "q4_k_m", imatrix_file = str(imatrix))
    assert imatrix.read_bytes() == b"imatrix"


@pytest.mark.parametrize("folder, fails", [("My-Model-7B", False), ("My-Model-7B", True), ("imatrix", False)])
@pytest.mark.parametrize("push", [False, True])
def test_the_converter_reads_a_folder_with_the_save_or_repo_name(monkeypatch, tmp_path, folder, fails, push):
    # llama.cpp writes that folder's name as general.name, which LM Studio and Ollama show.
    import tempfile
    import huggingface_hub
    import test_mlx_save_export_regressions as regressions
    import unsloth_zoo.llama_cpp as llama_cpp
    import unsloth_zoo.mlx.utils as mutils

    regressions._stub_gguf_export(monkeypatch, tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kwargs: types.SimpleNamespace(upload_file = lambda **kw: None))
    monkeypatch.setattr(mutils, "_ensure_hub_repo_visibility", lambda *args: None)
    convert, seen = llama_cpp.convert_to_gguf, []

    def record(**kwargs):
        seen.append(Path(kwargs["input_folder"]))
        assert (seen[0] / "config.json").is_file()
        if fails:
            raise OSError(28, "No space left on device")
        return convert(**kwargs)

    monkeypatch.setattr(llama_cpp, "convert_to_gguf", record)
    model = types.SimpleNamespace(_hf_repo = "org/Base")
    with pytest.raises(OSError) if fails else contextlib.nullcontext():
        if push:
            mutils.push_to_hub_gguf(model, object(), f"me/{folder}", f"me/{folder}", quantization_method = "f16")
        else:
            mutils.save_pretrained_gguf(model, object(), folder, quantization_method = "f16")
    assert seen[0].name == folder and scratch in seen[0].parents
    assert list(scratch.iterdir()) == []
