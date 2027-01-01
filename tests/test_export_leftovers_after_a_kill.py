# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A killed export cannot tidy up. The next save into its folder removes what it left, and nothing of the user's."""

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

from unsloth_zoo import private_staging as staging  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
assert Path(staging.__file__).resolve().parent == ROOT / "unsloth_zoo"


def _run(code, *args):
    env = dict(os.environ, PYTHONPATH = str(ROOT), CUDA_VISIBLE_DEVICES = "")
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code), *map(str, args)], env = env, capture_output = True, text = True)


def _dead_pid():
    child = subprocess.Popen([sys.executable, "-c", ""])
    child.wait()
    return child.pid


def _folder(parent, host, pid, age = 0):
    folder = parent / f".unsloth-merged-h{host}-{pid}-abc"
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(b"half")
    for path in (folder / "model.safetensors", folder):
        os.utime(path, (time.time() - age,) * 2)
    return folder


def test_only_folders_of_dead_processes_go(tmp_path):
    host, day = staging._host(), 24 * 3600
    gone = [_folder(tmp_path, host, _dead_pid()), _folder(tmp_path, "0" * 8, 1, age = 2 * day)]
    kept = [_folder(tmp_path, host, os.getpid()), _folder(tmp_path, "0" * 8, 2)]
    kept.append(_folder(tmp_path, "0" * 8, 3, age = 2 * day))
    (kept[-1] / "download").mkdir()
    (kept[-1] / "download" / "part").write_bytes(b"still written")
    for path in (kept[-1] / "download", kept[-1]):
        os.utime(path, (time.time() - 2 * day,) * 2)
    for name in (".unsloth-merged-mine", ".unsloth-previous-1", "merged", f".unsloth-merged-h{host}-{_dead_pid()}-my notes"):
        kept.append(tmp_path / name)
        kept[-1].mkdir()
    for name in ("model.safetensors", "notes.unsloth-tmp", ".unsloth-merged-h00000000-1-file"):
        kept.append(tmp_path / name)
        kept[-1].write_bytes(b"user")
    old, new = tmp_path / ".model.safetensors.unsloth-tmp", tmp_path / ".model-00001-of-00002.safetensors.unsloth-tmp"
    for path in (old, new):
        path.write_bytes(b"half")
    os.utime(old, (time.time() - 2 * day,) * 2)
    staging.clear_weights_staging(tmp_path)
    assert not any(path.exists() for path in (*gone, old))
    assert all(path.exists() for path in (*kept, new))
    staging.clear_weights_staging(tmp_path / "missing")


@pytest.mark.skipif(sys.platform != "linux", reason = "containers with their own process numbers")
def test_a_container_with_the_same_host_name_is_another_computer(tmp_path, monkeypatch):
    here, readlink = staging._host(), os.readlink
    for other in ("pid:[1]", OSError("no /proc")):
        def namespace(path, *args, **kwargs):
            if path != "/proc/self/ns/pid": return readlink(path, *args, **kwargs)
            if isinstance(other, OSError): raise other
            return other
        staging._host.cache_clear()
        with monkeypatch.context() as m:
            m.setattr(os, "readlink", namespace)
            theirs = _folder(tmp_path, staging._host(), _dead_pid())
        staging._host.cache_clear()
        assert staging._host() == here
        staging.clear_weights_staging(tmp_path)
        assert theirs.is_dir()


def test_uploads_leave_the_folder_out():
    from huggingface_hub.utils import filter_repo_objects
    from unsloth_zoo.mlx.push_files import files_not_to_push

    names = ["model.safetensors", "config.json", "sub/model.safetensors"]
    staged = [".unsloth-merged-h00000000-1-abc/model.safetensors", "sub/.unsloth-merged-h00000000-1-abc/model.safetensors"]
    for patterns in (list(staging.STAGING_NOT_TO_PUSH), files_not_to_push(".", set())):
        assert list(filter_repo_objects(names + staged, ignore_patterns = patterns)) == names


@pytest.mark.skipif(os.name == "nt", reason = "Windows keeps only the read-only bit")
def test_a_rewritten_shard_stays_private(tmp_path):
    from unsloth_zoo import saving_utils as S

    shard = tmp_path / "model.safetensors"
    save_file({"a.weight": torch.ones(4), "a.weight_scale": torch.ones(1)}, shard)
    shard.chmod(0o600)
    S._drop_resolved_fp8_scales_after_rewrite(str(tmp_path), [shard.name], {"a.weight"})
    assert list(load_file(shard)) == ["a.weight"] and shard.stat().st_mode & 0o777 == 0o600


@pytest.mark.skipif(os.name != "nt", reason = "only Windows limits a path to 260 characters")
def test_long_paths_on_windows(tmp_path):
    folder = str(tmp_path)
    while len(folder) < 200: folder = os.path.join(folder, "a" * 20)
    os.makedirs(folder)
    with staging.weights_staging(folder) as made:
        assert made.startswith("\\\\?\\") and os.path.dirname(made)[4:] == folder
        new = os.path.join(made, "model-00001-of-00002.safetensors")
        Path(new).write_bytes(b"whole")
        os.replace(new, os.path.join(folder, "model.safetensors"))
    assert os.listdir(folder) == ["model.safetensors"]


def test_a_link_with_such_a_name_is_left_alone(tmp_path):
    target = tmp_path / "data"
    target.mkdir()
    link = tmp_path / f".unsloth-merged-h{staging._host()}-{_dead_pid()}-abc"
    try:
        link.symlink_to(target, target_is_directory = True)
        old = tmp_path / ".model.safetensors.unsloth-tmp"
        old.symlink_to(target / "missing")
        os.utime(old, (time.time() - 48 * 3600,) * 2, follow_symlinks = False)
    except (OSError, NotImplementedError):
        pytest.skip("this system makes no symbolic links")
    staging.clear_weights_staging(tmp_path)
    assert link.is_symlink() and old.is_symlink() and target.is_dir()


def test_the_folder_goes_after_an_error(tmp_path):
    with pytest.raises(KeyError):
        with staging.weights_staging(tmp_path) as folder:
            Path(folder, "model.safetensors").write_bytes(b"half")
            raise KeyError
    assert list(tmp_path.iterdir()) == []


# Each stops its process while the new shard is half written.
_KILLED = {
    "copy": """
        import os, sys
        os.environ["UNSLOTH_IS_PRESENT"] = "1"
        from unsloth_zoo import saving_utils as S
        folder = sys.argv[1]
        writer = S._SinglePassShardWriter(os.path.join(folder, "base", "model.safetensors"), os.path.join(folder, "out", "model.safetensors"))
        writer._copy_to(64); writer._out.flush()
        os._exit(9)
    """,
    "rewrite": """
        import os, sys, torch
        os.environ["UNSLOTH_IS_PRESENT"] = "1"
        from unsloth_zoo import saving_utils as S
        S._ShardOnDisk.save = lambda self: os._exit(9)
        out = os.path.join(sys.argv[1], "out")
        S._drop_resolved_fp8_scales_after_rewrite(out, ["model.safetensors"], {"a.weight"})
    """,
    "cpu": """
        import os, sys, torch, transformers
        from unsloth_zoo.cpu import loader as L
        config = transformers.LlamaConfig(vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1,
                                          num_attention_heads = 2, num_key_value_heads = 2)
        torch.manual_seed(0)
        model = transformers.LlamaForCausalLM(config).to(torch.bfloat16)
        write = L._write_safetensors
        def killed(*args, **kwargs):
            write(*args, **kwargs)
            os._exit(9)
        if len(sys.argv) < 3: L._write_safetensors = killed
        L._save_merged(model, os.path.join(sys.argv[1], "out"), "merged_16bit")
    """,
}


@pytest.mark.parametrize("path", list(_KILLED))
def test_a_killed_save_leaves_only_its_own_folder(tmp_path, path):
    (tmp_path / "base").mkdir(), (tmp_path / "out").mkdir()
    tensors = {"a.weight": torch.arange(4096.0), "a.weight_scale": torch.ones(1)}
    save_file(tensors, tmp_path / "base" / "model.safetensors")
    save_file(tensors, tmp_path / "out" / "model.safetensors")
    (tmp_path / "out" / "mine.txt").write_text("user")
    done = _run(_KILLED[path], tmp_path)
    assert done.returncode == 9, done.stderr[-3000:]
    left = {p.name for p in (tmp_path / "out").iterdir()} - {"model.safetensors", "mine.txt"}
    assert len(left) == 1 and staging._STAGING_OWNER.match(left.pop())
    assert load_file(tmp_path / "out" / "model.safetensors").keys() == tensors.keys()  # the earlier export is whole

    if path == "cpu":
        done = _run(_KILLED[path], tmp_path, "finish")
        assert done.returncode == 0, done.stderr[-3000:]
    else:
        staging.clear_weights_staging(tmp_path / "out")
    names = {p.name for p in (tmp_path / "out").iterdir()}
    assert {"model.safetensors", "mine.txt"} <= names and not [n for n in names if n.startswith(".")]
