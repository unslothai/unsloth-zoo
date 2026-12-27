# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import stat
import sys

import pytest

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason = "symlink pre-planting is a POSIX shared-temp problem"
)


@pytest.fixture
def victim_file(tmp_path):
    path = tmp_path / "precious.txt"
    path.write_text("do not overwrite me")
    return path



def test_compiled_cache_write_does_not_follow_a_symlink(tmp_path, victim_file):
    from unsloth_zoo.compiler import _write_compiled_cache_file

    cache = tmp_path / "unsloth_compiled_cache"
    cache.mkdir()
    planted = cache / "UnslothSFTTrainer.py"
    os.symlink(victim_file, planted)

    _write_compiled_cache_file(str(planted), b"generated = 1\n")

    assert victim_file.read_text() == "do not overwrite me"
    assert not os.path.islink(planted)
    assert planted.read_bytes() == b"generated = 1\n"


def test_compiled_cache_write_refuses_a_fifo(tmp_path):
    """O_NOFOLLOW says nothing about a FIFO, so the fstat has to."""
    from unsloth_zoo.compiler import _write_compiled_cache_file

    cache = tmp_path / "cache"
    cache.mkdir()
    target = cache / "unsloth_compiled_module_llama.py"
    os.mkfifo(target)

    _write_compiled_cache_file(str(target), b"generated = 1\n")

    assert not stat.S_ISFIFO(os.lstat(target).st_mode)
    assert target.read_bytes() == b"generated = 1\n"


@pytest.fixture
def no_o_nofollow(monkeypatch):
    monkeypatch.delattr(os, "O_NOFOLLOW", raising = False)


def test_compiled_cache_write_refuses_a_symlink_without_o_nofollow(
    tmp_path, victim_file, no_o_nofollow,
):
    """Windows lacks O_NOFOLLOW, and O_TRUNC would truncate the victim before fstat."""
    from unsloth_zoo.compiler import _write_compiled_cache_file

    cache = tmp_path / "unsloth_compiled_cache"
    cache.mkdir()
    planted = cache / "UnslothSFTTrainer.py"
    os.symlink(victim_file, planted)

    _write_compiled_cache_file(str(planted), b"generated = 1\n")

    assert victim_file.read_text() == "do not overwrite me"
    assert not os.path.islink(planted)
    assert planted.read_bytes() == b"generated = 1\n"


def test_gpt_oss_marker_write_replaces_a_symlink_without_o_nofollow(
    tmp_path, victim_file, no_o_nofollow,
):
    from unsloth_zoo.temporary_patches import gpt_oss

    cache = tmp_path / "cache"
    cache.mkdir(mode = 0o700)
    marker = cache / gpt_oss._GPT_OSS_FLAVOR_MARKER
    os.symlink(victim_file, marker)

    gpt_oss._gpt_oss_write_marker(str(cache), "stock")

    assert victim_file.read_text() == "do not overwrite me"
    assert not os.path.islink(marker)
    assert marker.read_text() == "stock"


def test_visual_server_request_replaces_a_symlink_without_o_nofollow(
    monkeypatch, tmp_path, victim_file, no_o_nofollow,
):
    import unsloth_zoo.diffusion_studio.visual_engine as visual_engine

    monkeypatch.setattr(visual_engine.VisualServer, "_spawn", lambda self: None)
    monkeypatch.setattr(visual_engine, "_resolve_bin", lambda b: "/bin/true")
    monkeypatch.setattr(
        visual_engine, "_build_subprocess_env", lambda *a, **k: {"NGL": "0"},
    )

    planted = tmp_path / "planted.req"
    os.symlink(victim_file, planted)
    server = visual_engine.VisualServer("model.gguf", req_path = str(planted))

    class _Stdin:
        def write(self, _): pass
        def flush(self): pass

    class _Process:
        stdin = _Stdin()
        def poll(self): return None

    server.p = _Process()
    server._send([{"role": "user", "content": "secret"}], 1, 0)

    assert victim_file.read_text() == "do not overwrite me"
    assert not os.path.islink(planted)
    assert "secret" in planted.read_text()


def test_compiled_cache_write_still_writes_an_ordinary_file(tmp_path):
    from unsloth_zoo.compiler import _write_compiled_cache_file

    target = tmp_path / "plain.py"
    _write_compiled_cache_file(str(target), b"x = 2\n")
    assert target.read_bytes() == b"x = 2\n"



def test_gpt_oss_marker_skips_a_foreign_owned_cache_directory(tmp_path, monkeypatch):
    from unsloth_zoo.temporary_patches import gpt_oss

    hostile = tmp_path / "unsloth_compiled_cache"
    hostile.mkdir(mode = 0o777)
    os.chmod(hostile, 0o777)

    monkeypatch.setattr(
        gpt_oss, "_gpt_oss_cache_locations", lambda: [str(hostile)],
    )
    gpt_oss._sync_gpt_oss_compiled_flavor("stock")

    assert not (hostile / gpt_oss._GPT_OSS_FLAVOR_MARKER).exists(), (
        "the marker was written into a directory every local user can write"
    )


def test_gpt_oss_rejected_candidate_does_not_invalidate_a_good_cache(tmp_path, monkeypatch):
    """Anyone can pre-create the temp path, so a rejected one must not invalidate good caches."""
    from unsloth_zoo.temporary_patches import gpt_oss

    primary = tmp_path / "unsloth_compiled_cache"
    primary.mkdir(mode = 0o755)
    good = primary / (gpt_oss._GPT_OSS_COMPILED_MODULE + ".py")
    good.write_text("# valid, built for stock\n")
    (primary / gpt_oss._GPT_OSS_FLAVOR_MARKER).write_text("stock")

    decoy = tmp_path / "tmp_unsloth_compiled_cache"
    decoy.mkdir(mode = 0o777)
    os.chmod(decoy, 0o777)
    (decoy / (gpt_oss._GPT_OSS_COMPILED_MODULE + ".py")).write_text("# planted\n")

    monkeypatch.setattr(
        gpt_oss, "_gpt_oss_cache_locations", lambda: [str(primary), str(decoy)],
    )
    gpt_oss._sync_gpt_oss_compiled_flavor("stock")

    assert good.exists(), "a planted candidate deleted the valid primary cache"
    assert not (decoy / (gpt_oss._GPT_OSS_COMPILED_MODULE + ".py")).exists(), (
        "the rejected candidate's module should still be dropped where we can"
    )


def test_gpt_oss_group_member_can_update_a_marker_it_does_not_own(tmp_path, monkeypatch):
    from unsloth_zoo.temporary_patches import gpt_oss

    cache = tmp_path / "unsloth_compiled_cache"
    cache.mkdir(mode = 0o775)
    os.chmod(cache, 0o775)
    (cache / (gpt_oss._GPT_OSS_COMPILED_MODULE + ".py")).write_text("# stock build\n")
    marker = cache / gpt_oss._GPT_OSS_FLAVOR_MARKER
    marker.write_text("stock")
    os.chmod(marker, 0o400)     # what a marker owned by user A presents to user B

    monkeypatch.setattr(gpt_oss, "_gpt_oss_cache_locations", lambda: [str(cache)])
    gpt_oss._sync_gpt_oss_compiled_flavor("bnb4bit")

    assert marker.read_text() == "bnb4bit", "the marker still claims the old flavor"
    assert stat.S_IMODE(os.stat(marker).st_mode) & 0o020, (
        "a shared marker the next group member cannot rewrite is the same bug again"
    )
    assert not stat.S_IMODE(os.stat(marker).st_mode) & 0o002


def test_visual_server_cleans_its_directory_when_construction_fails(monkeypatch, tmp_path):
    import unsloth_zoo.diffusion_studio.visual_engine as visual_engine

    monkeypatch.setattr(visual_engine, "_resolve_bin", lambda b: "/bin/true")
    monkeypatch.setattr(
        visual_engine, "_build_subprocess_env", lambda *a, **k: {"NGL": "0"},
    )
    monkeypatch.setattr(visual_engine.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(visual_engine.os.path, "isdir", lambda p: False)

    def _explode(self):
        raise RuntimeError("visual server failed to start: ''")

    monkeypatch.setattr(visual_engine.VisualServer, "_spawn", _explode)

    with pytest.raises(RuntimeError):
        visual_engine.VisualServer("model.gguf")

    assert not [p for p in os.listdir(tmp_path) if p.startswith("dg_visual_")], (
        "a failed start left its private directory behind"
    )


def test_gpt_oss_marker_survives_a_group_writable_cache(tmp_path, monkeypatch):
    """umask 002 makes the cache 0775, which must keep accepting the marker."""
    from unsloth_zoo.temporary_patches import gpt_oss

    parent = tmp_path / "shared"
    parent.mkdir(mode = 0o775)
    os.chmod(parent, 0o775)
    cache = parent / "unsloth_compiled_cache"
    cache.mkdir(mode = 0o775)
    os.chmod(cache, 0o775)

    monkeypatch.setattr(gpt_oss, "_gpt_oss_cache_locations", lambda: [str(cache)])
    gpt_oss._sync_gpt_oss_compiled_flavor("stock")

    assert (cache / gpt_oss._GPT_OSS_FLAVOR_MARKER).read_text() == "stock"


def test_gpt_oss_marker_skips_a_cache_owned_by_another_user(tmp_path, monkeypatch):
    from unsloth_zoo.temporary_patches import gpt_oss

    cache = tmp_path / "unsloth_compiled_cache"
    cache.mkdir(mode = 0o755)
    # Capture euid first: a lambda calling the patched os.geteuid() recurses, silently.
    other_uid = os.geteuid() + 1
    monkeypatch.setattr(gpt_oss.os, "geteuid", lambda: other_uid)

    monkeypatch.setattr(gpt_oss, "_gpt_oss_cache_locations", lambda: [str(cache)])
    gpt_oss._sync_gpt_oss_compiled_flavor("stock")

    assert not (cache / gpt_oss._GPT_OSS_FLAVOR_MARKER).exists()


def test_gpt_oss_keeps_a_group_shared_cache_built_by_another_user(tmp_path, monkeypatch):
    """A 0775 group cache belongs to its first builder; user B must not destroy the module."""
    from unsloth_zoo.temporary_patches import gpt_oss

    cache = tmp_path / "unsloth_compiled_cache"
    cache.mkdir(mode = 0o775)
    os.chmod(cache, 0o775)
    module = cache / (gpt_oss._GPT_OSS_COMPILED_MODULE + ".py")
    module.write_text("# built by user A\n")
    (cache / gpt_oss._GPT_OSS_FLAVOR_MARKER).write_text("stock")

    other_uid = os.geteuid() + 1
    monkeypatch.setattr(gpt_oss.os, "geteuid", lambda: other_uid)
    monkeypatch.setattr(gpt_oss, "_gpt_oss_cache_locations", lambda: [str(cache)])
    assert os.lstat(cache).st_gid in set(os.getgroups()) | {os.getgid()}, (
        "the fixture cannot model a group-shared cache on this runner"
    )

    gpt_oss._sync_gpt_oss_compiled_flavor("stock")

    assert module.exists(), "a group member deleted the shared compiled module"
    assert (cache / gpt_oss._GPT_OSS_FLAVOR_MARKER).read_text() == "stock"


def test_gpt_oss_untrusted_cache_still_forces_regeneration(tmp_path, monkeypatch):
    """The compiler imports the stale module ungated, so regeneration must still be forced."""
    from unsloth_zoo.temporary_patches import gpt_oss

    cache = tmp_path / "unsloth_compiled_cache"
    cache.mkdir(mode = 0o777)
    os.chmod(cache, 0o777)
    module = cache / (gpt_oss._GPT_OSS_COMPILED_MODULE + ".py")
    module.write_text("# built for bnb4bit\n")
    (cache / gpt_oss._GPT_OSS_FLAVOR_MARKER).write_text("bnb4bit")

    monkeypatch.setattr(gpt_oss, "_gpt_oss_cache_locations", lambda: [str(cache)])
    gpt_oss._sync_gpt_oss_compiled_flavor("stock")

    assert not module.exists(), (
        "the stale compiled module survived a flavor switch in a rejected cache"
    )


def test_gpt_oss_marker_write_does_not_follow_a_symlink(tmp_path, victim_file):
    from unsloth_zoo.temporary_patches import gpt_oss

    cache = tmp_path / "cache"
    cache.mkdir(mode = 0o700)
    os.symlink(victim_file, cache / gpt_oss._GPT_OSS_FLAVOR_MARKER)

    with pytest.raises(OSError):
        gpt_oss._gpt_oss_write_marker(str(cache), "stock")
    assert victim_file.read_text() == "do not overwrite me"


def test_gpt_oss_marker_write_refuses_a_fifo(tmp_path):
    """Without O_NONBLOCK the FIFO open hangs; with a reader it succeeds."""
    from unsloth_zoo.temporary_patches import gpt_oss

    cache = tmp_path / "cache"
    cache.mkdir(mode = 0o700)
    marker = cache / gpt_oss._GPT_OSS_FLAVOR_MARKER
    os.mkfifo(marker)

    with pytest.raises(OSError):
        gpt_oss._gpt_oss_write_marker(str(cache), "stock")
    assert stat.S_ISFIFO(os.lstat(marker).st_mode), "the FIFO should be refused, not replaced"


def test_gpt_oss_marker_replaces_a_fifo_in_a_shared_cache(tmp_path):
    """Replacement removes the FIFO; in-place writing would go into the pipe."""
    from unsloth_zoo.temporary_patches import gpt_oss

    cache = tmp_path / "cache"
    cache.mkdir(mode = 0o775)
    os.chmod(cache, 0o775)
    marker = cache / gpt_oss._GPT_OSS_FLAVOR_MARKER
    os.mkfifo(marker)

    gpt_oss._gpt_oss_write_marker(str(cache), "stock")

    assert not stat.S_ISFIFO(os.lstat(marker).st_mode)
    assert marker.read_text() == "stock"


def test_visual_server_request_write_refuses_to_block_on_a_fifo(monkeypatch, tmp_path):
    import unsloth_zoo.diffusion_studio.visual_engine as visual_engine

    monkeypatch.setattr(visual_engine.VisualServer, "_spawn", lambda self: None)
    monkeypatch.setattr(visual_engine, "_resolve_bin", lambda b: "/bin/true")
    monkeypatch.setattr(
        visual_engine, "_build_subprocess_env", lambda *a, **k: {"NGL": "0"},
    )

    planted = tmp_path / "planted.req"
    os.mkfifo(planted)
    server = visual_engine.VisualServer("model.gguf", req_path = str(planted))

    class _Stdin:
        def write(self, _): pass
        def flush(self): pass

    class _Process:
        stdin = _Stdin()
        def poll(self): return None

    server.p = _Process()
    with pytest.raises(OSError):
        server._send([{"role": "user", "content": "hello"}], 1, 0)


def test_visual_server_request_refuses_a_fifo_someone_is_reading(monkeypatch, tmp_path):
    """O_NONBLOCK passes a FIFO that has a reader; only fstat refuses it."""
    import threading
    import unsloth_zoo.diffusion_studio.visual_engine as visual_engine

    monkeypatch.setattr(visual_engine.VisualServer, "_spawn", lambda self: None)
    monkeypatch.setattr(visual_engine, "_resolve_bin", lambda b: "/bin/true")
    monkeypatch.setattr(
        visual_engine, "_build_subprocess_env", lambda *a, **k: {"NGL": "0"},
    )

    planted = tmp_path / "planted.req"
    os.mkfifo(planted)
    holder = {}

    def eavesdrop():
        holder["fd"] = os.open(str(planted), os.O_RDONLY)

    reader = threading.Thread(target = eavesdrop, daemon = True)
    reader.start()

    server = visual_engine.VisualServer("model.gguf", req_path = str(planted))

    class _Stdin:
        def write(self, _): pass
        def flush(self): pass

    class _Process:
        stdin = _Stdin()
        def poll(self): return None

    server.p = _Process()
    try:
        with pytest.raises(OSError):
            server._send([{"role": "user", "content": "secret"}], 1, 0)
    finally:
        if "fd" in holder:
            os.close(holder["fd"])


def test_gpt_oss_marker_is_written_into_a_directory_we_own(tmp_path, monkeypatch):
    from unsloth_zoo.temporary_patches import gpt_oss

    cache = tmp_path / "cache"
    cache.mkdir(mode = 0o700)
    monkeypatch.setattr(gpt_oss, "_gpt_oss_cache_locations", lambda: [str(cache)])

    gpt_oss._sync_gpt_oss_compiled_flavor("bnb4bit")

    marker = cache / gpt_oss._GPT_OSS_FLAVOR_MARKER
    assert marker.read_text() == "bnb4bit"
    assert stat.S_IMODE(os.stat(marker).st_mode) & 0o077 == 0



def test_visual_server_request_path_is_private_and_unpredictable(monkeypatch, tmp_path):
    import unsloth_zoo.diffusion_studio.visual_engine as visual_engine

    monkeypatch.setattr(visual_engine.VisualServer, "_spawn", lambda self: None)
    monkeypatch.setattr(visual_engine, "_resolve_bin", lambda b: "/bin/true")
    monkeypatch.setattr(
        visual_engine, "_build_subprocess_env",
        lambda *a, **k: {"NGL": "0"},
    )
    monkeypatch.setattr(visual_engine.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(visual_engine.os.path, "isdir", lambda p: False)

    server = visual_engine.VisualServer("model.gguf")
    try:
        assert f"dg_visual_{os.getpid()}.req" not in server.req
        directory = os.path.dirname(server.req)
        assert stat.S_IMODE(os.stat(directory).st_mode) & 0o077 == 0, (
            "the request directory is readable or writable by other local users"
        )

        server.p = None
        monkeypatch.setattr(
            visual_engine.VisualServer, "restart", lambda self: None,
        )

        class _Stdin:
            def write(self, _): pass
            def flush(self): pass

        class _Process:
            stdin = _Stdin()
            def poll(self): return None

        server.p = _Process()
        server._send([{"role": "user", "content": "hello"}], 1, 0)
        assert stat.S_IMODE(os.stat(server.req).st_mode) & 0o077 == 0
    finally:
        if server._req_dir is not None:
            import shutil
            shutil.rmtree(server._req_dir, ignore_errors = True)


def test_visual_server_request_write_does_not_follow_a_symlink(
    monkeypatch, tmp_path, victim_file,
):
    import unsloth_zoo.diffusion_studio.visual_engine as visual_engine

    monkeypatch.setattr(visual_engine.VisualServer, "_spawn", lambda self: None)
    monkeypatch.setattr(visual_engine, "_resolve_bin", lambda b: "/bin/true")
    monkeypatch.setattr(
        visual_engine, "_build_subprocess_env", lambda *a, **k: {"NGL": "0"},
    )

    planted = tmp_path / "dg_visual_planted.req"
    os.symlink(victim_file, planted)
    server = visual_engine.VisualServer("model.gguf", req_path = str(planted))

    class _Stdin:
        def write(self, _): pass
        def flush(self): pass

    class _Process:
        stdin = _Stdin()
        def poll(self): return None

    server.p = _Process()
    with pytest.raises(OSError):
        server._send([{"role": "user", "content": "secret"}], 1, 0)
    assert victim_file.read_text() == "do not overwrite me"
