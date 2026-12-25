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

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SHA = "a" * 40
SHARDS = [f"model-0000{i}-of-00003.safetensors" for i in range(1, 4)]
LAST = SHARDS[-1]
SHARD_BYTES = 1 << 20


def _shard(index: int) -> bytes:
    data = bytes([index]) * (SHARD_BYTES - 200)
    header = json.dumps(
        {f"w{index}": {"dtype": "U8", "shape": [len(data)], "data_offsets": [0, len(data)]}}
    ).encode().ljust(192)
    return len(header).to_bytes(8, "little") + header + data


FILES = {name: _shard(i) for i, name in enumerate(SHARDS, 1)}
FILES["config.json"] = b"{}"
FILES["model.safetensors.index.json"] = json.dumps(
    {"metadata": {}, "weight_map": {f"w{i}": name for i, name in enumerate(SHARDS, 1)}}
).encode()


def _etag(name: str) -> str:
    return hashlib.sha256(FILES[name]).hexdigest()


@pytest.fixture
def hub():
    sent: dict = {}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _json(self, value):
            body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self._json([])

        def do_GET(self):
            path = self.path.split("?")[0]
            if path.startswith("/api/"):
                if "/tree/" in path:
                    return self._json([
                        {"type": "file", "path": name, "size": len(body), "oid": _etag(name)[:40],
                         "lfs": {"oid": _etag(name), "size": len(body), "pointerSize": 130}}
                        for name, body in FILES.items()
                    ])
                return self._json({
                    "id": "fake/r", "modelId": "fake/r", "sha": SHA, "private": False,
                    "siblings": [{"rfilename": name} for name in FILES],
                })
            found = re.match(r"/fake/r/resolve/[^/]+/(.+)", path)
            if found is None or found[1] not in FILES:
                self.send_error(404)
                return
            body = FILES[found[1]]
            wanted = re.match(r"bytes=(\d+)-", self.headers.get("Range") or "")
            start = int(wanted[1]) if wanted else 0
            self.send_response(206 if start else 200)
            self.send_header("ETag", f'"{_etag(found[1])}"')
            self.send_header("X-Repo-Commit", SHA)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(body) - start))
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body[start:])
                sent.setdefault(found[1], []).append(len(body) - start)

        do_HEAD = do_GET

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", sent
    server.shutdown()
    server.server_close()


_PROGRAM = """
import logging, sys
from unsloth_zoo_downloads import hf_xet_fallback as xf
if __name__ == "__main__":
    logging.basicConfig(level = logging.INFO)
    if sys.argv[1] == "file":
        for name in sys.argv[2:]:
            xf.hf_hub_download_with_xet_fallback("fake/r", name, token = None)
    else:
        print("SNAPSHOT", xf.snapshot_download_with_xet_fallback("fake/r"))
"""


def _run(tmp_path: Path, endpoint: str, *args: str) -> "subprocess.CompletedProcess":
    program = tmp_path / "program.py"
    program.write_text(_PROGRAM)
    root = str(Path(__file__).resolve().parents[1])
    env = {
        **os.environ,
        "HF_ENDPOINT": endpoint,
        "HF_HOME": str(tmp_path / "home"),
        "HF_HUB_CACHE": str(tmp_path / "hub"),
        "HF_HUB_DISABLE_XET": "1",
        "HF_HUB_OFFLINE": "0",
        "NO_PROXY": "127.0.0.1",
        "UNSLOTH_ZOO_DISABLE_GPU_INIT": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")])),
    }
    done = subprocess.run(
        [sys.executable, str(program), *args], env = env, capture_output = True, text = True, timeout = 240,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return done


@pytest.mark.parametrize("spelling", ["{etag}.0a1b2c3d.incomplete", "{etag}.incomplete"])
def test_finished_files_are_not_fetched_again_beside_another_download(hub, tmp_path, spelling):
    """The partial is fresh and not ours, so it may be a live download: it is neither deleted by us nor resumed."""
    endpoint, sent = hub
    _run(tmp_path, endpoint, "file", *(name for name in FILES if name != LAST))
    blobs = tmp_path / "hub" / "models--fake--r" / "blobs"
    # Damaged on purpose: a resume would keep these bytes at the front of the shard.
    (blobs / spelling.format(etag = _etag(LAST))).write_bytes(b"\xff" * 4096)
    sent.clear()

    done = _run(tmp_path, endpoint, "snapshot")

    assert sent == {LAST: [SHARD_BYTES]}, "only the missing shard, once, from its first byte"
    snapshot = Path(done.stdout.split("SNAPSHOT ", 1)[1].strip())
    for name, body in FILES.items():
        assert (snapshot / name).read_bytes() == body, name
    # Unique names are never resumed by any hub, so they are no reason for a warning.
    assert ("Unsafe partial" in done.stderr) is (spelling == "{etag}.incomplete")


def test_a_hub_that_cannot_be_told_falls_back_to_the_forced_download(monkeypatch):
    from huggingface_hub import file_download
    import huggingface_hub

    from unsloth_zoo_downloads import hf_xet_fallback as xf

    seen: dict = {}
    monkeypatch.delattr(file_download, "_download_to_tmp_and_move")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: seen.update(kwargs) or "path")
    xf._child_download(
        kind = "snapshot", params = {"repo_id": "fake/r", "_restart_partials": True}, token = None, repo_type = "model",
    )
    assert seen["force_download"] is True


def test_a_partial_that_appears_between_http_attempts_restarts_only_its_file(monkeypatch, tmp_path):
    from unsloth_zoo_downloads import hf_xet_fallback as xf

    for name in ("ab.0a1b2c3d.incomplete", "ab.incomplete"):
        calls: list = []

        def attempt(repo_id, *, params, **kwargs):
            calls.append((bool(params.get("force_download")), bool(params.get("_restart_partials"))))
            return ("crashed", "died") if len(calls) == 1 else ("ok", "path")

        monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "0")
        monkeypatch.setattr(xf, "_run_download_attempt", attempt)
        monkeypatch.setattr(xf, "_no_incomplete_blobs_confirmed", lambda *a, **k: True)
        monkeypatch.setattr(xf, "_incomplete_partial_names", lambda *a, name = name, **k: {name})
        monkeypatch.setattr(xf, "xet_force_disabled", lambda: True)
        xf._download_with_xet_fallback(
            repo_id = "fake/r", label = "fake/r", kind = "snapshot", params = {"cache_dir": str(tmp_path)},
            token = None, repo_type = "model", cancel_event = None, stall_timeout = 30.0, interval = 0.05,
            grace_period = 0.1, on_status = None, prepare_for_http_fn = lambda *a: None,
        )
        assert calls == [(False, False), (False, True)], name


@pytest.mark.parametrize("name", ["ab.0a1b2c3d.incomplete", "ab.incomplete"])
def test_the_restart_is_released_once_the_partial_is_gone(monkeypatch, tmp_path, name):
    from unsloth_zoo_downloads import hf_xet_fallback as xf

    calls: list = []

    def attempt(repo_id, *, params, **kwargs):
        calls.append((bool(params.get("force_download")), bool(params.get("_restart_partials"))))
        return ("crashed", "died") if len(calls) == 1 else ("ok", "path")

    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "0")
    monkeypatch.setattr(xf, "_run_download_attempt", attempt)
    monkeypatch.setattr(xf, "_no_incomplete_blobs_confirmed", lambda *a, **k: False)
    monkeypatch.setattr(xf, "_clear_unsafe_partials_for_http", lambda *a, **k: {name})
    monkeypatch.setattr(xf, "_incomplete_partial_names", lambda *a, **k: set())
    monkeypatch.setattr(xf, "xet_force_disabled", lambda: True)
    xf._download_with_xet_fallback(
        repo_id = "fake/r", label = "fake/r", kind = "snapshot", params = {"cache_dir": str(tmp_path)},
        token = None, repo_type = "model", cancel_event = None, stall_timeout = 30.0, interval = 0.05,
        grace_period = 0.1, on_status = None, prepare_for_http_fn = lambda *a: None,
    )
    assert calls == [(False, True), (False, False)]
