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


"""A huggingface_hub wrapper's retry decision and message must come from the error inside; tested over a local HTTP server."""

from __future__ import annotations

import errno
import hashlib
import http.server
import threading
import time
import types as _types

import pytest

from unsloth_zoo_downloads import hf_xet_fallback as xf


REPO = "someone/some-model"
FILE = "model.safetensors"
COMMIT = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
BODY = b"\xa5" * 4096
ETAG = hashlib.sha256(BODY).hexdigest()
TOKEN = "hf_" + "a1B2c3D4" * 4  # secret-scrub: allow
HIDDEN = "due to the above error"
RETRY = "transient HTTP error, retrying"
NO_ANSWER = "no answer from the Hub, trying again"


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _answer(self):
        hub = self.server.hub
        mode = "hang" if hub.silent(self.command, self.path) else hub.mode
        hub.requests.append((self.command, self.path, mode))
        if mode == "drop":
            self.close_connection = True
            return
        if mode == "hang":
            hub.release.wait(30)
            self.close_connection = True
            return
        body, headers = BODY, {
            "X-Repo-Commit": COMMIT, "ETag": f'"{ETAG}"', "Content-Type": "application/octet-stream",
        }
        if self.path.startswith("/api/"):
            body = (
                '{"id": "%s", "sha": "%s", "siblings": [{"rfilename": "%s"}]}' % (REPO, COMMIT, FILE)
            ).encode()
            if "/tree/" in self.path:
                body = (
                    '[{"type": "file", "path": "%s", "size": %d, "oid": "%s"}]' % (FILE, len(BODY), ETAG[:40])
                ).encode()
            headers["Content-Type"] = "application/json"
        status = 200
        if isinstance(mode, tuple):
            status, extra = mode
            body, headers = b"{}", {"Content-Type": "application/json", **extra}
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    do_HEAD = do_GET = _answer


class _Hub:
    def __init__(self, monkeypatch, cache_dir):
        self.mode, self.requests, self.statuses = "ok", [], []
        self.release = threading.Event()
        self.cache_dir = cache_dir
        self.on_retry = lambda: None
        self.silent = lambda command, path: False
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self._server.hub = self
        threading.Thread(target = self._server.serve_forever, daemon = True).start()
        # A spawned download child reads these when it imports huggingface_hub.
        for key, value in {
            "HF_ENDPOINT": f"http://127.0.0.1:{self._server.server_address[1]}",
            "HF_HUB_ETAG_TIMEOUT": "1",
            "UNSLOTH_DISABLE_XET": "1",
            "UNSLOTH_HTTP_RETRY_BACKOFF": "0",
            "NO_PROXY": "127.0.0.1",
            "no_proxy": "127.0.0.1",
        }.items():
            monkeypatch.setenv(key, value)
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "UNSLOTH_HTTP_ATTEMPTS", "UNSLOTH_STABLE_DOWNLOADS"):
            monkeypatch.delenv(key, raising = False)

    def _status(self, message):
        if RETRY in message or NO_ANSWER in message:
            self.statuses.append(message)
            self.on_retry()

    def recover(self):
        self.mode = "ok"
        self.release.set()

    def file(self, **kwargs):
        return xf.hf_hub_download_with_xet_fallback(
            REPO, FILE, TOKEN, cache_dir = str(self.cache_dir), on_status = self._status, **kwargs
        )

    def snapshot(self, **kwargs):
        return xf.snapshot_download_with_xet_fallback(
            REPO, token = TOKEN, cache_dir = str(self.cache_dir), on_status = self._status, **kwargs
        )

    def close(self):
        self.release.set()
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def hub(monkeypatch, tmp_path):
    # An absent cache folder counts as unreadable and forces the download by itself.
    (tmp_path / "hub").mkdir()
    hub = _Hub(monkeypatch, tmp_path / "hub")
    yield hub
    hub.close()


@pytest.mark.parametrize("fault", ["hang", "drop"])
def test_a_short_fault_during_a_forced_download_is_retried(hub, fault):
    hub.mode, hub.on_retry = fault, hub.recover
    path = hub.file(force_download = True)
    with open(path, "rb") as f:
        assert f.read() == BODY
    assert len(hub.statuses) == 1


def test_a_short_fault_during_a_forced_snapshot_is_retried(hub):
    hub.mode, hub.on_retry = "drop", hub.recover
    assert hub.snapshot(force_download = True, allow_patterns = [FILE])
    assert len(hub.statuses) == 1
    assert any(mode == "ok" for _, _, mode in hub.requests)


def test_a_short_fault_after_a_partial_that_could_not_be_cleared_is_retried(hub):
    """A fresh partial may belong to another process, so it is kept and the download is forced; nobody asked for that."""
    blobs = hub.cache_dir / ("models--" + REPO.replace("/", "--")) / "blobs"
    blobs.mkdir(parents = True)
    (blobs / (ETAG + xf.INCOMPLETE_SUFFIX)).write_bytes(b"\x00" * 1024)
    hub.mode, hub.on_retry = "hang", hub.recover
    with open(hub.file(), "rb") as f:
        assert f.read() == BODY
    assert len(hub.statuses) == 1


def _silent_for(hub, matches, count):
    """The first count matching requests never get an answer; every other one does."""
    seen = []

    def silent(command, path):
        if not matches(command, path):
            return False
        seen.append(path)
        return len(seen) <= count

    hub.silent = silent
    return seen


@pytest.mark.parametrize("listing", ["/revision/", "/tree/"])
def test_one_listing_request_without_an_answer_does_not_end_a_whole_repo_download(hub, monkeypatch, listing):
    """huggingface_hub lists a repo without a timeout, so the same process has to ask on a second connection."""
    monkeypatch.setenv("UNSLOTH_XET_CONNECT_TIMEOUT", "25")
    asked = _silent_for(hub, lambda command, path: path.startswith("/api/models/") and listing in path, 1)
    assert hub.snapshot(allow_patterns = [FILE])
    if not asked:
        pytest.skip(reason = "this huggingface_hub lists the files with the first request")
    assert len(asked) == 2 and hub.statuses == []


def test_a_file_is_asked_for_again_before_the_long_timeout(hub, monkeypatch):
    if not hasattr(pytest.importorskip("huggingface_hub.file_download"), "_ETAG_RETRY_TIMEOUT"):
        pytest.skip(reason = "this huggingface_hub keeps its short timeout for every request")
    monkeypatch.setenv("UNSLOTH_XET_CONNECT_TIMEOUT", "25")
    asked = _silent_for(hub, lambda command, path: command == "HEAD", 2)
    with open(hub.file(), "rb") as f:
        assert f.read() == BODY
    assert len(asked) == 3 and hub.statuses == []


def test_a_hub_that_asks_for_a_pause_is_not_asked_again_during_it(hub):
    if not hasattr(pytest.importorskip("huggingface_hub.file_download"), "_ETAG_RETRY_TIMEOUT"):
        pytest.skip(reason = "this huggingface_hub never retries a refused file request by itself")
    asked = []

    def silent(command, path):
        if command == "HEAD":
            asked.append(time.monotonic())
            hub.mode = (429, {"Retry-After": "11"}) if len(asked) <= 2 else "ok"
        return False

    hub.silent = silent
    assert hub.file()
    assert len(asked) == 3 and asked[2] - asked[1] >= 11


@pytest.mark.parametrize("kind", ["file", "snapshot"])
def test_a_hub_that_stays_silent_gets_a_second_process(hub, monkeypatch, kind):
    monkeypatch.setenv("UNSLOTH_XET_CONNECT_TIMEOUT", "10")
    hub.mode, hub.on_retry = "hang", hub.recover
    assert hub.file() if kind == "file" else hub.snapshot(allow_patterns = [FILE])
    assert len(hub.statuses) == 1


def test_a_hub_that_never_answers_ends_after_two_processes(hub, monkeypatch):
    monkeypatch.setenv("UNSLOTH_XET_CONNECT_TIMEOUT", "10")
    hub.silent = lambda command, path: True
    with pytest.raises(xf.DownloadStallError, match = "check your (network )?connection"):
        hub.file()
    assert len(hub.statuses) == 1


def test_a_slow_answer_is_never_cut(monkeypatch):
    monkeypatch.setattr(xf, "_ASK_AGAIN_PAUSES", (0.05, 0.05))
    started, release = [], threading.Event()

    def ask():
        started.append(len(started))
        if started[-1] == 0:
            threading.Timer(0.5, release.set).start()
            release.wait(30)
            return "first"
        threading.Event().wait(30)

    assert xf._ask_again_while_silent(ask) == "first"
    assert len(started) == 3, "the number of extra requests has a limit"


@pytest.mark.parametrize("returned", [False, True])
def test_a_transient_error_of_a_later_request_does_not_beat_a_slow_answer(monkeypatch, returned):
    monkeypatch.setattr(xf, "_ASK_AGAIN_PAUSES", (0.05,))
    failed, started = threading.Event(), []

    def ask():
        started.append(1)
        if len(started) == 1:
            assert failed.wait(30)
            time.sleep(0.2)
            return "slow"
        failed.set()
        if returned:
            return None, ConnectionError("reset")
        raise ConnectionError("reset")

    assert xf._ask_again_while_silent(ask) == "slow"


def test_a_lasting_error_of_a_later_request_ends_the_wait_and_the_last_transient_one_is_raised(monkeypatch):
    monkeypatch.setattr(xf, "_ASK_AGAIN_PAUSES", (0.05,))
    release, started = threading.Event(), []

    def ask(error):
        started.append(1)
        if len(started) % 2:
            release.wait(0.5)
        raise error

    with pytest.raises(PermissionError):
        xf._ask_again_while_silent(lambda: ask(PermissionError(errno.EACCES, "no")))
    with pytest.raises(ConnectionError):
        xf._ask_again_while_silent(lambda: ask(ConnectionError("reset")))


def test_a_long_listing_that_is_arriving_is_not_asked_for_again(monkeypatch):
    monkeypatch.setattr(xf, "_ASK_AGAIN_PAUSES", (0.2, 0.05))
    started = []

    def ask():
        started.append(1)
        xf._the_hub_is_not_silent()
        time.sleep(0.6)
        return "all pages"

    assert xf._ask_again_while_silent(ask) == "all pages"
    assert len(started) == 1


def test_a_hub_without_these_names_is_left_alone(monkeypatch):
    file_download = pytest.importorskip("huggingface_hub.file_download")
    from huggingface_hub import HfApi
    from huggingface_hub.utils import _http

    # setattr first: the patch writes to these, and monkeypatch restores them
    for owner, name in (
        (HfApi, "repo_info"), (HfApi, "list_repo_tree"), (file_download, "_get_metadata_or_catch_error"), (_http, "time"),
    ):
        monkeypatch.setattr(owner, name, getattr(owner, name))
        monkeypatch.delattr(owner, name)
    xf._ask_the_hub_again_while_silent()
    assert not hasattr(HfApi, "repo_info") and not hasattr(_http, "time")


def test_an_answer_in_time_is_asked_for_once_and_an_error_keeps_its_type():
    calls = []
    assert xf._ask_again_while_silent(lambda: calls.append(1) or "answer") == "answer"
    assert calls == [1]

    def refuse():
        raise PermissionError(errno.EACCES, "no")

    with pytest.raises(PermissionError):
        xf._ask_again_while_silent(refuse)


def test_a_lasting_fault_names_its_reason_after_the_last_attempt(hub):
    hub.mode = "hang"
    with pytest.raises(xf.DownloadTransportError) as info:
        hub.file(force_download = True)
    assert len(hub.statuses) == 1, "two HTTP attempts by default"
    text = str(info.value)
    assert HIDDEN not in text and "timeout" in text.lower(), text
    assert TOKEN not in text


@pytest.mark.parametrize("status, headers, error", [
    (403, {"X-Error-Code": "GatedRepo", "X-Error-Message": "Access to this model is restricted"}, "GatedRepoError"),
    (401, {"X-Error-Code": "RepoNotFound"}, "RepositoryNotFoundError"),
    (404, {"X-Error-Code": "EntryNotFound", "X-Repo-Commit": COMMIT}, "EntryNotFoundError"),
    (403, {}, "HfHubHTTPError"),
])
def test_a_refusal_during_a_forced_download_is_not_repeated(hub, status, headers, error):
    errors = pytest.importorskip("huggingface_hub.errors")
    hub.mode = (status, headers)
    with pytest.raises(getattr(errors, error)) as info:
        hub.file(force_download = True)
    assert hub.statuses == []
    assert HIDDEN not in str(info.value) and str(status) in str(info.value), info.value


def test_a_refusal_without_force_is_not_repeated(hub):
    """huggingface_hub words a 403 as a connection problem, which used to buy a second attempt."""
    errors = pytest.importorskip("huggingface_hub.errors")
    hub.mode = (403, {})
    with pytest.raises(errors.LocalEntryNotFoundError) as info:
        hub.file()
    assert hub.statuses == []
    assert "403" in str(info.value)


def test_stop_during_the_retry_starts_no_further_attempt(hub):
    cancel = threading.Event()
    hub.mode = "hang"

    def _stop():
        cancel.set()
        hub.recover()

    hub.on_retry = _stop
    with pytest.raises(RuntimeError, match = "Cancelled"):
        hub.file(force_download = True, cancel_event = cancel)
    assert not any(mode == "ok" for _, _, mode in hub.requests)


def _client_error(name, message, base = Exception, module = "httpx", **attrs):
    return type(name, (base,), {"__module__": module, **attrs})(message)


def _httpx_error(name, message):
    network = type("NetworkError", (Exception,), {"__module__": "httpx"})
    return _client_error(name, message, network)


def _hub_error(name, message, status = None):
    response = _types.SimpleNamespace(status_code = status)
    return _client_error(name, message, module = "huggingface_hub.errors", response = response)


def _forced(cause):
    error = ValueError("Force download failed due to the above error.")
    error.__cause__ = cause
    return error


def _located(cause):
    error = _hub_error(
        "LocalEntryNotFoundError",
        "An error happened while trying to locate the file on the Hub and we cannot find the requested files in the "
        "local cache. Please check your connection and try again or make sure your Internet connection is on.",
    )
    error.__cause__ = cause
    return error


_RETRY = [
    _httpx_error("ConnectError", "[Errno 111] Connection refused"),
    _httpx_error("ConnectError", "[Errno 11001] getaddrinfo failed"),
    _httpx_error("ReadError", ""),
    _client_error("ReadTimeout", "The read operation timed out"),
    _hub_error("HfHubHTTPError", "Server error '503 Service Unavailable'", 503),
    _hub_error("HfHubHTTPError", "Too many requests", 429),
]
_FATAL = [
    _hub_error("HfHubHTTPError", "Client error '403 Forbidden'", 403),
    _hub_error("GatedRepoError", "403 Client Error.", 403),
    _hub_error("RepositoryNotFoundError", "401 Client Error.", 401),
    _hub_error("OfflineModeIsEnabled", "Cannot reach https://huggingface.co: offline mode is enabled."),
    OSError(errno.ENOSPC, "No space left on device"),
    PermissionError(errno.EACCES, "Permission denied", "/home/u/.cache/huggingface/xet/x"),
]


@pytest.mark.parametrize("wrap", [lambda e: e, _forced, _located, lambda e: _forced(_located(e))],
                         ids = ["bare", "forced", "located", "both"])
@pytest.mark.parametrize("on_xet", [True, False])
def test_the_wrapped_error_decides(wrap, on_xet):
    for cause in _RETRY:
        assert xf._is_retryable_download_error(wrap(cause), on_xet = on_xet) is True, repr(cause)
    for cause in _FATAL:
        assert xf._is_retryable_download_error(wrap(cause), on_xet = on_xet) is False, repr(cause)


def test_a_cause_that_loops_ends():
    error = _forced(None)
    error.__cause__ = _located(error)
    xf._is_retryable_download_error(error, on_xet = False)
    xf._describe_download_error(error)


def test_a_file_that_could_not_be_located_says_why():
    text = xf._describe_download_error(_located(_client_error("ReadTimeout", "The read operation timed out")))
    assert text.startswith("LocalEntryNotFoundError: An error happened")
    assert text.endswith("(ReadTimeout: The read operation timed out)")


def test_a_value_error_that_is_not_about_a_download_keeps_its_text():
    error = ValueError("Invalid repo type: space2")
    error.__cause__ = KeyError("space2")
    assert xf._describe_download_error(error) == "ValueError: Invalid repo type: space2"
    assert xf._describe_download_error(ValueError("plain")) == "ValueError: plain"


def test_a_value_error_of_other_code_is_not_judged_by_its_cause():
    error = ValueError("The config is not valid")
    error.__cause__ = _client_error("ReadTimeout", "The read operation timed out")
    assert xf._is_retryable_download_error(error, on_xet = False) is False


@pytest.mark.parametrize("text", [
    '{"url": "/blob/ab?X-Amz-Signature=deadbeef"}',
    "Request(url='/blob/ab?Expires=1&Signature=deadbeef')",
    "GET /blob/ab?X-Amz-Signature=deadbeef HTTP/1.1",
    '{"url": "https://cdn.example/blob/ab?X-Amz-Signature=deadbeef"}',
])
def test_a_signed_path_is_masked_wherever_it_stands(text):
    out = xf._default_scrub_secrets(text)
    assert "deadbeef" not in out and "/blob/ab?***" in out, out
    assert out[-1] == text[-1]


def test_the_reason_carries_no_signed_url():
    """requests names a URL without its host, so the redaction must not depend on https://."""
    cause = _client_error(
        "ConnectionError",
        "HTTPSConnectionPool(host='cdn.example', port=443): Max retries exceeded with url: "
        "/blob/ab?X-Amz-Credential=AKIAEXAMPLE&X-Amz-Signature=deadbeef (Caused by NameResolutionError('x'))",
        module = "requests.exceptions",
    )
    text = xf._default_scrub_secrets(xf._describe_download_error(_forced(cause)), TOKEN)
    assert "deadbeef" not in text and "AKIAEXAMPLE" not in text, text
    assert "/blob/ab?*** (Caused by NameResolutionError" in text
    plain = "Max retries exceeded with url: /api/models/a/b?blobs=True"
    assert xf._default_scrub_secrets(plain) == plain
