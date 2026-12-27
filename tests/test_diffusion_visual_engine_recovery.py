# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest

from unsloth_zoo.diffusion_studio import visual_engine as V

# Speaks the visual server's line protocol; replies echo the request, so a shifted reply shows.
FAKE_SERVER = r'''
import json, os, sys, time
fits, log = int(os.environ["FAKE_FITS"]), os.environ["FAKE_LOG"]
maxtok = max(int(os.environ["MAXTOK"]) or int(os.environ["FAKE_AUTO"]), int(os.environ.get("FAKE_FLOOR", 0)))
if "FAKE_HANG" in os.environ and os.path.exists(log): time.sleep(600)
open(log, "a").write(f"{maxtok}\n")
say = lambda *a: print(*a, flush = True)
say("READY", 10, *([] if "FAKE_OLD" in os.environ else [maxtok]))
broken = False
for line in sys.stdin:
    if line.strip() == "QUIT": break
    text = json.load(open(line.strip(), encoding = "utf-8"))["messages"][0]["content"]
    if text == "bad":
        say("ERR badreq"); continue
    if text == "long":
        say(f"ERR toolong 99999 {maxtok}"); say("DONE"); continue
    say("F 0 1 2", json.dumps("noise"))
    broken = broken or maxtok > fits or os.path.exists(log + ".fail")
    if os.path.exists(log + ".fail"): os.remove(log + ".fail")
    if broken and str(maxtok) == os.environ.get("FAKE_DIES_AT"): os._exit(9)
    if broken:
        say("ERR gen"); say("DONE"); continue
    say("C 0", json.dumps("re: " + text)); say("STATS prompt_n=1"); say("DONE")
'''


@pytest.fixture
def start(monkeypatch, tmp_path):
    script, log = tmp_path / "server.py", tmp_path / "spawns"
    script.write_text(FAKE_SERVER, encoding = "utf-8")
    servers, popen = [], subprocess.Popen
    monkeypatch.setattr(
        V.subprocess, "Popen", lambda cmd, **kw: popen([sys.executable, str(script)], **kw)
    )

    def _start(fits, maxtok = 0, auto = 8192):
        monkeypatch.setenv("FAKE_FITS", str(fits))
        monkeypatch.setenv("FAKE_AUTO", str(auto))
        monkeypatch.setenv("FAKE_LOG", str(log))
        server = V.VisualServer("m.gguf", gpu = "", maxtok = maxtok, server_bin = str(script))
        servers.append(server)
        return server, lambda: [int(n) for n in log.read_text().split()]

    _start.fail_once = lambda: (tmp_path / "spawns.fail").touch()
    yield _start
    for server in servers:
        server.close()


def _ask(server, text):
    return V.generate_visual(server, [{"role": "user", "content": text}])


def test_replies_stay_matched_after_a_too_long_conversation(start):
    server, spawns = start(fits = 8192)
    with pytest.raises(V.ContextOverflow):
        _ask(server, "long")
    assert [_ask(server, t) for t in ("one", "two")] == ["re: one", "re: two"]
    assert spawns() == [8192]


def test_replies_stay_matched_after_a_rejected_request(start):
    server, spawns = start(fits = 8192)
    with pytest.raises(RuntimeError, match = "badreq"):
        _ask(server, "bad")
    assert _ask(server, "one") == "re: one"
    assert spawns() == [8192]


@pytest.mark.parametrize("maxtok, auto, expected", [
    (8192, 0, [8192, 4096, 2048]), (0, 65536, [65536, 8192, 4096, 2048]), (6000, 0, [6000, 2816]),
])
def test_a_failed_decode_retries_at_a_smaller_context(start, maxtok, auto, expected):
    server, spawns = start(fits = 3000, maxtok = maxtok, auto = auto)
    assert [_ask(server, t) for t in ("one", "two")] == ["re: one", "re: two"]
    assert spawns() == expected
    assert server.maxtok == expected[-1]


@pytest.mark.parametrize("maxtok", [8192, 0])
def test_retries_end_with_a_server_that_does_not_report_its_context(start, monkeypatch, maxtok):
    monkeypatch.setenv("FAKE_OLD", "1")
    server, spawns = start(fits = 0, maxtok = maxtok)
    with pytest.raises(V.DecodeFailed):
        _ask(server, "one")
    assert spawns() == [8192, 4096, 2048, 1024]


def test_a_context_that_worked_is_kept_after_one_failure(start):
    server, spawns = start(fits = 8192)
    assert _ask(server, "one") == "re: one"
    start.fail_once()
    assert _ask(server, "two") == "re: two"
    assert spawns() == [8192, 8192]


def test_nothing_smaller_fits_reports_memory_and_later_requests_still_answer(start):
    server, spawns = start(fits = 0, maxtok = 2048)
    for expected in ([2048, 1024], [2048, 1024, 1024]):
        with pytest.raises(V.DecodeFailed, match = "out of memory"):
            _ask(server, "one")
        assert spawns() == expected
    server.env["FAKE_FITS"] = "8192"
    assert _ask(server, "two") == "re: two"


def test_an_interrupted_reply_does_not_leak_into_the_next(start):
    server, _spawns = start(fits = 8192)

    def _boom(*_a):
        raise ValueError("client went away")

    with pytest.raises(ValueError):
        V.generate_visual(server, [{"role": "user", "content": "one"}], on_frame = _boom)
    assert _ask(server, "two") == "re: two"


def test_retries_end_when_the_server_opens_more_than_it_was_asked_for(start, monkeypatch):
    monkeypatch.setenv("FAKE_FLOOR", "2048")
    server, spawns = start(fits = 0, maxtok = 4096)
    limit = threading.Timer(20, server.close)
    limit.start()
    with pytest.raises(V.DecodeFailed):
        _ask(server, "one")
    limit.cancel()
    assert spawns() == [4096, 2048, 2048]


def test_a_respawned_server_outlives_the_request_thread_that_respawned_it(start):
    server, spawns = start(fits = 4096)
    replies = []
    for text in ("one", "two"):
        thread = threading.Thread(target = lambda: replies.append(_ask(server, text)))
        thread.start()
        thread.join(60)
        time.sleep(0.3)
        assert server.p.poll() is None
    assert replies == ["re: one", "re: two"]
    assert spawns() == [8192, 4096]


def test_a_respawn_that_hangs_is_given_up(start, monkeypatch):
    monkeypatch.setenv("FAKE_HANG", "1")
    server, spawns = start(fits = 0)
    server.restart_limit = 2
    with pytest.raises(V.DecodeFailed):
        _ask(server, "one")
    assert server.p.wait(timeout = 10) is not None
    assert spawns() == [8192]


def test_no_second_server_while_the_old_one_still_runs(start, monkeypatch):
    monkeypatch.setattr(V, "EXIT_LIMIT_S", 0.5, raising = False)
    server, spawns = start(fits = 4096)
    stuck, kill = server.p, server.p.kill
    stuck.kill = lambda: None
    with pytest.raises(V.DecodeFailed):
        _ask(server, "one")
    assert server.p is stuck and spawns() == [8192]
    stuck.kill = kill
    assert _ask(server, "two") == "re: two"


def test_a_closed_server_is_not_respawned(start):
    server, spawns = start(fits = 8192)
    server.close()
    with pytest.raises(RuntimeError, match = "closed"):
        _ask(server, "one")
    assert spawns() == [8192]


def test_a_server_that_dies_during_the_retry_still_gets_a_smaller_context(start, monkeypatch):
    monkeypatch.setenv("FAKE_DIES_AT", "4096")
    server, spawns = start(fits = 3000)
    assert [_ask(server, t) for t in ("one", "two")] == ["re: one", "re: two"]
    assert spawns() == [8192, 4096, 2048]


def test_a_crash_without_a_failed_decode_keeps_the_context(start, monkeypatch):
    monkeypatch.setenv("FAKE_DIES_AT", "8192")
    server, spawns = start(fits = 3000)
    for _ in range(2):
        with pytest.raises(V.VisualServerCrashed):
            _ask(server, "one")
    assert set(spawns()) == {8192}
