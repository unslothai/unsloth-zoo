# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import json

import pytest

# The CI [core] extras do not ship fastapi or uvicorn.
pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from fastapi.testclient import TestClient  # noqa: E402

from unsloth_zoo.diffusion_studio import shim  # noqa: E402


LOCAL = "http://127.0.0.1:8123"
BODY = {"model": "diffusiongemma", "messages": [{"role": "user", "content": "hi"}]}
# 256 tokens per canvas block
CEILING = 64


@pytest.fixture
def client(monkeypatch):
    calls = []

    def _generate_visual(server, messages, **kwargs):
        calls.append(kwargs)
        # Without STATS the finish-reason assertions cannot fail.
        blocks = kwargs.get("max_blocks", 8)
        on_stats = kwargs.get("on_stats")
        if on_stats is not None:
            on_stats({"blocks": blocks, "predicted_n": blocks * 256, "prompt_n": 4,
                      "wall_ms": 1.0, "decode_ms": 1.0, "canvas": 256})
        return "ok"

    monkeypatch.setattr(shim.V, "generate_visual", _generate_visual)
    monkeypatch.setitem(shim._STATE, "server", object())
    monkeypatch.setitem(shim._STATE, "host", "127.0.0.1")
    with TestClient(shim.app, base_url = LOCAL) as test_client:
        test_client.calls = calls
        yield test_client



def test_a_cross_site_origin_is_refused(client):
    """A text/plain POST needs no CORS preflight."""
    response = client.post(
        "/v1/chat/completions",
        headers = {"Origin": "https://evil.example", "Content-Type": "text/plain"},
        content = '{"messages": [{"role": "user", "content": "attacker prompt"}]}',
    )
    assert response.status_code == 403, response.text
    assert client.calls == [], "the decoder ran for a cross-site caller"


def test_a_cross_site_referer_is_refused(client):
    response = client.post(
        "/v1/chat/completions",
        headers = {"Referer": "https://evil.example/page"},
        json = BODY,
    )
    assert response.status_code == 403, response.text
    assert client.calls == []


def test_a_rebound_hostname_is_refused(client):
    for path in ("/health", "/v1/models"):
        response = client.get(path, headers = {"Host": "attacker.example:8123"})
        assert response.status_code == 403, (path, response.text)
    response = client.post(
        "/v1/chat/completions", headers = {"Host": "attacker.example:8123"}, json = BODY,
    )
    assert response.status_code == 403, response.text
    assert client.calls == []



def test_an_unparseable_host_is_refused_not_a_500(client):
    response = client.post("/v1/chat/completions", json = BODY, headers = {"Host": "[oops]"})
    assert response.status_code == 403, response.text


def test_userinfo_in_the_host_is_refused(client):
    """urlsplit reads only what follows `@` and would call it local."""
    assert client.post("/v1/chat/completions", json = BODY,
                       headers = {"Host": "evil.example@localhost"}).status_code == 403


def test_a_second_origin_header_cannot_ride_behind_a_local_one(client):
    request = client.build_request("POST", "/v1/chat/completions", json = BODY)
    raw = [(k, v) for k, v in request.headers.raw if k.lower() != b"origin"]
    raw += [(b"origin", b"http://localhost:3000"), (b"origin", b"https://evil.example")]
    request.headers = type(request.headers)(raw)
    assert client.send(request).status_code == 403


@pytest.mark.parametrize("spelling", ["127.1", "2130706433", "0x7f000001"])
def test_a_short_loopback_spelling_is_still_this_machine(spelling):
    assert shim._is_local_name(spelling) is True
    assert shim._is_local_name("1") is False          # 0.0.0.1, not loopback
    assert shim._is_local_name("evil.example") is False


def test_a_plain_local_client_is_served(client):
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").status_code == 200
    response = client.post("/v1/chat/completions", json = BODY)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "ok"


@pytest.mark.parametrize("origin", [
    "http://localhost:3000",
    "http://127.0.0.1:8123",
    "http://[::1]:8123",
])
def test_a_local_page_is_served(client, origin):
    response = client.post(
        "/v1/chat/completions", headers = {"Origin": origin}, json = BODY,
    )
    assert response.status_code == 200, response.text


def test_a_published_listener_still_answers_its_own_name(client, monkeypatch):
    """--host 0.0.0.0 passes any Host, but the Origin rule applies."""
    monkeypatch.setitem(shim._STATE, "host", "0.0.0.0")
    response = client.get("/health", headers = {"Host": "workstation.lan:8123"})
    assert response.status_code == 200, response.text



def test_max_tokens_is_clamped(client):
    response = client.post(
        "/v1/chat/completions", json = {**BODY, "max_tokens": 10 ** 9},
    )
    assert response.status_code == 200, response.text
    assert client.calls[0]["max_blocks"] == CEILING
    assert shim.DEFAULT_MAX_BLOCKS == CEILING


def test_an_ordinary_request_is_not_clamped(client):
    assert shim._max_blocks({}) == (8, False)
    assert shim._max_blocks({"max_tokens": 4096}) == (16, False)
    assert shim._max_blocks({"max_tokens": 1}) == (1, False)


def test_the_ceiling_is_configurable(client, monkeypatch):
    monkeypatch.setenv("DG_MAX_BLOCKS", "128")
    assert shim._max_blocks({"max_tokens": 10 ** 9}) == (128, True)
    monkeypatch.setenv("DG_MAX_BLOCKS", "not a number")
    assert shim._max_blocks({"max_tokens": 10 ** 9}) == (CEILING, True)



def test_a_capped_generation_reports_length(client):
    client.calls.clear()
    response = client.post("/v1/chat/completions", json = {**BODY, "max_tokens": 10 ** 9})
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["finish_reason"] == "length"


def test_an_uncapped_generation_still_reports_stop(client):
    response = client.post("/v1/chat/completions", json = BODY)
    assert response.json()["choices"][0]["finish_reason"] == "stop"


def test_a_capped_request_that_stops_early_still_reports_stop(client, monkeypatch):
    def _short(server, messages, seed = 3407, max_blocks = 8, on_frame = None,
               on_commit = None, on_stats = None, tools = None):
        if on_stats is not None:
            on_stats({"blocks": 1, "predicted_n": 256, "prompt_n": 4})
        return "done early"
    monkeypatch.setattr(shim.V, "generate_visual", _short)
    response = client.post("/v1/chat/completions", json = {**BODY, "max_tokens": 10 ** 9})
    assert response.json()["choices"][0]["finish_reason"] == "stop"


def test_a_capped_streaming_generation_reports_length(client):
    response = client.post(
        "/v1/chat/completions", json = {**BODY, "max_tokens": 10 ** 9, "stream": True},
    )
    assert response.status_code == 200, response.text
    reasons = [
        choice["finish_reason"]
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
        for choice in json.loads(line[6:]).get("choices", [])
        if choice.get("finish_reason")
    ]
    assert reasons == ["length"], response.text


def test_an_uncapped_streaming_generation_reports_stop(client):
    response = client.post("/v1/chat/completions", json = {**BODY, "stream": True})
    reasons = [
        choice["finish_reason"]
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
        for choice in json.loads(line[6:]).get("choices", [])
        if choice.get("finish_reason")
    ]
    assert reasons == ["stop"], response.text
