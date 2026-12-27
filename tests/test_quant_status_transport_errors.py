# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A Hub failure on config.json must raise, or the nf4/fp4 16bit merge refusal is skipped."""

import json
import os

import huggingface_hub
import pytest
import requests
from huggingface_hub.errors import (
    EntryNotFoundError,
    HfHubHTTPError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
)

from huggingface_hub.utils import validate_repo_id
from unsloth_zoo import saving_utils


_REPO = "ns/base-bnb-4bit"


def _patch_ls_present(monkeypatch):
    def fake_ls(self, path, detail = True, **kwargs):
        return [{"name": f"{path}/model.safetensors"}]
    monkeypatch.setattr(saving_utils.HfFileSystem, "ls", fake_ls, raising = True)


def _patch_config_fetch(monkeypatch, side_effect):
    def fake_download(*args, **kwargs):
        raise side_effect
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download, raising = True)


def _make_local_model(directory, quant_config = None):
    import json
    directory.mkdir(parents = True, exist_ok = True)
    (directory / "model.safetensors").write_bytes(b"")
    config = {"model_type": "llama"}
    if quant_config is not None:
        config["quantization_config"] = quant_config
    (directory / "config.json").write_text(json.dumps(config), encoding = "utf-8")
    return directory


class _StubResponse:
    status_code = 429
    reason      = "Too Many Requests"
    url         = "https://huggingface.co/api/models/test"
    headers     = {}
    content     = b""
    text        = ""
    request     = None


def _hub_http_error(message):
    """huggingface_hub 0.x takes a bare message, 1.0+ requires a response."""
    try:
        return HfHubHTTPError(message)
    except TypeError:
        return HfHubHTTPError(message, response = _StubResponse())


def _hub_error(cls, message):
    try:
        return cls(message)
    except TypeError:
        return cls(message, response = _StubResponse())


def _RateLimited(message = "429 Client Error: Too Many Requests"):
    return _hub_http_error(message)


def _ServerError(message = "503 Server Error: Service Unavailable"):
    return _hub_http_error(message)


_TRANSPORT_ERRORS = [
    pytest.param(_RateLimited, id = "rate-limited-429"),
    pytest.param(_ServerError, id = "server-error-503"),
    pytest.param(lambda: ConnectionError("Temporary failure in name resolution"), id = "dns-failure"),
    pytest.param(lambda: TimeoutError("Read timed out"), id = "read-timeout"),
    pytest.param(lambda: OfflineModeIsEnabled("Offline mode is enabled"), id = "hf-hub-offline"),
]


@pytest.mark.parametrize("make_error", _TRANSPORT_ERRORS)
def test_transport_failure_on_the_config_fetch_raises(monkeypatch, make_error):
    error = make_error()
    _patch_ls_present(monkeypatch)
    _patch_config_fetch(monkeypatch, error)

    with pytest.raises(RuntimeError) as excinfo:
        saving_utils.check_model_quantization_status(_REPO)

    message = str(excinfo.value)
    assert "connectivity" in message or "rate limiting" in message
    assert _REPO in message
    assert excinfo.value.__cause__ is error


def test_the_error_says_it_is_not_a_statement_about_quantization(monkeypatch):
    _patch_ls_present(monkeypatch)
    _patch_config_fetch(monkeypatch, _RateLimited())

    with pytest.raises(RuntimeError) as excinfo:
        saving_utils.check_model_quantization_status(_REPO)

    message = str(excinfo.value)
    assert "unquantized" in message
    assert "quantization config" in message


@pytest.mark.parametrize("make_error", _TRANSPORT_ERRORS)
def test_transport_failure_does_not_return_false(monkeypatch, make_error):
    _patch_ls_present(monkeypatch)
    _patch_config_fetch(monkeypatch, make_error())

    with pytest.raises(RuntimeError):
        result = saving_utils.check_model_quantization_status(_REPO)
        pytest.fail(f"answered {result!r} for an unreachable Hub instead of raising")


_ABSENT_ERRORS = [
    pytest.param(lambda: _hub_error(EntryNotFoundError, "config.json not found"), id = "no-config-in-repo"),
    pytest.param(lambda: _hub_error(RepositoryNotFoundError, "404 repo not found"), id = "repo-absent"),
    pytest.param(lambda: FileNotFoundError("config.json"), id = "fsspec-file-not-found"),
    # Bare ValueError is not absent: a mangling proxy must not answer unquantized.
]


def test_a_mangled_proxy_response_on_the_download_raises(monkeypatch):
    _patch_ls_present(monkeypatch)
    _patch_config_fetch(
        monkeypatch,
        requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0),
    )
    with pytest.raises(RuntimeError) as excinfo:
        saving_utils.check_model_quantization_status(_REPO)
    assert "connectivity" in str(excinfo.value) or "rate limiting" in str(excinfo.value)


@pytest.mark.parametrize("body, label", [
    pytest.param("{not json",                 "truncated",  id = "truncated-json"),
    pytest.param("<html>proxy error</html>",  "proxy-page", id = "proxy-error-page"),
])
def test_a_config_that_cannot_be_parsed_raises(monkeypatch, tmp_path, body, label):
    blob = tmp_path / "config.json"
    blob.write_text(body, encoding = "utf-8")
    _patch_ls_present(monkeypatch)
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download",
        lambda *args, **kwargs: str(blob), raising = True,
    )
    with pytest.raises(RuntimeError) as excinfo:
        saving_utils.check_model_quantization_status(_REPO)
    assert "cannot" in str(excinfo.value) or "could not" in str(excinfo.value)


def test_an_offline_cache_miss_on_the_config_raises(monkeypatch):
    """LocalEntryNotFoundError subclasses EntryNotFoundError: check it first."""
    from huggingface_hub.errors import LocalEntryNotFoundError
    assert issubclass(LocalEntryNotFoundError, EntryNotFoundError), "premise of the ordering"
    _patch_ls_present(monkeypatch)
    _patch_config_fetch(monkeypatch, LocalEntryNotFoundError("offline and not cached"))
    with pytest.raises(RuntimeError):
        saving_utils.check_model_quantization_status(_REPO)


@pytest.mark.parametrize("make_error", _ABSENT_ERRORS)
def test_absent_or_malformed_config_still_reports_unquantized(monkeypatch, make_error):
    _patch_ls_present(monkeypatch)
    _patch_config_fetch(monkeypatch, make_error())
    assert saving_utils.check_model_quantization_status(_REPO) == (False, None)


def test_a_reachable_hub_still_detects_quantization(monkeypatch, tmp_path):
    config = _make_local_model(
        tmp_path / "cached",
        quant_config = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"},
    ) / "config.json"
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download",
        lambda *args, **kwargs: str(config), raising = True,
    )
    assert saving_utils.check_model_quantization_status(_REPO) == (True, "nf4")


def test_malformed_local_config_raises(tmp_path):
    directory = tmp_path / "base"
    directory.mkdir()
    (directory / "model.safetensors").write_bytes(b"")
    (directory / "config.json").write_text("{not json", encoding = "utf-8")
    with pytest.raises(RuntimeError):
        saving_utils.check_model_quantization_status(str(directory))


def test_an_absent_local_config_still_reports_unquantized(tmp_path):
    directory = tmp_path / "base"
    directory.mkdir()
    (directory / "model.safetensors").write_bytes(b"")
    assert saving_utils.check_model_quantization_status(str(directory)) == (False, None)


# The config fetch runs here only if os.path.exists misses a case-differing copy.

_REQUESTED = "Outputs/MyModel"
_ON_DISK = ("outputs", "mymodel")


def _require_a_case_sensitive_filesystem(tmp_path):
    probe = tmp_path / "case_probe"
    probe.mkdir(exist_ok = True)
    if os.path.exists(str(tmp_path / "CASE_PROBE")):
        pytest.skip(
            "case insensitive filesystem: os.path.exists would resolve "
            f"{_REQUESTED!r} locally and skip the Hub branch under test"
        )
    pass


@pytest.mark.parametrize("save_method", ["merged_4bit", "forced_merged_4bit"])
def test_local_4bit_still_resolves_when_only_the_config_fetch_fails(
    monkeypatch, tmp_path, save_method,
):
    directory = _make_local_model(
        tmp_path.joinpath(*_ON_DISK),
        quant_config = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"},
    )
    _require_a_case_sensitive_filesystem(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_ls_present(monkeypatch)
    _patch_config_fetch(monkeypatch, _RateLimited())

    resolved = saving_utils.determine_base_model_source(_REQUESTED, None, save_method)
    import os
    assert os.path.realpath(resolved[0]) == os.path.realpath(str(directory))
    assert resolved[1] is True
    assert resolved[2] == "local_nf4"


def test_local_4bit_plus_16bit_merge_still_raises(monkeypatch, tmp_path):
    _make_local_model(
        tmp_path.joinpath(*_ON_DISK),
        quant_config = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"},
    )
    _require_a_case_sensitive_filesystem(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_ls_present(monkeypatch)
    _patch_config_fetch(monkeypatch, _RateLimited())

    with pytest.raises(RuntimeError):
        saving_utils.determine_base_model_source(_REQUESTED, None, "merged_16bit")


def test_local_fp8_resolves_for_a_16bit_merge(monkeypatch, tmp_path):
    directory = _make_local_model(
        tmp_path.joinpath(*_ON_DISK),
        quant_config = {"quant_method": "fp8"},
    )
    _require_a_case_sensitive_filesystem(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_ls_present(monkeypatch)
    _patch_config_fetch(monkeypatch, _RateLimited())

    resolved = saving_utils.determine_base_model_source(_REQUESTED, None, "merged_16bit")
    import os
    assert os.path.realpath(resolved[0]) == os.path.realpath(str(directory))
    assert resolved[2] == "local_fp8"


def test_no_local_copy_propagates(monkeypatch, tmp_path):
    _require_a_case_sensitive_filesystem(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_ls_present(monkeypatch)
    _patch_config_fetch(monkeypatch, _RateLimited())

    with pytest.raises(RuntimeError):
        saving_utils.determine_base_model_source("ns/absent", None, "merged_16bit")


def test_an_exactly_named_local_directory_never_reaches_the_config_fetch(
    monkeypatch, tmp_path,
):
    _make_local_model(
        tmp_path.joinpath(*_ON_DISK),
        quant_config = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"},
    )
    _require_a_case_sensitive_filesystem(tmp_path)
    monkeypatch.chdir(tmp_path)
    _patch_ls_present(monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("the config fetch must not be reached for a local directory")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", forbidden, raising = True)

    resolved = saving_utils.determine_base_model_source(
        "outputs/mymodel", None, "merged_4bit",
    )
    assert resolved[3] is True
    assert resolved[4] == "nf4"


def test_a_disabled_repo_is_not_announced_as_a_connectivity_problem(monkeypatch):
    """DisabledRepoError does not subclass RepositoryNotFoundError, so name it."""
    from huggingface_hub.errors import DisabledRepoError, RepositoryNotFoundError
    assert not issubclass(DisabledRepoError, RepositoryNotFoundError), (
        "premise: this is why it needs naming rather than inheriting its way in"
    )

    # A bare DisabledRepoError raises TypeError on hub 1.0, which mimics the bug.
    error = _hub_error(DisabledRepoError, "403 disabled")

    def fake_ls(self, path, detail = True, **kwargs):
        raise error
    monkeypatch.setattr(saving_utils.HfFileSystem, "ls", fake_ls, raising = True)

    assert saving_utils.check_hf_model_exists("ns/disabled") is False


@pytest.mark.parametrize("given, expected_repo, expected_revision", [
    pytest.param("ns/name",           "ns/name", None,  id = "plain"),
    pytest.param("hf://ns/name",      "ns/name", None,  id = "uri"),
    pytest.param("ns/name@dev",       "ns/name", "dev", id = "revision"),
    pytest.param("hf://ns/name@dev",  "ns/name", "dev", id = "uri-and-revision"),
])
def test_the_download_is_addressed_as_a_repo_and_a_revision(
    monkeypatch, given, expected_repo, expected_revision,
):
    """hf_hub_download's HFValidationError reads as unquantized."""
    seen = {}

    def fake_download(*args, **kwargs):
        seen.update(kwargs)
        raise _hub_error(EntryNotFoundError, "no config.json")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download, raising = True)

    saving_utils.check_model_quantization_status(given)
    assert seen.get("repo_id") == expected_repo
    assert seen.get("revision") == expected_revision


def test_a_quantized_base_behind_a_uri_is_not_reported_unquantized(monkeypatch, tmp_path):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"quantization_config": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"}}),
        encoding = "utf-8",
    )
    def fake_download(*args, **kwargs):
        validate_repo_id(kwargs["repo_id"])
        return str(config)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download, raising = True)

    for given in ("ns/name", "hf://ns/name", "ns/name@dev"):
        assert saving_utils.check_model_quantization_status(given) == (True, "nf4"), given
