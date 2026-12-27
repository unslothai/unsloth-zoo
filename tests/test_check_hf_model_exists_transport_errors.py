# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import warnings

import pytest
import requests
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from unsloth_zoo import saving_utils


def _response(status_code):
    response = requests.Response()
    response.status_code = status_code
    response.reason = "test"
    response.url = "https://huggingface.co/api/models/test"
    return response


def _patch_ls(monkeypatch, side_effect):
    def fake_ls(self, path, detail = True, **kwargs):
        if isinstance(side_effect, BaseException):
            raise side_effect
        return side_effect
    monkeypatch.setattr(saving_utils.HfFileSystem, "ls", fake_ls, raising = True)


_TRANSPORT_ERRORS = [
    pytest.param(
        HfHubHTTPError("429 Too Many Requests", response = _response(429)),
        id = "rate-limited-429",
    ),
    pytest.param(
        HfHubHTTPError("503 Service Unavailable", response = _response(503)),
        id = "server-error-503",
    ),
    pytest.param(ConnectionError("Temporary failure in name resolution"), id = "dns-failure"),
    pytest.param(TimeoutError("read timed out"), id = "read-timeout"),
    pytest.param(OSError("proxy refused the connection"), id = "proxy-error"),
    pytest.param(
        OfflineModeIsEnabled("Cannot reach https://huggingface.co: offline mode is enabled."),
        id = "hf-hub-offline",
    ),
]


@pytest.mark.parametrize("error", _TRANSPORT_ERRORS)
def test_transport_failure_raises_instead_of_reporting_absent(monkeypatch, error):
    _patch_ls(monkeypatch, error)

    with pytest.raises(RuntimeError) as excinfo:
        saving_utils.check_hf_model_exists("unsloth/Llama-3.2-1B-Instruct")

    message = str(excinfo.value)
    assert "connectivity" in message or "rate limiting" in message
    assert "unsloth/Llama-3.2-1B-Instruct" in message
    assert excinfo.value.__cause__ is error


def test_transport_failure_does_not_return_false(monkeypatch):
    _patch_ls(monkeypatch, HfHubHTTPError("429", response = _response(429)))

    result = None
    try:
        result = saving_utils.check_hf_model_exists("unsloth/Llama-3.2-1B-Instruct")
    except RuntimeError:
        return
    pytest.fail(
        f"check_hf_model_exists swallowed a 429 and returned {result!r}; "
        f"the caller would then export nothing and warn only."
    )


_ABSENT_ERRORS = [
    # ls raises a plain FileNotFoundError for a missing repo, as fsspec converts the error.
    pytest.param(
        FileNotFoundError("unslothai/nope (repository not found)"), id = "fsspec-file-not-found",
    ),
    pytest.param(
        RepositoryNotFoundError("404 repo not found", response = _response(404)),
        id = "repository-not-found",
    ),
    pytest.param(
        RevisionNotFoundError("404 revision not found", response = _response(404)),
        id = "revision-not-found",
    ),
    pytest.param(
        GatedRepoError("403 gated repo", response = _response(403)), id = "gated-repo",
    ),
]


@pytest.mark.parametrize("error", _ABSENT_ERRORS)
def test_absent_repo_still_returns_false(monkeypatch, error):
    _patch_ls(monkeypatch, error)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert saving_utils.check_hf_model_exists("unslothai/definitely-not-a-real-repo") is False


def _ls_gated_the_way_fsspec_delivers_it(monkeypatch):
    """HfFileSystem.ls raises FileNotFoundError for a gated repo, so except GatedRepoError never fires."""
    def fake_ls(self, path, detail = True, **kwargs):
        try:
            raise GatedRepoError("403 gated repo", response = _response(403))
        except GatedRepoError as err:
            raise FileNotFoundError(f"{path} (repository not found)") from err
    monkeypatch.setattr(saving_utils.HfFileSystem, "ls", fake_ls, raising = True)


def test_gated_repo_says_it_is_gated_rather_than_absent(monkeypatch):
    """A gated repo answers False so a local copy wins, but the warning must say gated."""
    _ls_gated_the_way_fsspec_delivers_it(monkeypatch)

    with pytest.warns(UserWarning) as caught:
        assert saving_utils.check_hf_model_exists("meta-llama/Llama-3.2-1B") is False

    message = "\n".join(str(w.message) for w in caught)
    assert "gated" in message
    assert "meta-llama/Llama-3.2-1B" in message
    assert "token" in message


def test_gated_detection_survives_the_fsspec_conversion(monkeypatch):
    assert issubclass(GatedRepoError, RepositoryNotFoundError)
    wrapped = None
    try:
        try:
            raise GatedRepoError("403", response = _response(403))
        except GatedRepoError as err:
            raise FileNotFoundError("ns/x (repository not found)") from err
    except FileNotFoundError as e:
        wrapped = e
    assert not isinstance(wrapped, GatedRepoError), "the type is gone by this point"
    assert saving_utils._gated_repo_cause(wrapped) is not None, (
        "the reason has to be recovered from __cause__"
    )
    assert saving_utils._gated_repo_cause(FileNotFoundError("plain 404")) is None


def test_a_plain_absent_repo_does_not_warn_about_gating(monkeypatch):
    _patch_ls(monkeypatch, RepositoryNotFoundError("404", response = _response(404)))
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        assert saving_utils.check_hf_model_exists("ns/nope") is False
    assert [w for w in caught if "gated" in str(w.message)] == []



def test_repo_with_safetensors_returns_true(monkeypatch):
    _patch_ls(monkeypatch, [
        {"name": "unsloth/Llama-3.2-1B-Instruct/config.json"},
        {"name": "unsloth/Llama-3.2-1B-Instruct/model.safetensors"},
    ])
    assert saving_utils.check_hf_model_exists("unsloth/Llama-3.2-1B-Instruct") is True


def test_repo_without_safetensors_returns_false(monkeypatch):
    _patch_ls(monkeypatch, [
        {"name": "unsloth/Llama-3.2-1B-Instruct/config.json"},
        {"name": "unsloth/Llama-3.2-1B-Instruct/pytorch_model.bin"},
    ])
    assert saving_utils.check_hf_model_exists("unsloth/Llama-3.2-1B-Instruct") is False


def test_no_warning_is_used_to_report_an_unreachable_hub(monkeypatch):
    _patch_ls(monkeypatch, HfHubHTTPError("429", response = _response(429)))

    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError):
            saving_utils.check_hf_model_exists("unsloth/Llama-3.2-1B-Instruct")

    assert not [w for w in caught if "not found" in str(w.message)]


def test_determine_base_model_source_propagates_the_transport_error(monkeypatch):
    _patch_ls(monkeypatch, HfHubHTTPError("429", response = _response(429)))
    monkeypatch.setattr(saving_utils, "check_local_model_exists", lambda *a, **k: None)

    with pytest.raises(RuntimeError):
        saving_utils.determine_base_model_source("unsloth/Llama-3.2-1B-Instruct")


def test_determine_base_model_source_still_reports_nothing_found(monkeypatch):
    _patch_ls(monkeypatch, FileNotFoundError("unslothai/nope (repository not found)"))
    monkeypatch.setattr(saving_utils, "check_local_model_exists", lambda *a, **k: None)

    final_model_name, is_local, source_info, is_quantized, quant_type = (
        saving_utils.determine_base_model_source("unslothai/definitely-not-a-real-repo")
    )
    assert final_model_name is None
    assert is_local is False
    assert source_info == ""
