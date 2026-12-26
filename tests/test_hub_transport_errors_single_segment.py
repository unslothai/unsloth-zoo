# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import http.server
import inspect
import json
import sys
import threading

import huggingface_hub
import pytest
import requests
from huggingface_hub.errors import OfflineModeIsEnabled

from unsloth_zoo import saving_utils

try:
    from huggingface_hub.errors import HfUriError
except ImportError:
    HfUriError = None

def _hub_has_single_segment_guard():
    """The major version does not reveal the guard, which first appears in 1.16.0."""
    try:
        source = inspect.getsource(huggingface_hub.HfFileSystem.resolve_path)
    except Exception:
        return False
    return 'path.count("/") == 0' in source and "Repository id must be" in source


_HUB_HAS_SINGLE_SEGMENT_GUARD = _hub_has_single_segment_guard()


# Exact text from huggingface_hub 1.24.0.
_REJECTION_MESSAGE = (
    "Repository id must be 'namespace/name', got 'gpt2'. "
    "Single-segment ids (e.g. 'gpt2') are no longer supported."
)


def _patch_ls(monkeypatch, side_effect):
    def fake_ls(self, path, detail = True, **kwargs):
        if isinstance(side_effect, BaseException):
            raise side_effect
        return side_effect
    monkeypatch.setattr(saving_utils.HfFileSystem, "ls", fake_ls, raising = True)


def _requests_json_decode_error():
    return requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0)


def _stdlib_json_decode_error():
    return json.JSONDecodeError("Expecting value", "<html>", 0)


_SUBCLASS_TRANSPORT_ERRORS = [
    pytest.param(_requests_json_decode_error, id = "requests-JSONDecodeError"),
    pytest.param(_stdlib_json_decode_error,   id = "stdlib-JSONDecodeError"),
]


@pytest.mark.parametrize("make_error", _SUBCLASS_TRANSPORT_ERRORS)
@pytest.mark.parametrize("name", ["gpt2", "bert-base-uncased", "distilgpt2"])
def test_json_decode_error_on_single_segment_id_raises(monkeypatch, make_error, name):
    error = make_error()
    assert isinstance(error, ValueError), "premise: it reaches the ValueError catch"
    _patch_ls(monkeypatch, error)
    with pytest.raises(RuntimeError) as excinfo:
        saving_utils.check_hf_model_exists(name)
    assert "connectivity" in str(excinfo.value)
    assert excinfo.value.__cause__ is error


@pytest.mark.parametrize("make_error", _SUBCLASS_TRANSPORT_ERRORS)
def test_json_decode_error_never_answers_false(monkeypatch, make_error):
    _patch_ls(monkeypatch, make_error())
    try:
        result = saving_utils.check_hf_model_exists("gpt2")
    except RuntimeError:
        return
    pytest.fail(f"reported {result!r} for an unreachable Hub instead of raising")


@pytest.mark.parametrize("make_error", _SUBCLASS_TRANSPORT_ERRORS)
def test_determine_base_model_source_propagates_single_segment_transport_error(
    monkeypatch, make_error,
):
    _patch_ls(monkeypatch, make_error())
    monkeypatch.setattr(saving_utils, "check_local_model_exists", lambda path: None)
    with pytest.raises(RuntimeError):
        saving_utils.determine_base_model_source("gpt2")


@pytest.mark.parametrize("name", ["gpt2", "bert-base-uncased", "distilgpt2"])
def test_single_segment_rejection_still_reports_absent(monkeypatch, name):
    message = _REJECTION_MESSAGE.replace("gpt2", name)
    _patch_ls(monkeypatch, ValueError(message))
    assert saving_utils.check_hf_model_exists(name) is False


def test_single_segment_rejection_is_recognised_by_its_message(monkeypatch):
    assert saving_utils._is_single_segment_id_rejection("gpt2", ValueError(_REJECTION_MESSAGE))


@pytest.mark.parametrize("name", ["hf://gpt2", "hf://bert-base-uncased"])
def test_a_single_segment_id_wearing_the_uri_scheme_is_still_absent(monkeypatch, name):
    _patch_ls(monkeypatch, ValueError(_REJECTION_MESSAGE))
    assert saving_utils.check_hf_model_exists(name) is False


def test_the_uri_scheme_does_not_smuggle_a_transport_failure_past_the_check(monkeypatch):
    _patch_ls(monkeypatch, ValueError("Connection reset by peer"))
    with pytest.raises(RuntimeError):
        saving_utils.check_hf_model_exists("hf://gpt2")


@pytest.mark.parametrize("name", [
    "openai-community/gpt2@main",
    "hf://openai-community/gpt2@main",
    "openai-community/gpt2@refs/pr/1",
])
def test_a_revision_suffix_is_still_addressed_as_a_repo(name):
    """Split @revision first: validate_repo_id rejects @, and refs/pr/1 trips the depth rule."""
    assert saving_utils._is_hub_repo_id(name) is True


@pytest.mark.parametrize("name", ["./base@old", "/abs/base@old", "~/base@old", "a/b/c@old"])
def test_a_revision_suffix_does_not_launder_a_filesystem_path(name):
    assert saving_utils._is_hub_repo_id(name) is False


@pytest.mark.parametrize("name", ["gpt2@main", "hf://gpt2@main", "bert-base-uncased@main"])
def test_a_single_segment_id_keeps_its_revision(name):
    assert saving_utils._is_hub_repo_id(name) is True


@pytest.mark.parametrize("name", [
    "hf://models/openai-community/gpt2",
    "hf://models/openai-community/gpt2@main",
])
def test_an_explicit_typed_model_uri_tracks_what_the_parser_does(name):
    supported = saving_utils._hub_addresses_typed_model_uris()
    assert saving_utils._is_hub_repo_id(name) is supported


@pytest.mark.parametrize("name", [
    "models/base/checkpoint-500",
    "models/outputs/final",
    "models/openai-community/gpt2",
])
@pytest.mark.parametrize("capability", [False, True])
def test_a_bare_models_prefix_stays_a_local_path(monkeypatch, name, capability):
    """Stripping a Trainer's bare models/ prefix would send a local base to the Hub."""
    monkeypatch.setattr(
        saving_utils, "_hub_addresses_typed_model_uris", lambda: capability,
    )
    assert saving_utils._is_hub_repo_id(name) is False


def test_the_capability_probe_asks_about_the_resolver_not_just_the_parser(monkeypatch):
    """models/ resolves only from 1.16.0 but parse_hf_uri exists from 1.15, so probe the resolver."""
    if "models/" in tuple(getattr(huggingface_hub.constants,
                                  "REPO_TYPES_URL_PREFIXES", {}).values()):
        pytest.skip("this release advertises models/ in the prefix table")

    # The real parse_hf_uri would make this vacuous on 0.x.
    import types
    stub = types.ModuleType("huggingface_hub.utils._hf_uris")

    class _Uri:
        type = "model"
        id = "namespace/name"
        revision = None
        path_in_repo = ""

    stub.parse_hf_uri = lambda uri, endpoint = None: _Uri()
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils._hf_uris", stub)

    def resolver_without_the_parser(self, path, revision = None):
        raise AssertionError("never called")

    monkeypatch.setattr(
        saving_utils.HfFileSystem, "resolve_path", resolver_without_the_parser,
        raising = True,
    )
    assert saving_utils._hub_addresses_typed_model_uris() is False, (
        "a parser that maps the prefix does not mean the resolver reaches it"
    )

    def resolver_with_the_parser(self, path, revision = None):
        # The probe reads the code object, so parse_hf_uri must be really referenced.
        parse_hf_uri  # noqa: F821
        raise AssertionError("never called")

    monkeypatch.setattr(
        saving_utils.HfFileSystem, "resolve_path", resolver_with_the_parser,
        raising = True,
    )
    assert saving_utils._hub_addresses_typed_model_uris() is True


@pytest.mark.parametrize("name", [
    "/models/org/repo", "./models/org/repo", "~/models/org/repo", "models/a/b/c",
])
def test_the_typed_prefix_never_launders_a_path(monkeypatch, name):
    monkeypatch.setattr(saving_utils, "_hub_addresses_typed_model_uris", lambda: True)
    assert saving_utils._is_hub_repo_id(name) is False


@pytest.mark.parametrize("name", [
    "datasets/stanfordnlp/imdb", "spaces/org/demo", "kernels/org/k",
])
def test_repo_types_that_cannot_be_a_base_model_stay_rejected(monkeypatch, name):
    monkeypatch.setattr(saving_utils, "_hub_addresses_typed_model_uris", lambda: True)
    assert saving_utils._is_hub_repo_id(name) is False


@pytest.mark.parametrize("given, expected", [
    pytest.param("hf://openai-community/gpt2/",  "openai-community/gpt2", id = "root-uri"),
    pytest.param("hf://openai-community/gpt2//", "openai-community/gpt2", id = "doubled"),
    pytest.param("hf://gpt2/",                   "gpt2",                  id = "single-segment"),
])
def test_a_trailing_slash_on_an_hf_uri_is_not_depth(given, expected):
    assert saving_utils._as_hub_addressed(given) == expected
    assert saving_utils._is_hub_repo_id(given) is True


@pytest.mark.parametrize("given", [
    "outputs/mymodel/",
    "./outputs/mymodel/",
    "outputs/nested/mymodel/",
])
def test_a_trailing_slash_without_the_scheme_still_reads_as_a_directory(given):
    assert saving_utils._is_hub_repo_id(given) is False


def test_a_root_uri_is_probed_rather_than_reported_absent(monkeypatch):
    seen = []

    def fake_ls(self, path, detail = True, **kwargs):
        seen.append(path)
        return [{"name": f"{path}/model.safetensors"}]
    monkeypatch.setattr(saving_utils.HfFileSystem, "ls", fake_ls, raising = True)

    assert saving_utils.check_hf_model_exists("hf://openai-community/gpt2/") is True
    assert seen == ["hf://openai-community/gpt2/"], (
        "the name must reach `ls` unedited: `_as_hub_addressed` decides shape, not the argument"
    )


@pytest.mark.parametrize("save_method", ["merged_4bit", "forced_merged_4bit", "merged_16bit", None])
def test_an_at_sign_in_a_local_directory_changes_nothing(monkeypatch, tmp_path, save_method):
    import huggingface_hub as _hub

    def _local_nf4(directory):
        directory.mkdir(parents = True, exist_ok = True)
        (directory / "model.safetensors").write_bytes(b"")
        (directory / "config.json").write_text(json.dumps({
            "model_type": "llama",
            "quantization_config": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"},
        }), encoding = "utf-8")

    _patch_ls(monkeypatch, ConnectionError("Temporary failure in name resolution"))
    def _dead_download(*args, **kwargs):
        raise ConnectionError("Temporary failure in name resolution")
    monkeypatch.setattr(_hub, "hf_hub_download", _dead_download, raising = True)

    outcomes = []
    for relative in ("outputs/mymodel", "outputs/my@model"):
        root = tmp_path / relative.replace("/", "_").replace("@", "at")
        _local_nf4(root / "outputs" / relative.split("/")[1])
        monkeypatch.chdir(root)
        try:
            resolved = saving_utils.determine_base_model_source(relative, None, save_method)
            outcomes.append(("resolved", resolved[2]))
        except RuntimeError as e:
            outcomes.append(("raised", "connectivity" in str(e) or "rate limiting" in str(e)))

    assert outcomes[0] == outcomes[1], (
        f"`outputs/my@model` diverged from `outputs/mymodel`: {outcomes}"
    )


@pytest.mark.parametrize("name", ["gpt2@main", "hf://gpt2@main"])
def test_a_revisioned_single_segment_id_is_absent_not_unreachable(monkeypatch, name):
    """1.25.1 names gpt2@main in its rejection, so strip the revision before counting segments."""
    message = _REJECTION_MESSAGE.replace("gpt2", "gpt2@main", 1)
    _patch_ls(monkeypatch, ValueError(message))
    assert saving_utils.check_hf_model_exists(name) is False


def test_rejection_message_on_a_namespaced_name_still_raises(monkeypatch):
    _patch_ls(monkeypatch, ValueError(_REJECTION_MESSAGE))
    with pytest.raises(RuntimeError):
        saving_utils.check_hf_model_exists("openai-community/gpt2")


def test_a_bare_valueerror_with_no_rejection_wording_always_raises(monkeypatch):
    """huggingface_hub 1.0-1.15 live sockets raise bare ValueError too."""
    _patch_ls(monkeypatch, ValueError("boom"))
    with pytest.raises(RuntimeError) as excinfo:
        saving_utils.check_hf_model_exists("gpt2")
    message = str(excinfo.value)
    assert "connectivity" in message or "rate limiting" in message


def test_classification_never_consults_the_installed_version(monkeypatch):
    """Classify by message, not __version__: a version check hid the 1.0-1.15 gap."""
    _patch_ls(monkeypatch, ValueError(_REJECTION_MESSAGE))
    assert saving_utils.check_hf_model_exists("gpt2") is False

    _patch_ls(monkeypatch, ValueError("Expecting value: line 1 column 1 (char 0)"))
    with pytest.raises(RuntimeError):
        saving_utils.check_hf_model_exists("gpt2")

    assert not hasattr(saving_utils, "_HUB_REJECTS_SINGLE_SEGMENT_IDS"), (
        "recognition is by the rejection wording, which upstream keeps byte "
        "identical across 1.16.0 - 1.25.1, not by a version boundary that has "
        "already moved once"
    )


@pytest.mark.skipif(HfUriError is None, reason = "huggingface_hub < 1.0 has no HfUriError")
def test_hf_uri_error_is_still_absent_not_transport(monkeypatch):
    _patch_ls(monkeypatch, HfUriError("hf://gpt2", "Invalid HF URI 'hf://gpt2'"))
    assert saving_utils.check_hf_model_exists("gpt2") is False


@pytest.mark.parametrize("name", ["gpt2", "bert-base-uncased", "distilgpt2"])
def test_listable_single_segment_id_still_returns_true(monkeypatch, name):
    _patch_ls(monkeypatch, [
        {"name": f"{name}/model.safetensors"},
        {"name": f"{name}/config.json"},
    ])
    assert saving_utils.check_hf_model_exists(name) is True


def test_absent_single_segment_id_still_returns_false(monkeypatch):
    _patch_ls(monkeypatch, NotImplementedError("Access to repositories lists is not implemented."))
    assert saving_utils.check_hf_model_exists("definitely-not-a-real-model-xyz") is False


def test_offline_mode_on_a_single_segment_id_raises(monkeypatch):
    _patch_ls(monkeypatch, OfflineModeIsEnabled("Cannot reach https://huggingface.co"))
    with pytest.raises(RuntimeError):
        saving_utils.check_hf_model_exists("gpt2")


class _GarbageHandler(http.server.BaseHTTPRequestHandler):

    _BODY = b"<html><body>proxy error: not json at all</body></html>"

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self._BODY)))
        self.end_headers()
        self.wfile.write(self._BODY)

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def garbage_endpoint():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _GarbageHandler)
    thread = threading.Thread(target = server.serve_forever, daemon = True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(
    _HUB_HAS_SINGLE_SEGMENT_GUARD,
    reason = "this huggingface_hub refuses single segment ids before it sends a request, "
             "so no transport failure can reach that branch on this version",
)
def test_real_proxy_failure_on_a_single_segment_id_raises(monkeypatch, garbage_endpoint):
    base_fs = saving_utils.HfFileSystem

    class _PinnedEndpoint(base_fs):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("endpoint", garbage_endpoint)
            kwargs["token"] = False
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(saving_utils, "HfFileSystem", _PinnedEndpoint, raising = True)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising = False)

    with pytest.raises(RuntimeError) as excinfo:
        saving_utils.check_hf_model_exists("gpt2")
    assert isinstance(excinfo.value.__cause__, ValueError)
    assert type(excinfo.value.__cause__) is not ValueError, (
        "premise: the parse failure arrives as a ValueError subclass"
    )
