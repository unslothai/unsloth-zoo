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


"""One CPU load asks the Hub once per repo which commit a revision names, and a pin never reaches another repo."""

import json

import pytest

from test_cpu_tokenizer_subfolder import _save_tiny, _save_tokenizer

SHAS = {"org/tiny": "a" * 40, "org/tiny-bnb-4bit": "b" * 40, "org/words": "c" * 40}


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """A cache holding SHAS' repos at main, and a Hub that knows their commits and has no other file."""
    try:
        from transformers.utils.hub import resolve_revision  # noqa: F401
    except ImportError:
        pytest.skip(reason = "transformers without resolve_revision: nothing is pinned")
    from huggingface_hub import constants, set_client_factory
    from huggingface_hub.utils import _http
    httpx = getattr(_http, "httpx2", None) or _http.httpx  # huggingface_hub 2 moved to httpx2
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    for repo, sha in SHAS.items():
        root = tmp_path / ("models--" + repo.replace("/", "--"))
        _save_tiny(root / "snapshots" / sha)
        _save_tokenizer(root / "snapshots" / sha, words = "f e d c b a" if repo == "org/words" else "a b c d e f")
        (root / "refs").mkdir()
        (root / "refs" / "main").write_text(sha)
    requests = []

    def answer(request):
        path = request.url.path
        requests.append(path)
        repo = path.removeprefix("/api/models/").removesuffix("/revision/main")
        if repo in SHAS:
            return httpx.Response(200, content = json.dumps({"id": repo, "sha": SHAS[repo]}))
        for name, sha in SHAS.items():
            if any(other in path for other in SHAS.values() if other != sha) and f"/{name}/" in path:
                pytest.fail(f"{path} asks {name} for another repo's commit")
        known = any(f"/{name}/" in path for name in SHAS)
        return httpx.Response(404, headers = {"X-Error-Code": "EntryNotFound" if known else "RepoNotFound"})

    set_client_factory(lambda: httpx.Client(transport = httpx.MockTransport(answer)))
    yield tmp_path, requests
    set_client_factory(_http.default_client_factory)


def _load(hub, name, **kwargs):
    from unsloth_zoo.cpu.loader import FastCPUModel
    return FastCPUModel.from_pretrained(name, cache_dir = str(hub[0]), load_in_4bit = False, max_seq_length = 64, **kwargs)


@pytest.mark.parametrize("revision", [None, "main"])
def test_the_commit_is_looked_up_once(hub, revision):
    model, tokenizer = _load(hub, "org/tiny", revision = revision)
    # transformers itself may ask once more while it builds the tokenizer.
    lookups = [path for path in hub[1] if path in ("/api/models/org/tiny", "/api/models/org/tiny/revision/main")]
    assert len(lookups) <= 2, hub[1]
    # Read again at export: what the caller asked for, not the pin.
    assert type(tokenizer._unsloth_tokenizer_source_kwargs["revision"]) is type(revision)
    assert model._unsloth_tokenizer_base_source[1]["revision"] == revision


def test_every_repo_gets_its_own_commit(hub):
    _, tokenizer = _load(hub, "org/tiny-bnb-4bit", tokenizer_name = "org/words")
    assert tokenizer("a b c")["input_ids"][:3] == [8, 7, 6]
    assert any(path == "/api/models/org/tiny" for path in hub[1])


def test_a_missing_repo_is_not_probed_for_an_adapter_online(hub):
    with pytest.raises(OSError, match = "org/typo"):
        _load(hub, "org/typo")
    assert not [path for path in hub[1] if path.endswith("adapter_config.json")][1:], hub[1]


def test_a_cached_adapter_the_hub_no_longer_shows_still_loads(hub):
    root = hub[0] / "models--org--gone"
    (root / "snapshots" / ("d" * 40)).mkdir(parents = True)
    (root / "snapshots" / ("d" * 40) / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "base_model_name_or_path": "org/tiny", "revision": None}))
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text("d" * 40)
    from unsloth_zoo.cpu import loader
    with pytest.raises(LookupError):
        loader._pin_revision("org/gone", None, None, cache_dir = str(hub[0]))
    assert loader._adapter_base_model("org/gone", None, None, cache_dir = str(hub[0]), local_files_only = True) == \
        ("org/tiny", None)


def test_offline_and_folders_keep_the_revision(monkeypatch, tmp_path):
    from huggingface_hub import constants
    from unsloth_zoo.cpu.loader import _pin_revision
    assert _pin_revision(str(tmp_path), "main", None) == "main"
    assert _pin_revision("org/tiny", None, None, local_files_only = True) is None
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert _pin_revision("org/tiny", None, None) is None
