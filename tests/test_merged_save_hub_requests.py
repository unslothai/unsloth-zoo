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

"""Requests a merged save sends to the Hub: counted on a Hub in memory, with the files of every save compared."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

INDEX = "model.safetensors.index.json"
SPM = "tokenizer.model"


class _Hub:
    """Repos as {name: {"files": {path: bytes}, "sha", "token"}}; every request is kept in `seen`."""

    def __init__(self):
        self.repos, self.seen = {}, []
        hub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def answer(self):
                sent = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path = unquote(urlsplit(self.path).path)
                token = (self.headers.get("Authorization") or "").removeprefix("Bearer ") or None
                asked = parse_qs(sent.decode()).get("paths", []) if "/paths-info/" in path else []
                if path != "/api/agent-harnesses":  # huggingface_hub's own, once a day
                    hub.seen.append((" ".join([self.command, path, *asked]), token))
                status, headers, body = hub.route(path, token, sent)
                self.send_response(status)
                for key, value in {"Content-Length": str(len(body)), **headers}.items():
                    self.send_header(key, value)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            do_GET = do_HEAD = do_POST = answer

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        self.endpoint = f"http://127.0.0.1:{server.server_port}"
        threading.Thread(target = server.serve_forever, daemon = True).start()

    def commit(self, name, files, token = None):
        sha = hashlib.sha1(repr(sorted(files.items())).encode()).hexdigest()
        self.repos[name] = {"files": dict(files), "sha": sha, "token": token}

    def route(self, path, token, sent):
        def error(status, code):
            return status, {"X-Error-Code": code, "X-Error-Message": code}, b"{}"

        def answer(payload):
            return 200, {"Content-Type": "application/json"}, json.dumps(payload).encode()

        api = re.fullmatch(r"/api/models/([^/]+/[^/]+)(?:/(revision|tree|paths-info)/([^/]+))?", path)
        file = re.fullmatch(r"/([^/]+/[^/]+)/resolve/([^/]+)/(.+)", path)
        name = (api or file) and (api or file)[1]
        repo = self.repos.get(name)
        if repo is None or repo["token"] not in (None, token):
            return error(401, "RepoNotFound")
        files, sha = repo["files"], repo["sha"]
        if ((api and api[3]) or (file and file[2]) or "main") not in ("main", sha):
            return error(404, "RevisionNotFound")
        if api and api[2] in ("tree", "paths-info"):
            asked = parse_qs(sent.decode()).get("paths", []) if api[2] == "paths-info" else files
            return answer([
                {"type": "file", "path": f, "size": len(files[f]), "oid": hashlib.sha1(files[f]).hexdigest()}
                for f in sorted(asked) if f in files
            ])
        if api:
            return answer({"_id": "1", "id": name, "modelId": name, "sha": sha, "tags": [], "private": False,
                           "siblings": [{"rfilename": f} for f in sorted(files)]})
        if file[3] not in files:
            status, headers, body = error(404, "EntryNotFound")
            return status, {**headers, "X-Repo-Commit": sha}, body
        body = files[file[3]]
        return 200, {"X-Repo-Commit": sha, "ETag": f'"{hashlib.sha1(body).hexdigest()}"'}, body


def _worker(home):
    """Every save of this file in one process: {case: {"requests", "tokens", "files", "local"}}."""
    hub = _Hub()
    os.environ.update(
        HF_ENDPOINT = hub.endpoint, HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_TELEMETRY = "1",
        HF_HOME = f"{home}/hf", HF_HUB_CACHE = f"{home}/hf/hub", HUGGINGFACE_HUB_CACHE = f"{home}/hf/hub",
        UNSLOTH_IS_PRESENT = "1", CUDA_VISIBLE_DEVICES = "",
    )
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "UNSLOTH_ALLOW_CPU"):
        os.environ.pop(name, None)
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    import _merge_e2e_helpers as H
    from unsloth_zoo import saving_utils as S

    results = {}

    def base_files(seed, sharded, **more):
        folder = f"{home}/base{seed}{sharded}"
        torch.manual_seed(seed)
        AutoModelForCausalLM.from_config(H.make_spec("llama").config).to(torch.float32).save_pretrained(
            folder, **({"max_shard_size": "20KB"} if sharded else {}))
        assert Path(folder, INDEX).exists() == sharded
        for name, body in more.items():
            Path(folder, name.replace("_model", ".model")).write_bytes(body)
        return folder, {p.name: p.read_bytes() for p in Path(folder).iterdir()}

    def adapted(folder, targets = ("q_proj", "v_proj", "down_proj")):
        model = get_peft_model(
            AutoModelForCausalLM.from_pretrained(folder, dtype = torch.float32),
            LoraConfig(r = 4, lora_alpha = 8, target_modules = list(targets)),
        )
        H.seed_lora(model)
        return model

    def save(case, model, name, token = None, low_disk = False, out = None, **more):
        out = out or f"{home}/{case.replace(' ', '_')}"
        hub.seen.clear()
        S.merge_and_overwrite_lora(**{**dict(
            get_model_name = lambda *a, **k: name, model = model, tokenizer = None, save_directory = out,
            save_method = "merged_16bit", output_dtype = torch.float32, low_disk_space_usage = low_disk,
            push_to_hub = False, token = token,
        ), **more})
        results[case] = {
            "requests": [r for r, _ in hub.seen],
            "tokens": sorted({str(t) for _, t in hub.seen}),
            "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(out).iterdir() if p.is_file()},
        }

    folder, files = base_files(1, False)
    model = adapted(folder)
    hub.commit("org/one", files)
    save("one local", model, folder)
    save("one", model, "org/one")
    save("one again", model, "org/one")
    save("one over", model, "org/one", out = f"{home}/one_again")
    save("one low disk", model, "org/one", low_disk = True)
    hub.commit("org/one", {**files, SPM: b"added later"})
    save("one changed", model, "org/one")
    resolve, S._resolve_hub_commit = S._resolve_hub_commit, lambda *a, **k: None  # one failed request
    hub.commit("org/blind", {**files, SPM: b"spm"})
    save("one blind", model, "org/blind")
    S._resolve_hub_commit = resolve

    folder, files = base_files(2, True)
    model = adapted(folder)
    hub.commit("org/four", files, token = "hf_owner")
    save("four local", model, folder)
    save("four", model, "org/four", token = "hf_owner")
    save("four again", model, "org/four", token = "hf_owner")
    S._resolve_hub_commit = lambda *a, **k: None
    save("four blind", model, "org/four", token = "hf_owner")
    S._resolve_hub_commit = resolve

    folder, files = base_files(3, True, tokenizer_model = b"spm")
    model = adapted(folder)
    hub.commit("org/spm", files)
    save("spm local", model, folder)
    save("spm", model, "org/spm")
    save("spm again", model, "org/spm")
    save("spm low disk", model, "org/spm", low_disk = True)

    # An mxfp4 save of attention LoRAs moves from the -BF16 repo to its sibling, whose commit is unknown here.
    hub.commit("org/moved-BF16", {name: body for name, body in files.items() if name != SPM})
    hub.commit("org/moved", files)
    S._resolve_hub_commit = lambda name, token: resolve(name, token) if name.endswith("-BF16") else None
    model = adapted(folder, ["q_proj", "v_proj"])
    save("moved", model, None, save_method = "mxfp4", output_dtype = None, get_model_name = lambda name, **k: (
        "org/moved" if name == "org/moved" else "org/moved-BF16"))
    Path(home, "results.json").write_text(json.dumps(results))


@pytest.fixture(scope = "module")
def saves(tmp_path_factory):
    home = tmp_path_factory.mktemp("hub")
    done = subprocess.run([sys.executable, __file__, str(home)], capture_output = True, text = True, timeout = 900)
    assert (home / "results.json").exists(), done.stdout[-2000:] + done.stderr[-4000:]
    return json.loads((home / "results.json").read_text())


def _about(save, name):
    return [r for r in save["requests"] if name in re.split("[/ ]", r)]


@pytest.mark.parametrize("case", ["one", "one again", "one over", "one low disk", "four", "four again"])
def test_a_file_the_base_lacks_is_not_asked_for(saves, case):
    absent = [SPM] if case.startswith("four") else [SPM, INDEX]
    assert [r for name in absent for r in _about(saves[case], name)] == []


@pytest.mark.parametrize("case", ["four", "spm"])
def test_the_shard_index_is_downloaded_once(saves, case):
    assert len(_about(saves[case], INDEX)) == 2  # HEAD + GET
    assert _about(saves[case + " again"], INDEX) == []


def test_every_request_for_a_private_base_carries_its_token(saves):
    assert {t for case in ("four", "four again") for t in saves[case]["tokens"]} == {"hf_owner"}


@pytest.mark.parametrize("case", [
    "one", "one again", "one over", "one low disk", "four", "four again", "four blind", "spm", "spm again", "spm low disk",
])
def test_saved_files_equal_an_export_from_the_same_local_base(saves, case):
    expected = saves[case.split()[0] + " local"]["files"]
    assert saves[case]["files"] == expected
    assert (SPM in expected, INDEX in expected) == {"one": (False, False), "four": (False, True), "spm": (True, True)}[
        case.split()[0]]


def test_a_file_added_to_the_base_since_the_last_save_is_exported(saves):
    assert saves["one changed"]["files"][SPM] == hashlib.sha256(b"added later").hexdigest()


def test_an_unknown_commit_still_asks_for_both_files(saves):
    # Without the commit the listing may describe other files than the ones fetched.
    assert saves["one blind"]["files"][SPM] == hashlib.sha256(b"spm").hexdigest()
    assert _about(saves["one blind"], INDEX) and _about(saves["four blind"], INDEX)


def test_the_listing_of_a_repo_the_save_moved_away_from_is_dropped(saves):
    assert any("org/moved/" in r for r in saves["moved"]["requests"])
    assert saves["moved"]["files"][SPM] == hashlib.sha256(b"spm").hexdigest()


if __name__ == "__main__":
    _worker(sys.argv[1])
