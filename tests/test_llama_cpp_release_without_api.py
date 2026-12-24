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

"""llama.cpp releases without api.github.com, and installs older than the model being exported.

The API allows 60 unauthenticated calls an hour per address, which Colab machines share. A 403 there used to end in a
build of the fork's default branch, whose converter lacks new architectures."""

import hashlib
import io
import json
import os
import sys
import tarfile

import pytest
import requests

from unsloth_zoo import llama_cpp

FORK = "https://github.com/unslothai/llama.cpp"
TAG = "b9999-mix-abc1234"
NEWER_UNLISTED = "b9999-mix-fff0000"
OLDER = "b9999-mix-0000aaa"
SOURCE = f"llama.cpp-source-{TAG}.tar.gz"
ARCH = "BrandNewForCausalLM"


def _source_archive():
    buffer = io.BytesIO()
    with tarfile.open(fileobj = buffer, mode = "w:gz") as tar:
        for name in ("src/stub.c", "ggml/stub.c", "common/stub.c", "convert_lora_to_gguf.py"):
            info = tarfile.TarInfo(f"llama.cpp-{TAG}/{name}")
            info.size = 3
            tar.addfile(info, io.BytesIO(b"//\n"))
    return buffer.getvalue()


class GitHub:
    """Serves the fork's web pages and downloads; the API answers `api_status`."""

    def __init__(self):
        self.api_status, self.page_ok, self.feed_ok = 403, True, True
        self.urls, self.archive = [], _source_archive()

    def _response(self, url, status = 200, body = b""):
        response = requests.Response()
        response.status_code, response.url, response._content = status, url, body
        return response

    def get(self, url, **kwargs):
        self.urls.append(url)
        if url.startswith("https://api.github.com/"):
            return self._response(url, self.api_status)
        if url == f"{FORK}/releases/latest" and self.page_ok:
            return self._response(f"{FORK}/releases/tag/{TAG}")
        if url == f"{FORK}/releases.atom" and self.feed_ok:
            entries = ((OLDER, "2026-01-01"), (TAG, "2026-01-02"), (NEWER_UNLISTED, "2026-01-03"))  # not by date
            ids = "".join(f"<entry>\n<id>tag:github.com,2008:Repository/1/{t}</id>\n    <updated>{d}T00:00:00Z</updated></entry>"
                          for t, d in entries)
            return self._response(url, body = f"<id>tag:github.com,2008:{FORK}/releases</id>{ids}".encode())
        if url == f"{FORK}/releases/download/{TAG}/llama-prebuilt-sha256.json":
            artifacts = {SOURCE: {"sha256": hashlib.sha256(self.archive).hexdigest()}, "llama-prebuilt-manifest.json": {}}
            return self._response(url, body = json.dumps({"artifacts": artifacts}).encode())
        return self._response(url, 404)

    def api_calls(self):
        return [u for u in self.urls if u.startswith("https://api.github.com/")]


@pytest.fixture
def github(monkeypatch, tmp_path):
    for name in ("UNSLOTH_LLAMA_TAG", "UNSLOTH_LLAMA_CPP_CONVERTER_TAG", "UNSLOTH_LLAMA_CPP_SCRIPTS_DIR",
                 "UNSLOTH_LLAMA_FORCE_COMPILE", "UNSLOTH_AUTO_INSTALL", "UNSLOTH_OFFLINE",
                 "UNSLOTH_LLAMA_CPP_OFFLINE", "UNSLOTH_CONVERTER_STAGE", "GH_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_LLAMA_CPP_CONVERTER_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(llama_cpp, "_PREBUILT_RESOLVED_RELEASE", {})
    llama_cpp._latest_converter_release_tag.cache_clear()
    llama_cpp._FORK_RELEASE_TAGS.clear()
    server = GitHub()
    monkeypatch.setattr(llama_cpp.requests, "get", server.get)
    monkeypatch.setattr(llama_cpp.time, "sleep", lambda s: None)

    def download(url, dest):
        assert url == f"{FORK}/releases/download/{TAG}/{SOURCE}"
        with open(dest, "wb") as f:
            f.write(server.archive)

    monkeypatch.setattr(llama_cpp, "_download_archive", download)
    yield server
    llama_cpp._latest_converter_release_tag.cache_clear()


@pytest.mark.parametrize("status", [403, 429, 500])
def test_a_refusing_api_still_finds_the_latest_release(github, status):
    github.api_status = status
    tag, assets = llama_cpp._resolve_llama_cpp_release()
    assert tag == TAG
    assert assets[SOURCE] == f"{FORK}/releases/download/{TAG}/{SOURCE}"
    assert {"llama-prebuilt-manifest.json", "llama-prebuilt-sha256.json"} <= set(assets)
    if status != 500:
        assert len(github.api_calls()) == 1  # a used-up quota is not asked again


def test_the_converter_comes_from_that_release(github):
    assert llama_cpp._latest_converter_release_tag("") == TAG


def test_the_feed_answers_when_the_page_does_not_and_skips_a_release_without_files(github):
    github.page_ok = False
    assert llama_cpp._resolve_llama_cpp_release()[0] == TAG
    assert any(NEWER_UNLISTED in u for u in github.urls) and not any(OLDER in u for u in github.urls)


def test_a_pinned_release_needs_no_api(github, monkeypatch):
    monkeypatch.setenv("UNSLOTH_LLAMA_TAG", TAG)
    assert llama_cpp._resolve_llama_cpp_release()[0] == TAG
    assert llama_cpp._fork_release_tag_for("b9999") == NEWER_UNLISTED  # a plain upstream pin, from the feed


def test_the_source_assets_of_a_tag_need_no_api(github):
    assets, checksums = llama_cpp._fork_release_source_assets(TAG)
    assert SOURCE in assets and checksums[SOURCE]["sha256"]


@pytest.fixture
def shell(monkeypatch, tmp_path):
    commands = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(llama_cpp, "check_build_requirements", lambda *a, **k: ([], "debian"))
    monkeypatch.setattr(llama_cpp, "do_we_need_sudo", lambda *a, **k: False)
    monkeypatch.setattr(llama_cpp, "check_pip", lambda *a, **k: "pip")
    monkeypatch.setattr(llama_cpp, "try_execute", lambda *a, **k: None)
    monkeypatch.setattr(llama_cpp, "try_execute_with_auto_install", lambda c, **k: commands.append(c))
    return commands


def test_a_403_installs_the_release_source_not_the_default_branch(github, shell, tmp_path):
    folder = tmp_path / "llama.cpp"
    llama_cpp.install_llama_cpp(llama_cpp_folder = str(folder), just_clone_repo = True)
    assert not [c for c in shell if "git clone" in c]
    assert (folder / "convert_lora_to_gguf.py").is_file()


def test_the_default_branch_is_the_last_resort_and_says_so(github, shell, tmp_path, capsys):
    github.page_ok = github.feed_ok = False
    llama_cpp.install_llama_cpp(llama_cpp_folder = str(tmp_path / "llama.cpp"), just_clone_repo = True)
    assert len([c for c in shell if "git clone" in c]) == 1
    out = capsys.readouterr().out
    assert "default branch" in out and "GH_TOKEN" in out


def _converter(folder, archs):
    """A package-layout converter whose map holds `archs`."""
    (folder / "conversion").mkdir(parents = True)
    entries = ", ".join(f'"{a}": "m"' for a in archs)
    (folder / "conversion/__init__.py").write_text(f"TEXT_MODEL_MAP = {{{entries}}}\nMMPROJ_MODEL_MAP = {{}}\n")
    script = folder / "convert_hf_to_gguf.py"
    script.write_text("from conversion import TEXT_MODEL_MAP\n")
    return str(script)


@pytest.fixture
def old_and_new(github, monkeypatch, tmp_path):
    old, new = _converter(tmp_path / "old", ["LlamaForCausalLM"]), _converter(tmp_path / "new", ["LlamaForCausalLM", ARCH])
    asked = []

    def download(name = None, staged_tag = None):
        asked.append(staged_tag)
        return new, {"LlamaForCausalLM", ARCH}, set()

    monkeypatch.setattr(llama_cpp, "_download_convert_hf_to_gguf", download)
    return old, new, asked


class _Chosen(Exception):
    pass


def _converter_used(monkeypatch, tmp_path, converter, arch, archs = None):
    def stop(location, *a, **k):
        raise _Chosen(location)

    monkeypatch.setattr(llama_cpp, "_resolve_converter_and_gguf", stop)
    model = tmp_path / "model"
    model.mkdir(exist_ok = True)
    (model / "config.json").write_text(json.dumps({"architectures": [arch]}))
    with pytest.raises(_Chosen) as chosen:
        llama_cpp.convert_to_gguf("m", str(model), converter_location = converter, supported_text_archs = archs)
    return chosen.value.args[0]


@pytest.mark.parametrize("archs", [None, {"LlamaForCausalLM"}])
def test_an_install_older_than_the_model_converts_with_the_latest_release(old_and_new, monkeypatch, tmp_path, archs):
    old, new, asked = old_and_new
    assert _converter_used(monkeypatch, tmp_path, old, ARCH, archs) == new
    assert asked == [TAG]


def test_an_install_that_knows_the_model_is_kept_without_network(old_and_new, github, monkeypatch, tmp_path):
    old, _, asked = old_and_new
    assert _converter_used(monkeypatch, tmp_path, old, "LlamaForCausalLM") == old
    assert not asked and not github.urls


@pytest.mark.parametrize("name, value", [("UNSLOTH_LLAMA_CPP_CONVERTER_TAG", "b1-mix-a"), ("UNSLOTH_LLAMA_TAG", "b1-mix-a"),
                                         ("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR", "/pinned"), ("UNSLOTH_OFFLINE", "1")])
def test_a_pinned_or_offline_export_is_not_moved(old_and_new, github, monkeypatch, tmp_path, name, value):
    old, _, asked = old_and_new
    monkeypatch.setenv(name, value)
    assert _converter_used(monkeypatch, tmp_path, old, ARCH) == old
    assert not asked and not github.urls


def _quantizer(path, body):
    path.write_text(f"#!{sys.executable}\nimport sys\n{body}\n")
    path.chmod(0o755)
    return str(path)


posix_only = pytest.mark.skipif(os.name == "nt", reason = "the stand-in llama-quantize is a script")
TOO_OLD = "sys.stderr.write(\"error loading model architecture: unknown model architecture: 'brandnew'\"); sys.exit(1)"


@posix_only
@pytest.mark.parametrize("print_output", [False, True])
def test_an_old_llama_quantize_is_replaced_for_the_export(github, monkeypatch, tmp_path, print_output):
    old = _quantizer(tmp_path / "old-quantize", TOO_OLD)
    new = _quantizer(tmp_path / "new-quantize", "open(sys.argv[2], 'w').write('ok')")
    monkeypatch.setattr(llama_cpp, "_newer_quantizer", lambda q: new if q == old else None)
    (tmp_path / "in.gguf").write_text("x")
    out = str(tmp_path / "out.gguf")
    assert llama_cpp.quantize_gguf(str(tmp_path / "in.gguf"), out, "q4_k_m", old, 1, print_output) == out
    assert open(out).read() == "ok"


@posix_only
def test_an_old_llama_quantize_without_a_newer_one_says_what_to_do(github, monkeypatch, tmp_path):
    old = _quantizer(tmp_path / "old-quantize", TOO_OLD)
    github.page_ok = github.feed_ok = False
    (tmp_path / "in.gguf").write_text("x")
    with pytest.raises(RuntimeError, match = "Update llama.cpp"):
        llama_cpp.quantize_gguf(str(tmp_path / "in.gguf"), str(tmp_path / "out.gguf"), "q4_k_m", old, 1, False)


def test_a_newer_quantizer_is_verified_and_kept_out_of_the_install(github, monkeypatch, tmp_path):
    placed = []

    def stage(folder, tag, name, url, expected_sha256 = None, **kwargs):
        placed.append((folder, tag, name, expected_sha256))
        return os.path.join(folder, "llama-quantize"), None

    monkeypatch.setattr(llama_cpp, "_stage_prebuilt_install", stage)
    monkeypatch.setattr(llama_cpp, "_select_cpu_assets", lambda tag, assets, manifest: [(SOURCE, assets[SOURCE])])
    folder = str(tmp_path / "cache" / f"llama-quantize-{TAG}")
    assert llama_cpp._newer_quantizer("/old/llama-quantize") == os.path.join(folder, "llama-quantize")
    assert placed == [(folder, TAG, SOURCE, hashlib.sha256(github.archive).hexdigest())]
    assert llama_cpp._newer_quantizer(os.path.join(folder, "llama-quantize")) is None


@pytest.mark.parametrize("name, value", [("UNSLOTH_LLAMA_FORCE_COMPILE", "1"), ("UNSLOTH_AUTO_INSTALL", "0"),
                                         ("UNSLOTH_OFFLINE", "1"), ("UNSLOTH_LLAMA_TAG", TAG)])
def test_no_quantizer_is_downloaded_against_the_users_choice(github, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    assert llama_cpp._newer_quantizer("/old/llama-quantize") is None
    assert not github.urls
