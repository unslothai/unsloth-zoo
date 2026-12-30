# SPDX-License-Identifier: AGPL-3.0-only
import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VENDORED = os.path.join(_REPO_ROOT, "unsloth_zoo", "_vendored")


_SYNC = "unsloth_zoo/_vendored/_licenses.py {} is out of sync with unsloth_zoo/_vendored/{}: copy the file's text into it"


def _load_licenses_module():
    # Load by path to avoid importing unsloth_zoo.
    path = os.path.join(_VENDORED, "_licenses.py")
    spec = importlib.util.spec_from_file_location("unsloth_zoo_vendored_licenses", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read(*parts):
    with open(os.path.join(_VENDORED, *parts), encoding="utf-8") as f:
        return f.read()


def test_embedded_license_is_mit_and_present():
    lic = _load_licenses_module()
    assert "MIT License" in lic.FLA_LICENSE
    assert "Songlin Yang, Yu Zhang, Zhiyuan Li" in lic.FLA_LICENSE
    assert "shall be included in all" in lic.FLA_LICENSE


def test_embedded_text_matches_canonical_files():
    lic = _load_licenses_module()
    assert lic.FLA_LICENSE.strip() == _read("fla", "LICENSE").strip()
    assert lic.NOTICE.strip() == _read("NOTICE").strip()
    assert lic.FLA_MANIFEST.strip() == _read("fla", "MANIFEST").strip(), _SYNC.format("FLA_MANIFEST", "fla/MANIFEST")


def test_embedded_vllm_license_is_apache_and_matches():
    lic = _load_licenses_module()
    assert "Apache License" in lic.VLLM_LICENSE and "Version 2.0" in lic.VLLM_LICENSE
    assert lic.VLLM_LICENSE.strip() == _read("vllm", "LICENSE").strip()
    assert lic.VLLM_MANIFEST.strip() == _read("vllm", "MANIFEST").strip(), _SYNC.format("VLLM_MANIFEST", "vllm/MANIFEST")
    assert "vllm-project/vllm/pull/48792" in lic.NOTICE


def test_embedded_attn_gym_license_is_bsd_and_matches():
    lic = _load_licenses_module()
    assert "BSD 3-Clause License" in lic.ATTN_GYM_LICENSE
    assert lic.ATTN_GYM_LICENSE.strip() == _read("attn_gym", "LICENSE").strip()
    assert lic.ATTN_GYM_MANIFEST.strip() == _read("attn_gym", "MANIFEST").strip(), _SYNC.format(
        "ATTN_GYM_MANIFEST", "attn_gym/MANIFEST"
    )
    assert "meta-pytorch/attention-gym" in lic.NOTICE


def _vendored_texts():
    found = ["NOTICE"]
    for name in sorted(os.listdir(_VENDORED)):
        if os.path.isdir(os.path.join(_VENDORED, name)) and name != "__pycache__":
            found += [name + "/LICENSE", name + "/MANIFEST"]
    assert len(found) > 1
    return found


def test_wheel_and_sdist_carry_the_license_files(tmp_path):
    setuptools = pytest.importorskip("setuptools")
    if int(setuptools.__version__.split(".")[0]) < 77:
        pytest.skip("license-files needs setuptools 77; wheel-smoke.yml checks it with the pinned one")
    pytest.importorskip("wheel")
    # A copy, so that no build folder stays here and git cannot add files to the sdist.
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE", "COPYING"):
        shutil.copy(os.path.join(_REPO_ROOT, name), source / name)
    for name in ("unsloth_zoo", "unsloth_zoo_downloads"):
        shutil.copytree(os.path.join(_REPO_ROOT, name), source / name, ignore=shutil.ignore_patterns("__pycache__"))
    code = f"from setuptools import build_meta as b; b.build_sdist({str(out)!r}); b.build_wheel({str(out)!r})"
    done = subprocess.run([sys.executable, "-c", code], cwd=source, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]

    with zipfile.ZipFile(next(out.glob("*.whl"))) as wheel:
        inside = {name: wheel.read(name) for name in wheel.namelist()}
    with tarfile.open(next(out.glob("*.tar.gz"))) as sdist:
        packed = {m.name.split("/", 1)[1]: sdist.extractfile(m).read() for m in sdist.getmembers() if m.isfile()}
    info = next(name.split("/")[0] for name in inside if name.endswith(".dist-info/METADATA"))
    for name in _vendored_texts():
        path = "unsloth_zoo/_vendored/" + name
        with open(os.path.join(_VENDORED, name), "rb") as f:
            text = f.read()
        assert inside.get(path) == text, f"the wheel lacks {path}"
        assert packed.get(path) == text, f"the sdist lacks {path}"
        if not name.endswith("MANIFEST"):
            assert inside.get(f"{info}/licenses/{path}") == text, f"the wheel's license folder lacks {path}"
    assert f"{info}/licenses/LICENSE" in inside and f"{info}/licenses/COPYING" in inside
