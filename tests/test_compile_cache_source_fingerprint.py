# SPDX-License-Identifier: AGPL-3.0-only

"""Mega-cache keys on the Unsloth core source, not just versions: a bundle written by older core code (same version
string, as with git installs) must miss, while the same source must still hit. CPU only, real CacheArtifactManager."""

import base64
import hashlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest

_cache = pytest.importorskip("torch.compiler._cache")
# Registers the "autotune" artifact type; a fresh process on torch 2.15 has not imported it yet.
pytest.importorskip("torch._inductor.runtime.autotune_cache")
Manager = _cache.CacheArtifactManager

_COMPILE_CACHE_PATH = Path(__file__).resolve().parents[1] / "unsloth_zoo" / "compile_cache.py"


def _fresh_module():
    spec = importlib.util.spec_from_file_location("zoo_compile_cache_source_fp", _COMPILE_CACHE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not module._mega_cache_supported():
        pytest.skip(reason = "mega-cache needs torch >= 2.7 (torch.compiler._cache)")
    return module


def _install_core(site, source, version = "2099.1.1", editable = False):
    """A fake installed `unsloth`: package plus a dist-info whose RECORD carries real file hashes."""
    package = site / "unsloth"
    package.mkdir(parents = True, exist_ok = True)
    files = {"__init__.py": "", "models/_block_compile.py": source}
    for relative, text in files.items():
        path = package / relative
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(text)
    if editable:
        return package
    info = site / f"unsloth-{version}.dist-info"
    info.mkdir(exist_ok = True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: unsloth\nVersion: {version}\n")
    lines = []
    for relative in files:
        data = (package / relative).read_bytes()
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        lines.append(f"unsloth/{relative},sha256={digest},{len(data)}")
    lines.append(f"unsloth-{version}.dist-info/RECORD,,")
    (info / "RECORD").write_text("\n".join(lines) + "\n")
    return package


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_MEGA_CACHE", "1")
    monkeypatch.setenv("UNSLOTH_MEGA_CACHE_DIR", str(tmp_path / "mega"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    monkeypatch.delitem(sys.modules, "unsloth", raising = False)
    original_path = list(sys.path)

    def use_site(site):
        sys.path[:] = [str(site)] + original_path
        importlib.invalidate_caches()

    yield tmp_path, use_site
    sys.path[:] = original_path
    importlib.invalidate_caches()


def _run(use_site, site, save):
    """One "process": load for a model, optionally record + save. Returns (hit, key, unsloth fingerprint)."""
    use_site(site)
    module = _fresh_module()
    with Manager.with_fresh_cache():
        hit = module.megacache_load("gemma4", {"fullgraph": True}, {})
        key = module._STATE["loaded_key"]
        if save:
            Manager.record_artifact("autotune", "kernel-from-this-core", {"timing": 1.0})
            assert module.megacache_save()
    return hit, key, module._environment_fingerprint()["unsloth_source"]


def test_different_core_source_same_version_never_shares_a_bundle(env):
    tmp_path, use_site = env
    base, head = tmp_path / "base_site", tmp_path / "head_site"
    _install_core(base, "SLIDING = 'window first'\n")
    _install_core(head, "SLIDING = 'flags first'\n")

    hit, base_key, base_fp = _run(use_site, base, save = True)
    assert not hit and base_fp["version"] == "2099.1.1"

    # Upgrade to new core code under the same version string: must miss and compile locally.
    hit, head_key, head_fp = _run(use_site, head, save = False)
    assert head_fp["version"] == base_fp["version"]
    assert head_fp["source"] != base_fp["source"]
    assert head_key != base_key
    assert not hit

    # Same core again: the bundle it wrote is reused.
    hit, again_key, _ = _run(use_site, base, save = False)
    assert again_key == base_key
    assert hit


def test_version_change_alone_changes_the_key(env):
    tmp_path, use_site = env
    old, new = tmp_path / "old_site", tmp_path / "new_site"
    _install_core(old, "X = 1\n", version = "2099.1.1")
    _install_core(new, "X = 1\n", version = "2099.1.2")
    for path in (old / "unsloth").rglob("*.py"):
        stat = path.stat()
        os.utime(new / path.relative_to(old), ns = (stat.st_atime_ns, stat.st_mtime_ns))
    _, old_key, old_fp = _run(use_site, old, save = True)
    hit, new_key, new_fp = _run(use_site, new, save = False)
    assert old_fp["source"] == new_fp["source"]
    assert old_key != new_key and not hit


def test_editable_checkout_keys_on_its_files(env):
    tmp_path, use_site = env
    site = tmp_path / "checkout"
    package = _install_core(site, "A = 1\n", editable = True)
    _, first_key, first_fp = _run(use_site, site, save = True)
    assert first_fp["version"] is None and first_fp["source"]
    hit, same_key, _ = _run(use_site, site, save = False)
    assert same_key == first_key and hit
    target = package / "models" / "_block_compile.py"
    target.write_text("A = 22\n")
    stat = target.stat()
    os.utime(target, ns = (stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    hit, edited_key, _ = _run(use_site, site, save = False)
    assert edited_key != first_key and not hit


def test_record_of_a_shadowed_copy_is_not_trusted(env):
    """A source checkout earlier on sys.path shadows an installed copy: the installed RECORD must not key it."""
    tmp_path, use_site = env
    installed = tmp_path / "installed"
    _install_core(installed, "OLD = 1\n")
    checkout = tmp_path / "checkout"
    _install_core(checkout, "NEW = 1\n", editable = True)
    sys.path[:] = [str(checkout), str(installed)] + [p for p in sys.path if p not in (str(checkout), str(installed))]
    importlib.invalidate_caches()
    module = _fresh_module()
    fingerprint = module._package_source_fingerprint("unsloth")
    assert fingerprint["version"] is None
    assert fingerprint["source"] == module._walk_source_digest(str((checkout / "unsloth").resolve()))


def test_missing_core_is_none_and_never_raises(env, monkeypatch):
    module = _fresh_module()
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None)
    assert module._package_source_fingerprint("unsloth") is None
    monkeypatch.setattr(module, "_compute_package_source_fingerprint", lambda name: 1 / 0)
    module._SOURCE_FINGERPRINTS.clear()
    assert module._package_source_fingerprint("unsloth") is None
    assert module._environment_fingerprint()["unsloth_source"] is None


def test_installed_file_edited_in_place_is_not_keyed_by_its_stale_record(env):
    """Copying a new module over an installed one leaves RECORD stale; its size check routes to the file walk."""
    tmp_path, use_site = env
    site = tmp_path / "site"
    package = _install_core(site, "SLIDING = 'window first'\n")
    _, before_key, before_fp = _run(use_site, site, save = True)
    (package / "models" / "_block_compile.py").write_text("SLIDING = 'flags first, longer'\n")
    hit, after_key, after_fp = _run(use_site, site, save = False)
    assert after_fp["version"] == before_fp["version"]
    assert after_fp["source"] != before_fp["source"]
    assert after_key != before_key and not hit


def test_installed_file_same_size_edit_in_place_moves_the_key(env):
    """A same-size edit passes the RECORD size check; the file's new mtime must still move the key."""
    tmp_path, use_site = env
    site = tmp_path / "site"
    package = _install_core(site, "LIMIT = 1\n")
    _, before_key, before_fp = _run(use_site, site, save = True)
    target = package / "models" / "_block_compile.py"
    target.write_text("LIMIT = 2\n")
    stat = target.stat()
    os.utime(target, ns = (stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    hit, after_key, after_fp = _run(use_site, site, save = False)
    assert after_fp["version"] == before_fp["version"]
    assert after_fp["source"] != before_fp["source"]
    assert after_key != before_key and not hit
