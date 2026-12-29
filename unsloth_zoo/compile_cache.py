# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Bundles are executable torch.compile artifacts, reused only on an exact environment and source match."""

__all__ = [
    "megacache_is_enabled",
    "megacache_load",
    "megacache_save",
    "megacache_status",
]

import atexit
import contextlib
import errno
import hashlib
import json
import os
import re
import stat
import sys
import time

_UNSLOTH_ENABLE_LOGGING = os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1"

_FORMAT_VERSION = 1
_BUNDLE_NAME = "megacache.bin"
_MANIFEST_NAME = "manifest.json"
_LOCK_NAME = ".lock"
# Bounded so a wedged writer cannot hang interpreter exit; on timeout the save is skipped.
_LOCK_TIMEOUT = 60

# Every upgrade or source edit starts a new key folder, so folders nobody loads any more would pile up.
# Only age decides: other environments share this cache, and each of their load hits renews the folder.
# The root may be any folder of the user, so a folder is ours only if every name in it matches.
_KEY_FOLDER = re.compile(r"[0-9a-f]{32}")
_OWN_FILE = re.compile(r"(manifest\.json|megacache(-[0-9a-f]{16})?\.bin)(\.tmp\.[0-9]+)?")
_UNUSED_SECONDS = 30 * 24 * 60 * 60

# The key is the set of models loaded in this process, not the call order.
_STATE = {
    "armed": False,
    "loaded_key": None,
    "hit": False,
    "model_keys": [],
    "loaded_model_keys": [],
    "atexit_registered": False,
}


def _log(message):
    if _UNSLOTH_ENABLE_LOGGING:
        print(f"Unsloth: Mega-cache {message}", flush = True)
pass


def megacache_is_enabled():
    # On by default only on POSIX, where owner, mode and symlink checks refuse untrusted executable caches.
    value = os.environ.get("UNSLOTH_MEGA_CACHE", "").strip().lower()
    if value in ("0", "off", "false", "no"):
        return False
    if value in ("1", "on", "true", "yes"):
        return True
    return os.name == "posix"
pass


def _clean_up_is_enabled():
    value = os.environ.get("UNSLOTH_MEGA_CACHE_CLEANUP", "").strip().lower()
    return value not in ("0", "off", "false", "no")
pass


def _cache_root():
    root = os.path.expanduser(os.environ.get("UNSLOTH_MEGA_CACHE_DIR", ""))
    if root == "":
        home = os.path.expanduser("~")
        # Without a resolvable home, disable rather than write a literal ~ directory into the CWD.
        if home == "~" or not os.path.isdir(home):
            return None
        root = os.path.join(home, ".cache", "unsloth", "mega_cache")
    # realpath, not abspath: a symlink followed by .. would validate one dir and open another.
    return os.path.realpath(root)
pass


def _is_trusted_directory(path, *, allow_missing = True):
    """Checksums only catch corruption, so POSIX dirs must also pass owner, mode and symlink checks."""
    if path is None:
        return True
    try:
        if os.name != "posix":
            try:
                directory_stat = os.lstat(path)
            except FileNotFoundError:
                return allow_missing
            return stat.S_ISDIR(directory_stat.st_mode)

        # A non-sticky group/world-writable ancestor lets a 0700 leaf be swapped before open().
        target = os.path.abspath(os.fspath(path))
        current = target
        target_exists = False
        while True:
            try:
                directory_stat = os.lstat(current)
                if not stat.S_ISDIR(directory_stat.st_mode):
                    return False
                if current == target:
                    target_exists = True
                    if directory_stat.st_uid != os.geteuid():
                        return False
                writable_by_others = directory_stat.st_mode & 0o022
                # Sticky exemption only for root/self-owned dirs (owner can rename entries).
                sticky_trusted = (directory_stat.st_mode & stat.S_ISVTX) and (
                    directory_stat.st_uid in (0, os.geteuid())
                )
                if writable_by_others and not sticky_trusted:
                    return False
            except FileNotFoundError:
                pass

            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent

        return target_exists or allow_missing
    except Exception:
        return False
pass


def _ensure_private_directory(path):
    """Create each missing dir as 0700, since makedirs applies the mode only to the leaf."""
    try:
        target = os.path.abspath(os.fspath(path))
        if os.name != "posix":
            os.makedirs(target, exist_ok = True)
            return _is_trusted_directory(target)
        components = []
        current = target
        while True:
            components.append(current)
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
        for directory in reversed(components):
            try:
                os.mkdir(directory, 0o700)
            except FileExistsError:
                pass
        return _is_trusted_directory(target)
    except Exception:
        return False
pass


def _mega_cache_supported():
    try:
        import torch
        return (
            hasattr(torch.compiler, "save_cache_artifacts")
            and hasattr(torch.compiler, "load_cache_artifacts")
        )
    except Exception:
        return False
pass


def _environment_fingerprint():
    fingerprint = {
        "format": _FORMAT_VERSION,
        "torch": None,
        "cuda": None,
        "hip": None,
        "python": "%d.%d" % sys.version_info[:2],
        "triton": None,
        "transformers": None,
        "unsloth_zoo": None,
        "gpu_name": None,
        "gpu_capability": None,
        "gpu_arch": None,
        "xpu_name": None,
    }
    try:
        import torch
        fingerprint["torch"] = str(torch.__version__)
        fingerprint["cuda"] = str(torch.version.cuda)
        fingerprint["hip"] = str(getattr(torch.version, "hip", None))
        if torch.cuda.is_available():
            # Query the bound device, not device 0: mixed-arch hosts need a key per GPU type.
            device = torch.cuda.current_device()
            fingerprint["gpu_name"] = torch.cuda.get_device_name(device)
            capability = torch.cuda.get_device_capability(device)
            fingerprint["gpu_capability"] = f"sm_{capability[0]}{capability[1]}"
            # ROCm reports one capability for several ISAs (gfx1100/gfx1101).
            if getattr(torch.version, "hip", None):
                fingerprint["gpu_arch"] = getattr(
                    torch.cuda.get_device_properties(device), "gcnArchName", None
                )
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            fingerprint["xpu_name"] = torch.xpu.get_device_name(torch.xpu.current_device())
    except Exception:
        pass
    try:
        import triton
        fingerprint["triton"] = str(getattr(triton, "__version__", None))
    except Exception:
        pass
    try:
        import transformers
        fingerprint["transformers"] = str(transformers.__version__)
    except Exception:
        pass
    try:
        from . import __version__ as zoo_version
        fingerprint["unsloth_zoo"] = str(zoo_version)
    except Exception:
        pass
    # Versions alone miss git / source installs that change code but keep the version string.
    fingerprint["unsloth_source"] = _package_source_fingerprint("unsloth")
    fingerprint["unsloth_zoo_source"] = _package_source_fingerprint("unsloth_zoo")
    return fingerprint
pass


_SOURCE_FINGERPRINTS = {}


def _package_source_fingerprint(package):
    if package not in _SOURCE_FINGERPRINTS:
        try:
            _SOURCE_FINGERPRINTS[package] = _compute_package_source_fingerprint(package)
        except Exception:
            _SOURCE_FINGERPRINTS[package] = None
    return _SOURCE_FINGERPRINTS[package]
pass


def _package_directory(package):
    module = sys.modules.get(package)
    origin = getattr(module, "__file__", None) if module is not None else None
    if origin is None:
        # find_spec on a top-level name locates the package without importing it.
        import importlib.util
        spec = importlib.util.find_spec(package)
        origin = getattr(spec, "origin", None) if spec is not None else None
    if not origin or not os.path.isfile(origin):
        return None
    return os.path.dirname(os.path.realpath(origin))
pass


def _record_source_digest(package, directory):
    """Digest of RECORD hashes plus mtimes, since a same-size edit in place leaves the RECORD hash stale."""
    from importlib import metadata
    distribution = metadata.distribution(package)
    located = os.path.realpath(str(distribution.locate_file(f"{package}/__init__.py")))
    if located != os.path.join(directory, "__init__.py"):
        return None, None
    record = distribution.read_text("RECORD") or ""
    prefix = package + "/"
    site = os.path.dirname(directory)
    entries = []
    for line in record.splitlines():
        parts = line.rsplit(",", 2)
        if len(parts) != 3 or not parts[0].startswith(prefix) or not parts[0].endswith(".py") or not parts[1]:
            continue
        try:
            file_stat = os.stat(os.path.join(site, parts[0]))
            if file_stat.st_size != int(parts[2]):
                return distribution.version, None
        except (OSError, ValueError):
            return distribution.version, None
        entries.append(f"{parts[0]},{parts[1]},{file_stat.st_mtime_ns}")
    if not entries:
        return distribution.version, None
    return distribution.version, hashlib.sha256("\n".join(sorted(entries)).encode("utf-8")).hexdigest()[:32]
pass


def _walk_source_digest(directory):
    """Stats every .py, not contents, to avoid reading every source at model load."""
    digest = hashlib.sha256()
    for current, directories, files in os.walk(directory):
        directories[:] = sorted(d for d in directories if d != "__pycache__" and not d.startswith("."))
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            path = os.path.join(current, name)
            try:
                file_stat = os.stat(path)
            except OSError:
                continue
            relative = os.path.relpath(path, directory).replace(os.sep, "/")
            digest.update(f"{relative}\0{file_stat.st_size}\0{file_stat.st_mtime_ns}\n".encode("utf-8"))
    return digest.hexdigest()[:32]
pass


def _compute_package_source_fingerprint(package):
    directory = _package_directory(package)
    if directory is None:
        return None
    version, source = None, None
    try:
        version, source = _record_source_digest(package, directory)
    except Exception:
        pass
    if source is None:
        source = _walk_source_digest(directory)
    return {"version": version, "source": source}
pass


def _model_key(model_type, compile_kwargs, torch_compile_options):
    """compile_kwargs must hold the arguments that change the generated source and so the traced graphs."""
    payload = {
        "model_type": str(model_type),
        "compile_kwargs": {k: compile_kwargs[k] for k in sorted(compile_kwargs)},
        "torch_compile_options": {k: torch_compile_options[k] for k in sorted(torch_compile_options)},
    }
    return payload
pass


def _register_model_key(entry):
    if entry in _STATE["model_keys"]:
        return False
    _STATE["model_keys"] = sorted(
        [*_STATE["model_keys"], entry],
        key = lambda item: json.dumps(item, sort_keys = True, default = str),
    )
    return True
pass


def _bundle_key():
    payload = json.dumps(
        {"env": _environment_fingerprint(), "models": _STATE["model_keys"]},
        sort_keys = True, default = str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
pass


def _bundle_paths(key):
    root = _cache_root()
    if root is None:
        return None, None
    directory = os.path.join(root, key)
    # Validating the key dir also vets the root as an ancestor, so a sticky root-owned /tmp is fine.
    if not _is_trusted_directory(directory):
        _log("cache directory is not trusted; skipping")
        return None, None
    return directory, os.path.join(directory, _MANIFEST_NAME)
pass


def _read_trusted_file(path, *, binary = False):
    """Directory trust does not stop in-place rewrites, so the file itself is checked too."""
    mode = "rb" if binary else "r"
    if os.name != "posix":
        try:
            with open(path, mode) as file:
                return file.read()
        except OSError:
            return None
    # O_NONBLOCK stops a stray FIFO or device blocking the open before the S_ISREG check.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        file_stat = os.fstat(fd)
        if (not stat.S_ISREG(file_stat.st_mode)
                or file_stat.st_uid != os.geteuid()
                or file_stat.st_mode & 0o022):
            return None
        with os.fdopen(fd, mode) as file:
            fd = -1
            return file.read()
    finally:
        if fd >= 0:
            os.close(fd)
pass


def _read_disk_bundle(directory, manifest_path):
    """The caller must establish directory trust first: the checksum does not authenticate a bundle."""
    try:
        manifest_text = _read_trusted_file(manifest_path)
        if manifest_text is None:
            return None, None
        manifest = json.loads(manifest_text)
        bundle_name = os.path.basename(str(manifest.get("bundle", _BUNDLE_NAME)))
        data = _read_trusted_file(os.path.join(directory, bundle_name), binary = True)
        if data is None:
            return None, None
        if manifest.get("sha256") != hashlib.sha256(data).hexdigest():
            return None, None
        return manifest, data
    except Exception:
        return None, None
pass


# These kinds merge by key, so this run wins; Inductor/AOTAutograd keep entries by content.
_SINGLE_ENTRY_KINDS = frozenset((
    "AutotuneCacheArtifact", "PGOCacheArtifact", "PrecompileCacheArtifact",
    "AUTOTUNE", "PGO",  # torch 2.7: one CacheArtifact class with a type enum
))
# Only re-timed autotune entries are interchangeable; a changed PGO or precompile entry counts as new.
_RETIMED_KINDS = frozenset(("AutotuneCacheArtifact", "AUTOTUNE"))


def _artifact_identity(artifact, key_only_kinds = _SINGLE_ENTRY_KINDS):
    kind = type(artifact).__name__
    artifact_type = getattr(artifact, "type", None)
    if kind == "CacheArtifact" and hasattr(artifact_type, "name"):
        kind = artifact_type.name
    key = getattr(artifact, "key", None)
    if key is None:
        return (kind, artifact)
    if kind in key_only_kinds:
        return (kind, key)
    content = getattr(artifact, "content", None)
    if isinstance(content, (bytes, bytearray, memoryview)):
        return (kind, key, hashlib.sha256(content).hexdigest())
    return (kind, key, artifact)
pass


def _merge_recorded_artifacts(data):
    """torch records only what a run hits or compiles, so without this merge a subset run drops the rest."""
    try:
        from torch.compiler._cache import CacheArtifactManager
        artifacts = CacheArtifactManager.deserialize(data)
        if not artifacts:
            return None
        disk_ids = set()
        seen_ids = {_artifact_identity(a) for a in list(CacheArtifactManager._seen_artifacts)}
        merged = 0
        for artifact_type, items in list(artifacts.items()):
            for artifact in list(items):
                identity = _artifact_identity(artifact)
                disk_ids.add(_artifact_identity(artifact, _RETIMED_KINDS))
                if identity in seen_ids:
                    continue
                seen_ids.add(identity)
                CacheArtifactManager._new_cache_artifacts[artifact_type].append(artifact)
                CacheArtifactManager._seen_artifacts.add(artifact)
                merged += 1
        if merged:
            _log(f"merged {merged} artifact(s) from the existing bundle")
        return disk_ids
    except Exception as error:
        _log(f"bundle merge skipped ({error})")
    return None
pass


@contextlib.contextmanager
def _compile_lock(timeout = 30.0):
    """Bounded: at exit a daemon thread may hold Dynamo's lock forever, and then the save runs unlocked."""
    try:
        from torch._dynamo.convert_frame import compile_lock
    except Exception:
        compile_lock = None
    locked = compile_lock is not None and compile_lock.acquire(timeout = timeout)
    try:
        yield
    finally:
        if locked:
            compile_lock.release()
pass


def _requeue_every_recorded_artifact():
    """Deserialize keeps only the last batch per kind, so a second save would drop earlier artifacts."""
    try:
        from torch.compiler._cache import CacheArtifactManager
        recorded = list(CacheArtifactManager._seen_artifacts)
        grouped = {}
        for artifact in recorded:
            grouped.setdefault(artifact.type(), []).append(artifact)
        CacheArtifactManager._serializer.clear()
        CacheArtifactManager._cache_info.clear()
        CacheArtifactManager._new_cache_artifacts.clear()
        for artifact_type, items in grouped.items():
            CacheArtifactManager._new_cache_artifacts[artifact_type] = items
    except Exception as error:
        _log(f"artifact requeue skipped ({error})")
pass


def _recorded_identities():
    try:
        from torch.compiler._cache import CacheArtifactManager
        return {
            _artifact_identity(a, _RETIMED_KINDS)
            for a in list(CacheArtifactManager._seen_artifacts)
        }
    except Exception:
        return None
pass


def _prepare_lock_file(path):
    """Refuse anything but a single-link regular file we own, so links cannot redirect the lock."""
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except OSError:
        return False
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_nlink != 1:
            return False
        if os.name == "posix" and (
            file_stat.st_uid != os.geteuid() or file_stat.st_mode & 0o022
        ):
            return False
        return True
    finally:
        os.close(fd)
pass


def _platform_lock(path):
    """Never SoftFileLock: a killed writer's lock file would block every later save."""
    import filelock
    lock_class = filelock.WindowsFileLock if os.name == "nt" else filelock.UnixFileLock
    for kwargs in ({"mode": 0o600, "fallback_to_soft": False}, {"mode": 0o600}, {}):
        try:
            return lock_class(path, timeout = _LOCK_TIMEOUT, **kwargs)
        except TypeError:
            continue
    return lock_class(path, timeout = _LOCK_TIMEOUT)
pass


def _locking_unsupported(error):
    if isinstance(error, (ImportError, NotImplementedError)):
        return True
    unsupported = {getattr(errno, name) for name in ("ENOSYS", "ENOLCK", "EOPNOTSUPP", "ENOTSUP") if hasattr(errno, name)}
    return isinstance(error, OSError) and error.errno in unsupported
pass


def _probe_os_lock(path):
    """Flock probe: filelock retries ENOLCK/EOPNOTSUPP (NFS) until timeout, stalling exit."""
    if os.name != "posix":
        return
    import fcntl
    fd = os.open(path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
            raise
    finally:
        os.close(fd)
pass


@contextlib.contextmanager
def _key_lock(directory, timeout = None):
    """Concurrent savers of one key would drop artifacts; yields True unlocked where locking is unsupported."""
    lock = None
    may_save = True
    try:
        if os.name not in ("posix", "nt"):
            raise NotImplementedError(os.name)
        path = os.path.join(directory, _LOCK_NAME)
        if _prepare_lock_file(path):
            _probe_os_lock(path)
            lock = _platform_lock(path)
            # The clean-up passes 0: it never waits for another process.
            lock.acquire() if timeout is None else lock.acquire(timeout = timeout)
            # If a clean-up just removed the folder, filelock makes it anew with the umask's mode, which no load trusts.
            with contextlib.suppress(OSError):
                if os.name == "posix" and os.lstat(directory).st_mode & 0o022:
                    os.chmod(directory, 0o700)
        else:
            _log("lock file is not a private regular file; skipping")
            may_save = False
    except Exception as error:
        lock = None
        may_save = _locking_unsupported(error)
        if may_save:
            _log(f"lock unsupported ({error!r}); continuing unlocked")
        else:
            _log(f"lock not acquired ({error!r}); skipping")
    try:
        yield may_save
    finally:
        if lock is not None:
            try:
                lock.release()
            except Exception:
                pass
pass


def megacache_load(model_type, compile_kwargs = None, torch_compile_options = None):
    """Call before @torch.compile runs; never raises, and a miss compiles locally."""
    if not megacache_is_enabled():
        return False
    if not _mega_cache_supported():
        _log("unavailable (needs torch >= 2.7); skipping")
        return False

    previous_key = _STATE["loaded_key"] if _STATE["armed"] else None
    _register_model_key(
        _model_key(model_type, compile_kwargs or {}, torch_compile_options or {})
    )
    key = _bundle_key()
    # Publish under the previous key first: a restart looks up that key before the next model registers.
    if previous_key is not None and previous_key != key and _recorded_identities():
        _save_key(previous_key, _STATE["loaded_model_keys"])
    _STATE["loaded_model_keys"] = list(_STATE["model_keys"])
    directory, manifest_path = _bundle_paths(key)
    if manifest_path is None:
        _log("no trusted cache root; skipping")
        return False

    _STATE["armed"] = True
    _STATE["loaded_key"] = key
    # A hit on an earlier cumulative key does not cover this one.
    _STATE["hit"] = False
    if not _STATE["atexit_registered"]:
        atexit.register(megacache_save)
        _STATE["atexit_registered"] = True

    # Missing dirs are never read; revalidate before opening the manifest (sticky /tmp race).
    if not _is_trusted_directory(directory, allow_missing = False):
        _log(f"no trusted bundle for key {key} (will compile locally and save on exit)")
        return False

    manifest, data = _read_disk_bundle(directory, manifest_path)
    if manifest is None and os.path.exists(manifest_path):
        # A concurrent save may have replaced the manifest between our two reads.
        manifest, data = _read_disk_bundle(directory, manifest_path)
    if manifest is None:
        _log(f"no bundle for key {key} (will compile locally and save on exit)")
        return False

    try:
        import torch
        info = torch.compiler.load_cache_artifacts(data)
        if info is None:
            _log("torch reported no loadable artifacts; ignoring")
            return False
        _STATE["hit"] = True
        # Marks the last use for _remove_unused_keys; a read-only cache keeps its old time.
        with contextlib.suppress(OSError):
            os.utime(manifest_path)
        _log(f"loaded bundle for key {key} ({len(data)} bytes)")
        return True
    except Exception as error:
        _log(f"load failed ({error}); continuing with local compile")
        return False
pass


def megacache_save():
    """Union with the on-disk bundle, skipped if unchanged; never raises."""
    if not (_STATE["armed"] and megacache_is_enabled() and _mega_cache_supported()):
        return False
    key = _STATE["loaded_key"]
    if key is None:
        return False
    saved = _save_key(key, _STATE["model_keys"])
    # Not in _save_key: megacache_load calls that just before it looks up another key, maybe an old one.
    if saved and _clean_up_is_enabled():
        _remove_unused_keys(key)
    return saved
pass


def _rank_may_save():
    # Every rank saves: Inductor keys include the device index, so ranks != 0 would recompile on restart.
    if os.environ.get("UNSLOTH_MEGA_CACHE_RANK0_ONLY", "0") == "1":
        return os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")) == "0"
    return True
pass


def _save_key(key, model_keys):
    if not _rank_may_save():
        return False
    try:
        import torch
        directory, manifest_path = _bundle_paths(key)
        if manifest_path is None:
            return False
        # Create the owned 0700 key dir before reading any prior bundle, which closes the save-path race.
        if not _ensure_private_directory(directory):
            _log("cache directory is not trusted; skipping save")
            return False
        with _key_lock(directory) as may_save:
            if not may_save:
                return False
            return _save_locked(torch, key, directory, manifest_path, model_keys)
    except Exception as error:
        _log(f"save failed ({error})")
        return False
pass


def _last_use(info):
    # A load hit moves mtime, or in an older unsloth_zoo only atime. A restored backup has an old mtime but a new ctime.
    return max(info.st_mtime, info.st_atime, info.st_ctime)
pass


def _unused_files(folder, unused_since):
    """The files in a key folder except its lock, or None if one is not ours or was used since."""
    names = [name for name in os.listdir(folder) if name != _LOCK_NAME]
    for name in names:
        if not _OWN_FILE.fullmatch(name):
            return None
        info = os.lstat(os.path.join(folder, name))
        if not stat.S_ISREG(info.st_mode) or _last_use(info) > unused_since:
            return None
    return names
pass


def _remove_key_folder(folder, unused_since):
    names = _unused_files(folder, unused_since)
    # Other programs write a manifest.json too, so only a bundle proves that the folder is ours.
    if not names or not any(name.startswith("megacache") for name in names):
        return False
    lock_path = os.path.join(folder, _LOCK_NAME)
    with _key_lock(folder, timeout = 0) as may_remove:
        # Again under the lock: it may have been loaded or saved meanwhile.
        names = _unused_files(folder, unused_since) if may_remove else None
        if names is None:
            return False
        # The manifest first, and stop at the first error, so that none is left naming a removed bundle.
        for name in sorted(names, key = lambda name: name != _MANIFEST_NAME):
            os.unlink(os.path.join(folder, name))
        if os.name != "nt":
            os.unlink(lock_path)
    if os.name == "nt":  # which cannot unlink the lock file while it is held
        with contextlib.suppress(OSError):
            os.unlink(lock_path)
    os.rmdir(folder)
    return True
pass


def _remove_unused_keys(current):
    """Best-effort: a removed folder only ever costs its next user one local compile."""
    try:
        directory, manifest_path = _bundle_paths(current)
        root = os.path.dirname(directory)
        # Counted from the time the save just stamped: a file server's clock may differ from ours.
        unused_since = os.lstat(manifest_path).st_mtime - _UNUSED_SECONDS
        for name in os.listdir(root):
            if name == current or not _KEY_FOLDER.fullmatch(name):
                continue
            folder = os.path.join(root, name)
            with contextlib.suppress(OSError):
                if _is_trusted_directory(folder, allow_missing = False) and _remove_key_folder(folder, unused_since):
                    _log(f"removed bundle folder {name}, unused for a month")
    except Exception as error:
        _log(f"clean-up skipped ({error})")
pass


def _save_locked(torch, key, directory, manifest_path, model_keys):
    """The caller must hold the per-key lock."""
    _, existing = _read_disk_bundle(directory, manifest_path)
    with _compile_lock():
        disk_ids = _merge_recorded_artifacts(existing) if existing is not None else None
        _requeue_every_recorded_artifact()
        # Always serialize: it also records deferred Dynamo precompile entries.
        result = torch.compiler.save_cache_artifacts()
    if not result or not result[0]:
        _log("nothing to save (no compile artifacts recorded)")
        return False
    data = result[0]
    new_sha = hashlib.sha256(data).hexdigest()
    # Bytes alone miss no-op rewrites (recording order, re-timed autotune), so identities are compared too.
    if existing is not None and hashlib.sha256(existing).hexdigest() == new_sha:
        _log("bundle unchanged; skipping save")
        return False
    if disk_ids is not None:
        recorded = _recorded_identities()
        if recorded is not None and recorded <= disk_ids:
            _log("bundle already holds every recorded artifact; skipping save")
            return False
    # Content-addressed bundle plus atomic manifest replace stay consistent even for an unlocked writer.
    bundle_name = f"megacache-{new_sha[:16]}.bin"
    bundle_path = os.path.join(directory, bundle_name)
    # A leftover with this name may be group-writable, which every load would reject, so rewrite it.
    if _read_trusted_file(bundle_path, binary = True) is None:
        temporary_path = f"{bundle_path}.tmp.{os.getpid()}"
        with open(temporary_path, "wb") as file:
            file.write(data)
        # Owner-only so a same-group user cannot rewrite the bytes later.
        if os.name == "posix":
            os.chmod(temporary_path, 0o600)
        os.replace(temporary_path, bundle_path)
    manifest = {
        "format": _FORMAT_VERSION,
        "key": key,
        "created": time.time(),
        "bytes": len(data),
        "sha256": new_sha,
        "bundle": bundle_name,
        "env": _environment_fingerprint(),
        "models": model_keys,
    }
    temporary_manifest = f"{manifest_path}.tmp.{os.getpid()}"
    with open(temporary_manifest, "w") as file:
        json.dump(manifest, file, indent = 2, sort_keys = True, default = str)
    if os.name == "posix":
        os.chmod(temporary_manifest, 0o600)
    os.replace(temporary_manifest, manifest_path)
    _log(f"saved bundle for key {key} ({len(data)} bytes)")
    # Best-effort: Windows will not unlink bundles that readers hold open.
    try:
        names = os.listdir(directory)
    except Exception:
        names = ()
    for name in names:
        is_stale_bundle = (
            name == _BUNDLE_NAME
            or (name.startswith("megacache-") and name.endswith(".bin"))
            or ".bin.tmp." in name
        )
        if is_stale_bundle and name != bundle_name:
            try:
                os.unlink(os.path.join(directory, name))
            except Exception:
                pass
    return True
pass


def megacache_status():
    return {
        "enabled": megacache_is_enabled(),
        "supported": _mega_cache_supported(),
        "armed": _STATE["armed"],
        "hit": _STATE["hit"],
        "key": _STATE["loaded_key"],
        "root": _cache_root(),
    }
