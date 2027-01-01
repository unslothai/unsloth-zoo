# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Stdlib only: torch may be absent on the MLX path."""

import contextlib
import hashlib
import os
import platform
import re
import shutil
import stat
import tempfile
import time

__all__ = ["precreate_private_temp", "current_umask", "keep_mode", "copy_keep_mode", "copytree_keep_mode",
           "new_weights_staging", "clear_weights_staging", "weights_staging"]

# Studio removes folders with this prefix when it stops an export, and after a crash at its next start.
_STAGING = ".unsloth-merged-"
_STAGING_OWNER = re.compile(re.escape(_STAGING) + r"h([0-9a-f]{8})-([0-9]+)-")
_LEFT_BY_EARLIER_RELEASES = re.compile(r"\.model[^/]*\.safetensors(\.index\.json)?\.unsloth-tmp")
_OTHER_HOST_SECONDS = 24 * 3600


def precreate_private_temp(temporary, final):
    """Temp at 0600 on re-export; the caller restores the old file's mode before os.replace."""
    if os.name == "nt" or not os.path.isfile(str(final)):
        return
    temporary = str(temporary)
    try:
        os.unlink(temporary)  # a leftover temp may be wider, or already open elsewhere
    except FileNotFoundError:
        pass
    except OSError:
        return
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except OSError:
        return
    os.close(fd)


def _host():
    return hashlib.sha256(platform.node().encode("utf-8", "replace")).hexdigest()[:8]


def _pid_alive(pid):
    try:
        import psutil
        return psutil.pid_exists(pid)
    except ImportError:
        if os.name == "nt":  # os.kill(pid, 0) would end the process there
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (OSError, OverflowError):
        pass
    return True


def new_weights_staging(folder):
    """A private folder inside `folder` for weights that are not complete yet. The name says which process owns it."""
    clear_weights_staging(folder)
    return tempfile.mkdtemp(prefix = f"{_STAGING}h{_host()}-{os.getpid()}-", dir = folder)


def clear_weights_staging(folder):
    """Removes the staging folders that killed processes left in `folder`, and nothing else. A process of another
    computer cannot be asked, so its folder goes when it is a day old; so do the files of earlier releases."""
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        owner = _STAGING_OWNER.match(name)
        path = os.path.join(folder, name)
        if _LEFT_BY_EARLIER_RELEASES.fullmatch(name):
            with contextlib.suppress(OSError):
                if time.time() - os.lstat(path).st_mtime > _OTHER_HOST_SECONDS:
                    os.unlink(path)
            continue
        if owner is None or os.path.islink(path) or not os.path.isdir(path):
            continue
        if owner[1] == _host():
            abandoned = not _pid_alive(int(owner[2]))
        else:
            try:
                newest = max(os.lstat(p).st_mtime for p in (path, *(e.path for e in os.scandir(path))))
            except OSError:
                continue
            abandoned = time.time() - newest > _OTHER_HOST_SECONDS
        if abandoned:
            shutil.rmtree(path, ignore_errors = True)


@contextlib.contextmanager
def weights_staging(folder):
    staging = new_weights_staging(folder)
    try:
        yield staging
    finally:
        shutil.rmtree(staging, ignore_errors = True)


def current_umask():
    try:
        with open("/proc/self/status", encoding = "ascii") as f:
            for line in f:
                if line.startswith("Umask:"):
                    return int(line.split()[1], 8)
    except (OSError, ValueError):
        pass
    old = os.umask(0o077)
    os.umask(old)
    return old


def keep_mode(temporary, final, source_mode = None, like = (), add = 0):
    """Re-exports never widen the mode; on Windows only add applies, as a read-only copy would block replace."""
    if os.name == "nt":
        if add:
            try:
                os.chmod(temporary, stat.S_IMODE(os.stat(temporary).st_mode) | add)
            except OSError:
                pass
        return
    mode = None
    for path in (final, *like):
        try:
            mode = stat.S_IMODE(os.stat(path).st_mode)
            break
        except (OSError, TypeError, ValueError):
            continue
    if mode is None:
        if source_mode is None and not add:
            return
        try:
            mode = stat.S_IMODE(os.stat(temporary).st_mode) if source_mode is None else source_mode & ~current_umask()
        except OSError:
            return
    try:
        os.chmod(temporary, mode | add)
    except OSError:
        pass


def copy_keep_mode(src, dst, *, follow_symlinks = True):
    """Keeps an existing dst's mode, else narrows the source mode by the umask."""
    try:
        existing = stat.S_IMODE(os.stat(dst).st_mode)
    except OSError:
        existing = None
    # Starts at 0600 so a restricted source is never readable at the umask default while written.
    created = False
    if existing is None and os.name != "nt" and (follow_symlinks or not os.path.islink(src)):
        try:
            fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
            created = True
            try:
                os.fchmod(fd, 0o600)  # owner-writable even under a umask like 0222, so copyfile can reopen it
            finally:
                os.close(fd)
        except OSError:
            pass
    try:
        result = shutil.copyfile(src, dst, follow_symlinks = follow_symlinks)
    except BaseException:
        if created:
            try: os.unlink(dst)
            except OSError: pass
        raise
    try:
        info = os.stat(src)
        os.utime(result, ns = (info.st_atime_ns, info.st_mtime_ns))
        if os.name != "nt":
            os.chmod(result, existing if existing is not None else stat.S_IMODE(info.st_mode) & ~current_umask())
    except OSError:
        pass
    return result


def copytree_keep_mode(src, dst):
    existing = {}
    if os.name != "nt":
        for root, dirs, _ in os.walk(dst):
            for path in (root, *(os.path.join(root, d) for d in dirs)):
                try:
                    existing[os.path.abspath(path)] = stat.S_IMODE(os.lstat(path).st_mode)
                except OSError:
                    pass
    try:
        return shutil.copytree(src, dst, dirs_exist_ok = True, copy_function = copy_keep_mode)
    finally:
        # Also on failure: copytree has already widened the folders.
        for path, mode in existing.items():
            try:
                if not os.path.islink(path):
                    os.chmod(path, mode)
            except OSError:
                pass
