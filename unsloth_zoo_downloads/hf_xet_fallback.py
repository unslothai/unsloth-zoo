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

"""Xet-primary HF downloads with a Xet retry, then an automatic HTTP fallback, on a stall or a fault.

Xet (``hf_xet``) is fast but can hang with no progress, no exception, and an un-killable native thread.
``HF_HUB_DISABLE_XET`` is read at import time, so the fallback runs in a fresh ``spawn`` child (not a
thread) that sets the env before importing ``huggingface_hub``. Cached files short-circuit with no
child; deterministic errors (401/403/404/disk-full) and cancellation propagate without a fallback.

The transport also changes on a transient fault, a crash and an incomplete snapshot, not only on a
stall, and on Xet an UNRECOGNIZED error counts as transient: hf_xet reports a CAS fault as a bare
``RuntimeError`` whose Rust error chain this package does not own, and treating that as deterministic
skipped the HTTP rung entirely. HTTP is the last rung and gets ``UNSLOTH_HTTP_ATTEMPTS`` children
(default 2, ``UNSLOTH_HTTP_RETRY_BACKOFF`` seconds apart) of its own, because the Xet bridge CDN serves
Xet-backed blobs over plain HTTP too and one degraded CDN therefore fails both rungs. Exhausting them
raises ``DownloadTransportError``, a ``DownloadStallError``, so a caller's guard around the
supervised download cannot be bypassed by a retryable CDN error and fall through to the unguarded
in-process load.

A DATA-phase stall spends one more Xet child (``UNSLOTH_XET_ATTEMPTS``, default 2) before the
transport changes, since that hang is usually a wedged CAS stream that clears on a fresh process.
The retry RE-RUNS the transfer rather than resuming it: ``xet_get`` never passes the ``resume_size``
the HTTP branch uses, so the file is rebuilt from offset zero. It keeps everything already finalized
into a blob (for a snapshot, every completed shard), so the cost is replaying the in-flight file.
``snapshot_download_with_xet_fallback`` warms a whole repo in a killable child before Unsloth's
in-process load; ``hf_hub_download_with_xet_fallback`` does a single file. Unsloth cache / secret /
process helpers are used best-effort (imported only if present) or injected. The child imports only
this package; it sets ``UNSLOTH_ZOO_DISABLE_GPU_INIT=1`` for itself so any ``unsloth_zoo`` import there
takes the lightweight path (no torch / transformers).
"""

from __future__ import annotations

import builtins
import errno
import functools
import importlib.util
import inspect
import math
import multiprocessing as mp
import logging
import os
import stat
import queue
import random
import re
import signal
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable, Optional

from unsloth_zoo_downloads.hf_cache_state import (
    INCOMPLETE_SUFFIX,
    _ROOT_MODEL_SHARD_INDEX_RE,
    _ROOT_MODEL_VARIANT_WEIGHT_RE,
    _as_pattern_list,
    _component_index_weight_probe,
    _diffusers_component_shards_incomplete,
    _diffusers_declared_component_specs,
    _filter_paths,
    _has_glob,
    _has_incomplete_canonical_root_shards,
    _has_incomplete_variant_root_shards,
    _index_variant_token,
    _index_weight_probe,
    _is_canonical_component_shard_index,
    _is_canonical_weight_shard_index,
    _is_loadable_weight_file,
    _read_format_kept,
    _selected_shard_index_incomplete,
    _sentence_transformers_subfolder_incomplete,
    _iter_snapshot_dirs,
    _weight_shard_index_complete,
    blob_bytes_present,
    repo_cache_dir_name,
    has_active_incomplete_blobs,
    hf_cache_root,
    iter_active_repo_cache_dirs,
    request_can_include_weights,
    requested_named_files_present,
    snapshot_dir_is_complete,
    snapshot_has_requested_broken_symlinks,
)

logger = logging.getLogger(__name__)

# Explicit list keeps stdlib imports out of Unsloth's `import *` re-export shim.
__all__ = [
    "DownloadStallError",
    "DownloadTransportError",
    "hf_hub_download_with_xet_fallback",
    "snapshot_download_with_xet_fallback",
    "start_watchdog",
    "get_hf_download_state",
    "is_hf_xet_available",
    "xet_force_disabled",
    "child_should_disable_xet",
    "is_data_phase_stall",
    "xet_attempts",
    "http_attempts",
    "DEFAULT_STALL_TIMEOUT",
    "DEFAULT_CONNECT_TIMEOUT",
    "DEFAULT_HTTP_STALL_TIMEOUT",
    "DEFAULT_XET_ATTEMPTS",
    "DEFAULT_HTTP_ATTEMPTS",
    "DEFAULT_HTTP_RETRY_BACKOFF",
]

_CTX = mp.get_context("spawn")

# Stall thresholds by phase: once a partial exists, 30s of frozen bytes means a hung Xet transfer since Xet writes
# continuously; before any partial, DNS, TLS and metadata get a longer connect window; HTTP keeps the patient threshold
# as the last resort.
DEFAULT_STALL_TIMEOUT = 30.0
DEFAULT_CONNECT_TIMEOUT = 90.0
DEFAULT_HTTP_STALL_TIMEOUT = 180.0
# Minimum partial age before clearing it while one of our own processes is uninspectable (non-dumpable); far above any
# live Xet writer's no-growth window, and crash leftovers are older.
_OPAQUE_WRITER_GRACE = 1800.0
# Watchdog measure interval; detection latency is up to one interval beyond the timeout, so it must stay well under DEFAULT_STALL_TIMEOUT.
DEFAULT_POLL_INTERVAL = 5.0

# Xet attempts before HTTP; only DATA-phase stalls retry; 1 restores straight-to-HTTP.
DEFAULT_XET_ATTEMPTS = 2
# Past this the ladder just burns time before the transport that would have worked.
_MAX_XET_ATTEMPTS = 8

# HTTP attempts before giving up; the Xet bridge CDN serves Xet-backed blobs over plain HTTP too, so a degraded CDN
# fails both rungs and one child would turn a blip into a hard failure; 1 restores single-attempt.
DEFAULT_HTTP_ATTEMPTS = 2
_MAX_HTTP_ATTEMPTS = 8
# Wait between HTTP children so a shedding CDN is not hit again at once; 0 is valid and means retry immediately; UNSLOTH_HTTP_RETRY_BACKOFF overrides.
DEFAULT_HTTP_RETRY_BACKOFF = 5.0
# Caps the HTTP retry wait: longer waits hold the caller hostage, and past PY_TIMEOUT_MAX time.sleep and Event.wait
# raise OverflowError, which escapes the DownloadStallError guard into the unguarded load.
_MAX_HTTP_RETRY_BACKOFF = 300.0
# hub's short-download error: a bare EnvironmentError, so nothing in its TYPE says "network".
_HUB_CONSISTENCY_ERROR_RE = re.compile(
    r"consistency check failed: file should be of size", re.IGNORECASE
)

# getattr for errnos (platform-specific names): a bare errno.EDQUOT would raise AttributeError.
_DISK_FULL_ERRNOS = frozenset(
    code for code in (getattr(errno, name, None) for name in ("ENOSPC", "EDQUOT"))
    if code is not None
)
# hf_xet gives no errno, only text: on Windows "os error N" is a Win32 code (112, 39); macOS says "Disc quota".
_DISK_FULL_OS_ERRORS = frozenset((39, 112)) if sys.platform == "win32" else _DISK_FULL_ERRNOS
_DISK_FULL_TEXT_RE = re.compile(
    r"no space left on device|dis[ck] quota exceeded|not enough space on the disk|\(os error (?:"
    + "|".join(str(code) for code in sorted(_DISK_FULL_OS_ERRORS))
    + r")\)",
    re.IGNORECASE,
)

# Above allocator noise, below a thin link's per-poll volume; a hung child can't drift past it.
_RSS_PROGRESS_EPSILON = 4 * 1024 * 1024
# Growth in the slow-link band is a link still receiving; move the window, not the epsilon.
_RSS_SLOW_LINK_EPSILON = 256 * 1024

# Absolute cap on peer liveness resetting the connect clock: the hub lock is per blob so one blob's wait is bounded, but
# unrelated same-repo downloads would otherwise suppress the clock forever and hide a hung child.
PEER_SUPPRESSION_CEILING = 3600.0
# How often a "still downloading" status is pushed to the UI (independent of the measure rate).
DEFAULT_HEARTBEAT_INTERVAL = 30.0
DEFAULT_GRACE_PERIOD = 10.0
_POLL_INTERVAL = 0.5
# Pauses before the same question goes to a silent Hub again; all of them end before DEFAULT_CONNECT_TIMEOUT.
_ASK_AGAIN_PAUSES = (10.0, 20.0, 30.0)


def _env_seconds(name: str, default: float) -> float:
    """Positive finite env float; nan and inf are rejected (they pass <= 0 but break deadlines)."""
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning("Ignoring non-numeric %s=%r", name, raw)
        return default
    if not math.isfinite(value) or value <= 0:
        logger.warning("Ignoring non-positive or non-finite %s=%r", name, raw)
        return default
    return value


def xet_attempts() -> int:
    """Xet attempts from UNSLOTH_XET_ATTEMPTS; junk or non-positive uses the default and the value is clamped so a typo
    cannot strand a user on a dead transport; 0 does not disable Xet (see UNSLOTH_DISABLE_XET)."""
    raw = os.environ.get("UNSLOTH_XET_ATTEMPTS")
    if not raw:
        return DEFAULT_XET_ATTEMPTS
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        logger.warning("Ignoring non-integer UNSLOTH_XET_ATTEMPTS=%r", raw)
        return DEFAULT_XET_ATTEMPTS
    if value <= 0:
        logger.warning("Ignoring non-positive UNSLOTH_XET_ATTEMPTS=%r", raw)
        return DEFAULT_XET_ATTEMPTS
    return min(value, _MAX_XET_ATTEMPTS)


def http_attempts() -> int:
    """HTTP attempts from UNSLOTH_HTTP_ATTEMPTS; retry only transient failures and a Hub that never answered."""
    raw = os.environ.get("UNSLOTH_HTTP_ATTEMPTS")
    if not raw:
        return DEFAULT_HTTP_ATTEMPTS
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        logger.warning("Ignoring non-integer UNSLOTH_HTTP_ATTEMPTS=%r", raw)
        return DEFAULT_HTTP_ATTEMPTS
    if value <= 0:
        logger.warning("Ignoring non-positive UNSLOTH_HTTP_ATTEMPTS=%r", raw)
        return DEFAULT_HTTP_ATTEMPTS
    return min(value, _MAX_HTTP_ATTEMPTS)


def _http_retry_backoff() -> float:
    """Seconds between HTTP children from UNSLOTH_HTTP_RETRY_BACKOFF, clamped to _MAX_HTTP_RETRY_BACKOFF; 0 means retry
    at once, not junk; negative or unparseable falls back; nan and inf are rejected by name, since an error escaping
    time.sleep would be swallowed by the caller."""
    raw = os.environ.get("UNSLOTH_HTTP_RETRY_BACKOFF")
    if not raw:
        return DEFAULT_HTTP_RETRY_BACKOFF
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        logger.warning("Ignoring non-numeric UNSLOTH_HTTP_RETRY_BACKOFF=%r", raw)
        return DEFAULT_HTTP_RETRY_BACKOFF
    if not math.isfinite(value) or value < 0:
        logger.warning("Ignoring negative or non-finite UNSLOTH_HTTP_RETRY_BACKOFF=%r", raw)
        return DEFAULT_HTTP_RETRY_BACKOFF
    return min(value, _MAX_HTTP_RETRY_BACKOFF)


def is_data_phase_stall(message: str) -> bool:
    """True if a watchdog verdict fired after bytes flowed; the pre-first-byte 'did not start' wording is excluded, so a
    reworded verdict fails cheaply (no retry); the health tracker shares this rule."""
    return "did not start" not in (message or "")


def _is_silent_hub_stall(message: str) -> bool:
    """True if a watchdog verdict fired while no file was in transfer: before the first byte or between two files."""
    return "did not start" in message or "did not resume" in message


# Serializes the parent env and __main__.__file__ mutation around a child spawn so concurrent downloads cannot see each other's transport env.
_SPAWN_ENV_LOCK = threading.Lock()

# Sentinel: "__main__.__file__ untouched for this spawn" (distinct from a saved None).
_UNSET = object()

# HF boolean env convention, case-insensitive.
_TRUTHY = {"1", "true", "yes", "on"}


def _is_true(value: Optional[str]) -> bool:
    return value is not None and str(value).strip().lower() in _TRUTHY


def _safe_status(callback: Optional[Callable[[str], None]], message: str) -> None:
    """Calls the status callback, swallowing its exceptions so a disconnected client cannot kill the watchdog thread and stop stall detection."""
    if callback is None:
        return
    try:
        callback(message)
    except Exception as e:
        logger.debug("watchdog status callback raised (ignored): %s", e)


def _xet_health_or_none():
    """probe=False reads only cheap local signals; any failure returns None, so Xet-first runs."""
    try:
        from unsloth_zoo_downloads.hf_xet_health import xet_health

        return xet_health(probe = False)
    except Exception as e:
        logger.debug("Xet health check unavailable: %s", e)
        return None


def _xet_log_dir() -> Optional[str]:
    """Where hf_xet writes logs: HF_XET_LOG_DEST if it is a directory, else the logs/ subdir of the active Xet cache (hf_xet's default)."""
    dest = os.environ.get("HF_XET_LOG_DEST")
    if dest:
        # An empty value means "log to console"; a file path is not a directory we can scan.
        return dest if os.path.isdir(dest) else None
    try:
        from unsloth_zoo_downloads.hf_cache import _active_caches

        _, _, xet_cache = _active_caches()
        return str(xet_cache / "logs") if xet_cache is not None else None
    except Exception:
        return None


def _xet_failure_reason(summary: str) -> str:
    """Attach hf_xet's own ERROR/WARN lines to *summary* so the recorded verdict says WHY."""
    try:
        from unsloth_zoo_downloads.hf_xet_tuning import scan_xet_log

        # Scrubbed: presigned URLs carry X-Amz-Signature; reason persisted and shown for 24h.
        messages = [
            _default_scrub_secrets(m)
            for m in scan_xet_log(_xet_log_dir(), max_messages = 2)
        ]
    except Exception:
        messages = []
    return f"{summary}: {' | '.join(messages)}" if messages else summary


def _record_xet_outcome(ok: bool, reason: str = "") -> None:
    """Report a finished Xet attempt to the health tracker; never raises."""
    try:
        from unsloth_zoo_downloads.hf_xet_health import record_xet_outcome

        record_xet_outcome(ok, reason)
    except Exception as e:
        logger.debug("Could not record Xet outcome: %s", e)


class DownloadStallError(RuntimeError):
    """Raised when no download progress is observed for too long. Unsloth re-imports this canonical type."""


class DownloadTransportError(DownloadStallError):
    """Every transport failed with a transient error (CDN 5xx, CAS fault, child crash), not a hang; subclasses
    DownloadStallError so a caller's guard cannot let it fall through to the unwatched load; still a RuntimeError."""


def is_hf_xet_available() -> bool:
    """True iff the ``hf_xet`` extra is importable (Hub uses it automatically)."""
    try:
        return importlib.util.find_spec("hf_xet") is not None
    except Exception:
        return False


def xet_force_disabled() -> bool:
    """True when UNSLOTH_DISABLE_XET, UNSLOTH_STABLE_DOWNLOADS or HF_HUB_DISABLE_XET forces HTTP up front."""
    return (
        _is_true(os.environ.get("UNSLOTH_DISABLE_XET"))
        or _is_true(os.environ.get("UNSLOTH_STABLE_DOWNLOADS"))
        or _is_true(os.environ.get("HF_HUB_DISABLE_XET"))
    )


def child_should_disable_xet(config: dict) -> bool:
    """Single source of truth for the per-worker Xet env flip."""
    return bool(config.get("disable_xet"))


def _default_scrub_secrets(text: str, hf_token: Optional[str] = None) -> str:
    """Best-effort redaction of a token / bearer credential from an error string."""
    if not text:
        return text
    out = text
    # token=True ("use cached token") is common; only a real string token can be substring-redacted.
    if isinstance(hf_token, str) and hf_token:
        out = out.replace(hf_token, "***")
    out = re.sub(r"hf_[A-Za-z0-9]{8,}", "***", out)
    out = re.sub(r"([Bb]earer\s+)[A-Za-z0-9._\-]+", r"\1***", out)
    # Redact the query of presigned S3/CAS blob URLs (temporary creds in the query string); keep unsigned URLs such as ?download=true.
    def _redact_signed_query(match: "re.Match") -> str:
        base, query = match.group(1), match.group(2)
        if re.search(
            r"(X-Amz-|[Ss]ignature|(?:^|&)(?:sig|token|key|Expires|Policy|Key-Pair-Id)=)",
            query,
        ):
            return f"{base}?***"
        return match.group(0)

    # Query stops at whitespace or a structural delimiter, so a URL in JSON or a dict repr keeps its
    # closing brace; signed values are percent-encoded so presigned URLs stay fully redacted.
    out = re.sub(
        # urllib3 names only the path: "Max retries exceeded with url: /repo/blob?X-Amz-Signature=..."
        r"(https?://[^\s?]+|(?<![^\s\"'(=])/[^\s?\"']*)\?([^\s\"'()<>{}|[\]]*)", _redact_signed_query, out
    )
    return out


def _partial_partners_of(target: Path) -> "Optional[list]":
    """Matches <etag>.incomplete and {stem}.<hex8>.incomplete; an exact-name check misses live siblings."""
    partners = []
    exact = target.with_name(target.name + INCOMPLETE_SUFFIX)
    try:
        if stat.S_ISREG(os.stat(exact).st_mode):
            partners.append(exact)
    except (FileNotFoundError, NotADirectoryError):
        pass
    except OSError:
        # An OSError here means unknown, not absence: reading a permission or FUSE flap as no partner would drop a
        # sibling's in-progress blob; unknown must propagate, as an older revision's link is not recreated.
        return None
    # Uses os.scandir, not Path.glob: glob hides a read error as an empty list, reading as no partner and unlinking a
    # link while a sibling writes; a blobs dir with execute but no read fails only in the listing.
    prefix = target.name + "."
    try:
        with os.scandir(target.parent) as entries:
            for entry in entries:
                if not (entry.name.startswith(prefix)
                        and entry.name.endswith(INCOMPLETE_SUFFIX)):
                    continue
                try:
                    if entry.is_file():
                        partners.append(Path(entry.path))
                except OSError:
                    return None
    except (FileNotFoundError, NotADirectoryError):
        return partners
    except OSError:
        return None
    return partners


def _broken_link_has_active_partner(link: Path, *, active_grace: float) -> bool:
    """Spares a dangling snapshot link only while its target has a FRESH .incomplete partner, not judged by link mtime:
    a killed child's partner goes static and is purged, a live sibling's grows; no partner clears the link."""
    try:
        target = Path(os.readlink(link))
        if not target.is_absolute():
            target = link.parent / target
        # Considers both partial spellings and takes the freshest: current hub siblings write <etag>.<nonce>.incomplete, which the exact name alone never sees.
        partners = _partial_partners_of(target)
        if partners is None:
            # Could not look. "No partner is writing this" is the answer that clears the link.
            return True
        for partner in partners:
            try:
                if time.time() - partner.stat().st_mtime < active_grace:
                    return True
            except OSError:
                continue
    except OSError:
        return False
    return False


def _link_incomplete_partner_name(link: Path) -> Optional[str]:
    """The ``<hash>.incomplete`` basename for a dangling symlink's target blob, or None."""
    try:
        target = Path(os.readlink(link))
        return target.name + INCOMPLETE_SUFFIX
    except OSError:
        return None


def _partial_name_is_process_unique(name: str) -> bool:
    """True for the process-unique {stem}.<nonce>.incomplete spelling, which no sibling can recreate; the deterministic
    <etag>.incomplete can be reopened after a purge. Blob names are hex, so an inner dot is the nonce."""
    if not name.endswith(INCOMPLETE_SUFFIX):
        return False
    return "." in name[: -len(INCOMPLETE_SUFFIX)]


def _link_partner_still_on_disk(link: Path, removed_partials: set) -> bool:
    """True if the link's target partial still exists and this call did not remove it; not a freshness test, since an opened-but-unwritten partial has a stale mtime."""
    try:
        target = Path(os.readlink(link))
        if not target.is_absolute():
            target = link.parent / target
    except OSError:
        return True                      # cannot tell, so do not remove the record
    partners = _partial_partners_of(target)
    if partners is None:
        return True
    return any(partner.name not in removed_partials for partner in partners)


def _link_partner_is_owned(link: Path, owned_incomplete_blobs: set) -> bool:
    """Whether a dangling link targets one of our partials, matched by blob name (both spellings occur)."""
    try:
        target_name = Path(os.readlink(link)).name
    except OSError:
        return False
    prefix = target_name + "."
    return any(
        name == target_name + INCOMPLETE_SUFFIX
        or (name.startswith(prefix) and name.endswith(INCOMPLETE_SUFFIX))
        for name in owned_incomplete_blobs
    )


def _clear_partials(
    repo_type: str,
    repo_id: str,
    *,
    cache_dir: Optional[str] = None,
    active_grace: float = DEFAULT_STALL_TIMEOUT,
    owned_incomplete_blobs: Optional[set] = None,
    ownership_is_an_earlier_scan: bool = False,
    owned_names_may_be_reopened: bool = False,
) -> None:
    """Purges owned partials and broken links; an earlier-scan partial must be stale, and live
    writers are spared (issue 9094)."""
    # Walks the process table once per call rather than per blob, since process_iter scans the whole host; taken at deletion time, not at the eligibility scan.
    rescanned_writers = None
    if ownership_is_an_earlier_scan or owned_names_may_be_reopened:
        _reset_live_writer_walk_record()
        rescanned_writers = _partial_paths_with_a_live_writer()
    if ownership_is_an_earlier_scan:
        # A walk that missed processes proves nothing, so the rescan is dropped.
        if rescanned_writers is not None and not _process_walk_sees_every_writer(cache_dir):
            rescanned_writers = None
        if rescanned_writers is not None and not _live_writer_walk_was_complete():
            if not _cache_is_private_to_this_user(
                cache_dir, repo_type = repo_type, repo_id = repo_id,
            ):
                rescanned_writers = None
            elif _live_writer_walk_missed_our_own_uid():
                # Mirrors the eligibility scan: an unreadable process of our own is not excused by privacy (declining
                # would spare every blob on a systemd login), so the age bar is raised the same way.
                active_grace = max(active_grace * 10.0, _OPAQUE_WRITER_GRACE)
    # Unreadable writers are harmless on a private cache (issue 9094); own-UID still declines.
    reopened_scan_is_evidence = True
    if owned_names_may_be_reopened:
        reopened_scan_is_evidence = (
            _cache_is_private_to_this_user(
                cache_dir, repo_type = repo_type, repo_id = repo_id,
            )
            # Privacy is about UIDs, but a sibling container shares the UID in its own PID namespace, so where the walk
            # cannot see every writer, unlinking the deterministic name could truncate a live download.
            and _process_walk_sees_every_writer(cache_dir)
            # Privacy does not excuse our own unreadable processes, but only the deterministic <etag>.incomplete can be
            # reopened, so on current hub the guard is skipped per blob.
            and not _live_writer_walk_missed_our_own_uid()
        ) or (
            rescanned_writers is not None
            and _process_walk_sees_every_writer(cache_dir)
            and _live_writer_walk_was_complete()
        )
    # Records what this call unlinked, so the snapshot sweep below can tell a link whose blob is gone from one whose partial a guard kept.
    removed_partials: set = set()
    try:
        for entry in iter_active_repo_cache_dirs(repo_type, repo_id, cache_dir = cache_dir):
            blobs_dir = entry / "blobs"
            if blobs_dir.is_dir():
                for blob in blobs_dir.iterdir():
                    if blob.is_file() and blob.name.endswith(INCOMPLETE_SUFFIX):
                        # Scope to our own partials when known: never delete a sibling's blob.
                        if owned_incomplete_blobs is not None and blob.name not in owned_incomplete_blobs:
                            continue
                        try:
                            # Known ownership: mtime grace would spare a dead child's partial.
                            owned = (
                                owned_incomplete_blobs is not None
                                and blob.name in owned_incomplete_blobs
                                and not ownership_is_an_earlier_scan
                            )
                            if not owned and time.time() - blob.stat().st_mtime < active_grace:
                                continue
                            if ownership_is_an_earlier_scan and (
                                rescanned_writers is None
                                or _normalized_partial_key(blob) in rescanned_writers
                            ):
                                # Unreadable or newly-appeared writer: the partial is not idle.
                                continue
                            if (
                                owned
                                and owned_names_may_be_reopened
                                and not _partial_name_is_process_unique(blob.name)
                                and (
                                    not reopened_scan_is_evidence
                                    or (
                                        rescanned_writers is not None
                                        and _normalized_partial_key(blob) in rescanned_writers
                                    )
                                    or (
                                        sys.platform == "win32"
                                        and rescanned_writers is None
                                        and (_windows_pids_using(str(blob)) or set()) - {os.getpid()}
                                    )
                                )
                            ):
                                # Our child is dead, so a current writer is a sibling that recreated the deterministic
                                # partial after the purge; an unanswered walk does not prove there is none.
                                continue
                            blob.unlink()
                            removed_partials.add(blob.name)
                        except OSError:
                            continue  # a locked / denied blob must not abort the rest
            # Broken links are incomplete state; sweep all snapshots or an old one re-trips.
            snapshots_dir = entry / "snapshots"
            try:
                snapshot_dirs = [s for s in snapshots_dir.iterdir() if s.is_dir()]
            except OSError:
                snapshot_dirs = []
            for snapshot in snapshot_dirs:
                try:
                    for link in snapshot.rglob("*"):
                        if link.is_symlink() and not link.exists():
                            # Scope to our own partials when known; a link to a sibling's blob is theirs.
                            if owned_incomplete_blobs is not None and not (
                                _link_partner_is_owned(link, owned_incomplete_blobs)
                            ):
                                continue
                            # Spare a sibling's active link (target still has a fresh .incomplete).
                            if _broken_link_has_active_partner(link, active_grace = active_grace):
                                continue
                            # Spare links whose partial was kept: a reappearing writer may look
                            # stale, and a retry won't relink.
                            if _link_partner_still_on_disk(link, removed_partials):
                                continue
                            try:
                                link.unlink()
                            except OSError:
                                continue
                except OSError:
                    continue
    except Exception as e:
        logger.debug("partial purge failed for %s: %s", repo_id, e)


def _default_prepare_for_http(
    repo_type: str,
    repo_id: str,
    *,
    cache_dir: Optional[str] = None,
    active_grace: float = DEFAULT_STALL_TIMEOUT,
    owned_incomplete_blobs: Optional[set] = None,
) -> None:
    """Clears the partial before an HTTP resume, since resuming over a sparse Xet or hf_transfer partial silently
    corrupts the blob; Unsloth injects a marker-aware version instead."""
    _clear_partials(
        repo_type, repo_id, cache_dir = cache_dir, active_grace = active_grace,
        owned_incomplete_blobs = owned_incomplete_blobs,
    )


def _purge_owned_partials_for_xet_retry(
    repo_type: str,
    repo_id: str,
    *,
    cache_dir: Optional[str] = None,
    owned_incomplete_blobs: Optional[set] = None,
) -> None:
    """Clear child partial before Xet retry (hf_xet restarts at zero); patient HTTP grace; own blobs exempt"""
    _clear_partials(
        repo_type, repo_id, cache_dir = cache_dir,
        active_grace = DEFAULT_HTTP_STALL_TIMEOUT,
        owned_incomplete_blobs = owned_incomplete_blobs,
    )


def _active_incomplete_blob_sizes(
    repo_type: Optional[str], repo_id: str, cache_dir: Optional[str] = None
) -> dict[str, int]:
    """Maps {blob_filename: bytes present} (sparse-aware) for the repo's *.incomplete partials, so a sibling download of another file cannot mask this file's stall."""
    sizes: dict[str, int] = {}
    try:
        for entry in iter_active_repo_cache_dirs(repo_type, repo_id, cache_dir = cache_dir):
            blobs_dir = entry / "blobs"
            if not blobs_dir.is_dir():
                continue
            for blob in blobs_dir.iterdir():
                try:
                    if blob.is_file() and blob.name.endswith(INCOMPLETE_SUFFIX):
                        sizes[blob.name] = blob_bytes_present(blob)
                except OSError:
                    pass
    except Exception:
        pass
    return sizes


def _cache_root_is_merely_absent(cache_dir: Optional[str] = None) -> bool:
    """True only if the root is absent (FileNotFoundError); hf_cache_root returns None for both."""
    if cache_dir is None:
        try:
            from huggingface_hub import constants as hf_constants
        except ImportError:
            return False
        candidate = Path(hf_constants.HF_HUB_CACHE)
    else:
        try:
            candidate = Path(cache_dir).expanduser()
        except (RuntimeError, OSError):
            candidate = Path(cache_dir)
    try:
        stat_result = os.stat(candidate)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    # There, and not a directory: nothing was ever cached under it either.
    return not stat.S_ISDIR(stat_result.st_mode)


def _strict_repo_cache_dirs(
    repo_type: Optional[str],
    repo_id: str,
    cache_dir: Optional[str] = None,
    *,
    absent_root_is_empty: bool = False,
) -> list:
    """Read errors raise, unlike _case_safe_repo_cache_dirs, so unknown is not confused with empty."""
    root = hf_cache_root(cache_dir = cache_dir)
    if root is None:
        # Only a baseline treats a missing root as empty (issue 9094): elsewhere it is unknown.
        if absent_root_is_empty and _cache_root_is_merely_absent(cache_dir):
            return []
        raise OSError(f"no HF cache root for {cache_dir!r}")
    target = repo_cache_dir_name(repo_type, repo_id)
    folded_target = target.lower()
    entries = [entry for entry in root.iterdir() if entry.name.lower() == folded_target]
    exact = [entry for entry in entries if entry.name == target]
    if exact:
        return exact
    if len(entries) == 1 and (root / target).exists():
        return entries
    return []


def _blobs_dir_is_absent(blobs_dir) -> bool:
    """True only for ENOENT or ENOTDIR; other OSErrors raise, since a flap would release the guard."""
    try:
        return not stat.S_ISDIR(os.stat(blobs_dir).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return True


def _no_incomplete_blobs_confirmed(
    repo_type: Optional[str], repo_id: str, cache_dir: Optional[str] = None
) -> bool:
    """True only if the cache was read and holds no partials or broken active links; unreadable must not look clean, as
    an HTTP resume would finalize a corrupt blob. Asked only once partials were seen."""
    names = _incomplete_partial_names(repo_type, repo_id, cache_dir)
    if names is None or names:
        return False
    return not has_active_incomplete_blobs(repo_type, repo_id, cache_dir = cache_dir)


def _baseline_incomplete_blob_names(
    repo_type: Optional[str], repo_id: str, cache_dir: Optional[str] = None
) -> Optional[set]:
    """Partial names present before spawn, or None if unreadable; an empty baseline from a failed scan would claim a live sibling's partial as ours and delete it."""
    try:
        names = set()
        # Enumerated strictly, not via iter_active_repo_cache_dirs: that swallows the root's OSError and would return an
        # empty baseline instead of None, so sibling partials looked child-owned and were deleted mid-write.
        for entry in _strict_repo_cache_dirs(
            repo_type, repo_id, cache_dir, absent_root_is_empty = True,
        ):
            blobs_dir = entry / "blobs"
            if _blobs_dir_is_absent(blobs_dir):
                continue
            # Uninspectable entry voids baseline: a missed name would be credited to our child.
            for blob in blobs_dir.iterdir():
                if blob.is_file() and blob.name.endswith(INCOMPLETE_SUFFIX):
                    names.add(blob.name)
        return names
    except Exception:
        return None


def _incomplete_partial_names(
    repo_type: Optional[str], repo_id: str, cache_dir: Optional[str] = None
) -> Optional[set]:
    """Partial names, or None if unreadable; absence only, since HTTP resume checks size, not content."""
    names: set = set()
    try:
        # Selects from one root listing, not iter_active_repo_cache_dirs, which swallows OSError and would report a
        # permission flap or remount as no partials, releasing the guard; here every error surfaces.
        for entry in _strict_repo_cache_dirs(repo_type, repo_id, cache_dir):
            blobs_dir = entry / "blobs"
            if _blobs_dir_is_absent(blobs_dir):
                continue
            for blob in blobs_dir.iterdir():
                if blob.name.endswith(INCOMPLETE_SUFFIX):
                    names.add(blob.name)
    except Exception:
        return None
    return names


# Whether the last process walk could read every process; psutil.AccessDenied hides other-UID writers, so an incomplete
# walk yields only a lower bound; per thread, since a module global let one thread overwrite another's verdict.
_LIVE_WRITER_WALK = threading.local()


def _live_writer_walk_was_complete() -> bool:
    """Whether this thread's last live-writer walk read every process; True if no walk was recorded."""
    return bool(getattr(_LIVE_WRITER_WALK, "complete", True))


def _reset_live_writer_walk_record() -> None:
    """Clears this thread's last live-writer walk record before a new walk, so a walk that never runs cannot be judged by an earlier walk's readings."""
    _LIVE_WRITER_WALK.complete = True
    _LIVE_WRITER_WALK.missed_our_uid = False


def _live_writer_walk_missed_our_own_uid() -> bool:
    """Whether this thread's last walk failed to read a process that may run as our own UID, which cache privacy cannot rule out; False by default."""
    return bool(getattr(_LIVE_WRITER_WALK, "missed_our_uid", False))


def _fd_table_is_available() -> bool:
    """True where /proc/<pid>/fd gives open files independently of psutil, which answers for our own processes when
    psutil refuses them; macOS and Windows have no equivalent."""
    return os.name != "nt" and os.path.isdir("/proc")


def _proc_fd_partial_paths(pid: int) -> Optional[set]:
    """Partial paths pid holds open, via readlink on /proc/<pid>/fd; None if unreadable. Not psutil open_files(), which
    turns one unstattable file into AccessDenied (psutil issue 571)."""
    fd_dir = f"/proc/{pid}/fd"
    try:
        entries = os.listdir(fd_dir)
    except OSError:
        return None
    held: set = set()
    for fd in entries:
        try:
            target = os.readlink(os.path.join(fd_dir, fd))
        except OSError:
            continue
        if target.endswith(INCOMPLETE_SUFFIX):
            held.add(_normalized_partial_key(target))
    return held


def _process_may_be_this_user(proc, psutil) -> bool:
    """Whether *proc* might be running under our own effective uid. Unknown counts as yes."""
    if getattr(os, "geteuid", None) is None:
        return True                      # Windows: no uid to compare, so never excluded
    try:
        return proc.uids().effective == os.geteuid()
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        # A process that exited mid-walk holds nothing and is nobody's writer; counting it as unreadable would decline the purge on any busy machine.
        return False
    except Exception:
        return True


def _read_proc_text(path: str) -> Optional[str]:
    """Reads one /proc file as text, or None if unreadable; a seam so tests need not patch open() for the whole interpreter."""
    try:
        with open(path, "r", encoding = "utf-8", errors = "replace") as handle:
            return handle.read()
    except OSError:
        return None


def _device_of(path) -> Optional[int]:
    """st_dev of path, or None if it cannot be stat'ed; a seam so tests do not depend on the mount topology of the machine running them."""
    try:
        return os.stat(path).st_dev
    except OSError:
        return None


def _process_walk_sees_every_writer(cache_dir: Optional[str] = None) -> bool:
    """False in a container on a separate mount (sibling writers unseen) and when unreadable."""
    try:
        if os.name == "nt" or not os.path.isdir("/proc"):
            return True                      # no PID namespaces to hide a writer in
        if not _running_in_a_container():
            return True
        root = hf_cache_root(cache_dir = cache_dir)
        if root is None:
            return False
        # Bind mounts share st_dev; process_iter misses sibling containers: use mount topology.
        return _path_is_on_the_root_mount(root)
    except Exception:
        return False


# An init name as PID 1 is the strongest host evidence; a container's PID 1 is its entrypoint.
_HOST_INIT_NAMES = frozenset({
    "systemd", "init", "launchd", "runit", "openrc-init", "s6-svscan", "upstart", "sysvinit",
})


def _path_is_on_the_root_mount(path) -> bool:
    """True if path is carried by the root mount with no mount beneath it, per /proc/self/mountinfo; unreadable mountinfo answers False, which only costs a purge."""
    text = _read_proc_text("/proc/self/mountinfo")
    if not text:
        return False
    try:
        target = os.path.realpath(str(path))
    except Exception:
        return False
    carrier = ""
    for line in text.splitlines():
        fields = line.split(" ")
        if len(fields) < 5:
            continue
        # Mount points are octal-escaped for space, tab, newline and backslash.
        mount_point = (
            fields[4].replace("\\040", " ").replace("\\011", "\t")
            .replace("\\012", "\n").replace("\\134", "\\")
        )
        if target == mount_point or target.startswith(mount_point.rstrip("/") + os.sep):
            if len(mount_point) > len(carrier):
                carrier = mount_point
    return carrier == "/"


def _running_in_a_container() -> bool:
    """Whether this may be in its own PID namespace; uncertain answers yes, since a wrong yes only declines a purge;
    checks markers, a bare cgroup v2 '0::/', then PID 1's name (init on host, entrypoint in container)."""
    # nspawn PID 1 is unmarked systemd; check /run/systemd/container, /run/host, /proc/vz (no
    # /proc/bc).
    for marker in (
        "/.dockerenv", "/run/.containerenv", "/run/systemd/container", "/run/host",
    ):
        if os.path.exists(marker):
            return True
    if os.path.isdir("/proc/vz") and not os.path.isdir("/proc/bc"):
        return True
    cgroup = _read_proc_text("/proc/1/cgroup")
    if cgroup is None:
        return True                      # cannot tell, so do not claim the host
    if any(
        marker in cgroup
        for marker in ("docker", "kubepods", "containerd", "lxc", "podman", "libpod", "crio")
    ):
        return True
    lines = [line for line in cgroup.splitlines() if line.strip()]
    pid_one = _read_proc_text("/proc/1/comm")
    if lines == ["0::/"]:
        # Root cgroup matches other hosts too; need known init as PID 1 and initial cgroup ns.
        if pid_one is None or pid_one.strip() not in _HOST_INIT_NAMES:
            return True
        try:
            if os.readlink("/proc/1/ns/cgroup") != "cgroup:[4026531835]":
                return True
        except OSError:
            return True                  # cannot tell, so do not claim the host
        return False
    if pid_one is None:
        return True
    return pid_one.strip() not in _HOST_INIT_NAMES


def _group_is_private_to_this_user(gid: int) -> bool:
    """True if only this user is in the gid (gr_mem omits primary members); unreadable is False"""
    if gid != os.getegid():
        return False
    try:
        import grp  # noqa: PLC0415 -- POSIX only, and only on this path
        import pwd  # noqa: PLC0415

        if grp.getgrgid(gid).gr_mem:
            return False
        me = os.geteuid()
        return all(user.pw_gid != gid or user.pw_uid == me for user in pwd.getpwall())
    except Exception:
        return False


def _posix_directory_is_private(path) -> bool:
    """POSIX: owner, write bits and no ACL; an ACL, or unlistable xattrs, means not private."""
    info = os.stat(path)
    if info.st_uid != os.geteuid():
        return False
    if info.st_mode & stat.S_IWOTH:
        return False
    if info.st_mode & stat.S_IWGRP and not _group_is_private_to_this_user(info.st_gid):
        return False
    listxattr = getattr(os, "listxattr", None)
    if listxattr is None:
        # No os.listxattr on this platform build, so an ACL cannot be ruled out; the mode bits, already checked, are all there is
        return True
    try:
        names = listxattr(path)
    except OSError:
        return False
    return not any(
        name in ("system.posix_acl_access", "system.posix_acl_default")
        or name.startswith("system.nfs4_acl")
        for name in names
    )


def _cache_is_private_to_this_user(
    cache_dir: Optional[str] = None,
    *,
    repo_type: Optional[str] = None,
    repo_id: Optional[str] = None,
) -> bool:
    """True only if no other UID can write partials (POSIX owner, mode, ACL; Windows home dir)."""
    try:
        root = hf_cache_root(cache_dir = cache_dir)
        if root is None:
            return False
        if getattr(os, "geteuid", None) is None:
            home = Path.home().resolve()
            return home in Path(root).resolve().parents or Path(root).resolve() == home
        if not _posix_directory_is_private(root):
            return False
        if repo_id is None:
            return True
        # A repo that does not exist yet is not a reason to call the cache shared; a directory that exists and is writable by another user must not be missed
        for entry in _strict_repo_cache_dirs(
            repo_type, repo_id, cache_dir, absent_root_is_empty = True,
        ):
            if not _posix_directory_is_private(entry):
                return False
            blobs_dir = entry / "blobs"
            if _blobs_dir_is_absent(blobs_dir):
                continue
            if not _posix_directory_is_private(blobs_dir):
                return False
        return True
    except Exception:
        return False


def _normalized_partial_key(path) -> str:
    """Comparable spelling of a partial's location (realpath, case folded where the filesystem folds case), so a live writer is matched by where it writes."""
    text = str(path)
    try:
        text = os.path.realpath(text)
    except Exception:
        pass
    return os.path.normcase(text)


def _live_writer_names_for_repo(
    live_paths: set, repo_type: str, repo_id: str, cache_dir: Optional[str],
) -> set:
    """Live writer basenames in this repo's blobs dirs; if the cache is unlistable, all writers count."""
    roots = []
    try:
        for entry in iter_active_repo_cache_dirs(repo_type, repo_id, cache_dir = cache_dir):
            roots.append(_normalized_partial_key(entry / "blobs") + os.sep)
    except Exception:
        return {os.path.basename(path) for path in live_paths}
    if not roots:
        return {os.path.basename(path) for path in live_paths}
    return {
        os.path.basename(path)
        for path in live_paths
        if any(path.startswith(root) for root in roots)
    }


def _open_files_is_safe(psutil) -> bool:
    """Windows psutil < 8 can hang in open_files() (giampaolo/psutil issue 1967, fixed by 2894)."""
    return sys.platform != "win32" or tuple(getattr(psutil, "version_info", ())) >= (8,)


def _partial_paths_with_a_live_writer() -> Optional[set]:
    """Normalized paths, not basenames, since identical files share etags across repos; None when unanswerable, so the
    caller declines; skipped processes make it a lower bound."""
    _LIVE_WRITER_WALK.complete = True
    _LIVE_WRITER_WALK.missed_our_uid = False
    try:
        import psutil  # type: ignore
    except ImportError:
        return None
    if not _open_files_is_safe(psutil):
        return None
    open_blobs: set = set()
    try:
        for proc in psutil.process_iter():
            try:
                for handle in proc.open_files():
                    if handle.path.endswith(INCOMPLETE_SUFFIX):
                        open_blobs.add(_normalized_partial_key(handle.path))
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                # Gone between the listing and the read, so it holds nothing: not a gap.
                continue
            except Exception:
                # psutil denies a whole process over one target; fd table is complete for it.
                pid = getattr(proc, "pid", None)
                recovered = _proc_fd_partial_paths(pid) if pid is not None else None
                if recovered is not None:
                    open_blobs |= recovered
                    continue
                # One unreadable process does not abandon the rest of the walk, but it means the result cannot be called proof of absence
                _LIVE_WRITER_WALK.complete = False
                # Per process, not per platform (/proc existing says nothing about this process):
                # privacy only excludes other UIDs, so an unreadable same-uid process (macOS TCC,
                # non-dumpable) is a writer nothing excludes; declining would disable clearance for
                # all.
                try:
                    _LIVE_WRITER_WALK.missed_our_uid = (
                        _LIVE_WRITER_WALK.missed_our_uid
                        or _process_may_be_this_user(proc, psutil)
                    )
                except Exception:
                    _LIVE_WRITER_WALK.missed_our_uid = True
                continue
    except Exception:
        return None
    return open_blobs


def _unowned_partials_safe_to_clear(
    repo_type: str,
    repo_id: str,
    cache_dir: Optional[str],
    active_grace: float,
    owned_incomplete_blobs: Optional[set],
) -> Optional[set]:
    """Unowned partials to remove: older than active_grace and held by no live process; None declines."""
    _reset_live_writer_walk_record()
    live_writers = _partial_paths_with_a_live_writer()
    if live_writers is None:
        return None
    if not _process_walk_sees_every_writer(cache_dir):
        # PID namespaces hide sibling downloaders silently, so the walk is no proof: decline.
        return None
    # Unreadable own-UID processes always exist on systemd logins, so declining disables it for all
    # Linux users; age bar goes tenfold, min _OPAQUE_WRITER_GRACE, as writers buffer minutes.
    unreadable_writer_of_ours = _live_writer_walk_missed_our_own_uid()
    if unreadable_writer_of_ours:
        active_grace = max(active_grace * 10.0, _OPAQUE_WRITER_GRACE)
    if not _live_writer_walk_was_complete() and not _cache_is_private_to_this_user(
        cache_dir, repo_type = repo_type, repo_id = repo_id,
    ):
        # An unreadable process may be a writer (macOS denies open_files() for same-uid processes too): on a cache
        # another user can write, decline; on a private cache the lower bound is exact
        return None
    owned = owned_incomplete_blobs or set()
    now = time.time()
    clearable: set = set()
    try:
        for entry in iter_active_repo_cache_dirs(repo_type, repo_id, cache_dir = cache_dir):
            blobs_dir = entry / "blobs"
            if not blobs_dir.is_dir():
                continue
            for blob in blobs_dir.iterdir():
                try:
                    if not (blob.is_file() and blob.name.endswith(INCOMPLETE_SUFFIX)):
                        continue
                    # Ownership is this repo's own naming, so it compares names; the live-writer test is about the exact file on disk, so it compares paths
                    if blob.name in owned or _normalized_partial_key(blob) in live_writers:
                        continue
                    if now - blob.stat().st_mtime < active_grace:
                        continue
                except OSError:
                    continue
                clearable.add(blob.name)
    except Exception:
        return None
    return clearable


def _orphan_snapshot_links_safe_to_clear(
    repo_type: str, repo_id: str, cache_dir: Optional[str] = None
) -> Optional[list]:
    """Dangling snapshot links with no .incomplete partner (None if unreadable), so clearing them avoids the repo-wide
    force_download (issue 9094); a link with a partner may belong to a running download."""
    orphans: list = []
    try:
        for entry in _strict_repo_cache_dirs(repo_type, repo_id, cache_dir):
            for snapshot in _iter_snapshot_dirs(entry):
                for link in snapshot.rglob("*"):
                    try:
                        if not link.is_symlink() or link.exists():
                            continue
                        target = Path(os.path.realpath(link))
                        partners = _partial_partners_of(target)
                        # None is "could not read", which is not the same as "no partner" and
                        # must not license the deletion.
                        if partners is None or partners:
                            continue
                    except OSError:
                        continue
                    orphans.append(link)
    except Exception:
        return None
    return orphans


def _clear_orphan_snapshot_links(
    repo_type: str, repo_id: str, cache_dir: Optional[str] = None
) -> Optional[set]:
    """Unlinks the orphan snapshot links; returns the names that survived (locked or no permission), or None if unreadable. Survivors still need the forced download."""
    orphans = _orphan_snapshot_links_safe_to_clear(repo_type, repo_id, cache_dir)
    if orphans is None:
        return None
    survivors: set = set()
    for link in orphans:
        try:
            # Re-check at unlink: a download may finalize the blob; removal loses the only record,
            # as retries never recreate old-revision links; a partial beside means in progress.
            if not link.is_symlink() or link.exists():
                continue
            target = Path(os.path.realpath(link))
            partners = _partial_partners_of(target)
            if partners is None or partners:
                continue
            link.unlink()
        except OSError:
            survivors.add(link.name)
    return survivors


def _clear_unsafe_partials_for_http(
    repo_type: str,
    repo_id: str,
    *,
    cache_dir: Optional[str] = None,
    active_grace: float = DEFAULT_HTTP_STALL_TIMEOUT,
    owned_incomplete_blobs: Optional[set] = None,
) -> Optional[set]:
    """Blob-scoped clear of partials blocking an HTTP resume, avoiding the repo-wide force_download (issue 9094); age
    does not prove a writer exited, so live open files are checked; survivors still force, None if unreadable."""
    if owned_incomplete_blobs:
        _clear_partials(
            repo_type, repo_id, cache_dir = cache_dir, active_grace = active_grace,
            owned_incomplete_blobs = owned_incomplete_blobs,
            # Names captured before _default_prepare_for_http ran are no proof of ownership on older hubs, where a
            # sibling on the blob lock recreates the same .incomplete; a live writer spares it; the age guard would
            # spare our own fresh partial, which is issue 9094 itself
            owned_names_may_be_reopened = True,
        )
    clearable = _unowned_partials_safe_to_clear(
        repo_type, repo_id, cache_dir, active_grace, owned_incomplete_blobs,
    )
    if clearable:
        _clear_partials(
            repo_type, repo_id, cache_dir = cache_dir, active_grace = active_grace,
            owned_incomplete_blobs = clearable,
            # A whitelist, not a fact about our own child: re-checked at the unlink.
            ownership_is_an_earlier_scan = True,
        )
    survivors = _incomplete_partial_names(repo_type, repo_id, cache_dir)
    if survivors is None:
        return None
    # Dangling snapshot links with no partial beside them are invisible to both passes yet keep
    # has_active_incomplete_blobs true, so they are cleared too, avoiding the repo-wide force
    orphan_survivors = _clear_orphan_snapshot_links(repo_type, repo_id, cache_dir)
    if orphan_survivors is None:
        return None
    return survivors | orphan_survivors


def _child_rss(pid: int) -> Optional[int]:
    """Resident bytes of pid (None if unknown): xet-core reconstructs sequentially, so data sits in
    RSS until the head-of-line xorb (up to 64 MiB) completes; rchar misses socket reads."""
    try:
        import psutil  # type: ignore
    except ImportError:
        psutil = None  # type: ignore
    if psutil is not None:
        try:
            return int(psutil.Process(pid).memory_info().rss)
        except Exception:
            return None
    try:
        with open(f"/proc/{pid}/status", "r") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _child_open_incomplete_blobs(pid: int) -> Optional[set]:
    """Basenames of .incomplete blobs pid holds open, even when resumed; None if unknown, empty if idle."""
    try:
        import psutil  # type: ignore
    except ImportError:
        psutil = None  # type: ignore
    if psutil is not None:
        if not _open_files_is_safe(psutil):
            return None
        try:
            files = psutil.Process(pid).open_files()
        except Exception:
            return None
        return {os.path.basename(f.path) for f in files if f.path.endswith(INCOMPLETE_SUFFIX)}
    # Linux fallback: read open fds from /proc.
    fd_dir = f"/proc/{pid}/fd"
    try:
        entries = os.listdir(fd_dir)
    except OSError:
        return None  # no /proc (non-Linux) or process gone
    open_blobs: set = set()
    for fd in entries:
        try:
            target = os.readlink(os.path.join(fd_dir, fd))
        except OSError:
            continue
        if target.endswith(INCOMPLETE_SUFFIX):
            open_blobs.add(os.path.basename(target))
    return open_blobs


def _windows_pids_using(path: str) -> Optional[set]:
    """Pids that hold path open, asked of the file system; unlike a walk over a process's handles this cannot hang.
    None if it cannot say (FAT, some network shares), an empty set if the file is gone."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    query = ctypes.WinDLL("ntdll").NtQueryInformationFile
    query.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.LPVOID, wintypes.ULONG, ctypes.c_int]
    query.restype = ctypes.c_ulong
    full = os.path.abspath(path)
    if not full.startswith("\\\\"):
        full = "\\\\?\\" + full
    # FILE_READ_ATTRIBUTES and every share flag: neither a writer nor its final rename is in the way.
    handle = kernel32.CreateFileW(full, 0x80, 0x7, None, 3, 0, None)
    if handle in (None, wintypes.HANDLE(-1).value):
        return set() if ctypes.get_last_error() in (2, 3) else None
    try:
        words = 64
        while words <= 65536:
            buf = (ctypes.c_size_t * words)()
            status_block = (ctypes.c_size_t * 2)()
            # 47 = FileProcessIdsUsingFileInformation: a count, then that many pids.
            status = query(handle, status_block, buf, ctypes.sizeof(buf), 47)
            if status == 0:
                return {int(pid) for pid in buf[1 : 1 + (buf[0] & 0xFFFFFFFF)]}
            if status not in (0xC0000004, 0x80000005, 0xC0000023):
                return None
            words *= 8
        return None
    finally:
        kernel32.CloseHandle(handle)


def _started_by(pid: int, ancestor: int) -> bool:
    """A venv's python.exe can be a launcher whose child does the work, so a file may be held by a child of the child."""
    try:
        import psutil  # type: ignore

        return any(one.pid == ancestor for one in psutil.Process(pid).parents())
    except Exception:
        return False


def _child_open_repo_partials(
    pid: int,
    repo_type: Optional[str],
    repo_ids: Optional[list],
    cache_dir: Optional[str] = None,
    memory: Optional[dict] = None,
) -> Optional[set]:
    """_child_open_incomplete_blobs, and where Windows cannot list a child's files, each partial is asked for its users.
    memory, kept by the caller between polls: a partial that grew while none is named as the child's makes the answer
    unknown, not empty, or a good download would look like one without a byte."""
    names = _child_open_incomplete_blobs(pid)
    if names is not None or sys.platform != "win32":
        return names
    held: set = set()
    others: dict = {}
    grew = False
    if memory is not None:
        memory["not_ours"] = False
    last_sizes = None if memory is None else memory.setdefault("sizes", {})
    started = {} if memory is None else memory.setdefault("started", {})
    try:
        for one in repo_ids or []:
            for entry in iter_active_repo_cache_dirs(repo_type, one, cache_dir = cache_dir):
                blobs_dir = entry / "blobs"
                if not blobs_dir.is_dir():
                    continue
                for blob in blobs_dir.iterdir():
                    if not blob.name.endswith(INCOMPLETE_SUFFIX):
                        continue
                    pids = _windows_pids_using(str(blob))
                    if pids is None:
                        return None
                    if pid in pids:
                        held.add(blob.name)
                    others[blob.name] = pids - {pid, os.getpid()}
                    if last_sizes is not None:
                        try:
                            size = blob_bytes_present(blob)
                        except OSError:
                            continue
                        grew = grew or size > last_sizes.get(str(blob), 0)
                        last_sizes[str(blob)] = size
        if not held:
            # Only now: walking the process tree is the slow part.
            for name, users in others.items():
                for user in users:
                    if user not in started:
                        started[user] = _started_by(user, pid)
                    if started[user]:
                        held.add(name)
    except Exception:
        return None
    if grew and not held:
        if memory is not None:
            memory["not_ours"] = True
        return None
    return held


def get_hf_download_state(
    repo_ids: Optional[list[str]] = None,
    *,
    repo_type: Optional[str] = "model",
    cache_dir: Optional[str] = None,
) -> Optional[tuple[int, bool]]:
    """(bytes on disk, has_incomplete) of the HF cache, sparse-aware; probe errors give None."""
    try:
        if hf_cache_root(cache_dir = cache_dir) is None:
            return (0, False)

        total = 0
        has_incomplete = False
        for repo_id in repo_ids or []:
            if (
                not repo_id
                or repo_id.startswith(("/", ".", "~"))
                or "\\" in repo_id
                or ":" in repo_id
            ):
                continue
            for entry in iter_active_repo_cache_dirs(repo_type, repo_id, cache_dir = cache_dir):
                blobs_dir = entry / "blobs"
                if not blobs_dir.is_dir():
                    continue
                for blob in blobs_dir.iterdir():
                    try:
                        if blob.is_file():
                            total += blob_bytes_present(blob)
                    except OSError:
                        pass
            if has_active_incomplete_blobs(repo_type, repo_id, cache_dir = cache_dir):
                has_incomplete = True
        return (total, has_incomplete)
    except Exception as e:
        logger.debug("Failed to determine HF download state: %s", e)
        return None


def start_watchdog(
    *,
    repo_ids: list[str],
    on_stall: Callable[[str], None],
    repo_type: Optional[str] = "model",
    cache_dir: Optional[str] = None,
    interval: Optional[float] = None,
    stall_timeout: Optional[float] = None,
    connect_timeout: Optional[float] = None,
    heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
    xet_disabled: bool = False,
    on_heartbeat: Optional[Callable[[str], None]] = None,
    watch_new_partials_only: bool = False,
    baseline_incomplete_blobs: Optional[set] = None,
    child_pid: Optional[int] = None,
    watch_connect: Optional[bool] = None,
) -> threading.Event:
    """Daemon watchdog that fires on_stall once: a flat size trips stall_timeout (30s Xet) once a partial exists, else
    connect_timeout (90s); env UNSLOTH_XET_STALL_TIMEOUT / UNSLOTH_XET_CONNECT_TIMEOUT; watch_new_partials_only
    follows only the child's own partial."""
    stop = threading.Event()
    transport = "https" if xet_disabled else "xet"
    fired = False
    if stall_timeout is None:
        stall_timeout = _env_seconds(
            "UNSLOTH_XET_STALL_TIMEOUT",
            DEFAULT_HTTP_STALL_TIMEOUT if xet_disabled else DEFAULT_STALL_TIMEOUT,
        )
    if connect_timeout is None:
        connect_timeout = _env_seconds("UNSLOTH_XET_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT)
    if interval is None:
        # Never sample slower than the tighter of the two deadlines, or the timeout is meaningless.
        interval = min(DEFAULT_POLL_INTERVAL, max(1.0, min(stall_timeout, connect_timeout) / 4.0))
    baseline = set(baseline_incomplete_blobs or ())
    connect_clock = (child_pid is not None) if watch_connect is None else bool(watch_connect)
    single_repo_id = repo_ids[0] if repo_ids else ""
    seen_when_measured: dict = {}

    def _partial_bytes(ids) -> int:
        """Bytes sitting in ACTIVE ``*.incomplete`` partials, nothing else."""
        total = 0
        for one in ids or []:
            total += sum(_active_incomplete_blob_sizes(repo_type, one, cache_dir).values())
        return total

    def _measure() -> Optional[tuple[int, bool, int]]:
        """Only the third tuple item shows a first byte; the first counts pre-download blobs."""
        if watch_new_partials_only:
            sizes = _active_incomplete_blob_sizes(repo_type, single_repo_id, cache_dir)
            open_names = (
                _child_open_repo_partials(
                    child_pid, repo_type, [single_repo_id], cache_dir, seen_when_measured
                )
                if child_pid
                else None
            )
            if open_names is not None:
                # Only partials this child holds open; empty means none yet, not a sibling's.
                owned = {name: n for name, n in sizes.items() if name in open_names}
                owned_bytes = sum(owned.values())
                return (owned_bytes, len(owned) > 0, owned_bytes)
            if child_pid:
                # No psutil, /proc or answer from Windows: child's open files unknown; name filtering would forever miss
                # resumed baseline partials; use repo-wide measure; siblings may mask stalls.
                state = get_hf_download_state(
                    [single_repo_id], repo_type = repo_type, cache_dir = cache_dir
                )
                return None if state is None else (state[0], state[1], sum(sizes.values()))
            # No child pid at all: follow only newly-created (post-baseline) partials.
            owned = {name: n for name, n in sizes.items() if name not in baseline}
            owned_bytes = sum(owned.values())
            return (owned_bytes, len(owned) > 0, owned_bytes)
        state = get_hf_download_state(repo_ids, repo_type = repo_type, cache_dir = cache_dir)
        return None if state is None else (state[0], state[1], _partial_bytes(repo_ids))

    def _beat() -> None:
        nonlocal fired
        state = _measure()
        last_size = state[0] if state is not None else 0
        last_change = time.monotonic()
        last_heartbeat = 0.0
        # False until a byte is observed, not on partial existence: hub and hf_xet create .incomplete before CAS setup,
        # which would give a slow connect the data deadline; a partial vanishing after bytes flowed means finished
        seen_bytes = bool(state[2]) if state is not None else False
        # Sticky for did-not-resume wording; must not reset when partials momentarily empty.
        # Growth that Windows ascribes to others must not turn a lock waiter into a download that has to resume.
        seen_bytes_ever = seen_bytes and not seen_when_measured.get("not_ours")
        peer_wait_start: Optional[float] = None
        # Hold clock after bytes, as peer_wait_start is cleared; stale partials need a ceiling.
        peer_hold_start: Optional[float] = None
        last_rss = (_child_rss(child_pid) if child_pid else None) or 0
        peer_size: Optional[int] = None

        def _peer_progressing() -> bool:
            """Is another writer growing this repo? A waiter queued on huggingface_hub's per-file lock owns no
            .incomplete and looks hung; repo-wide growth separates queued from hung, else a long first download fails
            concurrent callers at connect_timeout."""
            nonlocal peer_size
            if not watch_new_partials_only:
                return False  # the snapshot measure is already repo-wide
            peer = get_hf_download_state(repo_ids, repo_type = repo_type, cache_dir = cache_dir)
            current = peer[0] if peer is not None else None
            if current is None or current != peer_size:
                peer_size = current
                return True
            # Flat disk is no proof of death (Xet writes sequentially, idles for minutes); a fresh
            # peer partial capped by PEER_SUPPRESSION_CEILING, not mtime that races link speed.
            fresh = PEER_SUPPRESSION_CEILING
            now_wall = time.time()
            for one in repo_ids or []:
                for entry in iter_active_repo_cache_dirs(repo_type, one, cache_dir = cache_dir):
                    blobs_dir = entry / "blobs"
                    if not blobs_dir.is_dir():
                        continue
                    try:
                        for blob in blobs_dir.iterdir():
                            try:
                                if (
                                    blob.name.endswith(INCOMPLETE_SUFFIX)
                                    and blob.is_file()
                                    and now_wall - blob.stat().st_mtime < fresh
                                ):
                                    return True
                            except OSError:
                                continue
                    except OSError:
                        continue
            return False

        def _waiting_on_a_peers_partial() -> bool:
            """Repo-wide: a child parked on a peer's blob lock is not stalled; killing it fakes a
            Xet failure, so bound by PEER_SUPPRESSION_CEILING (mtime expires on slow peers)."""
            if watch_new_partials_only or not child_pid:
                return False
            owned = _child_open_incomplete_blobs(child_pid)
            if owned is None or owned:
                # Uninspectable -> keep the disk-only verdict. Non-empty -> the partial is ours.
                return False
            fresh = PEER_SUPPRESSION_CEILING
            now_wall = time.time()
            for one in repo_ids or []:
                for entry in iter_active_repo_cache_dirs(repo_type, one, cache_dir = cache_dir):
                    blobs_dir = entry / "blobs"
                    if not blobs_dir.is_dir():
                        continue
                    try:
                        for blob in blobs_dir.iterdir():
                            try:
                                if (
                                    blob.name.endswith(INCOMPLETE_SUFFIX)
                                    and blob.is_file()
                                    and now_wall - blob.stat().st_mtime < fresh
                                ):
                                    return True
                            except OSError:
                                continue
                    except OSError:
                        continue
            return False

        def _child_exited(pid: Optional[int]) -> bool:
            """True once the supervised child has exited (False if unknown); an exited child is not hung, so no connect trip should fire for it."""
            if not pid:
                return False
            if os.path.isdir("/proc"):
                return not os.path.isdir(f"/proc/{pid}")
            try:
                import psutil  # type: ignore

                return not psutil.pid_exists(pid)
            except Exception:
                return False

        def _peer_hold_ok(now: float) -> bool:
            """May a peer keep holding the clock off? Bounded by PEER_SUPPRESSION_CEILING."""
            nonlocal peer_hold_start
            if not _waiting_on_a_peers_partial():
                return False
            if peer_hold_start is None:
                peer_hold_start = now
                return True
            return now - peer_hold_start < PEER_SUPPRESSION_CEILING

        def _trip(message: str) -> None:
            nonlocal fired
            if not fired:
                fired = True
                on_stall(message)

        while not stop.wait(interval):
            state = _measure()
            now = time.monotonic()

            if state is None:
                # Unmeasurable this tick (transient FS error): treat as progress so the gap cannot trip a false stall once readable again
                last_change = now
                _safe_status(on_heartbeat, f"Downloading ({transport} transport)...")
                continue

            current_size, has_incomplete, partial_bytes = state
            rss = _child_rss(child_pid) if child_pid else None
            if current_size != last_size:
                last_size = current_size
                last_change = now
                # After the buffer drains, re-base last_rss on the current reading, not a lifetime peak: xet's buffer is
                # a process-wide budget reused across files, so a high-water mark would hide the next fill
                if rss is not None:
                    last_rss = rss
                peer_hold_start = None      # our own transfer moved: we are not holding on a peer
            # Phase on partial bytes open right now, re-evaluated each tick: a run-once latch charged file N+1's empty
            # .incomplete the data deadline; last_size and last_change stay repo-wide
            seen_bytes = bool(partial_bytes)
            if seen_bytes:
                seen_bytes_ever = seen_bytes_ever or not seen_when_measured.get("not_ours")
                peer_wait_start = None      # a byte landed: we are not a lock waiter

            elapsed = now - last_change
            if has_incomplete and seen_bytes:
                # Frozen bytes are a hang unless RSS grows (buffer fills before disk writes).
                if rss is not None and rss < last_rss:
                    # When the buffer is handed back to the allocator, the RSS baseline is the trough since the last
                    # reset, never a peak, or growth below it reads as no progress
                    last_rss = rss
                if rss is not None and rss > last_rss + _RSS_PROGRESS_EPSILON:
                    last_rss = rss
                    last_change = now
                elif elapsed >= _deadline(rss, last_rss, stall_timeout):
                    if _peer_hold_ok(now):
                        # Someone else owns this transfer; we are a lock waiter, not a stall.
                        last_change = now
                        continue
                    _trip(
                        f"Download appears stalled ({transport} transport) "
                        f"-- no progress for {int(elapsed)}s"
                    )
                    return
            elif not has_incomplete and seen_bytes_ever:
                # With bytes seen and no open partial, the connect clock governs the gap, but only
                # with a child to kill: wrapped from_pretrained looks finished while quantising.
                if (
                    connect_clock
                    and not _child_exited(child_pid)
                    and elapsed >= connect_timeout
                    and not _peer_hold_ok(now)
                ):
                    _trip(
                        f"Download did not resume ({transport} transport) "
                        f"-- no data for {int(elapsed)}s"
                    )
                    return
            else:
                # No open partial bytes means stuck pre-first-byte or queued on hub lock; peers'
                # fresh partials count (filelock closes fds), capped by PEER_SUPPRESSION_CEILING.
                if _peer_progressing() and (
                    peer_wait_start is None
                    or now - peer_wait_start < PEER_SUPPRESSION_CEILING
                ):
                    if peer_wait_start is None:
                        peer_wait_start = now
                    last_change = now
                elif (
                    connect_clock
                    and not _child_exited(child_pid)
                    and elapsed >= connect_timeout
                ):
                    _trip(
                        f"Download did not start ({transport} transport) "
                        f"-- no data after {int(elapsed)}s"
                    )
                    return

            if now - last_heartbeat >= heartbeat_interval:
                last_heartbeat = now
                _safe_status(on_heartbeat, f"Downloading ({transport} transport)...")

    threading.Thread(target = _beat, daemon = True, name = "hf-xet-watchdog").start()
    return stop


def _deadline(rss: Optional[int], trough: int, stall_timeout: float) -> float:
    """A flat disk is a hang only if RSS is flat too: RSS growth since the trough means the child is receiving on a slow
    link, so it gets the patient HTTP threshold; flat or unreadable RSS keeps the short one."""
    if rss is not None and rss > trough + _RSS_SLOW_LINK_EPSILON:
        return max(stall_timeout, DEFAULT_HTTP_STALL_TIMEOUT)
    return stall_timeout


def _scrub_in_child(text: str, token: Optional[str]) -> str:
    """Redact secrets from a child error string, preferring Unsloth's patterns if present."""
    try:
        from hub.utils.download_registry import scrub_secrets  # type: ignore

        return scrub_secrets(text, hf_token = token)
    except Exception:
        return _default_scrub_secrets(text, hf_token = token)


# Deterministic Hub errors recur on any transport; matched by class name, no HF import needed
_DETERMINISTIC_ERROR_NAMES = frozenset({
    "RepositoryNotFoundError",
    "RevisionNotFoundError",
    "EntryNotFoundError",
    "RemoteEntryNotFoundError",  # hub >= 1.0 remote 404; unlisted it became RuntimeError, missing `except EntryNotFoundError`
    "GatedRepoError",
    "DisabledRepoError",
    "LocalEntryNotFoundError",
    "LocalTokenNotFoundError",  # a missing required token fails identically either way
    "BadRequestError",
    "HFValidationError",        # a malformed repo id / revision never reaches the network
    # Offline-mode OSError has no errno, so nothing catches it; retrying would purge the repo
    "OfflineModeIsEnabled",
})
# HfHubHTTPError spans 4xx and 5xx/429, so retry is status-driven; re-raised so except matches
_TYPE_PRESERVE_ONLY_NAMES = frozenset({
    "HfHubHTTPError",
})
# Substrings marking a transient transport failure (hf_xet / CAS error, timeout, reset, 5xx / 429) that an HTTP retry may recover from
_TRANSIENT_ERROR_HINTS = (
    "xet", "casclient", "cas_", "timeout", "timed out", "connection", "reset by peer",
    "temporarily", "try again", "incompleteread", "protocolerror", "remotedisconnected",
    "broken pipe", "ssl", "eof occurred", "502", "503", "504", "500 server", "429",
    "too many requests", "service unavailable", "bad gateway", "gateway time",
    "connection aborted",
)


# huggingface_hub raises these for a failed metadata request, chained to the real error
_HUB_WRAPPER_ERROR_NAMES = frozenset({
    "LocalEntryNotFoundError",
    "IncompleteSnapshotError",
})
_HUB_FORCE_DOWNLOAD_TEXT_RE = re.compile(r"force.download", re.IGNORECASE)
# By type: DNS failures and empty ReadErrors carry no wording a hint can match
_NETWORK_ERROR_NAMES = frozenset({
    "ConnectionError", "Timeout", "ChunkedEncodingError",
    "NetworkError", "TimeoutException", "RemoteProtocolError",
})
_HTTP_CLIENT_PACKAGES = frozenset({"requests", "httpx", "httpx2"})


def _is_hub_wrapper(exc: BaseException) -> bool:
    name = type(exc).__name__
    # "Force download failed due to the above error."; other ValueErrors are not wrappers
    return name in _HUB_WRAPPER_ERROR_NAMES or (
        name == "ValueError" and _HUB_FORCE_DOWNLOAD_TEXT_RE.search(str(exc)) is not None
    )


def _hub_error_cause(exc: BaseException) -> Optional[BaseException]:
    cause, seen = exc, set()
    while (
        _is_hub_wrapper(cause)
        and isinstance(cause.__cause__, Exception)
        and id(cause) not in seen
    ):
        seen.add(id(cause))
        cause = cause.__cause__
    return None if cause is exc else cause


def _is_http_client_network_error(exc: BaseException) -> bool:
    return any(
        cls.__name__ in _NETWORK_ERROR_NAMES
        and (cls.__module__ or "").split(".", 1)[0] in _HTTP_CLIENT_PACKAGES
        for cls in type(exc).__mro__
    )


def _describe_download_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    cause = _hub_error_cause(exc)
    if cause is None:
        return text
    reason = f"{type(cause).__name__}: {cause}".strip().rstrip(":")
    # The force is often ours, so this wrapper only hides the type callers catch
    if type(exc).__name__ == "ValueError":
        return reason
    return text if str(cause) and str(cause) in text else f"{text} ({reason})"


def _resolve_exception_class(type_name: str) -> "Optional[type]":
    """Maps a child's error class name back to its class so the parent re-raises the original type, including builtin OSError subclasses; unknown names give None."""
    if type_name == "OSError":
        return OSError
    # Builtin OSError subclasses are deterministic FS errors; keep them so except clauses fire
    builtin_cls = getattr(builtins, type_name, None)
    if isinstance(builtin_cls, type) and issubclass(builtin_cls, OSError):
        return builtin_cls
    if type_name not in _DETERMINISTIC_ERROR_NAMES and type_name not in _TYPE_PRESERVE_ONLY_NAMES:
        return None
    for module_name in ("huggingface_hub.errors", "huggingface_hub.utils"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        cls = getattr(module, type_name, None)
        if isinstance(cls, type) and issubclass(cls, BaseException):
            return cls
    return None


def _instantiate_preserving_type(exc_cls: type, message: str) -> "Optional[BaseException]":
    """Builds exc_cls(message) even if __init__ needs more args; None only if __new__ fails."""
    for build in (
        lambda: exc_cls(message),
        lambda: exc_cls(message, response = None),
    ):
        try:
            return build()
        except Exception:
            continue
    try:
        exc = exc_cls.__new__(exc_cls)
        BaseException.__init__(exc, message)
        return exc
    except Exception:
        return None


def _parse_errno(message: str) -> "Optional[int]":
    """Recovers the errno from a stringified OSError ('[Errno N] ...'), so a disk-full or quota error keeps its code across the spawn boundary for exc.errno checks."""
    match = re.search(r"\[Errno (\d+)\]", message)
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _is_builtin_oserror(exc: BaseException) -> bool:
    """True only for builtin OSError with a real errno; requests/HF [Errno N] text is ignored"""
    if not isinstance(exc, OSError):
        return False
    builtin = getattr(builtins, type(exc).__name__, None)
    return isinstance(builtin, type) and issubclass(builtin, OSError) and isinstance(exc, builtin)


def _raise_child_error(message: str) -> None:
    """Re-raise child's 'ClassName: message' as that type so except matches; else RuntimeError."""
    type_name = message.split(":", 1)[0].strip() if ":" in message else ""
    exc_cls = _resolve_exception_class(type_name)
    if exc_cls is None:
        raise RuntimeError(message)
    exc = _instantiate_preserving_type(exc_cls, message)
    if exc is None:
        raise RuntimeError(message)
    if _is_builtin_oserror(exc) and getattr(exc, "errno", None) is None:
        # Carry errno across spawn for builtin OSError subclasses only; HF's [Errno N] is not real;
        # set as attribute, since LocalEntryNotFoundError rejects a second __init__ arg
        errno_val = _parse_errno(message)
        if errno_val is not None:
            try:
                exc.errno = errno_val
            except Exception:
                pass
    raise exc


def _is_retryable_download_error(exc: BaseException, *, on_xet: bool) -> bool:
    """True for transient transport errors (CAS, reset, timeout, 5xx, 429), not deterministic ones;
    on Xet unknown errors count as transport (one HTTP try may disprove); on HTTP surfaced"""
    name = type(exc).__name__
    # Control flow, not transport: KeyboardInterrupt, SystemExit and GeneratorExit must not be retried, which would
    # spend an HTTP child and the purge; programming errors stay unlisted and get one HTTP attempt
    if isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
        return False
    # A wrapper's own type and wording are the same for a timeout, a 403 and offline mode
    cause = _hub_error_cause(exc)
    if cause is not None:
        return _is_retryable_download_error(cause, on_xet = on_xet)
    # LocalEntryNotFoundError mixes offline misses and HEAD errors; retry only transient hints
    if name == "LocalEntryNotFoundError" and any(
        hint in f"{name}: {exc}".lower() for hint in _TRANSIENT_ERROR_HINTS
    ):
        return True
    if name in _DETERMINISTIC_ERROR_NAMES:
        return False
    # Disk full or quota cannot be helped by another transport; errno is read defensively, since an AttributeError here
    # would turn the report into a crashed verdict that spends the budget
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in _DISK_FULL_ERRNOS:
        return False
    if _DISK_FULL_TEXT_RE.search(str(exc)):
        return False
    # 5xx, 408 and 429 are transient; other 4xx such as 401, 403, 404, 416 are deterministic
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if not isinstance(status, int):
        status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status >= 500 or status in (408, 429)
    # Builtin OSError is decided by class before the text scan, since str() embeds the filename under the xet cache dir
    # and would match the xet hint; network subclasses stay retryable by type
    if _is_builtin_oserror(exc):
        # Retry EnvironmentError only on Hub wording: filenames can collide with the xet hint
        if _HUB_CONSISTENCY_ERROR_RE.search(str(exc)):
            return True
        return isinstance(exc, (ConnectionError, TimeoutError, BrokenPipeError, BlockingIOError))
    if _is_http_client_network_error(exc):
        return True
    text = f"{name}: {exc}".lower()
    if any(hint in text for hint in _TRANSIENT_ERROR_HINTS):
        return True
    return on_xet


def _restart_files_with_a_partial() -> bool:
    """Patch this process's hub: a leftover <etag>.incomplete restarts its file from byte 0, finished files stay. False if unpatchable."""
    try:
        from huggingface_hub import file_download

        original = file_download._download_to_tmp_and_move
        if not {"incomplete_path", "destination_path", "force_download"} <= set(
            inspect.signature(original).parameters
        ):
            return False
    except Exception:
        return False

    @functools.wraps(original)
    def _download_to_tmp_and_move(*args, **kwargs):
        # Older hubs append to that name (newer ones never open it); force_download makes the hub remove it first.
        # A finished blob needs nothing: another download completed it while this one waited for the lock.
        call = inspect.signature(original).bind(*args, **kwargs)
        if (
            os.path.lexists(call.arguments["incomplete_path"])
            and not os.path.exists(call.arguments["destination_path"])
        ):
            call.arguments["force_download"] = True
        return original(*call.args, **call.kwargs)

    file_download._download_to_tmp_and_move = _download_to_tmp_and_move
    return True


def _child_download(*, kind: str, params: dict, token: Optional[str], repo_type: str) -> str:
    """Run the actual HF download for one attempt inside the spawn child."""
    if params.get("_restart_partials") and not _restart_files_with_a_partial():
        params = {**params, "force_download": True}
    if kind == "snapshot":
        from huggingface_hub import snapshot_download

        return snapshot_download(
            repo_id = params["repo_id"],
            repo_type = repo_type,
            token = token,
            revision = params.get("revision"),
            cache_dir = params.get("cache_dir"),
            allow_patterns = params.get("allow_patterns"),
            ignore_patterns = params.get("ignore_patterns"),
            force_download = params.get("force_download", False),
        )

    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id = params["repo_id"],
        filename = params["filename"],
        subfolder = params.get("subfolder"),
        repo_type = repo_type,
        token = token,
        revision = params.get("revision"),
        cache_dir = params.get("cache_dir"),
        force_download = params.get("force_download", False),
    )


_ASKING = threading.local()


def _the_hub_is_not_silent() -> None:
    """Marks this thread's question as answered in part, or refused with a wait: asking beside it only adds load."""
    not_silent = getattr(_ASKING, "not_silent", None)
    if not_silent is not None:
        not_silent.set()


def _ask_again_while_silent(ask: Callable[[], Any]) -> Any:
    """ask(), and once more beside it after each pause in which the Hub stayed silent. The first answer counts, so a
    slow one is never cut; a transient error only counts once no other request is still waiting."""
    outcomes: Any = queue.SimpleQueue()
    not_silent = threading.Event()

    def _run() -> None:
        _ASKING.not_silent = not_silent
        try:
            value = ask()
            # The hub returns the error of a file request as the last item
            last = value[-1] if isinstance(value, tuple) and value else None
            outcomes.put((value, last if isinstance(last, Exception) else None, False))
        except BaseException as e:  # noqa: BLE001 - raised again below
            outcomes.put((None, e, True))

    waiting = 0
    for pause in (*_ASK_AGAIN_PAUSES, None):
        if not not_silent.is_set():
            threading.Thread(target = _run, name = "unsloth-hf-ask", daemon = True).start()
            waiting += 1
        deadline = None if pause is None else time.monotonic() + pause
        while True:
            try:
                value, error, raised = outcomes.get(
                    timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
                )
            except queue.Empty:
                break
            waiting -= 1
            if error is not None and waiting and _is_retryable_download_error(error, on_xet = False):
                continue
            if raised:
                raise error
            return value


def _ask_the_hub_again_while_silent() -> None:
    """In the child: one hung connection must not cost the download. The hub lists a repo without any timeout, and after
    a first silent request for a file (10 s) it waits 60 s on the next one. A name this hub lacks stays unpatched."""
    try:
        from huggingface_hub import HfApi, file_download
        from huggingface_hub.utils import _http
    except Exception:
        return
    repo_info = getattr(HfApi, "repo_info", None)
    list_repo_tree = getattr(HfApi, "list_repo_tree", None)
    metadata = getattr(file_download, "_get_metadata_or_catch_error", None)
    hub_time = getattr(_http, "time", None)

    if hasattr(hub_time, "sleep"):
        # The hub sleeps here between its own retries, after a 429 for as long as the Hub asked for
        def _sleep(seconds):
            _the_hub_is_not_silent()
            hub_time.sleep(seconds)

        _http.time = types.SimpleNamespace(**{**vars(hub_time), "sleep": _sleep})

    if repo_info is not None:
        HfApi.repo_info = lambda *args, **kwargs: _ask_again_while_silent(lambda: repo_info(*args, **kwargs))

    if list_repo_tree is not None:
        def _list(*args, **kwargs):
            entries = []
            for entry in list_repo_tree(*args, **kwargs):
                _the_hub_is_not_silent()
                entries.append(entry)
            return entries

        HfApi.list_repo_tree = lambda *args, **kwargs: _ask_again_while_silent(lambda: _list(*args, **kwargs))

    if metadata is not None:
        def _get_metadata_or_catch_error(*args, **kwargs):
            # Only hub >= 1 passes this, for its second and patient request; the first one ends by itself after 10 s.
            if not kwargs.get("retry_on_errors"):
                return metadata(*args, **kwargs)
            return _ask_again_while_silent(lambda: metadata(*args, **kwargs))

        file_download._get_metadata_or_catch_error = _get_metadata_or_catch_error


_REF_PAUSES = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.0)


def _share_the_ref_on_windows() -> None:
    """In the child: files of one repo that start together on an empty cache all replace refs/main, and Windows refuses
    that while another process has it open. A folder that cannot be written still ends with its error."""
    if sys.platform != "win32":
        return
    try:
        from huggingface_hub import file_download
        write = file_download._cache_commit_hash_for_specific_revision
    except Exception:
        return

    def _cache_commit_hash_for_specific_revision(storage_folder, revision, commit_hash):
        ref = Path(storage_folder) / "refs" / revision
        refused_paths = set()
        try:
            for pause in (*_REF_PAUSES, None):
                try:
                    return write(storage_folder, revision, commit_hash)
                except PermissionError as refused:
                    refused_paths.add(Path(refused.filename or ""))
                    try:
                        if ref.read_text() == commit_hash:
                            return None
                    except OSError:
                        pass
                    if pause is None:
                        raise
                time.sleep(pause * random.uniform(0.5, 1.5))
        finally:
            for path in refused_paths:
                if path.parent == ref.parent and path.name.startswith(ref.name + ".") and path.name.endswith(".tmp"):
                    try:
                        path.unlink(missing_ok = True)
                    except OSError:
                        pass  # a virus scanner can hold it, which is also why the write was refused

    file_download._cache_commit_hash_for_specific_revision = _cache_commit_hash_for_specific_revision


def _download_child_entry(
    *,
    kind: str,
    params: dict,
    token: Optional[str],
    repo_type: str,
    disable_xet: bool,
    result_queue: Any,
) -> None:
    """Sets Xet env before huggingface_hub import; own process group; never logs tokens or URLs"""
    # Never set in the parent: another thread there may import unsloth_zoo just then and keep the triton stub for good.
    os.environ["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"
    # Die with the parent on Linux under Unsloth (best-effort; module absent standalone).
    try:
        from utils.process_lifetime import bind_current_process_to_parent_lifetime  # type: ignore

        bind_current_process_to_parent_lifetime()
    except Exception:
        pass

    if hasattr(os, "setsid"):
        try:
            os.setsid()
        except OSError:
            pass

    if disable_xet:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        # Keep the HTTP writer sequential and resumable (hf_transfer's sparse partials cannot).
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    else:
        # Other launch paths must not inherit hf_xet's unbounded multi-GB buffer defaults
        try:
            from unsloth_zoo_downloads.hf_xet_tuning import resize_for_cache_dir

            # A supervised child takes the shortened Xet timeouts so a failure reaches the ladder instead of being
            # retried for minutes; resize, not apply, since setdefault would keep import-time sizing
            resize_for_cache_dir(os.environ, params.get("cache_dir"))
        except Exception as e:
            logger.debug("Could not apply Xet tuning in child: %s", e)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    repo_id = params["repo_id"]

    # Test-only fault injection, never set in production: UNSLOTH_HF_XET_FORCE_STALL=1 stalls the Xet attempt to
    # exercise the watchdog and HTTP fallback against a real repo
    if not disable_xet and os.environ.get("UNSLOTH_HF_XET_FORCE_STALL") == "1":
        _stall_fh = None
        try:
            from huggingface_hub.constants import HF_HUB_CACHE

            # Write the fake partial under the repo_type-correct dir the watchdog scans.
            cache_root = params.get("cache_dir") or HF_HUB_CACHE
            repo_dir_name = f"{repo_type or 'model'}s--" + repo_id.replace("/", "--")
            blobs = os.path.join(cache_root, repo_dir_name, "blobs")
            os.makedirs(blobs, exist_ok = True)
            # Single-file watchdog counts only this PID's open partials; hold across the sleep
            _stall_fh = open(os.path.join(blobs, "xet-force-stall.incomplete"), "wb")
            _stall_fh.write(b"\0" * 4096)
            _stall_fh.flush()
        except OSError:
            pass
        while True:
            time.sleep(3600)

    _ask_the_hub_again_while_silent()
    _share_the_ref_on_windows()
    try:
        path = _child_download(kind = kind, params = params, token = token, repo_type = repo_type)
        result_queue.put({"ok": True, "path": path})
    except BaseException as e:  # noqa: BLE001 - report every failure to the parent
        # Classify here, where status, errno and type are intact; the rung decides unrecognized errors, and only this child knows which rung it ran on
        result_queue.put({
            "ok": False,
            "error": _scrub_in_child(_describe_download_error(e), token),
            "retryable": _is_retryable_download_error(e, on_xet = not disable_xet),
        })


def _terminate_process_group(proc: "mp.process.BaseProcess", grace_period: float) -> None:
    """Kills proc's whole process group (Xet may spawn helpers): SIGTERM, then SIGKILL after grace_period; signals the
    group only once getpgid(pid) == pid confirms the child leads it."""
    pid = proc.pid

    def _signal_group(sig: int) -> None:
        # Signal group only if pgid == pid (else pid may be recycled); Windows: process alone
        if pid is not None and hasattr(os, "killpg") and hasattr(os, "getpgid"):
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, sig)
                    return
            except (ProcessLookupError, PermissionError, OSError):
                pass
        try:
            proc.terminate() if sig != getattr(signal, "SIGKILL", -9) else proc.kill()
        except Exception:
            pass

    _signal_group(getattr(signal, "SIGTERM", signal.SIGINT))
    proc.join(timeout = grace_period)
    # SIGKILL only while alive (after join, pid may recycle); hf_xet 1.5.x spawns no helpers
    if proc.is_alive():
        # -9 sentinel: Windows lacks signal.SIGKILL; there proc.kill() equals proc.terminate()
        _signal_group(getattr(signal, "SIGKILL", -9))
        proc.join(timeout = 5.0)


def _run_download_attempt(
    repo_id: str,
    *,
    kind: str,
    params: dict,
    token: Optional[str],
    repo_type: str,
    disable_xet: bool,
    cancel_event: Optional[threading.Event],
    stall_timeout: Optional[float],
    interval: Optional[float],
    grace_period: float,
    on_status: Optional[Callable[[str], None]],
) -> tuple[str, Optional[str]]:
    """Runs one download in a spawn child under the watchdog and returns a tagged result: ok, stall, cancelled, crashed,
    retryable_error (transient) or error (deterministic); tests patch this seam."""
    # Pre-spawn partials are the baseline; a new one is this child's, else Windows lacks ownership
    # and force re-downloads completed shards (issue 9094); a stall means no repo growth
    baseline_partials: Optional[set] = _baseline_incomplete_blob_names(
        repo_type, repo_id, params.get("cache_dir")
    )
    result_queue: Any = _CTX.Queue()
    proc = _CTX.Process(
        target = _download_child_entry,
        kwargs = dict(
            kind = kind,
            params = params,
            token = token,
            repo_type = repo_type,
            disable_xet = disable_xet,
            result_queue = result_queue,
        ),
        daemon = True,
    )
    # Set in parent around spawn; HF caches HF_HUB_DISABLE_XET at import, child-side too late
    child_env = {"HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    if disable_xet:
        child_env["HF_HUB_DISABLE_XET"] = "1"
        child_env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    removed: list = []
    with _SPAWN_ENV_LOCK:
        if not disable_xet:
            # hf_xet reads buffer caps at import, so they must be set before the child starts
            try:
                from unsloth_zoo_downloads.hf_xet_tuning import resize_for_cache_dir

                # Under the lock, resize an env copy so user settings stand (overlays not read as
                # user); UNSLOTH_XET_FORCE_CAPS=1 still caps; disk clamp redone for cache_dir
                sized_env = dict(os.environ)
                child_env.update(resize_for_cache_dir(sized_env, params.get("cache_dir")))
                # Seeds the resize dropped without rewriting (an AC band under the fixed alias) must leave the child too
                removed = [k for k in os.environ if k not in sized_env and k not in child_env]
            except Exception as e:
                logger.debug("Could not compute Xet tuning env: %s", e)
        # Import huggingface_hub.constants in the parent before the child-only HF_HUB_DISABLE_XET=1 is set, else a
        # concurrent first import caches the disabled value and routes downloads over HTTP
        try:
            import huggingface_hub.constants  # noqa: F401
        except Exception:
            pass
        saved_env = {k: os.environ.get(k) for k in (*child_env, *removed)}
        # Spawn re-runs unguarded __main__ as __mp_main__ or fails on <stdin>; point __main__ here
        main_module = sys.modules.get("__main__")
        saved_main_file = _UNSET
        saved_main_spec = _UNSET
        if main_module is not None:
            saved_main_file = getattr(main_module, "__file__", _UNSET)
            main_module.__file__ = __file__
            # With python -m pkg, spawn re-imports by __spec__.name, so __spec__ is cleared to force the __file__ path branch
            saved_main_spec = getattr(main_module, "__spec__", _UNSET)
            main_module.__spec__ = None
        try:
            os.environ.update(child_env)
            for k in removed:
                os.environ.pop(k, None)
            proc.start()
        except BaseException:
            # proc.start() may raise OSError before finally; close queue pipes here (fd leak)
            try:
                result_queue.cancel_join_thread()
                result_queue.close()
            except Exception:
                pass
            raise
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            if main_module is not None:
                if saved_main_file is _UNSET:
                    try:
                        delattr(main_module, "__file__")
                    except AttributeError:
                        pass
                else:
                    main_module.__file__ = saved_main_file
                if saved_main_spec is _UNSET:
                    try:
                        delattr(main_module, "__spec__")
                    except AttributeError:
                        pass
                else:
                    main_module.__spec__ = saved_main_spec

    # Bind the child to the parent lifetime when running under Unsloth (best-effort).
    try:
        from utils.process_lifetime import adopt_pid  # type: ignore

        adopt_pid(proc.pid)
    except Exception:
        pass

    stalled = threading.Event()
    # Written before stalled is set; data-phase hang retries over Xet, pre-first-byte to HTTP.
    stall_verdict: list = []
    # Inside try so a failed start_watchdog still reaps the child; stop_watchdog starts None.
    stop_watchdog = None
    result: Optional[dict] = None

    def _note_stall(message: str) -> None:
        stall_verdict.append(message)
        stalled.set()

    try:
        stop_watchdog = start_watchdog(
            repo_ids = [repo_id],
            on_stall = _note_stall,
            repo_type = repo_type,
            cache_dir = params.get("cache_dir"),
            interval = interval,
            stall_timeout = stall_timeout,
            xet_disabled = disable_xet,
            on_heartbeat = on_status,
            watch_new_partials_only = (kind == "file"),
            # A snapshot must keep measuring the whole repo; only single-file narrows.
            baseline_incomplete_blobs = baseline_partials if kind == "file" else None,
            child_pid = proc.pid,
        )
        while proc.is_alive():
            if cancel_event is not None and cancel_event.is_set():
                _terminate_process_group(proc, grace_period)
                return ("cancelled", None)
            if stalled.is_set():
                # Prefer a queued result to a kill; short get timeout since the feeder may lag.
                try:
                    result = result_queue.get(timeout = 1.0)
                    break
                except queue.Empty:
                    pass
                # Capture this child's partials before killing it so the HTTP purge is scoped: per-pid open fds first,
                # then post-baseline partials, else None for the coarser mtime guard
                owned = (
                    _child_open_repo_partials(proc.pid, repo_type, [repo_id], params.get("cache_dir"))
                    if proc.pid
                    else None
                )
                child_open = set(owned) if owned else set()
                needs_inference = not owned and baseline_partials is not None
                if needs_inference:
                    # Kill before inferring: asking first subtracts our own held partial.
                    _terminate_process_group(proc, grace_period)
                if needs_inference:
                    # None (no psutil or /proc) or an empty set (child stalled before opening any partial): try the post-baseline diff before giving up on scope
                    current = set(
                        _active_incomplete_blob_sizes(repo_type, repo_id, params.get("cache_dir"))
                    )
                    inferred = current - baseline_partials
                    # Post-baseline partials may be a sibling's; live-writer names are dropped only
                    # if every process was seen or the cache is private, else none inferred.
                    _reset_live_writer_walk_record()
                    writer_paths = _partial_paths_with_a_live_writer()
                    trustworthy = writer_paths is not None and _process_walk_sees_every_writer(
                        params.get("cache_dir")
                    ) and (
                        _live_writer_walk_was_complete()
                        or (
                            _cache_is_private_to_this_user(
                                params.get("cache_dir"),
                                repo_type = repo_type,
                                repo_id = repo_id,
                            )
                            # Cache privacy only excludes other UIDs, so an unreadable own-UID
                            # process must still void inference or a live download gets unlinked.
                            and not _live_writer_walk_missed_our_own_uid()
                        )
                    )
                    if not trustworthy:
                        inferred = set()
                    else:
                        # Writers in other repos say nothing about a same-etag partial here.
                        writers = _live_writer_names_for_repo(
                            writer_paths, repo_type, repo_id, params.get("cache_dir"),
                        )
                        inferred -= writers - child_open
                    owned = inferred
                # Empty set purges nothing; None (unscoped) keeps mtime and partner guards
                params["_owned_incomplete_blobs"] = owned or None
                if not needs_inference:
                    _terminate_process_group(proc, grace_period)
                return ("stall", stall_verdict[0] if stall_verdict else "")
            try:
                result = result_queue.get(timeout = _POLL_INTERVAL)
                break
            except queue.Empty:
                continue
        else:
            # Short get timeout, not get_nowait(): child may exit before its feeder flushes
            try:
                result = result_queue.get(timeout = 1.0)
            except queue.Empty:
                result = None
    finally:
        if stop_watchdog is not None:
            stop_watchdog.set()
        proc.join(timeout = grace_period)
        # No loop exit may leak the child; _terminate_process_group is idempotent, so a redundant call is a no-op
        if proc.is_alive():
            _terminate_process_group(proc, grace_period)
        # Release the queue's pipe fds now rather than at GC; cancel the feeder before close, since a killed child has nothing to flush
        try:
            result_queue.cancel_join_thread()
            result_queue.close()
        except Exception:
            pass

    if result is None:
        # Native hf_xet crash (no result), not an exception; other transport may still succeed.
        return (
            "crashed",
            f"download process for '{repo_id}' exited "
            f"(code={proc.exitcode}) without a result",
        )
    if result.get("ok"):
        return ("ok", result["path"])
    message = result.get("error") or "unknown download error"
    if result.get("retryable"):
        return ("retryable_error", message)
    return ("error", message)


def _intact_subset(
    snapshot_dir: Path, *, repo_type: str, allow_patterns: Any, ignore_patterns: Any,
) -> bool:
    """No requested symlink dangles, all exact-named files exist; excluded weights ignored"""
    return (
        not snapshot_has_requested_broken_symlinks(
            snapshot_dir, allow_patterns = allow_patterns, ignore_patterns = ignore_patterns,
            repo_type = repo_type,
        )
        and requested_named_files_present(
            snapshot_dir, allow_patterns = allow_patterns, ignore_patterns = ignore_patterns
        )
    )


def _is_default_load_weight_file(name: str) -> bool:
    """Only safetensors or bin count as a default-load weight; a cached gguf must not satisfy the check, or the missing safetensors is fetched over un-killable Xet."""
    return _is_loadable_weight_file(name) and name.endswith((".safetensors", ".bin"))


# Default root weight names only (incl. numbered shards); variants, adapters, gguf must not match
_CANONICAL_ROOT_MODEL_WEIGHT_RE = re.compile(
    r"^(?:model|pytorch_model)(?:-\d{5}-of-\d{5})?\.(?:safetensors|bin)$"
)

# Canonical component weight a plain pipeline load reads; variant-named (fp16) weights are excluded
_CANONICAL_COMPONENT_WEIGHT_RE = re.compile(
    r"^(?:diffusion_pytorch_model|model|pytorch_model)(?:-\d{5}-of-\d{5})?\.(?:safetensors|bin)$"
)

# Single-file TF/Flax root weight only; a sharded set is judged via its index, not a lone shard
_CANONICAL_ROOT_TF_FLAX_WEIGHT_RE = re.compile(r"^(?:tf_model\.h5|flax_model\.msgpack)$")

_TF_FLAX_WEIGHT_INDEX_NAMES = ("tf_model.h5.index.json", "flax_model.msgpack.index.json")


def _pytorch_root_weight_formats_ignored(ignore_patterns: Any) -> bool:
    """True when the ignore filter drops both model.safetensors and pytorch_model.bin (the from_tf / from_flax case), so
    the TF or Flax weight counts as readable; never true for a normal load."""
    return not _filter_paths(
        ["model.safetensors", "pytorch_model.bin"], None, ignore_patterns
    )

# Checkpoint subdirs (checkpoint-500/) are never diffusers components; must not mask missing weights
_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint[-_]\d+$")


def _diffusers_active_component_dirs(specs: dict) -> set:
    """Active: [library, class] specs with both entries non-null; [null, null] is disabled"""
    active: set = set()
    for name, spec in specs.items():
        if (
            isinstance(spec, (list, tuple)) and len(spec) >= 2
            and spec[0] is not None and spec[1] is not None
        ):
            active.add(name)
    return active


def _is_weightless_component(names: list) -> bool:
    """True for a weightless component (scheduler, tokenizer, feature extractor) with a *_config.json or tokenizer
    sidecar; a dir with no config.json, weight or sidecar is an incomplete model."""
    return any(
        n.endswith("_config.json")
        or n.startswith("tokenizer")
        or n in ("preprocessor_config.json", "special_tokens_map.json", "merges.txt", "vocab.json")
        for n in names
    )


# Weightless component classes (Scheduler, Tokenizer, Processor) matched by substring, not models
_WEIGHTLESS_COMPONENT_CLASS_RE = re.compile(
    r"Scheduler|Tokenizer|FeatureExtractor|ImageProcessor|Processor"
)


def _component_requires_weight(spec: Any, names: list) -> bool:
    """True if no config.json or readable weight, unless the declared model_index.json class needs
    none (scheduler/tokenizer); a lone sidecar fails; name heuristic only if class unknown"""
    cls = (
        spec[1]
        if isinstance(spec, (list, tuple)) and len(spec) >= 2 and isinstance(spec[1], str)
        else None
    )
    if cls is not None:
        return not bool(_WEIGHTLESS_COMPONENT_CLASS_RE.search(cls))
    return not _is_weightless_component(names)


def _diffusers_component_weights_complete(
    snapshot_dir: Path, *, variant: Optional[str], ignore_patterns: Any = None,
) -> bool:
    """True only if each declared active component has a readable weight of the read format (sidecar-only components
    excepted); root and subtree checkpoint weights do not count; malformed model_index.json fails open; variants
    accept canonical component weights"""
    specs = _diffusers_declared_component_specs(snapshot_dir)
    declared = set(specs) if specs else None
    active = _diffusers_active_component_dirs(specs) if specs else None
    # Variant weight = canonical base + variant token, so sidecars like adapter_model.fp16 don't count
    variant_weight_re = (
        re.compile(
            rf"^(?:diffusion_pytorch_model|model|pytorch_model)\.{re.escape(variant)}"
            rf"(?:-\d{{5}}-of-\d{{5}})?\.(?:safetensors|bin)$"
        )
        if variant else None
    )
    per_comp_canon: dict = {}
    per_comp_variant: dict = {}
    try:
        for entry in snapshot_dir.rglob("*"):
            name = entry.name
            is_index = _is_canonical_component_shard_index(name)
            if not is_index and not _is_default_load_weight_file(name):
                continue
            try:
                if not entry.is_file():
                    continue
                rel = entry.relative_to(snapshot_dir).as_posix()
            except (OSError, ValueError):
                continue
            parts = rel.split("/")
            if len(parts) != 2:
                continue  # only a weight AT the component root counts (not a root file nor a nested
                # descendant such as unet/old/diffusion_pytorch_model.safetensors, which diffusers does
                # not read and which must not mask a missing top-level unet/diffusion_pytorch_model.*)
            comp = parts[0]
            if declared is not None and comp not in declared:
                continue  # an UNDECLARED subtree the load does not read
            if _CHECKPOINT_DIR_RE.match(comp):
                continue  # a training-checkpoint subtree, not a component
            if is_index:
                # Component shard index proves a readable weight even for odd shard names; probes its own base
                tok = _index_variant_token(name)
                probe = _component_index_weight_probe(name, comp)
                if probe is None:
                    continue
                if tok is None:
                    # Canonical component index: under a variant load accept only when complete; plain loads record it
                    if variant is not None and not _weight_shard_index_complete(entry):
                        continue
                    per_comp_canon.setdefault(comp, []).append(probe)
                elif tok == variant:
                    per_comp_variant.setdefault(comp, []).append(probe)
                continue
            if variant_weight_re is not None and variant_weight_re.match(name):
                per_comp_variant.setdefault(comp, []).append(rel)
            elif _CANONICAL_COMPONENT_WEIGHT_RE.match(name):
                per_comp_canon.setdefault(comp, []).append(rel)
    except OSError:
        return False

    def _has_canon(comp: str) -> bool:
        return bool(_filter_paths(per_comp_canon.get(comp, []), None, ignore_patterns))

    def _has_variant(comp: str) -> bool:
        return bool(_filter_paths(per_comp_variant.get(comp, []), None, ignore_patterns))

    def _has_read_weight(comp: str) -> bool:
        # variant load falls back to a component's canonical weight when it ships no variant file
        return _has_variant(comp) or _has_canon(comp) if variant else _has_canon(comp)

    if active is not None:
        for comp in active:
            comp_dir = snapshot_dir / comp
            try:
                names = [e.name for e in comp_dir.iterdir()] if comp_dir.is_dir() else []
            except OSError:
                names = []
            if not names:
                return False  # a declared active component was never materialised
            if "config.json" in names:  # a model-style component MUST hold a readable weight
                if not _has_read_weight(comp):
                    return False
            elif not _has_read_weight(comp) and _component_requires_weight(specs.get(comp), names):
                # No config.json and no readable weight: an incomplete model component (weight would
                # fetch over un-killable Xet); weightless scheduler/tokenizer/feature_extractor are
                # exempt by DECLARED class when known, so a stray-sidecar model cannot pass.
                return False
    # Floor: some component must hold a READ-format weight; rejects variant-only or config-only snapshots
    if variant:
        return any(_has_variant(c) for c in (declared or per_comp_variant))
    return any(_has_canon(c) for c in (declared or per_comp_canon))


def _has_diffusers_component_weight(snapshot_dir: Path, *, ignore_patterns: Any = None) -> bool:
    """Plain (non-variant) diffusers pipeline warm completeness check; the logic lives in _diffusers_component_weights_complete."""
    return _diffusers_component_weights_complete(
        snapshot_dir, variant = None, ignore_patterns = ignore_patterns
    )


def _root_model_has_weight(snapshot_dir: Path, *, ignore_patterns: Any = None) -> bool:
    """Canonical root weight (single or numbered shard) or diffusers component weight only; a subtree checkpoint must
    not count, else root weights get fetched over un-killable Xet; ignore filter applied."""
    try:
        is_diffusers = (snapshot_dir / "model_index.json").is_file()
    except OSError:
        is_diffusers = False
    if is_diffusers:
        return _has_diffusers_component_weight(snapshot_dir, ignore_patterns = ignore_patterns)
    rels: list = []
    tf_flax_rels: list = []
    index_probes: set = set()
    try:
        for entry in snapshot_dir.iterdir():
            name = entry.name
            try:
                if not entry.is_file():
                    continue
            except OSError:
                continue
            if _CANONICAL_ROOT_MODEL_WEIGHT_RE.match(name):
                rels.append(name)  # canonical model / pytorch_model (single or shard)
            elif _is_canonical_weight_shard_index(name):
                # Sharded model enumerated via its root index is recorded: shard names may be non-standard
                index_probes.add(_index_weight_probe(name))
            elif _CANONICAL_ROOT_TF_FLAX_WEIGHT_RE.match(name):
                tf_flax_rels.append(name)  # TF/Flax root weight (from_tf / from_flax)
    except OSError:
        return False
    if _filter_paths(rels, None, ignore_patterns):
        return True
    # Root shard index of a kept format proves a readable weight even for non-standard shard names
    if any(_read_format_kept(probe, ignore_patterns) for probe in index_probes):
        return True
    # Under from_tf/from_flax (PyTorch ignored) count a single TF/Flax weight or a complete sharded set
    if _pytorch_root_weight_formats_ignored(ignore_patterns):
        if tf_flax_rels and _filter_paths(tf_flax_rels, None, ignore_patterns):
            return True
        for index_name in _TF_FLAX_WEIGHT_INDEX_NAMES:
            index_path = snapshot_dir / index_name
            try:
                if index_path.is_file() and _weight_shard_index_complete(index_path):
                    return True
            except OSError:
                continue
    return False


def _root_has_variant_weight(
    snapshot_dir: Path, variant: str, *, ignore_patterns: Any = None
) -> bool:
    """Root variant weight (model.<variant>.safetensors or .<variant>- shards) or a root variant shard index counts, so
    non-standard shard names are not false-rejected; PEFT, non-canonical bases and non-model variants do not; ignore
    filter applied."""
    infix_dot = f".{variant}."
    infix_dash = f".{variant}-"
    rels: list = []
    index_probes: set = set()
    try:
        for entry in snapshot_dir.iterdir():
            name = entry.name
            if infix_dot not in name and infix_dash not in name:
                continue  # not the requested variant token
            try:
                if not entry.is_file():
                    continue
            except OSError:
                continue
            if _ROOT_MODEL_VARIANT_WEIGHT_RE.match(name):
                rels.append(name)  # canonical model / pytorch_model variant weight (single or shard)
            elif _ROOT_MODEL_SHARD_INDEX_RE.match(name):
                # Sharded variant enumerated via its root index is recorded: shard names may be non-standard
                index_probes.add(_index_weight_probe(name, variant))
    except OSError:
        return False
    if _filter_paths(rels, None, ignore_patterns):
        return True
    # Root variant shard index proves a readable weight even for odd shard names (completeness separate).
    return any(_read_format_kept(probe, ignore_patterns) for probe in index_probes)


def _has_diffusers_component_variant_weight(
    snapshot_dir: Path, variant: str, *, ignore_patterns: Any = None
) -> bool:
    """Diffusers variant completeness check; variant weights live in component subfolders, so a root-only check would false-reject them."""
    return _diffusers_component_weights_complete(
        snapshot_dir, variant = variant, ignore_patterns = ignore_patterns
    )


def _root_model_has_variant_weight(
    snapshot_dir: Path, variant: str, *, ignore_patterns: Any = None
) -> bool:
    """Unpatterned variant check: a root variant weight, or for diffusers a component-subfolder variant weight, since diffusers variants live in subfolders."""
    try:
        is_diffusers = (snapshot_dir / "model_index.json").is_file()
    except OSError:
        is_diffusers = False
    if is_diffusers:
        return _has_diffusers_component_variant_weight(
            snapshot_dir, variant, ignore_patterns = ignore_patterns
        )
    return _root_has_variant_weight(snapshot_dir, variant, ignore_patterns = ignore_patterns)


# Either-format pairs are one group (any one satisfies it); distinct logical weights stay separate
_EITHER_FORMAT_WEIGHT_RE = re.compile(
    r"^(model|pytorch_model|adapter_model)(?:\.([^.]+))?\.(?:safetensors|bin)$"
)


def _exact_weight_logical(base: str) -> Any:
    """model/pytorch_model share a key; adapter_model.* grouped; sharded/other names required"""
    m = _EITHER_FORMAT_WEIGHT_RE.match(base)
    if m is None:
        return base
    stem, variant = m.group(1), m.group(2)
    logical = "adapter_model" if stem == "adapter_model" else "root_model"
    return (logical, variant)


def _requested_exact_files_present_grouped(
    snapshot_dir: Path, *, allow_patterns: Any, ignore_patterns: Any,
) -> bool:
    """A missing exact-named requested file fails; interchangeable weights need any one of the group, distinct logical
    files each. Globs and unpatterned requests always pass."""
    allow = _as_pattern_list(allow_patterns)
    ignore = _as_pattern_list(ignore_patterns)
    if not allow or any(not isinstance(p, str) or _has_glob(p) for p in allow):
        return True
    requested = _filter_paths(allow, None, ignore)
    if not requested:
        return True  # ignore filter dropped every named file -> nothing to require
    try:
        present = {
            entry.relative_to(snapshot_dir).as_posix()
            for entry in snapshot_dir.rglob("*")
            if entry.is_file()
        }
    except OSError:
        return True  # cannot enumerate -> do not reject on an unreadable dir
    groups: "dict[tuple[str, Any], list[str]]" = {}
    for rel in requested:
        parent, base = rel.rsplit("/", 1) if "/" in rel else ("", rel)
        logical = _exact_weight_logical(base)
        groups.setdefault((parent, logical), []).append(rel)
    return all(
        any(candidate in present for candidate in candidates) for candidates in groups.values()
    )


def _has_selected_weight(
    snapshot_dir: Path, *, allow_patterns: Any, ignore_patterns: Any,
) -> bool:
    """True if a loadable weight the allow/ignore filters select exists, so a stale out-of-scope weight cannot satisfy a patterned request."""
    weights: list = []
    try:
        for entry in snapshot_dir.rglob("*"):
            if not _is_loadable_weight_file(entry.name):
                continue
            try:
                if entry.is_file():
                    weights.append(entry.relative_to(snapshot_dir).as_posix())
            except (OSError, ValueError):
                continue
    except OSError:
        return False
    return bool(_filter_paths(weights, allow_patterns, ignore_patterns))


def _has_selected_variant_weight(
    snapshot_dir: Path, *, allow_patterns: Any, ignore_patterns: Any, variant: str,
) -> bool:
    """True if a selected variant-token weight exists; a canonical-only partial is retried over HTTP instead of fetching the variant over un-killable Xet."""
    infix_dot = f".{variant}."
    infix_dash = f".{variant}-"
    weights: list = []
    try:
        for entry in snapshot_dir.rglob("*"):
            name = entry.name
            if not _is_loadable_weight_file(name):
                continue
            if infix_dot not in name and infix_dash not in name:
                continue
            try:
                if entry.is_file():
                    weights.append(entry.relative_to(snapshot_dir).as_posix())
            except (OSError, ValueError):
                continue
    except OSError:
        return False
    return bool(_filter_paths(weights, allow_patterns, ignore_patterns))


def _patterns_are_exact_names(patterns: Any) -> bool:
    """True only for a non-empty list of exact filenames; None or globs need the Hub manifest."""
    patterns = _as_pattern_list(patterns)
    if patterns is None:
        return False
    if not patterns:
        return True  # selects nothing -> nothing to fetch
    return all(isinstance(p, str) and not _has_glob(p) for p in patterns)


def _request_selects_canonical_root_shards(allow_patterns: Any, ignore_patterns: Any) -> bool:
    """Rejecting out-of-scope root shard sets breaks complete downloads with DownloadStallError"""
    probes = ["model-00001-of-00002.safetensors", "pytorch_model-00001-of-00002.bin"]
    return bool(_filter_paths(probes, allow_patterns, ignore_patterns))


def _request_selects_root_variant_weight(
    allow_patterns: Any, ignore_patterns: Any, variant: str,
) -> bool:
    """Stale root variant shards are out of scope; gate must not reject in-scope downloads"""
    probes = [
        f"model.{variant}.safetensors", f"model.{variant}-00001-of-00002.safetensors",
        f"pytorch_model.{variant}.bin", f"pytorch_model.{variant}-00001-of-00002.bin",
    ]
    return bool(_filter_paths(probes, allow_patterns, ignore_patterns))


def _cache_can_skip_download(
    snapshot_dir: Path, *, repo_type: str, allow_patterns: Any, ignore_patterns: Any,
    variant: Optional[str] = None,
) -> bool:
    """Strict pre-download skip: a false True lets a missing weight be fetched over un-killable Xet; only
    snapshot_dir_is_complete skips weight-bearing requests, variants/diffusers/patterns/sharded-without-index spawn
    the child; weightless requests need an intact exact-named subset."""
    if repo_type in (None, "model") and request_can_include_weights(allow_patterns, ignore_patterns):
        # Variant load reads variant-named weights the canonical gate skips, so defer to the child
        if variant:
            return False
        # Sentence-transformers subfolder weight (e.g. 2_Dense) is unchecked by the root gate; defer to child
        if _sentence_transformers_subfolder_incomplete(
            snapshot_dir, prefer_safetensors = True, ignore_patterns = ignore_patterns, strict = True
        ):
            return False
        # Bin-only cache defers under prefer_safetensors, since safetensors can't be proven locally
        return snapshot_dir_is_complete(
            snapshot_dir, allow_patterns = allow_patterns, ignore_patterns = ignore_patterns,
            prefer_safetensors = True,
        )
    # Weightless / non-model: skip only for an intact exact-named subset; None / glob defers to the child.
    if not _patterns_are_exact_names(allow_patterns):
        return False
    return _intact_subset(
        snapshot_dir, repo_type = repo_type, allow_patterns = allow_patterns,
        ignore_patterns = ignore_patterns,
    )


def _has_readable_weight(
    snapshot_dir: Path, *, allow_patterns: Any, ignore_patterns: Any, variant: Optional[str],
) -> bool:
    """Invariant A: read weight must exist after ignore filter; unpatterned needs root (variant)
    weight, plain also a diffusers component, not stray subfolders; patterned a selected one."""
    if variant:
        if allow_patterns is None:
            return _root_model_has_variant_weight(
                snapshot_dir, variant, ignore_patterns = ignore_patterns
            )
        return _has_selected_variant_weight(
            snapshot_dir, allow_patterns = allow_patterns,
            ignore_patterns = ignore_patterns, variant = variant,
        )
    if allow_patterns is None:
        return _root_model_has_weight(snapshot_dir, ignore_patterns = ignore_patterns)
    return _has_selected_weight(
        snapshot_dir, allow_patterns = allow_patterns, ignore_patterns = ignore_patterns
    )


def _readable_shard_set_incomplete(
    snapshot_dir: Path, *, allow_patterns: Any, ignore_patterns: Any, variant: Optional[str],
) -> bool:
    """Invariant B: in-scope shards+index complete, else retried; diffusers: components only."""
    try:
        is_diffusers = (snapshot_dir / "model_index.json").is_file()
    except OSError:
        is_diffusers = False
    if _patterns_are_exact_names(allow_patterns):
        # Exact-named requests defer to exact-file check; a lone shard is not judged by its unrequested index
        return False
    if variant:
        if not is_diffusers and (
            allow_patterns is None
            or _request_selects_root_variant_weight(allow_patterns, ignore_patterns, variant)
        ):
            # Root-shard check only for non-diffusers variant loads; diffusers variant weights are per component
            if _has_incomplete_variant_root_shards(
                snapshot_dir, variant, ignore_patterns = ignore_patterns
            ):
                return True
        if allow_patterns is not None:
            if _selected_shard_index_incomplete(
                snapshot_dir, allow_patterns = allow_patterns,
                ignore_patterns = ignore_patterns, variant = variant,
            ):
                return True
        elif is_diffusers and _diffusers_component_shards_incomplete(
            snapshot_dir, variant = variant, ignore_patterns = ignore_patterns
        ):
            # Unpatterned variant: a component variant shard index must be complete; root check covers root only
            return True
        return False
    if allow_patterns is None:
        if not is_diffusers and _has_incomplete_canonical_root_shards(
            snapshot_dir, ignore_patterns = ignore_patterns
        ):
            # Non-diffusers root model loads only: a diffusers stale root index is left to the component check
            return True
        if is_diffusers and _diffusers_component_shards_incomplete(
            snapshot_dir, variant = None, ignore_patterns = ignore_patterns
        ):
            # Unpatterned plain diffusers: incomplete component shard index is not covered by root-shard check
            return True
        return False
    if not is_diffusers and _request_selects_canonical_root_shards(
        allow_patterns, ignore_patterns
    ) and _has_incomplete_canonical_root_shards(snapshot_dir, ignore_patterns = ignore_patterns):
        # Non-diffusers only: pipelines never read root shards, so a stale root index must not reject it
        return True
    return _selected_shard_index_incomplete(
        snapshot_dir, allow_patterns = allow_patterns,
        ignore_patterns = ignore_patterns, variant = None,
    )


def _selected_readable_weight_complete(
    snapshot_dir: Path, *, allow_patterns: Any, ignore_patterns: Any, variant: Optional[str],
) -> bool:
    """Accepts only with a readable weight (Invariant A) and complete in-scope shards (Invariant B),
    same filter; stray partials neither mask a hang nor cause a false DownloadStallError."""
    if not _has_readable_weight(
        snapshot_dir, allow_patterns = allow_patterns,
        ignore_patterns = ignore_patterns, variant = variant,
    ):
        return False
    if _readable_shard_set_incomplete(
        snapshot_dir, allow_patterns = allow_patterns,
        ignore_patterns = ignore_patterns, variant = variant,
    ):
        return False
    return True


def _download_result_usable(
    snapshot_dir: Path, *, repo_type: str, allow_patterns: Any, ignore_patterns: Any,
    variant: Optional[str] = None,
) -> bool:
    """Post-download check, lenient by design: snapshot_download already compares the manifest, so only positive
    breakage fails (dangling requested symlink, missing exact-named file, incomplete readable weight); a transient
    metadata error can yield a stale cache."""
    if snapshot_has_requested_broken_symlinks(
        snapshot_dir, allow_patterns = allow_patterns, ignore_patterns = ignore_patterns,
        repo_type = repo_type,
    ):
        return False
    if not _requested_exact_files_present_grouped(
        snapshot_dir, allow_patterns = allow_patterns, ignore_patterns = ignore_patterns
    ):
        return False
    if repo_type in (None, "model") and request_can_include_weights(allow_patterns, ignore_patterns):
        if not _selected_readable_weight_complete(
            snapshot_dir, allow_patterns = allow_patterns,
            ignore_patterns = ignore_patterns, variant = variant,
        ):
            return False
        # Missing known weighted subfolder module (2_Dense) rejects, retrying over HTTP; unknown modules pass
        if _sentence_transformers_subfolder_incomplete(
            snapshot_dir, prefer_safetensors = False, ignore_patterns = ignore_patterns, strict = False
        ):
            return False
    return True


def _snapshot_payload_incomplete(
    payload: Any, *, repo_type: str, allow_patterns: Any, ignore_patterns: Any,
    variant: Optional[str] = None,
) -> bool:
    """True only for a real existing snapshot dir that fails _download_result_usable; non-path payloads (test mocks) are trusted."""
    try:
        path = Path(payload)
    except (TypeError, ValueError, OSError):
        return False  # non-path payload (test sentinel) or invalid path -> trust it
    try:
        if not path.is_dir():
            return False
    except OSError:
        return False
    return not _download_result_usable(
        path, repo_type = repo_type, allow_patterns = allow_patterns,
        ignore_patterns = ignore_patterns, variant = variant,
    )


def _wait_before_http_retry(cancel_event: Optional[threading.Event]) -> None:
    """Backs off between HTTP children so a shedding CDN is not hit again at once; a cancel during the wait raises immediately instead of starting another child."""
    delay = _http_retry_backoff()
    if cancel_event is None:
        time.sleep(delay)
        return
    if cancel_event.wait(delay):
        raise RuntimeError("Cancelled")


def _download_with_xet_fallback(
    *,
    repo_id: str,
    label: str,
    kind: str,
    params: dict,
    token: Optional[str],
    repo_type: str,
    cancel_event: Optional[threading.Event],
    stall_timeout: Optional[float],
    interval: Optional[float],
    grace_period: float,
    on_status: Optional[Callable[[str], None]],
    prepare_for_http_fn: Optional[Callable[[str, str], None]],
    variant: Optional[str] = None,
) -> str:
    """Xet first, HTTP last: Xet gets xet_attempts() children, spent only on DATA-phase stalls, other Xet failures flip
    to HTTP; HTTP gets http_attempts() children on transient faults or crashes since a degraded CDN fails both rungs;
    a stall on HTTP raises at once."""
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Cancelled")

    cache_dir = params.get("cache_dir")
    # xet_force_disabled() is read under _SPAWN_ENV_LOCK so peer spawn-time HF_HUB_DISABLE_XET is ignored
    with _SPAWN_ENV_LOCK:
        disable_xet = xet_force_disabled()
    # A user disable is an env var the fallback inherits; a health demotion is internal to this module
    xet_disabled_by_user = disable_xet

    # Skip a known-doomed Xet attempt (low RAM, unreachable CAS, recent failures) to avoid a stall
    if not disable_xet:
        health = _xet_health_or_none()
        if health is not None and not health.use_xet:
            logger.info("Starting '%s' on HTTP instead of Xet: %s", label, health.reason)
            _safe_status(on_status, f"{label}: using HTTP ({health.reason})")
            disable_xet = True
    started_on_xet = not disable_xet
    # Xet children this download may spend before HTTP, and how many it has spent.
    xet_budget = xet_attempts() if started_on_xet else 0
    xet_used = 0
    http_budget = http_attempts()
    http_used = 0
    # The caller's own force_download is restored only once the forced partial is provably gone
    caller_force_download = params.get("force_download", False)
    forced_clean_redownload = False
    # Purge once at the Xet->HTTP transition: repeats would spare the fresh partial and force restarts
    http_prepared = False
    # Report health once per download: charging both attempts would demote after a single bad download
    pending_xet_failure: Optional[str] = None
    # A stall is charged on any exit; a fault or crash needs HTTP success to prove it was Xet
    pending_needs_http_success = False

    def _flush_pending_failure() -> None:
        """Report a deferred Xet failure on the way out of the ladder (exactly once)."""
        nonlocal pending_xet_failure
        if pending_xet_failure is not None:
            _record_xet_outcome(False, pending_xet_failure)
            pending_xet_failure = None

    def _hold_unproven_xet_failure(reason: str) -> None:
        """A stall is proven locally, a fault only after HTTP succeeds; keep the held stall."""
        nonlocal pending_xet_failure, pending_needs_http_success
        if pending_xet_failure is None:
            pending_xet_failure = _xet_failure_reason(reason)
            pending_needs_http_success = True

    while True:
        if disable_xet:
            http_used += 1
        else:
            xet_used += 1

        if disable_xet and not http_prepared:
            http_prepared = True
            # Purge non-HTTP partials first (own only): HTTP resume corrupts a sparse Xet/hf_transfer partial
            owned_incomplete = params.pop("_owned_incomplete_blobs", None)
            try:
                if prepare_for_http_fn is None:
                    # Grace protects a live sibling's partial, so it stays longer than the 30s Xet stall trip
                    _default_prepare_for_http(
                        repo_type, repo_id, cache_dir = cache_dir,
                        active_grace = max(stall_timeout or 0.0, DEFAULT_HTTP_STALL_TIMEOUT),
                        owned_incomplete_blobs = owned_incomplete,
                    )
                else:
                    prepare_for_http_fn(repo_type, repo_id)
            except Exception as e:
                logger.debug("prepare_for_http failed for %s: %s", repo_id, e)
            # An uncleared unsafe partial corrupts an HTTP resume, so try a blob-scoped clear before
            # the repo-wide force (a spared partial cost every completed shard, #9094); gate on the
            # tri-state check since has_active_incomplete_blobs swallows OSError; only positive
            # clean confirmation skips.
            if not _no_incomplete_blobs_confirmed(repo_type, repo_id, cache_dir):
                survivors = _clear_unsafe_partials_for_http(
                    repo_type, repo_id, cache_dir = cache_dir,
                    active_grace = max(stall_timeout or 0.0, DEFAULT_HTTP_STALL_TIMEOUT),
                    owned_incomplete_blobs = owned_incomplete,
                )
                # Only absence counts as clear: an unreadable cache (None) is not clear; dangling links read active
                cleared = (
                    survivors is not None
                    and not survivors
                    and _no_incomplete_blobs_confirmed(repo_type, repo_id, cache_dir)
                )
                if cleared:
                    logger.info(
                        "Unsafe partial for '%s' cleared; re-fetching only the affected file(s) "
                        "and keeping every completed one.", label
                    )
                else:
                    restart_files = (
                        kind == "snapshot"
                        and bool(survivors)
                        and all(name.endswith(INCOMPLETE_SUFFIX) for name in survivors)
                    )
                    if survivors and all(_partial_name_is_process_unique(name) for name in survivors):
                        logger.info("Another download of '%s' seems to be running (or was stopped).", label)
                    elif restart_files:
                        logger.warning(
                            "Unsafe partial for '%s' could not be cleared; fetching its file from the start "
                            "instead of an unsafe resume, and keeping every completed one.", label
                        )
                    else:
                        logger.warning(
                            "Unsafe partial for '%s' could not be cleared; forcing a clean "
                            "HTTP re-download instead of an unsafe resume.", label
                        )
                    # Unique names too: an older hub would append to a shared-name partial that appears meanwhile
                    params = {**params, "_restart_partials" if restart_files else "force_download": True}
                    forced_clean_redownload = True
        elif disable_xet:
            # Re-check before each HTTP child; the force is released only when no *.incomplete file remains
            present = _incomplete_partial_names(repo_type, repo_id, cache_dir)
            if forced_clean_redownload:
                if present is not None and not present:
                    forced_clean_redownload = False
                    params = {**params, "force_download": caller_force_download, "_restart_partials": False}
                else:
                    logger.debug(
                        "Keeping the clean re-download for '%s': %s",
                        label,
                        "cache not inspectable" if present is None
                        else f"{len(present)} partial(s) still present",
                    )
            elif present:
                # An uninspectable cache leaves the guard as it was; no forced re-download without positive proof
                logger.warning(
                    "Partial for '%s' appeared after the guard was released; fetching its file from the "
                    "start instead of an unsafe resume.", label
                )
                forced_clean_redownload = True
                params = {**params, "_restart_partials" if kind == "snapshot" else "force_download": True}

        kind_result, payload = _run_download_attempt(
            repo_id,
            kind = kind,
            params = params,
            token = token,
            repo_type = repo_type,
            disable_xet = disable_xet,
            cancel_event = cancel_event,
            stall_timeout = stall_timeout,
            interval = interval,
            grace_period = grace_period,
            on_status = on_status,
        )

        # Incomplete snapshot on ok is FAILURE; classify before cancel, or cancel would purge.
        incomplete_snapshot = kind_result == "ok" and kind == "snapshot" and (
            _snapshot_payload_incomplete(
                payload,
                repo_type = repo_type,
                allow_patterns = params.get("allow_patterns"),
                ignore_patterns = params.get("ignore_patterns"),
                variant = variant,
            )
        )

        # Cancel wins over every FAILURE verdict (per-branch precedence let a cancel report the
        # download's own error or purge); a genuine success is exempt since its bytes are on disk.
        if (
            (kind_result != "ok" or incomplete_snapshot)
            and cancel_event is not None
            and cancel_event.is_set()
        ):
            # The user's decision says nothing about this machine's Xet health.
            pending_xet_failure = None
            raise RuntimeError("Cancelled")

        if kind_result == "ok":
            if incomplete_snapshot:
                # Never load an incomplete snapshot dir in-process (HF may return one offline); retry over HTTP
                if not disable_xet:
                    logger.warning(
                        "Download for '%s' returned an incomplete snapshot -- "
                        "retrying with HF_HUB_DISABLE_XET=1", label
                    )
                    _safe_status(on_status, f"{label}: incomplete snapshot, retrying over HTTP")
                    # Hold a short snapshot as unproven: a transport symptom, not evidence against this machine's Xet
                    _hold_unproven_xet_failure("Xet returned an incomplete snapshot")
                    disable_xet = True
                    continue
                # If both rungs fall short, an unproven reason is dropped; a watchdog-proven stall is still charged
                if pending_needs_http_success:
                    pending_xet_failure = None
                _flush_pending_failure()
                raise DownloadStallError(
                    f"Download for '{label}' returned an incomplete snapshot even with "
                    f"HF_HUB_DISABLE_XET=1 -- missing files, check your network connection"
                )
            if started_on_xet and not disable_xet:
                # Completed on its starting transport (Xet works here), so an earlier recovered stall is dropped.
                pending_xet_failure = None
                _record_xet_outcome(True)
            elif started_on_xet:
                # HTTP finished what Xet could not, so the held failure is now evidence. Charge it.
                _flush_pending_failure()
            return payload  # type: ignore[return-value]
        if kind_result == "cancelled":
            # The user's decision says nothing about this machine's Xet health.
            pending_xet_failure = None
            raise RuntimeError("Cancelled")
        if kind_result == "error":
            # Deterministic error fails on both transports; an earlier stall is still reported before the raise
            if pending_needs_http_success:
                pending_xet_failure = None
            _flush_pending_failure()
            # Keep unrecognized errors inside the guard (issue 1122); scope by why Xet is off, not if used
            if disable_xet and not xet_disabled_by_user:
                type_name = payload.split(":", 1)[0].strip() if ":" in (payload or "") else ""
                if _resolve_exception_class(type_name) is None:
                    raise DownloadTransportError(payload)
            _raise_child_error(payload)
        if kind_result == "retryable_error":
            # Transient transport fault: switch to HTTP, then surface as stall-class error, not bare RuntimeError
            if not disable_xet:
                logger.warning(
                    "Download for '%s' hit a transient Xet transport error -- retrying "
                    "with HF_HUB_DISABLE_XET=1: %s", label, payload
                )
                _safe_status(on_status, f"{label}: transient Xet error, retrying over HTTP")
                # Held, not recorded: a transient fault counts against this machine's Xet only if HTTP then succeeds
                _hold_unproven_xet_failure("transient Xet transport error")
                disable_xet = True
                continue
            if http_used < http_budget:
                logger.warning(
                    "Download for '%s' hit a transient error on HTTP -- retrying "
                    "(attempt %d of %d): %s", label, http_used + 1, http_budget, payload
                )
                _safe_status(
                    on_status,
                    f"{label}: transient HTTP error, retrying "
                    f"(attempt {http_used + 1} of {http_budget})",
                )
                # Same fault on HTTP is a shared incident, not Xet-specific: drop held reason; proven stalls stay
                if pending_needs_http_success:
                    pending_xet_failure = None
                    pending_needs_http_success = False
                _wait_before_http_retry(cancel_event)
                continue
            # Same fault on both rungs is no evidence against Xet: drop unproven reason; a proven stall stays
            if pending_needs_http_success:
                pending_xet_failure = None
            _flush_pending_failure()
            raise DownloadTransportError(payload)
        if kind_result == "crashed":
            # Process-level crash with no captured exception: HTTP may still succeed, so retry once.
            if not disable_xet:
                logger.warning(
                    "Download process for '%s' crashed without a result -- "
                    "retrying with HF_HUB_DISABLE_XET=1", label
                )
                _safe_status(on_status, f"{label}: download crashed, retrying over HTTP")
                # Held for the same reason as a transient error: only an HTTP rescue proves it was Xet.
                _hold_unproven_xet_failure("Xet download process crashed")
                disable_xet = True
                continue
            if http_used < http_budget:
                logger.warning(
                    "Download process for '%s' crashed on HTTP -- retrying (attempt %d of %d)",
                    label, http_used + 1, http_budget,
                )
                _safe_status(
                    on_status,
                    f"{label}: download crashed, retrying "
                    f"(attempt {http_used + 1} of {http_budget})",
                )
                # Crash on HTTP as well is not evidence against Xet; drop the held reason here, proven stalls stay
                if pending_needs_http_success:
                    pending_xet_failure = None
                    pending_needs_http_success = False
                _wait_before_http_retry(cancel_event)
                continue
            if pending_needs_http_success:
                pending_xet_failure = None
            _flush_pending_failure()
            raise DownloadTransportError(payload)
        # kind_result == "stall"
        if not disable_xet:
            # Another Xet child only for a DATA-phase stall while budget lasts; a cancel landing in the stall window
            # must not spawn one; pre-first-byte trips cost a full connect_timeout
            if (
                xet_used < xet_budget
                and is_data_phase_stall(payload or "")
                and not (cancel_event is not None and cancel_event.is_set())
            ):
                logger.warning(
                    "Download stalled for '%s' -- retrying on Xet (attempt %d of %d)",
                    label, xet_used + 1, xet_budget,
                )
                _safe_status(
                    on_status,
                    f"{label}: Xet stalled, retrying Xet "
                    f"(attempt {xet_used + 1} of {xet_budget})",
                )
                # Held, not recorded: if the next attempt succeeds this stall was noise.
                pending_xet_failure = _xet_failure_reason("Xet download stalled")
                pending_needs_http_success = False
                _purge_owned_partials_for_xet_retry(
                    repo_type, repo_id, cache_dir = cache_dir,
                    owned_incomplete_blobs = params.pop("_owned_incomplete_blobs", None),
                )
                continue
            logger.warning(
                "Download stalled for '%s' -- retrying with HF_HUB_DISABLE_XET=1", label
            )
            # _safe_status: a raising status hook must not abort the retry before disable_xet is set.
            _safe_status(on_status, f"{label}: Xet stalled, retrying over HTTP")
            # Xet phase over: report the earlier deferred stall if there was one, else this one.
            pending_xet_failure = pending_xet_failure or _xet_failure_reason("Xet download stalled")
            _flush_pending_failure()
            disable_xet = True
            continue
        # Silent with no file in transfer: a new process often gets an answer at once, and finished files stay. A download
        # that began on Xet has had its second process by now; a frozen transfer waited out the patient HTTP threshold.
        if (
            not xet_used
            and http_used < http_budget
            and _is_silent_hub_stall(payload or "")
            and not (cancel_event is not None and cancel_event.is_set())
        ):
            logger.warning(
                "The Hub did not answer for '%s' -- trying again (attempt %d of %d)",
                label, http_used + 1, http_budget,
            )
            _safe_status(
                on_status,
                f"{label}: no answer from the Hub, trying again (attempt {http_used + 1} of {http_budget})",
            )
            _wait_before_http_retry(cancel_event)
            continue
        # An HTTP stall says nothing about Xet; a held Xet stall still counts at the final exit
        if pending_needs_http_success:
            pending_xet_failure = None
        _flush_pending_failure()
        raise DownloadStallError(
            f"Download stalled for '{label}' even with HF_HUB_DISABLE_XET=1 "
            f"-- check your network connection"
        )


def hf_hub_download_with_xet_fallback(
    repo_id: str,
    filename: str,
    token: Optional[str] = None,
    *,
    cancel_event: Optional[threading.Event] = None,
    repo_type: Optional[str] = "model",
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    subfolder: Optional[str] = None,
    force_download: bool = False,
    local_files_only: bool = False,
    stall_timeout: Optional[float] = None,
    interval: Optional[float] = None,
    grace_period: float = DEFAULT_GRACE_PERIOD,
    on_status: Optional[Callable[[str], None]] = None,
    prepare_for_http_fn: Optional[Callable[[str, str], None]] = None,
) -> str:
    """Xet then HTTP; RuntimeError on cancel, deterministic child errors re-raised; DownloadStallError if both stall,
    DownloadTransportError (also a DownloadStallError) on transient faults; neither raised while a rung is untried;
    local_files_only=True reads cache in-process."""
    repo_type = repo_type or "model"  # HF treats None as the default model repo.
    # Expand ~ as huggingface_hub does, so the probe and the child resolve to the same location.
    if isinstance(cache_dir, (str, os.PathLike)):
        cache_dir = os.path.expanduser(os.fspath(cache_dir))
    # Honor cancellation before any probe (the short-circuits below bypass the fallback's cancel check).
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Cancelled")
    # Offline: resolve from cache. HF raises LocalEntryNotFoundError if uncached; let it propagate.
    if local_files_only:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(
            repo_id = repo_id,
            filename = filename,
            subfolder = subfolder,
            token = token,
            repo_type = repo_type,
            revision = revision,
            cache_dir = cache_dir,
            local_files_only = True,
        )
    # Cached finalized blob returns with no child unless force_download; subfolder files keyed by path
    if not force_download:
        try:
            from huggingface_hub import try_to_load_from_cache

            probe_filename = f"{subfolder}/{filename}" if subfolder else filename
            cached = try_to_load_from_cache(
                repo_id, probe_filename, repo_type = repo_type, revision = revision, cache_dir = cache_dir
            )
            if isinstance(cached, str) and os.path.exists(cached):
                return cached
        except Exception as e:
            logger.debug("Cached probe failed for %s/%s: %s", repo_id, filename, e)

    return _download_with_xet_fallback(
        repo_id = repo_id,
        label = f"{repo_id}/{filename}",
        kind = "file",
        params = {
            "repo_id": repo_id,
            "filename": filename,
            "subfolder": subfolder,
            "revision": revision,
            "cache_dir": cache_dir,
            "force_download": force_download,
        },
        token = token,
        repo_type = repo_type,
        cancel_event = cancel_event,
        stall_timeout = stall_timeout,
        interval = interval,
        grace_period = grace_period,
        on_status = on_status,
        prepare_for_http_fn = prepare_for_http_fn,
    )


# Hub sends metadata calls with timeout=None; a stall must reach the killable child, not hold the load.
DEFAULT_METADATA_TIMEOUT = 10.0
# hub's LARGE_REPO_THRESHOLD: above it repo_info siblings are not trusted.
_SIBLINGS_TRUST_LIMIT = 1000


def _hub_tree_cache_module() -> Any:
    try:
        from huggingface_hub import _tree_cache
    except ImportError:
        return None
    return _tree_cache


def _repo_commit_and_files(
    *, repo_id: str, repo_type: str, revision: Optional[str], token: Optional[str], tree_cache_files: Any,
) -> "tuple[str, list]":
    """(commit, repo file paths) from one repo_info call, plus a tree listing for an empty or huge sibling list."""
    from huggingface_hub import HfApi
    from huggingface_hub.file_download import REGEX_COMMIT_HASH
    from huggingface_hub.hf_api import RepoFile

    api = HfApi(token = token)
    rev = revision if revision is not None else "main"  # hub's DEFAULT_REVISION
    info = None
    if REGEX_COMMIT_HASH.fullmatch(rev):
        commit = rev
    else:
        info = api.repo_info(repo_id, revision = rev, repo_type = repo_type, timeout = DEFAULT_METADATA_TIMEOUT)
        commit = getattr(info, "sha", None)
        if not isinstance(commit, str) or not REGEX_COMMIT_HASH.fullmatch(commit):
            raise ValueError("repo_info returned no commit sha")
    cached = tree_cache_files(commit)
    if cached is not None:
        return commit, list(cached)
    if info is None:
        info = api.repo_info(repo_id, revision = commit, repo_type = repo_type, timeout = DEFAULT_METADATA_TIMEOUT)
    siblings = getattr(info, "siblings", None)
    if siblings and len(siblings) <= _SIBLINGS_TRUST_LIMIT:
        return commit, [s.rfilename for s in siblings]
    # Superset of what snapshot_download lists, so any skip is one the child would also make.
    files = [
        entry.path
        for entry in api.list_repo_tree(repo_id, recursive = True, revision = commit, repo_type = repo_type)
        if isinstance(entry, RepoFile)
    ]
    return commit, files


def _warm_snapshot_without_child(
    *,
    repo_id: str,
    repo_type: str,
    revision: Optional[str],
    token: Optional[str],
    allow_patterns: Any,
    ignore_patterns: Any,
    cancel_event: Optional[threading.Event],
    cached_dir: str,
) -> Optional[str]:
    """cached_dir if Hub lists nothing to fetch, else None; daemon thread can't hold exit."""
    try:
        from huggingface_hub import constants as hub_constants
        from huggingface_hub.utils import filter_repo_objects

        if getattr(hub_constants, "HF_HUB_OFFLINE", False):
            return None
    except Exception:
        return None
    snapshots_dir, cached_commit = os.path.split(cached_dir)
    if os.path.basename(snapshots_dir) != "snapshots":
        return None
    storage_folder = os.path.dirname(snapshots_dir)
    try:
        hub_tree_cache = _hub_tree_cache_module()
    except Exception:
        return None

    def _tree_cache_files(commit: str):
        if hub_tree_cache is None:
            return None
        # The child writes trees/<commit>.json when missing, so only an on-disk one keeps the dir identical.
        tree_path = hub_tree_cache._tree_cache_path(storage_folder, commit)
        entries = hub_tree_cache.read_tree_cache(storage_folder, commit) if os.path.isfile(tree_path) else None
        if entries is None:
            raise LookupError(f"no cached tree listing for {commit}")
        return list(entries.keys())

    box: dict = {}

    def _run() -> None:
        try:
            box["result"] = _repo_commit_and_files(
                repo_id = repo_id, repo_type = repo_type, revision = revision, token = token,
                tree_cache_files = _tree_cache_files,
            )
        except BaseException as e:  # noqa: BLE001 - any failure means "spawn the child"
            box["error"] = e

    worker = threading.Thread(target = _run, name = "unsloth-hf-metadata", daemon = True)
    worker.start()
    deadline = time.monotonic() + DEFAULT_METADATA_TIMEOUT
    while worker.is_alive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logger.debug("Metadata for %s did not answer in %.0fs; downloading.", repo_id, DEFAULT_METADATA_TIMEOUT)
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None  # the caller raises Cancelled
        worker.join(min(remaining, _POLL_INTERVAL) if cancel_event is not None else remaining)
    if "error" in box:
        logger.debug("Metadata for %s failed (%s); downloading.", repo_id, box["error"])
        return None
    commit, repo_files = box["result"]
    if commit != cached_commit:
        return None
    ref_name = revision if revision is not None else "main"
    if ref_name != commit:
        try:
            with open(os.path.join(storage_folder, "refs", ref_name)) as f:
                if f.read() != commit:
                    return None
        except OSError:
            return None
    selected = list(filter_repo_objects(
        items = repo_files, allow_patterns = allow_patterns, ignore_patterns = ignore_patterns,
    ))
    if not selected:
        return None  # nothing matched: the child decides what an empty selection returns
    for name in selected:
        parts = name.split("/") if isinstance(name, str) else []
        if not parts or any(part in ("", ".", "..") for part in parts) or os.path.isabs(name):
            return None  # hub refuses such a name; let the child raise its own error
        # exists() follows the symlink: a dangling pointer is a missing blob.
        if not os.path.exists(os.path.join(cached_dir, *parts)):
            return None
    return cached_dir


def snapshot_download_with_xet_fallback(
    repo_id: str,
    *,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    repo_type: Optional[str] = "model",
    cache_dir: Optional[str] = None,
    allow_patterns: Optional[Any] = None,
    ignore_patterns: Optional[Any] = None,
    force_download: bool = False,
    local_files_only: bool = False,
    variant: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    stall_timeout: Optional[float] = None,
    interval: Optional[float] = None,
    grace_period: float = DEFAULT_GRACE_PERIOD,
    on_status: Optional[Callable[[str], None]] = None,
    prepare_for_http_fn: Optional[Callable[[str, str], None]] = None,
) -> str:
    """Xet-then-HTTP warm-up in killable child; transient faults raise DownloadTransportError (bare
    RuntimeError looks skippable); variant forces child unless Hub lists nothing to fetch."""
    repo_type = repo_type or "model"  # HF treats None as the default model repo.
    # Expand ~ as huggingface_hub does, so the probe and the child resolve to the same location.
    if isinstance(cache_dir, (str, os.PathLike)):
        cache_dir = os.path.expanduser(os.fspath(cache_dir))
    # Honor cancellation before any probe (the short-circuits below bypass the fallback's cancel check).
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("Cancelled")
    # Offline: resolve from cache. HF raises if uncached; let it propagate.
    if local_files_only:
        from huggingface_hub import snapshot_download

        return snapshot_download(
            repo_id = repo_id,
            repo_type = repo_type,
            revision = revision,
            cache_dir = cache_dir,
            allow_patterns = allow_patterns,
            ignore_patterns = ignore_patterns,
            local_files_only = True,
        )
    # Fast path: everything on disk -> resolve in-process (no Xet, no hang). Skipped under force_download.
    if not force_download:
        try:
            from huggingface_hub import snapshot_download

            cached_dir = snapshot_download(
                repo_id = repo_id,
                repo_type = repo_type,
                revision = revision,
                cache_dir = cache_dir,
                allow_patterns = allow_patterns,
                ignore_patterns = ignore_patterns,
                local_files_only = True,
            )
            # local_files_only can return an interrupted snapshot dir; validate the exact returned revision
            if _cache_can_skip_download(
                Path(cached_dir),
                repo_type = repo_type,
                allow_patterns = allow_patterns,
                ignore_patterns = ignore_patterns,
                variant = variant,
            ):
                return cached_dir
            logger.debug("Cached snapshot for %s is incomplete; downloading.", repo_id)
        except Exception as e:
            cached_dir = None
            logger.debug("Snapshot not fully cached for %s (%s); downloading.", repo_id, e)
        # Strict gate cannot prove globs; ask the Hub for the file list before spawning a no-op child.
        if isinstance(cached_dir, str):
            warm_dir = _warm_snapshot_without_child(
                repo_id = repo_id,
                repo_type = repo_type,
                revision = revision,
                token = token,
                allow_patterns = allow_patterns,
                ignore_patterns = ignore_patterns,
                cancel_event = cancel_event,
                cached_dir = cached_dir,
            )
            # Same post-download gate the child's result passes.
            if warm_dir is not None and not _snapshot_payload_incomplete(
                warm_dir,
                repo_type = repo_type,
                allow_patterns = allow_patterns,
                ignore_patterns = ignore_patterns,
                variant = variant,
            ):
                return warm_dir

    return _download_with_xet_fallback(
        repo_id = repo_id,
        label = repo_id,
        kind = "snapshot",
        params = {
            "repo_id": repo_id,
            "revision": revision,
            "cache_dir": cache_dir,
            "allow_patterns": allow_patterns,
            "ignore_patterns": ignore_patterns,
            "force_download": force_download,
        },
        token = token,
        repo_type = repo_type,
        cancel_event = cancel_event,
        stall_timeout = stall_timeout,
        interval = interval,
        grace_period = grace_period,
        on_status = on_status,
        prepare_for_http_fn = prepare_for_http_fn,
        variant = variant,
    )
