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

"""Block swap: keep frozen decoder layers in pinned host RAM during training.

Host copy is authoritative (frozen under LoRA), so eviction never copies back.
The recompute sweep runs in reverse, so prefetch direction follows grad mode.
Slots come from a depth + 1 pool, not per-fetch allocation; prefetch_depth = "auto" grows or shrinks it.
"""
import ctypes
import os
import sys
import numpy as np
import torch
from contextlib import contextmanager, nullcontext
import functools
import gc
import importlib
import importlib.util
import itertools
import tempfile
import stat
import threading
import time
import weakref

__all__ = [
    "BlockSwap",
    "find_decoder_layers",
    "swap_indices",
    "estimate_training_reserve_bytes",
    "lora_param_count",
    "auto_swap_indices",
    "build_host_layers",
    "load_layers_to_host",
    "extra_input_embeddings",
    "usable_device_bytes",
    "host_offload_budget_bytes",
    "residual_streams",
]


@contextmanager
def _no_inference_mode():
    # Inference tensors would make later copy_ and autograd saves raise.
    try:
        leave_inference = torch.inference_mode(False)
    except (TypeError, AttributeError):
        leave_inference = nullcontext()
    with leave_inference, torch.no_grad():
        yield

# WSL2 caps pinned memory: fall back to pageable.
_PINNED_MEMORY_AVAILABLE = True
# torch's pinned allocator rounds each allocation up to a power of two, so blocks share packed chunks.
_ALIGN = 512
_CHUNK_BYTES = 256 << 20
# Pin only while this much host RAM stays free: max(4 GiB, 15%); the rest stays pageable.
_PIN_RESERVE_MIN_BYTES = 4 << 30
_PIN_RESERVE_FRACTION = 0.15
# Copy, stall and compute timings for stats(); UNSLOTH_OFFLOAD_STATS=0 skips the timing events.
_TIMING = os.environ.get("UNSLOTH_OFFLOAD_STATS", "1") != "0"
# Backward leaves the first prefetch_depth swapped blocks on the card for the next forward (0 = release them).
_KEEP_BOTTOM = os.environ.get("UNSLOTH_OFFLOAD_KEEP_FIRST", "1") != "0"
# Lossless bf16 compression of the host copies (fewer PCIe bytes per fetch, decoded on the card): 1 on from the
# install, 0 off, unset / auto switched on between steps once measured copy stalls bound the step (below).
_COMPRESS_ENV = "UNSLOTH_BLOCK_SWAP_COMPRESS"
# auto: encode the host RAM layers in place when copies stall at least this share of the swapped layers' time,
# measured over _AUTO_CODEC_STEPS steps once the prefetch depth settled. Below it the copy mostly hides behind
# compute and the decode's own GPU time would cost more than the quarter of the copy it saves. Layer-major
# gradient accumulation (one fetch serves every micro-batch) stays raw.
_AUTO_CODEC_STALL = 0.5
_AUTO_CODEC_STEPS = 2
# prefetch_depth = "auto": deepest pool it grows to, and the steps it watches before settling.
_AUTO_MAX_DEPTH = 4
_AUTO_STEPS = 12
# Steps judged per depth: a single step's copy timings are too noisy to decide on.
_AUTO_SAMPLE = 2
_AUTO_STALL = 0.02
# Auto pool growth keeps this much of each card free for temporaries made inside a layer or the loss.
_WORKSPACE_MIN_BYTES = 512 << 20
_WORKSPACE_FRACTION = 0.05


def _compress_mode():
    """"on" (1), "off" (0) or "auto" (unset or anything else)."""
    v = os.environ.get(_COMPRESS_ENV, "auto").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return "on"
    if v in ("0", "false", "no", "off"):
        return "off"
    return "auto"


def _compress_requested():
    """Compression from the install on (UNSLOTH_BLOCK_SWAP_COMPRESS=1)."""
    return _compress_mode() == "on"


def _auto_codec_stall():
    try:
        return float(os.environ.get("UNSLOTH_BLOCK_SWAP_COMPRESS_AUTO_STALL", _AUTO_CODEC_STALL))
    except ValueError:
        return _AUTO_CODEC_STALL


# Disk-tier blocks are stored with the lossless bf16 codec unless this is 0: the disk is ~17x slower than the bus,
# so a quarter fewer bytes read is a quarter off a disk-bound step, and the card decodes far faster than either.
_DISK_COMPRESS_ENV = "UNSLOTH_OFFLOAD_DISK_COMPRESS"


def _disk_compress_requested():
    return os.environ.get(_DISK_COMPRESS_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


def _host_codec_with_disk():
    """Store the host RAM blocks encoded too while the disk tier serves some (UNSLOTH_BLOCK_SWAP_COMPRESS unset or
    1; 0 keeps them raw). Steps are then disk bound, so the decode is free, and the RAM it saves takes disk blocks
    back into RAM: each one moved saves two disk reads per micro-batch."""
    return os.environ.get(_COMPRESS_ENV, "auto").strip().lower() not in ("0", "false", "no", "off")


# Swapped bf16 blocks stay on the card, stored with the lossless codec (about 0.75 of their size), and are decoded
# into the slot pool ahead of use instead of being copied from host RAM; opt in with 1.
_VRAM_CODEC_ENV = "UNSLOTH_OFFLOAD_VRAM_CODEC"


def _vram_codec_requested():
    return os.environ.get(_VRAM_CODEC_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _vram_direct_decode():
    # 0 routes card-resident encodings through the staged decoder path (a D2D copy per chunk first), for A/B.
    return os.environ.get("UNSLOTH_OFFLOAD_VRAM_DIRECT", "1").strip().lower() not in ("0", "false", "no", "off")


_SHARED_SLOTS_ENV = "UNSLOTH_OFFLOAD_SHARED_SLOTS"


def _shared_slots_enabled():
    return os.environ.get(_SHARED_SLOTS_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


class _Slab(dict):
    __slots__ = ()


class _SlabSlot(tuple):
    """(bufs, views) of one layout over a _Slab, which is kept as `raw`."""


# fp8 disk-tier blocks (weights plus their scales) are entropy coded byte by byte (about 0.83x raw) unless this is 0
# (or UNSLOTH_BLOCK_SWAP_CODEC=v1, which keeps only the fixed-width bf16 format).
_FP8_COMPRESS_ENV = "UNSLOTH_OFFLOAD_DISK_COMPRESS_FP8"


def _fp8_compress_requested():
    return os.environ.get(_FP8_COMPRESS_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


_CODEC = []


def _codec():
    """unsloth_zoo.block_swap_codec (a copy already in sys.modules first: tests load both files standalone)."""
    if not _CODEC:
        mod = sys.modules.get("unsloth_zoo.block_swap_codec")
        if mod is None and __package__ == "unsloth_zoo":
            try:
                from unsloth_zoo import block_swap_codec as mod
            except Exception:
                mod = None
        if mod is None:
            return None
        _CODEC.append(mod)
    return _CODEC[0]


_DISK = []


class _NoDiskTier:
    """Stands in when block_swap_disk cannot be imported: no disk tier, the host RAM refusal stays."""

    @staticmethod
    def disk_tier_reason():
        return "unsloth_zoo.block_swap_disk unavailable"

    @staticmethod
    def host_limit_bytes():
        return None

    @staticmethod
    def disk_ref(p):
        return None


def _disk():
    """unsloth_zoo.block_swap_disk (a copy already in sys.modules first: tests load both files standalone)."""
    if not _DISK:
        mod = sys.modules.get("unsloth_zoo.block_swap_disk")
        if mod is None and __package__ == "unsloth_zoo":
            try:
                from unsloth_zoo import block_swap_disk as mod
            except Exception:
                mod = None
        _DISK.append(mod if mod is not None else _NoDiskTier)
    return _DISK[0]


class _PlainCopies:
    """Stands in when host_copy cannot be imported (this file loaded on its own)."""
    fast_copies_to_ram = nullcontext

    @staticmethod
    def to_ram(t, out = None):
        return t.to("cpu") if out is None else out.copy_(t)


_COPIES = []


def _copies():
    if not _COPIES:
        mod = None
        if __package__ == "unsloth_zoo":
            try:
                from unsloth_zoo import host_copy as mod
            except Exception:
                pass
        _COPIES.append(mod if mod is not None else _PlainCopies)
    return _COPIES[0]


def _consume_cuda_error():
    """Clear this thread's pending CUDA / HIP error (block_swap_disk.consume_cuda_error). Never raises."""
    fn = getattr(_disk(), "consume_cuda_error", None)
    if fn is not None:
        fn()


def _reads_in_place(store):
    """True for a disk-tier store that reads the checkpoint files in place (block_swap_disk.CheckpointRegion)."""
    region = getattr(_disk(), "CheckpointRegion", None)
    return region is not None and isinstance(store, region)


def _has_disk_ref(p):
    """True for a weight spilled to disk at load whose placeholder BlockSwap has not taken over yet."""
    return getattr(p, "_unsloth_disk", None) is not None and _disk().disk_ref(p) is not None


def _host_copy(t):
    t = t.detach()
    # What is on the card gets a copy in any case.
    return (_copies().to_ram(t) if t.device.type == "cuda" else t.to("cpu", copy = True)).contiguous()


def _pow2_ceil(n):
    return 1 << max(0, (int(n) - 1).bit_length())


# Hosts in [8, 24) GiB (a standard Colab VM has 12.7) also keep room for what training adds after the load: the
# trainer and dataset, torch.compile's host heap and the pinned gradient-checkpoint offload pool. Measured on
# Qwen4-35B-A3B GGUF on a standard Colab T4 at about 2.6 GiB; without it host RAM fell under 1 GiB and the run froze
# in page cache thrash. Hosts of 24 GiB and more keep the reserve they had (it already covers this).
_SMALL_HOST_MIN_BYTES = 8 << 30
_SMALL_HOST_MAX_BYTES = 24 << 30
_SMALL_HOST_HEADROOM = 5 << 29


def _host_reserve(total):
    # max(4 GiB, 15%), but never more than a quarter of a small host or container (a 2 GiB one keeps 0.5 GiB).
    reserve = max(min(_PIN_RESERVE_MIN_BYTES, total // 4), int(total * _PIN_RESERVE_FRACTION))
    if _SMALL_HOST_MIN_BYTES <= total < _SMALL_HOST_MAX_BYTES:
        reserve += _SMALL_HOST_HEADROOM
    return reserve


def _host_free():
    """(total, free after the reserve) host RAM. `_host_memory` already caps psutil by an enforcing cgroup limit
    (psutil reports the whole host inside a container, while the cgroup is what gets the job OOM-killed)."""
    total, available = _host_memory()
    return total, available - _host_reserve(total)


def host_offload_budget_bytes():
    """Host RAM swapped layers may take now without the disk tier: free RAM after the system reserve (this local
    rank's share), under UNSLOTH_OFFLOAD_HOST_LIMIT; None when it cannot be read."""
    try:
        _, free = _host_free()
    except Exception:
        return None
    budget = _host_share(max(0, free))
    limit = _disk().host_limit_bytes()
    return budget if limit is None else min(budget, limit)


def _local_world_size():
    try:
        return max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    except ValueError:
        return 1


def _host_memory():
    """``memory_budget.host_memory_bytes``; plain psutil when this file is loaded on its own."""
    try:
        from unsloth_zoo.memory_budget import host_memory_bytes
    except Exception:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total, vm.available
    return host_memory_bytes()


def _host_swaps():
    """Whether the host has swap; unknown counts as yes."""
    try:
        import psutil
        return psutil.swap_memory().total > 0
    except Exception:
        return True


def _pin_budget():
    # Each local rank sees the same free RAM, so it may only claim its share.
    try:
        return _host_free()[1] // _local_world_size()
    except Exception:
        return 0


def _discrete_host():
    if _local_world_size() != 1 or _disk().host_limit_bytes() is not None:
        return False
    try:
        from unsloth_zoo.integrated_device import device_is_integrated_part
        count = torch.cuda.device_count()
        return count > 0 and all(torch.cuda.get_device_properties(i).total_memory > 0
                                 and not device_is_integrated_part(i) for i in range(count))
    except Exception:
        return False


def _mincore_resident(address, nbytes):
    """Bytes of [address, address + nbytes) in physical memory (Linux mincore); None when the kernel does not say."""
    page = os.sysconf("SC_PAGE_SIZE")
    start = address // page * page
    pages = -(-(address + nbytes - start) // page)
    libc = ctypes.CDLL(None, use_errno = True)
    libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    held = np.empty(pages, dtype = np.uint8)
    if libc.mincore(start, pages * page, held.ctypes.data) != 0:
        return None
    return min(nbytes, int(np.count_nonzero(held & 1)) * page)


def _working_set_resident(address, nbytes):
    """As _mincore_resident, from Windows' working set."""
    page = 4096
    start = address // page * page
    pages = -(-(address + nbytes - start) // page)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    query = kernel32.K32QueryWorkingSetEx
    query.argtypes, query.restype = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32), ctypes.c_int
    resident = 0
    for first in range(0, pages, 1 << 20):
        info = np.zeros((min(1 << 20, pages - first), 2), dtype = np.uint64)
        info[:, 0] = np.arange(first, first + len(info), dtype = np.uint64) * np.uint64(page) + np.uint64(start)
        if not query(ctypes.c_void_p(-1), info.ctypes.data, info.nbytes):
            return None
        resident += int(np.count_nonzero(info[:, 1] & np.uint64(1)))
    return min(nbytes, resident * page)


def _resident_bytes(buf, nbytes):
    """Bytes of `buf[:nbytes]` that are in physical memory now; 0 when it cannot be told (then nothing is credited)."""
    if nbytes <= 0 or os.environ.get("UNSLOTH_OFFLOAD_PIN_RESIDENT", "1") == "0":
        return 0
    try:
        probe = _working_set_resident if os.name == "nt" else _mincore_resident
        return probe(buf.data_ptr(), nbytes) or 0
    except Exception:
        return 0


def _registration_budget(used, bufs = ()):
    """Bytes of the packed layers (`used`, in `bufs`: (buffer, bytes) pairs) that may be page-locked in place.

    Free RAM was read after packing, so locking a page that is in RAM costs none: those are credited, and swapped-out
    pages are charged. The reserve stays free or swappable. UNSLOTH_OFFLOAD_PIN_RESIDENT=0 credits nothing beside swap."""
    budget = _pin_budget()
    if not _host_swaps():
        return budget + used
    if budget >= used:
        return budget
    if os.name != "nt":
        return budget + min(used, sum(_resident_bytes(buf, n) for buf, n in bufs))
    if not _discrete_host():
        return budget
    try:
        from unsloth_zoo.integrated_device import _windows_memory_status
        status = _windows_memory_status()
        if status is None or not status.ullTotalPageFile or status.ullTotalPhys < _SMALL_HOST_MAX_BYTES:
            return budget
        reserve = _host_reserve(status.ullTotalPhys)
        if status.ullAvailPageFile <= reserve:
            return 0
        # The buffer is committed. Budget physical RAM, less what the buffer already holds of it.
        resident = min(used, sum(_resident_bytes(buf, n) for buf, n in bufs))
        return min(used, max(0, status.ullAvailPhys + resident - reserve))
    except Exception:
        return budget


def _host_share(free):
    """This local rank's share of the host's free RAM: every local rank reads the same `free`."""
    return free // _local_world_size()


# Re-reads of free RAM and the peers' reservations before refusing, while a peer may be mid-copy.
_PEER_RETRIES = 8
_PEER_RETRY_S = 0.25
# Host RAM sessions (a load into host RAM, a BlockSwap install): local ranks run the same sequence of them.
_HOST_SESSION = 0


def _rank_ledger():
    """(directory shared by this launch's local ranks, local rank, local world size), or None outside a multi-rank
    launch. Each rank publishes there the host bytes it still has to allocate in its current session."""
    world = _local_world_size()
    rank = os.environ.get("LOCAL_RANK")
    job = os.environ.get("TORCHELASTIC_RUN_ID") or os.environ.get("MASTER_PORT")
    if world <= 1 or rank is None or not job:
        return None
    try:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        # The launcher is every local rank's parent: a later launch on the same port gets a fresh directory.
        path = os.path.join(tempfile.gettempdir(), f"unsloth_block_swap_{uid}_{job}_{os.getppid()}")
        os.makedirs(path, mode = 0o700, exist_ok = True)
        if not _private_dir(path):
            # Predictable name in a shared temp dir: another OS user may have made it.
            return None
        return path, int(rank), world
    except (OSError, ValueError):
        return None


def _private_dir(path):
    """True if `path` is a real directory owned by this user that no one else can write to."""
    if os.name == "nt" or not hasattr(os, "getuid"):
        return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not (st.st_mode & 0o022)


def _publish_host_pending(nbytes):
    ledger = _rank_ledger()
    if ledger is None:
        return
    path, rank, _ = ledger
    try:
        tmp = os.path.join(path, f"{rank}.{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            f.write(f"{_HOST_SESSION} {max(0, int(nbytes))}")
        os.replace(tmp, os.path.join(path, str(rank)))
    except OSError:
        pass


def _others_host_pending(own):
    """Host bytes the other local ranks still have to allocate, or None outside a multi-rank launch. A rank that
    has not reached this session yet is assumed to need `own` (every rank loads the same model); one that is done
    with it published 0, since what it allocated is already gone from available RAM."""
    ledger = _rank_ledger()
    if ledger is None:
        return None
    path, rank, world = ledger
    total = 0
    for r in range(world):
        if r == rank:
            continue
        try:
            with open(os.path.join(path, str(r))) as f:
                session, nbytes = (int(x) for x in f.read().split())
            nbytes = max(0, nbytes)
        except (OSError, ValueError):
            session, nbytes = -1, 0
        # A peer still in an earlier session (loading while this rank already installs) keeps what it published:
        # its remaining load is still to come, and it will need about as much as this rank for this session too.
        total += max(own, nbytes) if session < _HOST_SESSION else nbytes
    return total


def _begin_host_session():
    global _HOST_SESSION
    _HOST_SESSION += 1


def _end_host_session():
    # Everything this session allocated is in host RAM now: available RAM already shows it.
    _publish_host_pending(0)


def _size_text(nbytes):
    """GiB with one decimal, or MiB / KiB below 0.1 GiB, so a small cap does not read as 0.0 GiB."""
    for unit, scale in (("GiB", 2**30), ("MiB", 2**20)):
        if nbytes >= scale // 10:
            return f"{nbytes / scale:.1f} {unit}"
    return f"{nbytes / 2**10:.1f} KiB"


def _check_host_fit(sizes, on_host = 0, slack = 0, staging = 0):
    """Refuse an offload whose layers (`sizes`, bytes each) would not fit in free host RAM: running it out
    freezes the machine. `on_host` bytes of them already sit in host RAM and are counted as available;
    `slack` is allocator rounding on top of the packed bytes; `staging` is the disk tier's staging ring."""
    try:
        total, free = _host_free()
    except Exception:
        return
    need = sum(sizes) + slack + staging
    own = max(0, need - on_host)
    others = _others_host_pending(own)
    if others is None:
        # No shared ledger: every local rank reads the same free RAM, so each may only plan for its share.
        avail = free // _local_world_size() + on_host
    else:
        # Ranks that finished already took their bytes out of `free`; only the others' remaining bytes are held back.
        avail = free - others + on_host
    limit = _disk().host_limit_bytes()
    capped = limit is not None and limit < avail
    if limit is not None:
        avail = min(avail, limit)
    # A peer that is copying a layer has already taken those bytes out of `free` but lowers its reservation
    # only once the layer is in: give in-flight peers a moment before refusing.
    retries = _PEER_RETRIES if others else 0
    while need > avail and retries > 0:
        retries -= 1
        time.sleep(_PEER_RETRY_S)
        try:
            total, free = _host_free()
        except Exception:
            return None
        others = _others_host_pending(own)
        avail = free - (others or 0) + on_host
        capped = limit is not None and limit < avail
        if limit is not None:
            avail = min(avail, limit)
    if need <= avail:
        _publish_host_pending(own)
        return own
    fit, used = 0, slack + staging
    # Smallest first: the most layers that could fit. Disk-tier layers hold no host RAM (size 0): not counted.
    held = [size for size in sizes if size] if staging else list(sizes)
    for size in sorted(held):
        if used + size > avail:
            break
        used, fit = used + size, fit + 1
    asked = (
        f"Unsloth: offload_layers asked for {len(held)} layers in host RAM"
        + (f" plus {_size_text(staging)} of disk tier staging" if staging else "")
        + f", which needs {_size_text(need)}, but "
    )
    if capped:
        # The cap, not free RAM, is what ran out: naming the system reserve would send the user after the wrong knob.
        if staging and slack + staging > avail:
            # Not even the staging ring fits: more layers on disk cannot help, and the disk tier is already on.
            raise ValueError(
                asked + f"UNSLOTH_OFFLOAD_HOST_LIMIT caps the offloaded layers at {_size_text(avail)}, below the "
                f"disk tier's staging alone. Raise UNSLOTH_OFFLOAD_HOST_LIMIT to at least "
                f"{_size_text(slack + staging)}."
            )
        tier_off = _disk().disk_tier_reason() is not None
        raise ValueError(
            asked + f"UNSLOTH_OFFLOAD_HOST_LIMIT caps the offloaded layers at {_size_text(avail)}. "
            f"At most {fit} layers would fit; raise UNSLOTH_OFFLOAD_HOST_LIMIT"
            + (", lower offload_layers, or enable the disk tier." if tier_off else " or lower offload_layers.")
        )
    headroom = (
        f" (including {_SMALL_HOST_HEADROOM / 2**30:.1f} GiB for what training adds after the load)"
        if _SMALL_HOST_MIN_BYTES <= total < _SMALL_HOST_MAX_BYTES else ""
    )
    raise ValueError(
        asked + f"only {max(avail, 0) / 2**30:.1f} GiB is available after keeping "
        f"{_host_reserve(total) / 2**30:.1f} GiB free for the system{headroom}. At most {fit} layers would fit; "
        "lower offload_layers, use offload_layers = \"auto\", or free host RAM."
    )


def _lazy_host_empty(nbytes):
    """Pageable host bytes whose pages are committed only as packing writes them, which the host guard credits.
    torch.use_deterministic_algorithms(True) would otherwise fill (commit) the whole arena up front; every byte is
    overwritten by packing, so skipping that fill never exposes uninitialized memory."""
    det = getattr(getattr(torch.utils, "deterministic", None), "fill_uninitialized_memory", None)
    if det is None or not det:
        return torch.empty(nbytes, dtype = torch.uint8)
    torch.utils.deterministic.fill_uninitialized_memory = False
    try:
        return torch.empty(nbytes, dtype = torch.uint8)
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = det


class _Registered:
    """Page-locks `nbytes` of pageable `buf` from byte `offset` in place (exact size, no allocator rounding)."""

    def __init__(self, buf, nbytes, offset = 0):
        self.buf, self.ptr = buf, None
        # cudaHostRegisterPortable: pinned for every device's context, since blocks may fetch onto several cards.
        rc = torch.cuda.cudart().cudaHostRegister(buf.data_ptr() + offset, nbytes, 1)
        if int(rc) != 0:
            # The refusal stays this thread's pending error; left there, the next kernel launch raises it.
            _consume_cuda_error()
            raise RuntimeError(f"cudaHostRegister failed: {rc}")
        self.ptr = buf.data_ptr() + offset

    def __del__(self):
        # Before the buffer can be freed: a freed range left registered would pin whatever lands there next.
        if self.ptr is not None:
            try:
                if int(torch.cuda.cudart().cudaHostUnregister(self.ptr)) != 0:
                    _consume_cuda_error()
            except Exception:
                pass
            self.ptr = None


# Largest piece tried once a whole-arena cudaHostRegister is refused.
_REGISTER_PIECE = 4 << 30


def _register_pieces(buf, ends, pin):
    """Page-locks buf[:pin]: one registration, else pieces ending on block `ends`, halved on each refusal. A block
    must not straddle two registrations: an async copy spanning both fails ("Copy is larger than memobj size").
    Returns (registrations, pinned whole-block prefix); a block refused alone stops there."""
    try:
        return [_Registered(buf, pin)], pin
    except Exception:
        if pin <= min(e for e in ends if e > 0):
            raise
    cuts = sorted({e for e in ends if 0 < e <= pin})
    # Below the refused size, so the first piece is never the call just refused.
    regs, start, cap = [], 0, min(_REGISTER_PIECE, pin // 2)
    while start < pin:
        nxt = [e for e in cuts if e > start]
        end = max([e for e in nxt if e - start <= cap], default = nxt[0])
        try:
            regs.append(_Registered(buf, end - start, offset = start))
            start = end
        except Exception:
            if end == nxt[0]:
                break
            cap = (end - start) // 2
    if not regs:
        raise RuntimeError("cudaHostRegister failed for every piece")
    return regs, start


def _host_chunk(nbytes, budget):
    """A uint8 host buffer, pinned while `budget` allows; returns (buffer, bytes pinned)."""
    global _PINNED_MEMORY_AVAILABLE
    if (_PINNED_MEMORY_AVAILABLE and nbytes <= budget
            and os.environ.get("UNSLOTH_DISABLE_PINNED_MEMORY", "0") != "1"):
        try:
            return torch.empty(nbytes, dtype = torch.uint8, pin_memory = True), nbytes
        except RuntimeError as e:
            # Some builds report only "cudaErrorMemoryAllocation".
            text = str(e).lower()
            if "out of memory" not in text and "cudaerrormemoryallocation" not in text: raise
            _PINNED_MEMORY_AVAILABLE = False
    return torch.empty(nbytes, dtype = torch.uint8), 0


def _arena_commits_up_front():
    """Windows commits a host allocation in full when it is made, so the registered arena is charged at once."""
    return os.name == "nt"


def _can_register():
    return (_PINNED_MEMORY_AVAILABLE and os.environ.get("UNSLOTH_DISABLE_PINNED_MEMORY", "0") != "1"
            and torch.cuda.is_available() and hasattr(torch.cuda.cudart(), "cudaHostRegister"))


def _host_region_capacity(need, left, chunk):
    """Bytes _pack allocates for the next host region: exact when pageable, since only the pinned cache reuses power-of-two sizes."""
    if not _PINNED_MEMORY_AVAILABLE or os.environ.get("UNSLOTH_DISABLE_PINNED_MEMORY", "0") == "1":
        return need
    return chunk if left >= chunk else _pow2_ceil(left)


def _chunked_commits(block_sizes):
    """Host bytes _pack's chunked fallback has allocated once each block (of {device: bytes} sizes) is packed,
    padding included (same walk)."""
    left = sum(sum(s.values()) for s in block_sizes)
    chunk = max(_CHUNK_BYTES, _pow2_ceil(max((max(s.values(), default = 0) for s in block_sizes), default = 0)))
    total, cap, used, out = 0, None, 0, []
    for sizes in block_sizes:
        for need in sizes.values():
            if cap is None or used + need > cap:
                cap = _host_region_capacity(need, left, chunk)
                total += cap
                used = 0
            used += need
            left -= need
        out.append(total)
    return out


# glibc serves allocations below its mmap threshold (dynamic, up to 32 MiB on 64-bit) from the heap, and free()
# keeps those pages resident until malloc_trim. Larger ones are mmapped and go back to the OS on free.
_HEAP_MAX_BYTES = 32 * 2**20
_MALLOC_TRIM = []


def _malloc_trim_fn():
    if not _MALLOC_TRIM:
        fn = None
        if sys.platform.startswith("linux"):
            try:
                import ctypes
                fn = ctypes.CDLL(None).malloc_trim
                fn.argtypes, fn.restype = [ctypes.c_size_t], ctypes.c_int
            except (OSError, AttributeError):
                fn = None
        _MALLOC_TRIM.append(fn)
    return _MALLOC_TRIM[0]


def _heap_trimmable():
    return _malloc_trim_fn() is not None


def _trim_host_heap():
    """Return free heap pages to the OS (glibc malloc_trim, which also madvises free pages inside the heap).
    True when it ran; False where there is no malloc_trim (not glibc)."""
    fn = _malloc_trim_fn()
    if fn is None:
        return False
    fn(0)
    return True


def _creditable_host_storages(swapped, layers, owner):
    """{storage ptr: bytes} of the CPU storages packing `swapped` frees, and {ptr: user set}. Pointers and sizes
    only: a storage reference held past this call would keep the storage alive while packing assumes it is gone."""
    host_storages, users = {}, {}
    # Heap-sized storages give their pages back only through malloc_trim, which packing runs after each credited
    # block; without it (not glibc) only storages large enough to be mmapped are credited.
    trimmable = _heap_trimmable()
    for li, layer in enumerate(swapped):
        for _, p in _swappable(layer):
            if p.device.type == "cpu":
                # Pinned by torch's caching host allocator: freeing it parks the block in that cache, still pinned,
                # and nothing returns it to the OS while packing. Never credited.
                try:
                    if p.data.is_pinned():
                        continue
                except RuntimeError:
                    pass
                st = p.data.untyped_storage()
                users.setdefault(st.data_ptr(), set()).add(li)
                if trimmable or st.nbytes() >= _HEAP_MAX_BYTES:
                    host_storages[st.data_ptr()] = st.nbytes()
    swapped_ids = {id(p) for layer in swapped for _, p in _swappable(layer)}
    # Buffers too: a registered buffer viewing a weight's storage keeps it alive after the weight is rebound.
    if owner is not None:
        everything = itertools.chain(owner.parameters(), owner.buffers())
    else:
        everything = (q for layer in layers for q in itertools.chain(layer.parameters(), layer.buffers()))
    for q in everything:
        q = _held(q)
        if q.device.type == "cpu" and id(q) not in swapped_ids:
            ptr = q.data.untyped_storage().data_ptr()
            if ptr in users:
                users[ptr].add(-1)
    return {ptr: n for ptr, n in host_storages.items() if len(users[ptr]) == 1}, users


class _HostWalk:
    """Host RAM over install's packing walk. Block k's bytes are committed (`commits`, cumulative) before its
    original's storage (`credits[k]`) is released, so the peak is the largest committed-through-k less
    released-before-k, plus `margin` for release lag, and never above committing everything."""

    def __init__(self, commits, credits, margin):
        self.commits = list(commits)
        self.released = [0] + list(itertools.accumulate(credits))[:len(self.commits)]
        self.steps = [c - self.released[k] for k, c in enumerate(self.commits)]
        self.margin = margin

    def pending(self, k):
        """Bytes still to come once blocks 0..k are packed and released (k = -1: before the first)."""
        rest = self.steps[k + 1:]
        if not rest:
            return 0
        now = self.commits[k] - self.released[k + 1] if k >= 0 else 0
        return max(0, min(self.commits[-1], max(rest) + self.margin) - now)


def _chunked_bytes(block_sizes):
    """Host bytes _pack's chunked fallback allocates for blocks with these {device: bytes} sizes."""
    return (_chunked_commits(block_sizes) or [0])[-1]


_CHECKPOINT_FILE = os.path.join("torch", "utils", "checkpoint.py")


def _autograd_keeps_weights():
    if not torch.is_grad_enabled():
        return False
    # Non-reentrant checkpoint forward saves nothing; its recompute refetches through the hooks.
    try:
        hooks = torch._C._autograd._top_saved_tensors_default_hooks(False)
        return hooks is None or not getattr(hooks[0], "__qualname__", "").startswith("_checkpoint_hook.")
    except (AttributeError, TypeError):
        pass
    # Older torch (2.6) has no hook getter: a grad-on forward inside checkpoint() is the non-reentrant one.
    f = sys._getframe(1)
    while f is not None:
        code = f.f_code
        if code.co_name == "checkpoint" and code.co_filename.endswith(_CHECKPOINT_FILE):
            return False
        f = f.f_back
    return True


def _wrapper_needs_grad(fwd):
    """Whether a forward_with_checkpointing wrapper checkpoints only with grad on (5.24+ or Unsloth's `needs_grad`)."""
    code = fwd.__code__
    if "needs_grad" in code.co_freevars and fwd.__closure__ is not None:
        try:
            return bool(fwd.__closure__[code.co_freevars.index("needs_grad")].cell_contents)
        except ValueError:
            pass
    return "is_grad_enabled" in code.co_names


def _checkpoints_in_forward(module):
    """True when this call checkpoints in forward; if not, the module hooks must do the swap."""
    if not (getattr(module, "gradient_checkpointing", False) and module.training):
        return False
    fwd = _checkpoint_wrapper_of(module)
    if fwd is None:
        return False
    return torch.is_grad_enabled() or not _wrapper_needs_grad(fwd)


def _checkpoint_wrapper_of(module):
    """transformers' forward_with_checkpointing behind `module`'s forward; accelerate's dispatch hook may wrap it."""
    fwd = module.__dict__.get("forward")
    fwd = fwd if fwd is not None else type(module).forward
    for _ in range(8):
        fwd = getattr(fwd, "__func__", fwd)
        if getattr(getattr(fwd, "__code__", None), "co_name", None) == "forward_with_checkpointing":
            return fwd
        inner = getattr(fwd, "__wrapped__", None)
        if inner is None or inner is fwd:
            return None
        fwd = inner
    return None


def _graph_task_id():
    """Id of the backward running on this thread, -1 outside one (or on a torch without the query)."""
    get = getattr(torch._C, "_current_graph_task_id", None)
    return get() if get is not None else -1


_STACK_COMPANIONS = ("packed_scales", "packed_global", "mxfp4_scales")
# Not state: a GGUF stack's zero-size type tag (compiled code reads its first dim). Left on the host, the first compiled
# forward moves it (a graph break its recompute lacks): CheckpointError.
_CARD_ONLY_COMPANIONS = ("_ggml_tag",)


def _moved(t, device):
    """t on device with Dynamo's dim marks: an unmarked copy compiles another graph than a resident marked tensor."""
    moved = t.to(device)
    for key, value in vars(t).items():
        if key.startswith("_dynamo_") or key in ("_has_dynamo_dim_marking", "_specialize_on"):
            setattr(moved, key, value.copy() if isinstance(value, (set, dict)) else value)
    return moved


def _place_companions(p, device):
    """Swaps move only `.data`; companions left on the host trigger a graph break and CheckpointError on recompute."""
    if device is None or device.type in ("cpu", "meta"):
        return
    for name in _STACK_COMPANIONS + _CARD_ONLY_COMPANIONS:
        t = p.__dict__.get(name)
        if isinstance(t, torch.Tensor) and t.device != device and t.device.type != "meta":
            setattr(p, name, _moved(t, device))


def _has_companions(p):
    return callable(getattr(p, "_init_kwargs", None)) and any(
        isinstance(p.__dict__.get(n), torch.Tensor) for n in _STACK_COMPANIONS)


def _packed_value(p, data):
    """Packed stack p's bytes `data` (its host copy) as a stack of p's type with p's companions, so a state dict
    keeps the scales beside the bytes; plain `data` when p has none."""
    if not _has_companions(p):
        return data
    try:
        return type(p)(data, **p._init_kwargs())
    except Exception:
        return data


def _companion_load(p, value, key):
    """Loading `value` into packed stack p (swapped: its bytes go to the host copy): (error, apply), apply putting
    value's companions (scales, global scales) on p. Checked before anything is written, like the stack's copy_."""
    if not _has_companions(p):
        return None, None
    if type(value) is not type(p):
        return (f"Unsloth: cannot load {type(value).__name__} into the packed {type(p).__name__} {key}: its scales "
                "would be left stale. Load a state_dict taken from a packed model."), None
    mine, theirs = p._init_kwargs(), value._init_kwargs()
    copies, attrs = [], {}
    for k, v in mine.items():
        src = theirs.get(k)
        if isinstance(v, torch.Tensor) or isinstance(src, torch.Tensor):
            if not (isinstance(v, torch.Tensor) and isinstance(src, torch.Tensor)) or src.shape != v.shape \
                    or src.dtype != v.dtype:
                return f"Unsloth: packed expert stacks with different layouts cannot be copied ({key}: {k})", None
            copies.append((v, src))
        elif k.endswith("_dtype"):
            attrs[k] = src
        elif v != src:
            # Layout, including the global scale convention (packed_global_mode), as the stack's own copy_ checks.
            return f"Unsloth: packed expert stacks with different layouts cannot be copied ({key}: {k})", None

    def apply():
        with torch.no_grad():
            for dst, src in copies:
                # In place: the card copy every fetch and snapshot reads.
                dst.copy_(src)
        for k, v in attrs.items():
            setattr(p, k, v)
    return None, apply


def _place_buffers(layer, device):
    """Swaps move only parameters: host buffers (a GGUF linear's input permutation) go to the layer's card once."""
    if device is None or device.type in ("cpu", "meta"):
        return
    for module in layer.modules():
        if getattr(module, "_unsloth_host_kept", False):
            continue
        for name, b in list(module._buffers.items()):
            if isinstance(b, torch.Tensor) and b.device.type == "cpu":
                module._buffers[name] = _moved(b, device)


def _held(p):
    """The tensor that owns p's bytes on this rank: the local shard of a DTensor (tensor parallel), else p itself."""
    local = getattr(p, "_local_tensor", None)
    return p if local is None else local


def _as_held(p, value):
    """`value`, a host copy of _held(p), as the kind of tensor p is: a DTensor's shard goes back into a DTensor."""
    if _held(p) is p:
        return value
    return type(p)(value, p._spec, requires_grad = False)


class _KeepShards:
    """module._apply for a module with swapped DTensor shards: `.to(device)` gives a DTensor a new local tensor, which
    the swap engine does not know. The old one goes back, so a move leaves swapped shards alone, as it does plain weights."""

    def __init__(self, module, names):
        self.module, self.names = module, names
        module.__dict__["_apply"] = self

    def __call__(self, fn, *args, **kwargs):
        held = {n: _held(p) for n in self.names if (p := self.module._parameters.get(n)) is not None}
        ids = {id(self.module._parameters[n]) for n in held}

        def keep(t):
            return _as_held(t, _held(t)) if id(t) in ids else fn(t)   # dtype and device metadata follow the shard

        out = type(self.module)._apply(self.module, keep, *args, **kwargs)
        for n, local in held.items():
            p = self.module._parameters[n]
            if _held(p) is not p:
                p._local_tensor = local
        return out

    def remove(self):
        if self.module.__dict__.get("_apply") is self:
            del self.module.__dict__["_apply"]


def _swappable(module):
    kept = {id(p) for m in module.modules() if getattr(m, "_unsloth_host_kept", False) for p in m.parameters()}
    out = []
    for name, p in module.named_parameters(recurse = True):
        if p.requires_grad or "lora_" in name or id(p) in kept:
            continue
        out.append((name, _held(p)))
    return out


def _own_storage(t):
    """View of `t` on its own storage: torch.save would write the whole arena; safetensors would see the sharing."""
    if t.device.type == "cuda":
        # A layer held raw on its card (promote_disk_to_vram, the raw VRAM tier) views one region in mixed dtypes,
        # which torch.save refuses: read it back to the host, as the disk tier does.
        return t.cpu()
    if t.device.type != "cpu" or t.numel() == 0 or not t.is_contiguous():
        return t
    try:
        raw = torch.from_numpy(t.detach().reshape(-1).view(torch.uint8).numpy())
        return raw.view(t.dtype).view(t.shape)
    except Exception:
        return t


def _copy_keeping_mode(dst, src):
    """dst.copy_(src) under dst's own inference mode; no_grad inside, as inference_mode(False) re-enables grad."""
    with torch.inference_mode(dst.is_inference()), torch.no_grad():
        dst.copy_(src)


def _restore_raw_weights(b):
    """Each of block b's weights back in its own storage on its card from the raw copy: all copies first, then
    rebind, so an OOM midway leaves every weight as it was."""
    out = [h.to(d, copy = True) for h, d in zip(b.host, b.devices)]
    for p, t in zip(b.params, out):
        p.data = t


def _own_slot_weights(b):
    """Each of resident block b's weights out of its pool slot into its own storage on the same card (all copies
    first, then rebind). No room for the copy: the weights keep viewing the slot, as before."""
    try:
        out = [p.data.clone() for p in b.params]
    except torch.cuda.OutOfMemoryError:
        return
    for p, t in zip(b.params, out):
        p.data = t
    b.slot = None


def _card(d):
    d = torch.device(d)
    return torch.device(d.type, torch.cuda.current_device()) if d.type == "cuda" and d.index is None else d


class _GraphUse:
    # entered: a backward reached this call's output (else the input-grad hook is a partial backward).
    __slots__ = ("__weakref__", "entered")

    def __init__(self):
        self.entered = False


# A use no graph holds (checkpointed forwards): releases unless another use is live.
_UNHELD_USE = _GraphUse()
_UNHELD_USE.entered = True


class _Block:
    __slots__ = ("params", "host", "devices", "index", "streams", "events", "resident", "slot", "sig",
                 "pending", "layout", "sizes", "src", "empties", "host_buf", "home",
                 "t_copy", "copy_open", "copy_pending", "marks", "mark_open", "codec", "decoders",
                 "disk", "disk_store", "disk_runs", "disk_state", "disk_ready", "disk_futs", "stage", "tier",
                 "fences", "auto_region", "pkey", "where", "ram_copy")

    def __init__(self, layer, streams, device, shared = ()):
        self.params, self.host, self.devices = [], [], []
        index = {}
        for name, p in _swappable(layer):
            if id(p) in shared:
                continue
            index[id(p)] = len(self.params)
            self.params.append(p)
            self.devices.append(device if p.data.device.type in ("cpu", "meta") else p.data.device)
        self.index = index
        self.where = [(m, name, index[id(_held(p))]) for m in layer.modules() for name, p in m._parameters.items()
                      if p is not None and id(_held(p)) in index]
        refs = [_disk().disk_ref(p) if getattr(p, "_unsloth_disk", None) is not None else None for p in self.params]
        # Small 1-D weights (norms, biases) go last, in every block alike so identical layers share one slot
        # signature: a layer spilled at load kept them in RAM (refs None), and they fill the tail its spill reserved.
        tail = {k for k, p in enumerate(self.params) if _stays_in_ram(p)}
        self.layout, self.sizes = _slot_layout(self.params, self.devices, tail)
        for d in self.devices:
            if d not in streams:
                streams[d] = torch.cuda.Stream(device = d)
        self.streams = streams
        self.events = {d: torch.cuda.Event(enable_timing = _TIMING) for d in self.sizes}
        self.t_copy = {d: torch.cuda.Event(enable_timing = True) for d in self.sizes} if _TIMING else None
        self.copy_open = False
        self.copy_pending = []
        # Compute-stream marks: before the wait, after it, after the layer ran.
        self.marks = tuple(torch.cuda.Event(enable_timing = True) for _ in range(3)) if _TIMING else None
        self.mark_open = 0
        self.empties = [torch.empty(0, device = d, dtype = p.dtype) for p, d in zip(self.params, self.devices)]
        self.resident = True
        self.slot = None
        # Ran with grad on and autograd holds its weights until the backward hook fires.
        self.pending = False
        self.src, self.host_buf = {}, {}
        # {device: RegionCodec} for regions stored compressed; their host copies decode on demand (host_views).
        self.codec, self.decoders = {}, None
        self.home = self.devices[0] if self.devices else None
        self.sig = tuple((tuple(p.shape), p.dtype, d, off) for p, d, off in zip(self.params, self.devices, self.layout))
        self.pkey = self.sig
        self.disk, self.disk_store, self.disk_runs, self.disk_state = None, None, (), 0
        self.auto_region = None
        self.disk_ready, self.disk_futs, self.stage, self.tier = {}, None, None, None
        self.fences = None
        self.ram_copy = None
        if any(r is not None for r in refs):
            # The load-time spill keeps small 1-D weights (norms, biases) in host RAM; they join the region here,
            # in whatever dtype they have now. Anything else missing a ref is a layer only partly spilled.
            if any(r is None and (p.device.type == "meta" or not _stays_in_ram(p)) for p, r in zip(self.params, refs)):
                raise RuntimeError("Unsloth: offload_layers found a layer only partly spilled to disk.")
            self.set_disk(refs)

    def set_disk(self, refs):
        """Serve this block from the spill file (rewritten once if its layout differs from the slot's). A None
        ref is a weight still in memory (kept out of the load-time spill): it is written into the region."""
        mod = _disk()
        store = next(r.store for r in refs if r is not None)
        if len(self.sizes) != 1:
            raise RuntimeError("Unsloth: offload_layers serves a layer from disk only when it fetches onto one card.")
        refs = self._recast_refs(refs)
        bases = {r.offset - off for r, off in zip(refs, self.layout) if r is not None}
        rewrite = any(r is not None and r.store is not store for r in refs) or len(bases) != 1 \
            or next(iter(bases)) % mod.ALIGN
        at = None
        recast = [(p, r) for p, r in zip(self.params, refs) if r is not None and r.dtype != p.dtype]
        if recast and not rewrite:
            region = min((r.region for r in refs if r is not None and r.region is not None), default = None)
            # Same layout and the region it was spilled in holds it: rewritten where it is, not appended (the disk
            # was sized for one copy).
            if not isinstance(store, getattr(mod, "CheckpointRegion", ())) and region is not None \
                    and self.nbytes() <= region and all(r.dtype.itemsize == p.dtype.itemsize for p, r in recast):
                at = next(iter(bases))
        rewrite = rewrite or bool(recast)
        old = refs
        if not rewrite and any(r is None for r in refs):
            refs = self._fill_tail(refs, store, next(iter(bases)))
            rewrite = any(r is None for r in refs)
        if rewrite:
            hold = []
            pieces = []
            for p, r, off in zip(self.params, refs, self.layout):
                if r is None:
                    pieces.append((p.data, off))
                    continue
                if not r.nbytes:
                    continue
                buf, owner = mod.read_bytes(r.store, r.offset, r.nbytes)
                hold.append(owner)
                piece = buf.view(r.dtype).view(r.shape)
                if r.dtype != p.dtype:
                    # Spilled before a dtype cast of its placeholder: written in the dtype the layer now has.
                    piece = piece.to(p.dtype)
                    hold.append(piece)
                pieces.append((piece, off))
            base = store.write_region(pieces, self.nbytes(), at = at)
            refs = [mod.DiskRef(store, base + off, p.data.nbytes, tuple(p.shape), p.dtype)
                    for p, off in zip(self.params, self.layout)]
            if at is not None:
                # The load-time bytes are gone: a retry after a failed install must read the new ones.
                for p, r, off in zip(self.params, old, self.layout):
                    if r is not None:
                        p._unsloth_disk = mod.DiskRef(store, base + off, p.data.nbytes, tuple(p.shape), p.dtype,
                                                      placeholder = p.data, region = r.region)
            del hold, pieces
        else:
            base = next(iter(bases))
        self.disk = {"refs": refs, "base": base}
        self.disk_store = store
        self.disk_runs = ((base, mod._round_up(self.nbytes()), 0),)

    def _recast_refs(self, refs):
        """Refs of weights whose placeholder was cast to another dtype after the load-time spill (same element size,
        so the layout is unchanged) rewritten in the new dtype: on a region read in place, only those weights go to
        the spill file, mapped over the region; anything else is converted by set_disk's region rewrite."""
        mod = _disk()
        region = getattr(mod, "CheckpointRegion", None)
        out = list(refs)
        for k, (p, r) in enumerate(zip(self.params, refs)):
            if r is None or r.dtype == p.dtype or not r.nbytes:
                continue
            if region is None or not isinstance(r.store, region) or r.dtype.itemsize != p.dtype.itemsize:
                continue
            buf, owner = mod.read_bytes(r.store, r.offset, r.nbytes)
            data = buf.view(r.dtype).view(r.shape).to(p.dtype)
            del buf, owner
            r.store.write_region([(data, 0)], data.nbytes, at = r.offset)
            out[k] = mod.DiskRef(r.store, r.offset, data.nbytes, tuple(p.shape), p.dtype, region = r.region)
            # The bfloat16 bytes are gone: a retry after a failed install must read the new ones.
            p._unsloth_disk = mod.DiskRef(r.store, r.offset, data.nbytes, tuple(p.shape), p.dtype,
                                          placeholder = p.data, region = r.region)
        return out

    def _fill_tail(self, refs, store, base):
        """Write the in-memory weights (None refs) into the tail their load-time spill reserved, in place.
        Returns the refs, still holding None when the tail cannot take them (then the region is rewritten)."""
        mod = _disk()
        kept = [(p, off) for p, r, off in zip(self.params, refs, self.layout) if r is None]
        region = min((r.region for r in refs if r is not None and r.region is not None), default = None)
        lo = min(off for _, off in kept)
        hi = max(off + p.data.nbytes for p, off in kept)
        if region is None or lo % mod.ALIGN or hi > region:
            return refs
        store.write_region([(p.data, off - lo) for p, off in kept], hi - lo, at = base + lo)
        return [r if r is not None else mod.DiskRef(store, base + off, p.data.nbytes, tuple(p.shape), p.dtype)
                for p, r, off in zip(self.params, refs, self.layout)]

    def nbytes(self):
        return sum(self.sizes.values())

    def encode_disk(self, encode_device):
        """Rewrite a raw spilled region (spilled at load) encoded, in place: the encoded region is never longer."""
        if not self.disk_compressible() or self.disk is None or self.compressed():
            return False
        # The raw region read back plus its encoding (up to MAX_RATIO of it) are live together: only with that
        # much host RAM free beyond the reserve, else the block stays raw.
        try:
            if _host_free()[1] < 2 * self.nbytes():
                return False
        except Exception:
            return False
        if _reads_in_place(self.disk_store):
            # Its encoding goes to the spill file: without room there the block stays raw, read in place.
            try:
                _disk()._shared_spill(self.nbytes())
            except ValueError:
                return False
        with _no_inference_mode():
            raw, owner = _disk().read_bytes(self.disk_store, self.disk["base"], self.nbytes())
        try:
            return self._store_encoded(raw, encode_device, self.disk_store, self.disk["base"])
        finally:
            del raw, owner

    def _store_encoded(self, raw, encode_device, store, at):
        """Encode the raw region and write it (appended, or over the raw region at `at`). False = keep raw."""
        codec = _codec()
        d = next(iter(self.sizes))
        # A fresh spill encodes over `raw` itself (each chunk is read before its shorter encoding is written), so
        # host RAM holds one region; a rewrite keeps `raw` intact to put back if the write fails.
        out = raw if at is None else None
        try:
            with _no_inference_mode():
                enc = codec.encode_region(raw, device = encode_device, out = out, kind = self.codec_kind())
        except torch.cuda.OutOfMemoryError:
            enc = None
        if enc is None:
            return False
        parts, c = enc
        pieces = [(t, off) for off, t in parts]
        if out is not None:
            pieces.insert(0, (out[:c.body_nbytes], 0))
        try:
            base = store.write_region(pieces, c.nbytes, at = at)
        except BaseException:
            # A region read in place maps a write only once it landed in the spill file: nothing to put back.
            if at is not None and not _reads_in_place(store):
                # The raw bytes may be half overwritten: put them back before giving up.
                store.write_region([(raw, 0)], raw.numel(), at = at)
            raise
        mod = _disk()
        if at is None:
            refs = [mod.DiskRef(store, base + off, p.data.nbytes, p.data.shape, p.data.dtype)
                    for p, off in zip(self.params, self.layout)]
            self.disk = {"refs": refs, "base": base}
            self.disk_store = store
        self.codec[d] = c
        self.disk_runs = ((base, mod._round_up(c.nbytes), 0),)
        return True

    def pack(self, regions):
        """Copy the weights into host `regions` {device: uint8 view}; host[i] become views into them."""
        self.host_buf = regions
        with torch.no_grad():
            for p, d, off in zip(self.params, self.devices, self.layout):
                view = regions[d][off:off + p.data.nbytes].view(p.dtype).view(p.shape)
                _copies().to_ram(p.data, view)
                self.host.append(view)

    def compressible(self):
        return self.disk is None and bool(self.params) and all(p.dtype == torch.bfloat16 for p in self.params)

    def spill(self, encode_device = None, index = None):
        """Write the weights to the spill file and serve the block from disk; encoded when `encode_device` is
        given and the codec takes the region, else raw. With `index`, read in place from the checkpoint instead
        when the spill has no room (or UNSLOTH_OFFLOAD_DISK_INPLACE=1), and first for a GGUF checkpoint (its packed
        blocks as stored: a spill would only duplicate them; UNSLOTH_OFFLOAD_DISK_INPLACE=0 spills them)."""
        mod = _disk()
        store = None
        if encode_device is not None and self.disk_compressible():
            try:
                store = mod._shared_spill(self.nbytes())
            except ValueError:
                # No disk room for a spill: still servable in place from the checkpoint, unencoded.
                if index is None:
                    raise
        if store is not None:
            # Outside inference mode: the encoder writes its output over this scratch.
            with _no_inference_mode(), torch.no_grad():
                raw = torch.zeros(self.nbytes(), dtype = torch.uint8)
                for p, off in zip(self.params, self.layout):
                    raw[off:off + p.data.nbytes].view(p.dtype).view(p.shape).copy_(p.data)
            if self._store_encoded(raw, encode_device, store, None):
                return
            del raw
        if index is not None:
            store = None
            if not getattr(mod, "inplace_always", lambda: False)() and not getattr(index, "gguf", False):
                # The raw spill where it fits; the checkpoint only when the spill has no room.
                try:
                    store = mod._shared_spill(self.nbytes())
                except ValueError:
                    store = None
            if store is None:
                region = mod.inplace_region(index, self.params, self.layout, self.nbytes())
                if region is not None:
                    self.set_disk([mod.DiskRef(region, off, p.data.nbytes, p.data.shape, p.data.dtype)
                                   for p, off in zip(self.params, self.layout)])
                    return
        store = mod._shared_spill(self.nbytes())
        base = store.write_region([(p.data, off) for p, off in zip(self.params, self.layout)], self.nbytes())
        self.set_disk([mod.DiskRef(store, base + off, p.data.nbytes, p.data.shape, p.data.dtype)
                       for p, off in zip(self.params, self.layout)])

    def disk_compressible(self):
        return len(self.sizes) == 1 and bool(self.params) and self.codec_kind() is not None

    def codec_kind(self):
        """How the lossless codec reads this block's region: "bf16" (all bf16), "bytes" (fp8 weights with their
        scales, UNSLOTH_OFFLOAD_DISK_COMPRESS_FP8=0 keeps them raw), or None (raw)."""
        dtypes = {p.dtype for p in self.params}
        if dtypes == {torch.bfloat16}:
            return "bf16"
        fp8 = {getattr(torch, n) for n in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, n)}
        if dtypes & fp8 and dtypes <= fp8 | {torch.bfloat16, torch.float16, torch.float32} and _fp8_compress_requested():
            # Bytes are only ever Huffman coded: with that format off (UNSLOTH_BLOCK_SWAP_CODEC=v1, or a failed
            # self-check) fp8 blocks are plain raw blocks again, with no decoders or encode attempts.
            codec = _codec()
            if codec is not None and getattr(codec, "huff_enabled", lambda: False)():
                return "bytes"
        return None

    def disk_views(self, target = "cpu"):
        """The block's weights read back from disk, on `target`."""
        mod = _disk()
        c = next((c for c in self.codec.values() if c is not None), None) if self.codec else None
        buf, owner = mod.read_bytes(self.disk_store, self.disk["base"], c.nbytes if c is not None else self.nbytes())
        if c is not None:
            buf = _codec().decode_region_cpu(c, buf)
            # The decoder allocated independent CPU storage, so the encoded read can be released before the copies.
            owner = None
        out = []
        for shape, dt, _, off in self.sig:
            n = torch.Size(shape).numel() * torch.empty(0, dtype = dt).element_size()
            v = buf[off:off + n].view(dt).view(shape)
            out.append(v.clone() if torch.device(target).type == "cpu" else v.to(target, copy = True))
        del owner
        return out

    def pack_compressed(self, arena, used, encode_device):
        """Like pack, but each device's region is stored encoded (when that saves bytes) at arena[used:].
        Returns the next free arena offset."""
        codec = _codec()
        self.host_buf = {}
        with torch.no_grad():
            for d, need in self.sizes.items():
                # Zeroed padding: alignment gaps then cost no escapes.
                raw = torch.zeros(need, dtype = torch.uint8)
                for p, pd, off in zip(self.params, self.devices, self.layout):
                    if pd == d:
                        raw[off:off + p.data.nbytes].view(p.dtype).view(p.shape).copy_(p.data)
                # Encoded chunks go straight into the arena (never larger than the raw region they replace).
                dst = arena[used:used + need]
                enc = None
                dev = torch.device(d) if torch.device(d).type == "cuda" else encode_device
                try:
                    enc = codec.encode_region(raw, device = dev, out = dst)
                except torch.cuda.OutOfMemoryError:
                    # No room on the card to encode: store this region raw (the bytes are already assembled).
                    enc = None
                if enc is None:
                    region = dst
                    region.copy_(raw)
                    self.codec[d] = None
                else:
                    parts, c = enc
                    region = arena[used:used + c.nbytes]
                    codec.write_parts(region, parts)
                    self.codec[d] = c
                del raw
                self.host_buf[d] = region
                used += -(-region.numel() // _ALIGN) * _ALIGN
            for p, d, off in zip(self.params, self.devices, self.layout):
                self.host.append(None if self.codec.get(d) is not None else
                                 self.host_buf[d][off:off + p.data.nbytes].view(p.dtype).view(p.shape))
        return used

    def compressed(self):
        return any(c is not None for c in self.codec.values())

    def stored_bytes(self):
        """Bytes this disk block takes on disk: its encoding when compressed, else the raw region."""
        c = next((c for c in self.codec.values() if c is not None), None) if self.codec else None
        return c.nbytes if c is not None else self.nbytes()

    def promote(self, region = None):
        mod = _disk()
        d = next(iter(self.sizes))
        c = self.codec.get(d)
        n = self.stored_bytes()
        with torch.no_grad():
            if region is None:
                region, _ = mod.read_bytes(self.disk_store, self.disk["base"], n)
            else:
                mod.read_into(self.disk_store, self.disk["base"], n, region)
        views = [None if c is not None else
                 region[off:off + torch.Size(shape).numel() * torch.empty(0, dtype = dt).element_size()]
                 .view(dt).view(shape) for shape, dt, _, off in self.sig]
        self.host_buf, self.host = {d: region[:n]}, views
        for p in self.params:
            p.__dict__.pop("_unsloth_disk", None)
        self.disk, self.disk_store, self.disk_runs, self.disk_state = None, None, (), 0
        self.disk_ready, self.disk_futs, self.stage, self.tier = {}, None, None, None

    def in_vram(self):
        """Stored on its card (the compressed VRAM tier) rather than in host RAM or on disk."""
        return any(t.device.type == "cuda" for t in self.host_buf.values())

    def pack_vram(self, decoders):
        """Store the weights on their card, encoded (raw if the codec does not take the region); fetches decode
        them into the slot. With no room on the card for a raw copy of the layer beside the loaded weights, the
        layer is assembled and encoded on the host, and the originals go before the encoding is uploaded; if even
        that does not fit, the install fails and its rollback restores the weights from the host copy."""
        codec = _codec()
        d, need = next(iter(self.sizes.items()))
        meta = [(p.dtype, p.shape, p.data.nbytes) for p in self.params]
        with _no_inference_mode():
            try:
                c, blob = self._pack_vram_on(codec, d, need, d)
            except torch.cuda.OutOfMemoryError:
                c = blob = None
            if blob is None:
                torch.cuda.empty_cache()
                # The host packing holds the raw layer and its encoding at once, outside the host plan (VRAM-tier
                # blocks take no host RAM in it): only with that much free, else the install fails while the
                # originals are still in place.
                try:
                    room = _host_free()[1]
                except Exception:
                    room = 0
                if room < 2 * need:
                    raise torch.cuda.OutOfMemoryError(
                        f"Unsloth: offload_layers {_VRAM_CODEC_ENV}: no VRAM to encode a layer and no host RAM to "
                        f"encode it there ({room / 2**30:.2f} GiB free, {2 * need / 2**30:.2f} GiB needed).")
                c, host = self._pack_vram_on(codec, d, need, torch.device("cpu"))
                try:
                    blob = host.to(d)
                except torch.cuda.OutOfMemoryError:
                    # Room only once the originals are gone (the encoding is never larger than they are).
                    for p, e in zip(self.params, self.empties):
                        p.data = e
                    torch.cuda.empty_cache()
                    try:
                        blob = host.to(d)
                    except torch.cuda.OutOfMemoryError:
                        # Still no room, and the originals are gone: leave the host copy where the install's
                        # rollback (remove) restores the weights from, then fail the install. Serving it from host
                        # RAM instead would pass the host budget this plan was checked against.
                        self.codec[d], self.host_buf = c, {d: host}
                        self.host = [None if c is not None else host[off:off + n].view(dt).view(shape)
                                     for (dt, shape, n), off in zip(meta, self.layout)]
                        self.decoders, self.resident = decoders, False
                        raise
                del host
        self.codec[d] = c
        self.host_buf = {d: blob}
        self.host = [None if c is not None else blob[off:off + n].view(dt).view(shape)
                     for (dt, shape, n), off in zip(meta, self.layout)]
        self.decoders = decoders

    def _pack_vram_on(self, codec, d, need, where):
        """(codec or None, blob on `where`): the layer assembled on `where` and encoded there in place."""
        raw = torch.zeros(need, dtype = torch.uint8, device = where)
        for p, off in zip(self.params, self.layout):
            raw[off:off + p.data.nbytes].view(p.dtype).view(p.shape).copy_(p.data)
        # Each chunk is read before its shorter encoding is written over it. Fixed width: the format
        # decode_resident reads straight from the card.
        enc = codec.encode_region(raw, device = where, out = raw, fixed_width = True)
        if enc is None:
            # `raw` may be partly overwritten by a refused encoding: assemble it again.
            for p, off in zip(self.params, self.layout):
                raw[off:off + p.data.nbytes].view(p.dtype).view(p.shape).copy_(p.data)
            return None, raw
        parts, c = enc
        codec.write_parts(raw, parts)
        return c, raw[:c.nbytes].clone()

    def wire_bytes(self):
        return sum(t.numel() for t in self.host_buf.values())

    def _region_on(self, d, target):
        """Region d's raw bytes on `target` (decoded on card d when it is compressed)."""
        with _no_inference_mode():
            return self._region_on_impl(d, target)

    def _region_on_impl(self, d, target):
        c = self.codec.get(d)
        if c is None:
            return self.host_buf[d].to(target, copy = True) if torch.device(target).type != "cpu" else self.host_buf[d]
        dec = (self.decoders or {}).get(d)
        to_cpu = torch.device(target).type == "cpu"
        if dec is not None:
            try:
                with _no_inference_mode():
                    out = torch.empty(c.raw_nbytes, dtype = torch.uint8, device = d)
                    stream = self.streams[d]
                    stream.wait_stream(torch.cuda.current_stream(d))
                    done = torch.cuda.Event()
                    dec.fetch(c, self.host_buf[d], out, stream, done)
                    torch.cuda.current_stream(d).wait_event(done)
                    return out if torch.device(target) == torch.device(d) else out.to(target)
            except torch.cuda.OutOfMemoryError:
                if not to_cpu:
                    raise
        out = _codec().decode_region_cpu(c, self.host_buf[d].cpu())
        return out if to_cpu else out.to(target)

    def host_views(self, target = "cpu"):
        """The block's weights from the host copy (decoded when compressed). Views of one buffer per device."""
        if self.disk is not None:
            return self.disk_views(target)
        if not self.compressed() and torch.device(target).type == "cpu":
            return self.host
        regions = {d: self._region_on(d, target) for d in self.host_buf}
        with _no_inference_mode():
            return [regions[d][off:off + torch.Size(shape).numel() * torch.empty(0, dtype = dt).element_size()]
                    .view(dt).view(shape) for shape, dt, d, off in self.sig]

    def evict(self):
        if not self.resident:
            return
        if self.disk_state:
            self.tier.cancel(self)
        for p, e in zip(self.params, self.empties):
            p.data = e
        self.resident = False
        self.pending = False
        freed, self.slot = self.slot, None
        return freed

    def prefetch(self, slot):
        if self.resident:
            return
        bufs, views = slot
        if self.disk is not None:
            self._prefetch_disk(slot)
            return
        if self.copy_open:
            # The last copy is still in flight: keep its events for _harvest_copy, record this one on new ones.
            self.copy_pending.append((self.t_copy, self.events))
            self.t_copy = {d: torch.cuda.Event(enable_timing = True) for d in self.sizes}
            self.events = {d: torch.cuda.Event(enable_timing = True) for d in self.sizes}
        for d, event in self.events.items():
            stream = self.streams[d]
            stream.wait_stream(torch.cuda.current_stream(d))
            with torch.cuda.stream(stream):
                if self.t_copy is not None:
                    self.t_copy[d].record(stream)
                c = self.codec.get(d)
                # The slot may still be written by a compressed block's decode that was stolen before compute
                # waited for it (an interrupted step): order this fetch after it.
                _wait_fence(self, bufs[d], stream)
                if c is None:
                    bufs[d].copy_(self.host_buf[d], non_blocking = True)
                    event.record(stream)
            if c is not None:
                dec = self.decoders[d]
                blob = self.host_buf[d]
                if (blob.device == bufs[d].device and getattr(c, "kind", "v1") == "v1" and dec.use_triton
                        and _vram_direct_decode()):
                    # Compressed VRAM tier: decode straight from the card-resident encoding on the decode stream.
                    dec.stream.wait_stream(stream)
                    try:
                        _codec().decode_resident(c, blob, bufs[d], dec.stream, event)
                        dec.fetches += 1
                    except Exception as e:
                        if type(e).__module__.startswith("torch._dynamo") or isinstance(e, torch.cuda.OutOfMemoryError):
                            raise
                        dec.use_triton, dec.failed = False, repr(e)[:300]
                        dec.fetch(c, blob, bufs[d], stream, event)
                else:
                    # Compressed bytes over the bus, decoded into the slot on the card's decode stream.
                    dec.fetch(c, blob, bufs[d], stream, event)
                _set_fence(self, bufs[d], event)
        self.copy_open = self.t_copy is not None
        for p, v in zip(self.params, views):
            p.data = v
        self.slot = slot
        self.resident = True

    def _prefetch_disk(self, slot):
        # The card copy (enqueued once the read lands) waits on this event: the slot's previous user.
        if self.copy_open or getattr(self, "copy_pending", None):
            self.copy_pending.append((self.t_copy, self.events))
            self.t_copy = {d: torch.cuda.Event(enable_timing = True) for d in self.sizes} if _TIMING else None
            self.events = {d: torch.cuda.Event(enable_timing = _TIMING) for d in self.sizes}
            self.copy_open = False
        else:
            # Fresh events: the compute stream must never wait on one recorded for an earlier fetch.
            self.events = {d: torch.cuda.Event(enable_timing = _TIMING) for d in self.sizes}
        self.disk_ready = {}
        for d in self.sizes:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(d))
            self.disk_ready[d] = ev
        for p, v in zip(self.params, slot[1]):
            p.data = v
        self.slot = slot
        self.resident = True
        self.disk_state = 1
        self.tier.submit(self)

    def wait(self):
        if self.disk_state:
            # Waiting on a not yet recorded event is a no-op: enqueue the copy first.
            self.tier.complete(self)
        for d, event in self.events.items():
            torch.cuda.current_stream(d).wait_event(event)


def _wait_fence(block, buf, stream):
    """Order `stream` after the last decode into slot buffer `buf` that a released block left behind."""
    fences = getattr(block, "fences", None)
    ev = fences.pop(buf.data_ptr(), None) if fences else None
    if ev is not None:
        stream.wait_event(ev)


def _set_fence(block, buf, event):
    """A decode into slot buffer `buf` was just submitted (it completes at `event`, on a codec stream): the next
    fetch into that buffer waits for it, whichever block holds the slot by then."""
    fences = getattr(block, "fences", None)
    if fences is not None:
        fences[buf.data_ptr()] = event


def _to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj if obj.device == device else obj.to(device, non_blocking = True)
    if isinstance(obj, (tuple, list)):
        moved = [_to_device(o, device) for o in obj]
        return type(obj)(*moved) if hasattr(obj, "_fields") else type(obj)(moved)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj


def _opaque(hook):
    # Stream copies, event waits and `.data` swaps cannot be traced; compiled callers break around hooks.
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    return disable(hook) if disable is not None else hook


def _output_logits(output):
    out = getattr(output, "logits", None)
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(output, (tuple, list)):
        # return_dict = False with labels puts the scalar loss first and the logits second.
        tensors = [t for t in output[:2] if isinstance(t, torch.Tensor)]
        return max(tensors, key = lambda t: t.numel(), default = None)
    return output


def swap_indices(total, n, placement = "spread"):
    """"spread": evenly spaced, ending at the last layer (each copy hides behind total / n layers); "tail": last n."""
    n = max(0, min(int(n), total))
    if placement == "tail":
        return list(range(total - n, total))
    return [(k + 1) * total // n - 1 for k in range(n)]


# Installed controllers, for offload_active(): dataset workers must not fork while one is live.
_LIVE_SWAPS = weakref.WeakSet()


def offload_active():
    """Whether an installed BlockSwap holds layers in this process. Its host weights are page-locked in place
    (cudaHostRegister), and Linux copies page-locked anonymous pages into every forked child at fork time instead
    of sharing them copy-on-write, so each `Dataset.map` worker would duplicate the whole host tier; its copy,
    prefetch and disk threads may also hold locks a forked child inherits locked. dataset_num_proc reads this."""
    try:
        return any(sw.blocks for sw in list(_LIVE_SWAPS))
    except Exception:
        return False


def _swapped_blocks_of(params):
    ids = {id(_held(p)) for p in params}
    if not ids:
        return []
    return [(sw, b) for sw in list(_LIVE_SWAPS) for b in list(sw.blocks) if any(id(p) in ids for p in b.params)]


@contextmanager
def swapped_weights_resident(module):
    held = []
    try:
        for sw, b in _swapped_blocks_of(module.parameters()):
            was = b.resident
            sw._fetch(b, steal = True)
            b.wait()
            held.append((sw, b, was))
        yield
    finally:
        for sw, b, was in reversed(held):
            if not was and sw.blocks:
                sw._release(b)


@contextmanager
def deferred_swapped_state_dict():
    """`state_dict()` inside this scope hands out a meta stand-in for each weight of a disk-backed or compressed
    block instead of reading the whole block back to the host. Yields `resolve(value)`: None when `value` is no
    stand-in, else the weight read from its resident block (enter `swapped_weights_resident` on its layer first;
    the value views the reused slot, so copy it before the next layer is fetched). For an export that fetches
    every layer anyway: the eager read would be a second read of each such block, every copy held until the
    state dict is dropped. Keys, aliases and renamed child keys are the ones a plain `state_dict()` gives."""
    prev = getattr(_ADAPTER_SAVE, "deferred", None)
    refs = _ADAPTER_SAVE.deferred = {}
    try:
        yield functools.partial(_resolve_deferred, refs)
    finally:
        _ADAPTER_SAVE.deferred = prev


def _resolve_deferred(refs, value):
    ref = refs.get(id(value))
    if ref is None or ref[0] is not value:
        return None
    _, b, p, packed = ref
    if not b.resident:
        raise RuntimeError("Unsloth: a deferred swapped weight was read outside its layer's resident scope.")
    with _no_inference_mode():
        return _packed_value(p, p.data) if packed else p.data


def remove_block_swaps(model):
    found = {id(sw): sw for sw, _ in _swapped_blocks_of(model.parameters())}
    for sw in found.values():
        sw.remove()
    return len(found)


_ADAPTER_SAVE = threading.local()


def _adapter_save_keeps_no_frozen_weight(model, state_dict, adapter_name):
    if state_dict is not None:
        return False
    try:
        config = model.peft_config[adapter_name]
        from peft.utils import PeftType
    except Exception:
        return False
    return (
        config.peft_type == PeftType.LORA
        and getattr(config, "bias", None) == "none"
        and not getattr(config, "modules_to_save", None)
        and getattr(config, "trainable_token_indices", None) is None
    )


def _wrap_adapter_state_dict(original):
    @functools.wraps(original)
    def get_peft_model_state_dict(model, state_dict = None, adapter_name = "default", *args, **kwargs):
        prev = getattr(_ADAPTER_SAVE, "left", None)
        left = set() if _adapter_save_keeps_no_frozen_weight(model, state_dict, adapter_name) else None
        _ADAPTER_SAVE.left = left
        try:
            out = original(model, state_dict, adapter_name, *args, **kwargs)
            if left and any(id(v) in left for v in out.values()):
                _ADAPTER_SAVE.left = None
                return original(model, state_dict, adapter_name, *args, **kwargs)
            return out
        finally:
            _ADAPTER_SAVE.left = prev
    get_peft_model_state_dict._unsloth_block_swap = True
    return get_peft_model_state_dict


def _live_swaps_of(model):
    return {id(sw): sw for sw, _ in _swapped_blocks_of(model.parameters())} if _LIVE_SWAPS else {}


def _wrap_peft_merge(original, name):
    """Merging into a swapped layer is lost (a placeholder, or a slot the next fetch overwrites)."""
    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        model = getattr(self, "model", None)
        live = _live_swaps_of(model) if isinstance(model, torch.nn.Module) else {}
        if live and name == "merge_adapter":
            raise RuntimeError(
                "Unsloth: merge_adapter() cannot merge LoRA into layers offload_layers swaps to host memory. Save "
                "the adapter, or call unsloth_zoo.block_swap.remove_block_swaps(model) first (it moves every layer "
                "back to the GPU), or use merge_and_unload()."
            )
        if live and kwargs.get("merge", args[0] if args else True):
            for sw in live.values():
                sw.remove()
            print("Unsloth: offload_layers moved the swapped layers back to the GPU to merge the adapters.")
        return original(self, *args, **kwargs)
    wrapped._unsloth_block_swap = True
    return wrapped


def _patch_peft_merge():
    try:
        from peft.tuners.tuners_utils import BaseTuner
    except Exception:
        return
    classes = [BaseTuner]
    try:
        from peft.tuners.lora import LoraModel
        classes.append(LoraModel)
    except Exception:
        pass
    for cls in classes:
        for name in ("merge_adapter", "_unload_and_optionally_merge"):
            original = cls.__dict__.get(name)
            if original is None or getattr(original, "_unsloth_block_swap", False):
                continue
            setattr(cls, name, _wrap_peft_merge(original, name))


def _patch_peft_adapter_save():
    """Wrap peft's get_peft_model_state_dict (and the names peft re-exports it under) once."""
    try:
        sl = importlib.import_module("peft.utils.save_and_load")
    except Exception:
        return
    original = sl.get_peft_model_state_dict
    if getattr(original, "_unsloth_block_swap", False):
        return
    wrapped = _wrap_adapter_state_dict(original)
    for name, mod in list(sys.modules.items()):
        if (name == "peft" or name.startswith("peft.")) and getattr(mod, "get_peft_model_state_dict", None) is original:
            setattr(mod, "get_peft_model_state_dict", wrapped)


class BlockSwap:
    """Install on a layer list; layers at `n` (a count or explicit indices) live on the host.
    `prefetch_depth = "auto"` starts at 1 and deepens while copies stall a step that could hide them; `model`
    (found automatically for lists from `find_decoder_layers`) lets it see the step peak after the last layer."""

    # Defaults for instances built without __init__ (the scheduler tests).
    total = 0
    current = None
    _auto = False
    _settled = True
    _step_queued = False
    _steps = 0
    _last_stall = None
    _sampled = 0
    _tot = None
    _auto_codec = False
    _layer_major_seen = False
    _codec_seen = None
    _codec_from = 0
    _codec_share = None
    _auto_switched = False
    _seen = None
    _adapt_seen = None
    _step_peak = None
    _last_peak = None
    _optimizer_reserve = {}
    _reserve_owner = None
    _reserve_layers = ()
    _hwm_fresh = False
    _hwm_base = {}
    _peak_devs = ()
    _to_spill = frozenset()
    _vram = frozenset()
    _vram_decoders = {}
    _spill_hold = None
    _disk_tier = None
    _disk_seen = {}
    _disk_decoders = {}
    _owner = None
    _experts = None
    _experts_declined = False
    _ckpt_index = None

    def __init__(self, layers, n, prefetch_depth = 2, device = None, placement = "tail", model = None):
        self.blocks, self.handles = [], []
        auto = prefetch_depth == "auto"
        # Auto tunes from the timing events; with UNSLOTH_OFFLOAD_STATS=0 it is the fixed default.
        self._auto = auto and _TIMING
        self._settled = not self._auto
        self._step_queued = False
        self.depth = _resolved_depth(prefetch_depth)
        self.total = len(layers)
        self._tot = dict.fromkeys(_STAT_KEYS, 0.0)
        self._seen = dict(self._tot)
        self._adapt_seen = dict(self._tot)
        self.streams = {}
        self.free = {}
        self._grew = False
        self._chunks = []
        self.pinned_bytes = 0
        self._decoders = {}
        self._compress = False
        self._compress_note = None
        if isinstance(n, int):
            self.indices = swap_indices(len(layers), n, placement)
        else:
            self.indices = sorted({int(i) % len(layers) for i in n})
        self.pos = {li: k for k, li in enumerate(self.indices)}
        self.start = self.indices[0] if self.indices else len(layers)
        self._input_hooked = [False] * len(self.indices)
        # Graph task a grad-on forward of each block ran in (-1: not inside a backward).
        self._forward_task = [-1] * len(self.indices)
        self._ckpt_wrapped = weakref.WeakSet()
        self.spans_devices, self.layer_device = False, None
        if not self.indices:
            # Still a host session (with nothing pending): other local ranks then read this rank as done with it,
            # and every rank's session count stays in step.
            _begin_host_session()
            _end_host_session()
            return
        try:
            from .kept_outputs import layers_offloaded
            layers_offloaded()
        except ImportError:   # this file loaded on its own
            pass
        swapped = [layers[i] for i in self.indices]
        # A param shared by two layers stays on the card: evicting it under one empties it for the other.
        owners = {}
        for li, layer in enumerate(layers):
            for _, p in _swappable(layer):
                owners.setdefault(id(p), set()).add(li)
        shared = {pid for pid, o in owners.items() if len(o) > 1}
        for li, layer in enumerate(layers):
            name = next((n for n, p in layer.named_parameters() if p.requires_grad and _has_disk_ref(p)), None)
            if name is not None:
                raise ValueError(
                    f"Unsloth: layer {li}'s weight {name} lives in offload_layers' disk tier, which holds frozen "
                    "weights only (LoRA / QLoRA). Full finetuning needs every trained weight in GPU or host RAM."
                )
        # Accelerate leaves layers that did not fit at load on `meta`, with the real weights behind its hooks.
        for li in self.indices:
            name = next((n for n, p in _swappable(layers[li])
                         if p.device.type == "meta" and id(p) not in shared and not _has_disk_ref(p)), None)
            if name is not None:
                raise ValueError(
                    f"Unsloth: offload_layers cannot swap layer {li}: its weight {name} is on the meta device, "
                    "so the model did not fit on the GPU at load and accelerate offloaded it to CPU or disk. "
                    "Pass offload_layers to from_pretrained instead, so those layers load straight to host memory."
                )
        # After the meta check, which must refuse before any CUDA call.
        if device is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            # One canonical key: params report cuda:N, so a bare "cuda" would split peaks and homes in two.
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.blocks = [_Block(layer, self.streams, self.device, shared) for layer in swapped]
        self._plan_pools()
        self._disk_tier, self._to_spill, self._disk_seen, self._disk_decoders = None, set(), {}, {}
        # Every card a block's frozen weights land on gets slots, not only its home card.
        self._peak_devs = sorted({torch.device(dv) for b in self.blocks for dv in (*b.sizes, b.home) if dv is not None
                                  and torch.device(dv).type == "cuda"}, key = lambda d: d.index or 0)
        _begin_host_session()
        # Weights already in host RAM are released as their block is packed. On Linux the registered arena is
        # pageable and fills block by block, so only a couple of blocks are ever held twice (Flash-Next: 79.5 GiB
        # of host layers packed with 34.5 GiB still free); Windows commits that arena up front, so no credit there.
        # The chunked fallback allocates one chunk at a time and releases each block's original right after
        # packing it, so on top of the originals it holds at most one chunk and the block being packed.
        # Per storage: a CPU tensor shared by several selected layers is released (and credited) once.
        # A storage is freed only once every tensor on it is gone: credit only one that lives in a single swapped
        # layer's swappable weights (a 10 GiB storage viewed by ten layers stays resident until the last is packed,
        # and one also viewed from outside the swapped weights is never freed by packing).
        # The whole model when it is known, passed or inferred from find_decoder_layers: an alias outside the
        # decoder list (a tied head, a model-level buffer) keeps the storage alive just the same.
        owner = model
        if owner is None:
            try:
                owner = _LAYER_OWNERS.get(layers)
            except TypeError:  # a plain list of layers
                owner = None
            owner = owner() if owner is not None else None
        self._owner = weakref.ref(owner) if owner is not None else None
        host_storages, users = _creditable_host_storages(swapped, layers, owner)
        # A file-backed (mmap) storage is page cache that available RAM already counts: no extra headroom.
        file_backed = _file_backed_ranges()
        # Per block, the credited bytes its packing gives back: the ledger tracks what is still to come from that.
        self._host_credit = [0] * len(swapped)
        for ptr, n in host_storages.items():
            if not _in_ranges(ptr, file_backed):
                self._host_credit[next(iter(users[ptr]))] += n
        # Peak is the largest committed through block k minus released before k, not total less
        # credits.
        # Blocks kept on the card, encoded (UNSLOTH_OFFLOAD_VRAM_CODEC=1): they take no host RAM.
        self._vram_decoders = {}
        self._vram = self._vram_plan()

        def host_walk():
            on_disk = [b.disk is not None or k in self._to_spill or k in self._vram for k, b in enumerate(self.blocks)]
            sizes = [0 if d else b.nbytes() for b, d in zip(self.blocks, on_disk)]
            if not _can_register():
                commits = _chunked_commits([{} if d else b.sizes for b, d in zip(self.blocks, on_disk)])
            elif _arena_commits_up_front() and not self._per_block_pack:
                # Windows commits the whole registered arena up front.
                commits = [sum(sizes)] * len(sizes)
            else:
                # Linux's arena and the per-block buffers commit as they fill, so their commits accumulate.
                commits = list(itertools.accumulate(sizes))
            credits = self._host_credit
            if getattr(self, "_spill_first", False):
                # Spilled before packing starts: their originals are freed up front (on_host), not along the walk.
                credits = [0 if k in self._to_spill else c for k, c in enumerate(credits)]
            # A block's worth of margin over the walk, for release lag; never above committing everything.
            walk = _HostWalk(commits, credits, max(sizes, default = 0))
            need = commits[-1] if commits else 0
            return sizes, walk, need, walk.pending(-1), need - sum(sizes)

        self._per_block_pack = False
        self._staging_slots = 2
        sizes, self._host_walk, need, peak, slack = host_walk()
        try:
            # Before the host check: compressing packs through one raw region of scratch at a time.
            self._compress = self._compress_check()
        except Exception:
            self._compress = False
        if not self._compress:
            self._decoders = {}
        # The first fit can turn compression off (and drop its decoders): the one-slot retry starts from here again.
        compress0, decoders0, note0 = self._compress, self._decoders, getattr(self, "_compress_note", None)

        def fit():
            nonlocal sizes, need, peak, slack
            self._encode_scratch = 0
            if self._compress:
                self._encode_scratch = max((b.nbytes() for k, b in enumerate(self.blocks)
                                            if b.compressible() and k not in self._vram), default = 0)
            staging = self._staging_bytes()
            try:
                try:
                    self._host_own = _check_host_fit(sizes, on_host = need - peak,
                                                     slack = slack + self._encode_scratch, staging = staging)
                except ValueError:
                    if not self._compress:
                        raise
                    # Fits raw but not with the encoder's scratch: swap raw rather than refuse.
                    self._compress, self._decoders, self._encode_scratch = False, {}, 0
                    self._compress_note = "no host room for the encoder's scratch"
                    self._host_own = _check_host_fit(sizes, on_host = need - peak, slack = slack, staging = staging)
            except ValueError as e:
                fitted = False
                if _arena_commits_up_front() and _can_register() and any(self._host_credit):
                    # Try per-block packing before refusing or spilling: one arena would hold host-loaded layers twice.
                    self._per_block_pack = True
                    sizes, self._host_walk, need, peak, slack = host_walk()
                    try:
                        self._host_own = _check_host_fit(sizes, on_host = need - peak, slack = slack,
                                                         staging = staging)
                        fitted = True
                        self._compress, self._decoders, self._encode_scratch = False, {}, 0
                        print("Unsloth: offload_layers packs the layers already in host RAM one block at a time: "
                              "a single buffer for all of them would hold them twice while packing.")
                    except ValueError:
                        self._per_block_pack = False
                        sizes, self._host_walk, need, peak, slack = host_walk()
                if not fitted:
                    if not self._plan_disk(e):
                        raise
                    self._compress, self._decoders, self._encode_scratch = False, {}, 0
                    self._spill_first = True
                    while True:
                        sizes, self._host_walk, need, peak, slack = host_walk()
                        freed = sum(self._host_credit[k] for k in self._to_spill if k < len(self._host_credit))
                        try:
                            self._host_own = _check_host_fit(sizes, on_host = need - peak + freed, slack = slack,
                                                             staging = self._staging_bytes())
                            break
                        except ValueError:
                            more = [k for k, b in enumerate(self.blocks) if b.disk is None and k not in self._to_spill
                                    and k not in self._vram and len(b.sizes) == 1 and b.params]
                            if not more:
                                raise
                            self._to_spill = set(self._to_spill) | {more[-1]}

        try:
            try:
                fit()
            except ValueError:
                # Not even with every movable layer on disk: the two-slot staging ring itself is over the host
                # budget (a tight UNSLOTH_OFFLOAD_HOST_LIMIT). One slot still serves every disk layer, only without
                # overlapping a read with the previous layer's copy to the card.
                # Also when the plan refused before marking any block for disk (the ring was then its first miss).
                if _disk().disk_tier_reason() is not None:
                    raise
                self._staging_slots = 1
                self._to_spill, self._spill_first, self._per_block_pack = set(), False, False
                self._compress, self._decoders, self._compress_note = compress0, decoders0, note0
                sizes, self._host_walk, need, peak, slack = host_walk()
                fit()
                one = self._staging_bytes()
                if one:
                    print(f"Unsloth: offload_layers stages disk reads through one buffer ({_size_text(one)}) instead "
                          f"of two ({_size_text(2 * one)}): host RAM has no room for the second, so a layer's read "
                          "waits for the previous layer's copy to the card.")
        except Exception:
            self._decoders = {}
            _end_host_session()
            raise
        finally:
            # Drop the saved decoders: when compression ended up off, their GPU buffers are free for the slot pool.
            decoders0 = None

        def fit_with(extra):
            # The host check above with `extra` bytes of scratch on top (late bound: sizes follow the disk plan).
            return _check_host_fit(sizes, on_host = need - peak, slack = slack + extra, staging = self._staging_bytes())
        homes = {b.home for b in self.blocks if b.home is not None}
        for li, layer in enumerate(layers):
            if li not in self.pos:
                homes.update(p.device for _, p in _swappable(layer) if p.device.type == "cuda")
        # Code that bypasses the pre-hook (fast decode loops) must check this: only the hook moves inputs across cards.
        self.spans_devices = len(homes) > 1
        self.layer_device = next(iter(homes)) if len(homes) == 1 else None
        for layer, b in zip(swapped, self.blocks):
            for name, p in layer.named_parameters():
                if (p.device.type == "cpu") and (p.requires_grad or "lora_" in name or id(_held(p)) in shared):
                    p.data = p.data.to(self.device)
            # The block's home, not self.device: _move sends a block on another card its inputs there.
            _place_buffers(layer, torch.device(b.home) if b.home is not None else self.device)

        # Evict before building the pool (originals + pool would OOM); roll back on any failure.
        try:
            if self._auto:
                self._reserve_owner = weakref.ref(owner) if owner is not None else None
                self._reserve_layers = layers
                self._optimizer_reserve = self._optimizer_bytes()
                # Allocator high-water mark at install (load and the pre-swap model): only a rise past it is training.
                self._hwm_base = {_cuda_index(dv): torch.cuda.max_memory_allocated(dv) for dv in self._peak_devs}
            _patch_peft_adapter_save()
            _patch_peft_merge()
            self._install_hooks(layers)

            if self._staging_bytes():
                self._disk_decoders = self._disk_compress_check()
                # Before the staging ring is allocated: the host recheck counts the ring itself, and a ring already
                # taken out of free RAM would be counted twice.
                if not self._compress and self._disk_decoders and _host_codec_with_disk():
                    self._compress_beside_disk(fit_with)
                # The recheck counted these blocks' originals as freed: free them before the ring takes its RAM.
                self._prespill()
                self._disk_tier = _disk().DiskTier(self._largest_disk_block(), slots = self._staging_slots)
                for k in self._prespilled:
                    self.blocks[k].tier = self._disk_tier
                if self._prespilled and getattr(self, "_host_own", None) is not None:
                    _publish_host_pending(self._host_walk.pending(-1))
            with _copies().fast_copies_to_ram():
                self._pack()
            if self._disk_tier is not None and not self._compress and _discrete_host():
                self._recover_disk_layers()
            # After packing freed the originals, so setup never holds both on the card.
            for b in self.blocks:
                for p, d in zip(b.params, b.devices):
                    _place_companions(p, torch.device(d))
            if self._disk_tier is not None and not any(b.disk is not None for b in self.blocks):
                self._disk_tier.close()
                self._disk_tier = None
            if self._disk_decoders and not any(b.compressed() and b.disk is not None for b in self.blocks):
                self._disk_decoders = {}
            if self._compress:
                self._build_decoders()
            # auto: raw for now; _auto_codec_step encodes the host RAM layers once copies prove to bound the step.
            self._auto_codec = (_compress_mode() == "auto" and not self._compress and self._tot is not None
                                and _can_register() and _codec() is not None
                                and any(b.disk is None and b.compressible() and len(b.sizes) == 1
                                        and torch.device(next(iter(b.sizes))).type == "cuda" for b in self.blocks))
            # A slot can be reused while the last decode into it is still running (an interrupted step steals or
            # resets a prefetched block): each decode submitted into a slot leaves its event there, and the next
            # fetch into that slot waits for it, whichever block or codec stream it came from.
            fences = {}
            for b in self.blocks:
                b.fences = fences
            # What sits in host RAM: compressed regions are smaller than host_bytes() (the raw size).
            total = (sum(b.wire_bytes() for b in self.blocks if not b.in_vram()) if self._compress
                     else self.ram_bytes())
            if self._disk_tier is not None:
                self._report_disk()
            self._report_pageable(total)

            self._new_pools()
            self._arm(forward = True)
            if self._auto:
                # A fresh allocator peak window from here on: the load's own peak would hide every training peak
                # below it, and temporaries inside a layer (dequantized expert stacks) never reach a hook sample.
                # Before training starts, so a caller measuring the training peak from here reads the same number.
                try:
                    for dv in self._peak_devs:
                        torch.cuda.reset_peak_memory_stats(dv)
                    self._hwm_fresh = True
                except Exception:
                    self._hwm_fresh = False
            _LIVE_SWAPS.add(self)
            # Only once installed: a failed install must leave load-time spills tagged for a retry.
            for b in self.blocks:
                if b.disk is not None:
                    for p in b.params:
                        p.__dict__.pop("_unsloth_disk", None)
        except Exception:
            self.remove()
            raise
        finally:
            _end_host_session()

    def _report_pageable(self, total):
        if self.pinned_bytes < total:
            # Pageable copies are several times slower than pinned ones and cannot hide behind compute.
            print(f"Unsloth: offload_layers pinned {self.pinned_bytes / 2**30:.1f} of {total / 2**30:.1f} GiB of host "
                  "memory; the rest is copied from pageable memory, several times slower. Free host RAM "
                  "or lower offload_layers for full speed.")

    def _install_hooks(self, layers):
        owner = self._owner() if self._owner is not None else None
        if self._auto and owner is not None:
            # Logits and loss run after the last layer, so only the model's output sees the step's peak.
            self.handles.append(owner.register_forward_hook(_opaque(self._output_peak)))
        for i, li in enumerate(self.indices):
            layer = layers[li]
            self.handles.append(layer.register_forward_pre_hook(self._pre(i), with_kwargs = True))
            self.handles.append(layer.register_forward_hook(self._post(i)))
            self._hook_state(i, layer)
        if self._auto:
            # Unswapped layers below the first swapped one run their backward after its hook: sample them too.
            for li, layer in enumerate(layers[:min(self.pos, default = 0)]):
                if li not in self.pos:
                    self.handles.append(
                        layer.register_forward_pre_hook(_opaque(self._plain_peak), with_kwargs = True))

    def _remove_hooks(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        for m in list(getattr(self, "_ckpt_wrapped", ())):
            parent, fn = None, m.__dict__.get("_gradient_checkpointing_func")
            while fn is not None and getattr(fn, "_unsloth_block_swap", None) is not self:
                parent, fn = fn, getattr(fn, "_unsloth_replay_checkpoint", None)   # under routing replay
            if fn is None:
                continue
            if parent is None:
                m._gradient_checkpointing_func = fn.__wrapped__
            else:
                parent._unsloth_replay_checkpoint = fn.__wrapped__
        self._ckpt_wrapped = weakref.WeakSet()

    def _new_pools(self):
        keys = [_pool_key(b) for b in self.blocks]
        for key in set(keys):
            self.free[key] = [self._new_slot(key) for _ in range(min(self.depth + 1, keys.count(key)))]

    def pause(self):
        """Between steps only. False, changing nothing, unless every layer is a plain host copy."""
        if not self.can_extend():
            return False
        self.unlift()
        self._sync_copies()
        for b in self.blocks:
            b.evict()
        self._remove_hooks()
        self.free, self._slab_views = {}, {}
        return True

    def resume(self, layers):
        """After pause(), with the swapped weights back in `layers`."""
        self._install_hooks(layers)
        self._refill_pool()

    def host_weights(self):
        return [(m, name, b.params[k], b.host[k]) for b in self.blocks for m, name, k in b.where]

    def discard(self):
        """remove() for weights that go away with the swap: nothing is copied back to the card."""
        self._sync_copies()
        experts = self.__dict__.pop("_experts", None)
        self.__dict__.pop("_lifted", None)
        for b in self.blocks:
            for t, e in zip(b.params, b.empties):
                t.data = e
        if experts is not None:
            experts.close()
        self.blocks = []
        self.remove()

    def can_extend(self):
        """Every swapped layer is a plain copy in host RAM (no disk tier, no encoded or card-resident copy)."""
        return bool(self.blocks) and not (
            self._compress or self._auto_switched or self._vram or self._to_spill or self._disk_tier is not None
            or self.__dict__.get("_held")
        ) and all(b.disk is None and not b.compressed() and not b.in_vram() for b in self.blocks)

    def more_layers(self, layers, reserve_bytes, free_bytes):
        """Layers to swap besides these so each card of `free_bytes` ({device: bytes}) keeps `reserve_bytes`, one layer
        staying on every card: (layers, {device: bytes free with them swapped, net of the slots they add})."""
        if not self.can_extend():
            return [], dict(free_bytes)
        owners = {}
        for i, layer in enumerate(layers):
            for _, p in _swappable(layer):
                owners.setdefault(id(p), set()).add(i)
        on_card = {}
        for i, layer in enumerate(layers):
            params = [(k, p) for k, p in _swappable(layer) if len(owners[id(p)]) == 1]
            if i not in self.pos and params and all(p.device.type == "cuda" for _, p in params):
                on_card.setdefault(params[0][1].device, {})[i] = (sum(p.nbytes for _, p in params), _layer_signature(params))
        swapped, picks, room = set(self.indices), [], {}
        for device, free in free_bytes.items():
            mine = [b for b in self.blocks if b.home == device]
            sizes = [b.nbytes() for b in mine]
            sigs = [tuple((tuple(s[0]), s[1]) for s in b.sig) for b in mine]
            pool, gained, left = _pool_bytes(sizes, self.depth, sigs), 0, dict(on_card.get(device, {}))
            while free + gained < reserve_bytes and len(left) > 1:
                # Farthest from every swapped layer, so each copy still hides behind compute.
                i = max(left, key = lambda c: (min((abs(c - j) for j in swapped), default = len(layers)), c))
                size, sig = left.pop(i)
                sizes.append(size)
                sigs.append(sig)
                swapped.add(i)
                picks.append(i)
                gained = sum(sizes[len(mine):]) - (_pool_bytes(sizes, self.depth, sigs) - pool)
            room[device] = free + gained
        return sorted(picks), room

    def _serve(self, blocks):
        """Swap `blocks` ({layer: block}), each evicted, through a new slot pool."""
        self.indices = sorted(blocks)
        self.blocks = [blocks[i] for i in self.indices]
        self.pos = {li: k for k, li in enumerate(self.indices)}
        self.start = self.indices[0]
        self._input_hooked = [False] * len(self.indices)
        self._forward_task = [-1] * len(self.indices)
        self._host_credit = [0] * len(self.indices)
        self._peak_devs = sorted({torch.device(dv) for b in self.blocks for dv in (*b.sizes, b.home) if dv is not None
                                  and torch.device(dv).type == "cuda"}, key = lambda d: d.index or 0)
        self.free = {}
        self._plan_pools()
        self._new_pools()

    def extend(self, layers, more):
        """Swap layers `more` too, in place: the layers already in host RAM never come back to the card, so this works
        where removing the swap and building a larger one would not fit. Between steps only. Returns the layers added,
        [] when this swap cannot grow (can_extend)."""
        if self.lifted:
            self.unlift()
        more = sorted({int(i) % len(layers) for i in more} - set(self.indices))
        if not more or not self.can_extend():
            return []
        owners = {}
        for li, layer in enumerate(layers):
            for _, p in _swappable(layer):
                owners.setdefault(id(p), set()).add(li)
        shared = {pid for pid, o in owners.items() if len(o) > 1}
        new = [_Block(layers[i], self.streams, self.device, shared) for i in more]
        if any(b.disk is not None or any(p.device.type == "meta" for p in b.params) for b in new):
            return []
        for dev in self.streams:
            torch.cuda.synchronize(dev)
        for b in self.blocks:
            self._release(b)
        if any(b.resident for b in self.blocks):
            self._arm(forward = True)
            return []
        packed, chunks, pinned_before = [], len(self._chunks), self.pinned_bytes
        kept, blocks = self.blocks, dict(zip(self.indices, self.blocks))
        fences = next((b.fences for b in kept if b.fences is not None), {})
        _begin_host_session()
        try:
            _check_host_fit([b.nbytes() for b in (*kept, *new)], on_host = self.ram_bytes())
            bufs, register = [], _can_register()
            for b in new:
                if register:
                    buf = _lazy_host_empty(b.nbytes())
                    bufs.append(buf)
                else:
                    buf, pinned = _host_chunk(b.nbytes(), _pin_budget())
                    self.pinned_bytes += pinned
                regions, used = {}, 0
                for d, need in b.sizes.items():
                    regions[d] = buf[used:used + need]
                    used += need
                b.pack(regions)
                self._chunks.append(buf)
                packed.append(b)
                b.evict()
            if register:
                self._pin_blocks(bufs)
            for b in new:
                b.fences = fences
            self._serve(blocks | dict(zip(more, new)))
        except BaseException:
            regrouped = self.blocks is not kept
            if regrouped:
                self.free, self._slab_views = {}, {}
            for b in packed:
                _restore_raw_weights(b)
                b.resident = True
            if regrouped:
                self._serve(blocks)
            del self._chunks[chunks:]
            self.pinned_bytes = pinned_before
            self._arm(forward = True)
            raise
        finally:
            _end_host_session()
        self._remove_hooks()
        for i, b in zip(more, new):
            _place_buffers(layers[i], torch.device(b.home) if b.home is not None else self.device)
            for p, d in zip(b.params, b.devices):
                _place_companions(p, torch.device(d))
        if self._auto:
            self._optimizer_reserve = self._optimizer_bytes()
            for dv in self._peak_devs:
                self._hwm_base.setdefault(_cuda_index(dv), torch.cuda.max_memory_allocated(dv))
        self._install_hooks(layers)
        self._arm(forward = True)
        self._report_pageable(self.ram_bytes())
        return more

    def _on_disk(self, k):
        return getattr(self.blocks[k], "disk", None) is not None or k in self._to_spill

    def _off_host(self, k):
        """Block k takes no host RAM: on disk, or kept encoded on its card."""
        return self._on_disk(k) or k in self._vram

    def _vram_plan(self):
        """Positions of the swapped bf16 blocks to keep encoded on their card (UNSLOTH_OFFLOAD_VRAM_CODEC=1), with
        a Triton decoder per card that round trips exactly; empty otherwise (they go to host RAM as before)."""
        if not _vram_codec_requested():
            return set()
        codec = _codec()
        if codec is None:
            return set()
        pick = {k for k, b in enumerate(self.blocks) if b.disk is None and b.compressible() and len(b.sizes) == 1
                and torch.device(next(iter(b.sizes))).type == "cuda"}
        largest = {}
        for k in pick:
            d, n = next(iter(self.blocks[k].sizes.items()))
            largest[torch.device(d)] = max(largest.get(torch.device(d), 0), n)
        try:
            with _no_inference_mode():
                for d, n in largest.items():
                    ok, triton_on, why = codec.self_check(d)
                    if not (ok and triton_on):
                        print(f"Unsloth: offload_layers keeps swapped layers in host RAM ({_VRAM_CODEC_ENV}: "
                              f"{why or 'no Triton decode'} on {d}).")
                        self._vram_decoders = {}
                        return set()
                    self._vram_decoders[d] = codec.DeviceDecoder(d, min(codec.CHUNK, n // 2) * 3 // 2,
                                                                 codec.max_aux_nbytes(n), use_triton = True)
        except torch.cuda.OutOfMemoryError:
            self._vram_decoders = {}
            return set()
        return pick

    def _largest_disk_block(self):
        return max((b.nbytes() for k, b in enumerate(self.blocks) if self._on_disk(k)), default = 0)

    def _staging_bytes(self):
        """Pinned staging the disk tier needs: two slots of its largest block (a read lands while one copies out), or
        one when host RAM has no room for the second."""
        largest = self._largest_disk_block()
        return getattr(self, "_staging_slots", 2) * _disk().staging_slot_bytes(largest) if largest else 0

    def _plan_disk(self, error):
        """Host RAM refused: keep the blocks that fit (sweep order), mark the rest for disk. False = re-raise."""
        mod = _disk()
        reason = mod.disk_tier_reason()
        if reason is not None:
            return False
        vram = getattr(self, "_vram", ())
        movable = [k for k, b in enumerate(self.blocks)
                   if b.disk is None and len(b.sizes) == 1 and b.params and k not in vram]
        if not movable:
            return False
        try:
            _, free = _host_free()
        except Exception:
            return False
        budget = _host_share(free) + sum(self._host_credit)
        limit = mod.host_limit_bytes()
        capped = limit is not None and limit < budget
        if limit is not None:
            budget = min(budget, limit)
        largest = max(b.nbytes() for k, b in enumerate(self.blocks) if k in movable or b.disk is not None)
        # Staging ring, plus a block of release lag.
        ring = getattr(self, "_staging_slots", 2) * mod.staging_slot_bytes(largest)
        if budget < ring:
            slots = getattr(self, "_staging_slots", 2)
            raise ValueError(
                f"Unsloth: offload_layers cannot fit even the disk tier's staging ring ({ring / 2**30:.2f} GiB, "
                f"{'one slot' if slots == 1 else f'{slots} slots'} of the largest swapped layer) in host RAM "
                f"({max(budget, 0) / 2**30:.2f} GiB usable"
                + (f" under UNSLOTH_OFFLOAD_HOST_LIMIT; raise it to at least {_size_text(ring)}" if capped else "")
                + f"). {error}")
        budget -= ring + largest
        registered = _can_register()

        def host_commit(spilled):
            # The chunked fallback pads to powers of two: the byte sum can fit here and fail the host recheck.
            kept = [b for k, b in enumerate(self.blocks) if b.disk is None and k not in vram and k not in spilled]
            if registered:
                return sum(b.nbytes() for b in kept)
            return _chunked_bytes([b.sizes for b in kept])

        used, spill = 0, set()
        for k, b in enumerate(self.blocks):
            if b.disk is not None or k in vram:
                continue
            if k in movable and used + b.nbytes() > budget:
                spill.add(k)
            else:
                used += b.nbytes()
        if not registered:
            for k in reversed(movable):
                if host_commit(spill) <= budget:
                    break
                spill.add(k)
        if not spill:
            return False
        spread = _disk_placement(movable, len(spill), self.depth)
        if spread is not None and host_commit(spread) <= budget:
            spill = spread
        index_of = getattr(mod, "checkpoint_index", None)
        owner = getattr(self, "_owner", None)
        owner = owner() if owner is not None else None
        self._ckpt_index = index_of(owner) if index_of is not None and owner is not None else None
        # A GGUF checkpoint is read in place first (its packed blocks as stored), so no spill copy is reserved for it.
        always = self._ckpt_index is not None and (getattr(mod, "inplace_always", lambda: False)()
                                                   or getattr(self._ckpt_index, "gguf", False))
        if not always:
            # Held until remove(): the shared file is weakly referenced, and the blocks only take it as they spill.
            try:
                self._spill_hold = mod._shared_spill(sum(self.blocks[k].nbytes() for k in spill))
            except ValueError:
                # No disk room for a spill copy: read the layers in place from the checkpoint where it holds them.
                if self._ckpt_index is None:
                    raise
        self._to_spill = spill
        return True

    def _report_disk(self):
        disk = [b for b in self.blocks if b.disk is not None]
        if not disk:
            return
        nbytes = sum(b.nbytes() for b in disk)
        stored = sum(n for b in disk for _, n, _ in b.disk_runs)
        store = disk[0].disk_store
        packed = (f", stored losslessly compressed as {stored / 2**30:.2f} GiB" if any(b.compressed() for b in disk)
                  else "")
        inplace = sum(b.disk_store.ckpt_bytes for b in disk if _reads_in_place(b.disk_store))
        if inplace:
            packed += f", {inplace / 2**30:.2f} GiB of it read in place from the checkpoint files (no copy)"
        moved = getattr(self, "_promoted", 0)
        if moved:
            packed += (f"; {moved} more stay in host RAM, which holds its layers losslessly compressed "
                       f"({_COMPRESS_ENV}=0 keeps them raw)")
        print(f"Unsloth: offload_layers serves {len(disk)} of {len(self.blocks)} swapped layers "
              f"({nbytes / 2**30:.2f} GiB{packed}) from disk at {store.directory}, since GPU and host RAM cannot hold "
              f"them ({self.ram_bytes() / 2**30:.2f} GiB stay in host RAM). Each forward and each backward reads them "
              f"again, about {2 * stored / 2**30:.2f} GiB from disk per micro-batch, so steps are disk bound: use a "
              f"larger batch with fewer gradient accumulation steps. {_disk()._ENV}=0 refuses instead.")

    def _compress_check(self):
        """Compression is opt in, needs the registered arena (pageable chunks keep raw copies) and a device
        decode that round trips exactly on every card a compressible block fetches onto."""
        if not _compress_requested() or not _can_register():
            return False
        codec = _codec()
        if codec is None:
            self._compress_note = "codec unavailable"
            return False
        devs = sorted({torch.device(d) for b in self.blocks if b.compressible() for d in b.sizes
                       if torch.device(d).type == "cuda"}, key = lambda d: d.index or 0)
        if not devs:
            return False
        largest = {}
        for b in self.blocks:
            if b.compressible():
                for d, n in b.sizes.items():
                    largest[torch.device(d)] = max(largest.get(torch.device(d), 0), n)
        with _no_inference_mode():
            for d in devs:
                ok, triton_on, why = codec.self_check(d)
                if ok and not triton_on:
                    # The torch decode is exact but slower than the bus (about 4 GB/s on an L4): no gain without Triton.
                    ok, why = False, "no Triton decode"
                if not ok:
                    self._compress_note = f"self-check failed on {d}: {why}"
                    print(f"Unsloth: offload_layers compression is off ({self._compress_note}); copying raw weights.")
                    return False
                self._compress_note = "triton"
            # Staging ring and aux buffers sized for the largest region, before any slot exists: if they and the
            # mandatory slot pool would not fit together (counting what packing frees on that card), stay raw.
            per_sig = {}
            for b in self.blocks:
                per_sig.setdefault(_pool_key(b), [0, self._slot_sizes(_pool_key(b))])[0] += 1
            for d in devs:
                words = largest[d] // 2
                dec_bytes = (codec._RING * (min(codec.CHUNK, words) * 3 // 2)
                             + 2 * codec.max_aux_nbytes(largest[d]))
                slots = sum(min(self.depth + 1, n) * sizes.get(d, 0) for n, sizes in per_sig.values())
                reclaim = sum(p.data.nbytes for b in self.blocks for p in b.params
                              if p.data.device.type == "cuda" and torch.device(p.data.device) == d)
                try:
                    free = _free_device_bytes(d)
                except Exception:
                    free = None
                if free is not None and free + reclaim < slots + dec_bytes:
                    self._compress_note = "no room for the decode buffers next to the slot pool"
                    print(f"Unsloth: offload_layers compression is off ({self._compress_note}); copying raw weights.")
                    return False
            try:
                for d in devs:
                    words = largest[d] // 2
                    self._decoders[d] = codec.DeviceDecoder(d, min(codec.CHUNK, words) * 3 // 2,
                                                            codec.max_aux_nbytes(largest[d]), use_triton = True)
            except torch.cuda.OutOfMemoryError:
                self._decoders = {}
                self._compress_note = "no room for the decode buffers"
                print(f"Unsloth: offload_layers compression is off ({self._compress_note}); copying raw weights.")
                return False
        return True

    def _disk_compress_check(self):
        """{card: DeviceDecoder} for the disk tier's bf16 blocks, or {} (codec off, no Triton decode, no room)."""
        if not _disk_compress_requested():
            return {}
        codec = _codec()
        if codec is None:
            return {}
        largest = {}
        for k, b in enumerate(self.blocks):
            if self._on_disk(k) and b.disk_compressible():
                d = torch.device(next(iter(b.sizes)))
                if d.type == "cuda":
                    largest[d] = max(largest.get(d, 0), b.nbytes())
        # The slot pool must still fit beside the decode buffers (counting what packing frees on that card), else
        # the disk tier stays raw rather than failing the pool allocation later.
        per_sig = {}
        for b in self.blocks:
            per_sig.setdefault(_pool_key(b), [0, self._slot_sizes(_pool_key(b))])[0] += 1
        for d, n in largest.items():
            words = n // 2
            dec_bytes = codec._RING * (min(codec.CHUNK, words) * 3 // 2) + 2 * codec.max_aux_nbytes(n)
            slots = sum(min(self.depth + 1, k) * sizes.get(d, 0) for k, sizes in per_sig.values())
            reclaim = sum(p.data.nbytes for b in self.blocks for p in b.params
                          if p.data.device.type == "cuda" and torch.device(p.data.device) == d)
            try:
                free = _free_device_bytes(d)
            except Exception:
                free = None
            if free is not None and free + reclaim < slots + dec_bytes:
                print("Unsloth: offload_layers stores disk layers raw (no GPU room for the decode buffers next to "
                      "the slot pool).")
                return {}
        out = {}
        try:
            with _no_inference_mode():
                for d, n in largest.items():
                    ok, triton_on, why = codec.self_check(d)
                    if not (ok and triton_on):
                        # The torch decode is exact but slower than a fast disk; keep those blocks raw.
                        print(f"Unsloth: offload_layers stores disk layers raw ({why or 'no Triton decode'}).")
                        return {}
                    words = n // 2
                    out[d] = codec.DeviceDecoder(d, min(codec.CHUNK, words) * 3 // 2, codec.max_aux_nbytes(n),
                                                 use_triton = True)
        except torch.cuda.OutOfMemoryError:
            return {}
        return out

    def _compress_beside_disk(self, fit_with):
        """The disk tier serves some blocks: store the host RAM blocks encoded too, decoded by the disk decoders
        (no new card memory), when those decoders' buffers fit them and host RAM has room for the encoder's scratch.
        _pack_registered then moves disk blocks into the RAM this frees."""
        codec = _codec()
        host = [b for k, b in enumerate(self.blocks) if not self._off_host(k) and b.compressible()]
        if codec is None or not host or not _can_register():
            return
        for b in host:
            for d, n in b.sizes.items():
                d = torch.device(d)
                dec = self._disk_decoders.get(d)
                if (dec is None or not dec.use_triton
                        or dec.staging[0].numel() < min(codec.CHUNK, n // 2) * 3 // 2
                        or dec.aux[0].numel() < codec.max_aux_nbytes(n)):
                    return
        # Disk blocks kept in RAM or moved there decode with the decoders sized for them.
        decs = {d: dec for d, dec in self._disk_decoders.items() if dec.use_triton}
        scratch = max(b.nbytes() for b in host)
        try:
            self._host_own = fit_with(scratch)
        except ValueError:
            return
        self._compress, self._decoders, self._encode_scratch = True, decs, scratch
        self._compress_note = "triton (beside the disk tier)"

    def _promote(self, arena, used, ends):
        """Move disk blocks into the arena room the encoded host blocks left, never past the raw bytes host RAM
        was checked for, so host RAM use stays as approved. Returns the next free arena offset."""
        disk = [k for k, b in enumerate(self.blocks) if b.disk is not None and len(b.sizes) == 1]
        for k in _promotion_order(disk, len(self.blocks), self.depth):
            b = self.blocks[k]
            need = b.stored_bytes()
            if used + need > arena.numel() or not self._decodes_here(b):
                continue
            b.promote(arena[used:used + need])
            if isinstance(self._to_spill, set):
                self._to_spill.discard(k)
            self._promoted = getattr(self, "_promoted", 0) + 1
            used += -(-need // _ALIGN) * _ALIGN
            ends.append(used)
        return used

    def _recover_disk_layers(self):
        disk = [k for k, b in enumerate(self.blocks)
                if b.disk is not None and len(b.sizes) == 1 and not b.compressed()]
        mod = _disk()
        left = None
        moved = []
        for k in _promotion_order(disk, len(self.blocks), self.depth):
            b = self.blocks[k]
            need = mod._round_up(b.nbytes()) + mod.ALIGN
            try:
                total, free = _host_free()
            except Exception:
                break
            if total < _SMALL_HOST_MAX_BYTES:
                break
            # The counters can lag. A composite checkpoint can also read through a second aligned buffer.
            left = free if left is None else min(free, left)
            if 2 * need + mod.ALIGN > left:
                continue
            try:
                b.promote()
            except (MemoryError, OSError, RuntimeError):
                break
            self._to_spill.discard(k)
            left -= need
            moved.append(next(iter(b.host_buf.values())))
        if moved:
            self._recovered = len(moved)
            if _can_register():
                self._pin_blocks(moved)
            print(f"Unsloth: offload_layers moved {len(moved)} disk layers into RAM after packing.")

    def promote_disk_to_vram(self, budgets, reversible = False):
        """Serve raw disk-tier layers from spare card memory (`budgets`: card -> bytes it may give); encoded ones keep
        the disk tier's decoders. `reversible` layers keep their disk bytes, so demote_vram_promotions can restore them."""
        tier = getattr(self, "_disk_tier", None)
        if tier is None or not budgets:
            return 0, 0

        def card(d):
            d = torch.device(d)
            return torch.device(d.type, torch.cuda.current_device()) if d.type == "cuda" and d.index is None else d

        left = {}
        for d, n in budgets.items():
            left[card(d)] = left.get(card(d), 0) + max(0, int(n))
        if not any(getattr(b, "disk", None) is not None for b in self.blocks):
            return 0, 0
        # Every read lands (its card copy enqueued) first: a block already fetched into its slot keeps it, and only
        # its next fetch comes from the card copy.
        tier.drain()
        disk = [k for k, b in enumerate(self.blocks)
                if getattr(b, "disk", None) is not None and len(b.sizes) == 1 and not b.disk_state
                and not b.compressed() and card(next(iter(b.sizes))).type == "cuda"]
        if not disk:
            return 0, 0
        moved, nbytes = 0, 0
        undo = self.__dict__.setdefault("_vram_demotable", []) if reversible else None
        for k in _promotion_order(disk, len(self.blocks), self.depth):
            b = self.blocks[k]
            d = card(next(iter(b.sizes)))
            need = b.stored_bytes()
            if need > left.get(d, 0):
                continue
            try:
                with _no_inference_mode():
                    region = torch.empty(need, dtype = torch.uint8, device = d)
            except torch.cuda.OutOfMemoryError:
                break
            if undo is not None:
                saved = {name: getattr(b, name) for name in _DEMOTE_FIELDS}
                saved["params"] = [(p, p.__dict__.get("_unsloth_disk")) for p in b.params]
            b.promote(region)
            if undo is not None:
                undo.append((k, saved, need))
            elif isinstance(self._to_spill, set):
                self._to_spill.discard(k)
            left[d] -= need
            moved += 1
            nbytes += need
        if moved:
            self._vram_promoted = getattr(self, "_vram_promoted", 0) + moved
            self._vram_promoted_bytes = getattr(self, "_vram_promoted_bytes", 0) + nbytes
            if not reversible:
                still = sum(getattr(b, "disk", None) is not None for b in self.blocks)
                print(f"Unsloth: offload_layers moved {moved} disk layers ({nbytes / 2**30:.2f} GiB) into GPU memory "
                      f"the training step does not need, so they are no longer read from the drive ({still} stay on "
                      "disk).")
        return moved, nbytes

    def demote_vram_promotions(self):
        undo = self.__dict__.get("_vram_demotable")
        if not undo:
            return 0, 0
        # Queued fetches may still read these card copies: finish them before the memory is freed.
        for d in {next(iter(self.blocks[k].sizes)) for k, _, _ in undo}:
            if torch.device(d).type == "cuda":
                torch.cuda.synchronize(d)
        moved = nbytes = 0
        while undo:
            k, saved, need = undo.pop()
            b = self.blocks[k]
            for p, ref in saved.pop("params"):
                if ref is not None:
                    p.__dict__["_unsloth_disk"] = ref
            for name, value in saved.items():
                setattr(b, name, value)
            moved += 1
            nbytes += need
        self._vram_promoted = max(0, getattr(self, "_vram_promoted", 0) - moved)
        self._vram_promoted_bytes = max(0, getattr(self, "_vram_promoted_bytes", 0) - nbytes)
        return moved, nbytes

    def promote_host_to_vram(self, budgets, reversible = False):
        """Copy host RAM layers to card memory (`budgets`: card -> bytes); schedule and slot pool are unchanged.
        `reversible`: for one generate, given back alone by demote_host_promotions(reversible = True), not printed."""
        if not budgets or os.environ.get("UNSLOTH_OFFLOAD_HOST_TO_VRAM", "1").strip().lower() in (
                "0", "false", "no", "off"):
            return 0, 0

        def card(d):
            d = torch.device(d)
            return torch.device(d.type, torch.cuda.current_device()) if d.type == "cuda" and d.index is None else d

        left = {}
        for d, n in budgets.items():
            left[card(d)] = left.get(card(d), 0) + max(0, int(n))
        host = [k for k, b in enumerate(self.blocks)
                if getattr(b, "disk", None) is None and not getattr(b, "disk_state", 0) and len(b.sizes) == 1
                and len(b.host_buf) == 1 and not b.compressed() and not b.in_vram()
                and len(b.host) == len(b.params) and card(next(iter(b.sizes))).type == "cuda"]
        if not host:
            return 0, 0
        # No fetch may still be reading a host copy while it is replaced.
        for dev in self.streams:
            try:
                torch.cuda.synchronize(dev)
            except Exception:
                pass
        moved, nbytes = 0, 0
        for k in _promotion_order(host, len(self.blocks), self.depth):
            b = self.blocks[k]
            key = next(iter(b.host_buf))
            src = b.host_buf[key]
            d = card(next(iter(b.sizes)))
            need = src.numel() * src.element_size()
            if need > left.get(d, 0):
                continue
            # Outside inference mode: inference tensors would fail a later in-place load_state_dict write.
            try:
                with _no_inference_mode():
                    region = torch.empty(need, dtype = torch.uint8, device = d)
                    region.copy_(src.view(torch.uint8).reshape(-1))
                    views = [region[off:off + torch.Size(shape).numel() * torch.empty(0, dtype = dt).element_size()]
                             .view(dt).view(shape) for shape, dt, _, off in b.sig]
            except torch.cuda.OutOfMemoryError:
                break
            # Host copy stays: its arena is shared, and checkpoints and demote read it.
            b.ram_copy = (b.host_buf, b.host)
            b.host_buf = {key: region}
            b.host = views
            self.__dict__.setdefault("_host_decode_promoted" if reversible else "_host_promoted", []).append(k)
            if isinstance(self._to_spill, set):
                self._to_spill.discard(k)
            left[d] -= need
            moved += 1
            nbytes += need
        if moved:
            self._host_vram_promoted = getattr(self, "_host_vram_promoted", 0) + moved
            self._host_vram_promoted_bytes = getattr(self, "_host_vram_promoted_bytes", 0) + nbytes
            if not reversible:
                still = sum(1 for b in self.blocks if getattr(b, "disk", None) is None and not b.in_vram())
                print(f"Unsloth: offload_layers copied {moved} host RAM layers ({nbytes / 2**30:.2f} GiB) into GPU "
                      f"memory the training step does not need, so they no longer cross PCIe ({still} still stream "
                      "from host RAM). UNSLOTH_OFFLOAD_HOST_TO_VRAM=0 turns this off.")
        return moved, nbytes

    def demote_host_promotions(self, reversible = False):
        """Give card copies of host RAM layers back: all of them, or only a generate's (`reversible`)."""
        lists = ("_host_decode_promoted",) if reversible else ("_host_promoted", "_host_decode_promoted")
        if not any(self.__dict__.get(name) for name in lists):
            return 0, 0
        # Queued fetches may still read the card copies: a failed drain raises and keeps every promotion.
        for dev in self.streams:
            if torch.device(dev).type == "cuda":
                torch.cuda.synchronize(dev)
        # A concurrent demotion may have taken the list while this one drained.
        promoted = [k for name in lists for k in self.__dict__.pop(name, None) or ()]
        if not promoted:
            return 0, 0
        moved = nbytes = 0
        for k in promoted:
            if k >= len(self.blocks):
                continue
            b = self.blocks[k]
            if b.ram_copy is None:
                continue
            nbytes += sum(t.numel() * t.element_size() for t in b.host_buf.values())
            b.host_buf, b.host = b.ram_copy
            b.ram_copy = None
            moved += 1
        self._host_vram_promoted = max(0, getattr(self, "_host_vram_promoted", 0) - moved)
        self._host_vram_promoted_bytes = max(0, getattr(self, "_host_vram_promoted_bytes", 0) - nbytes)
        return moved, nbytes

    def _can_lift(self, disk = False):
        """Every swapped layer is a plain copy in host RAM, in card memory or (`disk`) on disk, each on one card, and none
        is in use."""
        if not self.blocks or self.lifted or self._experts is not None or self.__dict__.get("_held") or os.environ.get(
                "UNSLOTH_OFFLOAD_HOST_TO_VRAM", "1").strip().lower() in ("0", "false", "no", "off"):
            return False
        if getattr(self, "_disk_tier", None) is not None:
            if not disk:
                return False
            self._disk_tier.drain()

        def plain(b):
            if b.disk_state or b.pending or b.compressed() or len(b.sizes) != 1 or _card(b.home).type != "cuda":
                return False
            return disk if b.disk is not None else len(b.host_buf) == 1 and len(b.host) == len(b.params)
        return all(plain(b) for b in self.blocks)

    def lift(self, budgets):
        """Keep every swapped layer in card memory until unlift() (`budgets`: card -> bytes beside the slot pool, may
        be negative). All or nothing: (0, 0) when a layer is not a plain host RAM copy or they do not all fit."""
        card = _card
        if not self._can_lift():
            return 0, 0
        need, room = {}, {}
        for b in self.blocks:
            if not b.in_vram():
                need[card(b.home)] = need.get(card(b.home), 0) + b.nbytes()
        for d, n in (*budgets.items(), *self._pool_sizes()):
            room[card(d)] = room.get(card(d), 0) + int(n)
        if any(n > room.get(d, 0) for d, n in need.items()):
            return 0, 0
        for dev in self.streams:
            torch.cuda.synchronize(dev)
        self._harvest()
        for b in self.blocks:
            b.evict()
        self.free, self._slab_views = {}, {}
        views, nbytes, done = [], 0, False
        try:
            with _no_inference_mode():
                for b in self.blocks:
                    if b.in_vram():
                        views.append(b.host)
                        continue
                    src = next(iter(b.host_buf.values()))
                    region = torch.empty(src.numel(), dtype = torch.uint8, device = b.home)
                    region.copy_(src, non_blocking = True)
                    views.append([region[off:off + torch.Size(shape).numel() * torch.empty(0, dtype = dt).element_size()]
                                  .view(dt).view(shape) for shape, dt, _, off in b.sig])
                    nbytes += src.numel()
            for dev in self.streams:
                torch.cuda.synchronize(dev)
            done = True
        except torch.cuda.OutOfMemoryError:
            pass
        finally:
            if not done:   # an interrupt too: streaming needs its pool back
                views = region = None
                torch.cuda.empty_cache()
                self._refill_pool()
        if not done:
            return 0, 0
        for b, v in zip(self.blocks, views):
            for p, t in zip(b.params, v):
                p.data = t
            b.resident = True
        self._lifted = True
        return len(self.blocks), nbytes

    @property
    def lifted(self):
        return self.__dict__.get("_lifted", False)

    def unlift(self):
        """Back to layers streamed from host RAM; the frozen host copies never left, so nothing is copied."""
        experts = self.__dict__.pop("_experts", None)
        if not self.__dict__.pop("_lifted", False) and experts is None:
            return 0
        for dev in self.streams:
            torch.cuda.synchronize(dev)
        for b in self.blocks:
            b.evict()
        if experts is not None:
            experts.close()
            torch.cuda.empty_cache()   # its cache took all the free memory, in blocks no training step asks for
        self._refill_pool()
        return len(self.blocks)

    def lift_experts(self, budgets):
        """For one generate: every swapped layer's weights but its expert stacks move to the card, and each forward
        reads only the routed experts, from a cache in the rest of `budgets` (as in `lift`) or from where
        the layer is stored. A layer without such stacks moves whole. The number of layers; 0 when none has any, one is stored
        encoded, there is no room, or this model runs its experts past their module. unlift() undoes it."""
        if self._experts_declined or not self._can_lift(disk = True) or any(b.in_vram() for b in self.blocks):
            return 0
        from .offloaded_experts import OffloadedExperts, expert_stacks, plan_scratch
        stacks = [expert_stacks(b) for b in self.blocks]
        if not any(stacks):
            return 0
        room = {}
        for d, n in (*budgets.items(), *self._pool_sizes()):
            room[_card(d)] = room.get(_card(d), 0) + int(n)
        room = {b.home: room.get(_card(b.home), 0) for b in self.blocks}
        if plan_scratch(self.blocks, stacks, room) is None:
            return 0   # before the slots are given up: every GRPO rollout asks again
        for dev in self.streams:
            torch.cuda.synchronize(dev)
        self._harvest()
        for b in self.blocks:
            b.evict()
        self.free, self._slab_views = {}, {}
        experts = None
        try:
            with _no_inference_mode():
                experts = OffloadedExperts(self.blocks, room, stacks)
            for dev in self.streams:
                torch.cuda.synchronize(dev)
        except (torch.cuda.OutOfMemoryError, MemoryError):
            pass
        finally:
            if experts is None:
                torch.cuda.empty_cache()
                self._refill_pool()
        if experts is None:
            return 0
        for b, views in zip(self.blocks, experts.views):
            for p, t in zip(b.params, views):
                p.data = t
            b.resident = True
        self._experts = experts
        return len(self.blocks)

    def _pool_sizes(self):
        held = [getattr(b.slot, "raw", b.slot) for b in self.blocks if b.slot is not None]
        free = [slot for slots in self.free.values() for slot in slots]
        return [(d, t.numel()) for s in held + free for d, t in (s if isinstance(s, _Slab) else s[0]).items()]

    def _refill_pool(self):
        keys = [_pool_key(b) for b in self.blocks]
        self.free = {key: [] for key in keys}
        try:
            for key, slots in self.free.items():
                while len(slots) < min(self.depth + 1, keys.count(key)):
                    slots.append(self._new_slot(key))
        except torch.cuda.OutOfMemoryError:
            pass   # _acquire makes a missing slot when a layer needs one
        self._arm(forward = True)

    def _decodes_here(self, b):
        """A raw block, or an encoded one the host-tier decoders have buffers for."""
        c = next((c for c in b.codec.values() if c is not None), None) if b.codec else None
        if c is None:
            return True
        dec = (self._decoders or {}).get(torch.device(next(iter(b.sizes))))
        # A staged chunk never exceeds the fixed-width layout's chunk of the same words, whatever the format.
        chunk = min(getattr(c, "chunk", _codec().CHUNK), c.words) * 3 // 2
        return dec is not None and dec.staging[0].numel() >= chunk and dec.aux[0].numel() >= c.aux_nbytes

    def _release_decoders(self):
        """Drop every decoder's GPU buffers (callers drained the decode streams first)."""
        self._decoders = {}
        for b in self.blocks:
            if getattr(b, "decoders", None) is not None:
                b.decoders = None

    def _build_decoders(self):
        # Host-tier blocks only: disk-tier blocks keep the decoders sized for them (_disk_decoders).
        host = [b for b in self.blocks if b.disk is None and not b.in_vram()]
        used = {d for b in host for d, c in b.codec.items() if c is not None}
        self._decoders = {d: dec for d, dec in self._decoders.items() if d in used}
        if not self._decoders:
            self._compress = False
        for b in host:
            b.decoders = self._decoders
        raw = sum(b.nbytes() for b in host if b.compressed())
        if raw:
            stored = sum(b.wire_bytes() for b in host if b.compressed())
            n = sum(b.compressed() for b in host)
            print(f"Unsloth: offload_layers stores {n} of {len(self.blocks)} swapped layers compressed (lossless), "
                  f"{stored / 2**30:.2f} of {raw / 2**30:.2f} GiB ({100 * stored / raw:.0f}%), so fetches copy fewer bytes.")

    def _pack(self):
        for k in sorted(self._vram):
            b = self.blocks[k]
            b.pack_vram(self._vram_decoders)
            self._release(b)
            # Not published: the host walk counts VRAM-tier blocks as zero bytes and assumes every block through
            # the published index is packed, which host blocks before it are not yet.
        # Block by block, releasing each original as soon as it is packed: never two host copies of the tail.
        if getattr(self, "_per_block_pack", False):
            return self._pack_per_block()
        if self._pack_registered():
            return
        left = sum(b.nbytes() for k, b in enumerate(self.blocks) if not self._off_host(k))
        chunk = max(_CHUNK_BYTES, _pow2_ceil(max((max(b.sizes.values(), default = 0)
                                                  for k, b in enumerate(self.blocks) if not self._off_host(k)),
                                                 default = 0)))
        budget = _pin_budget()
        buf, used = None, 0
        for k, b in enumerate(self.blocks):
            if k in self._vram or self._to_disk(k, b):
                continue
            regions = {}
            for d, need in b.sizes.items():
                if buf is None or used + need > buf.numel():
                    buf, pinned = _host_chunk(_host_region_capacity(need, left, chunk), budget - self.pinned_bytes)
                    self.pinned_bytes += pinned
                    self._chunks.append(buf)
                    used = 0
                regions[d] = buf[used:used + need]
                used += need
                left -= need
            b.pack(regions)
            self._release(b)
            self._publish_packed(k)

    def _publish_packed(self, k):
        # Other local ranks hold back only the rise still to come, chunk padding already committed
        # included; not capped at the first estimate, since freeing a storage larger than its block
        # raises free RAM the next blocks need.
        credit = getattr(self, "_host_credit", None)
        if credit is not None and k < len(credit) and credit[k] > 0:
            # The credit assumes the originals' pages are gone now: heap-served ones need an explicit trim.
            _trim_host_heap()
        own = getattr(self, "_host_own", None)
        walk = getattr(self, "_host_walk", None)
        if own is not None and walk is not None:
            scratch = getattr(self, "_encode_scratch", 0)
            if scratch and not any(b.compressible() for b in self.blocks[k + 1:]):
                scratch = 0
            _publish_host_pending(walk.pending(k) + scratch)

    def _pack_per_block(self):
        bufs = []
        for k, b in enumerate(self.blocks):
            if k in self._vram or self._to_disk(k, b):
                continue
            buf = _lazy_host_empty(b.nbytes())
            regions, used = {}, 0
            for d, need in b.sizes.items():
                regions[d] = buf[used:used + need]
                used += need
            b.pack(regions)
            self._release(b)
            self._chunks.append(buf)
            bufs.append(buf)
            self._publish_packed(k)
        self._pin_blocks(bufs)
        owner = self._owner() if getattr(self, "_owner", None) is not None else None
        if owner is not None:
            owner.__dict__["_unsloth_block_swap_per_block"] = True

    def _pin_blocks(self, bufs):
        global _PINNED_MEMORY_AVAILABLE
        budget = _registration_budget(sum(buf.numel() for buf in bufs), [(buf, buf.numel()) for buf in bufs])
        for buf in bufs:
            if buf.numel() == 0:
                continue
            if buf.numel() > budget:
                break
            try:
                self._chunks.append(_Registered(buf, buf.numel()))
            except Exception:
                _PINNED_MEMORY_AVAILABLE = False
                break
            self.pinned_bytes += buf.numel()
            budget -= buf.numel()

    def _pack_registered(self):
        # One exact-size pageable arena, page-locked in place up to the budget (cudaHostRegister).
        global _PINNED_MEMORY_AVAILABLE
        if not _can_register():
            return False
        total = sum(b.nbytes() for k, b in enumerate(self.blocks) if not self._off_host(k))
        arena = _lazy_host_empty(total)
        used, ends, held = 0, [], []
        credit = getattr(self, "_host_credit", None) or [0] * len(self.blocks)
        for k, b in enumerate(self.blocks):
            if k in self._vram:
                continue
            if (self._compress and b.disk is None and k in self._to_spill and not credit[k]
                    and b.codec_kind() == "bf16"):
                # Planned for disk at raw size: kept in host RAM below instead when the encoded host blocks leave
                # room for it (its weights are on the card, so holding them a little longer costs no host RAM).
                held.append(k)
                continue
            if self._to_disk(k, b):
                ends.append(used)
                continue
            if self._compress and b.compressible():
                # Encoded regions are never larger than raw ones, so they fit the arena; on Linux its unused tail
                # is never written and so never committed (and never pinned).
                used = b.pack_compressed(arena, used, self.device)
            else:
                regions = {}
                for d, need in b.sizes.items():
                    regions[d] = arena[used:used + need]
                    used += need
                b.pack(regions)
            self._release(b)
            ends.append(used)
            self._publish_packed(k)
        for k in _promotion_order(held, len(self.blocks), self.depth):
            b = self.blocks[k]
            if used + b.nbytes() <= arena.numel():
                used = b.pack_compressed(arena, used, self.device)
                self._to_spill.discard(k)
                self._promoted = getattr(self, "_promoted", 0) + 1
                self._release(b)
                ends.append(used)
                self._publish_packed(k)
            else:
                self._to_disk(k, b)
        if self._compress and self._disk_tier is not None:
            used = self._promote(arena, used, ends)
        budget = _registration_budget(used, [(arena, used)])
        pin = max([e for e in ends if e <= budget], default = 0)
        self._chunks.append(arena)
        if pin > 0:
            try:
                regs, self.pinned_bytes = _register_pieces(arena, ends, pin)
                self._chunks.extend(regs)
            except Exception:
                _PINNED_MEMORY_AVAILABLE = False
        return True

    def _prespill(self):
        self._prespilled = set()
        if not getattr(self, "_spill_first", False):
            return
        for k in sorted(self._to_spill):
            b = self.blocks[k]
            # Encoding assembles a raw copy of the block before its original goes: raw unless that fits now.
            room = host_offload_budget_bytes() if self._disk_decoders and b.disk_compressible() else None
            if self._to_disk(k, b, publish = False, encode = room is None or room >= b.nbytes()):
                self._prespilled.add(k)
        # Published once spilled: per block, a later block's pending would hide the kept blocks still to come.
        if any(self._host_credit[k] for k in self._prespilled if k < len(self._host_credit)):
            _trim_host_heap()
        if getattr(self, "_host_own", None) is not None and getattr(self, "_host_walk", None) is not None:
            # The staging ring is still to come: allocated right after this, then the walk alone stays pending.
            _publish_host_pending(self._host_walk.pending(-1) + self._staging_bytes())

    def _to_disk(self, k, b, publish = True, encode = True):
        """Packing step of a disk-tier block: spill it unless spilled at load, then release it."""
        if not self._on_disk(k):
            return False
        if k in getattr(self, "_prespilled", ()):
            return True
        dec = (self._disk_decoders.get(torch.device(next(iter(b.sizes))))
               if encode and self._disk_decoders and b.sizes else None)
        if b.disk is None:
            b.spill(encode_device = dec.device if dec is not None else None, index = self._ckpt_index)
        elif dec is not None:
            b.encode_disk(dec.device)
        if b.compressed():
            b.decoders = self._disk_decoders
        b.tier = self._disk_tier
        self._release(b)
        if publish:
            self._publish_packed(k)
        return True

    def _rekey(self, b):
        """Adopt a swapped weight a module rebound (merged QAT-LoRA does this): its value becomes the host copy."""
        where = getattr(b, "where", None)
        if not where:
            return
        for module, name, k in where:
            whole = module._parameters.get(name)
            old = b.params[k]
            cur = whole if whole is None or whole is old else _held(whole)
            if cur is None or cur is old:
                continue
            shape, dt = torch.Size(b.sig[k][0]), b.sig[k][1]
            li = self.indices[self.blocks.index(b)] if b in self.blocks else "?"
            if whole.requires_grad or cur.shape != shape or cur.dtype != dt or cur.device.type == "meta":
                raise ValueError(
                    f"Unsloth: offload_layers swaps {name} of layer {li} to host memory, but it was replaced "
                    f"by a {'trainable ' if whole.requires_grad else ''}{tuple(cur.shape)} {cur.dtype} weight on "
                    f"{cur.device} (was {tuple(shape)} {dt}). Replace swapped weights only in place, with the same "
                    "shape and dtype, or turn offload_layers off for this model.")
            # A raw layer on its card (promote_host_to_vram) takes the value like a host RAM one; a reversible disk
            # promotion does not (demote_vram_promotions would bring back the old disk bytes).
            pos = self.blocks.index(b) if b in self.blocks else -1
            lent = any(j == pos for j, _, _ in self.__dict__.get("_vram_demotable") or ())
            if (lent or b.disk is not None or b.compressed() or len(b.host) != len(b.params)
                    or any(h is None for h in b.host)):
                raise ValueError(
                    f"Unsloth: offload_layers keeps layer {li}'s {name} "
                    f"{'on disk' if b.disk is not None or lent else 'compressed'}, so it cannot take the new weight a module "
                    "bound there. Set UNSLOTH_OFFLOAD_DISK=0 and UNSLOTH_BLOCK_SWAP_COMPRESS=0 to keep swapped layers "
                    "raw in host RAM, or turn offload_layers off for this model.")
            with torch.no_grad(), _no_inference_mode():
                # No fetch may still be reading the host copy, nor writing the slot.
                for event in (getattr(b, "events", None) or {}).values():
                    event.synchronize()
                _copy_keeping_mode(b.host[k], cur.data)
                if b.ram_copy is not None:
                    # demote_host_promotions serves this RAM copy again, so keep it current.
                    _copy_keeping_mode(b.ram_copy[1][k], cur.data)
                if b.resident and b.slot is not None:
                    _copy_keeping_mode(old.data, cur.data)
                    cur.data = old.data
                elif not b.resident:
                    cur.data = b.empties[k]
            for m, n, j in where:
                if j == k and _held(m._parameters.get(n)) is old:
                    m._parameters[n] = whole
            del b.index[id(old)]
            b.index[id(cur)] = k
            b.params[k] = cur
            old.data = b.empties[k]

    def _release(self, block):
        if getattr(block, "pending", False) and self._still_read(block):
            return
        held = self.__dict__.get("_held")
        if held and id(block) in held:
            # Layer-major gradient accumulation runs every micro-batch through this block before letting it go.
            held[id(block)] = True
            return
        self._rekey(block)
        freed = block.evict()
        if freed is not None:
            self.free[_pool_key(block)].append(getattr(freed, "raw", freed))

    def hold(self, idx):
        """Keep decoder layer `idx` on the card across its calls until `unhold(idx)` (layer-major gradient
        accumulation: one fetch serves every micro-batch). A no-op for a layer that is not swapped."""
        i = self.pos.get(idx, -1)
        if 0 <= i < len(self.blocks):
            self._layer_major_seen = True
            if self._auto_switched:
                self._unencode_host_blocks()
            self.__dict__.setdefault("_held", {}).setdefault(id(self.blocks[i]), False)

    def unhold(self, idx):
        """Stop holding layer `idx`; a release requested while it was held happens now."""
        i = self.pos.get(idx, -1)
        held = self.__dict__.get("_held")
        if not held or not 0 <= i < len(self.blocks):
            return
        b = self.blocks[i]
        if held.pop(id(b), False):
            self._release(b)

    def _keep(self, block, use = None):
        self._drop_uses(block, use)

    def _release_owned(self, block, use = None):
        self._drop_uses(block, use)
        self._release(block)

    # Each grad-on forward call records its own use; its backward drops only that one, so other live graphs keep
    # the block. retain_graph = True second backwards are refused (_entered).
    def _note_use(self, block, out, use = None):
        use = _GraphUse() if use is None else use
        try:
            out.grad_fn.metadata.setdefault("_unsloth_block_swap_uses", []).append(use)
            ref = weakref.ref(use)
        except Exception:
            ref = lambda: use   # no grad_fn to tie it to: held until the owner drops it
        uses = self.__dict__.setdefault("_uses", {})
        uses[id(block)] = [r for r in uses.get(id(block), ()) if r() is not None] + [ref]

    def _drop_uses(self, block, use = None):
        uses = self.__dict__.get("_uses", {})
        if use is not None:
            left = [r for r in uses.get(id(block), ()) if r() is not None and r() is not use]
            if left:
                uses[id(block)] = left
                block.pending = True
                return
        uses.pop(id(block), None)
        block.pending = False

    def _entered(self, i, use, slot):
        """Output hook: the backward about to read block i's weights from `slot` needs it still there."""
        ref = weakref.ref(use)   # the caller may keep the tensor after the graph is gone

        def hook(grad):
            u = ref()
            if u is not None:
                u.entered = True
            b = self.blocks[i] if i < len(self.blocks) else None
            if slot is None or (b is not None and b.resident and b.slot is slot):
                return None
            raise RuntimeError(
                f"Unsloth: offload_layers swapped layer {self.indices[i] if i < len(self.indices) else i}'s weights "
                "out before this backward read them: a second backward through one graph (retain_graph = True) is "
                "not supported with offload_layers. Run the forward again for each backward, or turn "
                "offload_layers off."
            )
        return _opaque(hook)

    def _still_read(self, block):
        if _graph_task_id() != -1:
            return True
        uses = self.__dict__.get("_uses", {})
        live = [r for r in uses.get(id(block), (lambda: True,)) if r() is not None]
        if live:
            return True
        self._drop_uses(block)
        return False

    def _acquire(self, block, steal):
        key = _pool_key(block)
        free = self.free[key]
        held = self.__dict__.get("_held") or ()
        if not free and steal:
            # Only after an interrupted step, since prefetches never steal (could evict the running block); a pending
            # block's slot is still read by backward, so reuse corrupts gradients silently.
            for b in self.blocks:
                if id(b) in held:
                    continue
                if b is not block and _pool_key(b) == key and b.resident and b.slot is not None and not b.pending:
                    self._release(b)
                    break
            else:
                # Grad-on forward order (no per-layer checkpoint, or several layers in one region).
                if not self._grew:
                    print("Unsloth: block_swap needs per-layer gradient checkpointing to save memory; "
                          "growing the slot pool instead so gradients stay correct.")
                    self._grew = True
                return self._bind(self._new_slot(key), block)
        return self._bind(free.pop(), block) if free else None

    def _plan_pools(self):
        self._slabs, self._slab_views = {}, {}
        groups = {}
        for b in self.blocks:
            b.pkey = b.sig
            groups.setdefault(tuple(sorted(b.sizes, key = str)), []).append(b)
        if not _shared_slots_enabled():
            return
        for devs, group in groups.items():
            layouts = {}
            for b in group:
                layouts.setdefault(b.sig, [0, b.sizes])[0] += 1
            if len(layouts) < 2:
                continue
            per_layout = {d: sum(min(self.depth + 1, n) * sizes[d] for n, sizes in layouts.values()) for d in devs}
            top = {d: max(b.sizes[d] for b in group) for d in devs}
            shared = {d: min(self.depth + 1, len(group)) * top[d] for d in devs}
            # No card may need more than its per-layout pools did, else a fitting split layer could OOM there.
            if all(shared[d] <= per_layout[d] for d in devs) and sum(shared.values()) < sum(per_layout.values()):
                key = ("shared",) + devs
                self._slabs[key] = top
                for b in group:
                    b.pkey = key

    def _slot_sizes(self, key):
        slabs = getattr(self, "_slabs", None)
        if slabs and key in slabs:
            return dict(slabs[key])
        sizes = {}
        for shape, dt, dv, off in key:
            n = torch.Size(shape).numel() * torch.empty(0, dtype = dt).element_size()
            sizes[dv] = max(sizes.get(dv, 0), off + -(-n // _ALIGN) * _ALIGN)
        return sizes

    def _bind(self, slot, block):
        if not isinstance(slot, _Slab):
            return slot
        cache = self._slab_views
        ck = (id(slot), block.sig)
        out = cache.get(ck)
        if out is None:
            with _no_inference_mode():
                bufs = {dv: slot[dv][:n] for dv, n in block.sizes.items()}
                views = [bufs[dv][off:off + torch.Size(shape).numel() * torch.empty(0, dtype = dt).element_size()]
                         .view(dt).view(shape) for shape, dt, dv, off in block.sig]
            out = _SlabSlot((bufs, views))
            out.raw = slot
            cache[ck] = out
        return out

    def _drop_slab(self, slab):
        if isinstance(slab, _Slab):
            for ck in [ck for ck in self._slab_views if ck[0] == id(slab)]:
                del self._slab_views[ck]

    def _new_slot(self, sig):
        sizes = self._slot_sizes(sig)
        if isinstance(sig, tuple) and sig[:1] == ("shared",):
            with _no_inference_mode():
                return _Slab({dv: torch.empty(n, dtype = torch.uint8, device = dv) for dv, n in sizes.items()})
        with _no_inference_mode():
            bufs = {dv: torch.empty(n, dtype = torch.uint8, device = dv) for dv, n in sizes.items()}
            views = [bufs[dv][off:off + torch.Size(shape).numel() * torch.empty(0, dtype = dt).element_size()]
                     .view(dt).view(shape) for shape, dt, dv, off in sig]
        return bufs, views

    def _fetch(self, block, steal = False):
        if block.resident:
            return
        if getattr(block, "copy_open", False) or getattr(block, "copy_pending", None):
            self._harvest_copy(block)
        slot = self._acquire(block, steal)
        if slot is not None:
            block.prefetch(slot)

    def _arm(self, forward):
        rng = range(self.depth) if forward else range(len(self.blocks) - 1,
                                                      len(self.blocks) - 1 - self.depth, -1)
        for i in rng:
            if 0 <= i < len(self.blocks):
                self._fetch(self.blocks[i])

    def _pre(self, i):
        def hook(module, args, kwargs):
            if self._experts is not None and module.training:
                self.unlift()   # a checkpointed training forward runs without gradients first
            if _checkpoints_in_forward(module) and self._wrap_checkpoint(module, i):
                # The swap runs inside the checkpointed function (_wrap_checkpoint); here only the device move.
                return self._move(i, args, kwargs)
            return self._enter(i, args, kwargs)
        return _opaque(hook)

    def _move(self, i, args, kwargs):
        home = self.blocks[i].home
        x = next((a for a in args if isinstance(a, torch.Tensor)), None)
        if x is None:
            x = kwargs.get("hidden_states")
        if isinstance(x, torch.Tensor) and home is not None and x.device != home:
            return _to_device(args, home), _to_device(kwargs, home)
        return None

    def _wrap_checkpoint(self, module, i):
        # Checkpoint inside `forward`: module hooks never run in the recompute, so wrap the checkpointed function.
        fn = getattr(module, "_gradient_checkpointing_func", None)
        if not callable(fn):
            return False
        if self._owns_checkpoint(fn):
            return True
        inner = fn

        def run_in_checkpoint(function, *args, **kw):
            def run(*a, **k):
                self._enter(i, a, {**(getattr(function, "keywords", None) or {}), **k})
                return self._leave(i, module, function(*a, **k))
            return inner(run, *args, **kw)

        run_in_checkpoint._unsloth_block_swap = self
        # Identity marker (functools.wraps copies attributes, not this self-reference's target).
        run_in_checkpoint._unsloth_block_swap_wrapper = run_in_checkpoint
        run_in_checkpoint.__wrapped__ = inner
        if hasattr(inner, "_unsloth_replay_checkpoint"):   # routing replay then sees it as wrapped, not rewrapping
            run_in_checkpoint._unsloth_replay_checkpoint = inner._unsloth_replay_checkpoint
        module._gradient_checkpointing_func = run_in_checkpoint
        self.__dict__.setdefault("_ckpt_wrapped", weakref.WeakSet()).add(module)
        return True

    @_opaque
    def _enter(self, i, args, kwargs):
        if self._experts is not None and torch.is_grad_enabled():
            self.unlift()   # a backward reads the weights again, after other layers used the shared stack
        if self.lifted or self._experts is not None:
            moved = self._move(i, args, kwargs)
            if self._experts is not None:
                a, k = (args, kwargs) if moved is None else moved
                self._experts.enter(i, next((t for t in a if isinstance(t, torch.Tensor)), k.get("hidden_states")))
            return moved
        b = self.blocks[i]
        self.current = self.indices[i]
        tier = getattr(self, "_disk_tier", None)
        if tier is not None:
            tier.pump()
            if b.disk is not None and any(p.requires_grad for p in b.params):
                raise ValueError("Unsloth: offload_layers' disk tier holds frozen weights only; a weight of layer "
                                 f"{self.current} was unfrozen (full finetuning needs it in GPU or host RAM).")
        self._rekey(b)
        if torch.is_grad_enabled() and any(p.requires_grad for p in getattr(b, "params", ())):
            raise ValueError(f"Unsloth: a weight of layer {self.current} was unfrozen after offload_layers was "
                             "installed, so each fetch would overwrite its optimizer updates with the frozen host "
                             "copy. Unfreeze it before loading with offload_layers (trained weights stay on the "
                             "GPU), or keep it frozen.")
        if self._auto and not self._settled:
            self._note_block_peak(b)
        self._fetch(b, steal = True)
        marks = getattr(b, "marks", None)
        # A sample still in flight is kept for _harvest: re-recording its events would lose it.
        # mark_open: 1 = waiting sample open, 2 = full sample recorded, 3 = wait-only sample closed (the forward
        # hook never ran: a recompute that stopped early) but its events may still be in flight.
        in_flight = marks is not None and (
            (b.mark_open == 2 and not marks[2].query()) or (b.mark_open in (1, 3) and not marks[1].query()))
        if marks is not None and not in_flight:
            self._harvest_marks(b)
            stream = torch.cuda.current_stream(b.home)
            marks[0].record(stream)
            b.wait()
            marks[1].record(stream)
            b.mark_open = 1
        else:
            if marks is not None and b.mark_open == 1:
                b.mark_open = 3   # keep it for _harvest; this layer call records no sample of its own
            b.wait()
        # Weights kept for backward = recompute sweep, which walks layers in reverse.
        nxt = i - self.depth if _autograd_keeps_weights() else i + self.depth
        if 0 <= nxt < len(self.blocks):
            self._fetch(self.blocks[nxt])
        # Release on the input-grad hook: a full backward hook adds a node that reorders grad sums of shared inputs.
        x = next((a for a in args if isinstance(a, torch.Tensor)), None)
        if x is None:
            x = kwargs.get("hidden_states")
        moved = None
        if isinstance(x, torch.Tensor) and b.home is not None and x.device != b.home:
            # A host-loaded tail fetches onto the head's card, not necessarily where the hidden states are.
            moved = (_to_device(args, b.home), _to_device(kwargs, b.home))
            x = next((a for a in moved[0] if isinstance(a, torch.Tensor)), None)
            if x is None:
                x = moved[1].get("hidden_states")
        hooked = False
        if torch.is_grad_enabled() and isinstance(x, torch.Tensor) and x.requires_grad:
            use = _GraphUse()
            x.register_hook(self._bwd(i, use))
            hooked = True
            self._forward_task[i] = _graph_task_id()
            self.__dict__.setdefault("_open_use", {})[i] = use
        self._input_hooked[i] = hooked
        return moved

    def _owns_checkpoint(self, fn):
        # Routing replay's _RecordingCheckpoint may sit on top of ours.
        while fn is not None:
            if getattr(fn, "_unsloth_block_swap", None) is self:
                return True
            fn = getattr(fn, "_unsloth_replay_checkpoint", None) or getattr(fn, "__wrapped__", None)
        return False

    def _post(self, i):
        def hook(module, args, output):
            # run_in_checkpoint already left; a second _leave re-marks the block pending.
            if _checkpoints_in_forward(module) and self._owns_checkpoint(
                    getattr(module, "_gradient_checkpointing_func", None)):
                return output
            return self._leave(i, module, output)
        return _opaque(hook)

    @_opaque
    def _leave(self, i, module, output):
        if self.lifted or self._experts is not None:
            if self._experts is not None and not self._experts.served(i):
                # The layer reached its experts past their module: this output is wrong, whole layers serve it instead.
                self._experts_declined = True
                error = RuntimeError("Unsloth: a layer read its offloaded experts without asking for them. Set "
                                     "UNSLOTH_DECODE_EXPERT_CACHE=0 to stream whole layers instead.")
                error._unsloth_needs_whole_layers = True
                raise error
            return output
        b = self.blocks[i]
        use = self.__dict__.get("_open_use", {}).pop(i, None) if self._input_hooked[i] else None
        if getattr(b, "mark_open", 0) == 1:
            b.marks[2].record(torch.cuda.current_stream(b.home))
            b.mark_open = 2
        training = getattr(module, "training", False)
        out = output[0] if isinstance(output, (tuple, list)) else output
        if not _autograd_keeps_weights():
            # A training forward's last blocks are the first ones recompute needs: keep them.
            if not (training and i >= len(self.blocks) - self.depth):
                self._release(self.blocks[i])
            # Inference: the next forward starts at the first block, so start fetching it now.
            if not training and i == len(self.blocks) - 1:
                self._arm(forward = True)
            if use is not None:
                use.entered = True
            elif torch.is_grad_enabled() and isinstance(out, torch.Tensor) and out.requires_grad:
                # Non-reentrant checkpoint, frozen input: no input hook, and the recompute's output is outside this
                # graph, so this output's grad releases (and ends the step for block 0).
                self._release_at_end(out, self._bwd(i, _UNHELD_USE))
            return output
        if not (isinstance(out, torch.Tensor) and out.requires_grad):
            self._release(self.blocks[i])
            return output
        if use is None:
            use = _GraphUse()
        # A recompute runs inside the backward that reads it.
        use.entered = _graph_task_id() != -1
        b.pending = True
        self._note_use(b, out, use)
        out.register_hook(self._entered(i, use, b.slot))
        if not self._input_hooked[i]:
            # No grad-requiring input to hook: release once the whole backward finishes.
            self._release_at_end(out, self._bwd(i, use))
        return output

    @staticmethod
    def _release_at_end(out, release):
        out.register_hook(lambda g: torch.autograd.Variable._execution_engine.queue_callback(lambda: release(None)))

    def _bwd(self, i, use = None):
        ref = weakref.ref(use) if use is not None else None

        def hook(grad):
            use = None if ref is None else (ref() or _UNHELD_USE)
            if use is not None and not use.entered:
                # Partial backward, or a non-reentrant checkpoint's forward (its recompute hooks the input again).
                return
            if self._auto and not self._settled:
                self._note_block_peak(self.blocks[i])
            # The first `depth` blocks are the next forward's first fetches (_end_step arms them into the same
            # pool): keep them instead of copying the same bytes in again.
            keep = self._keep if _KEEP_BOTTOM and i < getattr(self, "depth", 0) else self._release_owned
            release = keep if use is None else (lambda block: keep(block, use))
            # Reentrant checkpoint: the input grad can land before a token-id-only branch (Qwen4Exp n-gram keys)
            # reads its frozen weights, so release only once the inner backward is done.
            task = _graph_task_id()
            if grad is not None and task != -1 and self._forward_task[i] not in (-1, task):
                try:
                    torch.autograd.Variable._execution_engine.queue_callback(lambda: release(self.blocks[i]))
                except RuntimeError:
                    release(self.blocks[i])
            else:
                release(self.blocks[i])
            # Queue here only when the output's grad hook did not; else a checkpoint replay ends the
            # step twice.
            if i == 0 and not self._step_queued:
                self._step_queued = True
                try:
                    torch.autograd.Variable._execution_engine.queue_callback(self._end_step)
                except RuntimeError:  # not inside a backward
                    self._end_step()
            elif i == 0:
                # A deferred release (a first swapped layer whose input needs no grad) can run after the queued
                # _end_step armed the next forward while this block was still resident: arm again, no new step.
                self._arm(forward = True)
        return _opaque(hook)

    def _clear_step_queued(self):
        self._step_queued = False

    @contextmanager
    def layer_major_window(self):
        """A layer-major window splits one step's backward into several autograd graphs: the step ends once,
        when the caller calls _end_step after the window, not at each graph's end."""
        self._layer_major_active = True
        self._layer_major_seen = True
        if self._auto_switched:
            self._unencode_host_blocks()
        try:
            yield
        finally:
            self._layer_major_active = False

    def _end_step(self):
        if self.__dict__.get("_layer_major_active", False):
            self._step_queued = False
            return
        # Backward is done: a wait sample whose forward hook never ran (a recompute that stopped early) is complete.
        for b in self.blocks:
            if getattr(b, "marks", None) is not None and getattr(b, "mark_open", 0) == 1:
                b.mark_open = 3
        if self._step_queued:
            # Clear the mark queued behind deferred releases, so a late _bwd(0) cannot end the step
            # again.
            try:
                torch.autograd.Variable._execution_engine.queue_callback(self._clear_step_queued)
            except RuntimeError:
                self._step_queued = False
        if self._auto and not self._settled:
            # Grads accumulated in the layers below the first swapped one are still allocated here.
            for dv in self._peak_devs:
                self._note_peak(dv)
        self._last_peak, self._step_peak = self._step_peak or {}, {}
        self._steps += 1
        if self._steps == 1 and self._tot is not None:
            # Step 1 includes copies armed at install and warmup: windows start after it. Wait for its events once,
            # so none of its samples is still pending (and later counted in the first window) when the baseline is set.
            for dv in {d for d in self.streams if isinstance(d, torch.device) and d.type == "cuda"} | set(self._peak_devs):
                torch.cuda.synchronize(dv)
            self._harvest()
            self._seen, self._adapt_seen = dict(self._tot), dict(self._tot)
        elif not self._settled:
            self._adapt_depth()
        if self._auto_codec:
            self._auto_codec_step()
        self._arm(forward = True)

    def _plain_peak(self, module, args, kwargs):
        if not self._auto or self._settled or not torch.is_grad_enabled():
            return
        homes = self._peak_devs
        for dv in homes:
            self._note_peak(dv)
        x = next((a for a in args if isinstance(a, torch.Tensor)), None)
        if x is None:
            x = kwargs.get("hidden_states")
        if isinstance(x, torch.Tensor) and x.requires_grad:
            def peak(grad):
                if self._auto and not self._settled:
                    for dv in homes:
                        self._note_peak(dv)
            x.register_hook(_opaque(peak))

    def _hook_state(self, i, layer):
        self.handles.append(layer._register_state_dict_hook(self._state_dict(i)))
        for m in layer.modules():
            if any(p is not None and id(_held(p)) in self.blocks[i].index for p in m._parameters.values()):
                self.handles.append(m._register_load_state_dict_pre_hook(self._load_state_dict(i), with_module = True))
            shards = [n for n, p in m._parameters.items()
                      if p is not None and _held(p) is not p and id(_held(p)) in self.blocks[i].index]
            if shards:
                self.handles.append(_KeepShards(m, shards))

    def _state_dict(self, i):
        def hook(module, state_dict, prefix, local_metadata):
            # Per call: PEFT renames weights after install, and every alias must get the host copy.
            b = self.blocks[i]
            left = getattr(_ADAPTER_SAVE, "left", None)
            host = None if (b.compressed() or b.disk is not None) else b.host
            if host is not None and getattr(b, "ram_copy", None) is not None:
                host = b.ram_copy[1]
            deferred = getattr(_ADAPTER_SAVE, "deferred", None) if left is None else None
            use_placeholders = (left is not None or deferred is not None) and host is None
            own, renamed = {}, []

            def host_value(p, idx, packed):
                nonlocal host
                if use_placeholders and deferred is not None:
                    stand_in = torch.empty(b.sig[idx][0] if _held(p) is p else p.shape, dtype = p.dtype, device = "meta")
                    deferred[id(stand_in)] = (stand_in, b, p, packed)
                    return stand_in
                if use_placeholders:
                    left.add(id(b.empties[idx]))
                    return b.empties[idx]
                # state_dict() under inference_mode must still hand back normal tensors (from_numpy, .cpu()).
                with _no_inference_mode():
                    if host is None:
                        host = b.host_views()
                    if not packed:
                        return _as_held(p, _own_storage(host[idx]))
                    value = own.get(idx)
                    if value is None:
                        value = own[idx] = _as_held(p, _packed_value(_held(p), _own_storage(host[idx])))
                    return value

            for name, p in module.named_parameters(remove_duplicate = False):
                idx = b.index.get(id(_held(p)))
                if idx is None:
                    continue
                if prefix + name in state_dict:
                    state_dict[prefix + name] = host_value(p, idx, True)
                else:
                    renamed.append((_held(p).data, p, idx))
            if not renamed:
                return
            # A child's own state_dict hook ran first and saved p's data under another key (DeepSeek-V4.1's packed
            # experts write `<prefix>gate_up_blocks`): that value is the evicted placeholder or a reused slot view.
            for key, v in list(state_dict.items()):
                if not key.startswith(prefix) or not isinstance(v, torch.Tensor) or v.is_meta:
                    continue
                for data, p, idx in renamed:
                    if _held(v).is_set_to(data):
                        state_dict[key] = host_value(p, idx, type(v) is type(p))
                        break
        return hook

    def _load_state_dict(self, i):
        def hook(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
            # Plain load refuses placeholders; RAM blocks write host copy and live slot; `p` makes torch's copy a no-op.
            if i >= len(self.blocks):
                return
            b = self.blocks[i]
            found = [(prefix + name, p, b.index[id(_held(p))]) for name, p in module._parameters.items()
                     if p is not None and id(_held(p)) in b.index and prefix + name in state_dict]
            if not found:
                return
            host = b.host if (b.disk is None and not b.compressed() and len(b.host) == len(b.params)) else None
            stored = None
            for key, p, idx in found:
                value = state_dict[key]
                if not isinstance(value, torch.Tensor):
                    continue
                whole, p = p, _held(p)
                shape = torch.Size(b.sig[idx][0])
                if p is not whole and _held(value) is not value:
                    if value.shape != whole.shape:
                        error_msgs.append(f"size mismatch for {key}: copying a param with shape {value.shape} from "
                                          f"checkpoint, the shape in current model is {whole.shape}.")
                        state_dict[key] = whole
                        continue
                    if value.placements != whole.placements:
                        value = value.redistribute(placements = whole.placements)
                value = _held(value)
                # A packed stack's scales live on p, not in the host copy: checked here, set once the bytes are.
                bad, companions = _companion_load(p, value, key) if value.shape == shape else (None, None)
                if bad is not None:
                    # `p` so torch's own copy_ (laxer on scale dtype) cannot write a resident stack.
                    error_msgs.append(bad)
                    state_dict[key] = whole
                    continue
                errors = len(error_msgs)
                if value.shape != shape:
                    error_msgs.append(f"size mismatch for {key}: copying a param with shape {value.shape} from "
                                      f"checkpoint, the shape in current model is {shape}.")
                elif host is not None and host[idx] is not None:
                    with torch.no_grad():
                        # No fetch may still be reading the host copy, nor writing the slot.
                        for event in (getattr(b, "events", None) or {}).values():
                            event.synchronize()
                        # A swap installed under inference_mode holds inference host copies.
                        _copy_keeping_mode(host[idx], value)
                        if getattr(b, "ram_copy", None) is not None:
                            _copy_keeping_mode(b.ram_copy[1][idx], value)
                        if b.resident and p.numel() == shape.numel():
                            _copy_keeping_mode(p.data, value)
                else:
                    if stored is None:
                        stored = b.host_views()
                    same = stored[idx]
                    if not torch.equal(same, value.to(device = same.device, dtype = same.dtype)):
                        error_msgs.append(
                            f"Unsloth: offload_layers keeps {key} {'on disk' if b.disk is not None else 'compressed'}"
                            ", so load_state_dict cannot change it. Load these weights before offload_layers is "
                            "installed" + ("" if b.disk is not None else
                                           ", or set UNSLOTH_BLOCK_SWAP_COMPRESS=0 to keep host RAM layers raw") + ".")
                if companions is not None and len(error_msgs) == errors:
                    companions()
                state_dict[key] = whole
        return hook

    @_opaque
    def enter(self, idx):
        """Make layer `idx` resident for code that bypasses the forward hooks (fast decode)."""
        if self._experts is not None:
            # A decode loop of its own may run the experts past their module: it gets whole layers from here on.
            self._experts_declined = True
            self.unlift()
        i = -1 if self.lifted else self.pos.get(idx, -1)
        if 0 <= i < len(self.blocks):
            tier = getattr(self, "_disk_tier", None)
            if tier is not None:
                # As in _enter: else each disk read only starts when its own layer blocks on it.
                tier.pump()
            b = self.blocks[i]
            self._fetch(b, steal = True)
            b.wait()
            if i + self.depth < len(self.blocks):
                self._fetch(self.blocks[i + self.depth])

    @_opaque
    def leave(self, idx):
        i = -1 if self.lifted else self.pos.get(idx, -1)
        if 0 <= i < len(self.blocks):
            self._release(self.blocks[i])
            if i == len(self.blocks) - 1:
                self._arm(forward = True)

    def reset(self):
        self.unlift()
        self.__dict__.pop("_held", None)
        for b in self.blocks:
            self._release_owned(b)
        self._arm(forward = True)

    def remove(self):
        owner = self._owner() if getattr(self, "_owner", None) is not None else None
        if owner is not None and getattr(self, "_per_block_pack", False):
            owner.__dict__.pop("_unsloth_block_swap_per_block", None)
        if self.__dict__.get("_lifted", False) or self.__dict__.get("_experts") is not None:
            BlockSwap.unlift(self)
        try:
            _LIVE_SWAPS.discard(self)
        except TypeError:   # not weak-referenceable (a stand-in object), so never registered
            pass
        self.__dict__.pop("_held", None)
        # Undo snapshots of reversible promotions hold the disk stores and weights: removal ends them.
        self.__dict__.pop("_vram_demotable", None)
        BlockSwap._remove_hooks(self)
        tier = getattr(self, "_disk_tier", None)
        if tier is not None:
            tier.drain()
        # Drain every copy / decode stream before any slot, staging buffer or host arena can be freed.
        decs = (list((getattr(self, "_decoders", {}) or {}).values())
                + list((getattr(self, "_disk_decoders", {}) or {}).values())
                + list((getattr(self, "_vram_decoders", {}) or {}).values()))
        for dev in list(self.streams) + [dec.stream.device for dec in decs]:
            try:
                torch.cuda.synchronize(dev)
            except Exception:
                pass
        # Drained: this list must not keep a decoder alive past _release_decoders below.
        del decs
        # Free the pool first, else the restore can OOM.
        self.free = {}
        self._slab_views = {}
        with _no_inference_mode():
            for b in self.blocks:
                if b.resident and getattr(b, "slot", None) is not None:
                    # torch.save refuses weights of several dtypes viewing one uint8 slot arena.
                    _own_slot_weights(b)
                if not b.resident:
                    if getattr(b, "disk", None) is not None:
                        for p, t in zip(b.params, b.disk_views(b.devices[0])):
                            p.data = t
                            p.__dict__.pop("_unsloth_disk", None)
                    elif getattr(b, "codec", None) and b.compressed():
                        # Decoded on the card one region at a time, then each weight gets its own storage; with
                        # no room for a decoded region next to the weights, decoded on the host instead.
                        for d in list(b.host_buf):
                            mine = [(p, sig) for p, pd, sig in zip(b.params, b.devices, b.sig) if pd == d]

                            def restore(region):
                                # All copies first, then rebind: an OOM midway leaves every weight as it was.
                                out = []
                                for p, (shape, dt, _, off) in mine:
                                    n = torch.Size(shape).numel() * torch.empty(0, dtype = dt).element_size()
                                    out.append(region[off:off + n].view(dt).view(shape).to(d, copy = True))
                                for (p, _), t in zip(mine, out):
                                    p.data = t

                            oom = False
                            try:
                                restore(b._region_on(d, d))
                            except torch.cuda.OutOfMemoryError:
                                oom = True
                            if oom:
                                # Outside the except block, so its traceback no longer holds the decoded region.
                                # No room for a decoded region beside the weights: decode on the host, upload each.
                                # The decode streams were drained above, so their staging ring and aux buffers can
                                # go now (the rest of the restore decodes on the host); empty_cache can then hand
                                # their memory to the uploads.
                                self._release_decoders()
                                self._vram_decoders = {}
                                if b.host_buf[d].device.type == "cuda":
                                    # A card-resident encoding moves to the host first: its VRAM goes back too.
                                    b.host_buf[d] = b.host_buf[d].cpu()
                                torch.cuda.empty_cache()
                                c = b.codec.get(d)
                                restore(_codec().decode_region_cpu(c, b.host_buf[d]) if c is not None
                                        else b.host_buf[d])
                    else:
                        oom = False
                        try:
                            _restore_raw_weights(b)
                        except torch.cuda.OutOfMemoryError:
                            if getattr(b, "in_vram", None) is None or not b.in_vram():
                                raise
                            oom = True
                        if oom:
                            # A region the codec refused stays raw on its card, and a second raw copy beside it
                            # may not fit: the region moves to the host and its VRAM goes back before the uploads.
                            if getattr(b, "ram_copy", None) is not None:
                                b.host_buf, b.host = b.ram_copy
                                b.ram_copy = None
                            else:
                                b.host = [h.cpu() for h in b.host]
                                b.host_buf = {}
                            torch.cuda.empty_cache()
                            _restore_raw_weights(b)
                    b.resident = True
                if getattr(b, "in_vram", None) is not None and b.in_vram():
                    # Restored (or still resident): drop its card-resident encoding now, so the restore never
                    # needs the whole raw model beside every encoding.
                    b.host_buf, b.host = {}, [None] * len(b.params)
        # Callers holding this object (the fast decode loop) must see a no-op, not an empty pool.
        self.blocks = []
        self._decoders = {}
        self._disk_decoders = {}
        self._vram_decoders = {}
        self._chunks = []
        if tier is not None:
            tier.close()
            self._disk_tier = None
        # The spill file closes (its disk space comes back) once no other model still reads from it.
        self._spill_hold = None
        # A removed controller must not keep the model's layers (and their restored GPU weights) alive.
        self._reserve_layers, self._reserve_owner = (), None
        for dev in self.streams:
            torch.cuda.synchronize(dev)

    @contextmanager
    def shaped(self):
        """Expose evicted weight shapes to PEFT using zero-stride placeholders."""
        held = []
        try:
            for b in self.blocks:
                if not b.resident:
                    for p, e, sig in zip(b.params, b.empties, b.sig):
                        held.append((b, p, e))
                        p.data = e.new_zeros(()).expand(sig[0])
            yield
        finally:
            # A block fetched inside the context holds real weights now: leave it.
            for b, p, e in held:
                if not b.resident:
                    p.data = e

    def host_bytes(self):
        """Bytes of the swapped layers, wherever they live off the card (host RAM or the disk tier)."""
        return sum(b.nbytes() for b in self.blocks)

    def ram_bytes(self):
        return sum(b.nbytes() for b in self.blocks if getattr(b, "disk", None) is None
                   and (not b.in_vram() or getattr(b, "ram_copy", None) is not None))

    def vram_codec_stats(self):
        """The compressed VRAM tier: layers kept encoded on their card, stored vs raw bytes, decoded fetches."""
        blocks = [b for b in self.blocks if b.in_vram()]
        decs = getattr(self, "_vram_decoders", {}) or {}
        return {"layers": len(blocks), "raw_bytes": sum(b.nbytes() for b in blocks),
                "stored_bytes": sum(b.wire_bytes() for b in blocks), "fetches": sum(d.fetches for d in decs.values())}

    def disk_bytes(self):
        return sum(b.nbytes() for b in self.blocks if getattr(b, "disk", None) is not None)

    def compression_stats(self):
        """Engagement of the lossless fetch codec: compressed layers, stored vs raw bytes, decoded fetches."""
        blocks = [b for b in self.blocks if getattr(b, "codec", None) and b.compressed()]
        decs = getattr(self, "_decoders", {}) or {}
        return {
            "enabled": bool(getattr(self, "_compress", False)),
            "decode": getattr(self, "_compress_note", None),
            "layers": len(blocks),
            "raw_bytes": sum(b.nbytes() for b in blocks),
            "stored_bytes": sum(b.wire_bytes() for b in blocks),
            "fetches": sum(d.fetches for d in decs.values()),
            "triton": all(d.use_triton for d in decs.values()) if decs else None,
            "fallback": next((d.failed for d in decs.values() if d.failed), None),
            "decoder_bytes": sum(d.nbytes() for d in decs.values()),
            # auto: still measuring, and the copy stall share it decided on (None before the decision).
            "auto_pending": bool(getattr(self, "_auto_codec", False)),
            "auto_stall_share": getattr(self, "_codec_share", None),
        }

    def pool_bytes(self):
        return sum(n for _, n in self._pool_sizes())

    def signatures(self):
        return len(self.free)

    def resident_count(self):
        return sum(b.resident for b in self.blocks)

    def _harvest_copy(self, b):
        # Only finished copies are read: query() never blocks the host.
        def done(events):
            return all(e.query() for e in events.values())

        def add(starts, ends):
            # max(0, ...): HIP can order timestamps of events recorded while a stream sat idle backwards.
            self._tot["copy_ms"] += sum(max(0.0, starts[d].elapsed_time(e)) for d, e in ends.items())
            self._tot["copies"] += 1
            self._tot["copy_bytes"] += b.nbytes()
            if "wire_bytes" in self._tot:
                wire = getattr(b, "wire_bytes", None)
                self._tot["wire_bytes"] += wire() if wire is not None else b.nbytes()

        keep = []
        for starts, ends in getattr(b, "copy_pending", []):
            if done(ends):
                add(starts, ends)
            else:
                keep.append((starts, ends))
        b.copy_pending = keep
        if b.copy_open and done(b.events):
            add(b.t_copy, b.events)
            b.copy_open = False

    def _harvest_marks(self, b):
        if b.mark_open == 2 and b.marks[2].query():
            self._tot["stall_ms"] += max(0.0, b.marks[0].elapsed_time(b.marks[1]))
            self._tot["compute_ms"] += max(0.0, b.marks[1].elapsed_time(b.marks[2]))
            self._tot["layers"] += 1
        elif b.mark_open in (1, 3) and b.marks[1].query():
            # The forward hook never ran (a checkpoint recompute that stopped early): the wait still happened.
            self._tot["stall_ms"] += max(0.0, b.marks[0].elapsed_time(b.marks[1]))
        b.mark_open = 0

    def _harvest(self):
        for b in self.blocks:
            if getattr(b, "copy_open", False) or getattr(b, "copy_pending", None):
                self._harvest_copy(b)
            if (getattr(b, "mark_open", 0) == 2 and b.marks[2].query()) or (
                    getattr(b, "mark_open", 0) == 3 and b.marks[1].query()):
                self._harvest_marks(b)

    def _since(self, seen):
        return {k: self._tot[k] - seen[k] for k in _STAT_KEYS}

    def _auto_codec_step(self):
        """UNSLOTH_BLOCK_SWAP_COMPRESS auto, between steps: once the prefetch depth settled, measure the copy
        stall share over _AUTO_CODEC_STEPS steps and, when copies bound the step, store the host RAM layers
        encoded from then on. Decided once."""
        if self._steps < 2 or not self._settled:
            return
        if self._layer_major_seen:
            self._auto_codec = False
            return
        if self._codec_seen is None:
            self._sync_copies()
            self._codec_seen, self._codec_from = dict(self._tot), self._steps
            return
        if self._steps < self._codec_from + _AUTO_CODEC_STEPS:
            return
        self._auto_codec = False
        self._sync_copies()
        d = self._since(self._codec_seen)
        busy = d["stall_ms"] + d["compute_ms"]
        share = d["stall_ms"] / busy if busy > 0 and d["copies"] > 0 else 0.0
        self._codec_share = share
        if share < _auto_codec_stall():
            return
        n = self._encode_host_blocks()
        if n:
            print(f"Unsloth: offload_layers copies stalled {100 * share:.0f}% of the swapped layers' time, so the "
                  f"{n} host RAM layers are now stored compressed (lossless) and fetches copy fewer bytes "
                  f"({_COMPRESS_ENV}=0 keeps them raw).")

    def _sync_copies(self):
        for dv in {d for d in self.streams if isinstance(d, torch.device) and d.type == "cuda"} | set(self._peak_devs):
            torch.cuda.synchronize(dv)
        self._harvest()

    def _encode_host_blocks(self):
        """Encode every raw single-card host RAM block in place in its pinned region (each encoding is shorter)
        and decode its fetches from now on. Returns how many were encoded (0: unchanged)."""
        codec = _codec()
        host = [b for b in self.blocks if b.disk is None and not b.in_vram() and b.compressible() and not b.compressed()
                and len(b.sizes) == 1 and torch.device(next(iter(b.sizes))).type == "cuda" and b.host_buf]
        if codec is None or not host:
            return 0
        largest = {}
        for b in host:
            d, n = next(iter(b.sizes.items()))
            largest[torch.device(d)] = max(largest.get(torch.device(d), 0), n)
        try:
            # One raw region of host scratch at a time (the copy put back if the codec refuses a region).
            if _host_free()[1] < max(largest.values()):
                return 0
        except Exception:
            return 0
        if not all(self._auto_codec_fits(codec, d, n) for d, n in largest.items()):
            return 0
        decs = {}
        try:
            with _no_inference_mode():
                for d, n in largest.items():
                    ok, triton_on, _ = codec.self_check(d)
                    if not (ok and triton_on):
                        return 0
                    decs[d] = codec.DeviceDecoder(d, min(codec.CHUNK, n // 2) * 3 // 2, codec.max_aux_nbytes(n),
                                                  use_triton = True)
        except torch.cuda.OutOfMemoryError:
            return 0
        # No copy may still read a host region that is about to be rewritten.
        self._sync_copies()
        done = 0
        with torch.no_grad():
            for b in host:
                d = next(iter(b.sizes))
                region = b.host_buf[d]
                # An arena packed under inference mode holds inference tensors: write it in that mode.
                with torch.inference_mode(region.is_inference()):
                    scratch = region.clone()
                    try:
                        enc = codec.encode_region(scratch, device = torch.device(d), out = region)
                    except torch.cuda.OutOfMemoryError:
                        enc = None
                    if enc is None:
                        region.copy_(scratch)
                        # Released before the next block's copy: one raw region of host scratch at a time.
                        del scratch
                        continue
                    parts, c = enc
                    stored = region[:c.nbytes]
                    codec.write_parts(stored, parts)
                b.codec[d] = c
                b.host_buf = {d: stored}
                b.host = [None] * len(b.params)
                # The whole raw-size region stays this block's: _unencode_host_blocks decodes back into it.
                b.auto_region = region
                done += 1
                del scratch
        if not done:
            return 0
        self._compress, self._decoders = True, decs
        self._compress_note = "triton, auto"
        self._auto_switched = True
        self._build_decoders()
        return done

    def _auto_codec_fits(self, codec, d, n):
        """Room on card d for the decoder buffers kept from now on, beside the next step's peak: measured
        between steps, when the activations are gone, so the step's peak, a workspace margin and the optimizer
        reserve are kept free as _grow_pool keeps them."""
        try:
            dec_bytes = codec._RING * (min(codec.CHUNK, n // 2) * 3 // 2) + 2 * codec.max_aux_nbytes(n)
            k = _cuda_index(d)
            # The allocator's high-water mark (since install, or the load's when no window reset it) bounds the
            # step's peak from above: never less room than the step needs.
            peak = max((self._last_peak or {}).get(torch.device(d).index, 0), torch.cuda.max_memory_allocated(d))
            transient = max(0, peak - torch.cuda.memory_allocated(d))
            transient += max(_WORKSPACE_MIN_BYTES, int(torch.cuda.get_device_properties(d).total_memory * _WORKSPACE_FRACTION))
            fresh = self._optimizer_bytes() if (self._reserve_owner is not None or self._reserve_layers) else {}
            transient += max(fresh.get(k, 0), (self._optimizer_reserve or {}).get(k, 0))
            return _free_device_bytes(d) - transient >= dec_bytes
        except Exception:
            return False

    def _unencode_host_blocks(self):
        """Layer-major gradient accumulation started after auto encoded the host layers: one fetch now serves
        every micro-batch, so the copy hides behind compute and the decode would only add GPU time. Decode every
        auto-encoded block back to raw in its region and fetch raw again."""
        self._auto_switched = False
        codec = _codec()
        self._sync_copies()
        for dec in (self._decoders or {}).values():
            torch.cuda.synchronize(dec.stream.device)
        n = 0
        with _no_inference_mode(), torch.no_grad():
            for b in self.blocks:
                region = getattr(b, "auto_region", None)
                if region is None:
                    continue
                d = next(iter(b.sizes))
                c, dec = b.codec[d], (self._decoders or {}).get(torch.device(d))
                try:
                    # On the card (a raw layer of scratch there), else on the host.
                    if dec is None:
                        raise torch.cuda.OutOfMemoryError("no decoder")
                    tmp = torch.empty(c.raw_nbytes, dtype = torch.uint8, device = d)
                    stream, done = torch.cuda.Stream(d), torch.cuda.Event()
                    stream.wait_stream(torch.cuda.current_stream(d))
                    dec.fetch(c, b.host_buf[d], tmp, stream, done)
                    done.synchronize()
                    raw = tmp
                except torch.cuda.OutOfMemoryError:
                    raw = codec.decode_region_cpu(c, b.host_buf[d])
                # The region keeps the inference mode it was packed in.
                with torch.inference_mode(region.is_inference()):
                    region[:c.raw_nbytes].copy_(raw)
                del raw
                b.codec[d] = None
                b.host_buf = {d: region}
                # From the block's signature: an evicted weight's .data is an empty placeholder.
                b.host = [region[off:off + torch.Size(shape).numel() * torch.empty(0, dtype = dt).element_size()]
                          .view(dt).view(shape) for shape, dt, _, off in b.sig]
                b.auto_region = None
                # Its decoder's staging ring and aux buffers go too.
                b.decoders = None
                n += 1
        # Every host block was handed the auto decoders (raw ones too, when the codec refused their region):
        # drop each reference so their GPU buffers go.
        auto_decs = self._decoders
        for b in self.blocks:
            if getattr(b, "decoders", None) is auto_decs:
                b.decoders = None
        self._decoders = {}
        self._compress = False
        self._compress_note = "auto, back to raw under layer-major accumulation"
        if n:
            print(f"Unsloth: offload_layers fetches the {n} host RAM layers raw again: layer-major gradient "
                  "accumulation fetches each once per step, so the copy hides behind compute.")

    def _adapt_depth(self):
        # Between steps only: the "keep the last depth blocks" rule in _post must not change mid-sweep.
        self._harvest()
        d = self._since(self._adapt_seen)
        if d["layers"] == 0 or d["copies"] == 0:
            return
        self._sampled += 1
        if self._sampled < _AUTO_SAMPLE and self._steps < _AUTO_STEPS:
            return
        self._sampled = 0
        self._adapt_seen = dict(self._tot)
        busy = d["compute_ms"] + d["stall_ms"]
        stall = d["stall_ms"] / busy if busy > 0 else 0.0
        # Measured, not predicted: a slot that does not cut the stall (a bus slower than compute, or noise)
        # is given back, so a slow bus costs one slot for a couple of steps.
        if self._last_stall is not None and stall > 0.75 * self._last_stall:
            self._shrink_pool()
            self.depth -= 1
            self._settled = True
        elif stall > _AUTO_STALL and self.depth < _AUTO_MAX_DEPTH and self._grow_pool():
            self.depth += 1
            self._last_stall = stall
        else:
            self._settled = True
        if self._steps >= _AUTO_STEPS:
            self._settled = True
        if self._settled:
            print(f"Unsloth: offload_layers prefetch_depth = 'auto' settled on {self.depth} "
                  f"(copies stalled {100 * stall:.1f}% of the swapped layers' time).")

    def _output_peak(self, module, args, output):
        if not self._auto or self._settled:
            return
        self._step_queued = False
        homes = self._peak_devs
        for dv in homes:
            self._note_peak(dv)
        out = _output_logits(output)
        node = getattr(out, "grad_fn", None) if isinstance(out, torch.Tensor) else None
        # When the output's grad lands, the op that consumed the output (the loss) has just held the output,
        # its grad and a temporary of the same size; only the grad is still allocated. A node hook, not a
        # tensor hook: callers keep only the loss, and a tensor hook dies with the dropped output.
        hooks = [(node, out.device, out.nbytes)] if node is not None else []
        # The loss too: fused cross entropy (Unsloth's) computes it from the hidden states, so returned logits
        # (UNSLOTH_RETURN_LOGITS=1) need not be its ancestors and backward from the loss never reaches them.
        loss = getattr(output, "loss", None)
        if loss is None and isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
            loss = output[0] if output[0].numel() == 1 else None
        loss_node = getattr(loss, "grad_fn", None) if isinstance(loss, torch.Tensor) else None
        if loss_node is not None and loss_node is not node:
            hooks.append((loss_node, None, 0))
        for node, dev, size in hooks:

            def grad_peak(*_, dev = dev, size = size):
                if self._auto and not self._settled:
                    for dv in homes:
                        self._note_peak(dv, extra = 2 * size if dev is not None and _cuda_index(dv) == _cuda_index(dev)
                                        else 0)
                    # Queued from the outer graph, so it runs after the whole backward: a reentrant checkpoint's
                    # inner backward per layer, layers below the first swapped one and a frozen first block included.
                    if not self._step_queued:
                        self._step_queued = True
                        torch.autograd.Variable._execution_engine.queue_callback(self._end_step)
            register = getattr(node, "register_prehook", None) or node.register_hook
            register(_opaque(grad_peak))

    def _note_block_peak(self, b):
        for dv in b.sizes or (b.home,):
            self._note_peak(dv)

    def _note_peak(self, dv, extra = 0):
        # Our own per-step high-water mark: torch's peak counter still holds the load and the pre-swap model.
        if dv is None:   # a block with nothing swappable (all trainable, or only shared weights) has no home card
            return
        if self._step_peak is None:
            self._step_peak = {}
        k = torch.device(dv).index
        self._step_peak[k] = max(self._step_peak.get(k, 0), torch.cuda.memory_allocated(dv) + extra)

    def _optimizer_bytes(self):
        """AdamW's two fp32 moments + the foreach temporary per trainable param (12 bytes), per card. Read from the
        current params: adapters attached after install (PEFT on a swapped base) count too."""
        owner = self._reserve_owner() if self._reserve_owner is not None else None
        params = owner.parameters() if owner is not None else \
            (q for layer in self._reserve_layers for q in layer.parameters())
        reserve, seen = {}, set()
        for q in params:
            if q.requires_grad and q.is_cuda and id(q) not in seen:
                seen.add(id(q))
                k = _cuda_index(q.device)
                reserve[k] = reserve.get(k, 0) + q.numel() * 12
        return reserve

    def _grow_pool(self):
        """One more slot for every pool that can use one, if each card still has room for it."""
        sigs = [_pool_key(b) for b in self.blocks]
        want = [s for s in self.free if sigs.count(s) > self.depth + 1]
        if not want:
            # Every block already has a slot of its own (signatures alternating A/B/A/B): a deeper lookahead
            # allocates nothing and only starts each copy earlier, up to one block short of the whole sweep.
            return self.depth + 1 < len(self.blocks)
        need = {}
        for s in want:
            for dv, n in self._slot_sizes(s).items():
                need[dv] = need.get(dv, 0) + n
        fresh = self._optimizer_bytes() if (self._reserve_owner is not None or self._reserve_layers) else {}
        reserve = {k: max(fresh.get(k, 0), self._optimizer_reserve.get(k, 0)) for k in {*fresh, *self._optimizer_reserve}}
        for dv, n in need.items():
            # Between steps the activations are gone; keep room for the next step's peak.
            k = _cuda_index(dv)
            peak = (self._last_peak or {}).get(torch.device(dv).index, 0)
            # Hook samples miss temporaries made and freed inside a layer or the loss: once the allocator's
            # high-water mark has risen past where it stood at install, that mark is a real training peak.
            hwm = torch.cuda.max_memory_allocated(dv)
            if self._hwm_fresh or hwm > self._hwm_base.get(k, hwm):
                peak = max(peak, hwm)
            transient = max(0, peak - torch.cuda.memory_allocated(dv))
            # Still keep a workspace margin for intra-op temporaries the samples cannot see.
            transient += max(_WORKSPACE_MIN_BYTES, int(torch.cuda.get_device_properties(dv).total_memory * _WORKSPACE_FRACTION))
            # optimizer.step() runs after every peak sample: keep room for AdamW's two moments (lazily allocated on
            # the first step) and the foreach temporary, as plan_block_swap budgets them.
            transient += reserve.get(_cuda_index(dv), 0)
            if _free_device_bytes(dv) - transient < 2 * n:
                return False
        try:
            slots = [(s, self._new_slot(s)) for s in want]
        except torch.cuda.OutOfMemoryError:
            # Optional: a deeper lookahead that does not fit keeps the current depth (and the step's results).
            return False
        for s, slot in slots:
            self.free[s].append(slot)
        return True

    def _shrink_pool(self):
        sigs = [_pool_key(b) for b in self.blocks]
        for s, free in self.free.items():
            held = sum(_pool_key(b) == s and b.slot is not None for b in self.blocks)
            if free and held + len(free) > min(self.depth, sigs.count(s)):
                self._drop_slab(free.pop())

    def stats(self, reset = True):
        """Where each swapped layer is, plus copy / stall / compute totals since the last call."""
        self._harvest()
        window = self._since(self._seen)
        if reset:
            self._seen = dict(self._tot)
        state = {}
        for li, b in zip(self.indices, self.blocks):
            on_disk = getattr(b, "disk", None) is not None
            if not b.resident:
                state[li] = "disk" if on_disk else "host"
            elif on_disk and b.disk_state:
                state[li] = "reading"
            elif b.pending:
                state[li] = "held"
            elif not all(e.query() for e in b.events.values()):
                state[li] = "copying"
            else:
                state[li] = "gpu"
        return {
            "total_layers": self.total,
            "swapped": list(self.indices),
            "state": state,
            "current": self.current,
            "prefetch_depth": self.depth,
            "auto_depth": self._auto,
            "depth_settled": self._settled,
            "host_bytes": self.host_bytes(),
            "ram_bytes": self.ram_bytes(),
            "pinned_bytes": self.pinned_bytes,
            "pool_bytes": self.pool_bytes(),
            "timing": _TIMING,
            "compression": self.compression_stats(),
            "vram_codec": self.vram_codec_stats(),
            **window,
            **self._disk_stats(reset),
        }

    def _disk_stats(self, reset):
        """Disk layers, plus reads / bytes / time since the last stats()."""
        tier = getattr(self, "_disk_tier", None)
        disk = [b for b in self.blocks if getattr(b, "disk", None) is not None]
        out = {"disk_layers": len(disk), "disk_bytes": sum(b.nbytes() for b in disk),
               "disk_dir": disk[0].disk_store.directory if disk else None,
               # Bytes read in place from the checkpoint files, and bytes this process wrote to its spill file.
               "disk_inplace_bytes": sum(getattr(b.disk_store, "ckpt_bytes", 0) for b in disk),
               "disk_spill_written": getattr(getattr(_disk(), "live_spill", lambda: None)(), "written", 0),
               "disk_promoted": getattr(self, "_promoted", 0) + getattr(self, "_recovered", 0),
               # Disk layers moved into spare card memory after the adapters were attached.
               "disk_vram_promoted": getattr(self, "_vram_promoted", 0),
               "disk_vram_promoted_bytes": getattr(self, "_vram_promoted_bytes", 0),
               "host_vram_promoted": getattr(self, "_host_vram_promoted", 0),
               "host_vram_promoted_bytes": getattr(self, "_host_vram_promoted_bytes", 0)}
        now = tier.stats() if tier is not None else {}
        seen = getattr(self, "_disk_seen", None) or {}
        for k in ("disk_reads", "disk_staged_reads", "disk_read_bytes", "disk_read_ms", "disk_wait_ms"):
            out[k] = now.get(k, 0) - seen.get(k, 0)
        if reset and tier is not None:
            self._disk_seen = dict(now)
        return out


_STAT_KEYS = ("copies", "copy_ms", "copy_bytes", "wire_bytes", "stall_ms", "compute_ms", "layers")


def _text_config(config):
    candidates = []
    get = getattr(config, "get_text_config", None)
    if callable(get):
        try:
            candidates.append(get())
        except Exception:
            pass
    # T5Gemma on transformers 4.56 returns the outer config, which has no width: try the sub-configs.
    candidates += [getattr(config, "text_config", None), getattr(config, "decoder", None), config]
    for c in candidates:
        if c is not None and any(getattr(c, k, None) for k in ("hidden_size", "n_embd", "d_model")):
            return c
    return next(c for c in candidates if c is not None)


# Measured 42 on Llama-3.1-8B 4-bit with Unsloth checkpointing, rounded up; a whole Qwen3-8B 4-bit LoRA step on a T4
# (third step, state kept between steps included) measured 48-50.
_ACTIVATION_BYTES_PER_TOKEN_HIDDEN = 48
# sm80+ flash attention backward workspaces (fp32 dq, GQA-expanded dk / dv): Qwen3-8B on L4 / A100 measured 62-66
# B/token/hidden vs the T4's 48-50.
_FLASH_BACKWARD_BYTES_PER_QUERY_CHANNEL = 16


# Allocator slack, and the 16-bit vision tower of the Gemma-3 4-bit uploads, which the size table counts as 4-bit.
_SMALL_LOGITS_MARGIN_BYTES = 512 << 20


# Models whose load fit only with the smaller logits charge: their later estimates use it too.
_SMALL_LOGITS_LOADS = set()


def _plan_key(text):
    return tuple(_config_get(text, name) for name in ("model_type", "hidden_size", "num_hidden_layers"))


def remember_small_logits(config, needed):
    (_SMALL_LOGITS_LOADS.add if needed else _SMALL_LOGITS_LOADS.discard)(_plan_key(_text_config(config)))


def _has_experts(text):
    counts = [_config_get(text, name) or 0
              for name in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")]
    return any((max(n, default = 0) if isinstance(n, (list, tuple)) else n) > 1 for n in counts)


def _fused_loss_rows(tokens, hidden, vocab):
    """Rows of logits Unsloth's fused loss builds at once; 0 when the loss builds them all."""
    try:
        from unsloth_zoo.fused_losses.chunked_logprob import _FUSED_LINEAR
        from unsloth_zoo.fused_losses.cross_entropy_loss import _use_chunked_ce
        from unsloth_zoo.fused_losses.fused_linear import fused_linear_rows
        if not (_FUSED_LINEAR and _use_chunked_ce({}, None)):
            return 0
        # bytes_per_logit = 0 skips the free memory cap, which only shrinks the chunk.
        return fused_linear_rows(tokens, hidden, vocab, bytes_per_logit = 0)
    except Exception:  # this file loaded on its own
        return 0


def _small_logits_peak(text, tokens, hidden, vocab, activations, batch_size, wide):
    """max(activations, one chunk of the fused loss's logits) plus a margin, never more than `wide` (2048 rows of
    logits). A MoE keeps `wide` (it also covers a layer's decoded 4-bit expert stacks), as does a DDP rank (its batch 1
    plan is never redone)."""
    try:
        if _has_experts(text) or int(os.environ.get("WORLD_SIZE", "1") or 1) > 1:
            return wide
    except Exception:
        return wide
    chunk = _fused_loss_rows(tokens, hidden, vocab) * vocab * 4
    if not chunk:
        return wide
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1":
        activations = activations * 2  # measured in 16-bit; the loader sets this where the model trains in float32
    # The load plans batch 1 before the trainer's batch is known: leave room for the notebooks' 2 rows.
    activations = activations * max(2, batch_size) // batch_size
    return min(wide, max(activations, chunk) + _SMALL_LOGITS_MARGIN_BYTES + activations // 4)


def _flash_backward_bytes_per_token(text, hidden):
    heads = _config_get(text, "num_attention_heads") or 0
    head_dim = _config_get(text, "head_dim") or (int(hidden) // heads if heads else 0)
    # Gemma-4 full-attention layers before transformers 5.15, where the global head_dim is the sliding one.
    head_dim = max(int(head_dim), int(_config_get(text, "global_head_dim") or 0))
    return int(heads) * int(head_dim) * _FLASH_BACKWARD_BYTES_PER_QUERY_CHANNEL


# What a decoder layer's checkpointed backward holds, measured on Gemma-3 and Qwen3 with 2 to 24 rows of 2048 tokens.
_MLP_BYTES_PER_TOKEN = 10
_HIDDEN_BYTES_PER_TOKEN = 18
_POST_NORM_BYTES_PER_TOKEN = 8
# The MLP works on one residual stream. Qwen4-35B-A3B (4 streams) on an L4: the peak grows by 178 B/token/hidden over
# 480 steps of 7,000 to 7,800 tokens. Rows past this length were measured higher (up to 235).
_STREAM_WIDE_ROW_TOKENS = 16384
_KNOWN_BATCH_FRAGMENTATION = 1 / 16
_KNOWN_BATCH_SAFETY_BYTES = 128 << 20
_KNOWN_BATCH_MARGIN_BYTES = 256 << 20


def _known_batch_activations(text, tokens, hidden, flash_attention, seq_len = 0):
    wide = _config_get(text, "intermediate_size") or 0
    wide = max(int(w) for w in wide) if isinstance(wide, (list, tuple)) and wide else int(wide or 0)
    kind = str(_config_get(text, "model_type") or "")
    mlp, streams = _MLP_BYTES_PER_TOKEN * (wide or 4 * hidden), residual_streams(text)
    per_token = _HIDDEN_BYTES_PER_TOKEN * hidden
    if kind.startswith(("gemma2", "gemma3", "gemma4", "glm4")):
        per_token += _POST_NORM_BYTES_PER_TOKEN * hidden
    if seq_len > _STREAM_WIDE_ROW_TOKENS:
        mlp *= streams
    per_token = max(mlp + per_token * streams, _ACTIVATION_BYTES_PER_TOKEN_HIDDEN * hidden * streams)
    if flash_attention:
        per_token += _flash_backward_bytes_per_token(text, hidden)
    if os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1":
        per_token *= 2
    return tokens * per_token


def training_step_bytes(config, seq_len, batch_size = 1, extra_bytes = 0, flash_attention = None, device = None,
                        logit_rows = None):
    """Card memory a step of `batch_size` rows of `seq_len` tokens needs besides the weights, `extra_bytes` (gradients and
    optimizer state) included. For a batch that is known: a loader's plan leaves more room
    (estimate_training_reserve_bytes). `logit_rows` (None: the rows Unsloth's fused loss builds at once)."""
    text = _text_config(config)
    hidden = int(getattr(text, "hidden_size", None) or getattr(text, "n_embd", None) or getattr(text, "d_model", None) or 0)
    vocab = int(getattr(text, "vocab_size", None) or 0)
    tokens = max(1, int(seq_len)) * max(1, int(batch_size))
    if flash_attention is None:
        flash_attention = _flash_attention_backward(device)
    if logit_rows is None:
        logit_rows = _fused_loss_rows(tokens, hidden, vocab) or 2048
    kernel, states = _linear_attention_bytes(text, seq_len, batch_size)
    base = max(_known_batch_activations(text, tokens, hidden, flash_attention, int(seq_len)), min(tokens, logit_rows) * vocab * 4)
    base += int(extra_bytes) + states
    return int(base + base * _KNOWN_BATCH_FRAGMENTATION + _KNOWN_BATCH_SAFETY_BYTES + kernel)


def _known_batch_reserve_bytes(config, seq_len, batch_size, extra_bytes, flash_attention, device):
    rows = 2048 if _has_experts(_text_config(config)) else None
    return _KNOWN_BATCH_MARGIN_BYTES + training_step_bytes(
        config, seq_len, batch_size, extra_bytes, flash_attention, device, logit_rows = rows)


def _flash_attention_backward(device = None):
    try:
        return torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] >= 8
    except Exception:
        return False


def _config_get(config, name, default = None):
    """Copy of unsloth_zoo.utils._config_get (this module loads standalone). getattr, but a per-layer attribute of a
    heterogeneous config (Gemma-4 head_dim) gives its largest layer's value: transformers >= 5.15 raises on the
    global read, or returns one layer's value under allow_global_per_layer_attribute_access."""
    try:
        value, per_layer = getattr(config, name), False
    except AttributeError:
        value, per_layer = None, False
    except Exception:
        value, per_layer = None, True
    if not per_layer:
        try:
            per_layer = name in (getattr(config, "per_layer_attributes", None) or ())
        except Exception:
            per_layer = False
    values = []
    if per_layer:
        try:
            layers = getattr(config, "per_layer_config", None)
            layers = list(layers) if layers is not None else []
            values = [v for v in (getattr(layer, name, None) for layer in layers) if v is not None]
        except Exception:
            values = []
    if not values and value is not None:   # the global value only when no layer gives one
        values = [value]
    try:
        return max(values) if values else default
    except Exception:
        return default if value is None else value


# Same table as unsloth's _residual_width.py. Unlisted families count hc_mult / hc_count only beside another
# hyper-connection field: a lone hc_count may mean something else.
_STREAM_FAMILIES = (("qwen4", "hc_count"), ("deepseek_v41", "hc_mult"), ("glm5_next", "hc_mult"))
_HYPER_CONNECTION_MARKERS = ("hc_eps", "hc_sinkhorn_iters", "hc_lowrank")


def _is_stream_count(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 1


def residual_streams(text):
    """Residual streams between decoder layers: hc_count / hc_mult on hyper-connection models, else 1."""
    model_type = str(getattr(text, "model_type", "") or "")
    attrs = [attr for prefix, attr in _STREAM_FAMILIES if model_type.startswith(prefix)][:1]
    if not attrs and any(getattr(text, m, None) is not None for m in _HYPER_CONNECTION_MARKERS):
        attrs = ("hc_mult", "hc_count")
    return next((getattr(text, a) for a in attrs if _is_stream_count(getattr(text, a, None))), 1)


def estimate_training_reserve_bytes(config, seq_len, batch_size = 1, extra_bytes = 0,
                                    logit_rows = 2048, safety_bytes = 256 << 20, fragmentation = 1 / 16,
                                    flash_attention = None, device = None, known_batch = False, small_logits = None):
    """max(activations, fp32 logits of `logit_rows` rows) + `extra_bytes`, plus `fragmentation` for split allocator
    blocks. The loss runs at the end of forward and the activation peak is in backward, so they never coexist.
    `flash_attention` (None: whether `device` is sm80+) adds the flash attention backward workspaces. `known_batch`: the
    trainer runs these rows, so what they need (training_step_bytes) plus a fixed margin. `small_logits`: charge the
    logits the fused loss builds at once (_small_logits_peak), which leaves less room for a batch the load does not know;
    None: only for a model that could load no other way."""
    if known_batch:
        return _known_batch_reserve_bytes(config, seq_len, batch_size, extra_bytes, flash_attention, device)
    text = _text_config(config)
    hidden = (getattr(text, "hidden_size", None) or getattr(text, "n_embd", None)
              or getattr(text, "d_model", None) or 0)
    vocab = getattr(text, "vocab_size", None) or 0
    tokens = max(1, int(seq_len)) * max(1, int(batch_size))
    # Checkpointed layer inputs are hidden * streams wide (Qwen4-35B-A3B measured 140-235 B/token/hidden at 32K-128K).
    activations = tokens * int(hidden) * residual_streams(text) * _ACTIVATION_BYTES_PER_TOKEN_HIDDEN
    if flash_attention is None:
        flash_attention = _flash_attention_backward(device)
    if flash_attention:
        activations += tokens * _flash_backward_bytes_per_token(text, hidden)
    peak = max(activations, min(tokens, int(logit_rows)) * int(vocab) * 4)
    if small_logits is None:
        small_logits = _plan_key(text) in _SMALL_LOGITS_LOADS
    if small_logits:
        peak = _small_logits_peak(text, tokens, int(hidden), int(vocab), activations, max(1, int(batch_size)), peak)
    # fla's kernel memory sits outside torch's allocator: no fragmentation on it.
    kernel, states = _linear_attention_bytes(text, seq_len, batch_size)
    base = peak + int(extra_bytes) + states
    return int(base + base * fragmentation + int(safety_bytes) + kernel)


# fla's Triton kernels keep 1 GiB outside torch's allocator after their first step (Qwen4-35B-A3B on L4: +748 MiB).
_LINEAR_ATTENTION_KERNEL_BYTES = 1 << 30
_LINEAR_ATTENTION_CHUNK = 64


@functools.lru_cache(maxsize = None)
def _fla_available():
    # transformers' own gate (version floor, CUDA), so the reserve follows the backend the layers will bind.
    try:
        from transformers.utils.import_utils import is_flash_linear_attention_available
    except Exception:
        try:
            return importlib.util.find_spec("fla") is not None
        except (ImportError, ValueError):
            return False
    try:
        return bool(is_flash_linear_attention_available())
    except Exception:
        return False


def _linear_attention_bytes(text, seq_len, batch_size = 1):
    """(kernel, states) bytes of linear_attention layers: fla's memory; [key, value] states + grads (bf16 under fla, else fp32)."""
    types = _config_get(text, "layer_types") or ()
    if isinstance(types, str) or not any(str(t) == "linear_attention" for t in types):
        return 0, 0
    heads = _config_get(text, "linear_num_value_heads") or 0
    key_dim = _config_get(text, "linear_key_head_dim") or 0
    value_dim = _config_get(text, "linear_value_head_dim") or 0
    if not (heads and key_dim and value_dim):
        return 0, 0
    fla = _fla_available()
    chunks = max(1, int(batch_size)) * -(-max(1, int(seq_len)) // _LINEAR_ATTENTION_CHUNK)
    states = chunks * int(heads) * int(key_dim) * int(value_dim) * (2 if fla else 4) * 2
    return (_LINEAR_ATTENTION_KERNEL_BYTES if fla else 0), states


def linear_attention_reserve_bytes(text, seq_len, batch_size = 1):
    return sum(_linear_attention_bytes(text, seq_len, batch_size))


def lora_param_count(layers, r = 16, expert_stacks = True):
    """r * (in + out) per linear in `layers`, per expert on fused [experts, in, out] weights (expert_stacks = False
    leaves those out)."""
    total = 0
    for layer in layers:
        for module in layer.modules():
            i, o = getattr(module, "in_features", None), getattr(module, "out_features", None)
            if isinstance(i, int) and isinstance(o, int) and not list(module.children()):
                total += r * (i + o)
                continue
            weight = getattr(module, "weight", None)
            # transformers Conv1D (GPT-2 family): `nf` outputs, weight stored [in, out].
            if isinstance(getattr(module, "nf", None), int) and weight is not None and weight.dim() == 2:
                total += r * (weight.shape[0] + weight.shape[1])
                continue
            if not expert_stacks:
                continue
            for name, p in module.named_parameters(recurse = False):
                if p.dim() == 3 and "lora_" not in name:
                    total += r * p.shape[0] * (p.shape[1] + p.shape[2])
    return total


def usable_device_bytes(device):
    """Bytes this process can still allocate on `device`."""
    return _free_device_bytes(device)


def _free_device_bytes(device):
    """Free plus cached-but-unused bytes on `device`, held to torch.cuda.set_per_process_memory_fraction."""
    try:
        from unsloth_zoo.memory_budget import cuda_reusable_bytes
    except Exception:  # this file loaded on its own
        free, total = torch.cuda.mem_get_info(device)
        return max(0, int(free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)))
    return cuda_reusable_bytes(device)[0]


def _pool_key(block):
    return getattr(block, "pkey", None) or block.sig


def _layer_signature(params):
    return tuple((tuple(p.shape), p.dtype) for _, p in params)


def _file_backed_ranges():
    """[(start, end)] of this process's file-backed mappings (Linux /proc/self/maps); [] elsewhere."""
    out = []
    try:
        with open("/proc/self/maps", "r", encoding = "utf-8", errors = "replace") as f:
            for line in f:
                fields = line.split(maxsplit = 5)
                if len(fields) < 6 or not fields[5].strip().startswith("/") or fields[4] == "0":
                    continue   # anonymous, [heap], [stack] or a pseudo file (inode 0)
                lo, hi = (int(x, 16) for x in fields[0].split("-"))
                out.append((lo, hi))
    except OSError:
        return []
    return out


def _in_ranges(ptr, ranges):
    return any(lo <= ptr < hi for lo, hi in ranges)


def _cuda_index(dv):
    """The card index of a CUDA device (a bare "cuda" is the current card); None for anything else."""
    d = torch.device(dv)
    if d.type != "cuda":
        return None
    return d.index if d.index is not None else torch.cuda.current_device()


def _resolved_depth(prefetch_depth):
    """The depth BlockSwap starts at: "auto" starts at 1 (2 when timing is off, the fixed default)."""
    if prefetch_depth == "auto":
        return 1 if _TIMING else 2
    return max(1, int(prefetch_depth))


def _pool_bytes(sizes, depth, sigs = None):
    depth = _resolved_depth(depth)  # as BlockSwap
    counts = {}
    for i, b in enumerate(sizes):
        key = sigs[i] if sigs is not None else b
        size, count = counts.get(key, (b, 0))
        counts[key] = (max(size, b), count + 1)
    per_layout = sum(b * min(depth + 1, c) for b, c in counts.values())
    if sigs is not None and len(counts) > 1 and _shared_slots_enabled():
        return min(per_layout, max(sizes) * min(depth + 1, len(sizes)))
    return per_layout


def auto_swap_indices(layers, reserve_bytes, prefetch_depth = 2, free_bytes = None, tiers = False,
                      host_free_bytes = None):
    """Fewest layers to move to host RAM so each GPU keeps `reserve_bytes` free, net of the slot pool.

    Returns (indices, shortfall_left); shortfall_left > 0 when one layer per device must stay and it is not enough.
    `tiers = True` also returns the indices host RAM cannot hold (`host_free_bytes`, default the measured free RAM
    less the system reserve and UNSLOTH_OFFLOAD_HOST_LIMIT), which BlockSwap serves from the disk tier."""
    indices, left = _auto_swap_indices(layers, reserve_bytes, prefetch_depth, free_bytes)
    if not tiers:
        return indices, left
    return indices, left, _disk_tier_indices(layers, indices, host_free_bytes, _resolved_depth(prefetch_depth))


_DISK_PLACEMENT_ENV = "UNSLOTH_OFFLOAD_DISK_PLACEMENT"


def _disk_placement(movable, n_disk, depth):
    """Which of `movable` (swapped block positions, sweep order) to serve from disk, `n_disk` of them; None keeps
    the tail (UNSLOTH_OFFLOAD_DISK_PLACEMENT=tail).

    Disk blocks go first where a fetch is skipped: the last `depth` blocks stay on the card from forward to
    backward, and the first `depth` from backward to the next forward. The rest are spread evenly between the
    host RAM blocks, so a read is always in flight while RAM blocks compute, instead of the disk idling through a
    run of RAM blocks and then stalling through a run of disk blocks."""
    if os.environ.get(_DISK_PLACEMENT_ENV, "spread").strip().lower() == "tail":
        return None
    m = list(movable)
    n_disk = min(n_disk, len(m))
    if n_disk <= 0:
        return set()
    ends = []
    depth = max(0, int(depth))
    for j in range(depth):
        ends.append(len(m) - 1 - j)
        if _KEEP_BOTTOM:
            ends.append(j)
    pick = []
    for j in ends:
        if len(pick) < n_disk and 0 <= j < len(m) and j not in pick:
            pick.append(j)
    rest = [j for j in range(len(m)) if j not in pick]
    left = n_disk - len(pick)
    if left > 0:
        pick += [rest[(2 * t + 1) * len(rest) // (2 * left)] for t in range(left)]
    return {m[j] for j in pick}


_DEMOTE_FIELDS = ("host", "host_buf", "disk", "disk_store", "disk_runs", "disk_state", "disk_ready", "disk_futs",
                  "stage", "tier")


def _promotion_order(disk, n_blocks, depth):
    """Disk block positions in the order to move them into host RAM: first those read twice per micro-batch, every
    other one so the rest stay spread out, then those at a turnaround (kept on the card there, read once)."""
    depth = max(0, int(depth))
    ends = {n_blocks - 1 - j for j in range(depth)} | ({j for j in range(depth)} if _KEEP_BOTTOM else set())
    mid = [k for k in disk if k not in ends]
    return mid[::2] + mid[1::2] + [k for k in disk if k in ends]


def _disk_tier_indices(layers, indices, host_free_bytes = None, prefetch_depth = 2):
    """The swapped `indices` host RAM cannot hold, as BlockSwap's install picks them."""
    if not indices:
        return []
    sizes = [sum(p.nbytes for _, p in _swappable(layers[i])) for i in indices]
    if host_free_bytes is None:
        try:
            host_free_bytes = _host_share(_host_free()[1]) + sum(
                p.nbytes for i in indices for _, p in _swappable(layers[i]) if p.device.type == "cpu")
        except Exception:
            return []
        limit = _disk().host_limit_bytes()
        if limit is not None:
            host_free_bytes = min(host_free_bytes, limit)
    if sum(sizes) <= host_free_bytes:
        return []
    budget = host_free_bytes - 2 * _disk()._round_up(max(sizes)) - max(sizes)
    used, out = 0, []
    for i, n in zip(indices, sizes):
        if used + n > budget:
            out.append(i)
        else:
            used += n
    spread = _disk_placement(range(len(indices)), len(out), prefetch_depth) if out else None
    if spread is not None and sum(n for j, n in enumerate(sizes) if j not in spread) <= budget:
        return [indices[j] for j in sorted(spread)]
    return out


def _auto_swap_indices(layers, reserve_bytes, prefetch_depth = 2, free_bytes = None):
    # Params shared across layers stay on the card under BlockSwap, so they free nothing.
    owners = {}
    for i, layer in enumerate(layers):
        for _, p in _swappable(layer):
            owners.setdefault(id(p), set()).add(i)
    by_device = {}
    for i, layer in enumerate(layers):
        params = [(k, p) for k, p in _swappable(layer) if len(owners[id(p)]) == 1]
        if not params or params[0][1].device.type != "cuda":
            continue
        by_device.setdefault(params[0][1].device, []).append(
            (i, sum(p.nbytes for _, p in params), _layer_signature(params))
        )
    chosen, left = [], 0
    for device, items in by_device.items():
        free = (free_bytes or {}).get(device)
        if free is None:
            free = _free_device_bytes(device)
        need = int(reserve_bytes) - free
        if need <= 0:
            continue
        pick = []
        for n in range(1, len(items)):
            pick = [items[k] for k in swap_indices(len(items), n)]
            sizes, sigs = [b for _, b, _ in pick], [g for _, _, g in pick]
            if sum(sizes) - _pool_bytes(sizes, prefetch_depth, sigs) >= need:
                break
        else:
            sizes, sigs = [b for _, b, _ in pick], [g for _, _, g in pick]
            left = max(left, need - (sum(sizes) - _pool_bytes(sizes, prefetch_depth, sigs)))
        chosen += [i for i, _, _ in pick]
    return sorted(chosen), left


def _mark_host_kept(model):
    names = getattr(model, "_no_placement_params", None)
    if not names or os.environ.get("UNSLOTH_PLACE_NO_PLACEMENT_PARAMS", "0") == "1":
        return
    params = list(model.named_parameters(remove_duplicate = False))
    # Tag the whole owner module, not the parameter: a host load replaces the Parameter.
    try:
        from .device_map_planner import no_placement_matcher
    except ImportError:  # loaded as a standalone file (tests): same rule, inline
        def no_placement_matcher(model, names):
            dotted = [n for n in names if "." in n]
            bare = {n for n in names if "." not in n}
            no_split = set(getattr(model, "_no_split_modules", None) or [])
            roots = {p for p, m in model.named_modules() if type(m).__name__ in no_split} if bare else set()
            return lambda name: any(name == n or name.endswith("." + n) for n in dotted) or (
                name.rpartition(".")[2] in bare and name.rpartition(".")[0] in roots
            )
    match = no_placement_matcher(model, names)
    for owner in {n.rsplit(".", 1)[0] for n, _ in params if match(n)}:
        model.get_submodule(owner)._unsloth_host_kept = True


# Layer list -> the model find_decoder_layers found it in: BlockSwap watches that model's output for the step peak.
_LAYER_OWNERS = weakref.WeakKeyDictionary()


def find_decoder_layers(model):
    _mark_host_kept(model)
    layers = _find_decoder_layers(model)
    try:
        _LAYER_OWNERS[layers] = weakref.ref(model)
    except TypeError:
        pass
    return layers


def _find_decoder_layers(model):
    m = model
    for _ in range(6):
        for attr in ("model", "base_model", "transformer", "language_model"):
            inner = getattr(m, attr, None)
            if inner is not None and hasattr(inner, "layers"):
                return inner.layers
            if inner is not None and inner is not m:
                m = inner
                break
        else:
            break
    if hasattr(m, "layers"):
        return m.layers
    # Other layouts (`transformer.h`, `decoder.block`): the heaviest block list; classes may differ (Mllama).
    best, best_bytes = None, 0
    for mod in model.modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) >= 2:
            sizes = [sum(p.nbytes for n, p in c.named_parameters() if "lora_" not in n) for c in mod]
            if min(sizes) > 0 and sum(sizes) > best_bytes:
                best, best_bytes = mod, sum(sizes)
    if best is not None:
        return best
    raise RuntimeError("could not locate decoder layers")


def _host_layer_bytes(make_layer, idx, tensors, compute_dtype, quantize_4bit, skip_modules, prefix):
    """Host bytes build_host_layers will copy for layer `idx`: packed 4-bit Linear weights (prequantized or
    quantized here) take half a byte per element, everything else the compute dtype."""
    with torch.device("meta"):
        layer = make_layer(idx)
    width = torch.empty(0, dtype = compute_dtype).element_size()
    base, total, done = f"{prefix}{idx}.", 0, set()
    for mname, mod in layer.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        key = base + mname + ".weight"
        packed = any(k.startswith(key + ".") for k in tensors) or (
            quantize_4bit and not any(s in mname.split(".") for s in skip_modules))
        n = mod.weight.numel()
        total += (n + 1) // 2 if packed else n * width
        done.add(id(mod.weight))
        if mod.bias is not None:
            total += mod.bias.numel() * width
            done.add(id(mod.bias))
    for p in layer.parameters():
        if id(p) not in done:
            total += p.numel() * (width if p.is_floating_point() else p.element_size())
    return total


# Largest 1-D weight (elements) the load-time spill keeps in host RAM: 1 MiB at float32. By count, not bytes, so
# the same weights qualify before and after a dtype change.
_RAM_1D_MAX_NUMEL = 1 << 18
# Bytes per element the spill reserves for each kept weight: room for an upcast up to float32.
_RAM_1D_RESERVE = 4
# The kept weights' tail starts on the spill file's alignment (block_swap_disk.ALIGN), so it is rewritten in place.
_TAIL_ALIGN = 4096


def _stays_in_ram(p):
    # One element in any rank too: a float16 pass recasts it by value, which a spilled placeholder cannot follow.
    return p.numel() <= 1 or (p.dim() <= 1 and p.numel() <= _RAM_1D_MAX_NUMEL)


def _slot_layout(params, devices, tail = ()):
    """(offsets, {device: bytes}): each device's weights back to back, so a fetch is one copy per device, not one
    per tensor. Indices in `tail` go after the rest, starting on _TAIL_ALIGN."""
    layout, sizes = [None] * len(params), {}
    for last in (False, True):
        started = set()
        for k, (p, d) in enumerate(zip(params, devices)):
            if (k in tail) != last:
                continue
            off = sizes.get(d, 0)
            if last and d not in started:
                off = -(-off // _TAIL_ALIGN) * _TAIL_ALIGN
                started.add(d)
            layout[k] = off
            sizes[d] = off + -(-p.data.nbytes // _ALIGN) * _ALIGN
    return layout, sizes


def _spill_layer_weights(layer, shared_ids, need_bytes, index = None):
    """Spill a frozen layer's swappable weights in _Block's slot layout (a fetch is one read); the rest goes to
    host RAM as usual. Returns the region's bytes. Weights `index` finds in the checkpoint are read from there."""
    # Small 1-D weights (norms, biases) stay in host RAM: a spill saves nothing there, and a later dtype change
    # (a norm upcast to float32) is then an ordinary in-memory cast; BlockSwap writes them into the region.
    own = [p for _, p in _swappable(layer) if id(p) not in shared_ids]
    params = [p for p in own if not _stays_in_ram(p)]
    layout, off = [], 0
    for p in params:
        layout.append(off)
        off += -(-p.data.nbytes // _ALIGN) * _ALIGN
    # The region reserves a tail for the kept weights (as _Block lays them out, at up to float32), so the install
    # writes them in place instead of rewriting the layer.
    tail = [p for p in own if _stays_in_ram(p)]
    if params and tail:
        off = -(-off // _TAIL_ALIGN) * _TAIL_ALIGN + sum(
            -(-p.numel() * max(_RAM_1D_RESERVE, p.element_size()) // _ALIGN) * _ALIGN for p in tail)
    if params:
        _disk().spill_params(params, layout, off, need_bytes = need_bytes(off), index = index)
    spilled = {id(p) for p in params}
    with torch.no_grad():
        for p in layer.parameters():
            if id(p) not in spilled and p.device.type not in ("cpu", "meta"):
                p.data = _copies().to_ram(p.data)
    return off


def _ram_layers_beside_disk(sizes):
    """How many of `sizes` fit host RAM beside the staging ring; None when the disk tier is off."""
    mod = _disk()
    if mod.disk_tier_reason() is not None or not sizes:
        return None
    largest = max(sizes)
    extra = [2 * mod.staging_slot_bytes(largest), largest]
    for m in range(len(sizes), -1, -1):
        try:
            _check_host_fit(list(sizes[:m]) + extra)
            return m
        except ValueError:
            continue
    return None


def build_host_layers(make_layer, first_idx, count, tensors, device, compute_dtype,
                      quantize_4bit = False, skip_modules = (), prefix = "model.layers."):
    """Build layers [first_idx, first_idx + count) with frozen weights in pinned host RAM; quant_state stays on `device`."""
    import bitsandbytes as bnb
    device = torch.device(device)
    if any(".quant_state." in k for k in tensors):
        quantize_4bit = False
    # Refuse before copying anything when the layers cannot fit in host RAM (sized on meta, no tensor read).
    _begin_host_session()
    try:
        with _copies().fast_copies_to_ram():
            return _build_host_layers(make_layer, first_idx, count, tensors, device, compute_dtype, quantize_4bit,
                                      skip_modules, prefix, bnb)
    finally:
        _end_host_session()


def _build_host_layers(make_layer, first_idx, count, tensors, device, compute_dtype, quantize_4bit, skip_modules,
                       prefix, bnb):
    sizes = [_host_layer_bytes(make_layer, idx, tensors, compute_dtype, quantize_4bit, skip_modules, prefix)
             for idx in range(first_idx, first_idx + count)]
    ram = len(sizes)
    try:
        _check_host_fit(sizes)
    except ValueError:
        ram = _ram_layers_beside_disk(sizes)
        if ram is None:
            raise
    out = []
    pending = sum(sizes)
    for idx in range(first_idx, first_idx + count):
        if out:
            # The layers built so far are in available RAM already: other local ranks hold back only the rest.
            pending -= sizes[len(out) - 1]
            _publish_host_pending(pending)
        with torch.device("meta"):
            layer = make_layer(idx)
        base = f"{prefix}{idx}."
        for mname, mod in list(layer.named_modules()):
            if not isinstance(mod, torch.nn.Linear):
                continue
            key = base + mname + ".weight"
            stats = {k[len(key) + 1:]: tensors[k] for k in tensors if k.startswith(key + ".")}
            bias = None
            if mod.bias is not None:
                bias = torch.nn.Parameter(_host_copy(tensors[base + mname + ".bias"]().to(compute_dtype)),
                                          requires_grad = False)
            skipped = any(s in mname.split(".") for s in skip_modules)
            if stats or (quantize_4bit and not skipped):
                if stats:
                    w = bnb.nn.Params4bit.from_prequantized(
                        tensors[key](), {k: v() for k, v in stats.items()}, requires_grad = False, device = device)
                else:
                    w = bnb.nn.Params4bit(tensors[key]().to(compute_dtype), requires_grad = False,
                                          compress_statistics = True, quant_type = "nf4",
                                          quant_storage = torch.uint8).to(device)
                new = bnb.nn.Linear4bit(mod.in_features, mod.out_features, bias = bias is not None,
                                        compute_dtype = compute_dtype, quant_type = w.quant_type,
                                        quant_storage = w.quant_storage, device = "meta")
                w.module = new
                # quant_state keeps the checkpoint dtype; match the compute dtype the resident layers got.
                w.quant_state.dtype = compute_dtype
                new.weight = w
                new.quant_state = w.quant_state
                w.data = _host_copy(w.data)
                torch.cuda.empty_cache()
            else:
                new = torch.nn.Linear(mod.in_features, mod.out_features, bias = bias is not None, device = "meta")
                new.weight = torch.nn.Parameter(_host_copy(tensors[key]().to(compute_dtype)),
                                                requires_grad = False)
            if bias is not None:
                new.bias = bias
            parent_name, _, child = mname.rpartition(".")
            setattr(layer.get_submodule(parent_name) if parent_name else layer, child, new)
        for pname, p in list(layer.named_parameters()):
            if p.device.type != "meta":
                continue
            t = tensors[base + pname]()
            if t.is_floating_point():
                t = t.to(compute_dtype)
            parent_name, _, child = pname.rpartition(".")
            parent = layer.get_submodule(parent_name) if parent_name else layer
            setattr(parent, child, torch.nn.Parameter(_host_copy(t), requires_grad = False))
        for bname, b in layer.named_buffers():
            if b.device.type == "meta":
                raise RuntimeError(f"block_swap: {base}{bname} is a buffer with no checkpoint value")
        if len(out) >= ram:
            left = len(sizes) - len(out)
            _spill_layer_weights(layer, (), lambda first, left = left: first * left)
        out.append(layer)
    return out


# Extra token tables (Gemma 3n / 4 per-layer embeddings) worth host RAM; small position tables stay.
EXTRA_EMBEDDING_MIN_BYTES = 256 << 20


def extra_input_embeddings(model):
    """Large nn.Embeddings besides the input embedding; lm_head only ties to the input one, so never shared."""
    try:
        main = model.get_input_embeddings()
    except Exception:
        main = None
    out = []
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if module is main or not isinstance(module, torch.nn.Embedding) or weight is None:
            continue
        if weight.numel() * weight.element_size() >= EXTRA_EMBEDDING_MIN_BYTES:
            out.append((name, module))
    return out


def _counted_params(module):
    """Params a host move costs: a host-kept table (`_no_placement_params`, tagged by _mark_host_kept) is already
    in host RAM before any layer moves, so it is neither charged again nor credited."""
    kept = set()
    for m in module.modules():
        if getattr(m, "_unsloth_host_kept", False):
            kept.update(id(p) for p in m.parameters())
    return [p for p in module.parameters() if id(p) not in kept]


def _counted_named(module):
    ids = {id(p) for p in _counted_params(module)}
    return [(n, p) for n, p in module.named_parameters() if id(p) in ids]


# Loaded bytes per declared (meta) byte of a quantized weight before any layer of that kind has loaded:
# bitsandbytes declares the unquantized shape in the compute dtype (16-bit) and stores 4 or 8 bits per value.
_QUANT_PRIOR = {"4bit": 0.25, "8bit": 0.5}


def _param_kind(layer, name, p):
    cls = type(p).__name__
    if cls == "Params4bit":
        return "4bit"
    if cls == "Int8Params":
        return "8bit"
    if name.endswith("weight"):
        owner = layer.get_submodule(name.rpartition(".")[0]) if "." in name else layer
        mcls = type(owner).__name__
        if "4bit" in mcls:
            return "4bit"
        if "8bit" in mcls:
            return "8bit"
    return "dense"


class _HostLoad:
    """What `load_layers_to_host` moved: the layer list and the indices living in host RAM."""

    def __init__(self, n, placement, embeddings = False):
        self.n, self.placement, self.want_embeddings = n, placement, embeddings
        self.layers, self.indices, self.prefixes = None, [], {}
        self.done, self.done_bytes = set(), []
        self.moved_storages = set()
        self.ratios = {}   # loaded bytes / declared meta bytes, per moved layer
        self.embedding_prefixes, self.embeddings, self.embedding_bytes = {}, [], []
        # Each selected layer's bytes as declared on meta, to scale a loaded layer's size to the others'.
        self.shape_bytes, self.last_done = {}, None
        self.owned_names = {}
        # Ratios are per kind and layer: an unquantized skip layer loads full size, the rest at 4
        # bits.
        self.decl, self.kind_ratios = {}, {}
        self.cpu_to_come = 0
        self.disk, self.disk_sizes = set(), []
        # The checkpoint's index once a layer goes to disk (False: none), so its weights are read in place.
        self.model_ref, self.ckpt_index = None, None

    def bind(self, model):
        if self.layers is not None:
            return
        self.model_ref = weakref.ref(model)
        layers = find_decoder_layers(model)
        name = next((k for k, m in model.named_modules() if m is layers), None)
        self.layers = layers
        self.indices = swap_indices(len(layers), self.n, self.placement) if isinstance(self.n, int) \
            else sorted({int(i) % len(layers) for i in self.n})
        if name is not None:
            self.prefixes = {f"{name}.{i}.": i for i in self.indices}
        # A param shared by several selected layers moves once: charge it to the first.
        seen = set()
        self.shape_bytes, self.owned_names = {}, {}
        for i in self.indices:
            own = [(n, p) for n, p in _counted_named(layers[i]) if id(p) not in seen]
            seen.update(id(p) for _, p in own)
            self.shape_bytes[i] = sum(p.nbytes for _, p in own)
            # By name: loading replaces the meta Parameter objects, the names stay.
            self.owned_names[i] = {n for n, _ in own}
            self.decl[i] = {n: (_param_kind(layers[i], n, p), p.nbytes) for n, p in own}
        if self.want_embeddings:
            # A table inside a selected layer moves (and is charged) with that layer, not a second time here.
            inside = tuple(self.prefixes)
            self.embedding_prefixes = {f"{n}.": m for n, m in extra_input_embeddings(model)
                                       if not (inside and f"{n}.".startswith(inside))}

    def _layers_to_come(self, size, ref):
        """Bytes of the selected layers not moved yet. A layer already materialized counts its own bytes; one still
        on meta is scaled from its declared size by the smallest storage ratio seen so far (layer `ref` takes
        `size` bytes loaded), since layers can be quantized differently (skip modules) and each later eviction
        re-checks with real sizes."""
        left = [j for j in self.indices if j not in self.done]
        # The layer being moved first: a storage it shares with a later-loaded selected layer is its own (credited
        # by the caller), never also counted in cpu_to_come for the other layer.
        if ref in left:
            left.remove(ref)
            left.insert(0, ref)
        base = self.shape_bytes.get(ref, 0)
        ratios = list(self.ratios.values()) + ([size / base] if base else [])
        ratio = min(ratios) if ratios else None
        ref_kinds = self._kind_sample(ref)

        def projected(j, names = None):
            # Declared bytes scaled per kind: by the smallest ratio seen for that kind, else the kind's prior.
            decl = self.decl.get(j)
            if not decl:
                return None
            total = 0
            for n, (kind, nbytes) in decl.items():
                if names is not None and n not in names:
                    continue
                seen = list(self.kind_ratios.get(kind, {}).values())
                if kind in ref_kinds:
                    seen.append(ref_kinds[kind])
                total += nbytes * (min(seen) if seen else _QUANT_PRIOR.get(kind, 1.0))
            return int(total)
        out = []
        # Per storage, as evict() moves them: a weight shared by several selected layers (or already moved) once.
        seen = set(self.moved_storages)
        # Bytes of those layers (other than `ref`, which the caller credits itself) already in host RAM: a
        # Transformers 4 shard the device map put on CPU. Evicting them copies nothing.
        self.cpu_to_come = 0
        for j in left:
            named = _counted_named(self.layers[j])
            loaded = [p for _, p in named if p.device.type != "meta"]
            owned = self.owned_names.get(j)
            still_meta = [p for n, p in named if p.device.type == "meta" and (owned is None or n in owned)]
            ptrs = [p.untyped_storage().data_ptr() for p in loaded]
            fresh = [p for p, ptr in zip(loaded, ptrs) if ptr not in seen]
            seen.update(ptrs)
            if j != ref:
                self.cpu_to_come += sum(p.nbytes for p in fresh if p.device.type == "cpu")
            if loaded and not still_meta:
                out.append(sum(p.nbytes for p in fresh))
            elif loaded:
                # Partly loaded (a shard boundary inside the layer): what landed, plus the rest scaled from meta.
                rest = projected(j, {n for n, p in named if p.device.type == "meta" and (owned is None or n in owned)})
                if rest is None:
                    rest = int(sum(p.nbytes for p in still_meta) * (ratio or 1.0))
                out.append(sum(p.nbytes for p in fresh) + rest)
            elif (est := projected(j)) is not None:
                out.append(est)
            elif ratio is None:
                out.append(size)
            else:
                out.append(int(self.shape_bytes.get(j, base) * ratio))
        return out

    def _kind_sample(self, j):
        """{kind: loaded / declared bytes} over layer j's params of that kind that have landed."""
        decl = self.decl.get(j)
        if not decl or self.layers is None:
            return {}
        loaded, declared = {}, {}
        for n, p in _counted_named(self.layers[j]):
            if n not in decl or p.device.type == "meta":
                continue
            kind, nbytes = decl[n]
            loaded[kind] = loaded.get(kind, 0) + p.nbytes
            declared[kind] = declared.get(kind, 0) + nbytes
        return {k: loaded[k] / declared[k] for k in loaded if declared[k]}

    def _pending_embedding_bytes(self, skip = None):
        # Streamed tables still to come; a meta weight already knows its size.
        return [m.weight.nbytes for m in self.embedding_prefixes.values()
                if m not in self.embeddings and m is not skip and getattr(m, "weight", None) is not None]

    def _pending_embedding_cpu_bytes(self, skip = None):
        # Streamed tables still to come that already sit in host RAM (host-kept, or a CPU shard): moving them copies nothing.
        return sum(m.weight.nbytes for m in self.embedding_prefixes.values()
                   if m not in self.embeddings and m is not skip and getattr(m, "weight", None) is not None
                   and m.weight.device.type == "cpu")

    def evict_embedding(self, module):
        weight = getattr(module, "weight", None)
        if module in self.embeddings or weight is None or weight.device.type == "meta":
            return
        size = self.done_bytes[-1] if self.done_bytes else 0
        to_come = self._layers_to_come(size, self.last_done)
        copied = 0 if weight.device.type == "cpu" else weight.nbytes
        own = _check_host_fit(self.done_bytes + self.embedding_bytes + [weight.nbytes]
                              + self._pending_embedding_bytes(skip = module) + to_come,
                              sum(self.done_bytes) + sum(self.embedding_bytes) + (weight.nbytes - copied)
                              + self.cpu_to_come + self._pending_embedding_cpu_bytes(skip = module))
        with torch.no_grad():
            weight.requires_grad_(False)
            if weight.device.type != "cpu":
                weight.data = _copies().to_ram(weight.data)
        self.embeddings.append(module)
        self.embedding_bytes.append(weight.nbytes)
        if own is not None:
            # Now in host RAM, so out of what other local ranks must hold back for this one.
            _publish_host_pending(max(0, own - copied))

    def evict(self, i, force = False):
        if i in self.done:
            return
        layer = self.layers[i]
        params = list(layer.parameters())
        if not force and any(p.device.type == "meta" for p in params):
            return
        # Counted once per storage across layers: a param another selected layer already moved costs nothing more.
        counted = {id(p) for p in _counted_params(layer)
                   if p.device.type == "meta" or p.untyped_storage().data_ptr() not in self.moved_storages}
        # Layers still to come are scaled from this one by their meta sizes; the first check runs before any moved.
        size = sum(p.nbytes for p in params if p.device.type != "meta" and id(p) in counted)
        # The storage ratio compares like with like: the params bind() charged to this layer, loaded vs declared.
        # A shared weight this layer happens to load first is not in its declared bytes.
        owned = self.owned_names.get(i)
        owned_size = size if owned is None else sum(
            p.nbytes for n, p in _counted_named(layer) if n in owned and p.device.type != "meta")
        to_come = self._layers_to_come(owned_size, i)
        copied = sum(p.nbytes for p in params if p.device.type not in ("cpu", "meta") and id(p) in counted)
        on_host = sum(self.done_bytes) + sum(self.embedding_bytes) + \
            sum(p.nbytes for p in params if p.device.type == "cpu" and id(p) in counted)
        try:
            if self.disk:
                raise ValueError("spilling")
            own = _check_host_fit(self.done_bytes + self.embedding_bytes + self._pending_embedding_bytes() + to_come,
                                  on_host + self.cpu_to_come + self._pending_embedding_cpu_bytes())
        except ValueError:
            own = self._ram_or_disk(i, layer, params, size, on_host)
            if own is False:
                raise
            if own == "disk":
                return
        with torch.no_grad():
            for p in params:
                if p.is_floating_point():
                    p.requires_grad_(False)
                if p.device.type not in ("cpu", "meta"):
                    p.data = _copies().to_ram(p.data)
        self.moved_storages.update(p.untyped_storage().data_ptr() for p in params
                                   if p.device.type != "meta" and id(p) in counted)
        self.done.add(i)
        self.done_bytes.append(size)
        if self.shape_bytes.get(i):
            self.ratios[i] = owned_size / self.shape_bytes[i]
        for kind, r in self._kind_sample(i).items():
            self.kind_ratios.setdefault(kind, {})[i] = r
        self.last_done = i
        if own is not None:
            # Now in host RAM, so out of what other local ranks must hold back for this one.
            _publish_host_pending(max(0, own - copied))

    def _ram_or_disk(self, i, layer, params, size, on_host):
        """Host RAM if layer i fits beside those there and the staging ring, else disk ("disk"); False = tier off."""
        mod = _disk()
        if mod.disk_tier_reason() is not None or any(p.device.type == "meta" and not _has_disk_ref(p) for p in params):
            return False
        largest = max([size] + self.disk_sizes)
        staging = 2 * mod.staging_slot_bytes(largest)
        try:
            # Streamed tables cannot go to disk: they keep their room.
            return _check_host_fit(self.done_bytes + self.embedding_bytes + self._pending_embedding_bytes()
                                   + [size, staging, largest], on_host + self._pending_embedding_cpu_bytes())
        except ValueError:
            pass
        self._spill_layer(i, layer)
        return "disk"

    def _spill_layer(self, i, layer):
        """Spill layer i's frozen weights; they become placeholders."""
        mod = _disk()
        with torch.no_grad():
            for p in layer.parameters():
                if p.is_floating_point():
                    p.requires_grad_(False)
        others = {id(p) for j, other in enumerate(self.layers) if j != i for p in other.parameters()}
        left = len([j for j in self.indices if j not in self.done])
        if self.ckpt_index is None:
            index_of = getattr(mod, "checkpoint_index", None)
            model = self.model_ref() if self.model_ref is not None else None
            self.ckpt_index = (index_of(model) if index_of is not None else None) or False
        off = _spill_layer_weights(layer, others, lambda first: first * max(1, left),
                                   index = self.ckpt_index or None)
        self.done.add(i)
        self.done_bytes.append(0)
        self.disk.add(i)
        self.disk_sizes.append(off)
        self.last_done = i
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_param(self, model, target_name):
        self.bind(model)
        for prefix, i in self.prefixes.items():
            if target_name.startswith(prefix):
                self.evict(i)
                return
        for prefix, module in self.embedding_prefixes.items():
            if target_name.startswith(prefix):
                self.evict_embedding(module)
                return


# load_layers_to_host loads in progress: host RAM budgets taken during a load (frozen tables) count what is to come.
_ACTIVE_HOST_LOADS = weakref.WeakSet()


def host_bytes_to_come():
    """Declared bytes of the layers active load_layers_to_host loads still have to move to host RAM; None while one
    has not seen its model yet (its size is unknown)."""
    total = 0
    for state in list(_ACTIVE_HOST_LOADS):
        if not state.n:
            continue
        if state.layers is None:
            return None
        total += sum(state.shape_bytes.get(i, 0) for i in state.indices if i not in state.done)
    return total


def _host_tables_core():
    try:
        core = importlib.import_module("transformers.core_model_loading")
        mu = importlib.import_module("transformers.modeling_utils")
    except ImportError:
        return None
    needed = (getattr(core, "get_device", None), getattr(core, "set_param_for_module", None),
              getattr(mu, "convert_and_load_state_dict_in_model", None))
    return core if all(callable(f) for f in needed) else None


def tables_load_straight_to_host():
    return _host_tables_core() is not None


def _read_tables_on_host(state):
    core = _host_tables_core()
    if core is None:
        return []
    mu = importlib.import_module("transformers.modeling_utils")
    load, get_device = mu.convert_and_load_state_dict_in_model, core.get_device

    @functools.wraps(load)
    def convert_and_load_state_dict_in_model(*args, **kwargs):
        model = kwargs.get("model", args[0] if args else None)
        if model is not None:
            # The first tensor is placed before the first set_param_for_module: learn the table names here.
            state.bind(model)
        return load(*args, **kwargs)

    @functools.wraps(get_device)
    def table_device(*args, **kwargs):
        name = kwargs.get("param_name", args[1] if len(args) > 1 else None)
        if isinstance(name, str) and any(name.startswith(prefix) for prefix in state.embedding_prefixes):
            return "cpu"
        return get_device(*args, **kwargs)

    mu.convert_and_load_state_dict_in_model = convert_and_load_state_dict_in_model
    core.get_device = table_device
    return [(mu, "convert_and_load_state_dict_in_model", load), (core, "get_device", get_device)]


@contextmanager
def load_layers_to_host(n, placement = "spread", embeddings = False):
    """Wrap `from_pretrained`: `_load_layers_to_host`, with the shared copy buffer for as long as the load runs."""
    with _copies().fast_copies_to_ram(), _load_layers_to_host(n, placement, embeddings) as state:
        yield state


@contextmanager
def _load_layers_to_host(n, placement, embeddings):
    """Wrap `from_pretrained`: each chosen layer moves to host RAM once its last (quantized) weight lands.

    Install `BlockSwap` on the yielded `.layers` / `.indices` afterwards; `embeddings` also streams
    `extra_input_embeddings` (`.embeddings`, the caller hooks their lookups)."""
    state = _HostLoad(n, placement, embeddings)
    _ACTIVE_HOST_LOADS.add(state)
    _begin_host_session()
    patched = []
    try:
        core = importlib.import_module("transformers.core_model_loading")
        original = getattr(core, "set_param_for_module", None)
    except ImportError:
        core, original = None, None
    if original is not None:
        # transformers 5: the one sink every loaded parameter goes through.
        @functools.wraps(original)
        def set_param_for_module(*args, **kwargs):
            model = kwargs.get("model", args[0] if args else None)
            name = kwargs.get("target_name", args[1] if len(args) > 1 else None)
            if model is not None:
                # Before the first weight lands, so bind() reads every layer's size on meta.
                state.bind(model)
            out = original(*args, **kwargs)
            if model is not None and isinstance(name, str):
                state.on_param(model, name)
            return out
        core.set_param_for_module = set_param_for_module
        patched.append((core, "set_param_for_module", original))
        if embeddings:
            patched += _read_tables_on_host(state)
    else:
        # transformers 4: weights load shard by shard; sweep after each shard.
        mu = importlib.import_module("transformers.modeling_utils")
        original = mu._load_state_dict_into_meta_model

        @functools.wraps(original)
        def _load_state_dict_into_meta_model(model, *args, **kwargs):
            state.bind(model)
            out = original(model, *args, **kwargs)
            for i in state.indices:
                state.evict(i)
            # The plan counted streamed tables off the card during the load, so they leave per shard too.
            for module in state.embedding_prefixes.values():
                state.evict_embedding(module)
            return out
        mu._load_state_dict_into_meta_model = _load_state_dict_into_meta_model
        patched.append((mu, "_load_state_dict_into_meta_model", original))
    # The allocator warmup reserves the whole model's bytes on the card before loading: skip it.
    mu = importlib.import_module("transformers.modeling_utils")
    warmup = getattr(mu, "caching_allocator_warmup", None)
    if warmup is not None:
        mu.caching_allocator_warmup = lambda *args, **kwargs: None
        patched.append((mu, "caching_allocator_warmup", warmup))
    # Transformers 4 dispatches after the load; a one-device map is model.to(card), which would pull held layers back.
    dispatch = getattr(mu, "dispatch_model", None)
    if dispatch is not None:
        @functools.wraps(dispatch)
        def dispatch_model(model, *args, **kwargs):
            device_map = kwargs.get("device_map", args[0] if args else None)
            places = set(device_map.values()) if isinstance(device_map, dict) else set()
            if state.layers is None or len(places) != 1 or places & {"cpu", "disk"}:
                return dispatch(model, *args, **kwargs)
            held = [state.layers[i] for i in state.done] + list(state.embeddings)
            try:
                for module in held:
                    module._apply = (lambda m: lambda *a, **k: m)(module)
                return dispatch(model, *args, **kwargs)
            finally:
                for module in held:
                    module.__dict__.pop("_apply", None)
        mu.dispatch_model = dispatch_model
        patched.append((mu, "dispatch_model", dispatch))
    # The async loader materializes every tensor on the card up front; load one at a time.
    old_env = os.environ.get("HF_DEACTIVATE_ASYNC_LOAD")
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    try:
        yield state
    finally:
        _ACTIVE_HOST_LOADS.discard(state)
        _end_host_session()
        for module, attr, fn in patched:
            setattr(module, attr, fn)
        if old_env is None:
            os.environ.pop("HF_DEACTIVATE_ASYNC_LOAD", None)
        else:
            os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = old_env
    # Layers with weights the checkpoint lacked finished only once missing keys were initialized.
    if state.layers is not None:
        for i in state.indices:
            state.evict(i, force = True)
        for module in state.embedding_prefixes.values():
            state.evict_embedding(module)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
