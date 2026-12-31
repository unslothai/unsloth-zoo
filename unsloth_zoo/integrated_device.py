# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Must not import torch at import: the allocator reads its configuration during torch initialization."""

import ctypes
import os
import platform
import sys

__all__ = [
    "BOARD_IDENTITY_FILES",
    "read_board_identity",
    "is_tegra_board",
    "expandable_segments_unsupported",
    "cuda_vmm_refused",
    "drop_refused_expandable_segments",
    "cuda_props_are_integrated",
    "cuda_total_memory",
    "device_is_integrated_part",
    "device_memory_pool",
    "device_shares_host_memory",
    "unified_memory_device_indices",
]

_ENV_TRUE  = ("1", "true", "yes", "on")
_ENV_FALSE = ("0", "false", "no", "off")

# 1 allows expandable segments on an excluded board, 0 disables them everywhere.
FORCE_ENV = "UNSLOTH_FORCE_EXPANDABLE_SEGMENTS"

# The DMI pair is for ACPI-booted ARM boards, which have no /proc/device-tree.
BOARD_IDENTITY_FILES = (
    "/etc/nv_tegra_release",
    "/proc/device-tree/model",
    "/proc/device-tree/compatible",
    "/sys/firmware/devicetree/base/model",
    "/sys/firmware/devicetree/base/compatible",
    "/sys/class/dmi/id/product_name",
    "/sys/class/dmi/id/board_name",
)

# Bare "tegra" also matches the file name nv_tegra_release, so its existence is a signal.
_TEGRA_MARKERS = ("nvidia,tegra", "tegra", "jetson")

# Checked before the Tegra markers: GB10 is Tegra lineage but works.
_VMM_CAPABLE_MARKERS = ("dgx spark", "dgx-spark", "dgx_spark", "gb10")

_ARM_MACHINES = ("aarch64", "arm64", "armv8b", "armv8l", "armv7l")


def _env_tristate(name):
    value = os.environ.get(name, "").strip().lower()
    if value in _ENV_TRUE:  return True
    if value in _ENV_FALSE: return False
    return None


def read_board_identity(paths = None):
    """The file name is part of the text: it is the only reliable signal of /etc/nv_tegra_release."""
    if paths is None: paths = BOARD_IDENTITY_FILES
    chunks = []
    for path in paths:
        try:
            with open(path, "rb") as file:
                raw = file.read(4096)
        except OSError:
            continue
        text = raw.replace(b"\x00", b" ").decode("utf-8", errors = "ignore")
        chunks.append(f"{os.path.basename(path)}={' '.join(text.lower().split())}")
    return " ".join(chunks)


def is_tegra_board(identity = None):
    if platform.machine().strip().lower() not in _ARM_MACHINES:
        return False
    if identity is None:
        identity = read_board_identity()
    if not identity:
        return False
    if any(marker in identity for marker in _VMM_CAPABLE_MARKERS):
        return False
    return any(marker in identity for marker in _TEGRA_MARKERS)


def _cuda_context_exists():
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_initialized())
    except Exception:
        return False


def _any_device_integrated():
    # get_device_properties creates a CUDA context, so never call this at import.
    try:
        import torch
        return any(
            bool(getattr(torch.cuda.get_device_properties(i), "is_integrated", 0))
            for i in range(torch.cuda.device_count())
        )
    except Exception:
        return False


# APUs share RAM; use gcnArchName: hipDeviceProp_t::integrated is unreliable before ROCm 6.2
_HIP_APU_ARCHS = frozenset((
    "gfx902", "gfx909", "gfx90c", "gfx1033", "gfx1035", "gfx1036", "gfx1037",
    "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153",
))
# For wheels that do not publish the integrated field.
_NVIDIA_UNIFIED_NAME_MARKERS = ("gb10", "dgx spark", "thor", "orin", "xavier", "tegra", "jetson")

# 1 keeps checkpointed activations on the device everywhere, 0 offloads them even on unified memory.
KEEP_ON_DEVICE_ENV = "UNSLOTH_GC_KEEP_ON_DEVICE"


def _hip_version_at_least(major, minor):
    try:
        import torch
        parts = str(torch.version.hip or "").split(".")
        return (int(parts[0]), int(parts[1])) >= (major, minor)
    except Exception:
        return False


def device_is_integrated_part(index):
    try:
        import torch
        props = torch.cuda.get_device_properties(index)
    except Exception:
        return False
    hip = _is_hip_build()
    if hip:
        arch = str(getattr(props, "gcnArchName", "") or "").split(":")[0].strip().lower()
        if arch in _HIP_APU_ARCHS:
            return True
        if not _hip_version_at_least(6, 2):
            return False
    for field in ("is_integrated", "integrated"):
        value = getattr(props, field, None)
        if value is not None and bool(value):
            return True
    if hip:
        return False
    # When the CUDA wheel publishes the flag, 0 means discrete and a name never overrides it.
    if any(getattr(props, field, None) is not None for field in ("is_integrated", "integrated")):
        return False
    name = str(getattr(props, "name", "") or "").lower()
    return any(marker in name for marker in _NVIDIA_UNIFIED_NAME_MARKERS)


# An AMD APU allocates from GTT host RAM past its BIOS carve-out, so a small carve-out counts as shared.
CARVEOUT_MAX_SHARE = 0.25


def _amdgpu_sysfs_vram_total(props, root = "/sys/class/drm"):
    import glob as _glob
    bus = getattr(props, "pci_bus_id", None)
    found = []
    for device in sorted(_glob.glob(os.path.join(root, "card*", "device"))):
        try:
            with open(os.path.join(device, "mem_info_vram_total"), "rb") as file:
                vram = int(file.read(64).strip())
        except (OSError, ValueError):
            continue
        address = os.path.basename(os.path.realpath(device)).lower() # 0000:c3:00.0
        try:
            card_bus = int(address.split(":")[1], 16)
        except (IndexError, ValueError):
            card_bus = None
        found.append((card_bus, vram))
    if bus is not None:
        for card_bus, vram in found:
            if card_bus == bus:
                return vram
    return found[0][1] if len(found) == 1 else None


def _windows_memory_status():
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        return status if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
    except Exception:
        return None


def _windows_hidden_memory():
    """Installed RAM minus what Windows can use: the carve-out plus firmware reservations."""
    try:
        import ctypes
        installed_kib = ctypes.c_ulonglong(0)
        if not ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(installed_kib)):
            return None
        status = _windows_memory_status()
        if status is None:
            return None
        return max(int(installed_kib.value) * 1024 - int(status.ullTotalPhys), 0)
    except Exception:
        return None


def device_memory_pool(index):
    """Offloading frees nothing for "shared"; "unknown" (unreadable carve-out) is treated like "carveout"."""
    info = {"pool": "discrete", "total_memory": None, "carveout": None, "carveout_source": None}
    if not device_is_integrated_part(index):
        return info
    try:
        import torch
        props = torch.cuda.get_device_properties(index)
        total = int(getattr(props, "total_memory", 0) or 0)
    except Exception:
        info["pool"] = "unknown"
        return info
    info["total_memory"] = total
    if not _is_hip_build():
        info["pool"] = "shared"
        return info
    carveout, source = None, None
    if sys.platform.startswith("linux"):
        carveout, source = _amdgpu_sysfs_vram_total(props), "sysfs mem_info_vram_total"
    elif sys.platform == "win32":
        carveout, source = _windows_hidden_memory(), "installed minus usable RAM"
    info["carveout"], info["carveout_source"] = carveout, source
    if carveout is None or total <= 0:
        info["pool"] = "unknown"
    elif carveout <= CARVEOUT_MAX_SHARE * total:
        info["pool"] = "shared"
    else:
        info["pool"] = "carveout"
    return info


def device_shares_host_memory(index):
    try:
        return device_memory_pool(index)["pool"] == "shared"
    except Exception:
        return False


def unified_memory_device_indices():
    forced = _env_tristate(KEEP_ON_DEVICE_ENV)
    if forced is False:
        return frozenset()
    try:
        import torch
        count = torch.cuda.device_count()
    except Exception:
        return frozenset()
    if forced is True:
        return frozenset(range(count))
    return frozenset(i for i in range(count) if device_shares_host_memory(i))


def _tegra_device_visible_for_free():
    """For containers that hide the board files; never initializes CUDA."""
    if not _cuda_context_exists():
        return False
    if not _any_device_integrated():
        return False
    try:
        import torch
        names = " ".join(
            str(torch.cuda.get_device_name(i)).lower()
            for i in range(torch.cuda.device_count())
        )
    except Exception:
        return False
    if any(marker in names for marker in _VMM_CAPABLE_MARKERS):
        return False
    return any(marker in names for marker in ("tegra", "jetson", "orin", "xavier"))


def _is_hip_build():
    try:
        import torch
        return bool(getattr(torch.version, "hip", None))
    except Exception:
        return False


def cuda_props_are_integrated(props):
    """HIP is excluded by name: before ROCm 6.2 its integrated flag was unassigned, so False means unknown."""
    if _is_hip_build():
        return False
    for field in ("is_integrated", "integrated"):
        value = getattr(props, field, None)
        if value is not None:
            return bool(value)
    return False


def _driver_total_memory(index):
    """mem_get_info pins a primary context for the process: call only after CUDA is initialized."""
    try:
        import torch
        total = torch.cuda.mem_get_info(index)[1]
    except Exception:
        return None
    try:
        total = int(total)
    except (TypeError, ValueError):
        return None
    return total if total > 0 else None


def cuda_total_memory(index = 0, props = None):
    """On unified memory props.total_memory may be only the carve-out, so a larger driver total wins."""
    try:
        import torch
        props = torch.cuda.get_device_properties(index) if props is None else props
        total = int(getattr(props, "total_memory", 0) or 0)
    except Exception:
        return 0
    if total <= 0 or not cuda_props_are_integrated(props):
        return total
    driver_total = _driver_total_memory(index)
    if driver_total is None:
        return total
    return max(total, driver_total)


def expandable_segments_unsupported():
    """Must not import torch or create a CUDA context: runs in the import-time allocator block."""
    forced = _env_tristate(FORCE_ENV)
    if forced is not None:
        return not forced
    if is_tegra_board():
        return True
    return _tegra_device_visible_for_free()


class _VMMProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int), ("handle_types", ctypes.c_int),
        ("location_type", ctypes.c_int), ("location_id", ctypes.c_int),
        ("win32_metadata", ctypes.c_void_p), ("flags", ctypes.c_ubyte * 8),
    ]


class _VMMAccess(ctypes.Structure):
    _fields_ = [("location_type", ctypes.c_int), ("location_id", ctypes.c_int), ("flags", ctypes.c_int)]


_CUDA_NOT_INITIALIZED = 3
_CUDA_NOT_SUPPORTED = 801
_VMM_SUPPORTED_ATTRIBUTE = 102
_VMM_PAGE = 2 << 20  # torch's small-pool page size
_POSIX_FD_HANDLE = 1  # torch 2.5+ asks for exportable memory, which a driver can refuse on its own


def _vmm_refused_on(lib, index):
    device, flag = ctypes.c_int(), ctypes.c_int(1)
    if lib.cuDeviceGet(ctypes.byref(device), ctypes.c_int(index)) != 0:
        return False
    if lib.cuDeviceGetAttribute(ctypes.byref(flag), ctypes.c_int(_VMM_SUPPORTED_ATTRIBUTE), device) == 0 and not flag.value:
        return True
    size, zero = ctypes.c_size_t(_VMM_PAGE), ctypes.c_ulonglong(0)
    address, handle = ctypes.c_ulonglong(), ctypes.c_ulonglong()
    code = lib.cuMemAddressReserve(ctypes.byref(address), size, ctypes.c_size_t(0), zero, zero)
    if code != 0:
        return code == _CUDA_NOT_SUPPORTED
    try:
        prop = _VMMProp(type = 1, handle_types = _POSIX_FD_HANDLE, location_type = 1, location_id = index)
        code = lib.cuMemCreate(ctypes.byref(handle), size, ctypes.byref(prop), zero)
        if code != 0:
            return code == _CUDA_NOT_SUPPORTED
        try:
            code = lib.cuMemMap(address, size, ctypes.c_size_t(0), handle, zero)
            if code != 0:
                return code == _CUDA_NOT_SUPPORTED
            access = _VMMAccess(location_type = 1, location_id = index, flags = 3)
            code = lib.cuMemSetAccess(address, size, ctypes.byref(access), ctypes.c_size_t(1))
            lib.cuMemUnmap(address, size)
            return code == _CUDA_NOT_SUPPORTED
        finally:
            lib.cuMemRelease(handle)
    finally:
        lib.cuMemAddressFree(address, size)


def cuda_vmm_refused():
    """Whether the driver refuses the VMM calls behind expandable segments (vGPU, issue 1446); None if not started."""
    if _env_tristate(FORCE_ENV) is not None:
        return False
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int()
        code = lib.cuDeviceGetCount(ctypes.byref(count))
        if code != 0:
            return None if code == _CUDA_NOT_INITIALIZED else False
        return any(_vmm_refused_on(lib, i) for i in range(count.value))
    except Exception:
        return False


def drop_refused_expandable_segments(key, roundup = True, wait = True):
    """Never calls cuInit, which would break a later fork: an unstarted driver is asked once torch starts it."""
    value = os.environ.get(key, "")
    if "expandable_segments:True" not in value:
        return
    refused = cuda_vmm_refused()
    try:
        import torch
        if refused is None and wait:
            torch.cuda._lazy_call(lambda: drop_refused_expandable_segments(key, roundup, wait = False))
        if not refused:
            return
        value = ",".join(x for x in value.split(",") if x.strip() and not x.strip().startswith("expandable_segments:"))
        if not value and roundup:
            value = "roundup_power2_divisions:[32:256,64:128,256:64,>:32]"
        if value:
            os.environ[key] = value
        else:
            del os.environ[key]
        # torch may have read the variable already.
        setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None) or getattr(
            torch._C, "_cuda_cudaCachingAllocator_set_allocator_settings", None
        )
        if setter is not None:
            setter(",".join(x for x in (value, "expandable_segments:False") if x))
    except Exception:
        pass
