# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "convert_to_gguf",
    "quantize_gguf",
    "resolve_imatrix_file",
    "quant_requires_imatrix",
    "IMATRIX_REQUIRED_QUANTS",
    "use_local_gguf",
    "assert_correct_gguf",
    "gguf_metadata_problems",
    "gguf_metadata_warnings",
    "gguf_tensor_problems",
    "install_llama_cpp",
    "check_llama_cpp",
    "_download_convert_hf_to_gguf",
    "UNSLOTH_HOME",
    "LLAMA_CPP_DEFAULT_DIR",
    "IS_WINDOWS",
]

import collections
import errno
import binascii
import hashlib
import marshal
import threading
import subprocess
import sys
import os
import time
import functools
import itertools
import re
import ast
import requests
import json
from tqdm.auto import tqdm as ProgressBar
from functools import lru_cache
import contextlib
import importlib.util
import tempfile
import logging
import shlex
import shutil
import site
import sysconfig
import stat as stat_module
import tarfile
import zipfile
import platform
try:
    import torch
except ImportError:
    torch = None
from pathlib import Path
import psutil
try:
    from .device_type import device_is_bf16_supported
except (ImportError, NotImplementedError):
    # ImportError: torch is absent. NotImplementedError: get_device_type() does not recognise the platform.
    import platform as _platform
    _IS_APPLE_SILICON = (
        _platform.system() == "Darwin" and _platform.machine() == "arm64"
    )
    def device_is_bf16_supported():
        return _IS_APPLE_SILICON

logger = logging.getLogger(__name__)
if not logger.hasHandlers():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s: %(message)s')

LLAMA_CPP_CONVERT_FILE = \
    "https://github.com/unslothai/llama.cpp/raw/refs/heads/master/convert_hf_to_gguf.py"

_TEMP_NAME_ATTEMPTS = 16
LLAMA_CPP_CONVERTER_FILENAMES = ("convert_hf_to_gguf.py", "convert-hf-to-gguf.py")

COMMANDS_NOT_FOUND = (
    "command not found",
    "not found",
    "No such file or directory",
)
# These must not match cmake's OpenMP or pthreads not found lines on a successful configure.
SHELL_COMMAND_NOT_FOUND = (
    "command not found",
    ": not found",
    "No such file or directory",
)

# Each manager's own "no such package" phrase: a bare "not found" also matches normal install output.
PACKAGE_NOT_FOUND = (
    "Unable to locate package",   # apt-get
    "No match for argument",      # dnf / yum
    "error: target not found",    # pacman
    "unable to select packages",  # apk
    "No provider of",             # zypper (capability)
    "' not found.",               # zypper: Package 'x' not found.
    "there are no ebuilds",       # emerge
)

NEEDS_ROOT = (
    "Permission denied",
    "not open lock file",
    "are you root?",
    "fatal",
    "Root privileges are required",                       # zypper
    "you cannot perform this operation unless you are root",  # pacman
    "a password is required",                             # sudo -n with no cached credentials
    "a terminal is required",                             # sudo with no terminal to prompt on
)

PACKAGE_MANAGER_NAMES = {
    "rpm": "yum/dnf",
    "arch": "pacman",
    "alpine": "apk",
    "suse": "zypper",
    "gentoo": "emerge",
}

# Missing entries keep the Debian name.
DISTRO_PACKAGES = {
    "rpm":    {"build-essential": "gcc gcc-c++ make"},
    "arch":   {"build-essential": "base-devel"},
    "alpine": {"build-essential": "build-base"},
    "suse":   {"build-essential": "gcc gcc-c++ make"},
    "gentoo": {"build-essential": "sys-devel/gcc sys-devel/make", "cmake": "dev-build/cmake",
               "curl": "net-misc/curl", "git": "dev-vcs/git"},
}

PIP_MODULE_NOT_FOUND = (
    "no module named pip",
    "no module named 'pip'",
    "no module named pip.__main__",
    "modulenotfounderror: no module named 'pip'",
)

LLAMA_CPP_TARGETS = [
    "llama-quantize",
    "llama-cli",
    "llama-mtmd-cli",
    "llama-gguf-split",
    "llama-server",
]

_RUNNING_PIP = f'"{sys.executable}" -m pip'

PIP_OPTIONS = [
    _RUNNING_PIP,  # Always prefer the running interpreter's pip
    "uv pip",
    "pip",
    "pip3",
    "python3 -m pip",
    "py -m pip",
    "poetry",
]

BAD_OUTCOMES = {
    "undefined reference"        : "Please report this ASAP!",
    "Unknown argument"           : "Please report this ASAP!",
    "[FAIL]"                     : "Please report this ASAP!",
    "--break-system-packages"    : "You need to redo the command manually with elevated permissions.",
    "establish a new connection" : "You do not have internet connection!",
    "fatal: unable to access"    : "You do not have internet connection!",
    "failure resolving"          : "You do not have internet connection!",
    "fatal "                     : "",
    "Err:"                       : "",
    "Failed "                    : "",
}

# Detection lives in disk_utils so unsloth and unsloth_zoo cannot drift apart.
try:
    from .disk_utils import (
        is_colab_environment as _is_colab_environment,
        is_kaggle_environment as _is_kaggle_environment,
    )
except ImportError:
    # Tests load this file standalone to skip unsloth_zoo's import-time device detection.
    import importlib.util as _importlib_util
    _disk_utils_spec = _importlib_util.spec_from_file_location(
        "_unsloth_zoo_disk_utils",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "disk_utils.py"),
    )
    _disk_utils = _importlib_util.module_from_spec(_disk_utils_spec)
    _disk_utils_spec.loader.exec_module(_disk_utils)
    _is_colab_environment = _disk_utils.is_colab_environment
    _is_kaggle_environment = _disk_utils.is_kaggle_environment

# Vendored inside the package because pyproject excludes scripts/ from the wheel.
try:
    from .converter_scan import (
        RE_ARGPARSE_DEFAULT,
        ConverterScanError,
        scan_is_disabled,
        scan_is_strict,
        warn_on_suspicious_converter,
    )
except ImportError:
    # Standalone file load with no package context.
    import importlib.util as _importlib_util
    _converter_scan_spec = _importlib_util.spec_from_file_location(
        "_unsloth_zoo_converter_scan",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "converter_scan.py"),
    )
    _converter_scan = _importlib_util.module_from_spec(_converter_scan_spec)
    _converter_scan_spec.loader.exec_module(_converter_scan)
    RE_ARGPARSE_DEFAULT = _converter_scan.RE_ARGPARSE_DEFAULT
    ConverterScanError = _converter_scan.ConverterScanError
    scan_is_disabled = _converter_scan.scan_is_disabled
    scan_is_strict = _converter_scan.scan_is_strict
    warn_on_suspicious_converter = _converter_scan.warn_on_suspicious_converter

try:
    from .pickle_guard import require_safe_torch_load
except ImportError:
    import importlib.util as _importlib_util
    _pickle_guard_spec = _importlib_util.spec_from_file_location(
        "_unsloth_zoo_pickle_guard",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "pickle_guard.py"),
    )
    _pickle_guard = _importlib_util.module_from_spec(_pickle_guard_spec)
    _pickle_guard_spec.loader.exec_module(_pickle_guard)
    require_safe_torch_load = _pickle_guard.require_safe_torch_load

IS_COLAB_ENVIRONMENT  = _is_colab_environment()
IS_KAGGLE_ENVIRONMENT = _is_kaggle_environment()
IS_WINDOWS = sys.platform == "win32"


def _children():
    try:
        return psutil.Process().children(recursive = True)
    except psutil.Error:
        return []


def _full_speed_for_children(stop, before):
    """llama-quantize is a grandchild (cmd.exe starts it); power throttling is per process."""
    try:
        # find_spec, not import: importing would run a user's own studio.py.
        folder = importlib.util.find_spec("studio").submodule_search_locations[0]
        if not os.path.isfile(os.path.join(folder, "backend", "utils", "windows_power.py")):
            return
        from studio.backend.utils.windows_power import full_speed_without_window
    except Exception:
        return
    seen = set(before)
    for wait in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2):
        if stop.wait(wait):
            return
        for child in _children():
            if child not in seen:
                seen.add(child)
                full_speed_without_window(child.pid)


def _run_at_full_speed(command, **kwargs):
    if not IS_WINDOWS:
        return subprocess.run(command, **kwargs)
    stop = threading.Event()
    # The programs of now, not a start time: Linux rounds those by up to a second.
    args = (stop, _children())
    threading.Thread(target = _full_speed_for_children, args = args, daemon = True).start()
    try:
        return subprocess.run(command, **kwargs)
    finally:
        stop.set()

# Not moved on Kaggle: home sits on the same large overlay as /tmp, and only /kaggle/working is small.
UNSLOTH_HOME = os.path.join(str(Path.home()), ".unsloth")
LLAMA_CPP_DEFAULT_DIR = os.environ.get(
    "UNSLOTH_LLAMA_CPP_PATH",
    os.path.join(UNSLOTH_HOME, "llama.cpp"),
)

# Marker file distinguishes a prebuilt install from a corrupted source checkout.
UNSLOTH_PREBUILT_INFO_FILENAME = "UNSLOTH_PREBUILT_INFO.json"
LLAMA_CPP_FORK_REPO = "unslothai/llama.cpp"
LLAMA_CPP_PUBLISHED_RELEASES_API = "https://api.github.com/repos/unslothai/llama.cpp/releases"
LLAMA_CPP_RELEASES_API = LLAMA_CPP_PUBLISHED_RELEASES_API
LLAMA_CPP_SOURCE_TARBALL = (
    "https://github.com/unslothai/llama.cpp/releases/download/{tag}/llama.cpp-source-{tag}.tar.gz"
)
LLAMA_CPP_PREBUILT_MANIFEST_ASSET = "llama-prebuilt-manifest.json"
LLAMA_CPP_PREBUILT_SHA256_ASSET = "llama-prebuilt-sha256.json"

# Staged converters are never garbage collected: readers hold no lock, so eviction could break a live export.
UNSLOTH_CONVERTER_STAGE_FILENAME = "UNSLOTH_CONVERTER_STAGE.json"
# Bump to re-stage entries written by an older unsloth_zoo.
UNSLOTH_CONVERTER_STAGE_SCHEMA = 1
LLAMA_CPP_CONVERTER_CACHE_DIR = os.environ.get(
    "UNSLOTH_LLAMA_CPP_CONVERTER_CACHE",
    os.path.join(UNSLOTH_HOME, "llama.cpp-converter"),
)


def _converter_cache_root():
    """Read at the call, so setting UNSLOTH_LLAMA_CPP_CONVERTER_CACHE after `import unsloth` works."""
    return os.environ.get(
        "UNSLOTH_LLAMA_CPP_CONVERTER_CACHE", "",
    ).strip() or LLAMA_CPP_CONVERTER_CACHE_DIR
# conversion/ is not listed because pre-split revisions legitimately have none.
_CONVERTER_STAGE_REQUIRED = (
    "convert_hf_to_gguf.py",
    "convert_lora_to_gguf.py",
    os.path.join("gguf-py", "gguf", "__init__.py"),
)

_OFFLINE_TRUE_VALUES = frozenset({"1", "ON", "TRUE", "YES"})
_STAGE_DISABLED_VALUES = frozenset({"0", "OFF", "FALSE", "NO"})


def _converter_staging_enabled():
    """UNSLOTH_CONVERTER_STAGE=0 restores the lone-entrypoint download; read at the call, not at import."""
    return os.environ.get("UNSLOTH_CONVERTER_STAGE", "1").strip().upper() \
        not in _STAGE_DISABLED_VALUES


def _converter_network_allowed():
    """HF_HUB_OFFLINE is deliberately not honoured: the converter comes from GitHub, not the Hub."""
    for name in ("UNSLOTH_LLAMA_CPP_OFFLINE", "UNSLOTH_OFFLINE"):
        if os.environ.get(name, "").strip().upper() in _OFFLINE_TRUE_VALUES:
            return False
    return True


def _converter_stage_dir(repo, tag):
    """Sanitising is not injective, so a digest of the exact repo and tag keeps revisions apart."""
    def _safe(text):
        cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", str(text or "unknown"))
        # A leading dot would hide the entry; "." and ".." would escape it.
        return cleaned.lstrip(".") or "unknown"
    # NUL separated so ("a", "b_c") and ("a_b", "c") cannot produce one digest.
    identity = f"{repo or ''}\x00{tag or ''}".encode("utf-8", "surrogatepass")
    digest = hashlib.sha256(identity).hexdigest()[:12]
    return os.path.join(
        _converter_cache_root(),
        f"{_safe(str(repo).replace('/', '_'))}@{_safe(tag)}-{digest}",
    )


def _resolve_local_convert_script():
    """mtime_ns and size are cache key parts; an invalid UNSLOTH_LLAMA_CPP_SCRIPTS_DIR raises."""
    scripts_dir = os.environ.get("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR")
    if not scripts_dir:
        return None
    scripts_dir = os.path.abspath(os.path.expanduser(scripts_dir))
    if not os.path.isdir(scripts_dir):
        raise RuntimeError(
            f"Unsloth: UNSLOTH_LLAMA_CPP_SCRIPTS_DIR='{scripts_dir}' is not a directory. "
            f"Unset UNSLOTH_LLAMA_CPP_SCRIPTS_DIR to use the network converter, "
            f"or point it at a directory containing convert_hf_to_gguf.py."
        )
    for name in LLAMA_CPP_CONVERTER_FILENAMES:
        candidate = os.path.join(scripts_dir, name)
        try:
            if not os.path.isfile(candidate):
                continue
            stat = os.stat(candidate)
        except OSError as exc:
            raise RuntimeError(
                f"Unsloth: Could not inspect local llama.cpp converter at '{candidate}': {exc}"
            ) from exc
        return (candidate, stat.st_mtime_ns, stat.st_size)
    raise RuntimeError(
        f"Unsloth: UNSLOTH_LLAMA_CPP_SCRIPTS_DIR='{scripts_dir}' has no "
        f"convert_hf_to_gguf.py or convert-hf-to-gguf.py. Unset the env var "
        f"to use the network converter."
    )


def _resolve_bundle_convert_script():
    """A newer downloaded entrypoint can crash against the bundle's older conversion/ package."""
    bundle_dir = LLAMA_CPP_DEFAULT_DIR
    if not bundle_dir or not os.path.isdir(bundle_dir):
        return None
    conversion_dir = os.path.join(bundle_dir, "conversion")
    if not (os.path.isfile(os.path.join(conversion_dir, "__init__.py")) and
            os.path.isfile(os.path.join(conversion_dir, "base.py"))):
        return None
    for name in LLAMA_CPP_CONVERTER_FILENAMES:
        candidate = os.path.join(bundle_dir, name)
        try:
            if not os.path.isfile(candidate):
                continue
            stat = os.stat(candidate)
        except OSError:
            continue
        logger.info(
            f"Unsloth: Using bundle convert_hf_to_gguf.py from {candidate} "
            f"(co-versioned with its conversion/ package)"
        )
        return (candidate, stat.st_mtime_ns, stat.st_size)
    return None
pass


def _resolve_monolith_bundle_convert_script(require_gguf_py = True):
    """Without gguf-py beside it, the converter falls through to an unpinned site-packages gguf."""
    bundle_dir = LLAMA_CPP_DEFAULT_DIR
    if not bundle_dir or not os.path.isdir(bundle_dir):
        return None
    for name in LLAMA_CPP_CONVERTER_FILENAMES:
        candidate = os.path.join(bundle_dir, name)
        try:
            if not os.path.isfile(candidate):
                continue
            if _entrypoint_needs_conversion_package(candidate):
                # `continue`, not `return`: another filename in this directory may be a complete monolith.
                continue
            # A truncated converter also lacks the conversion import, so require registered architectures.
            try:
                with open(candidate, "rb") as f: source = f.read()
            except OSError:
                continue
            if require_gguf_py and not os.path.isfile(
                os.path.join(bundle_dir, "gguf-py", "gguf", "__init__.py")
            ):
                logger.info(
                    f"Unsloth: {candidate} is self-contained but has no gguf-py "
                    f"beside it, so staging is preferred over pairing it with "
                    f"whichever gguf the child happens to import."
                )
                return None
            text_archs, vision_archs = _extract_archs_from_monolith_source(source)
            if not text_archs and not vision_archs:
                logger.info(
                    f"Unsloth: Ignoring {candidate}: it imports no conversion/ package "
                    f"and registers no model architectures, so it is damaged rather "
                    f"than self-contained."
                )
                continue
            # A file truncated after a complete registered class keeps its registrations but cannot be driven.
            if not _CONVERTER_ADD_ARGUMENT_RE.search(source):
                logger.info(
                    f"Unsloth: Ignoring {candidate}: it registers model architectures "
                    f"but defines no command line arguments, so it cannot be driven as "
                    f"a converter."
                )
                continue
            stat = os.stat(candidate)
        except OSError:
            continue
        logger.info(
            f"Unsloth: Using the installed self-contained convert_hf_to_gguf.py "
            f"from {candidate}"
        )
        return (candidate, stat.st_mtime_ns, stat.st_size)
    return None
pass


# sys.path/sys.modules are process-global, so swaps must lock; RLock since swaps can nest.
_GGUF_MODULE_SWAP_LOCK = threading.RLock()


@contextlib.contextmanager
def use_local_gguf(gguf_py_path = None):
    """Pass the converter child's gguf-py so a file is read back with the gguf that wrote it."""
    with _GGUF_MODULE_SWAP_LOCK:
        yield from _use_local_gguf(gguf_py_path)


def _use_local_gguf(gguf_py_path):
    """The caller must hold `_GGUF_MODULE_SWAP_LOCK`."""
    original_sys_path = sys.path.copy()
    original_modules = set(sys.modules.keys())
    if gguf_py_path is None:
        gguf_py_path = os.path.join(LLAMA_CPP_DEFAULT_DIR, "gguf-py")

    original_gguf_modules = {}

    try:
        if os.path.exists(gguf_py_path):
            logger.debug(f"Adding {gguf_py_path} to sys.path")
            # Insert at index 0 so this gguf-py beats the script dir at sys.path[0].
            sys.path.insert(0, gguf_py_path)

            gguf_modules = [key for key in sys.modules.keys() if key.startswith('gguf')]
            for module in gguf_modules:
                original_gguf_modules[module] = sys.modules[module]
                del sys.modules[module]
                logger.debug(f"Removed system module {module}")

        yield

    finally:
        sys.path[:] = original_sys_path

        new_modules = set(sys.modules.keys()) - original_modules
        gguf_modules_to_remove = [m for m in new_modules if m.startswith('gguf')]
        for module in gguf_modules_to_remove:
            del sys.modules[module]
            logger.debug(f"Cleaned up module {module}")

        for module_name, module_obj in original_gguf_modules.items():
            sys.modules[module_name] = module_obj
            logger.debug(f"Restored original module {module_name}")

        logger.debug("Restored original Python environment")
pass

_AUTO_INSTALL_TRUE_VALUES = frozenset({"1", "ON", "TRUE", "YES"})


def _auto_install_enabled() -> bool:
    """Read at the attempt, not at import, so setting it after `import unsloth` works."""
    return os.environ.get("UNSLOTH_AUTO_INSTALL", "1").strip().upper() \
        in _AUTO_INSTALL_TRUE_VALUES


def _stdin_is_usable() -> bool:
    try:
        os.fstat(sys.stdin.fileno())
    except Exception:
        return False
    return True


def _sudo_prefix():
    # No terminal: -n fails at once instead of hanging on a password prompt nobody can answer.
    try:
        interactive = sys.stdin is not None and sys.stdin.isatty()
    except Exception:
        interactive = False
    return "sudo " if interactive else "sudo -n "


def install_package(package, sudo = False, print_output = False, print_outputs = None, system_type = "debian"):
    # All Unsloth Zoo code licensed under LGPLv3

    # Checked first: the Windows arm returns early, and Colab and Kaggle skip the prompt.
    if not _auto_install_enabled():
        raise RuntimeError(
            f"Unsloth: Installation of `{package}` was cancelled (UNSLOTH_AUTO_INSTALL=0)!\n"\
            "Please install llama.cpp manually via https://docs.unsloth.ai/basics/troubleshooting-and-faqs#how-do-i-manually-save-to-gguf"
        )

    if IS_WINDOWS:
        # Keep aligned with setup.ps1; each entry is (winget_id, extra_args_list).
        WINGET_PACKAGES = {
            'git': ('Git.Git', []),
            'cmake': ('Kitware.CMake', []),
            'build-essential': (
                'Microsoft.VisualStudio.2022.BuildTools',
                ['--override',
                 '--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive --wait'],
            ),
            'openssl': ('ShiningLight.OpenSSL.Dev', []),
        }

        packages = package.strip().split()
        for pkg in packages:
            pkg_lower = pkg.lower()
            entry = WINGET_PACKAGES.get(pkg_lower)
            if entry is None:
                print(f"Unsloth: Package '{pkg}' not applicable on Windows, skipping.")
                continue

            winget_id, extra_args = entry
            if shutil.which('winget') is None:
                raise RuntimeError(
                    f"Unsloth: Missing '{pkg}' and winget not available.\n"
                    f"Install manually: winget install {winget_id}"
                )

            print(f"Unsloth: Installing {pkg} via winget ({winget_id})...")
            cmd = [
                'winget', 'install', '-e', '--id', winget_id,
                '--source', 'winget',
                '--accept-package-agreements',
                '--accept-source-agreements',
            ] + extra_args

            result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if result.returncode != 0:
                raise RuntimeError(
                    f"Unsloth: Failed to install {winget_id} via winget.\n"
                    f"Install manually: winget install {winget_id}"
                )
            if print_output: print(f"Unsloth: Successfully installed {winget_id}", flush=True)
            if print_outputs is not None: print_outputs.append(f"Installed {winget_id}")
        return

    # Choose package manager based on system type
    if system_type == "rpm":
        pkg_manager = "yum" if os.path.exists('/usr/bin/yum') else "dnf"
        install_cmd = f"{_sudo_prefix() if sudo else ''}{pkg_manager} install {package} -y"
    elif system_type == "arch":
        install_cmd = f"{_sudo_prefix() if sudo else ''}pacman -S --noconfirm {package}"
    elif system_type == "alpine":
        install_cmd = f"{_sudo_prefix() if sudo else ''}apk add {package}"
    elif system_type == "suse":
        install_cmd = f"{_sudo_prefix() if sudo else ''}zypper --non-interactive install {package}"
    elif system_type == "gentoo":
        install_cmd = f"{_sudo_prefix() if sudo else ''}emerge --ask=n {package}"
    else:
        install_cmd = f"{_sudo_prefix() if sudo else ''}apt-get install {package} -y"

    print(f"Unsloth: Installing packages: {package}")
    if not (IS_COLAB_ENVIRONMENT or IS_KAGGLE_ENVIRONMENT):
        # Unhandled, `docker run` without -i ends in `GGUF conversion failed: EOF when reading a line`.
        try:
            acceptance = input(f"Missing system packages. We need to execute `{install_cmd}` - do you accept? Press ENTER. Type NO if not.")
        except (EOFError, RuntimeError, ValueError, OSError) as exception:
            # `sys.stdin.close()` gives "I/O operation on closed file.", a closed fd 0 gives "Bad file descriptor".
            if isinstance(exception, RuntimeError) and sys.stdin is not None:
                raise
            # A closed fd 1 also raises EBADF, because input() writes the prompt first, so ask stdin itself.
            if isinstance(exception, OSError) and (
                exception.errno != errno.EBADF or _stdin_is_usable()
            ):
                raise
            if isinstance(exception, ValueError) and not getattr(sys.stdin, "closed", False):
                raise
            # EOFError on a terminal is Ctrl-D and cancels; without a terminal there is no one to ask.
            try:
                _stdin_is_a_tty = sys.stdin is not None and sys.stdin.isatty()
            except Exception:
                _stdin_is_a_tty = False
            if _stdin_is_a_tty:
                raise RuntimeError(
                    f"Unsloth: Execution of `{install_cmd}` was cancelled!\n"\
                    "Please install llama.cpp manually via https://docs.unsloth.ai/basics/troubleshooting-and-faqs#how-do-i-manually-save-to-gguf"
                )
            acceptance = ""
        if "no" in str(acceptance).lower():
            raise RuntimeError(
                f"Unsloth: Execution of `{install_cmd}` was cancelled!\n"\
                "Please install llama.cpp manually via https://docs.unsloth.ai/basics/troubleshooting-and-faqs#how-do-i-manually-save-to-gguf"
            )
    with subprocess.Popen(install_cmd, shell = True, stdout = subprocess.PIPE, stderr = subprocess.STDOUT) as sp:
        for line in sp.stdout:
            line = line.decode("utf-8", errors = "replace").rstrip()

            if any(marker in line for marker in NEEDS_ROOT):
                sp.terminate()
                raise RuntimeError(f"[FAIL] Unsloth: Permission denied when installing package {package}\n"\
                                   "This operation requires elevated sudo/root permissions. Please manually install missing packages and retry again"
                    )
            elif line.endswith(COMMANDS_NOT_FOUND):
                sp.terminate()
                pkg_mgr_name = PACKAGE_MANAGER_NAMES.get(system_type, "apt-get")
                raise RuntimeError(f"[FAIL] Unsloth: {pkg_mgr_name} does not exist when installing {package}? Is this NOT a Linux / Mac based computer?")
            elif any(marker in line for marker in PACKAGE_NOT_FOUND):
                sp.terminate()
                raise RuntimeError(f"[FAIL] Unsloth: Could not install package {package} since it does not exist.")
            if print_output: print(line, flush = True, end = "")
            if print_outputs is not None: print_outputs.append(line)
        pass
    pass
pass


def do_we_need_sudo(system_type="debian"):
    # All Unsloth Zoo code licensed under LGPLv3
    if IS_WINDOWS:
        return False

    sudo = False
    print("Unsloth: Updating system package directories")

    if system_type == "rpm":
        pkg_manager = "yum" if os.path.exists('/usr/bin/yum') else "dnf"
        update_cmd = f"{pkg_manager} check-update"
    elif system_type == "arch":
        update_cmd = "pacman -Sy"
    elif system_type == "alpine":
        update_cmd = "apk update"
    elif system_type == "suse":
        update_cmd = "zypper --non-interactive refresh"
    elif system_type == "gentoo":
        # `emerge --sync` takes minutes (trips the 180 s timeout below) and portage always needs root.
        return os.geteuid() != 0
    else:
        update_cmd = "apt-get update -y"

    start_time = time.time()
    with subprocess.Popen(update_cmd, shell = True, stdout = subprocess.PIPE, stderr = subprocess.STDOUT) as sp:
        for line in sp.stdout:
            line = line.decode("utf-8", errors = "replace").rstrip()
            if any(marker in line for marker in NEEDS_ROOT):
                sp.terminate()
                sudo = True
                break
            elif line.endswith(COMMANDS_NOT_FOUND):
                sp.terminate()
                pkg_mgr_name = PACKAGE_MANAGER_NAMES.get(system_type, "apt-get")
                raise RuntimeError(f"[FAIL] Unsloth: {pkg_mgr_name} does not exist? Is this NOT a Linux / Mac based computer?")
            elif "failure resolving" in line or "Err:" in line:
                sp.terminate()
                raise RuntimeError("[FAIL] Unsloth: You do not have internet connection!")
            elif time.time() - start_time >= 180:
                sp.terminate()
                raise RuntimeError("[FAIL] Unsloth: You do not have internet connection!")
        pass
    pass

    # Never re-run a refresh that already worked, or as root, under sudo.
    if not sudo or os.geteuid() == 0:
        return False

    update_cmd_sudo = f"{_sudo_prefix()}{update_cmd}"

    start_time = time.time()
    with subprocess.Popen(update_cmd_sudo, shell = True, stdout = subprocess.PIPE, stderr = subprocess.STDOUT) as sp:
        for line in sp.stdout:
            line = line.decode("utf-8", errors = "replace").rstrip()
            if any(marker in line for marker in NEEDS_ROOT):
                sp.terminate()
                raise RuntimeError("[FAIL] Unsloth: Tried with sudo, but still failed?")
            elif "failure resolving" in line or "Err:" in line:
                sp.terminate()
                raise RuntimeError("[FAIL] Unsloth: You do not have internet connection!")
            elif time.time() - start_time >= 180:
                sp.terminate()
                raise RuntimeError("[FAIL] Unsloth: You do not have internet connection!")
        pass
    pass

    return sudo
pass


def check_pip():
    # All Unsloth Zoo code licensed under LGPLv3
    def _is_safe_candidate(pip):
        if any(char in pip for char in (";", "|", "&", ">", "<", "`", "$", "\n", "\r")):
            return False
        try:
            tokens = shlex.split(pip)
        except ValueError:
            return False
        if tokens in (["pip"], ["pip3"], ["uv", "pip"], ["poetry"]):
            return True
        if len(tokens) == 3 and tokens[1] == "-m" and tokens[2] == "pip":
            return True
        return False

    def _is_missing_command(output):
        markers = tuple(marker.lower() for marker in COMMANDS_NOT_FOUND)
        for line in output.splitlines():
            lowered = line.rstrip().lower()
            if lowered.endswith(markers):
                return True
        return False

    def _is_missing_pip_module(output):
        lowered = output.lower()
        return any(marker in lowered for marker in PIP_MODULE_NOT_FOUND)

    for pip in PIP_OPTIONS:
        if not _is_safe_candidate(pip):
            continue
        # uv pip expects a subcommand, so probe it with --help.
        probe_command = f"{pip} --help" if pip.startswith("uv pip") else f"{pip} --version"
        probe = subprocess.run(
            probe_command,
            shell = True,
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            encoding = "utf-8",
            errors = "replace",
        )
        output = probe.stdout or ""

        if _is_missing_command(output): continue
        if _is_missing_pip_module(output): continue
        if probe.returncode != 0: continue
        if not pip.startswith("uv pip") and "pip" not in output.lower():
            continue
        # A pip on PATH can belong to another interpreter, and installing there never reaches this one.
        if pip != _RUNNING_PIP and not pip.startswith("uv pip") and not _pip_is_for_running_python(output):
            continue
        return pip
    pass
    # uv-created venvs ship without pip and uv need not be on PATH: bootstrap this interpreter's pip.
    ensurepip = subprocess.run(
        [sys.executable, "-m", "ensurepip", "--upgrade"],
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        text = True,
        encoding = "utf-8",
        errors = "replace",
    )
    if ensurepip.returncode == 0:
        probe = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
            encoding = "utf-8",
            errors = "replace",
        )
        if probe.returncode == 0:
            return _RUNNING_PIP
    raise RuntimeError(f"[FAIL] Unsloth: Tried all of `{', '.join(PIP_OPTIONS)}` but failed.")
pass


def _pip_is_for_running_python(version_output):
    # `pip --version` prints "pip X from <site-packages>/pip (python X.Y)"; an unknown format is kept.
    match = re.search(r" from (.+?) \(python ", version_output or "")
    if match is None:
        return True
    location = os.path.normcase(os.path.realpath(match.group(1)))
    roots = list(getattr(site, "getsitepackages", lambda: [])())
    if site.ENABLE_USER_SITE:
        roots.append(site.getusersitepackages())
    roots.extend(sysconfig.get_paths()[key] for key in ("purelib", "platlib"))
    for root in roots:
        root = os.path.normcase(os.path.realpath(root))
        if location == root or location.startswith(root.rstrip(os.sep) + os.sep):
            return True
    return False
pass


def _pip_install_command(pip, packages):
    # `uv pip install` targets $VIRTUAL_ENV (and fails without one), not necessarily this interpreter.
    if pip.startswith("uv pip"):
        return f'{pip} install --python "{sys.executable}" {packages}'
    return f"{pip} install {packages}"
pass


def _without_torch_matmul_tables(environ):
    try:
        from .rocm_gemm_tables import without_our_tables
    except ImportError:  # loaded by file path (tests)
        return dict(environ)
    return without_our_tables(environ)


def _utf8_child_env():
    # Python children write piped stdio in the ANSI code page on Windows; make them emit the UTF-8 we decode.
    return {**os.environ, "PYTHONIOENCODING": "utf-8"}


def try_execute(command, sudo = False, print_output = False, print_outputs = None, cwd = None, system_type = "debian", ignore_deprecation = False):
    # All Unsloth Zoo code licensed under LGPLv3

    with subprocess.Popen(command, shell = True, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, cwd = cwd, env = _utf8_child_env(), text=True, encoding="utf-8", errors="replace") as sp:
        stdout, stderr = sp.communicate()
        stdout = stdout or ""
        stderr = stderr or ""
        all_output = stdout + stderr

        if sp.returncode != 0:
            error_msg = f"[FAIL] Command `{command}` failed with exit code {sp.returncode}\n"
            if stdout: error_msg += f"stdout: {stdout}\n"
            if stderr: error_msg += f"stderr: {stderr}\n"
            raise RuntimeError(error_msg)

        for line in all_output.splitlines(keepends=True):
            if line.rstrip().endswith(SHELL_COMMAND_NOT_FOUND):
                raise RuntimeError(f"Command not found: {command}")

            for key, value in BAD_OUTCOMES.items():
                if key in line:
                    error_msg = f"[FAIL] Command `{command}` failed with error `{line.strip()}`\n"
                    raise RuntimeError(error_msg + value)
            key, value = "is deprecated", "Command is deprecated!"
            if not ignore_deprecation and key in line:
                error_msg = f"[FAIL] Command `{command}` failed with error `{line.strip()}`\n"
                raise RuntimeError(error_msg + value)

            if print_output:
                print(line, flush=True, end="")
            if print_outputs is not None:
                print_outputs.append(line)
pass


def try_execute_with_auto_install(command, sudo=False, print_output=False, print_outputs=None, cwd = None, system_type = "debian", ignore_deprecation = False):
    try:
        try_execute(command, sudo, print_output, print_outputs, cwd, system_type, ignore_deprecation)
    except RuntimeError as e:
        if "Command not found" in str(e):
            package_name = command.split(" ", 1)[0]
            print(f"Trying to install missing package: {package_name}")
            install_package(package_name, sudo, print_output, print_outputs, system_type)
            try_execute(command, sudo, print_output, print_outputs, cwd, system_type, ignore_deprecation)
        else:
            raise
pass


def _find_visual_studio():
    """Keep aligned with setup.ps1 Find-VsBuildTools; returns (cmake_generator, vs_install_path)."""
    program_files = [
        os.environ.get('ProgramFiles', r'C:\Program Files'),
        os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)'),
    ]
    editions = ['BuildTools', 'Community', 'Professional', 'Enterprise']
    vs_map = {'2022': '17', '2019': '16', '2017': '15'}
    for year, ver in vs_map.items():
        for pf in program_files:
            for edition in editions:
                candidate = os.path.join(pf, 'Microsoft Visual Studio', year, edition)
                vc_dir = os.path.join(candidate, 'VC', 'Tools', 'MSVC')
                if os.path.isdir(vc_dir):
                    return f"Visual Studio {ver} {year}", candidate
    return None, None


def _find_openssl_root():
    """Keep aligned with setup.ps1 $OpenSslRoots."""
    openssl_roots = [
        r'C:\Program Files\OpenSSL-Win64',
        r'C:\Program Files\OpenSSL',
        r'C:\OpenSSL-Win64',
    ]
    for root in openssl_roots:
        if os.path.exists(os.path.join(root, 'include', 'openssl', 'ssl.h')):
            return root
    return None


def _find_lib_path(lib_name):
    try:
        result = subprocess.run(
            ['gcc', f'-print-file-name={lib_name}'],
            capture_output=True,
        )
        path = os.path.realpath(os.fsdecode(result.stdout).strip())
        if os.path.isabs(path) and os.path.exists(path):
            return path
    except Exception as exc:
        logger.debug("Failed to locate shared library %r via gcc: %s", lib_name, exc)
    return None


def _is_cmake_only_llama_cpp(llama_cpp_folder):
    """True if the Makefile is missing or a deprecation stub, so `make` cannot build llama.cpp."""
    makefile = os.path.join(llama_cpp_folder, "Makefile")
    if not os.path.exists(makefile):
        return True
    try:
        with open(makefile, "r", encoding = "utf-8", errors = "ignore") as f:
            content = f.read(4096)
    except OSError:
        return False
    lowered = content.lower()
    return "build system changed" in lowered or ("cmake" in lowered and "deprecated" in lowered)


# Trees predating these options only warn about an unused -D variable, so passing them is harmless.
LLAMA_CPP_NO_UI_CMAKE_FLAGS = ("-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF")
# Trees between ggml-org/llama.cpp#22937 and the UI rename (#23064) spell them WEBUI.
LLAMA_CPP_NO_WEBUI_CMAKE_FLAGS = ("-DLLAMA_USE_PREBUILT_WEBUI=OFF", "-DLLAMA_BUILD_WEBUI=OFF")
LLAMA_CPP_NO_UI_ENV = "UNSLOTH_LLAMA_CPP_NO_UI"
# Must not match "UI: download ... failed", which also prints on builds that fail elsewhere.
_LLAMA_CPP_UI_FAILURE_RE = re.compile(
    r"CMake Error at [^\n]*ui-assets\.cmake"
    r"|llama-ui-assets[^\n]*(?:error|failed)"
    r"|(?:FAILED|error)[^\n]*llama-ui-assets"
    r"|CMake Error at [^\n]*webui-download\.cmake"
    r"|WebUI asset not found",
    re.IGNORECASE,
)


def _llama_cpp_no_ui_env():
    return os.environ.get(LLAMA_CPP_NO_UI_ENV, "").strip().lower()


def _llama_cpp_no_ui_requested():
    """UI is off by default: its configure-time download is a network step the build can fail on."""
    return _llama_cpp_no_ui_env() not in ("0", "false", "no", "off")


def _llama_cpp_no_ui_reason():
    if _llama_cpp_no_ui_env() in ("1", "true", "yes", "on"):
        return f"{LLAMA_CPP_NO_UI_ENV}=1 is set"
    return f"Unsloth does not use llama-server's web UI (set {LLAMA_CPP_NO_UI_ENV}=0 to keep it)"


def _llama_cpp_no_ui_flags(llama_cpp_folder):
    try:
        with open(os.path.join(llama_cpp_folder, "CMakeLists.txt"), "r", encoding = "utf-8", errors = "ignore") as f:
            if "option(LLAMA_USE_PREBUILT_WEBUI" in f.read():
                return list(LLAMA_CPP_NO_WEBUI_CMAKE_FLAGS)
    except OSError:
        pass
    return list(LLAMA_CPP_NO_UI_CMAKE_FLAGS)


def _is_llama_cpp_ui_failure(output):
    return bool(_LLAMA_CPP_UI_FAILURE_RE.search(output or ""))


def _llama_cpp_no_ui_notice(reason, flags = LLAMA_CPP_NO_UI_CMAKE_FLAGS):
    print(f"Unsloth: {reason}, so llama-server is built without its web UI ({' '.join(flags)}).")


def check_llama_cpp(llama_cpp_folder = LLAMA_CPP_DEFAULT_DIR):
    # All Unsloth Zoo code licensed under LGPLv3
    if not os.path.exists(llama_cpp_folder):
        raise RuntimeError(f"llama.cpp folder '{llama_cpp_folder}' does not exist")

    quantizer_location = None
    converter_location = None

    if IS_WINDOWS:
        quantizer_names = ["llama-quantize.exe", "quantize.exe"]
        search_dirs = [
            llama_cpp_folder,
            os.path.join(llama_cpp_folder, "build", "bin", "Release"),
        ]
    else:
        quantizer_names = ["llama-quantize", "quantize"]
        search_dirs = [llama_cpp_folder]

    for quantizer in quantizer_names:
        for search_dir in search_dirs:
            location = os.path.join(search_dir, quantizer)
            if not os.path.exists(location):
                continue
            # os.access(X_OK) is unreliable on Windows — skip it
            if not IS_WINDOWS and not os.access(location, os.X_OK):
                continue
            try:
                result = subprocess.run(
                    [location, "--help"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5
                )
                if result.returncode == 0 or "usage" in result.stdout.lower() or "usage" in result.stderr.lower():
                    quantizer_location = location
                    break
            except Exception as e: print(f"Found {quantizer} at {location} but couldn't run it: {e}")
        if quantizer_location is not None:
            break
    pass

    if quantizer_location is None:
        import glob
        all_files = []
        for search_dir in search_dirs:
            all_files.extend(glob.glob(os.path.join(search_dir, "*")))
        raise RuntimeError(
            f"Unsloth: No working quantizer found in {', '.join(search_dirs)}\n"
            f"Files found: {', '.join(os.path.basename(f) for f in all_files[:20])}"
        )
    pass

    for converter in LLAMA_CPP_CONVERTER_FILENAMES:
        location = os.path.join(llama_cpp_folder, converter)
        if os.path.isfile(location):
            converter_location = location
            break
    pass

    if converter_location is None:
        raise RuntimeError(f"Unsloth: Failed to find converter script in {llama_cpp_folder}")
    pass

    return quantizer_location, converter_location
pass


def _is_safe_to_delete(path):
    try:
        real_path = os.path.realpath(path)
        real_home = os.path.realpath(UNSLOTH_HOME)
        if real_path.startswith(real_home + os.sep):
            return True
        # Backward-compatible CWD-relative llama.cpp path.
        cwd_llama = os.path.realpath(os.path.join(os.getcwd(), "llama.cpp"))
        if real_path == cwd_llama:
            return True
    except Exception as exc:
        logger.debug("Failed to check if path %r is safe to delete: %s", path, exc)
    return False


def _github_auth_headers():
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _requests_get_with_retries(url, timeout = (10, 120), headers = None, stream = False, max_attempts = 3):
    last_error = None
    for attempt in range(max_attempts):
        try:
            response = requests.get(url, timeout = timeout, headers = headers, stream = stream)
            if response.status_code in (403, 429):
                logger.warning(
                    "Unsloth: GitHub returned HTTP %s for %s. "
                    "Set GH_TOKEN or GITHUB_TOKEN to raise the rate limit.",
                    response.status_code, url,
                )
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as e:
            last_error = e
            if _github_api_refused(url, e): break  # the quota resets hourly: seconds later is the same answer
            if attempt + 1 < max_attempts:
                time.sleep(2 ** attempt)
    raise last_error


def _github_api_refused(url, error):
    status = getattr(getattr(error, "response", None), "status_code", None)
    return str(url).startswith("https://api.github.com/") and status in (403, 429)


_RELEASE_TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _release_tags_from_feed():
    text = _requests_get_with_retries(f"{LLAMA_CPP_FORK_GIT_URL}/releases.atom", max_attempts = 2).text
    # The feed does not list the releases of one build by date; <updated> is the API's published_at.
    entries = re.findall(r"<id>tag:github\.com,\d+:Repository/\d+/([^<]+)</id>\s*<updated>([^<]+)</updated>", text)
    entries.sort(key = lambda entry: entry[1], reverse = True)
    return [t for t, _ in entries if "-mix-" in t and _RELEASE_TAG.fullmatch(t)]


def _latest_release_tags_without_api():
    """The releases feed does not mark the latest, so the releases/latest redirect goes first."""
    try:
        url = _requests_get_with_retries(f"{LLAMA_CPP_FORK_GIT_URL}/releases/latest", stream = True, max_attempts = 2).url
        tag = url.partition("/releases/tag/")[2]
        if _RELEASE_TAG.fullmatch(tag):
            yield tag
    except Exception as e:
        logger.info("Unsloth: Could not read the %s releases page (%s).", LLAMA_CPP_FORK_REPO, e)
    try:
        yield from _release_tags_from_feed()
    except Exception as e:
        logger.info("Unsloth: Could not read the %s releases feed (%s).", LLAMA_CPP_FORK_REPO, e)


def _release_assets_without_api(tag):
    if not _RELEASE_TAG.fullmatch(tag or ""):
        return None
    base = f"{LLAMA_CPP_FORK_GIT_URL}/releases/download/{tag}"
    try:
        published = _requests_get_with_retries(f"{base}/{LLAMA_CPP_PREBUILT_SHA256_ASSET}", max_attempts = 2).json()
        names = [n for n in published["artifacts"] if _RELEASE_TAG.fullmatch(n)]
    except Exception as e:
        logger.info("Unsloth: Could not read the assets of %s %s (%s).", LLAMA_CPP_FORK_REPO, tag, e)
        return None
    if not names:
        return None
    return {name: f"{base}/{name}" for name in names + [LLAMA_CPP_PREBUILT_SHA256_ASSET]}


def _resolve_release_without_api(tag = None):
    for candidate in itertools.islice([tag] if tag else _latest_release_tags_without_api(), 3):
        assets = _release_assets_without_api(candidate)
        if assets:
            return candidate, assets
    return None


def _resolve_llama_cpp_release(releases_api = LLAMA_CPP_RELEASES_API):
    tag = os.environ.get("UNSLOTH_LLAMA_TAG", "").strip()
    if tag and "-mix-" not in tag and releases_api == LLAMA_CPP_PUBLISHED_RELEASES_API:
        # A plain upstream pin (b11443) names the fork release built on it (b11443-mix-...).
        tag = _fork_release_tag_for(tag) or tag
    url = f"{releases_api}/tags/{tag}" if tag else f"{releases_api}/latest"
    try:
        release = _requests_get_with_retries(url, headers = _github_auth_headers()).json()
        assets = {a["name"]: a["browser_download_url"] for a in release.get("assets", [])}
        return release["tag_name"], assets
    except Exception as e:
        # Unauthenticated API calls are limited to 60 an hour per address, which Colab machines share.
        if releases_api == LLAMA_CPP_PUBLISHED_RELEASES_API:
            release = _resolve_release_without_api(tag)
            if release is not None:
                logger.info("Unsloth: Using llama.cpp release %s, found without the GitHub API (%s).", release[0], e)
                return release
        logger.warning("Unsloth: Could not resolve a llama.cpp release (%s).", e)
        return None


def _fetch_release_json_asset(assets, asset_name):
    url = assets.get(asset_name)
    if not url:
        return None
    try:
        return _requests_get_with_retries(url, headers = _github_auth_headers()).json()
    except Exception as e:
        logger.warning("Unsloth: Could not fetch %s (%s).", asset_name, e)
        return None


# iGPUs a discrete card shadows; mirrors SHADOWING_INTEGRATED_GFX in unsloth's installer.
_SHADOWING_INTEGRATED_GFX = frozenset(
    ("gfx90c", "gfx1013", "gfx1033", "gfx1035", "gfx1036", "gfx1103", "gfx1153")
)


def _detect_gpu_target():
    """Mixed CUDA hosts append the visible SMs as a 4th element; discrete ROCm cards of mixed families give None."""
    if torch is None:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        count = max(1, torch.cuda.device_count())
        if getattr(torch.version, "hip", None):
            archs = []
            for i in range(count):
                try:
                    props = torch.cuda.get_device_properties(i)
                except Exception:
                    props = None  # unreadable: skipped below, the readable cards still decide
                archs.append((getattr(props, "gcnArchName", "") or "").split(":")[0])
            try:
                current = torch.cuda.current_device()
            except Exception:
                current = 0
            gfx = archs[current] if 0 <= current < count else archs[0]
            discrete = [a for a in archs if a.startswith("gfx") and a not in _SHADOWING_INTEGRATED_GFX]
            if (gfx in _SHADOWING_INTEGRATED_GFX or not gfx.startswith("gfx")) and discrete:
                # The installer's #7776 rule; an unreadable current card defers the same way.
                gfx = discrete[0]
            elif not gfx.startswith("gfx"):
                gfx = next((a for a in archs if a.startswith("gfx")), gfx)
            if not gfx.startswith("gfx"):
                return None
            # Windows source builds are CUDA-only (_gpu_cmake_flags), so keep the prebuilt there.
            if not IS_WINDOWS and any(_rocm_gfx_family(a) != _rocm_gfx_family(gfx) for a in discrete):
                return None
            return ("rocm", gfx)
        caps = []
        for i in range(count):
            try:
                caps.append(torch.cuda.get_device_capability(i))
            except Exception:
                continue  # unreadable: the readable cards, current device included, still count
        caps = caps or [torch.cuda.get_device_capability()]
        sms = sorted({major * 10 + minor for major, minor in caps})
        cuda_version = getattr(torch.version, "cuda", None)
        line = f"cuda{cuda_version.split('.')[0]}" if cuda_version else None
        if len(sms) > 1:
            return ("cuda", sms[0], line, tuple(sms))
        return ("cuda", sms[0], line)
    except Exception:
        return None


def _rocm_gfx_family(gfx):
    """Map a gcnArchName to the fork's per-family ROCm bundle suffix."""
    if gfx in ("gfx1150", "gfx1151"):
        return gfx
    for prefix, family in (("gfx103", "gfx103X"), ("gfx110", "gfx110X"), ("gfx120", "gfx120X")):
        if gfx.startswith(prefix):
            return family
    return None


def _gpu_cmake_flags(gpu_support):
    """Windows keeps CUDA: HIP there needs Ninja + the HIP SDK clang (llama.cpp docs/build.md)."""
    if gpu_support != "ON" or IS_WINDOWS:
        return [f"-DGGML_CUDA={gpu_support}"]
    if torch is None or not getattr(torch.version, "hip", None):
        return ["-DGGML_CUDA=ON"]
    # llama.cpp builds static libggml-hip.a without PIC, so the PIE link fails without this.
    flags = ["-DGGML_HIP=ON", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"]
    rocm_path = os.environ.get("ROCM_PATH") or "/opt/rocm"
    hip_clang = os.path.join(rocm_path, "llvm", "bin", "clang")
    if os.path.exists(hip_clang):
        flags.append(f"-DCMAKE_HIP_COMPILER={hip_clang}")
    # Cover every visible arch so a mixed-arch host gets code objects for each card.
    targets = []
    try:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        count = 0
    for i in range(count):
        try:  # per device: one unreadable card must not drop the archs after it
            gfx = (getattr(torch.cuda.get_device_properties(i), "gcnArchName", "") or "").split(":")[0]
        except Exception:
            continue
        if gfx.startswith("gfx") and gfx not in targets:
            targets.append(gfx)
    if targets:
        flags.append(f"-DGPU_TARGETS={';'.join(targets)}")
    print(f"Unsloth: Detected ROCm - building llama.cpp with HIP ({' '.join(flags)})")
    return flags


def _select_gpu_assets(tag, assets, manifest, target = None):
    """Attempts are ordered by preference; an empty list means compile from source."""
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"): arch = "x64"
    elif machine in ("aarch64", "arm64"): arch = "arm64"
    else: return []
    system = platform.system()

    if system == "Darwin":
        name = f"llama-{tag}-bin-macos-{arch}.tar.gz"
        return [(name, assets[name])] if name in assets else []

    if target is None:
        target = _detect_gpu_target()
    if target is None:
        return []
    artifacts = (manifest or {}).get("artifacts", [])

    if target[0] == "rocm":
        if arch != "x64":
            return []
        family = _rocm_gfx_family(target[1])
        kind = "windows-rocm" if system == "Windows" else "linux-rocm"
        if family is None:
            return []
        return [
            (a["asset_name"], assets[a["asset_name"]])
            for a in artifacts
            if a.get("install_kind") == kind
            and family in a.get("asset_name", "")
            and a.get("asset_name") in assets
        ]

    _, sm, preferred_line = target[:3]
    # Mixed host: every visible SM must be covered, not just the minimum.
    required = set(target[3]) if len(target) > 3 else {sm}
    if system == "Windows":
        kind = "windows-cuda"
    elif system == "Linux":
        kind = "linux-arm64-cuda" if arch == "arm64" else "linux-cuda"
    else:
        return []
    kind_artifacts = [
        a for a in artifacts
        if a.get("install_kind") == kind and a.get("asset_name") in assets
    ]
    lines = [preferred_line] if preferred_line else []
    lines += [l for l in ("cuda13", "cuda12") if l not in lines]

    attempts = []
    for line in lines:
        covering = []
        portable = None
        for a in (a for a in kind_artifacts if a.get("runtime_line") == line):
            supported = {int(s) for s in a.get("supported_sms", []) if str(s).isdigit()}
            if not required <= supported:
                continue
            if a.get("coverage_class") == "portable":
                portable = a
            else:
                covering.append(a)
        covering.sort(key = lambda a: ((a.get("max_sm") or 0) - (a.get("min_sm") or 0), a.get("rank") or 0))
        for a in covering[:1] + ([portable] if portable else []):
            entry = (a["asset_name"], assets[a["asset_name"]])
            if entry not in attempts:
                attempts.append(entry)
    return attempts


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_prebuilt_asset(tag, assets):
    """Kept for callers outside this module; _install_llama_cpp_prebuilt does not use it."""
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"): arch = "x64"
    elif machine in ("aarch64", "arm64"): arch = "arm64"
    else: return None
    name = {
        ("Linux",   "x64")   : f"llama-{tag}-bin-ubuntu-x64.tar.gz",
        ("Linux",   "arm64") : f"llama-{tag}-bin-ubuntu-arm64.tar.gz",
        ("Darwin",  "x64")   : f"llama-{tag}-bin-macos-x64.tar.gz",
        ("Darwin",  "arm64") : f"llama-{tag}-bin-macos-arm64.tar.gz",
        ("Windows", "x64")   : f"llama-{tag}-bin-win-cpu-x64.zip",
        ("Windows", "arm64") : f"llama-{tag}-bin-win-cpu-arm64.zip",
    }.get((platform.system(), arch))
    if name is None or name not in assets:
        return None
    return name, assets[name]


def _select_cpu_assets(tag, assets, manifest):
    """Ordered download attempts [(asset_name, url), ...] of the unslothai/llama.cpp
    fork's CPU bundle for this host -- the final prebuilt fallback before a source
    compile (its app-*-cpu archive still ships llama-quantize, the only binary the
    export path needs). On macOS the CPU and GPU bundle are the same Metal archive,
    named by convention. On Linux/Windows the fork CPU asset names carry a
    commit-hash suffix, so they are looked up by the manifest's install_kind rather
    than constructed. Empty list = no fork CPU bundle for this host."""
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"): arch = "x64"
    elif machine in ("aarch64", "arm64"): arch = "arm64"
    else: return []
    system = platform.system()

    if system == "Darwin":
        name = f"llama-{tag}-bin-macos-{arch}.tar.gz"
        return [(name, assets[name])] if name in assets else []

    kind = {
        ("Linux",   "x64")   : "linux-cpu",
        ("Linux",   "arm64") : "linux-arm64",
        ("Windows", "x64")   : "windows-cpu",
        ("Windows", "arm64") : "windows-arm64",
    }.get((system, arch))
    if kind is None:
        return []
    artifacts = (manifest or {}).get("artifacts", [])
    return [
        (a["asset_name"], assets[a["asset_name"]])
        for a in artifacts
        if a.get("install_kind") == kind and a.get("asset_name") in assets
    ]


def _cuda_bundle_major(asset_name):
    """CUDA runtime major a Linux fork CUDA bundle links against ("12" / "13"), from
    its app-*-linux-*-cudaNN-* name; None for every other asset."""
    match = re.search(r"-linux-(?:x64|arm64)-cuda(\d+)-", asset_name or "")
    return match.group(1) if match else None


def _cuda_runtime_candidate_dirs():
    """PyTorch's NVIDIA wheels come first: that is the runtime torch itself loads."""
    import glob
    dirs = []
    for root in sys.path:
        if root and os.path.isdir(os.path.join(root, "nvidia")):
            dirs.extend(sorted(glob.glob(os.path.join(root, "nvidia", "*", "lib"))))
    for env_name in ("CUDA_HOME", "CUDA_PATH"):
        home = os.environ.get(env_name)
        if home:
            dirs.extend([os.path.join(home, "lib64"), os.path.join(home, "lib")])
    dirs.extend(["/usr/local/cuda/lib64"])
    dirs.extend(sorted(glob.glob("/usr/local/cuda/targets/*/lib")))
    dirs.extend(sorted(glob.glob("/usr/local/cuda-*/lib64"), reverse = True))
    return list(dict.fromkeys(dirs))


def _list_cuda_devices(install_folder):
    """Asks llama.cpp itself, so a CUDA backend that cannot load on this host counts as zero devices."""
    for name in ("llama-cli", "llama-server", "llama-completion"):
        binary = os.path.join(install_folder, name)
        if not os.path.isfile(binary):
            continue
        try:
            result = subprocess.run(
                [binary, "--list-devices"], capture_output = True, text = True,
                encoding = "utf-8", errors = "replace", timeout = 120,
            )
        except Exception:
            return 0
        return len(re.findall(r"^\s*CUDA\d+\s*:", result.stdout + "\n" + result.stderr, re.MULTILINE))
    return 0


def _link_cuda_runtime(install_folder, major):
    """Links beside libggml-cuda.so (RUNPATH $ORIGIN), so shell launches need no LD_LIBRARY_PATH."""
    created = []
    for lib in (f"libcudart.so.{major}", f"libcublas.so.{major}", f"libcublasLt.so.{major}"):
        link = os.path.join(install_folder, lib)
        if os.path.lexists(link):
            continue
        for directory in _cuda_runtime_candidate_dirs():
            source = os.path.join(directory, lib)
            if os.path.isfile(source):
                try:
                    os.symlink(os.path.realpath(source), link)
                    created.append(link)
                except OSError as e:
                    logger.warning("Unsloth: Could not link %s into llama.cpp (%s).", lib, e)
                break
    return created


def _enable_cuda_bundle(install_folder, asset_name, require_device = False):
    """require_device raises when no GPU shows up, so the caller tries the next bundle, not a silent CPU run."""
    major = _cuda_bundle_major(asset_name)
    if major is None or platform.system() != "Linux":
        return
    if _list_cuda_devices(install_folder) > 0:
        return
    created = _link_cuda_runtime(install_folder, major)
    if created and _list_cuda_devices(install_folder) > 0:
        return
    for link in created:
        try: os.unlink(link)
        except OSError: pass
    message = (f"Unsloth: The llama.cpp CUDA bundle {asset_name} sees no CUDA device here "
               f"(CUDA {major} runtime / driver not usable).")
    if require_device:
        raise RuntimeError(message)
    logger.warning(message)


def _open_new_sibling(directory, mode):
    """Not mkstemp, which hardcodes 0600; reading the umask to fix that up is not thread-safe."""
    for _ in range(_TEMP_NAME_ATTEMPTS):
        staged = os.path.join(
            directory, ".unsloth_tmp_" + binascii.hexlify(os.urandom(8)).decode(),
        )
        try:
            return os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode), staged
        except FileExistsError:
            continue
    raise OSError(errno.EEXIST, f"Unsloth: could not create a temp file in {directory}")


def _atomic_write_bytes(path, content):
    """A concurrent reader never sees a partial file; the fsync guards against truncation after a crash."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok = True)
    handle, staged = _open_new_sibling(directory, 0o666)
    try:
        with os.fdopen(handle, "wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        # os.replace carries over the temp file's mode, so copy an existing destination's mode first.
        try:
            os.chmod(staged, os.stat(path).st_mode & 0o7777)
        except OSError:
            pass
        os.replace(staged, path)
    except BaseException:
        try: os.unlink(staged)
        except OSError: pass
        raise


def _download_archive(url, dest_path):
    response = _requests_get_with_retries(url, headers = _github_auth_headers(), stream = True)
    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size = 1 << 20):
            f.write(chunk)


def _extract_archive(archive_path, extract_dir):
    real_root = os.path.realpath(extract_dir)
    def _escapes(target):
        try:
            return os.path.commonpath([real_root, target]) != real_root
        except ValueError:
            return True
    def _check(name):
        target = os.path.realpath(os.path.join(extract_dir, name))
        if _escapes(target):
            raise RuntimeError(f"Unsloth: Archive member escapes extraction dir: {name}")
        return target
    def _check_tar_member(member):
        member_target = _check(member.name)
        if member.issym() or member.islnk():
            # Hardlink targets resolve from the archive root, symlink targets from the link's own directory.
            link_base = real_root if member.islnk() else os.path.dirname(member_target)
            link_target = member.linkname if os.path.isabs(member.linkname) else os.path.join(link_base, member.linkname)
            if _escapes(os.path.realpath(link_target)):
                raise RuntimeError(f"Unsloth: Archive link escapes extraction dir: {member.name} -> {member.linkname}")
        elif not (member.isfile() or member.isdir()):
            raise RuntimeError(f"Unsloth: Unsupported archive member type: {member.name}")
    if archive_path.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                _check(member.filename)
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise RuntimeError(f"Unsloth: Archive contains an unsupported symlink: {member.filename}")
            archive.extractall(extract_dir)
    else:
        # Catches link chains the upfront pass cannot; backported to 3.8.17+ / 3.11.4+.
        tar_kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        with tarfile.open(archive_path, "r:gz") as archive:
            # Validate every member before extracting any, so no escaping symlink is written for a later one to traverse.
            members = archive.getmembers()
            for member in members: _check_tar_member(member)
            if not tar_kwargs:
                # No filter: refuse paths through this archive's own links (hardlinks can alias symlinks).
                links = {os.path.normpath(m.name.replace("\\", "/")).casefold() for m in members if m.issym() or m.islnk()}
                for member in members:
                    for path in [member.name] + ([member.linkname] if member.islnk() else []):
                        parts = path.replace("\\", "/").split("/")
                        for i in range(1, len(parts)):
                            if os.path.normpath("/".join(parts[:i])).casefold() in links:
                                raise RuntimeError(f"Unsloth: Archive member goes through a link: {path}")
            archive.extractall(extract_dir, members = members, **tar_kwargs)


def _single_extracted_root(extract_dir):
    entries = [os.path.join(extract_dir, e) for e in os.listdir(extract_dir)]
    dirs = [e for e in entries if os.path.isdir(e)]
    if len(dirs) == 1 and len(entries) == 1:
        return dirs[0]
    return extract_dir


def _place_prebuilt_binaries(extracted_root, install_folder):
    """RPATH $ORIGIN needs libs beside the binaries; ROCm's hipblaslt/ and rocblas/ must sit there too."""
    dest = os.path.join(install_folder, "build", "bin", "Release") if IS_WINDOWS else install_folder
    os.makedirs(dest, exist_ok = True)
    n_executables = 0
    lib_suffixes = (".so", ".dylib", ".dll", ".metal", ".txt", ".md", ".json")
    for entry in sorted(os.listdir(extracted_root)):
        source = os.path.join(extracted_root, entry)
        if os.path.isdir(source):
            if entry in ("hipblaslt", "rocblas"):
                shutil.copytree(source, os.path.join(dest, entry), dirs_exist_ok = True)
            continue
        target = os.path.join(dest, entry)
        shutil.copy2(source, target)
        is_lib = entry.startswith("lib") or any(s in entry for s in lib_suffixes)
        if not is_lib:
            if not IS_WINDOWS:
                os.chmod(target, 0o755)
            n_executables += 1
    if n_executables == 0:
        raise RuntimeError("Unsloth: No executables found in the prebuilt archive.")


def _fork_source_asset_name(tag):
    return f"llama.cpp-source-{tag}.tar.gz"


def _converter_source_url(tag, source_assets = None):
    """Never an upstream archive: upstream publishes no digest for it."""
    fork_source_name = _fork_source_asset_name(tag)
    if source_assets and fork_source_name in source_assets:
        return source_assets[fork_source_name]
    return LLAMA_CPP_SOURCE_TARBALL.format(tag = tag)


def _published_source_sha256(checksums, tag):
    entry = (checksums or {}).get(_fork_source_asset_name(tag))
    if not isinstance(entry, dict):
        return None
    digest = entry.get("sha256")
    return digest if isinstance(digest, str) and digest.strip() else None


def _fork_release_source_assets(tag, source_assets = None):
    assets = dict(source_assets or {})
    if _fork_source_asset_name(tag) not in assets or LLAMA_CPP_PREBUILT_SHA256_ASSET not in assets:
        try:
            release = _requests_get_with_retries(
                f"{LLAMA_CPP_PUBLISHED_RELEASES_API}/tags/{tag}", headers = _github_auth_headers(),
            ).json()
        except Exception:
            assets = _release_assets_without_api(tag)
            if assets is None: raise
        else:
            if not isinstance(release, dict) or release.get("draft"):
                raise RuntimeError(f"Unsloth: {LLAMA_CPP_FORK_REPO} has no published release {tag}.")
            assets = {a["name"]: a["browser_download_url"] for a in release.get("assets", [])}
    published = _fetch_release_json_asset(assets, LLAMA_CPP_PREBUILT_SHA256_ASSET) or {}
    artifacts = published.get("artifacts") if isinstance(published, dict) else None
    return assets, (artifacts if isinstance(artifacts, dict) else {})


def _source_imports_conversion_package(entry_content_bytes):
    """Parsed, not substring-matched, to catch every import spelling; unparseable source uses the substring."""
    try:
        tree = ast.parse(entry_content_bytes)
    except (SyntaxError, ValueError):
        return b"from conversion" in entry_content_bytes or \
               b"import conversion" in entry_content_bytes
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            # module is None for `from . import x`.
            root = (node.module or "").split(".")[0]
            if root == "conversion": return True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "conversion": return True
    return False


def _entrypoint_needs_conversion_package(converter_path):
    """A pre-split converter is a self-contained monolith that legitimately has no conversion/."""
    try:
        with open(converter_path, "rb") as f:
            return _source_imports_conversion_package(f.read())
    except OSError:
        return False


def _staged_sources_are_complete(stage_dir):
    """Also run on every cache probe, so a truncated or hand-deleted entry is re-staged."""
    for member in _CONVERTER_STAGE_REQUIRED:
        if not os.path.exists(os.path.join(stage_dir, member)):
            return False
    try:
        with open(os.path.join(stage_dir, "convert_lora_to_gguf.py"), "rb") as f: lora_source = f.read()
        ast.parse(lora_source)
    except (OSError, SyntaxError, ValueError):
        return False
    if not lora_source.strip():
        return False
    converter = os.path.join(stage_dir, "convert_hf_to_gguf.py")
    try:
        with open(converter, "rb") as f: source = f.read()
    except OSError:
        return False
    if _source_imports_conversion_package(source):
        conversion = os.path.join(stage_dir, "conversion")
        if not (os.path.isfile(os.path.join(conversion, "__init__.py")) and
                os.path.isfile(os.path.join(conversion, "base.py"))):
            return False
        # An entrypoint truncated after its conversion import would otherwise stay a cache hit forever.
        try:
            ast.parse(source)
        except (SyntaxError, ValueError):
            return False
        # A truncated file can still parse, so also require the CLI flags the patcher reads.
        return bool(_CONVERTER_ADD_ARGUMENT_RE.search(source))
    # An entrypoint truncated to nothing also lacks the import; accepting it would cache the damage forever.
    text_archs, vision_archs = _extract_archs_from_monolith_source(source)
    if not (text_archs or vision_archs):
        return False
    # A truncation that keeps a `@ModelBase.register` decorator still cannot be driven without flags.
    return bool(_CONVERTER_ADD_ARGUMENT_RE.search(source))


# The patcher matches flags with this same pattern and raises when it finds none.
_CONVERTER_ADD_ARGUMENT_RE = re.compile(rb"parser\.add_argument\(")


def _read_converter_stage_manifest(stage_dir):
    """None also when `completed` is missing, which means an earlier attempt died part-way."""
    try:
        with open(os.path.join(stage_dir, UNSLOTH_CONVERTER_STAGE_FILENAME), "r", encoding = "utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    if manifest.get("schema") != UNSLOTH_CONVERTER_STAGE_SCHEMA:
        return None
    if manifest.get("completed") is not True:
        return None
    return manifest


def _is_inside_converter_cache(directory):
    """Containment alone does not make a directory ours: see _is_converter_stage_dir."""
    if not directory: return False
    try:
        root = os.path.realpath(_converter_cache_root())
        here = os.path.realpath(directory)
    except OSError:
        return False
    return here == root or here.startswith(root + os.sep)


def _is_converter_stage_dir(directory):
    """A user's checkout can sit under the configurable cache root; only we write the stage manifest."""
    return (
        _is_inside_converter_cache(directory)
        and _read_converter_stage_manifest(directory) is not None
    )


def _converter_stage_is_usable(stage_dir, repo = None, tag = None):
    """Compare repo and tag too: sanitising can map distinct tags onto one directory."""
    manifest = _read_converter_stage_manifest(stage_dir)
    if manifest is None: return False
    if repo is not None and manifest.get("repo") != repo: return False
    if tag  is not None and manifest.get("tag")  != tag:  return False
    return _staged_sources_are_complete(stage_dir)


def _staged_converter_tag(converter_location):
    """The patched entrypoint is written beside its sources, so the stage manifest is its sibling."""
    if not converter_location:
        return None
    try:
        stage_dir = os.path.dirname(os.path.abspath(converter_location))
    except (OSError, ValueError):
        return None
    manifest = _read_converter_stage_manifest(stage_dir)
    if manifest is None:
        return None
    tag = manifest.get("tag")
    if not isinstance(tag, str) or not tag.strip():
        return None
    return tag.strip()


def _incomplete_sources_remedy(llama_cpp_dir):
    """UNSLOTH_LLAMA_CPP_SCRIPTS_DIR outranks the converter tag, so name whichever knob is in force."""
    pin = os.environ.get("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR", "").strip()
    if pin:
        try:
            pinned = os.path.abspath(os.path.expanduser(pin))
            selected = os.path.abspath(llama_cpp_dir)
            pin_chose_this = os.path.commonpath([pinned, selected]) == pinned
        except (ValueError, OSError):
            pin_chose_this = False
        if pin_chose_this:
            return (
                f"UNSLOTH_LLAMA_CPP_SCRIPTS_DIR is set to '{pin}', and it outranks "
                f"UNSLOTH_LLAMA_CPP_CONVERTER_TAG, so setting a tag will not change "
                f"this. Point it at a checkout that has convert_hf_to_gguf.py, "
                f"conversion/ and gguf-py/ together, or unset it to let Unsloth stage "
                f"a matching set itself."
            )
    return (
        "Set UNSLOTH_LLAMA_CPP_CONVERTER_TAG to a llama.cpp release tag to stage a "
        "matching set, or point UNSLOTH_LLAMA_CPP_SCRIPTS_DIR at a checkout that has "
        "convert_hf_to_gguf.py, conversion/ and gguf-py/ together."
    )


def _unsupported_arch_message(arch, converter_location):
    """Always name the remedy; only a staged converter has a manifest that identifies its revision."""
    message = (
        f"Unsloth: llama.cpp GGUF conversion does not yet support "
        f"converting model types of `{arch}`."
    )
    tag = _staged_converter_tag(converter_location)
    if tag is None:
        provenance = (
            f"The converter at `{converter_location}` came from the llama.cpp "
            f"already installed, so only the architectures that copy knows can be "
            f"converted."
        )
    else:
        provenance = (
            f"The converter, its conversion/ package and its gguf-py all came from "
            f"llama.cpp `{tag}`, so only the architectures that revision knows can "
            f"be converted."
        )
    return (
        f"{message}\n"
        f"{provenance}\n"
        f"If `{arch}` is supported by a newer llama.cpp, set "
        f"UNSLOTH_LLAMA_CPP_CONVERTER_TAG to that release tag (for example "
        f"`UNSLOTH_LLAMA_CPP_CONVERTER_TAG=\"b9999\"`) and export again, or point "
        f"UNSLOTH_LLAMA_CPP_SCRIPTS_DIR at a llama.cpp checkout that has "
        f"convert_hf_to_gguf.py, conversion/ and gguf-py/ together."
    )


def _user_pinned_llama_cpp():
    scripts_dir = os.environ.get("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR", "").strip()
    if scripts_dir and os.path.abspath(os.path.expanduser(scripts_dir)) != _internal_scripts_dir_pin:
        return True
    return any(os.environ.get(n, "").strip() for n in ("UNSLOTH_LLAMA_CPP_CONVERTER_TAG", "UNSLOTH_LLAMA_TAG"))


def _newer_converter_for(architecture, converter_location, supported_types = None):
    """Never changes the install (Unsloth Studio may run from it); the newer converter is staged separately."""
    if not architecture:
        return None
    if _converter_maps_architecture(converter_location, architecture) and (
        not supported_types or architecture in supported_types
    ):
        return None
    if _user_pinned_llama_cpp() or not _converter_staging_enabled() or not _converter_network_allowed():
        return None
    try:
        tag = _latest_converter_release_tag("")
        installed = _staged_converter_tag(converter_location) or \
            _read_prebuilt_marker(os.path.dirname(os.path.abspath(converter_location)))[1]
        if not tag or tag == installed:
            return None
        location, text_archs, vision_archs = _download_convert_hf_to_gguf(staged_tag = tag)
    except Exception as e:
        logger.warning("Unsloth: Could not get a newer GGUF converter for %s (%s).", architecture, e)
        return None
    if architecture not in (set(text_archs or ()) | set(vision_archs or ())):
        return None
    print(f"Unsloth: The installed llama.cpp cannot convert `{architecture}` yet. Using the converter of "
          f"release {tag} for this export.")
    return location, text_archs, vision_archs


def _newer_quantizer(quantizer_location):
    if (_user_pinned_llama_cpp() or _force_compile_requested()
            or not _auto_install_enabled() or not _converter_network_allowed()):
        return None
    try:
        release = _resolve_llama_cpp_release(LLAMA_CPP_PUBLISHED_RELEASES_API)
        if release is None:
            return None
        tag, assets = release
        folder = os.path.join(_converter_cache_root(), f"llama-quantize-{tag}")
        if os.path.abspath(quantizer_location).startswith(os.path.abspath(folder) + os.sep):
            return None
        try:
            return check_llama_cpp(llama_cpp_folder = folder)[0]
        except Exception:
            pass
        manifest = _fetch_release_json_asset(assets, LLAMA_CPP_PREBUILT_MANIFEST_ASSET)
        checksums = (_fetch_release_json_asset(assets, LLAMA_CPP_PREBUILT_SHA256_ASSET) or {}).get("artifacts", {})
        for name, url in _select_cpu_assets(tag, assets, manifest):
            sha256 = (checksums.get(name) or {}).get("sha256")
            if not sha256:
                continue
            print(f"Unsloth: The installed llama-quantize is too old for this model. Downloading the one of "
                  f"release {tag}.")
            return _stage_prebuilt_install(
                folder, tag, name, url, expected_sha256 = sha256, source_assets = assets, checksums = checksums,
            )[0]
    except Exception as e:
        logger.warning("Unsloth: Could not get a newer llama-quantize (%s).", e)
    return None


def _extract_converter_sources_into(tag, dest_folder, source_assets = None, archive_dir = None,
                                    checksums = None):
    """The converter subprocess executes these files, so a release publishing no sha256 is refused."""
    fork_source_name = _fork_source_asset_name(tag)
    expected_sha256 = _published_source_sha256(checksums, tag)
    if not expected_sha256:
        source_assets, checksums = _fork_release_source_assets(tag, source_assets)
        expected_sha256 = _published_source_sha256(checksums, tag)
    if not expected_sha256:
        raise RuntimeError(
            f"Unsloth: The {LLAMA_CPP_FORK_REPO} release {tag} publishes no sha256 for "
            f"{fork_source_name}, so the converter sources it holds cannot be verified."
        )
    source_url = _converter_source_url(tag, source_assets)
    scratch_parent = archive_dir or os.path.dirname(dest_folder) or "."
    with tempfile.TemporaryDirectory(dir = scratch_parent) as source_dir:
        archive_path = os.path.join(source_dir, "source.tar.gz")
        _download_archive(source_url, archive_path)
        try:
            archive_sha256 = _sha256_file(archive_path)
        except OSError:
            archive_sha256 = None
        if archive_sha256 is None:
            raise RuntimeError(
                f"Unsloth: could not read {fork_source_name} back to verify its "
                f"sha256, so the converter sources it holds are unverified."
            )
        if archive_sha256 != expected_sha256.strip().lower():
            raise RuntimeError(
                f"Unsloth: sha256 mismatch for {fork_source_name}: expected "
                f"{expected_sha256}, got {archive_sha256}"
            )
        extract_dir = os.path.join(source_dir, "extracted")
        os.makedirs(extract_dir)
        _extract_archive(archive_path, extract_dir)
        root = _single_extracted_root(extract_dir)
        converter = os.path.join(root, "convert_hf_to_gguf.py")
        lora_converter = os.path.join(root, "convert_lora_to_gguf.py")
        gguf_py = os.path.join(root, "gguf-py")
        if not (os.path.isfile(converter) and os.path.isfile(lora_converter) and os.path.isdir(gguf_py)):
            raise RuntimeError(f"Unsloth: Source tarball for {tag} is missing converter files.")
        os.makedirs(dest_folder, exist_ok = True)
        shutil.copy2(converter, os.path.join(dest_folder, "convert_hf_to_gguf.py"))
        shutil.copy2(lora_converter, os.path.join(dest_folder, "convert_lora_to_gguf.py"))
        shutil.copytree(gguf_py, os.path.join(dest_folder, "gguf-py"), dirs_exist_ok = True)
        conversion = os.path.join(root, "conversion")
        if os.path.isdir(conversion):
            shutil.copytree(conversion, os.path.join(dest_folder, "conversion"), dirs_exist_ok = True)
    return archive_sha256


def _stage_converter_sources(tag, repo = LLAMA_CPP_FORK_REPO, source_assets = None):
    """No lock: entries are keyed on an immutable tag, so whichever process publishes first wins."""
    if not tag:
        return None
    stage_dir = _converter_stage_dir(repo, tag)
    if _converter_stage_is_usable(stage_dir, repo = repo, tag = tag):
        logger.info(f"Unsloth: Using cached llama.cpp converter sources for {tag} from {stage_dir}")
        return stage_dir
    if not _converter_network_allowed():
        logger.warning(
            f"Unsloth: Offline, and no cached llama.cpp converter sources for {tag} "
            f"at {stage_dir}. Unset UNSLOTH_LLAMA_CPP_OFFLINE / UNSLOTH_OFFLINE to "
            f"stage them."
        )
        return None

    parent_dir = os.path.dirname(stage_dir) or "."
    # Own try: an unwritable cache returns None, and the main `finally` needs `staging` to be bound.
    try:
        os.makedirs(parent_dir, exist_ok = True)
        # Beside the destination so publishing is a same-filesystem move; private so cleanup is safe.
        staging = tempfile.mkdtemp(prefix = ".llama_cpp_converter_", dir = parent_dir)
    except OSError as e:
        logger.warning(
            f"Unsloth: Could not prepare the llama.cpp converter cache at {parent_dir} "
            f"({type(e).__name__}: {e}). Set UNSLOTH_LLAMA_CPP_CONVERTER_CACHE to a "
            f"writable directory to cache converter sources."
        )
        return None
    try:
        staged_sources = os.path.join(staging, "sources")
        logger.info(f"Unsloth: Staging llama.cpp converter sources for {tag} ({repo})")
        archive_sha256 = _extract_converter_sources_into(
            tag, staged_sources, source_assets = source_assets, archive_dir = staging,
        )
        if not _staged_sources_are_complete(staged_sources):
            raise RuntimeError(
                f"Unsloth: Staged llama.cpp converter sources for {tag} are incomplete."
            )
        # Written last: a reader treats a stage without this manifest as absent.
        manifest = {
            "schema"         : UNSLOTH_CONVERTER_STAGE_SCHEMA,
            "repo"           : repo,
            "tag"            : tag,
            "archive_sha256" : archive_sha256,
            "staged_at_utc"  : time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "completed"      : True,
        }
        _atomic_write_bytes(
            os.path.join(staged_sources, UNSLOTH_CONVERTER_STAGE_FILENAME),
            json.dumps(manifest, indent = 2).encode("utf-8"),
        )
        if os.path.exists(stage_dir) and not _converter_stage_is_usable(stage_dir, repo = repo, tag = tag):
            # A wreck from an interrupted publish would block its replacement forever, so move it into staging.
            try:
                if _converter_stage_is_usable(stage_dir, repo = repo, tag = tag):
                    raise _StageRepairedByAnother()
                superseded = os.path.join(staging, "superseded")
                # os.rename, not shutil.move: taking the entry must be one atomic step.
                os.rename(stage_dir, superseded)
                # Re-check after the move: we may hold a valid tree another process just published, so put it back.
                if _converter_stage_is_usable(superseded, repo = repo, tag = tag):
                    try:
                        os.rename(superseded, stage_dir)
                    except OSError:
                        # A third process published into the name; its revision matches, so ours is redundant.
                        pass
                    raise _StageRepairedByAnother()
            except _StageRepairedByAnother:
                pass
            except (OSError, shutil.Error):
                # Lost the repair race; the usability check below decides.
                pass
        if not os.path.exists(stage_dir):
            try:
                # os.rename, not shutil.move, which would silently nest the source inside an existing directory.
                os.rename(staged_sources, stage_dir)
            except OSError as exc:
                # Another process published first; same revision, so take its tree.
                if not _converter_stage_is_usable(stage_dir, repo = repo, tag = tag):
                    raise RuntimeError(
                        f"Unsloth: Could not publish llama.cpp converter sources for {tag}: {exc}"
                    ) from exc
        if not _converter_stage_is_usable(stage_dir, repo = repo, tag = tag):
            raise RuntimeError(
                f"Unsloth: Published llama.cpp converter sources for {tag} did not validate."
            )
        return stage_dir
    except Exception as e:
        logger.warning(
            f"Unsloth: Could not stage co-versioned llama.cpp converter sources "
            f"for {tag} ({type(e).__name__}: {e})."
        )
        return None
    finally:
        # Published entries are never collected, since readers hold no lock that would make that safe.
        shutil.rmtree(staging, ignore_errors = True)


def _unusable_prebuilt_marker(marker, why):
    logger.warning(
        f"Unsloth: Ignoring `{marker}` because {why}, so the GGUF converter cannot be "
        f"matched to the llama.cpp binaries installed beside it and the latest release "
        f"will be staged instead. Set UNSLOTH_LLAMA_CPP_CONVERTER_TAG to pin a revision."
    )
    return None, None


def _read_prebuilt_marker(install_folder):
    """An unusable marker is announced, since falling through abandons the match with the binaries."""
    marker = os.path.join(install_folder, UNSLOTH_PREBUILT_INFO_FILENAME)
    try:
        with open(marker, "r", encoding = "utf-8") as f:
            info = json.load(f)
    except OSError:
        return None, None
    except ValueError:
        return _unusable_prebuilt_marker(marker, "it is not valid JSON")
    if not isinstance(info, dict):
        return _unusable_prebuilt_marker(marker, "its top level is not an object")
    tag = info.get("tag")
    if not isinstance(tag, str) or not tag.strip():
        return _unusable_prebuilt_marker(marker, "it names no `tag`")
    repo = info.get("repo")
    if not isinstance(repo, str) or not repo.strip():
        # Markers have always named their repo; one that does not predates the fork.
        repo = _LEGACY_UPSTREAM_REPO
    return repo.strip(), tag.strip()


# Recorded by older installs of upstream prebuilts; read only, never fetched from.
_LEGACY_UPSTREAM_REPO = "ggml-org/llama.cpp"
_FORK_RELEASE_TAGS = {}
# A bound, not a cutoff: the scan stops at the first short page.
_FORK_RELEASE_PAGES = 100


def _upstream_tag_of(fork_tag):
    """Fork release tags are <upstream_tag>-mix-<sha>."""
    return fork_tag.split("-mix-")[0]


def _staged_fork_release_tag_for(upstream_tag):
    root = _converter_cache_root()
    try:
        entries = os.listdir(root)
    except OSError:
        return None
    best = None
    for entry in entries:
        manifest = _read_converter_stage_manifest(os.path.join(root, entry))
        if manifest is None or manifest.get("repo") != LLAMA_CPP_FORK_REPO:
            continue
        tag = manifest.get("tag")
        if not isinstance(tag, str) or _upstream_tag_of(tag) != upstream_tag:
            continue
        if not _converter_stage_is_usable(os.path.join(root, entry), repo = LLAMA_CPP_FORK_REPO, tag = tag):
            continue
        key = (str(manifest.get("staged_at_utc") or ""), tag)
        if best is None or key > best[0]:
            best = (key, tag)
    return best[1] if best else None


def _fork_release_tag_for(tag):
    """Newest published fork release built on upstream `tag`; a fork (-mix-) tag is its own answer, else None."""
    tag = (tag or "").strip()
    if not tag:
        return None
    if "-mix-" in tag:
        return tag
    if tag in _FORK_RELEASE_TAGS:
        return _FORK_RELEASE_TAGS[tag]
    if not _converter_network_allowed():
        return _staged_fork_release_tag_for(tag)
    found, newest = None, ""
    try:
        for page in range(1, _FORK_RELEASE_PAGES + 1):
            releases = _requests_get_with_retries(
                f"{LLAMA_CPP_PUBLISHED_RELEASES_API}?per_page=100&page={page}",
                headers = _github_auth_headers(),
            ).json()
            if not isinstance(releases, list) or not releases:
                break
            # GitHub does not list the releases of one build by date.
            last = None
            for release in releases:
                if not isinstance(release, dict):
                    continue
                name = release.get("tag_name")
                last = _upstream_tag_of(name) if isinstance(name, str) else None
                if last != tag or release.get("draft") or release.get("prerelease"):
                    continue
                published = str(release.get("published_at") or "")
                if found is None or published > newest:
                    found, newest = name, published
            # A build's releases sit together: once one is found, stop after a page ending on another build.
            if (found and last != tag) or len(releases) < 100:
                break
    except Exception as e:
        logger.warning("Unsloth: Could not list %s releases (%s).", LLAMA_CPP_FORK_REPO, e)
        if not found:
            try:
                found = next((t for t in _release_tags_from_feed() if _upstream_tag_of(t) == tag), None)
            except Exception:
                pass
        return found or _staged_fork_release_tag_for(tag)
    if found:
        _FORK_RELEASE_TAGS[tag] = found
    return found


_CONVERTER_RELEASE_TAGS = {}


def _latest_converter_release_tag(_llama_tag_pin):
    """Memoized per UNSLOTH_LLAMA_TAG pin, so changing the pin mid-process re-resolves."""
    if _llama_tag_pin in _CONVERTER_RELEASE_TAGS:
        return _CONVERTER_RELEASE_TAGS[_llama_tag_pin]
    release = _resolve_llama_cpp_release(LLAMA_CPP_PUBLISHED_RELEASES_API)
    if release is None:
        # Failures are not memoized: a failed lookup may only be a passing network error.
        return None
    _CONVERTER_RELEASE_TAGS[_llama_tag_pin] = release[0]
    return release[0]


_latest_converter_release_tag.cache_clear = _CONVERTER_RELEASE_TAGS.clear


def _resolve_converter_revision(llama_cpp_dir):
    """Env pin, then prebuilt marker, then latest; (None, None) means use the disk copy, or fail if a pin was set."""
    pinned = os.environ.get("UNSLOTH_LLAMA_CPP_CONVERTER_TAG", "").strip()
    if pinned:
        fork_tag = _fork_release_tag_for(pinned)
        if fork_tag is None:
            logger.warning(
                f"Unsloth: UNSLOTH_LLAMA_CPP_CONVERTER_TAG='{pinned}' matches no "
                f"{LLAMA_CPP_FORK_REPO} release (fork releases are tagged like "
                f"b11443-mix-d65395f and a plain upstream tag maps to the newest one "
                f"built on it), so no converter can be staged for it."
            )
            return None, None
        return LLAMA_CPP_FORK_REPO, fork_tag
    repo, tag = _read_prebuilt_marker(llama_cpp_dir)
    if tag:
        if repo == LLAMA_CPP_FORK_REPO:
            return LLAMA_CPP_FORK_REPO, tag
        fork_tag = _fork_release_tag_for(tag)
        if fork_tag:
            return LLAMA_CPP_FORK_REPO, fork_tag
        logger.info(
            f"Unsloth: The installed {repo} prebuilt {tag} has no matching "
            f"{LLAMA_CPP_FORK_REPO} release, so the latest fork release's converter is used."
        )
    llama_tag_pin = os.environ.get("UNSLOTH_LLAMA_TAG", "").strip()
    if not _converter_network_allowed():
        # A process switched off from the network after staging can still find its own warm cache.
        memoized = _CONVERTER_RELEASE_TAGS.get(llama_tag_pin)
        if memoized:
            return LLAMA_CPP_FORK_REPO, memoized
        return None, None
    tag = _latest_converter_release_tag(llama_tag_pin)
    if not tag:
        return None, None
    return LLAMA_CPP_FORK_REPO, tag


def _hydrate_converter_sources(tag, install_folder, source_assets = None, checksums = None):
    """Copies the same-tag converter sources, so no git checkout is needed and tensor mappings match the binaries."""
    _extract_converter_sources_into(
        tag, install_folder, source_assets = source_assets,
        archive_dir = os.path.dirname(install_folder) or ".",
        checksums = checksums,
    )


def _write_prebuilt_marker(install_folder, tag, asset_name, repo = LLAMA_CPP_FORK_REPO):
    try:
        info = {
            "source"           : f"{repo} prebuilt release",
            "repo"             : repo,
            "tag"              : tag,
            "asset"            : asset_name,
            "installed_at_utc" : time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with open(os.path.join(install_folder, UNSLOTH_PREBUILT_INFO_FILENAME), "w", encoding = "utf-8") as f:
            json.dump(info, f, indent = 2)
    except Exception as e:
        logger.warning("Unsloth: Could not write prebuilt marker (%s).", e)


def _stage_prebuilt_install(llama_cpp_folder, tag, asset_name, asset_url, expected_sha256 = None, repo = LLAMA_CPP_FORK_REPO, source_assets = None, checksums = None, require_cuda_device = False):
    """Raises on any failure; require_cuda_device means a Linux CUDA bundle must see a CUDA device."""
    parent_dir = os.path.dirname(llama_cpp_folder) or "."
    os.makedirs(parent_dir, exist_ok = True)
    # Stage next to the target so activation is a same-filesystem move.
    staging = tempfile.mkdtemp(prefix = ".llama_cpp_prebuilt_", dir = parent_dir)
    try:
        archive_path = os.path.join(staging, asset_name)
        _download_archive(asset_url, archive_path)
        if expected_sha256:
            actual = _sha256_file(archive_path)
            if actual != expected_sha256:
                raise RuntimeError(f"Unsloth: sha256 mismatch for {asset_name}: expected {expected_sha256}, got {actual}")
        extract_dir = os.path.join(staging, "extracted")
        os.makedirs(extract_dir)
        _extract_archive(archive_path, extract_dir)
        staged_install = os.path.join(staging, "install")
        os.makedirs(staged_install)
        _place_prebuilt_binaries(_single_extracted_root(extract_dir), staged_install)
        _hydrate_converter_sources(
            tag, staged_install, source_assets = source_assets, checksums = checksums,
        )
        _write_prebuilt_marker(staged_install, tag, asset_name, repo = repo)
        check_llama_cpp(llama_cpp_folder = staged_install)
        _enable_cuda_bundle(staged_install, asset_name, require_device = require_cuda_device)

        if not os.path.exists(llama_cpp_folder):
            shutil.move(staged_install, llama_cpp_folder)
        else:
            # Merge, as the user may own this tree; symlinks=True keeps _link_cuda_runtime's links as links.
            shutil.copytree(staged_install, llama_cpp_folder, dirs_exist_ok = True, symlinks = True)
        return check_llama_cpp(llama_cpp_folder = llama_cpp_folder)
    finally:
        shutil.rmtree(staging, ignore_errors = True)


def _install_llama_cpp_prebuilt(llama_cpp_folder, gpu_support = False, print_output = False):
    """Install prebuilt llama.cpp binaries plus same-tag converter sources into
    llama_cpp_folder, only ever from unslothai/llama.cpp fork releases. Tries, in
    order: the fork GPU bundle (CUDA/ROCm/Metal) when a GPU target is present, then
    the fork CPU bundle (its app-*-cpu archive also ships llama-quantize). A CPU
    request (gpu_support=False) on a Linux CUDA host tries the CUDA bundle first and
    keeps it only when its CUDA backend sees a GPU, so llama-cli -ngl offloads. Returns
    (quantizer, converter) on the first asset that installs, else None so the
    caller compiles from source as before."""
    try:
        is_darwin = platform.system() == "Darwin"
        # Each attempt carries its own checksums and source_assets, so staging verifies and hydrates from its release.
        attempts = []          # [(repo, tag, checksums, source_assets, name, url, needs_cuda), ...]
        seen = set()

        def _extend(repo, tag, checksums, source_assets, selected, needs_cuda = False):
            for asset_name, asset_url in selected:
                key = (repo, asset_name)
                if key in seen:
                    continue
                seen.add(key)
                attempts.append((repo, tag, checksums, source_assets, asset_name, asset_url, needs_cuda))

        fork_repo = LLAMA_CPP_FORK_REPO
        resolved = _resolve_llama_cpp_release(LLAMA_CPP_PUBLISHED_RELEASES_API)
        if resolved is not None:
            _PREBUILT_RESOLVED_RELEASE[os.environ.get("UNSLOTH_LLAMA_TAG", "").strip()] = resolved
            fork_tag, fork_assets = resolved
            manifest = _fetch_release_json_asset(fork_assets, LLAMA_CPP_PREBUILT_MANIFEST_ASSET)
            fork_checksums = _fetch_release_json_asset(fork_assets, LLAMA_CPP_PREBUILT_SHA256_ASSET) or {}
            fork_checksums = fork_checksums.get("artifacts", {})
            is_linux = platform.system() == "Linux"
            gpu_target = _detect_gpu_target() if (not is_darwin and (gpu_support or is_linux)) else None
            if gpu_support and (is_darwin or gpu_target is not None):
                _extend(fork_repo, fork_tag, fork_checksums, fork_assets,
                        _select_gpu_assets(fork_tag, fork_assets, manifest, target = gpu_target))
            elif is_linux and gpu_target is not None and gpu_target[0] == "cuda":
                # The CUDA bundle also ships llama-quantize, and its llama-cli can offload; kept only if it sees a GPU.
                _extend(fork_repo, fork_tag, fork_checksums, fork_assets,
                        _select_gpu_assets(fork_tag, fork_assets, manifest, target = gpu_target),
                        needs_cuda = True)
            # Skipped for an explicit GPU request, so a failed GPU prebuilt compiles a GPU build, not a CPU-only one.
            if not gpu_support:
                _extend(fork_repo, fork_tag, fork_checksums, fork_assets,
                        _select_cpu_assets(fork_tag, fork_assets, manifest))
        else:
            logger.warning(f"Unsloth: Could not resolve a {LLAMA_CPP_FORK_REPO} release - "
                           "falling back to source build.")
            return None

        if not attempts:
            logger.warning("Unsloth: No prebuilt llama.cpp bundle matches this host - "
                           "falling back to source build.")
            return None

        for repo, tag, checksums, source_assets, asset_name, asset_url, needs_cuda in attempts:
            print(f"Unsloth: Installing prebuilt llama.cpp {tag} ({asset_name}) - skipping compilation.")
            try:
                result = _stage_prebuilt_install(
                    llama_cpp_folder, tag, asset_name, asset_url,
                    expected_sha256 = (checksums.get(asset_name) or {}).get("sha256"),
                    repo = repo,
                    source_assets = source_assets,
                    checksums = checksums,
                    **({"require_cuda_device": True} if needs_cuda else {}),
                )
            except Exception as e:
                logger.warning("Unsloth: Prebuilt %s failed (%s) - trying next option.", asset_name, e)
                continue
            try:
                try_execute(_pip_install_command(check_pip(), "gguf protobuf sentencepiece mistral_common"), print_output = print_output)
            except Exception as e:
                logger.warning("Unsloth: Converter dependency install failed (%s); conversion self-heals if needed.", e)
            return result
        return None
    except Exception as e:
        logger.warning("Unsloth: Prebuilt llama.cpp install failed (%s) - falling back to source build.", e)
        return None


# Last resort of the source build when no release source can be placed.
LLAMA_CPP_FORK_GIT_URL = f"https://github.com/{LLAMA_CPP_FORK_REPO}"
# UNSLOTH_LLAMA_TAG pin -> (tag, assets), so a source build after a failed prebuilt compiles that release.
_PREBUILT_RESOLVED_RELEASE = {}


def _source_build_release():
    pin = os.environ.get("UNSLOTH_LLAMA_TAG", "").strip()
    if pin in _PREBUILT_RESOLVED_RELEASE:
        return _PREBUILT_RESOLVED_RELEASE[pin]
    return _resolve_llama_cpp_release(LLAMA_CPP_PUBLISHED_RELEASES_API)


def _install_fork_release_source(llama_cpp_folder):
    """Uses the release's source tarball: the fork's git tags mark its scripts branch, not the merged tree."""
    if os.path.exists(llama_cpp_folder):
        try:
            if os.listdir(llama_cpp_folder): return None
            os.rmdir(llama_cpp_folder)
        except OSError:
            return None
    release = _source_build_release()
    if release is None:
        return None
    tag, assets = release
    try:
        assets, checksums = _fork_release_source_assets(tag, assets)
        expected_sha256 = _published_source_sha256(checksums, tag)
        if not expected_sha256:
            raise RuntimeError(f"the release publishes no sha256 for {_fork_source_asset_name(tag)}")
        parent_dir = os.path.dirname(llama_cpp_folder) or "."
        os.makedirs(parent_dir, exist_ok = True)
        with tempfile.TemporaryDirectory(prefix = ".llama_cpp_source_", dir = parent_dir) as staging:
            archive_path = os.path.join(staging, "source.tar.gz")
            _download_archive(_converter_source_url(tag, assets), archive_path)
            actual = _sha256_file(archive_path)
            if actual != expected_sha256.strip().lower():
                raise RuntimeError(f"sha256 mismatch for {_fork_source_asset_name(tag)}: "
                                   f"expected {expected_sha256}, got {actual}")
            extract_dir = os.path.join(staging, "extracted")
            os.makedirs(extract_dir)
            _extract_archive(archive_path, extract_dir)
            root = _single_extracted_root(extract_dir)
            if not all(os.path.isdir(os.path.join(root, d)) for d in ("src", "ggml", "common")):
                raise RuntimeError(f"{_fork_source_asset_name(tag)} is not a llama.cpp source tree")
            shutil.move(root, llama_cpp_folder)
    except Exception as e:
        logger.warning(f"Unsloth: Could not use the {LLAMA_CPP_FORK_REPO} {tag} source archive ({e}); "
                       f"cloning {LLAMA_CPP_FORK_GIT_URL} instead.")
        return None
    return tag


def _force_compile_requested():
    return os.environ.get("UNSLOTH_LLAMA_FORCE_COMPILE", "0").lower() in ("1", "true", "yes", "on")


def _maybe_install_llama_cpp_prebuilt(llama_cpp_folder, gpu_support = False, print_output = False):
    """No exception ever propagates to install_llama_cpp."""
    try:
        if _force_compile_requested():
            return None
        return _install_llama_cpp_prebuilt(llama_cpp_folder, gpu_support = gpu_support, print_output = print_output)
    except Exception as e:
        logger.warning("Unsloth: Prebuilt llama.cpp path errored (%s) - falling back to source build.", e)
        return None


_CONVERTER_PYTHON_IMPORTS = ("gguf", "google.protobuf", "sentencepiece", "mistral_common")


def _ensure_converter_python_deps(print_output = False):
    def _missing(name):
        try:
            return importlib.util.find_spec(name) is None
        except (ImportError, ValueError):
            return True
    if _auto_install_enabled() and any(map(_missing, _CONVERTER_PYTHON_IMPORTS)):
        try_execute(_pip_install_command(check_pip(), "gguf protobuf sentencepiece mistral_common"), print_output = print_output)
pass


def _with_granite_layer_types_patch(install):
    """LoRA export runs convert_lora_to_gguf.py from the installed folder, without _download_convert_hf_to_gguf."""
    @functools.wraps(install)
    def wrapped(llama_cpp_folder = LLAMA_CPP_DEFAULT_DIR, *args, **kwargs):
        result = install(llama_cpp_folder, *args, **kwargs)
        _patch_granite_layer_types(llama_cpp_folder)
        _patch_old_layer_names(llama_cpp_folder)
        return result
    return wrapped
pass


@_with_granite_layer_types_patch
def install_llama_cpp(
    llama_cpp_folder = LLAMA_CPP_DEFAULT_DIR,
    llama_cpp_targets = LLAMA_CPP_TARGETS,
    print_output = False,
    gpu_support = False,
    just_clone_repo = False,
):
    # All Unsloth Zoo code licensed under LGPLv3
    quantizer = None
    converter = None

    gpu_support = "ON" if gpu_support else "OFF"

    needs_clone = False
    needs_build = False
    needs_wipe  = False

    os.makedirs(UNSLOTH_HOME, exist_ok=True)

    # Backward compatibility: a working ./llama.cpp in the CWD is used over the new default location.
    cwd_llama_cpp = os.path.join(os.getcwd(), "llama.cpp")
    if (
        llama_cpp_folder == LLAMA_CPP_DEFAULT_DIR
        and os.path.exists(cwd_llama_cpp)
        and cwd_llama_cpp != os.path.realpath(llama_cpp_folder)
    ):
        try:
            q, c = check_llama_cpp(llama_cpp_folder=cwd_llama_cpp)
            print(
                f"Unsloth: Found existing llama.cpp at `{cwd_llama_cpp}` -- using it.\n"
                f"Unsloth: Note: the default location has moved to `{LLAMA_CPP_DEFAULT_DIR}`."
            )
            return q, c
        except Exception:
            pass

    if os.path.exists(llama_cpp_folder):
        # A source checkout has src/ggml/common; a prebuilt install carries the marker file.
        required_dirs = ['src', 'ggml', 'common']
        is_source_checkout = all(os.path.isdir(os.path.join(llama_cpp_folder, d)) for d in required_dirs)
        is_prebuilt_install = os.path.isfile(os.path.join(llama_cpp_folder, UNSLOTH_PREBUILT_INFO_FILENAME))
        if not (is_source_checkout or is_prebuilt_install):
            print("Unsloth: llama.cpp repo appears corrupted (missing src/ggml/common) - will re-clone")
            # Deletion waits for the opt-out check below: a custom path may hold the user's own files.
            needs_wipe = True
            needs_clone = True
            needs_build = True
        else:
            try:
                quantizer, converter = check_llama_cpp(llama_cpp_folder=llama_cpp_folder)
                print(f"Unsloth: llama.cpp found at `{llama_cpp_folder}` -- using existing install.")
                return quantizer, converter
            except Exception:
                # just_clone_repo only needs the Python converters: no build-tool / package-manager probes.
                if (
                    just_clone_repo
                    and is_source_checkout
                    and os.path.isfile(os.path.join(llama_cpp_folder, "convert_lora_to_gguf.py"))
                ):
                    _ensure_converter_python_deps(print_output = print_output)
                    return llama_cpp_folder
                print("Unsloth: llama.cpp folder exists but binaries not found - will build")
                needs_build = True
    else:
        needs_clone = True
        needs_build = True
    pass

    # Check the opt-out before anything below: even do_we_need_sudo runs package-manager updates, maybe under sudo.
    if (needs_build or needs_clone) and not _auto_install_enabled():
        raise RuntimeError(
            "Unsloth: llama.cpp is not installed and automatic installation was declined "
            "(UNSLOTH_AUTO_INSTALL=0)!\n"\
            "Please install llama.cpp manually via https://docs.unsloth.ai/basics/troubleshooting-and-faqs#how-do-i-manually-save-to-gguf"
        )

    if needs_wipe:
        if _is_safe_to_delete(llama_cpp_folder):
            shutil.rmtree(llama_cpp_folder)
        else:
            raise RuntimeError(
                f"Unsloth: llama.cpp at `{llama_cpp_folder}` appears corrupted but is not in a safe location to delete.\n"
                f"Please manually remove or fix it."
            )

    if needs_build and not just_clone_repo:
        prebuilt = _maybe_install_llama_cpp_prebuilt(
            llama_cpp_folder,
            gpu_support = (gpu_support == "ON"),
            print_output = print_output,
        )
        if prebuilt is not None:
            return prebuilt

    print_outputs = []
    missing_packages, system_type = check_build_requirements()
    # The probe refreshes package lists (maybe elevated): only run it when something is missing.
    sudo = do_we_need_sudo(system_type) if missing_packages else False
    kwargs = {"sudo" : sudo, "print_output" : print_output, "print_outputs" : print_outputs, "system_type": system_type}

    if not missing_packages:
        if print_output: print("Unsloth: All required system packages already installed!")
    else:
        packages_to_install = " ".join(missing_packages)
        print(f"Unsloth: Missing packages: {packages_to_install}")
        print(f"Unsloth: Will attempt to install missing system packages.")
        install_package(packages_to_install, sudo, system_type = system_type)

    if needs_clone:
        parent_dir = os.path.dirname(llama_cpp_folder)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        source_tag = _install_fork_release_source(llama_cpp_folder)
        if source_tag is not None:
            print(f"Unsloth: Using the {LLAMA_CPP_FORK_REPO} {source_tag} source.")
        else:
            print(
                f"Unsloth: No {LLAMA_CPP_FORK_REPO} release could be downloaded, so its default branch is cloned and "
                f"built instead. That branch can be older than the releases: exporting a new model may fail with "
                f"'Model ... is not supported'. If it does, check the connection to github.com or set GH_TOKEN, "
                f"move `{llama_cpp_folder}` away and export again."
            )
            print(f"Unsloth: Cloning {LLAMA_CPP_FORK_REPO}...")
            quoted_folder = shlex.quote(llama_cpp_folder) if not IS_WINDOWS else f'"{llama_cpp_folder}"'
            try_execute_with_auto_install(
                f"git clone {LLAMA_CPP_FORK_GIT_URL} {quoted_folder}",
                **kwargs
            )
    pass

    pip = check_pip()

    try_execute(_pip_install_command(pip, "gguf protobuf sentencepiece mistral_common"), **kwargs)
    if just_clone_repo: return llama_cpp_folder

    if needs_build:
        print("Unsloth: Building llama.cpp - please wait 1 to 3 minutes")
    if gpu_support == "ON":
        print("Unsloth: Building llama.cpp with GPU support")

    build_success = False
    build_errors = []

    # Leave one CPU free on Colab / Kaggle to conserve memory.
    cpu_count = psutil.cpu_count() or 1
    if IS_COLAB_ENVIRONMENT or IS_KAGGLE_ENVIRONMENT:
        cpu_count = cpu_count - 1
        cpu_count = max(cpu_count, 1)

    if IS_WINDOWS:
        # Keep aligned with the setup.ps1 Phase 4 build logic.
        try:
            build_dir = os.path.join(llama_cpp_folder, "build")

            cmake_generator, vs_install_path = _find_visual_studio()

            if not cmake_generator:
                raise RuntimeError(
                    "Unsloth: Visual Studio Build Tools not found.\n"
                    "Install via: winget install Microsoft.VisualStudio.2022.BuildTools "
                    '--override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive --wait"'
                )

            cmake_args = [
                "cmake", "-S", llama_cpp_folder, "-B", build_dir,
                "-G", cmake_generator,
                "-Wno-dev",
                "-DBUILD_SHARED_LIBS=OFF",
                *_gpu_cmake_flags(gpu_support),
            ]
            if vs_install_path:
                cmake_args.append(f"-DCMAKE_GENERATOR_INSTANCE={vs_install_path}")

            # OpenSSL enables HTTPS for llama-server.
            openssl_root = _find_openssl_root()
            if openssl_root:
                cmake_args.extend([
                    f"-DOPENSSL_ROOT_DIR={openssl_root}",
                    "-DLLAMA_OPENSSL=ON",  # Defined in common/CMakeLists.txt
                ])

            build_cmd = [
                "cmake", "--build", build_dir, "--config", "Release",
                f"-j{cpu_count}", "--target",
            ] + list(llama_cpp_targets)

            no_ui_flags = _llama_cpp_no_ui_flags(llama_cpp_folder)
            no_ui = _llama_cpp_no_ui_requested()
            if no_ui: _llama_cpp_no_ui_notice(_llama_cpp_no_ui_reason(), no_ui_flags)
            while True:
                configure_args = cmake_args + (no_ui_flags if no_ui else [])
                try:
                    if os.path.exists(build_dir):
                        shutil.rmtree(build_dir)

                    if print_output:
                        print(f"Unsloth: cmake configure with {cmake_generator}")
                        print(f"Unsloth: cmake args: {' '.join(configure_args)}")

                    result = subprocess.run(configure_args, capture_output=True, text=True, encoding="utf-8", errors="replace")
                    if result.returncode != 0:
                        raise RuntimeError(
                            f"cmake configure failed (exit {result.returncode}):\n"
                            f"{result.stdout}\n{result.stderr}"
                        )

                    if print_output: print("Unsloth: Building llama.cpp (this may take several minutes)...")

                    result = subprocess.run(build_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
                    if result.returncode != 0:
                        raise RuntimeError(
                            f"cmake build failed (exit {result.returncode}):\n"
                            f"{result.stdout}\n{result.stderr}"
                        )
                    break
                except RuntimeError as e:
                    if no_ui or not _is_llama_cpp_ui_failure(str(e)): raise
                    build_errors.append(f"Windows cmake build with web UI failed: {str(e)}")
                    no_ui = True
                    _llama_cpp_no_ui_notice("llama.cpp web UI asset download failed; retrying the build once without it", no_ui_flags)

            # On Windows, binaries stay in build/bin/Release/ — no copy needed
            build_success = True
            if print_output: print("Unsloth: Successfully built with cmake (Visual Studio)")

        except Exception as e:
            build_errors.append(f"Windows cmake build failed: {str(e)}")

    else:
        # Modern llama.cpp Makefiles are CMake migration stubs, so make is skipped there (unslothai/unsloth#5832).
        try_make = not _is_cmake_only_llama_cpp(llama_cpp_folder)
        if try_make:
            try:
                if print_output: print("Trying to build with make...")
                try_execute("make clean", cwd = llama_cpp_folder, **kwargs)
                try_execute(f"make all -j{cpu_count}", cwd = llama_cpp_folder, **kwargs)
                build_success = True
                print("Successfully built with make")
            except Exception as e:
                build_errors.append(f"Make failed: {str(e)}")
                if print_output: print(f"Make failed, trying cmake...")
        elif print_output:
            print("CMake-only llama.cpp checkout detected; skipping make...")
        if not build_success:
            try:
                try_execute(f"rm -rf build", cwd = llama_cpp_folder, **kwargs)

                # Single-config generators ignore `--config Release`, so without CMAKE_BUILD_TYPE the build is unoptimized.
                cmake_configure = (
                    "cmake . -B build "
                    "-DCMAKE_BUILD_TYPE=Release "
                    "-DBUILD_SHARED_LIBS=OFF "
                    + " ".join(shlex.quote(flag) for flag in _gpu_cmake_flags(gpu_support))
                )

                # Detect OpenMP library path (fixes GOMP linker errors)
                gomp_path = _find_lib_path('libgomp.so')
                if gomp_path:
                    cmake_configure += (
                        f" -DOpenMP_C_LIB_NAMES=gomp"
                        f" -DOpenMP_CXX_LIB_NAMES=gomp"
                        f" -DOpenMP_gomp_LIBRARY={gomp_path}"
                    )

                ssl_path = _find_lib_path('libssl.so')
                crypto_path = _find_lib_path('libcrypto.so')
                if ssl_path and crypto_path:
                    cmake_configure += (
                        f" -DOPENSSL_ROOT_DIR=/usr"
                        f" -DOPENSSL_SSL_LIBRARY={ssl_path}"
                        f" -DOPENSSL_CRYPTO_LIBRARY={crypto_path}"
                    )

                no_ui_flags = _llama_cpp_no_ui_flags(llama_cpp_folder)
                no_ui = _llama_cpp_no_ui_requested()
                if no_ui: _llama_cpp_no_ui_notice(_llama_cpp_no_ui_reason(), no_ui_flags)
                while True:
                    try:
                        if no_ui:
                            try_execute(f"rm -rf build", cwd = llama_cpp_folder, **kwargs)
                        # LLAMA_CURL is deprecated upstream (ggml-org/llama.cpp#18791), so deprecation warnings are ignored.
                        try_execute(
                            cmake_configure + ("".join(" " + flag for flag in no_ui_flags) if no_ui else ""),
                            cwd = llama_cpp_folder,
                            ignore_deprecation = True,
                            **kwargs
                        )
                        try_execute(
                            f"cmake --build build --config Release "\
                            f"-j{cpu_count} --clean-first --target "\
                            f"{' '.join(llama_cpp_targets)}",
                            cwd = llama_cpp_folder,
                            # Compiler `... is deprecated` warnings are not failures (unsloth#5832).
                            ignore_deprecation = True,
                            **kwargs
                        )
                        break
                    except RuntimeError as e:
                        if no_ui or not _is_llama_cpp_ui_failure(str(e)): raise
                        build_errors.append(f"CMake build with web UI failed: {str(e)}")
                        no_ui = True
                        _llama_cpp_no_ui_notice("llama.cpp web UI asset download failed; retrying the build once without it", no_ui_flags)
                # Remove the target binaries first: symlinks into build/bin/ cause "same file" errors.
                try_execute(
                    "rm -f " + " ".join(llama_cpp_targets) + " && cp build/bin/llama-* .",
                    cwd = llama_cpp_folder,
                    **kwargs
                )
                build_success = True
                try_execute(f"rm -rf build", cwd = llama_cpp_folder, **kwargs)
                if print_output: print("Successfully built with cmake")
            except Exception as e:
                build_errors.append(f"CMake failed: {str(e)}")

    if not build_success:
        error_msg = "=== Unsloth: FAILED building llama.cpp ===\n"
        error_msg += "\n".join(build_errors)
        error_msg += "\n=== Full output log: ===\n"
        error_msg += "".join(print_outputs)
        raise RuntimeError(error_msg)

    try:
        quantizer, converter = check_llama_cpp(llama_cpp_folder)
        print(f"Unsloth: Successfully installed llama.cpp!")
        return quantizer, converter
    except Exception as e:
        raise RuntimeError(
            f"Build appeared to succeed but can't find binaries: {str(e)}\n"
            f"Check the {llama_cpp_folder} directory for compiled binaries."
        )
pass


def _extract_archs_from_monolith_source(source_bytes):
    """Parsed, not imported: the file is downloaded at runtime, so importing it would execute its contents."""
    try:
        tree = ast.parse(source_bytes)
    except Exception:
        return set(), set()

    text_archs   = set()
    vision_archs = set()

    def _is_register_call(node):
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "register"
            and isinstance(node.func.value, ast.Name)
        )

    def _base_names(class_node):
        names = []
        for base in class_node.bases:
            if   isinstance(base, ast.Attribute): names.append(base.attr)
            elif isinstance(base, ast.Name):      names.append(base.id)
        return names

    # class -> bases, so a class two hops below MmprojModel still counts as vision.
    class_bases = {
        node.name : _base_names(node)
        for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
    }

    def _inherits_mmproj(class_name, _seen = None):
        if _seen is None: _seen = set()
        if class_name in _seen: return False
        _seen.add(class_name)
        for base in class_bases.get(class_name, []):
            if base.lower() in ("mmprojmodel", "visionmodel"): return True
            if _inherits_mmproj(base, _seen): return True
        return False

    def _is_mmproj(class_node, call_node):
        for keyword in call_node.keywords:
            if keyword.arg != "model_type": continue
            value = keyword.value
            name = None
            if isinstance(value, ast.Attribute): name = value.attr
            elif isinstance(value, ast.Name): name = value.id
            elif isinstance(value, ast.Constant) and isinstance(value.value, str):
                name = value.value
            # An explicit model_type wins over the base classes.
            if name is not None: return "mmproj" in name.lower()
        return _inherits_mmproj(class_node.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef): continue
        for decorator in node.decorator_list:
            if not _is_register_call(decorator): continue
            names = [
                arg.value for arg in decorator.args
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            ]
            if not names: continue
            if _is_mmproj(node, decorator): vision_archs.update(names)
            else: text_archs.update(names)

    # A converter may seed `_model_classes` literally instead of decorating.
    def _bucket_for(key_node):
        name = None
        if   isinstance(key_node, ast.Attribute): name = key_node.attr
        elif isinstance(key_node, ast.Name):      name = key_node.id
        elif isinstance(key_node, ast.Constant) and isinstance(key_node.value, str):
            name = key_node.value
        if name is None: return None
        return vision_archs if "mmproj" in name.lower() else text_archs

    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else \
                  [node.target] if isinstance(node, ast.AnnAssign) else []
        named = any(
            (isinstance(t, ast.Name) and t.id == "_model_classes") or
            (isinstance(t, ast.Attribute) and t.attr == "_model_classes")
            for t in targets
        )
        if not named or not isinstance(node.value, ast.Dict): continue
        for key, value in zip(node.value.keys, node.value.values):
            bucket = _bucket_for(key)
            if bucket is None or not isinstance(value, ast.Dict): continue
            bucket.update(
                k.value for k in value.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
            )
    return text_archs, vision_archs
pass


_UNSLOTH_BRANDING_MARKER = b"# UNSLOTH_BRANDING_APPLIED"

# Idempotency marker for the monolith branding patch, which adds no marker comment of its own.
_UNSLOTH_BRANDING_LINE = b"self.metadata.quantized_by = 'Unsloth'"

_GGUF_GUARD_LINE = b"except AttributeError: gguf."
# Anchored on the except half, since `try: gguf.X` also matches the reference scan.
_GGUF_GUARD_PATTERN = re.compile(rb"except AttributeError: gguf\.([\.A-Z_0-9]{3,}) = None")
# Strips previous guards before the reference scan, which would otherwise re-guard every name.
_GGUF_GUARD_BLOCK_PATTERN = re.compile(
    rb"try: gguf\.[\.A-Z_0-9]{3,}\r?\n?except AttributeError: gguf\.[\.A-Z_0-9]{3,} = None\r?\n?"
)
_BRANDING_PATTERN = re.compile(
    rb"(self\.metadata \= gguf\.Metadata\.load\(.+?\))([\n\r]+([\s\t]{4,}))",
    flags = re.MULTILINE,
)


def _get_llama_cpp_dir(local_script_info):
    if local_script_info is not None:
        return os.path.dirname(local_script_info[0])
    return LLAMA_CPP_DEFAULT_DIR
pass


# Must stay above the size of llama.cpp's conversion/ package, or strict mode refuses every export.
MAX_CONVERSION_PACKAGE_FILES = 256
# Caps traversal, since empty directories never count towards the file cap.
MAX_CONVERSION_PACKAGE_ENTRIES = 4096
# Bounds how many locations get the per-location budgets.
MAX_SCAN_LOCATIONS = 64

# Skip this generated file by exact name, only in the folder it is written to: a prefix could hide a module.
GENERATED_CONVERTER_NAME = "unsloth_convert_hf_to_gguf.py"

# Bounds memory: a module past MAX_MODULE_BYTES is not read whole.
MAX_MODULE_BYTES = 8 * 1024 * 1024
MODULE_READ_CHUNK = 1024 * 1024

# gguf-py comes from the same unverified tarball and is put on sys.path, so it is scanned too.
IMPORTED_PACKAGE_SUBDIRS = ("conversion", "gguf-py/gguf")

# Directories on the converter's sys.path: anything directly under either is importable by name.
IMPORT_ROOTS = (".", "gguf-py")
# Only in these packages is a native file a Python module rather than a prebuilt bundle's runtime library.
NAMED_IMPORT_PACKAGES = frozenset(IMPORTED_PACKAGE_SUBDIRS)

# gguf-py's command line tools: a finding counts only if something the converter runs can load it.
GGUF_TOOLS_PREFIX = "scripts/"
# Always count: Unsloth's decision model export imports gguf_new_metadata, which runs __init__.py too.
GGUF_TOOLS_UNSLOTH_IMPORTS = frozenset(("__init__.py", "gguf_new_metadata.py"))
# Names that run or import code picked by a value, which could be any file unless the value is readable.
CODE_LOADER_NAMES = frozenset((
    "__import__", "import_module", "spec_from_file_location", "SourceFileLoader",
    "exec_module", "load_module", "runpy", "pkgutil", "imp",
    "exec", "eval", "compile", "builtins", "__builtins__",
    "__path__", "_gcd_import", "get_code", "marshal", "pydoc", "runsource", "subprocess",
))

# Python executes these but a source scan cannot read them.
NATIVE_MODULE_SUFFIXES = (".so", ".pyd", ".dll", ".dylib")
BYTECODE_SUFFIXES = (".pyc", ".pyo")
COLLECTED_MODULE_SUFFIXES = (".py",) + BYTECODE_SUFFIXES + NATIVE_MODULE_SUFFIXES


def _purge_regenerable_bytecode(
    package_dir, entry_limit = None, recursive = True, boundary = None,
):
    """Delete caches that have a source: CPython never checks that a .pyc was compiled from the .py beside it."""
    stuck = []
    entries = 0
    pending = [package_dir]
    seen_directories = set()
    while pending:
        root = pending.pop()
        identity = _directory_identity(root)
        if identity is not None:
            if identity in seen_directories:
                continue
            seen_directories.add(identity)
        try:
            with os.scandir(root) as scanner:
                for entry in scanner:
                    entries += 1
                    if entry_limit is not None and entries >= entry_limit:
                        return stuck
                    try:
                        if entry.is_dir():
                            # A symlink to an unrelated directory must not have its caches deleted.
                            if not _stays_within(boundary or package_dir, entry.path):
                                continue
                            if recursive:
                                pending.append(entry.path)
                            elif entry.name == "__pycache__" and root == package_dir:
                                pending.append(entry.path)
                            continue
                    except OSError:
                        continue
                    name = entry.name
                    if os.path.splitext(name)[1].lower() not in BYTECODE_SUFFIXES:
                        continue
                    if not _has_a_source(root, name):
                        continue        # sourceless: reported, not removed
                    try:
                        os.remove(entry.path)
                    except OSError:
                        stuck.append(
                            os.path.relpath(entry.path, package_dir).replace(os.sep, "/")
                        )
        except OSError:
            continue
    return stuck


ScanLocation = collections.namedtuple("ScanLocation", "label path recursive natives skip")
ScanPlan = collections.namedtuple("ScanPlan", "locations truncated")


def _imported_top_level_names(directory, only = None, recursive = False):
    """Returns None when nothing could be parsed: the caller must then not narrow the scan."""
    names, parsed_any, read = set(), False, 0
    pending = [directory]
    seen = set()
    # One budget for the whole traversal: per directory, a tree of empty directories would be walked in full.
    examined = 0
    while pending and read < MAX_CONVERSION_PACKAGE_FILES:
        if examined > MAX_CONVERSION_PACKAGE_ENTRIES:
            # Stops the queue from draining; the check inside the scandir loop is the actual bound.
            break
        current = pending.pop()
        identity = _directory_identity(current)
        if identity is not None:
            if identity in seen:
                continue
            seen.add(identity)
        try:
            with os.scandir(current) as scanner:
                for entry in scanner:
                    # Iterated lazily: millions of entries in one directory would otherwise exhaust memory.
                    examined += 1
                    if examined > MAX_CONVERSION_PACKAGE_ENTRIES:
                        break
                    if read >= MAX_CONVERSION_PACKAGE_FILES:
                        break
                    try:
                        if recursive and entry.is_dir():
                            if entry.name != "__pycache__":
                                pending.append(entry.path)
                            continue
                    except OSError:
                        continue
                    if not entry.name.endswith(".py"):
                        continue
                    if only is not None and entry.name not in only:
                        continue
                    read += 1
                    try:
                        with open(entry.path, "rb") as handle:
                            source = handle.read(MAX_MODULE_BYTES)
                        tree = ast.parse(source, entry.path)
                    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
                        continue
                    parsed_any = True
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            names.update(alias.name.split(".")[0] for alias in node.names)
                        elif (
                            isinstance(node, ast.ImportFrom)
                            and node.module and not node.level
                        ):
                            names.add(node.module.split(".")[0])
        except OSError:
            continue
    return None if not parsed_any else names


def _scanned_locations(llama_cpp_dir):
    """Import roots are walked without recursion: the rest of the checkout would cross every budget."""
    if not llama_cpp_dir or not os.path.isdir(llama_cpp_dir):
        return ScanPlan([], False)

    def _path_of(label):
        return llama_cpp_dir if label == "." else os.path.join(llama_cpp_dir, *label.split("/"))

    locations, truncated = [], False
    root_labels = [label for label in IMPORT_ROOTS if os.path.isdir(_path_of(label))]
    # Seed from the packages too: an unparseable entrypoint alone yields nothing at all, which widens the scan.
    seeds = [(llama_cpp_dir, LLAMA_CPP_CONVERTER_FILENAMES + (GENERATED_CONVERTER_NAME,))]
    seeds += [
        (_path_of(label), None) for label in IMPORTED_PACKAGE_SUBDIRS
        if os.path.isdir(_path_of(label))
    ]
    imported_names = set()
    unreadable = True
    walked = set()
    for path, only in seeds:
        # Remember walked packages so their imports are not parsed twice.
        recursive = only is None
        found = _imported_top_level_names(path, only = only, recursive = recursive)
        if recursive:
            walked.add(os.path.realpath(path))
        if found is None:
            continue
        unreadable = False
        imported_names |= found
    if unreadable:
        # Nothing could be parsed, so every directory is a candidate again.
        imported_names = None
    for label in root_labels:
        locations.append(
            ScanLocation(
                label,
                _path_of(label),
                False,
                False,
                (GENERATED_CONVERTER_NAME,) if label == "." else (),
            )
        )
    # Collected first, then filtered in passes: a directory admitted late can import one passed over early.
    candidates = []
    for label in root_labels:
        try:
            with os.scandir(_path_of(label)) as scanner:
                examined = 0
                for entry in scanner:
                    # Counted as they arrive, so a huge root cannot exhaust memory before the cap applies.
                    examined += 1
                    if examined > MAX_CONVERSION_PACKAGE_ENTRIES:
                        truncated = True
                        break
                    child = entry.name if label == "." else f"{label}/{entry.name}"
                    if child in root_labels or entry.name == "__pycache__":
                        continue
                    try:
                        if not entry.is_dir():
                            continue
                    except OSError:
                        continue
                    candidates.append((child, entry.name, entry.path))
        except OSError:
            continue

    # Match by imported name: a directory beside the converter shadows the real package, as sys.path[0] wins.
    taken = set()
    progressed = True
    while progressed and not truncated:
        progressed = False
        for child, name, path in candidates:
            if child in taken:
                continue
            if child not in NAMED_IMPORT_PACKAGES and (
                imported_names is not None and name not in imported_names
            ):
                continue
            taken.add(child)
            progressed = True
            locations.append(
                ScanLocation(child, path, True, child in NAMED_IMPORT_PACKAGES, ())
            )
            if imported_names is not None and os.path.realpath(path) not in walked:
                walked.add(os.path.realpath(path))
                reached = _imported_top_level_names(path, recursive = True)
                if reached:
                    imported_names |= reached
            if len(locations) > MAX_SCAN_LOCATIONS:
                # One past the cap, then trim: exactly MAX_SCAN_LOCATIONS directories is not truncated.
                truncated = True
                locations = locations[:MAX_SCAN_LOCATIONS]
                break
    return ScanPlan(locations, truncated)


def _may_load(source, words):
    """Whether `source` names one of `words`, or loads code whose name cannot be read."""
    tree, readable = ast.parse(source), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args:
            called = getattr(node.func, "id", getattr(node.func, "attr", None))
            target = node.args[0]
            if called in ("__import__", "import_module"):
                # conversion/__init__.py picks its model module with __import__(f"conversion.{name}").
                if isinstance(target, ast.JoinedStr) and target.values:
                    head = getattr(target.values[0], "value", None)
                    known = isinstance(head, str) and head.startswith("conversion.")
                else:
                    known = isinstance(getattr(target, "value", None), str)
                if known:
                    readable.add(id(node.func))         # walked after its call
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            text = node.value
            if isinstance(text, bytes):
                text = text.decode("latin-1")
        elif isinstance(node, ast.Name):
            text = node.id
        elif isinstance(node, ast.Attribute):
            text = "" if node.attr in ("eval", "compile") else node.attr     # model.eval(), re.compile()
        elif isinstance(node, ast.alias):
            text = node.name
        elif isinstance(node, ast.ImportFrom):
            text = node.module or ""
        else:
            continue
        if text in CODE_LOADER_NAMES and id(node) not in readable:
            return True
        text = text.lower()
        if any(word in text for word in words):
            return True
    return False


def _is_gguf_tool(name):
    """Whether a path relative to gguf-py/gguf is a command line tool Unsloth never imports."""
    tool = name[len(GGUF_TOOLS_PREFIX):]
    return (
        name.startswith(GGUF_TOOLS_PREFIX) and "/" not in tool and name.isascii()
        and tool not in GGUF_TOOLS_UNSLOTH_IMPORTS
    )


def _unreachable_gguf_tools(plan, entrypoint = None):
    """gguf/scripts files nothing the converter runs can load; empty if anything is unread or loads a computed name."""
    if plan.truncated:
        return frozenset()
    tools, sources = [], [] if entrypoint is None else [entrypoint]
    for location in plan.locations:
        walk = _conversion_package_modules(
            location.path,
            file_limit = MAX_CONVERSION_PACKAGE_FILES + 1,
            entry_limit = MAX_CONVERSION_PACKAGE_ENTRIES + 1,
            recursive = location.recursive,
            skip_names = location.skip,
        )
        if not walk.complete or _unscannable_modules(
            location.path, walk.names, natives = location.natives,
        ):
            return frozenset()
        for name in walk.names:
            if not name.lower().endswith(".py"):
                continue
            if location.label == "gguf-py/gguf" and _is_gguf_tool(name):
                tools.append(name)
            else:
                sources.append(os.path.join(location.path, *name.split("/")))
    words = {GGUF_TOOLS_PREFIX.rstrip("/")}
    words.update(name[len(GGUF_TOOLS_PREFIX):-len(".py")].lower() for name in tools)
    try:
        for source in sources:
            if isinstance(source, str):
                with open(source, "rb") as handle:
                    source = handle.read(MAX_MODULE_BYTES + 1)
            if len(source) > MAX_MODULE_BYTES or _may_load(source, words):
                return frozenset()
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
        return frozenset()
    return frozenset(tools)


def _purge_imported_package_bytecode(llama_cpp_dir, is_local_copy = False):
    """Call before the patcher cache lookup, or a .pyc added after a clean export in the same process still runs."""
    if not llama_cpp_dir:
        return ()
    if scan_is_disabled():
        # The opt-out must not delete files inside a checkout the user pinned.
        return ()
    if is_local_copy:
        # A pinned local copy is reported but never rewritten.
        return ()
    stuck = []
    for location in _scanned_locations(llama_cpp_dir).locations:
        stuck.extend(
            f"{location.label}/{name}"
            for name in _purge_regenerable_bytecode(
                location.path,
                entry_limit = MAX_CONVERSION_PACKAGE_ENTRIES + 1,
                recursive = location.recursive,
                # The checkout, not this location: a symlinked location would let a linked tree's caches be deleted.
                boundary = llama_cpp_dir,
            )
        )
    return tuple(sorted(stuck))


def _bytecode_matches_its_source(cache_path, source_path):
    """CPython checks only the cache header, never that the bytecode came from the source, so compile and compare."""
    try:
        with open(cache_path, "rb") as handle:
            cached = handle.read(MAX_MODULE_BYTES + 1)
        with open(source_path, "rb") as handle:
            source = handle.read(MAX_MODULE_BYTES + 1)
    except OSError:
        return False
    if len(cached) <= 16:
        return False
    if cached[:4] != importlib.util.MAGIC_NUMBER:
        # This interpreter never loads bytecode built by a different Python, so it is not reported.
        return True
    payload = cached[16:]
    try:
        # Without dont_inherit, the calling code's future flags make every cache read as a mismatch.
        code = compile(source, source_path, "exec", dont_inherit = True)
        if payload == marshal.dumps(code):
            return True
        # marshal sets FLAG_REF on the outermost object only when its refcount is above one, so retry without a ref.
        del code
        return payload == marshal.dumps(
            compile(source, source_path, "exec", dont_inherit = True)
        )
    except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
        return False


def _stays_within(root, path):
    try:
        resolved_root = os.path.realpath(root)
        resolved = os.path.realpath(path)
    except OSError:
        return False
    return (
        resolved == resolved_root
        or resolved.startswith(resolved_root.rstrip(os.sep) + os.sep)
    )


def _source_beside(root, name):
    """The .py this cache would be rebuilt from, or None when there is none."""
    if os.path.basename(root) == "__pycache__":
        candidate = os.path.join(os.path.dirname(root), name.split(".")[0] + ".py")
    else:
        suffix = os.path.splitext(name)[1]
        candidate = os.path.join(root, name[: -len(suffix)] + ".py")
    return candidate if os.path.isfile(candidate) else None


def _has_a_source(root, name):
    return _source_beside(root, name) is not None


def _counts_as_a_module(root, name, purged = True, verify = True):
    """Caches of an already counted .py must not count, or ordinary exports would cross the file cap."""
    suffix = os.path.splitext(name)[1].lower()
    if suffix == ".py" or suffix in NATIVE_MODULE_SUFFIXES:
        return True
    if suffix not in BYTECODE_SUFFIXES:
        return False
    source = _source_beside(root, name)
    if source is None:
        if os.path.basename(root) == "__pycache__":
            # CPython loads a sourceless cache only from the package directory itself, never from __pycache__.
            return False
        return True                 # nothing could rebuild it: reported
    if purged:
        return False                # deleted before the converter runs
    if not verify:
        # The cache key asks a different question: whether anything executable changed, so skip the costly compile.
        return True
    # Left in place, so it is what executes: report it only when it disagrees with the scanned source.
    return not _bytecode_matches_its_source(os.path.join(root, name), source)


def _unscannable_modules(package_dir, names, natives = True):
    found = []
    for name in names:
        suffix = os.path.splitext(name)[1].lower()
        if suffix in NATIVE_MODULE_SUFFIXES:
            if natives:
                found.append(name)
        elif suffix in BYTECODE_SUFFIXES:
            found.append(name)
    return found


def _conversion_sibling_info(llama_cpp_dir, is_local_copy = False):
    """Keys every module the scan covers: one left out could change and run without a rescan."""
    # With the scan off, (mtime, size) still changes on a re-pull.
    _scan_off = scan_is_disabled()

    def _identity(p):
        if _scan_off:
            try:
                stat = os.stat(p)
                return (p, stat.st_size, stat.st_mtime_ns)
            except OSError:
                return (p, -1, 0)
        # Hash the bytes: same-sized content under a preserved mtime would otherwise skip the rescan.
        try:
            size = os.path.getsize(p)
            digest = hashlib.sha256()
            read = 0
            with open(p, "rb") as handle:
                while read < MAX_MODULE_BYTES:
                    chunk = handle.read(min(MODULE_READ_CHUNK, MAX_MODULE_BYTES - read))
                    if not chunk:
                        break
                    digest.update(chunk)
                    read += len(chunk)
            # The size covers changes in length past the hashed prefix.
            return (p, size, digest.hexdigest())
        except OSError:
            return (p, -1, "")
    header, entries = [], []
    found_any = False
    for location in _scanned_locations(llama_cpp_dir).locations:
        subdir, package_dir, recursive = location.label, location.path, location.recursive
        found_any = True
        walk = _conversion_package_modules(
            package_dir,
            file_limit = MAX_CONVERSION_PACKAGE_FILES + 1,
            entry_limit = MAX_CONVERSION_PACKAGE_ENTRIES + 1,
            recursive = recursive,
            skip_names = location.skip,
            # A pin's caches run in the subprocess, so they are keyed, but verifying them on every export is too costly.
            purged = not is_local_copy,
            verify = False,
        )
        names = walk.names if walk.names is not None else ["__init__.py", "base.py"]
        # A directory becoming readable or unreadable changes what the scan can say, so it must re-run.
        header.append((subdir, len(names), walk.complete, walk.unreadable))
        entries.extend(
            _identity(os.path.join(package_dir, *name.split("/")))
            for name in names[:MAX_CONVERSION_PACKAGE_FILES]
        )
    if not found_any:
        return None
    # Keep the header one element: callers read per-module entries as info[1:].
    return (tuple(header),) + tuple(entries)
pass


class _StageRepairedByAnother(Exception):
    """Another process published a valid entry while we were about to clear ours."""


class _ConverterSourcesIncomplete(RuntimeError):
    """Its own type so the patcher's broad `except Exception` can re-raise the message unchanged."""


def _detect_converter_layout(entry_content_bytes, llama_cpp_dir):
    """'incomplete' means the entrypoint imports conversion/ but the package is not on disk."""
    try:
        if not _source_imports_conversion_package(entry_content_bytes):
            return "monolith"
        init_py = os.path.join(llama_cpp_dir, "conversion", "__init__.py")
        base_py = os.path.join(llama_cpp_dir, "conversion", "base.py")
        if os.path.isfile(init_py) and os.path.isfile(base_py):
            return "package"
        return "incomplete"
    except Exception:
        # Best-effort: fall back to monolith so the legacy regex patches still run.
        return "monolith"
pass


def _converter_dir_is_incomplete(llama_cpp_dir):
    """Positive evidence only: a directory with no converter is empty, not incomplete."""
    for filename in LLAMA_CPP_CONVERTER_FILENAMES:
        entry = os.path.join(llama_cpp_dir, filename)
        try:
            with open(entry, "rb") as f:
                content = f.read()
        except OSError:
            continue
        if _detect_converter_layout(content, llama_cpp_dir) == "incomplete":
            return True
    return False


def _extract_dict_keys_from_conversion_init(conv_init_path, dict_name):
    """Parsed because ModelBase._model_classes is empty until load_all_models() runs."""
    try:
        with open(conv_init_path, "rb") as f:
            tree = ast.parse(f.read())
    except Exception:
        return set()
    keys = set()
    def _harvest(value):
        if isinstance(value, ast.Dict):
            for k in value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    keys.add(k.value)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == dict_name:
                    _harvest(node.value)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == dict_name:
                _harvest(node.value)
    return keys
pass


def _dominant_newline(content):
    """The patches insert whole lines, so a CRLF checkout must stay CRLF."""
    # All Unsloth Zoo code licensed under LGPLv3
    crlf = content.count(b"\r\n")
    if crlf == 0: return b"\n"
    return b"\r\n" if crlf >= (content.count(b"\n") - crlf) else b"\n"
pass


def _apply_branding_patch_to_base(conv_base_path):
    try:
        with open(conv_base_path, "rb") as f:
            content = f.read()
    except OSError:
        return "pattern-missing"
    if _UNSLOTH_BRANDING_MARKER in content:
        return "already-applied"

    eol = _dominant_newline(content)

    def _replace(match):
        load_call = match.group(1)
        suffix    = match.group(2)   # already starts with newline + indent
        indent    = match.group(3)
        return (
            load_call + eol
            + indent + _UNSLOTH_BRANDING_MARKER + eol
            + indent + b"if hasattr(self.metadata, 'quantized_by'): self.metadata.quantized_by = 'Unsloth'" + eol
            + indent + b"if hasattr(self.metadata, 'repo_url'): self.metadata.repo_url = 'https://huggingface.co/unsloth'" + eol
            + indent + b"if hasattr(self.metadata, 'tags'): self.metadata.tags = ['unsloth', 'llama.cpp']"
            + suffix
        )

    new_content, n = _BRANDING_PATTERN.subn(_replace, content, count = 1)
    if n == 0:
        return "pattern-missing"
    try:
        # Atomic: conversion/base.py is shared, and a partial write would be a SyntaxError in the converter child.
        _atomic_write_bytes(conv_base_path, new_content)
    except OSError:
        return "pattern-missing"
    return "applied"
pass


_GRANITE_ATTENTION_PATTERN = re.compile(rb"""\btyp == (["'])attention\1""")


def _patch_granite_layer_types(llama_cpp_dir):
    """Count transformers 5's "full_attention" as attention, or every Granite 4 / Bamba layer reads as Mamba."""
    path = os.path.join(llama_cpp_dir, "conversion", "granite.py")
    try:
        with open(path, "rb") as f:
            content = f.read()
        new_content, n = _GRANITE_ATTENTION_PATTERN.subn(b'typ in ("attention", "full_attention")', content)
        if n == 0:
            return "already-applied" if b"full_attention" in content else "pattern-missing"
        _atomic_write_bytes(path, new_content)
    except OSError:
        return "pattern-missing"
    return "applied"
pass


_NUM_EXPERTS_PATTERN = re.compile(
    rb'^([ \t]*)n_experts = self\.hparams\[(["\'])num_experts\2\]'
    rb'([ \t]*(?:\#[^\r\n]*)?)(\r?\n|$)',
    re.MULTILINE,
)


def _patch_num_experts(content, eol_fallback = None):
    # A match on the last line carries no terminator to reuse; inherit the file's own.
    fallback = eol_fallback or _dominant_newline(content)

    def _replace(match):
        indent, trailer, newline = match.group(1), match.group(3), match.group(4)
        eol = newline or fallback
        # Keep `trailer`: it may hold an inline comment.
        return (
            indent + b"# Qwen3MoE seems to use num_local_experts instead of num_experts" + eol +
            indent + b"n_experts = self.hparams.get('num_experts', None) or self.hparams.get('num_local_experts')" +
            trailer + newline
        )
    new_content = _NUM_EXPERTS_PATTERN.sub(_replace, content)
    return new_content, (new_content != content)
pass


_CHECKPOINT_HPARAMS_MARKER = b"# UNSLOTH_CHECKPOINT_HPARAMS_APPLIED"
_MAIN_GUARD_PATTERN = re.compile(rb"^if __name__ == (['\"])__main__\1:", re.MULTILINE)
# Read config.json: since transformers 5.20 bailing_hybrid to_dict() renames norm_topk_prob, rewrites head_dim.
_CHECKPOINT_HPARAMS_BLOCK = b"""\
# UNSLOTH_CHECKPOINT_HPARAMS_APPLIED
_UNSLOTH_CHECKPOINT_HPARAMS_ARCHS = ("BailingMoeV3ForCausalLM", "BailingMoeV3VLForConditionalGeneration")
def _unsloth_checkpoint_hparams(load_hparams):
    def wrapped(dir_model, is_mistral_format = False, *args, **kwargs):
        if not is_mistral_format:
            try:
                import json as _json
                with open(os.path.join(str(dir_model), "config.json"), "r", encoding = "utf-8") as f:
                    config = _json.load(f)
                if set(config.get("architectures") or ()) & set(_UNSLOTH_CHECKPOINT_HPARAMS_ARCHS):
                    return config
            except Exception:
                pass
        return load_hparams(dir_model, is_mistral_format, *args, **kwargs)
    return wrapped
ModelBase.load_hparams = staticmethod(_unsloth_checkpoint_hparams(ModelBase.load_hparams))

"""


def _patch_checkpoint_hparams(content, layout = "package"):
    # Older monolith converters name the class `Model`, so wrapping `ModelBase` there is a NameError.
    if layout != "package": return content, "not-package"
    if _CHECKPOINT_HPARAMS_MARKER in content: return content, "already-applied"
    match = _MAIN_GUARD_PATTERN.search(content)
    if match is None: return content, "pattern-missing"
    block = _CHECKPOINT_HPARAMS_BLOCK.replace(b"\n", _dominant_newline(content))
    return content[:match.start()] + block + content[match.start():], "applied"
pass


_SOURCE_TOKENIZER_MARKER = b"# UNSLOTH_SOURCE_TOKENIZER_APPLIED"
# Fields of the GGUF in UNSLOTH_GGUF_SOURCE_TOKENIZER win over the rebuilt tokenizer; user token edits stay.
_SOURCE_TOKENIZER_BLOCK = b"""\
# UNSLOTH_SOURCE_TOKENIZER_APPLIED
def _unsloth_read_gguf_tokenizer(path):
    import mmap, struct
    formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    fields = {}
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access = mmap.ACCESS_READ) as data:
        if data[:4] != b"GGUF":
            return fields
        pos = 24
        def text():
            nonlocal pos
            size = struct.unpack_from("<Q", data, pos)[0]
            pos += 8 + size
            return data[pos - size : pos]
        def value(kind):
            nonlocal pos
            if kind == 8:
                return text().decode("utf-8", "surrogateescape")
            if kind == 9:
                sub, count = struct.unpack_from("<IQ", data, pos)
                pos += 12
                if sub in formats:
                    layout = f"<{count}{formats[sub]}"
                    pos += struct.calcsize(layout)
                    return sub, list(struct.unpack_from(layout, data, pos - struct.calcsize(layout)))
                return sub, [value(sub) for _ in range(count)]
            layout = "<" + formats[kind]
            pos += struct.calcsize(layout)
            return struct.unpack_from(layout, data, pos - struct.calcsize(layout))[0]
        for _ in range(struct.unpack_from("<Q", data, 16)[0]):
            key = text().decode("utf-8")
            kind = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            found = value(kind)
            if key.startswith("tokenizer."):
                fields[key] = (kind, *found) if kind == 9 else (kind, None, found)
    return fields


def _unsloth_merge_gguf_tokenizer(source, written, special = ()):
    # Both: {key: (type, element type, value)}; special: ids the saved tokenizer marks. Returns the fields to write.
    prefix = "tokenizer.ggml."
    listed = lambda fields, key: fields[prefix + key][2] if prefix + key in fields else None
    old, new = listed(source, "tokens"), listed(written, "tokens")
    old_types, new_types = listed(source, "token_type"), listed(written, "token_type")
    if not old or not new or len(new) < len(old) or not old_types or not new_types:
        return None
    plain = lambda token: token.replace("\\u2581", " ")
    spelled = lambda token: token.encode("utf-8", "surrogateescape").decode("utf-8", "replace") \\
        .replace("\\ufffd", "\\u00ef\\u00bf\\u00bd")
    unreadable = lambda token: any(c == "\\ufffd" or "\\udc80" <= c <= "\\udcff" for c in token)
    replaced = []
    for index, (a, b) in enumerate(zip(old, new)):
        # Runs of spaces have two spellings. A token that is not text is U+FFFD, raw bytes, or spelled byte by byte.
        if a == b or plain(a) == plain(b) or unreadable(b) or spelled(a) == b:
            continue
        if new_types[index] == 5 and b == f"[PAD{index}]":
            continue  # the rebuilt tokenizer has no token here and the converter filled the hole
        if old_types[index] == 1:
            return None  # an ordinary token differs: this is another tokenizer
        replaced.append(index)
    merged = {**written, **source}
    tokens, types = old + new[len(old):], old_types + new_types[len(old):]
    for index in replaced:
        tokens[index], types[index] = new[index], new_types[index]
    changed = {written[k][2] for k in written if k.endswith("_token_id") and k in source and source[k][2] != written[k][2]}
    for index, (a, b) in enumerate(zip(old_types, new_types)):
        # An existing token the user made special is control. From 4 to 3 can also be the converter's guess by name.
        if b == 3 and (a == 1 or a == 4 and (index in changed or index in special)):
            types[index] = 3
    merged[prefix + "tokens"] = (*source[prefix + "tokens"][:2], tokens)
    merged[prefix + "token_type"] = (*source[prefix + "token_type"][:2], types)
    scores = listed(source, "scores")
    if scores is not None and len(scores) == len(old):
        merged[prefix + "scores"] = (*source[prefix + "scores"][:2], scores + [-1000.0] * (len(tokens) - len(old)))
    for key in written:
        # What the user can change after the load: the chat template and which tokens are special.
        if "chat_template" in key or key.endswith("_token_id"):
            merged[key] = written[key]
    scheme = prefix + "metaspace.prepend_scheme"
    if scheme not in source:
        # Guessed from the rebuilt tokenizer: it would cut texts that start with a space unlike the source does.
        merged.pop(scheme, None)
    if listed(source, "model") != listed(written, "model") and listed(source, "merges") is None:
        merged.pop(prefix + "merges", None)
    return merged


def _unsloth_source_tokenizer():
    path = os.environ.get("UNSLOTH_GGUF_SOURCE_TOKENIZER")
    source = {}
    if path and os.path.isfile(path):
        try:
            source = _unsloth_read_gguf_tokenizer(path)
        except Exception as error:
            print(f"Unsloth: WARNING: the tokenizer of {path} could not be read ({error}).")
    from conversion.base import TextModel
    find = TextModel.get_vocab_base_pre
    state = {}
    def get_vocab_base_pre(self, tokenizer, *args, **kwargs):
        import json, logging
        try:
            with open(os.path.join(str(self.dir_model), "tokenizer_config.json"), "r", encoding = "utf-8") as f:
                saved = json.load(f).get("unsloth_gguf_pre")
        except Exception:
            saved = None
        saved = saved if saved and isinstance(saved, str) else None
        name = saved or source.get("tokenizer.ggml.pre", (None, None, None))[2]
        if not name:
            return find(self, tokenizer, *args, **kwargs)
        # The guess first: some model classes check it. The name replaces it when the header is written.
        state.update(saved = saved, error = None)
        level = logging.root.manager.disable
        logging.disable(max(level, logging.WARNING))
        try:
            return find(self, tokenizer, *args, **kwargs)
        except NotImplementedError as error:
            state["error"] = error
            return name
        finally:
            logging.disable(level)
    TextModel.get_vocab_base_pre = get_vocab_base_pre
    models, init = [], TextModel.__init__
    def __init__(self, *args, **kwargs):
        models.append(self)
        init(self, *args, **kwargs)
    if source:
        TextModel.__init__ = __init__
    def special_ids():
        import json
        try:
            with open(os.path.join(str(models[-1].dir_model), "tokenizer.json"), "r", encoding = "utf-8") as f:
                return {token["id"] for token in json.load(f)["added_tokens"] if token.get("special")}
        except Exception:
            return set()
    try:
        from conversion.phi import Phi3MiniModel
    except ImportError:
        Phi3MiniModel = None
    if Phi3MiniModel is not None:
        # Phi-4-mini: the converter goes by the class name GPT2Tokenizer, which a tokenizer read from a GGUF lacks.
        set_vocab = Phi3MiniModel.set_vocab
        def phi_set_vocab(self):
            import json
            try:
                with open(os.path.join(str(self.dir_model), "tokenizer.json"), "r", encoding = "utf-8") as f:
                    decoder = json.load(f).get("decoder") or {}
            except Exception:
                decoder = {}
            if decoder.get("type") == "ByteLevel" and not os.path.exists(os.path.join(str(self.dir_model), "tokenizer.model")):
                return self._set_vocab_gpt2()
            return set_vocab(self)
        Phi3MiniModel.set_vocab = phi_set_vocab
    write = gguf.GGUFWriter.write_header_to_file
    def write_header_to_file(self, *args, **kwargs):
        for fields in self.kv_data:
            if "tokenizer.ggml.tokens" not in fields or not (source or state):
                continue
            pre = fields.get("tokenizer.ggml.pre")
            if state.get("saved") and pre is not None:
                pre.value = state["saved"]
            if not source:
                continue
            text = lambda v: v.decode("utf-8", "surrogateescape") if isinstance(v, (bytes, bytearray)) else v
            raw = lambda v: v.encode("utf-8", "surrogateescape") if isinstance(v, str) else v
            written = {
                k: (int(v.type), None if v.sub_type is None else int(v.sub_type),
                    [text(x) for x in v.value] if isinstance(v.value, (list, tuple)) else v.value)
                for k, v in fields.items() if k.startswith("tokenizer.")
            }
            try:
                merged = _unsloth_merge_gguf_tokenizer(source, written, special_ids())
            except Exception as error:
                print(f"Unsloth: WARNING: the tokenizer of {path} was not taken over ({error}).")
                merged = None
            if merged is None:
                if state.get("error") and not state["saved"]:
                    raise state["error"]  # the source's name belongs to another tokenizer
                continue
            for key in written:
                del fields[key]
            kinds = gguf.GGUFValueType
            for key, (kind, sub, value) in merged.items():
                value = [raw(x) for x in value] if isinstance(value, list) else raw(value)
                fields[key] = type_of(value, kinds(kind), None if sub is None else kinds(sub))
            print(f"Unsloth: the tokenizer is written as in {path}.")
        return write(self, *args, **kwargs)
    from gguf.gguf_writer import GGUFValue as type_of
    gguf.GGUFWriter.write_header_to_file = write_header_to_file


try:
    _unsloth_source_tokenizer()
except (ImportError, AttributeError) as _error:
    print(f"Unsloth: WARNING: this llama.cpp converter cannot take over the source GGUF's tokenizer ({_error}).")

"""


def _patch_source_tokenizer(content, layout = "package"):
    if layout != "package": return content, "not-package"
    if _SOURCE_TOKENIZER_MARKER in content: return content, "already-applied"
    match = _MAIN_GUARD_PATTERN.search(content)
    if match is None: return content, "pattern-missing"
    block = _SOURCE_TOKENIZER_BLOCK.replace(b"\n", _dominant_newline(content))
    return content[:match.start()] + block + content[match.start():], "applied"
pass


_LARGE_WRITES_MARKER = b"# UNSLOTH_LARGE_WRITES_APPLIED"
# One write stopped at 2 GiB for a user on macOS, and numpy hands a whole tensor to one: write large tensors in parts.
_LARGE_WRITES_BLOCK = b"""\
# UNSLOTH_LARGE_WRITES_APPLIED
def _unsloth_large_writes(part = 1 << 30):
    import gguf.lazy
    import numpy as np

    class InParts(np.ndarray):
        def tofile(self, fid, *args, **kwargs):
            array = self.view(np.ndarray)
            # A path would start a new file for each part.
            if args or kwargs or not hasattr(fid, "write") or not array.flags.c_contiguous:
                return array.tofile(fid, *args, **kwargs)
            flat = array.reshape(-1)
            step = max(1, part // array.itemsize)
            for start in range(0, flat.size, step):
                flat[start : start + step].tofile(fid)

    def in_parts(tensor):
        return tensor.view(InParts) if type(tensor) in (np.ndarray, np.memmap) and tensor.nbytes > part else tensor

    lazy = gguf.lazy.LazyNumpyTensor
    def tofile(self, *args, **kwargs):
        return in_parts(lazy.to_eager(self)).tofile(*args, **kwargs)
    lazy.tofile = tofile
    def takes_parts(write, at):
        def wrapped(self, *args, **kwargs):
            if "tensor" in kwargs: kwargs["tensor"] = in_parts(kwargs["tensor"])
            elif len(args) > at: args = args[:at] + (in_parts(args[at]),) + args[at + 1:]
            return write(self, *args, **kwargs)
        return wrapped
    writer = gguf.GGUFWriter
    writer.add_tensor = takes_parts(writer.add_tensor, 1)
    writer.write_tensor_data = takes_parts(writer.write_tensor_data, 0)
    if hasattr(gguf.lazy, "LazyChunkedTensor"):
        # It quantizes and writes one shard of the checkpoint at a time, and a shard can be over the limit too.
        import gguf.quants as quants
        quantize = quants.quantize
        quants.quantize = lambda *args, **kwargs: in_parts(quantize(*args, **kwargs))


try:
    _unsloth_large_writes()
except (ImportError, AttributeError) as _error:
    print(f"Unsloth: WARNING: this llama.cpp converter writes each tensor at once ({_error}).")

"""


def _patch_large_writes(content):
    if _LARGE_WRITES_MARKER in content: return content, "already-applied"
    match = _MAIN_GUARD_PATTERN.search(content)
    if match is None: return content, "pattern-missing"
    block = _LARGE_WRITES_BLOCK.replace(b"\n", _dominant_newline(content))
    return content[:match.start()] + block + content[match.start():], "applied"
pass


_LARGE_TENSORS_MARKER = b"# UNSLOTH_LARGE_TENSORS_APPLIED"
# The converter holds a whole tensor as float32 beside its result: 13 GB for the 4.4 GB per-layer table of Gemma 4 E2B.
# Rows are quantized one by one, so a large tensor can be read, converted and written in parts of rows. Any operation
# not listed here (stack, permute, split) gives a normal lazy tensor, which takes the converter's own path.
_LARGE_TENSORS_BLOCK = b"""\
# UNSLOTH_LARGE_TENSORS_APPLIED
def _unsloth_large_tensors(limit = 1 << 29):
    import inspect, tempfile
    from dataclasses import replace
    import torch
    from conversion.base import LazyTorchTensor as Lazy, ModelBase as Base, logger
    from gguf import quants, utility
    from gguf.lazy import LazyChunkedTensor
    if "LazyChunkedTensor" not in inspect.getsource(Base.prepare_tensors):
        raise ImportError("prepare_tensors takes no LazyChunkedTensor")
    load, numpy, getitem = Lazy.from_local_tensor, Lazy.numpy, Lazy.__getitem__
    function = Lazy.__dict__["__torch_function__"].__func__

    # `_unsloth_rows(a, b)` reads the rows a to b of a tensor.
    Lazy._unsloth_rows = None
    def with_rows(tensor, rows):
        tensor._unsloth_rows = rows
        return tensor

    class OnCpu(Lazy):
        # The converter loads a tensor at .to(device = "cpu"). This one waits, and any other use loads it as before.
        _tensor_type, device = torch.Tensor, torch.device("cpu")
        @classmethod
        def _wrap_fn(cls, fn, *, use_self = None, meta_noop = False):
            first = () if use_self is None else (use_self,)
            return lambda *args, **kwargs: fn(*cls.to_eager(first + args), **kwargs)

    def from_local_tensor(t, *args, **kwargs):
        tensor, span = load(t, *args, **kwargs), t.data_range
        if span.size < limit or len(t.shape) < 2 or args or kwargs: return tensor
        size = span.size // t.shape[0]
        def rows(a, b):
            part = replace(span, offset = span.offset + a * size, size = (b - a) * size)
            return Lazy.to_eager(load(replace(t, shape = (b - a, *t.shape[1:]), data_range = part)))
        return with_rows(tensor, rows)

    def to(self, *args, **kwargs):
        rows = self._unsloth_rows
        if rows is not None and not args and kwargs == {"device": "cpu"}:
            return with_rows(OnCpu(meta = self._meta, args = (self,), func = lambda t: t), rows)
        tensor = self.__getattr__("to")(*args, **kwargs)
        if rows is not None and args == (torch.float32,) and not kwargs and isinstance(tensor, Lazy):
            with_rows(tensor, lambda a, b: rows(a, b).to(torch.float32))
        return tensor

    def first_rows(self, key):
        tensor = getitem(self, key)
        if self._unsloth_rows is not None and type(key) is slice and key.start is None and key.step is None and isinstance(tensor, Lazy):
            with_rows(tensor, self._unsloth_rows)
        return tensor

    def torch_function(cls, func, types, args = (), kwargs = None):
        # Gemma 3n pads its tables with rows of zeros.
        if func is torch.cat and kwargs == {"dim": 0} and len(args) == 1 and len(args[0]) == 2:
            table, pad = args[0]
            if type(table) is OnCpu and type(pad) is torch.Tensor and pad.dtype == table.dtype and pad.shape[1:] == table.shape[1:]:
                n, table_rows = table.shape[0], table._unsloth_rows
                def rows(a, b):
                    if b <= n: return table_rows(a, b)
                    if a >= n: return pad[a - n : b - n]
                    return torch.cat([table_rows(a, n), pad[: b - n]], dim = 0)
                meta = Lazy.meta_with_dtype_and_shape(table.dtype, (n + pad.shape[0], *table.shape[1:]))
                return with_rows(Lazy(meta = meta, args = ([table, pad],), kwargs = kwargs, func = torch.cat), rows)
        return function(cls, func, types, args, kwargs)

    def to_numpy(self):
        rows = self._unsloth_rows
        if rows is None: return numpy(self)
        n = self.shape[0]
        step = max(1, (limit >> 3) * n // self._meta.nbytes)
        starts = range(0, n, step)
        logger.debug("Unsloth: converting the next tensor in %d parts of rows to save RAM", len(starts))
        return LazyChunkedTensor([lambda a = a: rows(a, min(a + step, n)).numpy() for a in starts], self.shape, self._dtype_map[self.dtype])

    def check():
        # The converter is updated without Unsloth: the first bytes of this script, as a table, must be the same both ways.
        table = utility.LocalTensor("U8", (100, 32), utility.LocalTensorRange(Path(__file__), 0, 3200))
        whole, pad = Lazy.to_eager(load(table)).to(torch.float32), torch.zeros((5, 32))
        lazy = Lazy.from_local_tensor(table).to(torch.float32)
        for tensor, expected in ((lazy[:40], whole[:40]), (torch.cat([lazy.to(device = "cpu"), pad], dim = 0), torch.cat([whole, pad]))):
            with tempfile.TemporaryFile() as file:
                tensor.numpy().quantize(gguf.GGMLQuantizationType.Q8_0).tofile(file)
                file.seek(0)
                if file.read() != quants.quantize(expected.numpy(), gguf.GGMLQuantizationType.Q8_0).tobytes(): raise ValueError("the parts differ")

    new = {
        "from_local_tensor": staticmethod(from_local_tensor), "to": to, "numpy": to_numpy, "__getitem__": first_rows,
        "__torch_function__": classmethod(torch_function),
    }
    old, real_limit = {k: Lazy.__dict__.get(k) for k in new}, limit
    for k, v in new.items(): setattr(Lazy, k, v)
    try:
        limit = 3200  # parts of 3 rows
        check()
    except Exception:
        for k, v in old.items(): delattr(Lazy, k) if v is None else setattr(Lazy, k, v)
        raise
    finally:
        limit = real_limit


try:
    _unsloth_large_tensors()
except Exception:
    # No exception text here: after a failed export it would read as a broken install and start a repair.
    print("Unsloth: this llama.cpp converter converts each tensor at once, so a large one needs more RAM.")

"""


def _patch_large_tensors(content):
    if _LARGE_TENSORS_MARKER in content: return content, "already-applied"
    match = _MAIN_GUARD_PATTERN.search(content)
    if match is None: return content, "pattern-missing"
    block = _LARGE_TENSORS_BLOCK.replace(b"\n", _dominant_newline(content))
    return content[:match.start()] + block + content[match.start():], "applied"
pass


def _patched_content_parses(content):
    """Parse bytes, not a decoded string, so a BOM or PEP 263 coding cookie is honoured."""
    try:
        ast.parse(content)
        return True
    except (SyntaxError, ValueError, RecursionError):
        # RecursionError: deeply nested expressions can exhaust the stack.
        return False
pass


def _choose_content_to_write(stages):
    """`stages` is oldest first; if the untouched script does not parse either, keep all patches."""
    # All Unsloth Zoo code licensed under LGPLv3
    base_label, base_content = stages[0]
    final_label, final_content = stages[-1]
    if final_content == base_content:
        return final_label, final_content, []
    if _patched_content_parses(final_content):
        return final_label, final_content, []
    if not _patched_content_parses(base_content):
        return final_label, final_content, []
    for index in range(len(stages) - 2, -1, -1):
        label, content = stages[index]
        if _patched_content_parses(content):
            dropped = [name for name, _ in stages[index + 1:]]
            return label, content, dropped
        pass
    pass
    return base_label, base_content, [name for name, _ in stages[1:]]
pass


def _qwen_already_handles_expert_aliases(conv_qwen_path):
    """Upstream master already searches both names, making the legacy patch a no-op with a misleading warning."""
    try:
        with open(conv_qwen_path, "rb") as f:
            content = f.read()
    except OSError:
        return False
    return (b"num_local_experts" in content) and (b"num_experts" in content)
pass


def _resolve_staged_convert_script(staged_tag = None):
    """Stage the converter, conversion/ and gguf-py/ from one llama.cpp revision; None means it could not stage."""
    if not _converter_staging_enabled():
        logger.info(
            "Unsloth: UNSLOTH_CONVERTER_STAGE is off, so co-versioned converter "
            "sources will not be staged."
        )
        return None
    repo, tag = (LLAMA_CPP_FORK_REPO, staged_tag) if staged_tag else _resolve_converter_revision(LLAMA_CPP_DEFAULT_DIR)
    if not tag:
        return None
    stage_dir = _stage_converter_sources(tag, repo = repo or LLAMA_CPP_FORK_REPO)
    if stage_dir is None:
        return None
    stage_dir = _writable_stage(stage_dir, repo = repo or LLAMA_CPP_FORK_REPO, tag = tag)
    if stage_dir is None:
        return None
    candidate = os.path.join(stage_dir, "convert_hf_to_gguf.py")
    try:
        stat = os.stat(candidate)
    except OSError:
        return None
    logger.info(
        f"Unsloth: Using llama.cpp converter sources staged at {tag} "
        f"(co-versioned with conversion/ and gguf-py/)"
    )
    return (candidate, stat.st_mtime_ns, stat.st_size)


def _restore_owner_write(root):
    """copytree copies the source's mode last, so a copy of a read-only tree is itself read-only."""
    for parent, directories, files in os.walk(root):
        for entry in [parent] + [os.path.join(parent, n) for n in directories + files]:
            try:
                os.chmod(entry, os.stat(entry).st_mode | stat_module.S_IWUSR)
            except OSError:
                pass
    try:
        os.chmod(root, os.stat(root).st_mode | stat_module.S_IWUSR)
    except OSError:
        pass


def _tree_is_writable(root):
    """The patcher also writes into subdirectories, so a writable top level is not enough."""
    for relative in ("", "conversion", os.path.join("gguf-py", "gguf")):
        directory = os.path.join(root, relative) if relative else root
        if os.path.isdir(directory) and not os.access(directory, os.W_OK):
            return False
    return True


def _writable_stage(stage_dir, repo, tag):
    """Return `stage_dir`, a writable copy, or None; os.access misses read-only directories on Windows."""
    if stage_dir is None: return None
    if os.access(stage_dir, os.W_OK): return stage_dir
    default_root = os.path.join(UNSLOTH_HOME, "llama.cpp-converter")
    if os.path.abspath(default_root) == os.path.abspath(_converter_cache_root()):
        logger.warning(
            f"Unsloth: The staged converter sources at {stage_dir} are not writable "
            f"and there is no other cache root to copy them to. Point "
            f"UNSLOTH_LLAMA_CPP_CONVERTER_CACHE at a writable directory."
        )
        return None
    mirror = os.path.join(
        default_root, os.path.basename(_converter_stage_dir(repo, tag)),
    )
    if _converter_stage_is_usable(mirror, repo = repo, tag = tag):
        # An existing mirror can lose writability to tightened permissions or a shared cache root.
        if not os.access(mirror, os.W_OK) or not _tree_is_writable(mirror):
            _restore_owner_write(mirror)
        if os.access(mirror, os.W_OK) and _tree_is_writable(mirror):
            return mirror
        logger.warning(
            f"Unsloth: The converter sources copied to {mirror} are not writable and "
            f"the write bit could not be restored, so the patched converter cannot be "
            f"written there. Remove that directory, or point "
            f"UNSLOTH_LLAMA_CPP_CONVERTER_CACHE at a writable cache."
        )
        return None
    logger.info(
        f"Unsloth: {stage_dir} is not writable, so its converter sources are being "
        f"copied to {mirror} once."
    )
    try:
        os.makedirs(default_root, exist_ok = True)
        staging = tempfile.mkdtemp(prefix = ".llama_cpp_mirror_", dir = default_root)
    except OSError as e:
        logger.warning(
            f"Unsloth: Could not prepare {default_root} to hold a writable copy of "
            f"{stage_dir} ({type(e).__name__}: {e})."
        )
        return None
    try:
        copied = os.path.join(staging, "sources")
        shutil.copytree(stage_dir, copied)
        # A copy of a read-only tree is itself read-only, and renaming a directory needs write permission on it.
        _restore_owner_write(copied)
        if not os.path.exists(mirror):
            try:
                # os.rename raises if another process published first, where shutil.move would nest the tree inside.
                os.rename(copied, mirror)
            except OSError:
                pass
        elif not _converter_stage_is_usable(mirror, repo = repo, tag = tag):
            # An unusable mirror must not block retries, so move it aside and publish a replacement.
            superseded = f"{mirror}.superseded_{binascii.hexlify(os.urandom(6)).decode()}"
            try:
                os.rename(mirror, superseded)
            except OSError:
                # Someone else is repairing it; fall through to the validation below.
                pass
            else:
                # Recheck the moved tree: another process may have published a good mirror before the rename.
                if _converter_stage_is_usable(superseded, repo = repo, tag = tag):
                    try:
                        os.rename(superseded, mirror)
                    except OSError:
                        shutil.rmtree(superseded, ignore_errors = True)
                else:
                    try:
                        os.rename(copied, mirror)
                    finally:
                        shutil.rmtree(superseded, ignore_errors = True)
        if not _converter_stage_is_usable(mirror, repo = repo, tag = tag):
            return None
        return mirror
    except Exception as e:
        logger.warning(
            f"Unsloth: Could not copy the staged converter sources from {stage_dir} "
            f"({type(e).__name__}: {e})."
        )
        return None
    finally:
        shutil.rmtree(staging, ignore_errors = True)


def _refuse_unscannable_conversion_package(conversion_dir, reason, is_local_copy = False):
    """Warn, or raise under strict mode, about unread modules; silent when the scan is switched off."""
    if scan_is_disabled():
        return
    message = (
        f"Unsloth: The converter package at {conversion_dir} {reason}, so some "
        f"of the modules the converter imports have not been checked."
    )
    logger.warning(message)
    # A directory the user pinned is reported but never refused under strict mode.
    if scan_is_strict() and not is_local_copy:
        raise ConverterScanError(
            f"{message} Refusing to run it with UNSLOTH_CONVERTER_SCAN_STRICT=1. Pin a "
            f"converter you have reviewed with UNSLOTH_LLAMA_CPP_SCRIPTS_DIR, or unset "
            f"UNSLOTH_CONVERTER_SCAN_STRICT."
        )


def _directory_identity(path):
    """(device, inode), or None if unknown: walking a directory twice is safer than pruning a real subtree."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    # st_ino is 0 on filesystems without inodes, which would give every directory one shared identity.
    if not info.st_ino:
        return None
    return (info.st_dev, info.st_ino)


PackageWalk = collections.namedtuple("PackageWalk", "names complete unreadable")


def _conversion_package_modules(
    conversion_dir,
    file_limit = None,
    entry_limit = None,
    recursive = True,
    skip_names = (),
    purged = True,
    verify = True,
):
    """Symlinks are followed as imports do: a package that is a symlink must not escape the scan."""
    found = []
    seen_directories = set()
    unreadable = []
    entries = 0
    pending = [conversion_dir]
    while pending:
        root = pending.pop()
        identity = _directory_identity(root)
        if identity is not None:
            if identity in seen_directories:
                continue
            seen_directories.add(identity)
        try:
            # scandir, not walk: walk lists all names at once; budgets are checked per entry.
            with os.scandir(root) as scanner:
                for entry in scanner:
                    entries += 1
                    if entry_limit is not None and entries >= entry_limit:
                        return PackageWalk(sorted(found), False, tuple(unreadable))
                    try:
                        # Follows symlinks, because the import machinery does.
                        is_directory = entry.is_dir()
                    except OSError:
                        continue
                    if is_directory:
                        if recursive:
                            pending.append(entry.path)
                        elif entry.name == "__pycache__" and root == conversion_dir:
                            # Own cache only; skipping it lets a planted .pyc shadow source.
                            pending.append(entry.path)
                        continue
                    name = entry.name
                    if name in skip_names and root == conversion_dir:
                        continue      # this scan's own output, where it writes it
                    if not name.lower().endswith(COLLECTED_MODULE_SUFFIXES):
                        continue
                    if not _counts_as_a_module(
                        root, name, purged = purged, verify = verify,
                    ):
                        continue
                    found.append(
                        os.path.relpath(entry.path, conversion_dir).replace(os.sep, "/")
                    )
                    if file_limit is not None and len(found) >= file_limit:
                        return PackageWalk(
                            sorted(found)[:file_limit], False, tuple(unreadable),
                        )
        except OSError:
            # Record and continue: aborting on an unreadable subdirectory would hide a malicious module nearby.
            if root == conversion_dir:
                return PackageWalk(None, False, (".",))
            unreadable.append(
                os.path.relpath(root, conversion_dir).replace(os.sep, "/")
            )
            continue
    return PackageWalk(sorted(found), not unreadable, tuple(unreadable))


def _scan_conversion_package(llama_cpp_dir, is_local_copy = False, entrypoint = None):
    """Scan every package the converter imports; `entrypoint` is its bytes, which may lie outside `llama_cpp_dir`."""
    if not llama_cpp_dir:
        return
    if scan_is_disabled():
        # Return before planning, so that opting out does not walk the tree.
        return
    plan = _scanned_locations(llama_cpp_dir)
    if plan.truncated:
        _refuse_unscannable_conversion_package(
            llama_cpp_dir,
            f"holds more than the {MAX_SCAN_LOCATIONS} directories this scan "
            f"looks in, so the ones past that were not read",
            is_local_copy = is_local_copy,
        )
    # Lazy and cached, because it parses every module.
    unreachable = functools.lru_cache(maxsize = None)(
        lambda: _unreachable_gguf_tools(plan, entrypoint)
    )
    for location in plan.locations:
        _scan_imported_package(
            location.path,
            recursive = location.recursive,
            natives = location.natives,
            is_local_copy = is_local_copy,
            skip_names = location.skip,
            boundary = llama_cpp_dir,
            unreachable = unreachable if location.label == "gguf-py/gguf" else None,
        )


def _scan_imported_package(
    package_dir, recursive = True, natives = True, is_local_copy = False,
    skip_names = (), boundary = None, unreachable = None,
):
    """`natives` is False where prebuilt installs put their own shared libraries, which strict mode would refuse."""
    # Shipped bytecode can run in place of the scanned source, so purge it before the walk, except for pins.
    stuck_bytecode = [] if is_local_copy else _purge_regenerable_bytecode(
        package_dir,
        entry_limit = MAX_CONVERSION_PACKAGE_ENTRIES + 1,
        recursive = recursive,
        boundary = boundary,
    )
    # One past each cap: stopping exactly at the cap would report a package of that size as over the limit.
    walk = _conversion_package_modules(
        package_dir,
        file_limit = MAX_CONVERSION_PACKAGE_FILES + 1,
        entry_limit = MAX_CONVERSION_PACKAGE_ENTRIES + 1,
        recursive = recursive,
        skip_names = skip_names,
        purged = not is_local_copy,
    )
    names, complete = walk.names, walk.complete
    if walk.unreadable:
        # Unreadable directories must be reported, or a payload in one would pass even strict mode.
        shown = ", ".join(walk.unreadable[:5]) + ("..." if len(walk.unreadable) > 5 else "")
        _refuse_unscannable_conversion_package(
            package_dir,
            f"holds {len(walk.unreadable)} director(y/ies) this scan could not "
            f"read ({shown})",
            is_local_copy = is_local_copy,
        )
    if names is None:
        return
    if not complete and len(names) <= MAX_CONVERSION_PACKAGE_FILES and not walk.unreadable:
        # Stopped on the entry budget, not the file cap.
        _refuse_unscannable_conversion_package(
            package_dir,
            f"holds more than the {MAX_CONVERSION_PACKAGE_ENTRIES} directory "
            f"entries this scan walks",
            is_local_copy = is_local_copy,
        )
    if len(names) > MAX_CONVERSION_PACKAGE_FILES:
        # Truncation must be reported, or a payload sorted past the cap would go unscanned silently.
        _refuse_unscannable_conversion_package(
            package_dir,
            f"holds more than the {MAX_CONVERSION_PACKAGE_FILES} Python files "
            f"this scan reads",
            is_local_copy = is_local_copy,
        )
        names = names[:MAX_CONVERSION_PACKAGE_FILES]
    opaque = _unscannable_modules(package_dir, names, natives = natives) + stuck_bytecode
    if opaque:
        # Python executes these files but a source scan cannot read them, so they must be reported.
        shown = ", ".join(opaque[:5]) + ("..." if len(opaque) > 5 else "")
        _refuse_unscannable_conversion_package(
            package_dir,
            f"holds {len(opaque)} file(s) Python will execute but this scan "
            f"cannot read ({shown})",
            is_local_copy = is_local_copy,
        )
    for name in names:
        if os.path.splitext(name)[1].lower() != ".py":
            continue
        path = os.path.join(package_dir, *name.split("/"))
        try:
            with open(path, "rb") as handle:
                # One extra byte tells an oversized module from one that exactly fills the cap.
                content = handle.read(MAX_MODULE_BYTES + 1)
        except OSError:
            continue
        if len(content) > MAX_MODULE_BYTES:
            content = content[:MAX_MODULE_BYTES]
            _refuse_unscannable_conversion_package(
                package_dir,
                f"holds a module ({name}) larger than the {MAX_MODULE_BYTES} "
                f"bytes this scan reads, so only its first part was checked",
                    is_local_copy = is_local_copy,
            )
        tool = {}
        if unreachable is not None and _is_gguf_tool(name):
            tool["never_runs"] = lambda name = name: name in unreachable()
        warn_on_suspicious_converter(
            content, path, is_local_copy = is_local_copy, log = logger, **tool,
        )


# Reentrant: the MLX save path enters this pin inside a caller that already holds it; a Lock would hang.
_INTERNAL_SCRIPTS_DIR_LOCK = threading.RLock()
_internal_scripts_dir_pin = None


@contextlib.contextmanager
def internal_scripts_dir_pin(folder):
    """Point the patcher at `folder` without the user-pin scan exemption; an existing user pin is left untouched."""
    global _internal_scripts_dir_pin
    with _INTERNAL_SCRIPTS_DIR_LOCK:
        existing = os.environ.get("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR")
        previous = _internal_scripts_dir_pin
        if existing is None:
            os.environ["UNSLOTH_LLAMA_CPP_SCRIPTS_DIR"] = folder
            _internal_scripts_dir_pin = os.path.abspath(os.path.expanduser(folder))
        try:
            yield
        finally:
            if existing is None:
                os.environ.pop("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR", None)
            else:
                os.environ["UNSLOTH_LLAMA_CPP_SCRIPTS_DIR"] = existing
            _internal_scripts_dir_pin = previous


def _converter_is_trusted_local(script_path):
    """Only a user-set scripts dir is trusted; UNSLOTH_PREBUILT_INFO.json does not prove the sources were verified."""
    if not script_path:
        return False
    script_path = os.path.abspath(os.path.expanduser(script_path))
    scripts_dir = os.environ.get("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR")
    if not scripts_dir:
        return False
    # expanduser matches _resolve_local_convert_script; otherwise a "~" pin would not count as trusted.
    scripts_dir = os.path.abspath(os.path.expanduser(scripts_dir))
    if _internal_scripts_dir_pin is not None and scripts_dir == _internal_scripts_dir_pin:
        # Unsloth's own routing, not a converter the user reviewed.
        return False
    try:
        return os.path.commonpath([scripts_dir, script_path]) == scripts_dir
    except ValueError:
        return False


def _download_convert_hf_to_gguf(name = "unsloth_convert_hf_to_gguf", staged_tag = None):
    # Resolved on each call because path, mtime and size feed the lru_cache key, so updated checkouts are repatched.
    local_script_info = _resolve_local_convert_script() if staged_tag is None else None
    if staged_tag is not None:
        local_script_info = _resolve_staged_convert_script(staged_tag)
        if local_script_info is None:
            raise _ConverterSourcesIncomplete(f"Unsloth: The converter of llama.cpp {staged_tag} could not be staged.")
    # A revision pin outranks installed converters, but UNSLOTH_LLAMA_CPP_SCRIPTS_DIR outranks the pin.
    _revision_pinned = bool(os.environ.get("UNSLOTH_LLAMA_CPP_CONVERTER_TAG", "").strip())
    if local_script_info is None and not _revision_pinned:
        local_script_info = _resolve_bundle_convert_script()
    if local_script_info is None and not _revision_pinned:
        # Before staging: a pre-split install has a self-contained converter, so a download would be wasted.
        local_script_info = _resolve_monolith_bundle_convert_script()
    if local_script_info is None:
        # Stage all three trees from one revision, so the entrypoint matches its conversion/ and gguf-py.
        local_script_info = _resolve_staged_convert_script()
    if local_script_info is None and not _revision_pinned:
        # Staging failed, so accept a self-contained converter without a sibling gguf-py.
        local_script_info = _resolve_monolith_bundle_convert_script(require_gguf_py = False)
    if local_script_info is None and _revision_pinned:
        # Fail closed: falling through would silently convert with a revision the user did not ask for.
        raise _ConverterSourcesIncomplete(
            f"Unsloth: UNSLOTH_LLAMA_CPP_CONVERTER_TAG is set to "
            f"'{os.environ.get('UNSLOTH_LLAMA_CPP_CONVERTER_TAG', '').strip()}' but its "
            f"converter sources could not be staged. Check that a release with that "
            f"tag (or, for a plain upstream tag such as b11443, one built on it like "
            f"b11443-mix-d65395f) exists at "
            f"https://github.com/unslothai/llama.cpp/releases, that this process is not "
            f"offline, and that the converter cache is writable. Unset the variable to "
            f"use the revision matching the installed llama.cpp, or point "
            f"UNSLOTH_LLAMA_CPP_SCRIPTS_DIR at a checkout holding convert_hf_to_gguf.py, "
            f"conversion/ and gguf-py/ together."
        )
    # Outside the cache on purpose: a checkout replaced after the first conversion still needs the Qwen3.5 aliases.
    _llama_cpp_dir = _get_llama_cpp_dir(local_script_info)
    _patch_tensor_mapping_for_qwen35(_llama_cpp_dir)
    _patch_old_layer_names(_llama_cpp_dir)
    # Purge before building the cache key, so the key describes the tree the converter will run against.
    trusted_local = _converter_is_trusted_local(
        local_script_info[0] if local_script_info is not None else None
    )
    stuck_bytecode = _purge_imported_package_bytecode(
        _llama_cpp_dir, is_local_copy = trusted_local,
    )
    return _download_convert_hf_to_gguf_cached(
        name,
        local_script_info,
        _conversion_sibling_info(_llama_cpp_dir, is_local_copy = trusted_local),
        _converter_scan_mode(),
        trusted_local,
        stuck_bytecode,
    )


def _converter_scan_mode():
    """Part of the cache key, so enabling strict mode in the same session triggers a new scan."""
    return (
        os.environ.get("UNSLOTH_CONVERTER_SCAN_STRICT", ""),
        os.environ.get("UNSLOTH_DISABLE_CONVERTER_SCAN", ""),
    )


@lru_cache(1)
def _download_convert_hf_to_gguf_cached(
    name, _local_script_info, _conversion_info, _scan_mode = None, _trusted_local = False,
    _stuck_bytecode = (),
):
    # All Unsloth Zoo code licensed under LGPLv3
    # Cache size is 1 because the patched script is written to one shared path; a second entry would be stale.

    os.makedirs(LLAMA_CPP_DEFAULT_DIR, exist_ok=True)

    supported_types = set()
    text_archs = set()
    vision_archs = set()
    # Default to 'monolith' so a failed introspection still drives the legacy patches.
    _layout = "monolith"
    _llama_cpp_dir = _get_llama_cpp_dir(_local_script_info)

    _local_script = _local_script_info[0] if _local_script_info is not None else None

    try:
        if _local_script is not None:
            logger.info(f"Unsloth: Using local convert_hf_to_gguf.py from {_local_script}")
            with open(_local_script, "rb") as f:
                original_content = f.read()
        elif not _converter_network_allowed():
            # The offline switches must gate this too, or an offline process still makes network requests.
            raise _ConverterSourcesIncomplete(
                f"Unsloth: No llama.cpp converter is available locally and this "
                f"process is offline (UNSLOTH_LLAMA_CPP_OFFLINE / UNSLOTH_OFFLINE). "
                f"Point UNSLOTH_LLAMA_CPP_SCRIPTS_DIR at a llama.cpp "
                f"checkout holding convert_hf_to_gguf.py, conversion/ and gguf-py/ "
                f"together, or unset the offline switch so the converter sources can "
                f"be staged."
            )
        else:
            # Retry with backoff: the upstream host can exceed the read timeout on slower networks.
            _last_err = None
            original_content = None
            for _attempt in range(3):
                try:
                    response = requests.get(
                        LLAMA_CPP_CONVERT_FILE, timeout = (10, 120)
                    )
                    response.raise_for_status()
                    original_content = response.content
                    break
                except requests.exceptions.RequestException as _err:
                    _last_err = _err
                    logger.warning(
                        f"Unsloth: convert_hf_to_gguf.py download attempt "
                        f"{_attempt + 1}/3 failed ({type(_err).__name__}: {_err}); retrying"
                    )
                    time.sleep(2 ** _attempt)
            if original_content is None:
                raise _last_err  # type: ignore[misc]

        # Scan before any patch, eval, write or run; use _trusted_local as passed, since it is part of the cache key.
        warn_on_suspicious_converter(
            original_content,
            _local_script if _local_script is not None else LLAMA_CPP_CONVERT_FILE,
            is_local_copy = _trusted_local,
            log = logger,
        )
        # The entrypoint executes conversion/ on import, so scan it even when the entrypoint is pinned.
        _scan_conversion_package(
            _llama_cpp_dir, is_local_copy = _trusted_local, entrypoint = original_content,
        )

        # Detect the layout before any import: `from conversion import ...` could resolve against the wrong directory.
        _layout = _detect_converter_layout(original_content, _llama_cpp_dir)
        logger.info(f"Unsloth: convert_hf_to_gguf layout detected: {_layout}")
        if _layout == "incomplete":
            # _resolve_staged_convert_script has already failed to supply a co-versioned tree by this point.
            raise _ConverterSourcesIncomplete(
                f"Unsloth: The llama.cpp converter at '{_llama_cpp_dir}' imports the "
                f"conversion/ package, but that package is not in that directory. "
                f"The entrypoint and its libraries have to come from the same llama.cpp "
                f"revision. {_incomplete_sources_remedy(_llama_cpp_dir)}"
            )
        logger.info("Unsloth: Identifying llama.cpp gguf supported architectures...")

        if _layout == "package":
            conv_init_py = os.path.join(_llama_cpp_dir, "conversion", "__init__.py")
            text_archs   = _extract_dict_keys_from_conversion_init(conv_init_py, "TEXT_MODEL_MAP")
            vision_archs = _extract_dict_keys_from_conversion_init(conv_init_py, "MMPROJ_MODEL_MAP")
            supported_types.update(text_archs)
            supported_types.update(vision_archs)
            if not supported_types:
                logger.warning(
                    "Unsloth: conversion/__init__.py parsed but TEXT_MODEL_MAP / "
                    "MMPROJ_MODEL_MAP yielded no architecture keys. The arch "
                    "allowlist will be empty; conversion will still attempt to run."
                )
        else:
            # The entrypoint may be downloaded from llama.cpp master at runtime, so parse it, never import it.
            text_archs, vision_archs = _extract_archs_from_monolith_source(original_content)
            supported_types.update(text_archs)
            supported_types.update(vision_archs)
            if not text_archs:
                logger.info("Unsloth: No TEXT model architectures found registered in the original script.")
            if not vision_archs:
                logger.info("Unsloth: No VISION model architectures found registered in the original script.")

        # Frozen because each is a cached return value.
        text_archs = frozenset(text_archs)
        vision_archs = frozenset(vision_archs)
        supported_types = frozenset(supported_types)

        if not supported_types:
             logger.warning(
                f"Unsloth: No supported architectures (TEXT or VISION) could be determined from the original script."
            )

    except _ConverterSourcesIncomplete:
        # Already actionable; wrapping it below would bury the point.
        raise
    except ConverterScanError:
        # A deliberate refusal under UNSLOTH_CONVERTER_SCAN_STRICT=1, not an introspection failure.
        raise
    except Exception as e:
         logger.error(f"Unsloth: Error during loading or introspecting the original script: {e}", exc_info=True)
         raise RuntimeError(f"Failed during loading/introspection of original script: {e}") from e


    try:
        patched_content = original_content
        # Snapshot after every patch so one that breaks the file can be dropped without discarding the others.
        _patch_stages = [("unpatched upstream script", original_content)]

        logger.info("Unsloth: Applying patches...")
        try:
            # Strip existing guards before scanning: they spell `gguf.X` themselves and would be found again.
            _unguarded_source = _GGUF_GUARD_BLOCK_PATTERN.sub(b"", patched_content)
            archs = list(set(re.findall(rb"[\n\s]gguf\.([\.A-Z\_0-9]{3,})[\n\s\,]", _unguarded_source)))
            archs = [x.decode("utf-8") for x in archs if not x.startswith(b"_")]
            _already_guarded = {
                name.decode("utf-8")
                for name in _GGUF_GUARD_PATTERN.findall(patched_content)
            }
            # Sorted, so a re-patch writes the same bytes rather than a set's order.
            archs = sorted(name for name in archs if name not in _already_guarded)
            if not archs and _GGUF_GUARD_LINE in patched_content:
                logger.info(
                    "Unsloth: gguf attribute guards already cover every referenced "
                    "attribute (idempotent skip)."
                )
            elif archs:
                _eol = _dominant_newline(patched_content)
                _eol_text = _eol.decode("utf-8")
                all_edits = _eol_text.join(
                    f"try: gguf.{x}{_eol_text}except AttributeError: gguf.{x} = None" for x in archs
                ).encode("utf-8")
                patched_content = re.sub(rb"(import gguf[ \t]*\r?\n)", rb"\1" + all_edits + _eol + _eol, patched_content, count=1)
                if original_content == patched_content and archs: logger.warning("Unsloth: gguf attribute patch did not seem to apply.")
            else: logger.info("Unsloth: No specific gguf attributes found to patch.")
        except Exception as e: logger.error(f"Unsloth: Error applying gguf attribute patch: {e}", exc_info=True); raise
        _patch_stages.append(("gguf attribute guards", patched_content))

        try:
            from .gguf_tokenizers_compat import patch_converter_source_for_tokenizers_v1
            patched_content = patch_converter_source_for_tokenizers_v1(patched_content)
        except Exception as e:
            logger.warning(f"Unsloth: tokenizers 1.x gguf-py compat patch skipped: {e}")
        _patch_stages.append(("tokenizers 1.x gguf-py compat", patched_content))

        try:
            from .gguf_tokenizers_compat import patch_converter_source_for_sentencepiece_protobuf
            patched_content = patch_converter_source_for_sentencepiece_protobuf(patched_content)
        except Exception as e:
            logger.warning(f"Unsloth: sentencepiece protobuf patch skipped: {e}")
        _patch_stages.append(("sentencepiece protobuf", patched_content))



        # In the package layout the branding target lives in conversion/base.py, so that file is patched in place.
        try:
            if _layout == "package":
                conv_base_py = os.path.join(_llama_cpp_dir, "conversion", "base.py")
                _branding_status = _apply_branding_patch_to_base(conv_base_py)
                if _branding_status == "applied":
                    logger.info(f"Unsloth: Metadata branding patch applied to {conv_base_py}.")
                elif _branding_status == "already-applied":
                    logger.info(f"Unsloth: Metadata branding patch already present in {conv_base_py} (idempotent skip).")
                else:
                    logger.warning(
                        f"Unsloth: Metadata branding patch target not found in {conv_base_py}. "
                        f"Upstream may have refactored Metadata.load again."
                    )
            elif _UNSLOTH_BRANDING_LINE in patched_content:
                # Without this check the regex matches again and appends another copy of the branding on every conversion.
                logger.info(
                    "Unsloth: Metadata branding patch already present in the converter "
                    "(idempotent skip)."
                )
            else:
                metadata_patch_applied = False
                _eol = _dominant_newline(patched_content)
                new_patched_content = re.sub(
                    rb"(self\.metadata \= gguf\.Metadata\.load\(.+?\))([\n\r]+([\s\t]{4,}))",
                    rb"\1" + _eol +
                    rb"\3if hasattr(self.metadata, 'quantized_by'): self.metadata.quantized_by = 'Unsloth'" + _eol +
                    rb"\3if hasattr(self.metadata, 'repo_url'): self.metadata.repo_url = 'https://huggingface.co/unsloth'" + _eol +
                    rb"\3if hasattr(self.metadata, 'tags'): self.metadata.tags = ['unsloth', 'llama.cpp']" + _eol +
                    rb"\2",
                    patched_content, count=1, flags=re.MULTILINE
                )
                if new_patched_content != patched_content: patched_content = new_patched_content; metadata_patch_applied = True
                if not metadata_patch_applied:
                     if re.search(rb"self\.metadata \= gguf\.Metadata\.load\(", patched_content): logger.warning("Unsloth: Metadata branding patch target found, but regex failed to apply.")
                     else: logger.warning("Unsloth: Metadata branding patch target 'self.metadata = gguf.Metadata.load(...)' not found.")
        except Exception as e: logger.error(f"Unsloth: Error applying metadata branding patch: {e}", exc_info=True); raise
        _patch_stages.append(("metadata branding", patched_content))


        # Package layouts may already handle the Qwen MoE num_experts aliases via find_hparam, so skip the legacy patch.
        try:
            _qwen_handled = False
            if _layout == "package":
                conv_qwen_py = os.path.join(_llama_cpp_dir, "conversion", "qwen.py")
                if os.path.isfile(conv_qwen_py) and _qwen_already_handles_expert_aliases(conv_qwen_py):
                    logger.info(
                        "Unsloth: Qwen2MoE expert-key alias already handled upstream "
                        "(conversion/qwen.py uses find_hparam([num_local_experts, num_experts])) "
                        "-- legacy patch skipped."
                    )
                    _qwen_handled = True

            if not _qwen_handled:
                new_patched_content, num_experts_patch_applied = _patch_num_experts(patched_content)

                if num_experts_patch_applied:
                    patched_content = new_patched_content
                else:
                    logger.warning("Unsloth: Qwen2MoE num_experts patch target not found.")

        except Exception as e:
            logger.error(f"Unsloth: Error applying Qwen2MoE num_experts patch: {e}", exc_info=True)
            raise
        _patch_stages.append(("Qwen2MoE num_experts alias", patched_content))

        if _layout == "package" and _patch_granite_layer_types(_llama_cpp_dir) == "applied":
            logger.info("Unsloth: Granite hybrid layer_types patch applied to conversion/granite.py.")

        try:
            patched_content, _hparams_status = _patch_checkpoint_hparams(patched_content, _layout)
            if _hparams_status == "pattern-missing":
                logger.warning("Unsloth: checkpoint hparams patch target `if __name__ == '__main__':` not found.")
        except Exception as e:
            logger.error(f"Unsloth: Error applying checkpoint hparams patch: {e}", exc_info=True)
            raise
        _patch_stages.append(("checkpoint hparams", patched_content))

        patched_content, _source_tokenizer_status = _patch_source_tokenizer(patched_content, _layout)
        if _source_tokenizer_status == "pattern-missing":
            logger.warning("Unsloth: source tokenizer patch target `if __name__ == '__main__':` not found.")
        _patch_stages.append(("source tokenizer", patched_content))

        patched_content, _large_writes_status = _patch_large_writes(patched_content)
        if _large_writes_status == "pattern-missing":
            logger.warning("Unsloth: large writes patch target `if __name__ == '__main__':` not found.")
        _patch_stages.append(("large writes", patched_content))

        patched_content, _large_tensors_status = _patch_large_tensors(patched_content)
        if _large_tensors_status == "pattern-missing":
            logger.warning("Unsloth: large tensors patch target `if __name__ == '__main__':` not found.")
        _patch_stages.append(("large tensors", patched_content))


        # Package and staged scripts must stay beside their own conversion/ and gguf-py/ to import the right revision.
        patched_dir = _llama_cpp_dir if (
            _layout == "package" or _is_converter_stage_dir(_llama_cpp_dir)
        ) else LLAMA_CPP_DEFAULT_DIR
        os.makedirs(patched_dir, exist_ok=True)
        patched_filename = os.path.join(patched_dir, f"{name}.py")

        # Never write a converter we just broke: fall back to the last content that still parses.
        _kept_label, _kept_content, _dropped_labels = _choose_content_to_write(_patch_stages)
        if _dropped_labels:
            logger.warning(
                f"Unsloth: Patched converter script is not valid Python - dropping "
                f"{', '.join(_dropped_labels)} and writing the content after "
                f"{_kept_label} instead."
            )
            patched_content = _kept_content
        pass

        logger.info(f"Unsloth: Saving patched script to {patched_filename}")
        # Atomic: this path is shared across processes, so a plain write could expose a half-written converter.
        _atomic_write_bytes(patched_filename, patched_content)

        logger.info("Unsloth: Parsing arguments from patched script...")
        flags = re.findall(rb"parser\.add_argument\([\s]*[\"\']([^\"\']{1,})[\'\"]", patched_content)
        if not flags: raise RuntimeError(f"Unsloth: Failed parsing {patched_filename} - no arguments found.")
        # Must stay the regex converter_scan vets with, since these defaults are passed to eval.
        defaults = RE_ARGPARSE_DEFAULT.findall(patched_content)
        all_flags = {}
        for flag_bytes, default_bytes in defaults:
            flag = flag_bytes.decode("utf-8").lstrip('-').replace("-", "_")
            default_str = default_bytes.decode("utf-8")
            try:
                if default_str == "store_true": default_val = False
                elif default_str == "store_false": default_val = True
                elif default_str == "None": default_val = None
                else: default_val = eval(default_str)
            except Exception: logger.warning(f"Could not eval default '{default_str}' for '{flag}'. Setting None."); default_val = None
            all_flags[flag] = default_val
        rest_flags = [fb.decode("utf-8").lstrip('-').replace("-", "_") for fb in flags if fb.decode("utf-8").lstrip('-').replace("-", "_") not in all_flags]
        essential_flags = ["model", "outfile", "outtype"]
        for flag in rest_flags:
            if flag not in essential_flags: all_flags[flag] = None
        for flag in essential_flags:
             if flag not in all_flags and flag not in rest_flags: logger.warning(f"Essential flag '{flag}' potentially missing."); all_flags[flag] = None
        logger.info("Unsloth: Successfully processed convert_hf_to_gguf.py.")
        return patched_filename, text_archs, vision_archs

    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Unsloth: Network error downloading `{LLAMA_CPP_CONVERT_FILE}`: {e}") from e
    except ImportError as e:
         raise RuntimeError(f"Unsloth: Import error during module loading: {e}") from e
    except Exception as e:
        logger.error(f"Unsloth: Unexpected error after introspection: {e}", exc_info=True)
        raise RuntimeError(f"Unsloth: Failed during patching/parsing of script content: {e}") from e
pass


# __wrapped__ is not forwarded: the inner function takes a private (name, _local_script_info) pair.
_download_convert_hf_to_gguf.cache_clear = _download_convert_hf_to_gguf_cached.cache_clear
_download_convert_hf_to_gguf.cache_info = _download_convert_hf_to_gguf_cached.cache_info
_download_convert_hf_to_gguf.cache_parameters = _download_convert_hf_to_gguf_cached.cache_parameters


# Keyed by tensor_mapping.py block; dt_bias is omitted as the converter renames it to dt_proj.bias.
_QWEN35_TENSOR_MAPPINGS = (
    ("ATTN_QKV",   "model.layers.{bid}.linear_attn.in_proj_qkv"),
    ("ATTN_GATE",  "model.layers.{bid}.linear_attn.in_proj_z"),
    ("SSM_BETA",   "model.layers.{bid}.linear_attn.in_proj_b"),
    ("SSM_ALPHA",  "model.layers.{bid}.linear_attn.in_proj_a"),
    ("SSM_CONV1D", "model.layers.{bid}.linear_attn.conv1d"),
    ("SSM_DT",     "model.layers.{bid}.linear_attn.dt_proj"),
    ("SSM_A",      "model.layers.{bid}.linear_attn.A_log"),
    ("SSM_NORM",   "model.layers.{bid}.linear_attn.norm"),
    ("SSM_OUT",    "model.layers.{bid}.linear_attn.out_proj"),
)


def _patch_tensor_mapping_for_qwen35(llama_cpp_dir: str):
    """Add Qwen3.5 aliases to a local gguf-py that may be older than the converter fetched from master."""
    tensor_mapping_path = os.path.join(llama_cpp_dir, "gguf-py", "gguf", "tensor_mapping.py")
    if not os.path.isfile(tensor_mapping_path):
        return
    try:
        with open(tensor_mapping_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return

    content = "".join(lines)
    missing = [(block, name) for block, name in _QWEN35_TENSOR_MAPPINGS if f'"{name}"' not in content]
    if not missing:
        return

    new_lines = []
    for line in lines:
        new_lines.append(line)
        stripped = line.strip()
        for block, name in missing:
            if stripped == f"MODEL_TENSOR.{block}: (":
                indent = line[: len(line) - len(line.lstrip())] + "    "
                new_lines.append(f'{indent}"{name}",  # qwen3.5\n')
                break

    if new_lines == lines:
        return
    patched = "".join(new_lines)
    try:
        ast.parse(patched)
    except SyntaxError:
        logger.warning("Unsloth: Qwen3.5 tensor_mapping.py patch produced invalid syntax, leaving file unchanged.")
        return
    # Atomic: this runs outside the patcher cache, so two exports can reach it at once.
    _atomic_write_bytes(tensor_mapping_path, patched.encode("utf-8"))


_OLD_LAYER_NAMES = (
    # Until 3 December 2026. Without a ratio llama.cpp attends to every token instead of the indexed ones.
    ("qwen4exp.py", b'== "full_attention"', (
        (b'ratio if layer_types[i] == "full_attention" else 0', b'0 if layer_types[i] == "linear_attention" else ratio'),
    )),
    # Until 26 August 2026. Nemotron-H then has neither Mamba nor attention layers.
    ("nemotron.py", b'== "mamba"', (
        (b'if val == "mamba"]', b'if val in ("mamba", "linear_attention")]'),
        (b'if val == "attention"]', b'if val in ("attention", "full_attention")]'),
    )),
)


def _patch_old_layer_names(llama_cpp_dir: str):
    for name, old_name, edits in _OLD_LAYER_NAMES:
        path = os.path.join(llama_cpp_dir, "conversion", name)
        try:
            with open(path, "rb") as f: content = f.read()
        except OSError:
            continue
        patched = content
        for old, new in edits: patched = patched.replace(old, new)
        error = "its text is not the one Unsloth knows" if old_name in patched else None
        try:
            if patched != content: _atomic_write_bytes(path, patched)
        except OSError as e:
            error = e
        if error is not None:
            logger.warning(
                f"Unsloth: {path} only knows the old names of some layers and could not be corrected "
                f"({error}). GGUF files of this model family can be wrong: please use a newer llama.cpp."
            )


def _split_str_to_n_bytes(split_str: str) -> int:
    # All Unsloth Zoo code licensed under LGPLv3
    if split_str.endswith("K"):
        n = float(split_str[:-1]) * 1000
    elif split_str.endswith("M"):
        n = float(split_str[:-1]) * 1000 * 1000
    elif split_str.endswith("G"):
        n = float(split_str[:-1]) * 1000 * 1000 * 1000
    elif split_str.isnumeric():
        n = float(split_str)
    else:
        raise ValueError(f"Invalid split size: {split_str}, must be a number, optionally followed by K, M, or G")

    if n < 0:
        raise ValueError(f"Invalid split size: {split_str}, must be positive")

    return n
pass


def _convert_to_gguf(command, output_filename, print_output = False, print_outputs = None):
    # All Unsloth Zoo code licensed under LGPLv3
    import datetime
    datetime = datetime.datetime.today().strftime("%Y-%m-%d")

    popen = subprocess.Popen(
        command,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        universal_newlines = True,
        encoding = "utf-8",
        errors = "replace",
        shell = True,
    )
    ProgressBar._instances.clear()

    progress_bar = None
    chat_template_line = 0
    stop_chat_template = False
    metadata = {}

    for line in iter(popen.stdout.readline, ""):
        if line.startswith("Writing:"):
            if progress_bar is None:
                progress_bar = ProgressBar(total = 100, position = 0, leave = True, desc = "Unsloth: GGUF conversion")

            desc = re.findall(r"([\d]{1,3})\%.+?([\d\.].+?\])", line)
            if len(desc) == 1 and len(desc[0]) == 2:
                percentage, info = desc[0]
                progress_bar.update(int(percentage) - progress_bar.n)
                info = re.findall(r"([\d\.]{1,}(?:K|M|G)\/[\d\.]{1,}(?:K|M|G))", info)
                if len(info) != 0: progress_bar.set_postfix_str(info[0])
                continue
            pass

        elif line.startswith("INFO:gguf.gguf_writer") and "total_size = " in line:
            name = re.findall(r"INFO:gguf\.gguf_writer:([^\:]{1,})\:", line)
            if len(name) == 1:
                name = name[0]
                x = re.findall(r"total_size = ([\d\.]{1,}(?:K|M|G))", line)
                if len(x) == 1:
                    try:
                        total_size = _split_str_to_n_bytes(x[0])
                    except Exception as error:
                        popen.terminate()
                        raise RuntimeError(error)
                    metadata[name] = (total_size, x[0],)
                pass
            pass

        elif line.startswith((datetime, "WARNING:", "INFO:numexpr")):
            continue

        elif line.startswith("INFO:hf-to-gguf:blk"):
            continue

        elif line.startswith("INFO:gguf.vocab:Setting chat_template"):
            chat_template_line = 1

        if chat_template_line != 0: chat_template_line += 1

        if chat_template_line >= 10:
            if line.startswith("INFO:hf-to-gguf:"):
                chat_template_line = 0
            else:
                if not stop_chat_template:
                    print("..... Chat template truncated .....\n")
                stop_chat_template = True
                continue
            pass
        pass

        if line.startswith("INFO:"): line = "Unsloth GGUF:" + line[len("INFO:"):]

        if print_output: print(line, flush = True, end = "")
        if print_outputs is not None: print_outputs.append(line)
    pass

    if progress_bar is not None: progress_bar.close()
    popen.stdout.close()
    return_code = popen.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)
    pass

    if len(metadata) != 0:
        for output_filename, (total_size, x,) in metadata.items():
            actual_size = os.path.getsize(output_filename)

            ratio = actual_size / total_size
            if ratio <= 0.9 or ratio >= 1.1:
                raise RuntimeError(
                    "Unsloth: Failed converting to GGUF since we do not have enough disk space!\n"\
                    f"We need {total_size} bytes but we managed to find only {actual_size} bytes!"
                )
            pass

            line = f"Unsloth: Converted to {output_filename} with size = {x}\n"
            if print_output: print(line, flush = True, end = "")
            if print_outputs is not None: print_outputs.append(line)
    else:
        raise RuntimeError(
            "Unsloth: Failed converting to GGUF since we did not create an GGUF files?"
        )
    return list(metadata.keys())
pass


def check_quantization_type(quantization_type = "Q8_0"):
    # All Unsloth Zoo code licensed under LGPLv3
    assert(type(quantization_type) is str)
    quantization_type = quantization_type.lower()
    SUPPORTED_GGUF_TYPES = frozenset(("f32", "f16", "bf16", "q8_0"))
    if quantization_type not in SUPPORTED_GGUF_TYPES:
        raise RuntimeError(
            f"Unsloth: `{quantization_type}` quantization type is not supported.\n"\
            f"The following quantization types are supported: `{list(SUPPORTED_GGUF_TYPES)}`"
        )
    pass
    size_multiplier = {
        "q8_0" : 0.5,
        "f32"  : 2.0,
        "f16"  : 1.0,
        "bf16" : 1.0,
    }
    return quantization_type, size_multiplier[quantization_type]
pass


def check_max_shard_size(max_shard_size = "50GB"):
    # All Unsloth Zoo code licensed under LGPLv3
    assert(type(max_shard_size) is str)
    if max_shard_size.endswith("B"): max_shard_size = max_shard_size[:-1]
    try:
        _split_str_to_n_bytes(max_shard_size)
    except:
        raise TypeError(f"Unsloth: Shard size must be in GB, but `{max_shard_size}` is not")
    return max_shard_size
pass


# Installed only by install_llama_cpp(), which is skipped when llama.cpp already exists, so they can be stale.
_CONVERTER_PYTHON_DEPS = ("gguf", "protobuf", "sentencepiece", "mistral_common")

# Markers of a broken converter env; only these trigger auto-repair, genuine model errors surface as-is.
_CONVERTER_DEP_ERROR_MARKERS = (
    "ModuleNotFoundError",
    "No module named",
    "ImportError",
    "cannot import name",
    "DLL load failed",      # common Windows broken-package symptom
    "undefined symbol",
)


def _looks_like_converter_dep_error(text):
    # All Unsloth Zoo code licensed under LGPLv3
    if not text: return False
    return any(marker in text for marker in _CONVERTER_DEP_ERROR_MARKERS)


def _reinstall_converter_deps(python_exe, print_output = False):
    # All Unsloth Zoo code licensed under LGPLv3
    if print_output:
        print(
            f"Unsloth: The GGUF converter environment looks broken (stale/missing "
            f"package). Reinstalling {', '.join(_CONVERTER_PYTHON_DEPS)} and retrying..."
        )
    def _run(cmd):
        return subprocess.run(cmd, encoding="utf-8", errors="replace",
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    install = [python_exe, "-m", "pip", "install", "--upgrade", "--force-reinstall",
               *_CONVERTER_PYTHON_DEPS]
    result = _run(install)
    # Some envs (eg uv-created venvs) ship without pip; bootstrap it once.
    if result.returncode != 0 and "no module named pip" in (result.stdout or "").lower():
        _run([python_exe, "-m", "ensurepip", "--upgrade"])
        result = _run(install)
    return result


def _require_safe_bin_checkpoint_load(input_folder):
    # The converter loads the .bin too.
    input_folder = Path(input_folder)
    if any(input_folder.glob("model*.safetensors")) or not any(input_folder.glob("pytorch_model*.bin")):
        return
    require_safe_torch_load(f"{input_folder} (pytorch_model*.bin only)", "save the model as safetensors", torch)


def _has_mtp_weight_tensors(input_folder, num_layers):
    input_folder = Path(input_folder)
    _layer_re = re.compile(r"^(?:model\.)?layers\.(\d+)\.")

    def _is_mtp(name):
        # Match the converter's TextModel.filter_tensors normalization.
        name = name.replace("language_model.", "")
        if name.startswith(("mtp.", "model.mtp.")):
            return True
        m = _layer_re.match(name)
        return m is not None and int(m.group(1)) >= num_layers

    def _inspection_error(path):
        return RuntimeError(
            f"Unsloth: Could not inspect `{path.name}` for MTP tensors; "
            "`config.json` was not changed."
        )

    def _names_from_index(index_path):
        try:
            with index_path.open("r", encoding = "utf-8") as f:
                index = json.load(f)
        except Exception as error:
            raise _inspection_error(index_path) from error
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise _inspection_error(index_path)
        return weight_map.keys()

    parts = sorted(input_folder.glob("model*.safetensors"))
    if parts:
        index_path = input_folder / "model.safetensors.index.json"
        # llama.cpp prefers the index over model.safetensors when any safetensors part exists.
        if index_path.is_file():
            return any(_is_mtp(name) for name in _names_from_index(index_path))
        from safetensors import safe_open

        for part in parts:
            try:
                with safe_open(part, framework = "pt", device = "cpu") as f:
                    if any(_is_mtp(name) for name in f.keys()):
                        return True
            except Exception as error:
                raise _inspection_error(part) from error
        return False

    parts = sorted(input_folder.glob("pytorch_model*.bin"))
    if parts:
        index_path = input_folder / "pytorch_model.bin.index.json"
        if index_path.is_file():
            return any(_is_mtp(name) for name in _names_from_index(index_path))
        if torch is None:
            raise RuntimeError("Unsloth: PyTorch is required to inspect `.bin` model weights.")
        _require_safe_bin_checkpoint_load(input_folder)
        for part in parts:
            try:
                state_dict = torch.load(
                    part,
                    map_location = "cpu",
                    mmap = True,
                    weights_only = True,
                )
            except Exception as error:
                raise _inspection_error(part) from error
            if isinstance(state_dict, dict) and isinstance(state_dict.get("state_dict"), dict):
                state_dict = state_dict["state_dict"]
            if not isinstance(state_dict, dict):
                raise _inspection_error(part)
            if any(_is_mtp(name) for name in state_dict):
                return True
    return False


def _converter_supports_option(converter_location, option):
    try:
        source = Path(converter_location).read_bytes()
    except (OSError, TypeError, ValueError):
        return False
    return re.search(
        rb"parser\.add_argument\([^)]*[\"']" + re.escape(option.encode()) + rb"[\"']",
        source,
        flags = re.DOTALL,
    ) is not None


def _converter_supports_no_mtp(converter_location):
    return _converter_supports_option(converter_location, "--no-mtp")


def _sentence_transformers_dense(input_folder, architecture):
    """Omits LFM2's 1_Dense, which llama.cpp always keeps."""
    def _read(*path):
        with open(os.path.join(input_folder, *path), "r", encoding = "utf-8") as f:
            return json.load(f)
    try:
        return {
            module["path"]: {**_read(module["path"], "config.json"), "type": module["type"]}
            for module in _read("modules.json")
            if module["type"].endswith(".Dense")
            and not (module["path"] == "1_Dense" and str(architecture).startswith("Lfm2"))
        }
    except Exception:
        return {}


def _converter_keeps_dense(input_folder, dense, config, converter_location):
    # The converter silently drops a bias, activation or residual, and llama.cpp's vectors need the encoder's width.
    old_name = "sentence_transformers.models.Dense"
    return (
        config.get("architectures") == ["Gemma3TextModel"]
        and list(dense) == ["2_Dense", "3_Dense"]
        and dense["3_Dense"].get("out_features") == config.get("hidden_size")
        and all(
            layer.get("bias") is False
            and not layer.get("use_residual")
            and str(layer.get("activation_function")).endswith(".Identity")
            and os.path.isfile(os.path.join(input_folder, path, "model.safetensors"))
            for path, layer in dense.items()
        )
        and _converter_supports_option(converter_location, "--sentence-transformers-dense-modules")
        # Converters before April 2026 knew only the pre-5.4 sentence-transformers type name.
        and (
            all(layer["type"] == old_name for layer in dense.values())
            or f'== "{old_name}"'.encode() not in Path(converter_location).read_bytes()
        )
    )


def _find_bitsandbytes_quantization(config, _path = "config.json"):
    """Path of a bitsandbytes `quantization_config`, searched recursively as VLMs nest it in a sub-config, or None."""
    if not isinstance(config, dict):
        return None
    quant = config.get("quantization_config")
    if isinstance(quant, dict):
        method = quant.get("quant_method")
        # Older checkpoints omit quant_method and only carry the bnb flags.
        if method == "bitsandbytes" or (
            method is None
            and ("load_in_4bit" in quant or "load_in_8bit" in quant)
        ):
            return _path
    for key, value in config.items():
        if key == "quantization_config" or not isinstance(value, dict):
            continue
        found = _find_bitsandbytes_quantization(value, f"{_path}[{key!r}]")
        if found is not None:
            return found
    return None


def _converter_was_oom_killed(exc):
    if getattr(exc, "returncode", None) in (-9, 137):
        return True
    return "sigkill" in f"{exc}".lower()


# Matches one line only, so a failure that merely names the counter does not match.
_MTP_INFERENCE_ASSERTION = re.compile(
    r"\bassert\b[^\r\n]*\bopt_num_mtp_layers[^\S\r\n]*!=[^\S\r\n]*0"
)


def _converter_needs_no_mtp(text):
    """Did the converter abort while inferring an MTP head it could not find?"""
    if not text: return False
    return _MTP_INFERENCE_ASSERTION.search(text) is not None


def _converter_rejected_no_mtp(text):
    """Did the converter refuse `--no-mtp` because this architecture has no MTP?"""
    if not text: return False
    for line in text.splitlines():
        low = line.lower()
        if "--mtp" not in low and "--no-mtp" not in low and "--no-nextn" not in low:
            continue
        if "not supported" in low or "only supported" in low:
            return True
    return False


def _drop_no_mtp(command):
    if "--no-mtp" not in command: return None
    return [token for token in command if token != "--no-mtp"]


def _add_no_mtp(command):
    if "--no-mtp" in command: return None
    # The positional model directory must stay last.
    return command[:-1] + ["--no-mtp", command[-1]]


def _checkpoint_has_mtp_tensors(input_folder, num_layers):
    """Ignores the config's MTP declaration, since checkpoints that hit the converter's MTP assertion declare none."""
    if not isinstance(num_layers, int) or isinstance(num_layers, bool) or num_layers <= 0:
        return False
    try:
        return _has_mtp_weight_tensors(input_folder, num_layers)
    except Exception:
        return False


def _retry_with_temp_file(command):
    """Drops the split options, since llama.cpp refuses `--use-temp-file` with splitting; None if already set."""
    if "--use-temp-file" in command:
        return None
    out = []
    drop_value = False
    for token in command:
        if drop_value:
            drop_value = False
            # Only its value: a flag here means the previous one had none.
            if not str(token).startswith("--"):
                continue
        if token in ("--split-max-size", "--split-max-tensors"):
            drop_value = True
            continue
        out.append(token)
    # The trailing model path must stay last.
    return out[:-1] + ["--use-temp-file"] + out[-1:]


def _gguf_output_paths(output_file):
    basename_without_gguf = os.path.splitext(output_file)[0]
    shard_pattern = re.compile(
        re.escape(os.path.basename(basename_without_gguf)) + r'-(\d{5})-of-(\d{5})\.gguf'
    )
    parent_dir = os.path.dirname(output_file) or '.'
    paths = [output_file]
    try:
        # fullmatch, not search: matches get deleted, and a loose match would take a neighbour's shards.
        paths += sorted(os.path.join(parent_dir, f) for f in os.listdir(parent_dir)
                        if shard_pattern.fullmatch(f))
    except OSError:
        pass
    return paths


def _remove_gguf_outputs(output_file):
    """The converter leaves truncated files on failure, and callers upload every *.gguf in the directory."""
    for path in _gguf_output_paths(output_file):
        try:
            os.remove(path)
        except OSError:
            pass


# The entrypoint's sibling gguf-py outranks PYTHONPATH, and versions mislead, so probe symbols (unsloth#3581).

# Cap so an unexpected directory cannot turn the preflight into a filesystem walk.
_GGUF_REQUIREMENT_SCAN_LIMIT = 200

# Anchored on a `gguf` name, since a model-side AttributeError has the same shape.
_GGUF_SKEW_SIGNATURES = (
    re.compile(r"cannot import name ['\"]([^'\"]+)['\"] from ['\"](gguf[\w\.]*)['\"]"),
    re.compile(r"module ['\"](gguf[\w\.]*)['\"] has no attribute ['\"]([^'\"]+)['\"]"),
    re.compile(r"No module named ['\"](gguf[\w\.]*)['\"]"),
)

# This error names the class but not the package, so the class is matched against the requirement chains.
_GGUF_ATTRIBUTE_ERROR = re.compile(
    r"(?:type object|object) ['\"]([\w]+)['\"] has no attribute ['\"]([^'\"]+)['\"]"
)


def _looks_like_gguf_skew(text, requirements = ()):
    """Without `requirements`, a bare attribute error is never attributed to gguf."""
    if not text:
        return False
    if "gguf" not in text:
        return False
    if any(pattern.search(text) for pattern in _GGUF_SKEW_SIGNATURES):
        return True
    owners = set()
    for requirement in requirements or ():
        parts = str(requirement).split(".")
        owners.update(parts[1:-1])
    if not owners:
        return False
    return any(
        match.group(1) in owners for match in _GGUF_ATTRIBUTE_ERROR.finditer(text)
    )


def _importable_gguf_py(directory):
    """Requires the package __init__, since a gguf-py directory can exist but be empty."""
    if not directory:
        return None
    candidate = os.path.join(directory, "gguf-py")
    if os.path.isfile(os.path.join(candidate, "gguf", "__init__.py")):
        return candidate
    return None


def _gguf_requirements_from_source(source_bytes):
    """Returns (certain, advisory): certain names are evaluated at import, advisory ones may never run."""
    certain, advisory = set(), set()
    try:
        tree = ast.parse(source_bytes)
    except Exception:
        return certain, advisory

    def chain(node):
        """Longest dotted expression rooted at the bare name `gguf`, else None."""
        parts = []
        cursor = node
        while isinstance(cursor, ast.Attribute):
            parts.append(cursor.attr)
            cursor = cursor.value
        if isinstance(cursor, ast.Name) and cursor.id == "gguf" and parts:
            return "gguf." + ".".join(reversed(parts))
        return None

    # Annotations evaluate at import only before Python 3.14 (PEP 649) and without the PEP 563 future import.
    annotations_eager = sys.version_info < (3, 14) and not any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in getattr(tree, "body", [])
    )

    def _eagerly_evaluated_signature(function, annotations_eager):
        pieces = []
        pieces.extend(getattr(function, "decorator_list", []) or [])
        arguments = getattr(function, "args", None)
        if arguments is not None:
            pieces.extend(arguments.defaults or [])
            pieces.extend([item for item in (arguments.kw_defaults or []) if item is not None])
            if annotations_eager:
                if getattr(function, "returns", None) is not None:
                    pieces.append(function.returns)
                for group in ("posonlyargs", "args", "kwonlyargs"):
                    for argument in getattr(arguments, group, []) or []:
                        if argument.annotation is not None:
                            pieces.append(argument.annotation)
                for single in (arguments.vararg, arguments.kwarg):
                    if single is not None and single.annotation is not None:
                        pieces.append(single.annotation)
        return pieces

    def visit_expression(expression, eager):
        visit(ast.Module(body = [ast.Expr(value = expression)], type_ignores = []), eager)

    def visit_body(function, eager):
        for statement in function.body if isinstance(function.body, list) else [
            ast.Expr(value = function.body)
        ]:
            visit(ast.Module(body = [statement], type_ignores = []), eager)

    def visit(node, eager):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ImportFrom):
                module = child.module or ""
                if module == "gguf" or module.startswith("gguf."):
                    for alias in child.names:
                        target = certain if eager else advisory
                        target.add(module if alias.name == "*" else f"{module}.{alias.name}")
                continue
            if isinstance(child, ast.Import):
                for alias in child.names:
                    if alias.name == "gguf" or alias.name.startswith("gguf."):
                        (certain if eager else advisory).add(alias.name)
                continue
            if isinstance(child, ast.Attribute):
                expression = chain(child)
                if expression is not None:
                    (certain if eager else advisory).add(expression)
                    # Inner Attribute nodes are prefixes; the probe resolves those itself.
                    continue
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                # Decorators and defaults run at import time; only the body demotes.
                for piece in _eagerly_evaluated_signature(child, annotations_eager):
                    visit_expression(piece, eager)
                visit_body(child, False)
            elif isinstance(child, ast.Try):
                # A try body may probe for a symbol on purpose, so it is advisory; finally always runs.
                for part in (child.body, child.handlers, child.orelse):
                    for statement in part:
                        visit(ast.Module(body = [statement], type_ignores = []), False)
                for statement in child.finalbody:
                    visit(ast.Module(body = [statement], type_ignores = []), eager)
            elif isinstance(child, ast.If) and _is_type_checking_test(child.test):
                # A TYPE_CHECKING body never executes at run time; the else branch does.
                for statement in child.body:
                    visit(ast.Module(body = [statement], type_ignores = []), False)
                for statement in child.orelse:
                    visit(ast.Module(body = [statement], type_ignores = []), eager)
            elif isinstance(child, ast.If):
                # At most one branch runs, so both are advisory; the test always runs.
                visit_expression(child.test, eager)
                for statement in list(child.body) + list(child.orelse):
                    visit(ast.Module(body = [statement], type_ignores = []), False)
            else:
                visit(child, eager)

    visit(tree, True)
    return certain, advisory - certain


def _is_type_checking_test(test):
    """True only for an `if` test that is provably false at import time."""
    if isinstance(test, ast.Constant):
        return test.value is False
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _extract_dict_values_from_conversion_init(conv_init_path, dict_name):
    mapping = {}
    try:
        with open(conv_init_path, "rb") as f:
            tree = ast.parse(f.read())
    except Exception:
        return mapping
    def _harvest(value):
        if not isinstance(value, ast.Dict):
            return
        for key, item in zip(value.keys, value.values):
            if (isinstance(key, ast.Constant) and isinstance(key.value, str)
                    and isinstance(item, ast.Constant) and isinstance(item.value, str)):
                mapping[key.value] = item.value
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == dict_name:
                    _harvest(node.value)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == dict_name:
                _harvest(node.value)
    return mapping


def _conversion_modules_for(conversion_dir, architecture, is_vlm = None):
    """Conversion modules imported eagerly for this architecture; load_all_models only warns if the rest fail."""
    eager = [os.path.join(conversion_dir, "__init__.py"),
             os.path.join(conversion_dir, "base.py")]
    modules = [path for path in eager if os.path.isfile(path)]
    if not architecture:
        return modules
    conv_init = os.path.join(conversion_dir, "__init__.py")
    selected = set()
    for dict_name in _conversion_maps_in_play(is_vlm):
        module = _extract_dict_values_from_conversion_init(conv_init, dict_name).get(architecture)
        if module:
            selected.add(module)
    for module in sorted(selected):
        path = os.path.join(conversion_dir, f"{module}.py")
        if os.path.isfile(path):
            modules.append(path)
    return modules


def _conversion_maps_in_play(is_vlm):
    """Every export runs the text half; only a VLM export adds the projector. None means both."""
    if is_vlm is False:
        return ("TEXT_MODEL_MAP",)
    return ("TEXT_MODEL_MAP", "MMPROJ_MODEL_MAP")


def _converter_architecture_maps(script_path, architecture, is_vlm = None):
    """Names of the maps listing the architecture; an empty set may also mean the maps could not be read."""
    if not architecture:
        return set()
    try:
        with open(script_path, "rb") as f:
            entry_source = f.read()
    except OSError:
        return set()
    if b"from conversion import" not in entry_source:
        return set()
    conversion_dir = os.path.join(os.path.dirname(script_path) or ".", "conversion")
    conv_init = os.path.join(conversion_dir, "__init__.py")
    if not os.path.isfile(conv_init):
        return set()
    return {
        dict_name
        for dict_name in _conversion_maps_in_play(is_vlm)
        if architecture in _extract_dict_values_from_conversion_init(conv_init, dict_name)
    }


def _converter_maps_architecture(script_path, architecture, required_maps = None):
    """Returns True unless the converter's own maps give positive evidence that the architecture is absent."""
    if not architecture:
        return True
    # A conversion package beside a monolith entrypoint is not that entrypoint's dispatch table.
    try:
        with open(script_path, "rb") as f:
            entry_source = f.read()
    except OSError:
        return True
    if b"from conversion import" not in entry_source:
        return True
    conversion_dir = os.path.join(os.path.dirname(script_path) or ".", "conversion")
    conv_init = os.path.join(conversion_dir, "__init__.py")
    if not os.path.isfile(conv_init):
        return True
    mapped = {
        dict_name: _extract_dict_values_from_conversion_init(conv_init, dict_name)
        for dict_name in ("TEXT_MODEL_MAP", "MMPROJ_MODEL_MAP")
    }
    if not any(mapped.values()):
        return True
    if required_maps:
        return all(architecture in mapped.get(name, {}) for name in required_maps)
    return any(architecture in one for one in mapped.values())


def _converter_gguf_requirements(script_path, architecture = None, is_vlm = None):
    """Returns hashable (certain, advisory) tuples; modules not imported for `architecture` are advisory only."""
    certain, advisory = set(), set()
    sources = [script_path]
    advisory_sources = []
    try:
        with open(script_path, "rb") as f:
            entry_source = f.read()
    except OSError:
        entry_source = b""
    # A monolith entrypoint places no requirement on a conversion/ package beside it.
    conversion_dir = os.path.join(os.path.dirname(script_path) or ".", "conversion")
    if b"from conversion import" in entry_source and os.path.isdir(conversion_dir):
        imported = _conversion_modules_for(conversion_dir, architecture, is_vlm)
        sources.extend(imported)
        imported_set = {os.path.abspath(path) for path in imported}
        try:
            names = sorted(os.listdir(conversion_dir))
        except OSError:
            names = []
        for name in names[:_GGUF_REQUIREMENT_SCAN_LIMIT]:
            path = os.path.join(conversion_dir, name)
            if name.endswith(".py") and os.path.abspath(path) not in imported_set:
                advisory_sources.append(path)
    for path in sources:
        try:
            with open(path, "rb") as f:
                source = f.read()
        except OSError:
            continue
        module_certain, module_advisory = _gguf_requirements_from_source(source)
        certain |= module_certain
        advisory |= module_advisory
    # These modules are imported only by load_all_models, which swallows errors.
    for path in advisory_sources:
        try:
            with open(path, "rb") as f:
                source = f.read()
        except OSError:
            continue
        module_certain, module_advisory = _gguf_requirements_from_source(source)
        advisory |= module_certain
        advisory |= module_advisory
    return tuple(sorted(certain)), tuple(sorted(advisory - certain))


# Runs in the child: imports the longest importable module prefix, then resolves the rest with getattr.
_GGUF_PROBE_SOURCE = r"""
import importlib, json, os, sys

converter = sys.argv[1]
# On stdin, not in argv. The requirement list is one name per conversion/ module
# and grows with every architecture llama.cpp adds (462 names, 16.8 KB of argv on
# the b10909 bundle), while Windows caps a CreateProcess command line at 32767
# characters. stdin has no such ceiling.
requirements = json.loads(sys.stdin.read() or "[]")

# Rebuild the sys.path the CONVERTER will have, or the probe reports a `gguf` the
# conversion never uses. Only the implicit `-c` entry goes: an explicit '.' on
# PYTHONPATH is the caller's, and the converter honours it. Dropped here rather
# than left to PYTHONSAFEPATH because that is ignored before 3.11, where refusing
# the tree later cannot unrun the `./gguf/__init__.py` this child already executed
# with the parent's token.
if not getattr(sys.flags, "safe_path", False) and sys.path and \
    sys.path[0] in ("", os.getcwd()):
    del sys.path[0]
# sys.path now starts at PYTHONPATH, so only the converter's own mode decides where
# its tree lands: a script has its directory at 0 and inserts the sibling at 1,
# ahead of all PYTHONPATH, while safe-path mode removes that slot and drops the
# sibling behind PYTHONPATH's first entry. argv[2] reports which; before 3.11 the
# converter is always plain.
converter_safe = (sys.version_info >= (3, 11)
                  and len(sys.argv) > 2 and sys.argv[2] == "1")
if converter:
    # A symlinked converter has two directories and each slot wants its own: the
    # entrypoint self-locates through `__file__` (the link), while CPython prepends
    # the script's directory "if it's a symbolic link, resolve symbolic links"
    # (sys.path docs). That resolution is POSIX only -- measured on windows-latest,
    # a script reached through a link keeps the LINK's directory at sys.path[0] --
    # so asking realpath there would model a slot the real run does not have.
    converter_dir = os.path.dirname(os.path.abspath(converter))
    script_dir = os.path.dirname(
        os.path.abspath(converter) if os.name == "nt" else os.path.realpath(converter)
    )
    if "NO_LOCAL_GGUF" not in os.environ:
        sys.path.insert(1 if converter_safe else 0,
                        os.path.join(converter_dir, "gguf-py"))
    # Outside the NO_LOCAL_GGUF branch: suppressing the sibling insert does not take
    # the script's own directory off the real run's path, and a `gguf` sitting there
    # outranks the sibling.
    if not converter_safe:
        sys.path.insert(0, script_dir)

def resolve(expression):
    parts = expression.split(".")
    module = None
    index = 0
    for stop in range(len(parts), 0, -1):
        try:
            module = importlib.import_module(".".join(parts[:stop]))
        except Exception:
            continue
        index = stop
        break
    if module is None:
        return False
    target = module
    for attribute in parts[index:]:
        try:
            target = getattr(target, attribute)
        except Exception:
            return False
    return True

# The sentinel is what makes the report identifiable as ours. The parent reads the
# last brace-line of stdout, and anything the converter's imports print there would
# otherwise be parsed as a report: a dict with no "missing" key reads as "nothing
# missing", which ranks an unprobed candidate as a perfect match and switches the
# converter on the strength of a line we never wrote.
report = {"unsloth_gguf_probe": 1, "missing": [], "location": None, "version": None}
try:
    import gguf
    report["location"] = getattr(gguf, "__file__", None)
except Exception as error:
    report["error"] = "%s: %s" % (type(error).__name__, error)
    print(json.dumps(report))
    raise SystemExit(0)
try:
    import importlib.metadata as metadata
    report["version"] = metadata.version("gguf")
except Exception:
    pass
try:
    tree = os.path.dirname(os.path.dirname(os.path.abspath(gguf.__file__)))
    with open(os.path.join(tree, "pyproject.toml")) as handle:
        for line in handle:
            if line.strip().startswith("version"):
                report["version"] = line.split("=", 1)[1].strip().strip('"\'')
                break
except Exception:
    pass
for expression in requirements:
    if not resolve(expression):
        report["missing"].append(expression)
print(json.dumps(report))
"""


def _probe_child_gguf(python_exe, env, requirements, converter_location = None, timeout = 120):
    """Report which `gguf` the child resolves and what it lacks, or None when the probe could not run."""
    # `python -c` puts the CWD on sys.path, where a planted `gguf` would win; PYTHONSAFEPATH needs Python 3.11+.
    env = dict(env) if env is not None else dict(os.environ)
    # Read before we set our own: the probe must mirror the converter child's safe-path mode.
    converter_safe = "1" if env.get("PYTHONSAFEPATH") else "0"
    env["PYTHONSAFEPATH"] = "1"
    try:
        completed = subprocess.run(
            [python_exe, "-c", _GGUF_PROBE_SOURCE,
             str(converter_location or ""), converter_safe],
            # On stdin, since Windows caps the command line length.
            input = json.dumps(list(requirements)),
            env = env,
            stdout = subprocess.PIPE,
            stderr = subprocess.PIPE,
            encoding = "utf-8",
            errors = "replace",
            timeout = timeout,
        )
    except Exception as error:
        logger.debug("Unsloth: gguf preflight probe could not run (%s).", error)
        return None
    for line in reversed((completed.stdout or "").splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except Exception:
            continue
        # Without the sentinel, any other JSON the child prints would read as nothing missing.
        if isinstance(parsed, dict) and parsed.get("unsloth_gguf_probe") == 1:
            return parsed
    logger.debug(
        "Unsloth: gguf preflight probe returned no report (exit %s).", completed.returncode
    )
    return None


def asset_link_stays_in_the_model(file, source):
    """Refuse sidecar symlinks that leave the model, which could expose a credential file; HF cache blobs pass."""
    try:
        if not file.is_symlink():
            return True
        source = Path(source).resolve()
        roots = [source]
        for parent in (source, *source.parents):
            if parent.name == "snapshots":
                roots.append(parent.parent)
                # huggingface_hub >= 1.32 shares Xet blobs cache-wide in <cache>/blobs.
                roots.append(parent.parent.parent / "blobs")
                break
        target = file.resolve()
        return any(target.is_relative_to(root) for root in roots)
    except OSError:
        return False


def _find_tokenizer_model(source, options, token, sentencepiece):
    if not source or not isinstance(source, (str, os.PathLike)):
        return None
    source = os.fspath(source)
    if os.path.isdir(source):
        path = Path(source) / (options.get("subfolder") or "") / "tokenizer.model"
        return path if path.is_file() and asset_link_stays_in_the_model(path, source) else None
    if os.path.isabs(source) or source.startswith("."):
        return None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
    try:
        return Path(hf_hub_download(repo_id = source, filename = "tokenizer.model", token = token, **options))
    except LocalEntryNotFoundError:
        if sentencepiece:
            raise  # Offline: unknown, not absent.
    except EntryNotFoundError:
        pass
    return None


def _tokenizer_model_differs(path, tokenizer):
    """True only when the pieces are readable and are not this tokenizer's vocabulary."""
    try:
        # Protobuf, not sentencepiece: unsloth blocks that import on Windows.
        from transformers.convert_slow_tokenizer import import_protobuf
        proto = import_protobuf().ModelProto()
        proto.ParseFromString(Path(path).read_bytes())
        ids = list(range(len(proto.pieces)))
        added = tokenizer.added_tokens_decoder
        if any(i not in added for i in range(len(ids), len(tokenizer))):
            return True
        # Gemma 2's tokenizer.json spells one byte piece as a literal tab.
        return any(token != p.piece and i not in added and p.type != p.BYTE
                   for i, token, p in zip(ids, tokenizer.convert_ids_to_tokens(ids), proto.pieces))
    except Exception:
        return False


def preserve_sentencepiece_tokenizer_assets(tokenizer, directory, *, token = None, copy_model = True, base_source = None):
    # Transformers 5 saves neither file; without both, llama.cpp stores chat tokens as NORMAL and splits them.
    try:
        tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        model = Path(directory) / "tokenizer.model"
        config = Path(directory) / "tokenizer_config.json"
        # A reused export folder can hold another model's file.
        if copy_model and model.is_file() and _tokenizer_model_differs(model, tokenizer):
            model.unlink()
        if copy_model and not model.is_file():
            backend = getattr(getattr(tokenizer, "backend_tokenizer", None), "model", None)
            sentencepiece = bool(getattr(backend, "byte_fallback", False))
            options = getattr(tokenizer, "_unsloth_tokenizer_source_kwargs", {})
            sources = [(getattr(tokenizer, "name_or_path", None), options)]
            if base_source is not None and sentencepiece:
                sources.append(base_source)
            error = None
            for source in sources:
                try:
                    path = _find_tokenizer_model(*source, token, sentencepiece)
                except Exception as exc:
                    error = exc
                    continue
                if path is not None and not _tokenizer_model_differs(path, tokenizer):
                    _atomic_write_bytes(model, path.read_bytes())
                    break
            else:
                if error is not None:
                    raise error

        if not model.is_file() or not config.is_file():
            return
        decoder = {str(i): t.__getstate__() for i, t in getattr(tokenizer, "added_tokens_decoder", {}).items()}
        if not decoder:
            return
        data = json.loads(config.read_text(encoding = "utf-8"))
        if data.get("added_tokens_decoder") != decoder:
            data["added_tokens_decoder"] = decoder
            _atomic_write_bytes(config, (json.dumps(data, indent = 2, ensure_ascii = False) + "\n").encode("utf-8"))
    except Exception as exc:
        logger.warning("Unsloth: Could not restore SentencePiece tokenizer assets in %s, so a GGUF made from it may split "
                       "chat tokens: %s", directory, exc)


def loaded_remote_code(*objects):
    """True when a class comes from transformers_modules or carries the loader's trust_remote_code stamp."""
    seen, queue = set(), list(objects)
    while queue and len(seen) < 16:
        node = queue.pop(0)
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        if getattr(node, "_unsloth_trust_remote_code", False) is True:
            return True
        module = getattr(type(node), "__module__", None)
        if isinstance(module, str) and module.startswith("transformers_modules"):
            return True
        for attr in ("base_model", "model", "tokenizer", "_tokenizer"):
            queue.append(getattr(node, attr, None))
    return False


@contextlib.contextmanager
def converter_remote_code_guard(approved):
    """The converter sets trust_remote_code=True for some models; unless approved, HF_MODULES_CACHE is made invalid."""
    if approved:
        yield
        return
    existing = os.environ.get("HF_MODULES_CACHE")
    os.environ["HF_MODULES_CACHE"] = os.path.join(os.path.abspath(__file__), "no_remote_code")
    try:
        yield
    finally:
        if existing is None:
            os.environ.pop("HF_MODULES_CACHE", None)
        else:
            os.environ["HF_MODULES_CACHE"] = existing


def _converter_child_env(gguf_py_dir = None, base_env = None):
    """With `gguf_py_dir`, pins it on PYTHONPATH and stops the entrypoint inserting its own sibling tree."""
    env = dict(os.environ if base_env is None else base_env)
    env["PYTHONIOENCODING"] = "utf-8"
    if not gguf_py_dir:
        return env
    gguf_py_dir = os.path.abspath(gguf_py_dir)
    existing = env.get("PYTHONPATH") or ""
    entries = [entry for entry in existing.split(os.pathsep) if entry]
    entries = [entry for entry in entries if os.path.abspath(entry) != gguf_py_dir]
    env["PYTHONPATH"] = os.pathsep.join([gguf_py_dir] + entries)
    # Only meaningful together with the pin above.
    env["NO_LOCAL_GGUF"] = "1"
    return env


def _gguf_report_summary(report, blocking):
    if not report:
        return "reason unknown"
    if report.get("error"):
        return f"gguf is not importable: {report['error']}"
    missing = list(blocking or ())
    if missing:
        return "missing " + ", ".join(missing[:3])
    return "reason unknown"


def _gguf_blocking_missing(report, certain):
    return sorted(set(report.get("missing") or ()) & set(certain or ()))


def _installed_gguf_tree(python_exe):
    """Asks the child, since the parent may resolve a different `gguf`; the converter's sibling tree is suppressed."""
    # All Unsloth Zoo code licensed under LGPLv3
    env = dict(os.environ)
    env["NO_LOCAL_GGUF"] = "1"
    # Relative PYTHONPATH entries mean the CWD, where a planted `gguf` would run with the parent's credentials.
    env["PYTHONPATH"] = os.pathsep.join(
        entry for entry in env.get("PYTHONPATH", "").split(os.pathsep)
        if entry and os.path.isabs(entry)
    )
    report = _probe_child_gguf(python_exe, env, ())
    location = (report or {}).get("location")
    if not location:
        return None
    tree = os.path.dirname(os.path.dirname(os.path.abspath(location)))
    if not os.path.isfile(os.path.join(tree, "gguf", "__init__.py")):
        return None
    # This tree is also imported into this process for the read-back, so it must be trusted.
    return _trusted_gguf_tree(tree)
pass


def _gguf_candidate_converters(converter_location):
    """Returns (converter, gguf_py_dir, label) candidates, best first; a sibling entrypoint may be much older."""
    converter_dir = os.path.dirname(os.path.abspath(converter_location)) or "."
    candidates = [(converter_location, None, "as configured")]

    seen = set()
    for directory, label in (
        (converter_dir, "the converter's own gguf-py"),
        (LLAMA_CPP_DEFAULT_DIR, "the installed llama.cpp gguf-py"),
    ):
        gguf_py = _importable_gguf_py(directory)
        if gguf_py is None or gguf_py in seen:
            continue
        seen.add(gguf_py)
        candidates.append((converter_location, gguf_py, label))

    requested = os.path.abspath(converter_location)
    for name in LLAMA_CPP_CONVERTER_FILENAMES:
        sibling = os.path.join(converter_dir, name)
        if not os.path.isfile(sibling) or os.path.abspath(sibling) == requested:
            continue
        candidates.append((
            sibling,
            _importable_gguf_py(converter_dir),
            "the llama.cpp checkout's own converter",
        ))
    return candidates


def _gguf_tree_of_location(location):
    """The sys.path entry that makes the `gguf` at `location` importable, or None."""
    if not isinstance(location, str) or not location:
        return None
    package = os.path.dirname(os.path.abspath(location))
    if os.path.basename(package) != "gguf":
        return None
    if not os.path.isfile(os.path.join(package, "__init__.py")):
        return None
    return os.path.dirname(package)


def _gguf_readback_tree(report):
    """Read back with the `gguf` the converter child used, since the parent's may differ even at an equal version."""
    return _gguf_tree_of_location((report or {}).get("location"))


def _importing_gguf_tree():
    """Directory this process would import `gguf` from, or None; finding the spec does not run the package."""
    try:
        spec = importlib.util.find_spec("gguf")
    except Exception:
        return None
    if spec is None:
        return None
    if spec.origin:
        return os.path.realpath(os.path.dirname(os.path.dirname(spec.origin)))
    # A namespace package has no __init__.py, so it has search locations.
    for location in (spec.submodule_search_locations or ()):
        return os.path.realpath(os.path.dirname(location))
    return None


def _trusted_gguf_tree(tree, converter_location = None):
    """The parent imports this child-reported tree, so refuse any outside directories Unsloth chose."""
    if not tree:
        return None
    # Resolve once and return that result: a second resolution could follow a swapped link to an unapproved tree.
    resolved = os.path.realpath(tree)
    roots = [LLAMA_CPP_DEFAULT_DIR, os.environ.get("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR")]
    if converter_location:
        # Both the link's directory and its target's directory are roots, since either may hold the tree used.
        roots.append(os.path.dirname(os.path.abspath(converter_location)))
        roots.append(os.path.dirname(os.path.realpath(converter_location)))
    # Compare lexically, not via _stays_within, which would resolve the path again after a possible swap.
    for root in roots:
        if not root:
            continue
        try:
            root_real = os.path.realpath(os.path.expanduser(root))
        except OSError:
            continue
        if resolved == root_real or \
            resolved.startswith(root_real.rstrip(os.sep) + os.sep):
            return resolved
    # Also accept the tree this process already imports, if an absolute sys.path entry names it exactly.
    if _importing_gguf_tree() == resolved and any(
        entry and os.path.isabs(entry) and os.path.realpath(entry) == resolved
        for entry in sys.path
    ):
        return resolved
    logger.warning(
        "Unsloth: the converter resolved its `gguf` from '%s', which is not inside "
        "a llama.cpp install Unsloth chose. Not adding it to this process's "
        "sys.path; the GGUF is read back with the gguf already installed here.",
        tree,
    )
    return None


def _resolve_converter_and_gguf(converter_location, python_exe, architecture = None,
                                is_vlm = None):
    """Returns (converter, gguf_py_dir or None, report); keeps the requested pair unless it definitely cannot work."""
    requested_certain, requested_advisory = _converter_gguf_requirements(
        converter_location, architecture, is_vlm,
    )
    if not requested_certain and not requested_advisory:
        return converter_location, None, None

    # Which halves this architecture has; a fallback has to serve the same ones.
    requested_maps = _converter_architecture_maps(converter_location, architecture, is_vlm)
    candidates = _gguf_candidate_converters(converter_location)
    baseline_report = None
    baseline_blocking = ()
    ranked = []
    for index, (candidate, gguf_py, label) in enumerate(candidates):
        if candidate == converter_location:
            certain, advisory = requested_certain, requested_advisory
        else:
            # An unmapped architecture has an empty requirement scan, so this converter would wrongly rank first.
            if not _converter_maps_architecture(candidate, architecture, requested_maps):
                continue
            certain, advisory = _converter_gguf_requirements(candidate, architecture, is_vlm)
        env = _converter_child_env(gguf_py)
        report = _probe_child_gguf(
            python_exe, env, tuple(certain) + tuple(advisory), candidate,
        )
        if report is None:
            return converter_location, None, None
        blocking = _gguf_blocking_missing(report, certain)
        if index == 0:
            baseline_report = report
            baseline_blocking = blocking
            if not (report.get("error") or blocking):
                # Never move off the requested pair on a maybe.
                return converter_location, gguf_py, report
            # Probed only here, since probing costs a subprocess.
            installed_tree = _installed_gguf_tree(python_exe)
            known = {
                os.path.abspath(tree) for _candidate, tree, _label in candidates if tree
            }
            if installed_tree and os.path.abspath(installed_tree) not in known:
                # Ahead of the older trees: the newest gguf most likely matches the requested converter.
                candidates.insert(1, (
                    converter_location, installed_tree, "the installed gguf package",
                ))
            continue
        if report.get("error"):
            continue
        missing = set(report.get("missing") or ())
        ranked.append((
            len(blocking), len(missing & set(advisory)), index,
            candidate, gguf_py, label, report,
        ))

    ranked.sort(key = lambda row: row[:3])
    # Only a candidate that misses nothing certain is an improvement.
    if ranked and ranked[0][0] == 0:
        _certain_miss, _advisory_miss, _index, candidate, gguf_py, label, report = ranked[0]
        if candidate != converter_location:
            print(
                f"Unsloth: The GGUF converter at {converter_location} needs a newer "
                f"gguf than this llama.cpp install provides "
                f"({_gguf_report_summary(baseline_report, baseline_blocking)}). Falling back to "
                f"{label} at {candidate}, which matches it. The GGUF will be produced "
                f"by that older converter; update llama.cpp to use the newer one."
            )
        else:
            logger.info(
                "Unsloth: Pinning the GGUF converter's gguf to %s (%s).", gguf_py, label
            )
        return candidate, gguf_py, report

    # Nothing satisfies it: run what was asked for and let the failure path diagnose.
    return converter_location, None, baseline_report


def _gguf_skew_diagnosis(converter_location, python_exe, report = None, architecture = None):
    try:
        certain, advisory = _converter_gguf_requirements(converter_location, architecture)
        if report is None:
            report = _probe_child_gguf(
                python_exe, _converter_child_env(), tuple(certain) + tuple(advisory),
                converter_location,
            )
        if report is None:
            return ""
        lines = [
            "",
            "--- unsloth: gguf version skew ---",
            f"converter : {converter_location}",
            f"gguf      : {report.get('location') or 'not importable'}"
            + (f" (version {report['version']})" if report.get("version") else ""),
        ]
        if report.get("error"):
            lines.append(f"import    : {report['error']}")
        blocking = _gguf_blocking_missing(report, certain)
        missing = list(blocking) or (report.get("missing") or [])
        if missing:
            lines.append(f"missing   : {', '.join(missing[:8])}")
        lines.append(
            "This converter needs a newer gguf than the one it resolved. Delete the "
            "llama.cpp folder so Unsloth reinstalls a matching one, or point "
            "UNSLOTH_LLAMA_CPP_SCRIPTS_DIR at a llama.cpp checkout whose gguf-py "
            "matches its convert_hf_to_gguf.py."
        )
        return "\n".join(lines)
    except Exception:
        return ""


def _verify_run_outputs(files, description, required, quantization_type,
                        print_output = False, gguf_py_dir = None):
    """If the read-back fails, a required run raises; an optional run's files are removed and it returns False."""
    try:
        _verify_converted_gguf(
            files, quantization_type, print_output = print_output,
            gguf_py_dir = gguf_py_dir,
        )
        return True
    except Exception as error:
        if required: raise
        for path in files: _remove_gguf_outputs(path)
        print(
            f"Unsloth: The {description} converted but did not pass verification "
            f"({error}). It has been removed. The text model was converted "
            f"successfully and is usable; only multimodal (image/audio) input is "
            f"unavailable in this GGUF."
        )
        return False


def _phi3_general_name(input_folder, architecture = None):
    """llama.cpp drops whitespace after Phi-3 special tokens only for names with "phi-3" or "phi3"."""
    def read(name):
        with open(os.path.join(input_folder, name), encoding = "utf-8") as f: return json.load(f)
    try:
        drops = {token["content"]: token.get("rstrip", False) for token in read("tokenizer.json")["added_tokens"]}
        # Beside a tokenizer.model, non-Phi converters take added tokens from tokenizer_config.json, not tokenizer.json.
        if not str(architecture).startswith("Phi") and os.path.exists(os.path.join(input_folder, "tokenizer.model")):
            written = read("tokenizer_config.json")["added_tokens_decoder"].values()
            if "<|endoftext|>" not in [token["content"] for token in written]: return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError): return None
    # Under a "phi-3" name, llama.cpp refuses a file lacking the tokens below and drops whitespace after the rest.
    keeps = {"<unk>", "<s>", "<|endoftext|>"}
    if not keeps | {"</s>", "<|user|>"} <= drops.keys(): return None
    if not all(drop for token, drop in drops.items() if token not in keeps | {"<|placeholder6|>"}): return None
    name = os.path.basename(os.path.abspath(input_folder))
    return name if re.search("phi-?3", name, re.IGNORECASE) else f"Phi-3 {name}"


def convert_to_gguf(
    model_name,
    input_folder,
    model_dtype = "bf16",
    quantization_type = "bf16", # dequantizing from q8_0 disallow, setting default to bf16
    converter_location = os.path.join(LLAMA_CPP_DEFAULT_DIR, "unsloth_convert_hf_to_gguf.py"),
    supported_text_archs = None,
    supported_vision_archs = None,
    is_vlm = False,
    is_gpt_oss = False,
    max_shard_size = "50GB",
    print_output = False,
    print_outputs = None,
):
    # All Unsloth Zoo code licensed under LGPLv3

    max_shard_size = check_max_shard_size(max_shard_size)
    if quantization_type not in ["None", "f32", "f16", "bf16", "q8_0"]:
        quantization_type, _ = check_quantization_type(quantization_type)

    if not os.path.exists(input_folder):
        raise RuntimeError(f"Unsloth: `{input_folder}` does not exist?")

    config_path = os.path.join(input_folder, "config.json")
    if not os.path.exists(config_path):
        raise RuntimeError(f"Unsloth: `config.json` does not exist inside `{input_folder}`.")

    with open(config_path, "r", encoding = "utf-8") as f:
        config_file = json.load(f)

    _bnb_where = _find_bitsandbytes_quantization(config_file)
    if _bnb_where is not None:
        # llama.cpp cannot dequantize bitsandbytes and only refuses after reading the whole model, so fail early.
        raise RuntimeError(
            f"Unsloth: `{input_folder}` still holds bitsandbytes quantized "
            f"weights (`quantization_config` at {_bnb_where}), and llama.cpp "
            f"cannot convert those to GGUF.\n"
            f"GGUF export needs dequantized 16bit weights. Either load the "
            f"model with `load_in_4bit = False` and `load_in_8bit = False` "
            f"before saving, or merge a LoRA adapter with "
            f"`save_method = \"merged_16bit\"`, which downloads the original "
            f"16bit weights. Saving a quantized model that has no adapter does "
            f"not dequantize it."
        )

    _require_safe_bin_checkpoint_load(input_folder)

    _architectures = config_file.get("architectures") or ()
    _architecture = _architectures[0] if _architectures else None
    _newer = _newer_converter_for(
        _architecture, converter_location, (supported_vision_archs or set()) | (supported_text_archs or set()),
    )
    if _newer is not None:
        converter_location, _newer_text_archs, _newer_vision_archs = _newer
        if supported_text_archs is not None: supported_text_archs = _newer_text_archs
        if supported_vision_archs is not None: supported_vision_archs = _newer_vision_archs

    # Decided before resolving the converter, so resolution covers only the halves this call converts.
    if is_vlm and supported_vision_archs is not None:
        if "architectures" in config_file:
            arch = config_file["architectures"][0]
        else:
            arch = None  # MLX-style config; skip mmproj arch check
        if arch is not None and arch not in supported_vision_archs:
                is_vlm = False
                print(f"Unsloth: {arch} is not supported for MMPROJ conversion. Converting as text-only model.")

    converter_location, _gguf_py_pin, _gguf_report = _resolve_converter_and_gguf(
        converter_location, sys.executable, _architecture, is_vlm,
    )

    # The converter crashes if `mtp_num_hidden_layers` disagrees with the MTP tensors in the weights.
    _tc = config_file.get("text_config")
    if not isinstance(_tc, dict):
        _tc = {}
    _mtp_declared = "mtp_num_hidden_layers" in config_file or "mtp_num_hidden_layers" in _tc
    _num_layers = _tc.get("num_hidden_layers", config_file.get("num_hidden_layers"))
    if _mtp_declared and (
        not isinstance(_num_layers, int)
        or isinstance(_num_layers, bool)
        or _num_layers <= 0
    ):
        raise ValueError(
            "Unsloth: `num_hidden_layers` must be a positive integer to reconcile MTP tensors; "
            "`config.json` was not changed."
        )
    _keep_mtp = _mtp_declared and _has_mtp_weight_tensors(input_folder, _num_layers)
    _no_mtp = (
        _mtp_declared
        and not _keep_mtp
        and _converter_supports_no_mtp(converter_location)
    )
    # Keep the declaration when `--no-mtp` is used, or a retry or second export would omit the flag and fail.
    _strip_keys = (
        ("unsloth_fixed_mtp",)
        if _keep_mtp or _no_mtp
        else ("unsloth_fixed_mtp", "mtp_num_hidden_layers")
    )
    _changed = False
    for _cfg in (config_file, _tc):
        if not _cfg:
            continue
        for _key in _strip_keys:
            if _key in _cfg:
                _cfg.pop(_key)
                _changed = True
    if _changed:
        with open(config_path, "w", encoding = "utf-8") as f:
            json.dump(config_file, f, indent = 2)
    pass

    supported_types = (supported_vision_archs or set()) | (supported_text_archs or set())
    if supported_types and "architectures" in config_file:
        arch = config_file["architectures"][0]
        if arch not in supported_types:
            raise NotImplementedError(
                _unsupported_arch_message(arch, converter_location)
            )
    pass

    _dense = _sentence_transformers_dense(input_folder, _architecture)
    _keep_dense = _converter_keeps_dense(input_folder, _dense, config_file, converter_location)
    if _dense and not _keep_dense:
        print(
            f"Unsloth: The GGUF will not hold this model's Dense layers ({', '.join(_dense)}), so its embeddings "
            f"will differ from the model's. Only EmbeddingGemma's are kept, if they have no bias, activation or "
            f"residual, by a recent llama.cpp converter."
        )

    all_output_files = []
    # The read-back treats an optional run's failure as a text-only downgrade.
    verify_groups = []
    runs_to_do = []

    if is_vlm:
        if not model_name.endswith(".gguf") and quantization_type == "None":
            text_output = f"{model_name}.{model_dtype.upper()}.gguf"
            mmproj_output = f"{model_name}.{model_dtype.upper()}-mmproj.gguf"
        else:
            if model_name.endswith(".gguf"):
                base_name = model_name[:-5]
                text_output = model_name
                # Fix: mmproj should always include dtype since it's not quantized
                mmproj_dtype = model_dtype if model_dtype else ("bf16" if device_is_bf16_supported() else "f16")
                mmproj_output = f"{base_name}.{mmproj_dtype.upper()}-mmproj.gguf"
            else:
                text_output = f"{model_name}.{quantization_type.upper()}.gguf"
                mmproj_dtype = model_dtype if model_dtype else ("bf16" if device_is_bf16_supported() else "f16")
                mmproj_output = f"{model_name}.{mmproj_dtype.upper()}-mmproj.gguf"

        if quantization_type == "None":
            text_args = {
                "--outfile"        : text_output,
                "--split-max-size" : max_shard_size,
            }
        else:
            text_args = {
                "--outfile"        : text_output,
                "--outtype"        : quantization_type,
                "--split-max-size" : max_shard_size,
            }
        if _no_mtp:
            text_args["--no-mtp"] = ""
        runs_to_do.append((text_args, text_output, "text model", True))

        mmproj_args = {
            "--outfile"        : mmproj_output,
            "--outtype"        : model_dtype if model_dtype else "bf16" if device_is_bf16_supported() else "f16",
            "--mmproj"         : "",
            "--split-max-size" : max_shard_size,
        }
        # Optional: a projector failure must not discard the text GGUF above.
        runs_to_do.append((mmproj_args, mmproj_output, "vision projector", False))

    else:
        if is_gpt_oss:
        # GPT-OSS models always preserve mxfp4 quantization regardless of user input
            final_output = f"{model_name}.MXFP4.gguf"
        elif quantization_type == "None":
            if is_gpt_oss:
                final_output = f"{model_name}.MXFP4.gguf"
            else:
                final_output = f"{model_name}.{model_dtype.upper()}.gguf"
        else:
            final_output = model_name if model_name.endswith(".gguf") else f"{model_name}.{quantization_type.upper()}.gguf"

        if quantization_type == "None":
            args = {
                "--outfile"        : final_output,
                "--split-max-size" : max_shard_size,
            }
        else:
            args = {
                "--outfile"        : final_output,
                "--outtype"        : quantization_type,
                "--split-max-size" : max_shard_size,
            }
        if _no_mtp:
            args["--no-mtp"] = ""
        if _keep_dense:
            args["--sentence-transformers-dense-modules"] = ""
        runs_to_do.append((args, final_output, "model", True))

    # A bare --outfile lands in the CWD, which on Windows is often not writable.
    def _dir_is_writable(d):
        # mkstemp is exclusive: never truncates an existing file or follows a symlink.
        try:
            fd, probe = tempfile.mkstemp(prefix=".unsloth_write_test_", dir=d)
            os.close(fd)
            os.remove(probe)
            return True
        except Exception:
            return False
    _cwd_writable = _dir_is_writable(os.getcwd())

    general_name = _phi3_general_name(input_folder, _architecture)
    for args, output_file, description, required in runs_to_do:
        if general_name: args = {**args, "--model-name": general_name}
        # Redirect only bare filenames; input_folder is probed too, since it may be read-only.
        if (not _cwd_writable
                and not os.path.isabs(output_file)
                and os.path.dirname(output_file) == ""):
            _dst = os.path.abspath(input_folder)
            if _dir_is_writable(_dst):
                output_file = os.path.join(_dst, output_file)
                args = {**args, "--outfile": output_file}
        if print_output: print(f"\nUnsloth: Converting {description}...")
        command = [sys.executable, converter_location]
        for key, value in args.items():
            # Keep flag-only options (eg `--mmproj`) as standalone args.
            if value in (None, ""):
                command.append(str(key))
            else:
                command.extend([str(key), str(value)])
        command.append(str(input_folder))

        attempted_repair = False
        attempted_temp_file = False
        attempted_no_mtp_drop = False
        attempted_no_mtp_add = False
        repair_note = ""
        no_mtp_note = ""
        optional_failed = False
        while True:
            try:
                # encoding/errors pinned so non-UTF8 output never crashes decoding.
                if print_output:
                    result = _run_at_full_speed(command, shell=False, check=True,
                                          encoding="utf-8", errors="replace",
                                          env=_converter_child_env(_gguf_py_pin),
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    print(result.stdout)
                else:
                    _run_at_full_speed(command, shell=False, check=True,
                                   encoding="utf-8", errors="replace",
                                   env=_converter_child_env(_gguf_py_pin),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                break
            except subprocess.CalledProcessError as e:
                # Joined with a newline: gluing two stream fragments could fake a line matching a self-heal signature.
                captured_streams = []
                for stream in (getattr(e, "stderr", None), getattr(e, "stdout", None)):
                    if stream:
                        captured_streams.append(
                            stream if isinstance(stream, str) else stream.decode("utf-8", errors="replace"))
                captured = "\n".join(captured_streams)

                # The repair force-reinstalls with pip, so the auto-install opt-out must gate it too.
                if (not attempted_repair and _auto_install_enabled()
                        and _looks_like_converter_dep_error(captured)):
                    attempted_repair = True
                    try:
                        repair = _reinstall_converter_deps(command[0], print_output = print_output)
                        if repair.returncode == 0:
                            continue
                        repair_note = f"\n--- dependency reinstall failed ---\n{(repair.stdout or '').strip()}"
                    except Exception as repair_error:
                        repair_note = f"\n--- dependency reinstall failed ---\n{repair_error}"

                # `--no-mtp` is architecture-gated, so a config key alone cannot prove it is accepted.
                if not attempted_no_mtp_drop and _converter_rejected_no_mtp(captured):
                    retry = _drop_no_mtp(command)
                    if retry is not None:
                        attempted_no_mtp_drop = True
                        command = retry
                        continue

                # Text runs only: `--no-mtp` never belongs on the projector command.
                if not attempted_no_mtp_add and required and _converter_needs_no_mtp(captured):
                    retry = _add_no_mtp(command)
                    if retry is not None and _checkpoint_has_mtp_tensors(input_folder, _num_layers):
                        # `--no-mtp` would silently discard the `mtp.*` tensors present in this checkpoint.
                        no_mtp_note = (
                            "\n--- unsloth ---\nThe converter could not infer this "
                            "checkpoint's multi-token prediction (MTP) head, but the "
                            "checkpoint does contain MTP tensors, so retrying with "
                            "--no-mtp would silently drop them. Convert with an "
                            "explicit `mtp_num_hidden_layers` in config.json, or "
                            "remove the MTP tensors, and try again."
                        )
                        attempted_no_mtp_add = True
                    elif retry is not None:
                        attempted_no_mtp_add = True
                        print(
                            "Unsloth: The GGUF converter recognised no multi-token "
                            "prediction (MTP) head in this checkpoint. Retrying with "
                            "--no-mtp; if it succeeds the GGUF will have no MTP head."
                        )
                        # The failed attempt leaves partial *.gguf files that callers would glob and ship.
                        _remove_gguf_outputs(output_file)
                        # Keep the first error, or a retry failing for its own reason would hide it.
                        no_mtp_note = (
                            f"\n--- first attempt, before retrying with --no-mtp ---\n"
                            f"{captured.strip()}"
                        )
                        command = retry
                        continue

                # Only for an OOM kill, so a converter that failed on its own is not run twice.
                if not attempted_temp_file and _converter_was_oom_killed(e):
                    retry = _retry_with_temp_file(command)
                    if retry is not None:
                        attempted_temp_file = True
                        print(
                            "Unsloth: The GGUF converter ran out of host RAM "
                            "and was killed. Retrying with --use-temp-file, "
                            "which spools tensors to disk instead."
                        )
                        # The retry drops --split-max-size, so the killed run's shards would linger and be uploaded.
                        _remove_gguf_outputs(output_file)
                        command = retry
                        continue

                if print_output and getattr(e, 'stdout', None):
                    print(e.stdout)
                cmd = " ".join(str(x) for x in command)
                details = ""
                for label, stream in (("stderr", getattr(e, "stderr", None)),
                                      ("stdout", getattr(e, "stdout", None))):
                    if not stream: continue
                    text = stream if isinstance(stream, str) else stream.decode("utf-8", errors="replace")
                    text = text.strip()
                    if text: details += f"\n--- converter {label} ---\n{text}"
                if not required:
                    reason = ""
                    for line in reversed((details or "").splitlines()):
                        line = line.strip()
                        if line and ("Error" in line or "Exception" in line):
                            reason = line
                            break
                    # The failed run leaves a partial projector that callers would upload as valid.
                    _remove_gguf_outputs(output_file)
                    is_vlm = False
                    optional_failed = True
                    print(
                        f"Unsloth: Could not convert the {description} to GGUF "
                        f"({reason or e}). The text model was converted "
                        f"successfully and is usable; only multimodal "
                        f"(image/audio) input is unavailable in this GGUF."
                    )
                    break
                skew_note = ""
                # The requirements tell a gguf AttributeError apart from a model-side one.
                if _looks_like_gguf_skew(
                    captured,
                    _converter_gguf_requirements(converter_location, _architecture)[0],
                ):
                    skew_note = _gguf_skew_diagnosis(
                        converter_location, command[0], _gguf_report, _architecture,
                    )
                arch_note = ""
                unsupported = re.search(r"Model (\S+) is not supported", captured)
                if unsupported:
                    arch_note = "\n--- unsloth ---\n" + _unsupported_arch_message(unsupported.group(1), converter_location)
                raise RuntimeError(f"Unsloth: Failed to convert {description} to GGUF with command `{cmd}`: {e}{details}{repair_note}{no_mtp_note}{skew_note}{arch_note}")

        # Its partial output was just removed, so validation would fail for nothing.
        if optional_failed:
            continue

        if os.path.exists(output_file):
            all_output_files.append(output_file)
            found_files = [output_file]
        else:
            # llama.cpp uses SHARD_NAME_FORMAT = "{:s}-{:05d}-of-{:05d}.gguf"
            basename_without_gguf = os.path.splitext(output_file)[0]
            shard_pattern = re.compile(
                re.escape(os.path.basename(basename_without_gguf)) + r'-(\d{5})-of-(\d{5})\.gguf$'
            )
            parent_dir = os.path.dirname(output_file) or '.'
            shard_files = sorted(
                os.path.join(parent_dir, f)
                for f in os.listdir(parent_dir)
                if shard_pattern.search(f)
            )

            if not shard_files:
                raise RuntimeError(
                    f"Unsloth: Failed to convert {description} - "
                    f"output file {output_file} not created"
                )

            shard_numbers = []
            for f in shard_files:
                m = shard_pattern.search(os.path.basename(f))
                shard_numbers.append((int(m.group(1)), int(m.group(2))))

            expected_total = shard_numbers[0][1]
            if not all(n[1] == expected_total for n in shard_numbers):
                raise RuntimeError(f"Shards have mismatched total counts in {description}")

            actual = sorted(n[0] for n in shard_numbers)
            if actual != list(range(1, expected_total + 1)):
                missing = set(range(1, expected_total + 1)) - set(actual)
                raise RuntimeError(f"Missing shards for {description}: {missing}")

            print(f"Found {len(shard_files)} sharded output files for {description}")
            all_output_files.extend(shard_files)
            found_files = shard_files
        verify_groups.append((list(found_files), description, required))
        pass

        if print_output:
            file_size_bytes = sum(os.path.getsize(f) for f in found_files)
            if file_size_bytes >= 1024**3:
                size_str = f"{file_size_bytes / (1024**3):.1f}G"
            elif file_size_bytes >= 1024**2:
                size_str = f"{file_size_bytes / (1024**2):.1f}M"
            else:
                size_str = f"{file_size_bytes / 1024:.1f}K"
            if len(found_files) == 1:
                print(f"Unsloth: Successfully saved {description} GGUF to: {found_files[0]} (size: {size_str})")
            else:
                print(f"Unsloth: Successfully saved {description} GGUF as {len(found_files)} shards (total size: {size_str})")

    # The report names a directory the child chose, so it must pass a provenance check before use on sys.path.
    _readback_tree = _gguf_py_pin or _trusted_gguf_tree(
        _gguf_readback_tree(_gguf_report), converter_location,
    )
    for _files, _description, _required in verify_groups:
        if not _verify_run_outputs(
            _files, _description, _required, quantization_type,
            print_output = print_output, gguf_py_dir = _readback_tree,
        ):
            all_output_files = [f for f in all_output_files if f not in set(_files)]
            is_vlm = False

    return all_output_files, is_vlm
pass


# Quants llama-quantize rejects without an imatrix, measured with --dry-run, not read off ftype defaults.
IMATRIX_REQUIRED_QUANTS = frozenset((
    "iq1_s", "iq1_m", "iq1_xs", "iq1_xxs", "iq1_xxxs",
    "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m",
    "iq3_xxs", "iq3_xs",
    "q2_k_s",
))

# .gguf_file is a GGUF imatrix named so the Hub does not list it as a model.
IMATRIX_UPSTREAM_NAMES = (
    "imatrix_unsloth.dat", "imatrix_unsloth.gguf_file", "imatrix_unsloth.gguf",
)


def quant_requires_imatrix(quant_type):
    return str(quant_type).strip().lower() in IMATRIX_REQUIRED_QUANTS


# The imatrix is published against the base model, so repackaging suffixes are peeled repeatedly.
_REPACKAGED_MODEL_SUFFIX = re.compile(
    r"-(?:\d+-?bit|int\d+|bf16|fp16|f16|fp8|mxfp4|float16|float32|mlx|awq|gptq|hqq|bnb|unsloth)$", re.IGNORECASE,
)


def imatrix_repo_candidates(model_names):
    """unsloth/<base>-GGUF repo ids that may ship an upstream imatrix; local directories are skipped."""
    repos = []
    for raw in model_names:
        name = str(raw or "").strip()
        if not name or os.path.isdir(name):
            continue
        stems = [name.split("/")[-1]]
        while not name.endswith("-GGUF"):
            stripped = _REPACKAGED_MODEL_SUFFIX.sub("", stems[-1])
            if stripped == stems[-1] or not stripped:
                break
            stems.append(stripped)
        for repo in ([name] if name.endswith("-GGUF") else [f"unsloth/{s}-GGUF" for s in stems]):
            if repo not in repos:
                repos.append(repo)
    return repos


def _materialize_imatrix(path, dest_dir):
    """Copy into dest_dir (never mutate the HF cache), renaming *.gguf_file -> *.gguf."""
    os.makedirs(dest_dir, exist_ok = True)
    base = os.path.basename(path)
    if base.endswith(".gguf_file"):
        base = base[: -len(".gguf_file")] + ".gguf"
    local = os.path.join(dest_dir, base)
    # dest_dir can be the file's own directory: the helper is public and Studio calls it directly.
    if os.path.exists(local) and os.path.samefile(path, local):
        return local
    shutil.copyfile(path, local)
    return local


def resolve_imatrix_file(imatrix_file, dest_dir, repo_candidates = (), token = None):
    """Resolve imatrix_file to a local copy in dest_dir: None/False -> None, a path, or True to search upstream."""
    if imatrix_file is None or imatrix_file is False:
        return None

    if isinstance(imatrix_file, (str, os.PathLike)):
        path = os.path.expanduser(os.fspath(imatrix_file))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Unsloth: imatrix_file '{path}' does not exist.")
        # Always copy: an imatrix under save_directory would be globbed and uploaded as an exported model.
        return _materialize_imatrix(path, dest_dir)

    if imatrix_file is not True:
        raise TypeError(
            "Unsloth: imatrix_file must be None, a path string, or True "
            f"(got {type(imatrix_file).__name__})."
        )

    from huggingface_hub import HfApi, hf_hub_download

    repos = []
    for repo in repo_candidates:
        if repo and repo not in repos: repos.append(repo)
    api = HfApi(token = token)
    lookup_error = None
    for repo in repos:
        try:
            files = set(api.list_repo_files(repo))
        except Exception as error:
            # Keep the first lookup error, or a bad token or outage would read as no imatrix exists.
            if lookup_error is None: lookup_error = f"{repo}: {type(error).__name__}: {error}"
            continue
        for name in IMATRIX_UPSTREAM_NAMES:
            if name not in files: continue
            downloaded = hf_hub_download(repo_id = repo, filename = name, token = token)
            local = _materialize_imatrix(downloaded, dest_dir)
            print(f"Unsloth: Using imatrix '{name}' from '{repo}' -> '{local}'")
            return local
    raise RuntimeError(
        "Unsloth: imatrix_file=True but no upstream Unsloth imatrix was found.\n"
        f"  Searched repos: {repos or '(none derived from the base model)'}\n"
        f"  Searched files: {list(IMATRIX_UPSTREAM_NAMES)}\n"
        + (f"  First lookup failure: {lookup_error}\n" if lookup_error else "")
        + "Pass imatrix_file='/path/to/imatrix.(dat|gguf)' to use your own."
    )


# llama-quantize holds up to 8 GB of rows of one tensor by default. With 512 MB the file is the same and no slower to write.
_QUANTIZE_BUFFER_FLAG = "--max-buffer-size"
_QUANTIZE_BUFFER_MIB = 512


@lru_cache(maxsize = 16)
def _lists_buffer_flag(quantizer_location, mtime_ns, size):
    """mtime and size are only cache keys, so that an updated llama-quantize is asked again."""
    result = subprocess.run([quantizer_location, "--help"], stdin = subprocess.DEVNULL, stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT, env = _without_torch_matmul_tables(os.environ), timeout = 60)
    return _QUANTIZE_BUFFER_FLAG.encode() in (result.stdout or b"")


def _quantize_buffer_arguments(quantizer_location):
    """llama-quantize refuses a flag that it does not know, so an older one (before September 2026) gets none."""
    try:
        location = os.path.abspath(quantizer_location)
        info = os.stat(location)
        if not _lists_buffer_flag(location, info.st_mtime_ns, info.st_size): return ""
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""
    return f"{_QUANTIZE_BUFFER_FLAG} {_QUANTIZE_BUFFER_MIB} "


def quantize_gguf(
    input_gguf,
    output_gguf,
    quant_type,
    quantizer_location = os.path.join(LLAMA_CPP_DEFAULT_DIR, "llama-quantize"),
    n_threads = None,
    print_output = True,
    imatrix = None,
):
    # All Unsloth Zoo code licensed under LGPLv3

    # quant_type reaches a shell command straight from user input, so require a bare token.
    if not isinstance(quant_type, str) or \
        re.fullmatch(r"[A-Za-z0-9_.\-]+", quant_type.strip()) is None:
        raise ValueError(
            f"Unsloth: Invalid quantization type `{quant_type}`. Quantization types are "
            f"single tokens like `q4_k_m`, `q8_0`, `iq4_xs`, `bf16`."
        )
    quant_type = quant_type.strip()

    default_quantizer = os.path.join(LLAMA_CPP_DEFAULT_DIR, "llama-quantize")
    # normpath makes the comparison reliable on Windows (/ vs \).
    if IS_WINDOWS and os.path.normpath(quantizer_location) == os.path.normpath(default_quantizer):
        quantizer_location = os.path.join(
            LLAMA_CPP_DEFAULT_DIR, "build", "bin", "Release", "llama-quantize.exe"
        )

    if n_threads is None:
        n_threads = psutil.cpu_count()
        if n_threads is None:
            n_threads = 1
        n_threads *= 2
    n_threads = int(n_threads)

    def _quote(s):
        s = str(s)
        if IS_WINDOWS:
            # cmd.exe: always wrap so spaces and metachars (& | ^) stay literal.
            return f'"{s}"'
        import shlex
        return shlex.quote(s)

    # --tensor-type is first match wins, so MoE goes first; tied embeddings need token_embd at Q6_K or above.
    _display_quant_type = quant_type
    _extra_flags = ""
    _is_q2_k_l_preset = str(quant_type).strip().lower() == "q2_k_l"
    if _is_q2_k_l_preset:
        _extra_flags = (
            '--tensor-type "\\.ffn_down_exps=Q3_K" '
            '--tensor-type "\\.ffn_down=Q3_K" '
            '--output-tensor-type Q6_K '
            '--token-embedding-type Q6_K '
        )
        quant_type = "q2_k"

    if imatrix is not None and str(imatrix).strip() != "":
        # Convert to str first: os.path.exists(True) would treat a bool as a file descriptor.
        imatrix = str(imatrix).strip()
        if not os.path.exists(imatrix):
            raise FileNotFoundError(f"Unsloth: imatrix file `{imatrix}` does not exist.")
        _extra_flags = f"--imatrix {_quote(imatrix)} " + _extra_flags

    arguments = (
        f"{_extra_flags}"
        # quant_type is validated above as a bare token, so it needs no quoting.
        f"{_quote(input_gguf)} {_quote(output_gguf)} {quant_type} {n_threads}"
    )
    def _command(quantizer):
        return f"{_quote(quantizer)} {_quantize_buffer_arguments(quantizer)}{arguments}"
    command = _command(quantizer_location)

    if print_output:
        print(f"Unsloth: Quantizing to {_display_quant_type}...")
        if _is_q2_k_l_preset:
            print(
                "Unsloth: Expanding Q2_K_L preset "
                "(q2_k base, .ffn_down_exps=Q3_K + .ffn_down=Q3_K, "
                "output=Q6_K, token_embd=Q6_K)."
            )

    newer_quantizer = None
    # llama-quantize may bring its own ROCm: the matmul tables made for torch's version are not for it.
    child_env = _without_torch_matmul_tables(os.environ)
    while True:
        try:
            if print_output:
                result = _run_at_full_speed(command, shell=True, check=True, env=child_env,
                                      encoding="utf-8", errors="replace",
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                print(result.stdout)
            else:
                _run_at_full_speed(command, shell=True, check=True, env=child_env,
                               encoding="utf-8", errors="replace",
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            break

        except subprocess.CalledProcessError as e:
            details = ""
            for label, stream in (("stderr", getattr(e, "stderr", None)),
                                  ("stdout", getattr(e, "stdout", None))):
                if not stream: continue
                text = stream if isinstance(stream, str) else stream.decode("utf-8", errors="replace")
                text = text.strip()
                if text: details += f"\n--- llama-quantize {label} ---\n{text}"
            if "importance matrix for tensor dense_" in details and "dense_[23]" not in arguments:
                arguments = f'--tensor-type "dense_[23]=Q8_0" {arguments}'
                command = _command(newer_quantizer or quantizer_location)
                continue
            too_old = "unknown model architecture" in details
            if too_old and newer_quantizer is None:
                newer_quantizer = _newer_quantizer(quantizer_location)
                if newer_quantizer is not None:
                    command = _command(newer_quantizer)
                    continue
            if print_output and hasattr(e, 'stdout') and e.stdout:
                print(e.stdout)
            if too_old:
                details += (
                    f"\n--- unsloth ---\nThe llama-quantize at `{newer_quantizer or quantizer_location}` does not know "
                    f"this model's architecture yet. Update llama.cpp, or export with a type the converter writes "
                    f"itself (`bf16`, `f16` or `q8_0`)."
                )
            raise RuntimeError(f"Failed to quantize {input_gguf} to {_display_quant_type}: {e}{details}")

    output_path = Path(output_gguf)
    if not output_path.exists():
        raise RuntimeError(f"Quantization failed - output file {output_gguf} not created")

    if print_output:
        file_size_bytes = output_path.stat().st_size
        file_size_gb = file_size_bytes / (1024**3)
        print(f"Unsloth: Successfully quantized to {output_gguf} (size: {file_size_gb:.2f}GB)")
    return output_gguf
pass


# The converter does not verify its output; keys are from LLM_KV_NAMES in llama.cpp src/llama-arch.cpp.

GGUF_ARCHITECTURE_KEY = "general.architecture"

# llama_model_base::load_hparams throws when one is missing; keys it reads optionally are not listed.
GGUF_UNIVERSAL_REQUIRED_KEYS = (
    "{arch}.context_length",
    "{arch}.embedding_length",
    "{arch}.block_count",
)

# A key is listed only if every non-exempt architecture with the tensors requires it in src/models/*.cpp.
GGUF_CONDITIONAL_REQUIRED_KEYS = (
    (
        ".indexer",
        (
            "{arch}.attention.indexer.head_count",
            "{arch}.attention.indexer.key_length",
            "{arch}.attention.indexer.top_k",
        ),
        # hy-v4.cpp reads all three optionally, so a hy_v4 file without them still loads.
        frozenset(("hy_v4",)),
        "DeepSeek sparse attention indexer tensors. Seven architectures define "
        "them and six read these three keys as required: deepseek32.cpp, "
        "deepseek4.cpp, dots3note.cpp, glm-dsa.cpp, minimax-m3.cpp and "
        "qwen4exp.cpp. The seventh, hy-v4.cpp, reads them "
        "optionally and is exempt. The remaining indexer keys (block_size, "
        "local_blocks, kpool, types) are read by only some of the seven, so "
        "they are not required here.",
    ),
    (
        ".ssm_",
        ("{arch}.ssm.conv_kernel",),
        frozenset(),
        "State space and linear attention tensors. All fifteen architectures "
        "that create them read ssm.conv_kernel with no `false`, checked by "
        "grepping LLM_KV_SSM_CONV_KERNEL across src/models/. inner_size, "
        "state_size and time_step_rank are required by most but not all, so "
        "they are not here.",
    ),
)

# Warn only: llama.cpp loads these, so refusing would break a working but likely wrong export.
GGUF_CONDITIONAL_ADVISORY_KEYS = (
    (
        "_exps",
        ("{arch}.expert_count", "{arch}.expert_used_count"),
        frozenset(),
        "Mixture of experts tensors. `load_hparams` reads expert_count with a "
        "trailing `false` and defaults it to 0, so without it no architecture "
        "creates an expert tensor and llama-model-loader.cpp logs 'model has "
        "unused tensor ... -- ignoring' for every one of them: the model loads "
        "and is silently wrong. Advisory rather than fatal because llama.cpp "
        "does load it, and because a converter can legitimately reach this "
        "state: conversion/hunyuan.py pops `num_experts` before calling "
        "super().set_gguf_parameters() and restores it afterwards, so the key "
        "is never written while modify_tensors still emits the `_exps` "
        "tensors.",
    ),
)

# load_hparams returns early for clip, the dummy architecture every mmproj file carries.
GGUF_METADATA_EXEMPT_ARCHITECTURES = frozenset(("clip",))

_GGUF_SHARD_PATTERN = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$")

# The first and last tensor are always added on top, so the floor is 2.
GGUF_VERIFY_SAMPLE_DEFAULT = 8


def _gguf_verify_enabled():
    """Read at the call, not at import, so setting the variable after `import unsloth` works."""
    return os.environ.get("UNSLOTH_GGUF_VERIFY", "1").strip().upper() \
        not in ("0", "OFF", "FALSE", "NO")


def _gguf_sample_size():
    raw = os.environ.get("UNSLOTH_GGUF_VERIFY_TENSORS", "")
    if not raw.strip():
        return GGUF_VERIFY_SAMPLE_DEFAULT
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        logger.warning(
            f"Unsloth: UNSLOTH_GGUF_VERIFY_TENSORS='{raw}' is not an integer; "
            f"using {GGUF_VERIFY_SAMPLE_DEFAULT}."
        )
        return GGUF_VERIFY_SAMPLE_DEFAULT


def _gguf_shard_siblings(path):
    """Every shard on disk, in order, given any one: only shard 1 carries the KV metadata."""
    match = _GGUF_SHARD_PATTERN.match(os.path.basename(path))
    if match is None:
        return [path]
    directory = os.path.dirname(path) or "."
    stem, total = match.group("stem"), int(match.group("total"))
    shards = []
    for index in range(1, total + 1):
        candidate = os.path.join(directory, f"{stem}-{index:05d}-of-{total:05d}.gguf")
        if os.path.isfile(candidate):
            shards.append(candidate)
    return shards or [path]


def _gguf_missing_shards(path):
    """Basenames the split set declares but lacks on disk; _gguf_shard_siblings drops them silently."""
    match = _GGUF_SHARD_PATTERN.match(os.path.basename(path))
    if match is None:
        return []
    directory = os.path.dirname(path) or "."
    stem, total = match.group("stem"), int(match.group("total"))
    missing = []
    for index in range(1, total + 1):
        name = f"{stem}-{index:05d}-of-{total:05d}.gguf"
        if not os.path.isfile(os.path.join(directory, name)):
            missing.append(name)
    return missing


def _gguf_field_text(reader, key):
    field = reader.fields.get(key)
    if field is None:
        return None
    try:
        value = field.contents()
    except Exception:
        return None
    if isinstance(value, (bytes, bytearray)):
        return str(bytes(value), encoding = "utf-8", errors = "replace")
    return None if value is None else str(value)


def _gguf_field_int(reader, key):
    field = reader.fields.get(key)
    if field is None:
        return None
    try:
        value = field.contents()
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return int(value)
    except Exception:
        return None


_HF_BLOCK_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|block)\.(\d+)(?:\.|$)")


def _model_block_count(shapes):
    highest = -1
    for name in shapes:
        match = _HF_BLOCK_INDEX_RE.search(name)
        if match is None:
            continue
        try:
            index = int(match.group(1))
        except ValueError:
            continue
        if index > highest:
            highest = index
    return highest + 1 if highest >= 0 else None


_GGUF_VERIFY_BULK_ARRAY_MIN = 1024


def _open_gguf_reader(path):
    """Skips the stock per-entry parse of large arrays, whose entries the verifier never reads."""
    import struct
    import sys
    import numpy as np
    from gguf.constants import GGUFValueType  # type: ignore
    from gguf import gguf_reader as _stock_reader_module  # type: ignore
    from gguf.gguf_reader import GGUFReader  # type: ignore

    def _stock_limit(name):
        # Newer gguf-py checks these bounds inside the per-entry parser skipped here.
        try:
            return int(getattr(_stock_reader_module, name, 1 << 30))
        except Exception:
            return 0

    class _VerifyGGUFReader(GGUFReader):
        def _get_field_parts(self, orig_offs, raw_type):
            if raw_type == GGUFValueType.ARRAY:
                self._check_array_count(orig_offs)
            bulk = None
            try:
                if raw_type == GGUFValueType.ARRAY:
                    bulk = self._bulk_array_parts(orig_offs)
            except Exception:
                bulk = None
            if bulk is not None:
                return bulk
            return super()._get_field_parts(orig_offs, raw_type)

        def _check_array_count(self, orig_offs):
            # Stock spins on a corrupt count (zero-byte views past EOF); fail like a truncated read.
            raw_itype = self._get(orig_offs, np.uint32)
            alen = self._get(orig_offs + 4, np.uint64)
            if len(raw_itype) != 1 or len(alen) != 1:
                return
            try:
                nptype = self.gguf_scalar_to_np.get(GGUFValueType(int(raw_itype[0])))
            except ValueError:
                return
            if nptype is None:
                return  # string / nested entries fail on the first read past EOF
            count = int(alen[0])
            if hasattr(_stock_reader_module, "GGUF_MAX_ARRAY_ELEMENTS") and count > _stock_limit("GGUF_MAX_ARRAY_ELEMENTS"):
                return
            itemsize = np.dtype(nptype).itemsize
            remaining = len(self.data) - (orig_offs + 12)
            # A partial last entry already fails fast in stock (dtype view error).
            if count * itemsize > remaining and remaining % itemsize == 0:
                raise IndexError(
                    f"GGUF array of {count} entries exceeds the remaining file size {remaining}"
                )

        def _bulk_array_parts(self, orig_offs):
            raw_itype = self._get(orig_offs, np.uint32)
            alen = self._get(orig_offs + 4, np.uint64)
            if len(raw_itype) != 1 or len(alen) != 1:
                return None
            count = int(alen[0])
            if count <= _GGUF_VERIFY_BULK_ARRAY_MIN:
                return None
            if count > _stock_limit("GGUF_MAX_ARRAY_ELEMENTS"):
                return None
            itype = GGUFValueType(int(raw_itype[0]))
            types = [GGUFValueType.ARRAY, itype]
            offs = orig_offs + 12
            nptype = self.gguf_scalar_to_np.get(itype)
            if nptype is not None:
                items = self._get(offs, nptype, count)
                if len(items) != count:
                    return None
                return 12 + int(items.nbytes), [raw_itype, alen, items], [2], types
            if itype != GGUFValueType.STRING:
                return None
            order = np.dtype(np.uint64).newbyteorder(self.byte_order).byteorder
            if order == "=" or order == "|":
                order = "<" if sys.byteorder == "little" else ">"
            unpack = struct.Struct(order + "Q").unpack_from
            data = memoryview(self.data)
            end = len(data)
            max_string = _stock_limit("GGUF_MAX_STRING_LENGTH")
            first = offs
            for _ in range(count):
                if offs + 8 > end:
                    return None
                length = unpack(data, offs)[0]
                if length > max_string:
                    return None
                offs += 8 + length
                if offs > end:
                    return None
            first_len = self._get(first, np.uint64)
            first_str = self._get(first + 8, np.uint8, first_len[0])
            return offs - orig_offs, [raw_itype, alen, first_len, first_str], [3], types

    return _VerifyGGUFReader(path, "r")


def _gguf_open_shards(gguf_file):
    """Open once and pass the readers on: GGUFReader parses every KV eagerly; an unreadable shard gives None."""
    opened = []
    for path in _gguf_shard_siblings(gguf_file):
        try:
            opened.append((path, _open_gguf_reader(path)))
        except Exception as error:
            logger.debug(f"Unsloth: could not read {path} ({type(error).__name__}: {error})")
            opened.append((path, None))
    return opened


def _gguf_metadata_scan(gguf_file, readers, conditional, include_universal):
    if readers is None:
        readers = _gguf_open_shards(gguf_file)
    # Only the fatal pass reports structural faults, so they are not reported twice.
    report_structural = include_universal
    reader = readers[0][1]
    if reader is None:
        if not report_structural:
            return []
        return [f"`{os.path.basename(readers[0][0])}` could not be read as a GGUF file"]

    # Only shard 1 carries the KV metadata, so without it every key would read as missing.
    first = _GGUF_SHARD_PATTERN.match(os.path.basename(readers[0][0]))
    if first is not None and int(first.group("index")) != 1:
        if not report_structural:
            return []
        total = int(first.group("total"))
        return [
            f"shard 1 of {total} (`{first.group('stem')}-00001-of-{total:05d}.gguf`) "
            f"is not present, and it is the only shard that carries the model's "
            f"metadata"
        ]

    # llama.cpp cannot load a split model with a later shard missing.
    absent = _gguf_missing_shards(readers[0][0])
    if absent:
        if not report_structural:
            return []
        total = int(first.group("total"))
        listed = ", ".join(f"`{name}`" for name in absent)
        return [
            f"{len(absent)} of the {total} shards this split model declares are not "
            f"present ({listed}), so it is incomplete and llama.cpp cannot load it"
        ]

    architecture = _gguf_field_text(reader, GGUF_ARCHITECTURE_KEY)
    if not architecture:
        if not report_structural:
            return []
        return [
            f"`{GGUF_ARCHITECTURE_KEY}` is missing, so llama.cpp cannot choose "
            f"a model loader for this file"
        ]
    tensor_names = []
    unreadable_shards = []
    for path, shard_reader in readers:
        if shard_reader is None:
            unreadable_shards.append(os.path.basename(path))
            logger.warning(
                f"Unsloth: could not read shard {path} while checking GGUF "
                f"metadata; its tensors are not part of the check."
            )
            continue
        tensor_names.extend(tensor.name for tensor in shard_reader.tensors)

    # Must precede the architecture exemption, which covers metadata keys only.
    if unreadable_shards and report_structural:
        listed = ", ".join(f"`{name}`" for name in unreadable_shards)
        return [
            f"{len(unreadable_shards)} of this split model's shards could not be read "
            f"({listed}), so llama.cpp cannot load it"
        ]

    if architecture in GGUF_METADATA_EXEMPT_ARCHITECTURES:
        # Multimodal projector: load_hparams returns before reading any key below.
        return []

    if not any(name.startswith("blk.") for name in tensor_names):
        # Vocabulary-only or non-model GGUF; llama.cpp skips the hparams entirely.
        return []

    present = reader.fields.keys()
    problems = []
    if include_universal:
        for template in GGUF_UNIVERSAL_REQUIRED_KEYS:
            key = template.format(arch = architecture)
            if key not in present:
                problems.append(f"`{key}` is missing (llama.cpp reads it for every architecture)")

    for marker, templates, exempt, reason in conditional:
        if architecture in exempt:
            # This loader reads the keys optionally, so the namespace implies nothing.
            continue
        example = next((name for name in tensor_names if marker in name), None)
        if example is None:
            continue
        for template in templates:
            key = template.format(arch = architecture)
            if key not in present:
                problems.append(
                    f"`{key}` is missing even though the file contains "
                    f"`{example}`. {reason}"
                )
    return problems


def gguf_metadata_problems(gguf_file, readers = None):
    """Missing metadata that llama.cpp refuses to load without; any shard of a split set may be passed."""
    return _gguf_metadata_scan(
        gguf_file, readers, GGUF_CONDITIONAL_REQUIRED_KEYS, True,
    )


def gguf_metadata_warnings(gguf_file, readers = None):
    """Missing metadata that llama.cpp loads without, so callers log it and never refuse the file."""
    return _gguf_metadata_scan(
        gguf_file, readers, GGUF_CONDITIONAL_ADVISORY_KEYS, False,
    )


def _gguf_sample_indices(count, sample_size, seed_material):
    """Seeded from seed_material so a rejection reproduces; always includes the first and last index."""
    if count <= 0:
        return []
    if count <= sample_size + 2:
        return list(range(count))
    import random
    digest = hashlib.sha256(str(seed_material).encode("utf-8")).hexdigest()
    chosen = {0, count - 1}
    chosen.update(random.Random(int(digest[:16], 16)).sample(range(count), sample_size))
    return sorted(chosen)


# Elements read from each end of every tensor that is not read whole.
GGUF_VERIFY_WINDOW_DEFAULT = 4096

# Larger tensors are windowed even when sampled, so verification never reads gigabytes.
GGUF_VERIFY_DEEP_MAX_ELEMENTS = 64 * 1024 * 1024

# LLaMA Pro (arXiv 2401.02415) zero-inits o_proj, down_proj for identity; llama.cpp loads it.
GGUF_IDENTITY_INIT_SUFFIXES = (".attn_output.weight", ".ffn_down.weight")


def _gguf_window_size():
    raw = os.environ.get("UNSLOTH_GGUF_VERIFY_ELEMENTS", "")
    if not raw.strip():
        return GGUF_VERIFY_WINDOW_DEFAULT
    try:
        return max(1, int(raw.strip()))
    except ValueError:
        logger.warning(
            f"Unsloth: UNSLOTH_GGUF_VERIFY_ELEMENTS='{raw}' is not an integer; "
            f"using {GGUF_VERIFY_WINDOW_DEFAULT}."
        )
        return GGUF_VERIFY_WINDOW_DEFAULT


# gguf-py returns BF16 as uint8 since numpy has no bfloat16; type id -> (unsigned view, exponent mask).
_GGUF_BYTEWISE_FLOAT_TYPES = {
    30: ("uint16", 0x7F80),  # BF16: 8 exponent bits
}


def _gguf_float_view(tensor):
    """(values, mask), (None, None) if quantized; mask None: np.isfinite works, else all-ones bits mean NaN or Inf."""
    import numpy as np
    data = np.asarray(tensor.data)
    if np.issubdtype(data.dtype, np.floating):
        return data.reshape(-1), None
    entry = _GGUF_BYTEWISE_FLOAT_TYPES.get(int(tensor.tensor_type))
    if entry is None:
        # Quantized blocks hold bytes, not values, so only the all-zero test applies.
        return None, None
    view_dtype, mask = entry
    return data.reshape(-1).view(view_dtype), mask


def _gguf_degenerate_problem(tensor, sample_deeply, window, check_zero = True):
    """check_zero is False for tensors that may legitimately be entirely zero."""
    import numpy as np
    values, exponent_mask = _gguf_float_view(tensor)
    raw = np.asarray(tensor.data).reshape(-1)
    if raw.size == 0:
        return None

    def clip(array):
        if array.size <= 2 * window:
            return array, True
        if sample_deeply and array.size <= GGUF_VERIFY_DEEP_MAX_ELEMENTS:
            return array, True
        return np.concatenate((array[:window], array[-window:])), False

    if values is not None:
        checked, _ = clip(values)
        if exponent_mask is None:
            bad = not np.isfinite(checked).all()
        else:
            bad = bool((checked & exponent_mask == exponent_mask).any())
        if bad:
            return "contains NaN or Inf"

    if not check_zero:
        return None
    checked_raw, whole = clip(raw)
    if checked_raw.any():
        return None
    if whole:
        return "is entirely zero"
    # Only the ends were read: check the whole tensor so a zero-padded weight is not reported.
    return None if raw.any() else "is entirely zero"


def gguf_tensor_problems(
    gguf_file, sample_size = None, readers = None, float_tensors_only = False,
):
    """Values are not compared with the checkpoint, since converters transform tensors on the way out."""
    if sample_size is None:
        sample_size = _gguf_sample_size()
    if readers is None:
        readers = _gguf_open_shards(gguf_file)
    window = _gguf_window_size()
    problems = []
    for shard, reader in readers:
        if reader is None:
            problems.append(f"`{os.path.basename(shard)}` could not be read as a GGUF file")
            continue
        tensors = reader.tensors
        deep = set(_gguf_sample_indices(
            len(tensors), sample_size, (os.path.basename(shard), len(tensors)),
        ))
        for index, tensor in enumerate(tensors):
            if float_tensors_only:
                try:
                    values, _mask = _gguf_float_view(tensor)
                except Exception:
                    values = None
                if values is None: continue
            # Zero can be legitimate outside blocks, in biases and in identity-init projections.
            check_zero = (
                tensor.name.startswith("blk.")
                and not tensor.name.endswith(".bias")
                and not tensor.name.endswith(GGUF_IDENTITY_INIT_SUFFIXES)
            )
            try:
                problem = _gguf_degenerate_problem(
                    tensor, index in deep, window, check_zero,
                )
            except Exception as error:
                logger.debug(
                    f"Unsloth: could not inspect `{tensor.name}` in "
                    f"{os.path.basename(shard)} ({type(error).__name__}: {error})"
                )
                continue
            if problem is not None:
                problems.append(f"`{tensor.name}` {problem}")
    return problems


def _gguf_holds_any_float_tensor(readers):
    """Any, not all: a quantized export still carries float tensors such as norms."""
    for _path, reader in readers:
        if reader is None:
            continue
        for tensor in reader.tensors:
            try:
                values, _mask = _gguf_float_view(tensor)
            except Exception:
                continue
            if values is not None:
                return True
    return False


def _verify_converted_gguf(
    output_files, quantization_type = None, print_output = False, gguf_py_dir = None,
    _writer_tree_known = False,
):
    """With gguf_py_dir, reads back with the same gguf that wrote the file; quantization_type is ignored."""
    if not _gguf_verify_enabled():
        logger.info("Unsloth: UNSLOTH_GGUF_VERIFY is off; skipping GGUF verification.")
        return
    if gguf_py_dir:
        # Nesting is safe: use_local_gguf restores sys.path and every gguf module on exit.
        with use_local_gguf(gguf_py_dir):
            return _verify_converted_gguf(
                output_files, quantization_type, print_output = print_output,
                _writer_tree_known = True,
            )
    checked = set()
    verified = set()
    values_skipped = set()
    started = time.perf_counter()
    for output_file in output_files:
        shards = _gguf_shard_siblings(output_file)
        if shards[0] in checked:
            continue
        # Explain the wait first: parsing a large vocabulary is slow and silence looks like a hang.
        if not checked:
            message = (
                "Unsloth: Reading the GGUF back to check it before anything publishes or "
                "quantizes it. This parses the file's metadata, which takes a few seconds "
                "on a large vocabulary and does not grow with the model. Set "
                "UNSLOTH_GGUF_VERIFY=0 to skip it."
            )
            if print_output: print(message)
            else: logger.info(message)
        pass
        checked.add(shards[0])
        readers = _gguf_open_shards(output_file)
        if any(reader is None for _, reader in readers):
            unreadable = ", ".join(
                os.path.basename(path) for path, reader in readers if reader is None
            )
            detail = ""
            # An ImportError says nothing about the file: the parent does not reproduce the child's PYTHONPATH.
            reader_unavailable = False
            for path, reader in readers:
                if reader is not None: continue
                try:
                    _open_gguf_reader(path)
                except ImportError as error:
                    reader_unavailable = True
                    detail = f" ({type(error).__name__}: {error})"
                except Exception as error:
                    detail = f" ({type(error).__name__}: {error})"
                break
            if _writer_tree_known and not reader_unavailable:
                # The child wrote with this same gguf tree, so a file it cannot reopen is malformed.
                raise RuntimeError(
                    f"Unsloth: the GGUF converter wrote {unreadable}, and the same `gguf` "
                    f"package that wrote it cannot read it back{detail}. The file is "
                    f"malformed rather than merely newer than the reader, so it is not "
                    f"being published. Re-run the conversion, and set "
                    f"UNSLOTH_GGUF_VERIFY=0 if you need to keep the file anyway."
                )
            # Warn only: the installed gguf may be older than the converter that wrote this file.
            logger.warning(
                f"Unsloth: could not read {unreadable} with the installed gguf "
                f"package{detail}, so it was not verified. Upgrade `gguf` if you want "
                f"GGUF exports checked before they are published."
            )
            continue
        # Counted after the unreadable check, since an unreadable set had no checks run.
        verified.add(shards[0])
        problems = gguf_metadata_problems(output_file, readers = readers)
        if _gguf_holds_any_float_tensor(readers):
            problems = problems + gguf_tensor_problems(
                output_file, readers = readers, float_tensors_only = True,
            )
        else:
            # No float view, so only metadata was checked; the closing message must say so.
            values_skipped.add(shards[0])
        # llama.cpp loads these, so they never refuse the file.
        for advisory in gguf_metadata_warnings(output_file, readers = readers):
            logger.warning(
                f"Unsloth: `{os.path.basename(output_file)}`: {advisory}"
            )
        if not problems:
            continue
        listed = "\n".join(f"  - {problem}" for problem in problems)
        raise RuntimeError(
            f"Unsloth: `{os.path.basename(output_file)}` did not pass post "
            f"conversion verification, so it was not published:\n{listed}\n"
            f"This is a problem with the conversion, not with your training "
            f"run. Please report it with the model name at "
            f"https://github.com/unslothai/unsloth/issues, and set "
            f"UNSLOTH_GGUF_VERIFY=0 if you need the file anyway."
        )
    if print_output and verified:
        scope = ""
        if values_skipped:
            scope = (f", metadata only for {len(values_skipped)} of them because a "
                     f"quantized block format holds bytes rather than values")
        print(f"Unsloth: Verified {len(verified)} GGUF file(s){scope} in "
              f"{time.perf_counter() - started:.1f}s.")
    elif print_output and checked:
        # Every set was skipped; silence here would read as "it passed".
        print("Unsloth: No GGUF file could be read back, so none was verified.")


# These ids are not rewritten like token strings, so they are compared exactly.
_GGUF_SPECIAL_TOKEN_IDS = (
    ("tokenizer.ggml.bos_token_id",     "bos_token_id"),
    ("tokenizer.ggml.eos_token_id",     "eos_token_id"),
    ("tokenizer.ggml.padding_token_id", "pad_token_id"),
    ("tokenizer.ggml.unknown_token_id", "unk_token_id"),
)


def _gguf_tokenizer_problems(tokenizer, reader):
    """Token strings are not compared: llama.cpp rewrites SPM pieces, so correct exports would fail."""
    problems = []
    field = reader.fields.get("tokenizer.ggml.tokens")
    if field is None or not field.data:
        problems.append("`tokenizer.ggml.tokens` is missing or empty, so the "
                        "GGUF carries no vocabulary")
        return problems
    for key, attribute in _GGUF_SPECIAL_TOKEN_IDS:
        gguf_field = reader.fields.get(key)
        if gguf_field is None:
            continue
        expected = getattr(tokenizer, attribute, None)
        if expected is None:
            continue
        try:
            written = int(gguf_field.contents())
        except Exception:
            continue
        if written != int(expected):
            problems.append(
                f"`{key}` is {written} in the GGUF but the tokenizer's "
                f"{attribute} is {int(expected)}"
            )
    return problems


def _model_tensor_shapes(model):
    try:
        return {name: tuple(parameter.shape) for name, parameter in model.named_parameters()}
    except Exception:
        return {}


def _gguf_shape_problems(model, readers, sample_size):
    """Matched by name, and only shapes are compared, since converters transform the values."""
    shapes = _model_tensor_shapes(model)
    if not shapes:
        return []
    try:
        from gguf.constants import MODEL_ARCH_NAMES  # type: ignore
        from gguf.tensor_mapping import TensorNameMap  # type: ignore
    except Exception:
        return []
    readable = [(shard, reader) for shard, reader in readers if reader is not None]
    if not readable:
        # Already reported as fatal by the metadata pass.
        return []
    reader = readable[0][1]
    architecture = _gguf_field_text(reader, GGUF_ARCHITECTURE_KEY)
    arch_enum = next(
        (enum for enum, name in MODEL_ARCH_NAMES.items() if name == architecture), None,
    )
    if arch_enum is None:
        return []
    # TensorNameMap's second argument is the block count; a parameter count would build hundreds of MB of names.
    block_count = _gguf_field_int(reader, f"{architecture}.block_count")
    if block_count is None or block_count <= 0:
        block_count = _model_block_count(shapes)
    if block_count is None or block_count <= 0:
        return []
    try:
        name_map = TensorNameMap(arch_enum, block_count)
    except Exception:
        return []
    gguf_to_hf = {}
    for hf_name, (_, gguf_name) in name_map.mapping.items():
        for suffix in (".weight", ".bias", ""):
            candidate = f"{hf_name}{suffix}"
            if candidate in shapes:
                gguf_to_hf.setdefault(f"{gguf_name}{suffix}", candidate)
                break

    problems = []
    for shard, shard_reader in readable:
        tensors = shard_reader.tensors
        # llama-quantize since December 2026 pads every tensor to 4 dimensions; a shorter one means no padding.
        padded = all(len(tensor.shape) == 4 for tensor in tensors)
        # Keyed on the shard name so equal-sized shards do not sample the same positions.
        indices = _gguf_sample_indices(
            len(tensors), sample_size, ("shapes", os.path.basename(shard), len(tensors)),
        )
        for index in indices:
            tensor = tensors[index]
            hf_name = gguf_to_hf.get(tensor.name)
            if hf_name is None:
                continue
            # GGUF stores dimensions in reverse order.
            gguf_shape = tuple(int(x) for x in reversed(list(tensor.shape)))
            model_shape = shapes[hf_name]
            stored_shape = (1,) * (4 - len(model_shape)) + model_shape if padded else model_shape
            if gguf_shape != stored_shape:
                problems.append(
                    f"`{tensor.name}` has shape {gguf_shape} but the model's "
                    f"`{hf_name}` has shape {model_shape}"
                )
    return problems


def _assert_correct_gguf(model_name, model, tokenizer, sample_size = None):
    # All Unsloth Zoo code licensed under LGPLv3
    if sample_size is None:
        sample_size = _gguf_sample_size()
    readers = _gguf_open_shards(model_name)
    reader = readers[0][1]
    if reader is None:
        raise RuntimeError(
            f"Unsloth: `{os.path.basename(model_name)}` could not be read as a GGUF file."
        )

    problems = list(gguf_metadata_problems(model_name, readers = readers))
    # An mmproj holds a vision encoder and no vocabulary, so the tokenizer check would reject it.
    if _gguf_field_text(reader, GGUF_ARCHITECTURE_KEY) not in GGUF_METADATA_EXEMPT_ARCHITECTURES:
        problems += _gguf_tokenizer_problems(tokenizer, reader)
    problems += _gguf_shape_problems(model, readers, sample_size)
    problems += gguf_tensor_problems(model_name, sample_size = sample_size, readers = readers)

    if problems:
        listed = "\n".join(f"  - {problem}" for problem in problems)
        raise RuntimeError(
            f"Unsloth: `{os.path.basename(model_name)}` failed GGUF "
            f"verification:\n{listed}"
        )


def assert_correct_gguf(model_name, model, tokenizer, sample_size = None):
    """Opt-in check of GGUF files against the live model and tokenizer; not part of the export path."""
    # All Unsloth Zoo code licensed under LGPLv3
    if type(model_name) not in (list, tuple,):
        model_name = [model_name,]
    # convert_to_gguf returns a list of shards, so check each split set once.
    checked = set()
    for name in model_name:
        shards = _gguf_shard_siblings(name)
        if shards[0] in checked:
            continue
        checked.add(shards[0])
        _assert_correct_gguf(name, model, tokenizer, sample_size = sample_size)


def check_build_requirements():

    if IS_WINDOWS:
        missing = []

        if shutil.which('git') is None:
            missing.append('git')

        if shutil.which('cmake') is None:
            missing.append('cmake')

        cmake_generator, _ = _find_visual_studio()
        if cmake_generator is None:
            missing.append('build-essential')

        is_installed, package_name = check_libcurl_dev()
        if not is_installed:
            missing.append(package_name)

        return missing, "windows"

    required_tools = {
        'gcc': 'build-essential',
        'cmake': 'cmake',
        'curl': 'curl',
        'git': 'git',
    }

    missing_packages = []
    system_type = check_linux_type()

    for tool, package in required_tools.items():
        # shutil.which, not `which`: minimal Fedora / Arch / openSUSE images lack the binary.
        if shutil.which(tool) is None:
            missing_packages.append(DISTRO_PACKAGES.get(system_type, {}).get(package, package))

    # libgomp is needed to link the llama.cpp CPU backend.
    gomp_path = _find_lib_path('libgomp.so')
    if gomp_path is None:
        gomp_packages = {'debian': 'libgomp1', 'rpm': 'libgomp', 'arch': 'gcc',
                         'alpine': 'libgomp', 'suse': 'libgomp1', 'gentoo': 'sys-devel/gcc'}
        missing_packages.append(gomp_packages.get(system_type, 'libgomp1'))

    # OpenSSL development files are needed for HTTPS support.
    ssl_path = _find_lib_path('libssl.so')
    if ssl_path is None:
        ssl_packages = {'debian': 'libssl-dev', 'rpm': 'openssl-devel', 'arch': 'openssl',
                        'alpine': 'openssl-dev', 'suse': 'libopenssl-devel', 'gentoo': 'dev-libs/openssl'}
        missing_packages.append(ssl_packages.get(system_type, 'libssl-dev'))

    is_installed, package_name = check_libcurl_dev()
    if not is_installed:
        missing_packages.append(package_name)

    return list(set(missing_packages)), system_type
pass

def check_libcurl_dev():
    system_type = check_linux_type()

    if system_type == "windows":
        root = _find_openssl_root()
        if root is not None:
            return True, "OpenSSL"
        return False, "openssl"

    if system_type == "debian":
        package_name = "libcurl4-openssl-dev"
        try:
            result = subprocess.run(['dpkg','-l', package_name], capture_output = True, text = True, encoding = "utf-8", errors = "replace")
            is_installed = result.returncode == 0 and 'ii' in result.stdout
            return is_installed, package_name
        except Exception:
            return False, package_name

    elif system_type == "rpm":
        package_name = "libcurl-devel"
        try:
            result = subprocess.run(['rpm', '-q', package_name], capture_output = True, text = True, encoding = "utf-8", errors = "replace")
            is_installed = result.returncode == 0
            return is_installed, package_name
        except Exception:
            return False, package_name

    elif system_type == "arch":
        package_name = "curl"
        try:
            result = subprocess.run(['pacman', '-Q', package_name], capture_output=True, text=True, encoding="utf-8", errors="replace")
            is_installed = result.returncode == 0
            return is_installed, package_name
        except Exception:
            return False, package_name

    elif system_type == "alpine":
        package_name = "curl-dev"
        try:
            result = subprocess.run(['apk', 'info', '-e', package_name], capture_output=True, text=True, encoding="utf-8", errors="replace")
            return result.returncode == 0, package_name
        except Exception:
            return False, package_name

    elif system_type == "suse":
        package_name = "libcurl-devel"
        try:
            result = subprocess.run(['rpm', '-q', package_name], capture_output=True, text=True, encoding="utf-8", errors="replace")
            return result.returncode == 0, package_name
        except Exception:
            return False, package_name

    elif system_type == "gentoo":
        # net-misc/curl always installs its headers, so the header is the test.
        return os.path.exists('/usr/include/curl/curl.h'), "net-misc/curl"

    return False, "libcurl4-openssl-dev"
pass


def _os_release_ids():
    ids = set()
    try:
        with open('/etc/os-release', encoding='utf-8', errors='replace') as f:
            for line in f:
                key, _, value = line.strip().partition('=')
                if key in ('ID', 'ID_LIKE'):
                    ids.update(value.strip().strip('"').lower().split())
    except OSError:
        pass
    return ids
pass


def check_linux_type():
    import platform

    system = platform.system().lower()

    if system == "windows":
        return "windows"

    if system != "linux":
        return "unknown"

    if os.path.exists('/etc/debian_version'):
        return 'debian'

    elif any(os.path.exists(f) for f in ['/etc/redhat-release', '/etc/fedora-release']):
        return 'rpm'

    elif os.path.exists('/etc/arch-release'):
        return 'arch'

    elif os.path.exists('/etc/alpine-release'):
        return 'alpine'

    elif os.path.exists('/etc/gentoo-release'):
        return 'gentoo'

    # openSUSE / SLES dropped /etc/SuSE-release.
    elif _os_release_ids() & {'suse', 'sles'}:
        return 'suse'

    return 'unknown'
pass


def _llama_cpp_chat_source_url():
    """Uses the installed prebuilt's release tag, else the fork's default branch."""
    repo, tag = _read_prebuilt_marker(LLAMA_CPP_DEFAULT_DIR)
    ref = tag if repo == LLAMA_CPP_FORK_REPO and tag else "refs/heads/master"
    return f"https://raw.githubusercontent.com/{LLAMA_CPP_FORK_REPO}/{ref}/common/chat.cpp"


@lru_cache(1)
def _check_llama_cpp_appended_system_message():
    # See https://github.com/ggml-org/llama.cpp/issues/18323
    # https://docs.unsloth.ai/basics/inference-and-deployment/llama-server-and-openai-endpoint#llama-server-quirks
    llama_cpp_appended = '''Respond in JSON format, either with `tool_call` (a request to call tools) or with `response` reply to the user's request'''
    try:
        check = requests.get(_llama_cpp_chat_source_url(), timeout = 5)
        check.raise_for_status()
        if llama_cpp_appended in check.content.decode("utf-8"):
            logger.info("llama.cpp appends an extra system message for tools. You should consider this.")
            return llama_cpp_appended
    except Exception:
        pass
    return ""


def add_llama_cpp_system_message(messages, tools, inplace = False):
    if not messages or not tools:
        return messages
    extra = _check_llama_cpp_appended_system_message()
    if extra == "":
        return messages
    if messages[0]["role"] == "system":
        content = messages[0]["content"] + "\n\n" + extra
        if inplace:
            messages[0]["content"] = content
        else:
            messages = [{**messages[0], "content" : content}] + messages[1:]
    else:
        if inplace:
            messages.insert(0, {"role" : "system", "content" : extra})
        else:
            messages = [{"role" : "system", "content" : extra}] + messages
    return messages
