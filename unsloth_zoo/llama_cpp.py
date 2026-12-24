# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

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
    # ImportError when torch is absent, or NotImplementedError when get_device_type() runs at import on an unrecognised platform; then probe the platform.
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
# Shell messages for a missing command; cmake's OpenMP and pthreads not found lines on a successful configure must not fail the build.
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

# Subset of llama.cpp targets chosen so the build is faster than with the full list.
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
    "uv pip", # Astral's uv
    "pip",
    "pip3",
    "python3 -m pip", # Python standalone installation
    "py -m pip", # Windows
    "poetry", # Poetry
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

# Detection lives in disk_utils so unsloth and unsloth_zoo cannot drift apart; a KAGGLE_USERNAME exported for the Kaggle CLI must not look like a Kaggle kernel.
try:
    from .disk_utils import (
        is_colab_environment as _is_colab_environment,
        is_kaggle_environment as _is_kaggle_environment,
    )
except ImportError:
    # Loaded as a standalone file with no package context, which is how the
    # tests skip unsloth_zoo's import-time device detection. Load the sibling
    # by path rather than duplicating it.
    import importlib.util as _importlib_util
    _disk_utils_spec = _importlib_util.spec_from_file_location(
        "_unsloth_zoo_disk_utils",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "disk_utils.py"),
    )
    _disk_utils = _importlib_util.module_from_spec(_disk_utils_spec)
    _disk_utils_spec.loader.exec_module(_disk_utils)
    _is_colab_environment = _disk_utils.is_colab_environment
    _is_kaggle_environment = _disk_utils.is_kaggle_environment

# Static scan of the converter we download and execute; vendored inside the package because pyproject excludes scripts/ from the wheel.
try:
    from .converter_scan import (
        RE_ARGPARSE_DEFAULT,
        ConverterScanError,
        scan_is_disabled,
        scan_is_strict,
        warn_on_suspicious_converter,
    )
except ImportError:
    # Standalone file load with no package context, as above.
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

IS_COLAB_ENVIRONMENT  = _is_colab_environment()
IS_KAGGLE_ENVIRONMENT = _is_kaggle_environment()
IS_WINDOWS = sys.platform == "win32"

# Default llama.cpp location is ~/.unsloth/llama.cpp, overridable with UNSLOTH_LLAMA_CPP_PATH; not moved on Kaggle
# because home sits on the same large overlay as /tmp, and only /kaggle/working is small.
UNSLOTH_HOME = os.path.join(str(Path.home()), ".unsloth")
LLAMA_CPP_DEFAULT_DIR = os.environ.get(
    "UNSLOTH_LLAMA_CPP_PATH",
    os.path.join(UNSLOTH_HOME, "llama.cpp"),
)

# Prebuilts and converter sources come only from unslothai/llama.cpp releases, sha256-verified
# against llama-prebuilt-sha256.json. Tags are <upstream>-mix-<sha>, e.g. b11443-mix-d65395f.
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

# Co-versioned converter sources keyed by immutable tag, so a hit needs no freshness check or network; never garbage
# collected, since readers hold no lock and eviction could delete a tree a concurrent export imports from.
UNSLOTH_CONVERTER_STAGE_FILENAME = "UNSLOTH_CONVERTER_STAGE.json"
# Bump to re-stage entries written by an older unsloth_zoo.
UNSLOTH_CONVERTER_STAGE_SCHEMA = 1
LLAMA_CPP_CONVERTER_CACHE_DIR = os.environ.get(
    "UNSLOTH_LLAMA_CPP_CONVERTER_CACHE",
    os.path.join(UNSLOTH_HOME, "llama.cpp-converter"),
)


def _converter_cache_root():
    """Where staged converters live. Read at the call, not at import, so setting
    UNSLOTH_LLAMA_CPP_CONVERTER_CACHE after `import unsloth` works, as the sibling
    switches already promise."""
    return os.environ.get(
        "UNSLOTH_LLAMA_CPP_CONVERTER_CACHE", "",
    ).strip() or LLAMA_CPP_CONVERTER_CACHE_DIR
# conversion/ is required only when the entrypoint imports it (_staged_sources_are_complete), since pre-split revisions
# legitimately have none; convert_lora_to_gguf.py is required so older cache entries re-stage for Studio adapter export.
_CONVERTER_STAGE_REQUIRED = (
    "convert_hf_to_gguf.py",
    "convert_lora_to_gguf.py",
    os.path.join("gguf-py", "gguf", "__init__.py"),
)

_OFFLINE_TRUE_VALUES = frozenset({"1", "ON", "TRUE", "YES"})
_STAGE_DISABLED_VALUES = frozenset({"0", "OFF", "FALSE", "NO"})


def _converter_staging_enabled():
    """Whether the export path may stage co-versioned converter sources.

    UNSLOTH_CONVERTER_STAGE=0 restores the lone-entrypoint download. Read at the
    call, not at import. Prebuilt installs still hydrate their own converter."""
    return os.environ.get("UNSLOTH_CONVERTER_STAGE", "1").strip().upper() \
        not in _STAGE_DISABLED_VALUES


def _converter_network_allowed():
    """Whether converter acquisition may touch the network.

    Read at the call, not at import, so setting it after `import unsloth` works.

    Unsloth's own switches only. HF_HUB_OFFLINE is deliberately NOT honoured: it is
    documented as "no HTTP calls will be made to the Hugging Face Hub", and the
    converter comes from GitHub, not the Hub. Treating it as a global network kill
    switch stopped exports for people who set it for Hub reasons while having GitHub
    access, and it silently disabled this repo's own converter download in any test
    session that imported tests/_merge_e2e_helpers.py, which sets it process-wide."""
    for name in ("UNSLOTH_LLAMA_CPP_OFFLINE", "UNSLOTH_OFFLINE"):
        if os.environ.get(name, "").strip().upper() in _OFFLINE_TRUE_VALUES:
            return False
    return True


def _converter_stage_dir(repo, tag):
    """Cache directory for one llama.cpp revision's converter sources.

    repo/tag are untrusted, so both are sanitised to stay inside the cache root.
    Sanitising is not injective (`v/a` and `v_a` both clean to `v_a`), and two
    revisions sharing a directory means one gets deleted as a wreck under a live
    reader, so the exact identity is digested into the name to restore it."""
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
    """Return (abs_path, mtime_ns, size) for a local convert_hf_to_gguf.py if
    UNSLOTH_LLAMA_CPP_SCRIPTS_DIR holds one, else None. mtime_ns/size are part
    of the cache key so in-place updates are honored. An invalid env var raises
    RuntimeError (an explicit pin fails closed rather than hitting the network).
    """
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
    """Fallback when UNSLOTH_LLAMA_CPP_SCRIPTS_DIR is unset: a prebuilt llama.cpp
    bundle ships convert_hf_to_gguf.py alongside its own conversion/ package, so
    the two are co-versioned. Downloading the latest entrypoint instead runs it
    against the bundle's older conversion/ModelBase and crashes (e.g. unexpected
    target_model_dir kwarg). Prefer the bundle's converter when, and only when,
    that paired conversion/ package is present. We require both __init__.py and
    base.py, the same signal _detect_converter_layout uses, so selection and
    layout detection never disagree. Returns (path, mtime_ns, size) or None
    (monolith installs / trees without a paired conversion/ fall through)."""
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
    """Last local resolver before the network: a pre-split install whose converter
    carries its own model classes and needs no conversion/ package.

    _resolve_bundle_convert_script refuses these because it cannot tell a genuine
    monolith from a package install that lost its package; reading the entrypoint
    settles it. Keeps that whole population offline.

    `require_gguf_py`: without the sibling tree the converter's own
    `sys.path.insert(1, __file__.parent / "gguf-py")` falls through to an unpinned
    site-packages `gguf`, the very skew staging removes. The caller retries without
    the demand only after staging failed, so such installs keep converting."""
    bundle_dir = LLAMA_CPP_DEFAULT_DIR
    if not bundle_dir or not os.path.isdir(bundle_dir):
        return None
    for name in LLAMA_CPP_CONVERTER_FILENAMES:
        candidate = os.path.join(bundle_dir, name)
        try:
            if not os.path.isfile(candidate):
                continue
            if _entrypoint_needs_conversion_package(candidate):
                # Package-era entrypoint without its package; `continue`, not `return`, since another filename in this directory may be a complete monolith.
                continue
            # Positive evidence, not just the absence of the import: a truncated
            # converter also has no conversion import, and accepting it means
            # staging never gets a chance to repair the install.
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
            # Registrations alone are not enough: a file truncated after a complete registered class keeps them but still cannot be driven.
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
    """Context manager to temporarily use llama.cpp's local gguf-py

    `gguf_py_path` defaults to the tree beside the default install. `convert_to_gguf`
    passes the tree it resolved for the converter child, so a file is read back with
    the same `gguf` that wrote it.

    Only one swap runs at a time: see `_GGUF_MODULE_SWAP_LOCK`.
    """
    with _GGUF_MODULE_SWAP_LOCK:
        yield from _use_local_gguf(gguf_py_path)


def _use_local_gguf(gguf_py_path):
    """The swap itself, run under `_GGUF_MODULE_SWAP_LOCK`."""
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

            # Drop system gguf modules to force a reimport from gguf-py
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
    """Whether sys.stdin still refers to a live descriptor we could have read from."""
    try:
        os.fstat(sys.stdin.fileno())
    except Exception:
        # None, closed, detached, or a wrapper with no real fd. All mean no one to ask.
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

    # Checked before the platform branch. The Windows arm returns early and the Colab
    # and Kaggle paths skip the prompt, so an opt out placed any lower would miss them.
    if not _auto_install_enabled():
        raise RuntimeError(
            f"Unsloth: Installation of `{package}` was cancelled (UNSLOTH_AUTO_INSTALL=0)!\n"\
            "Please install llama.cpp manually via https://docs.unsloth.ai/basics/troubleshooting-and-faqs#how-do-i-manually-save-to-gguf"
        )

    if IS_WINDOWS:
        # Per-package winget config aligned with setup.ps1
        # Each entry: (winget_id, extra_args_list)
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

        # Handle space-separated multi-package strings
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
    else:  # Default to debian/apt-get
        install_cmd = f"{_sudo_prefix() if sudo else ''}apt-get install {package} -y"

    print(f"Unsloth: Installing packages: {package}")
    if not (IS_COLAB_ENVIRONMENT or IS_KAGGLE_ENVIRONMENT):
        # input() raises in non-interactive contexts. Under `docker run` without -i, or with
        # stdin from /dev/null, this used to propagate through save_pretrained_gguf as
        # `RuntimeError: Unsloth: GGUF conversion failed: EOF when reading a line`.
        try:
            acceptance = input(f"Missing system packages. We need to execute `{install_cmd}` - do you accept? Press ENTER. Type NO if not.")
        except (EOFError, RuntimeError, ValueError, OSError) as exception:
            # A stdin closed AFTER interpreter start raises neither EOFError nor
            # RuntimeError. Measured on CPython 3.13:
            #   sys.stdin.close()  -> ValueError: I/O operation on closed file.
            #   os.close(0)        -> OSError: [Errno 9] Bad file descriptor
            #   sys.stdin = None   -> RuntimeError: lost sys.stdin
            #   stdin=/dev/null    -> EOFError
            # Daemon and process wrappers close fd 0, so without the first two a headless
            # export still dies on the input() call this whole branch exists to survive.
            # All four mean the same thing: there is no one to ask. The terminal check
            # below still distinguishes Ctrl-D, and it holds for these too, since a closed
            # sys.stdin makes isatty() raise and a closed fd 0 makes it return False.
            #
            # Each type is accepted only in the exact state that means "stdin is gone".
            # An unrelated I/O error on a live stdin is not consent: EIO from a serial
            # console, or a ValueError out of a custom stdin wrapper, must still propagate.
            # CPython raises RuntimeError for a lost stdout or stderr too.
            if isinstance(exception, RuntimeError) and sys.stdin is not None:
                raise
            # EBADF on its own is not enough. input() writes the prompt to stdout before
            # it reads, so a closed fd 1 raises EBADF while fd 0 is open, non-tty and
            # holding an unread answer. Reproduced on CPython: `python -u` with fd 1
            # closed gives OSError(9) with sys.stdin.closed and isatty() both False.
            # So ask stdin itself, not the errno.
            if isinstance(exception, OSError) and (
                exception.errno != errno.EBADF or _stdin_is_usable()
            ):
                raise
            if isinstance(exception, ValueError) and not getattr(sys.stdin, "closed", False):
                raise
            # EOFError on a terminal is Ctrl-D and still cancels. EOFError with no terminal
            # means there was never anyone to ask, which is the same implicit ENTER the
            # prompt already documents. A stdin whose isatty() raises counts as no terminal.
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

    # Check apt-get updating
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

    # Update all package lists as well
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
                # Failure if longer than 3 minutes
                sp.terminate()
                raise RuntimeError("[FAIL] Unsloth: You do not have internet connection!")
        pass
    pass

    return sudo
pass


def check_pip():
    # All Unsloth Zoo code licensed under LGPLv3
    def _is_safe_candidate(pip):
        # Guard against malformed or shell-injected candidates.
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
        # Probe uv pip with --help since it expects a subcommand; other candidates are probed with --version.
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
        # For non-uv candidates, require pip-like output to avoid selecting arbitrary commands.
        if not pip.startswith("uv pip") and "pip" not in output.lower():
            continue
        # A bare `pip` / `python3 -m pip` on PATH can belong to another interpreter (the system
        # Python from inside a uv venv, which has no pip): installing there never reaches us.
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
    """Try to execute a command, and if it fails due to missing package, try to install it"""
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
    """Detect VS Build Tools (aligned with setup.ps1 Find-VsBuildTools).
    Returns (cmake_generator, vs_install_path) or (None, None)."""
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
    """Find OpenSSL dev on Windows (aligned with setup.ps1 $OpenSslRoots).
    Returns the root path or None."""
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
    """Find a shared library path via gcc's linker search; abs path or None."""
    try:
        result = subprocess.run(
            ['gcc', f'-print-file-name={lib_name}'],
            capture_output=True,
        )
        path = os.path.realpath(os.fsdecode(result.stdout).strip())
        if os.path.isabs(path) and os.path.exists(path):
            return path
    except Exception as exc:
        # Treat any error during probing as "library not found" but log for debugging purposes.
        logger.debug("Failed to locate shared library %r via gcc: %s", lib_name, exc)
    return None


def _is_cmake_only_llama_cpp(llama_cpp_folder):
    """True if llama.cpp's Makefile is the post-CMake-migration deprecation
    stub (or missing entirely), so `make` cannot build it."""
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


# llama.cpp downloads llama-server's prebuilt web UI from an HF bucket at build time (LLAMA_USE_PREBUILT_UI, default ON).
# With it and LLAMA_BUILD_UI (npm, default OFF) both OFF, scripts/ui-assets.cmake builds without an embedded UI.
# Trees predating these options only warn about an unused -D variable, so passing them is harmless.
LLAMA_CPP_NO_UI_CMAKE_FLAGS = ("-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_UI=OFF")
# Trees from the first HF bucket download (ggml-org/llama.cpp#22937) until the UI rename (#23064) spell them WEBUI.
LLAMA_CPP_NO_WEBUI_CMAKE_FLAGS = ("-DLLAMA_USE_PREBUILT_WEBUI=OFF", "-DLLAMA_BUILD_WEBUI=OFF")
LLAMA_CPP_NO_UI_ENV = "UNSLOTH_LLAMA_CPP_NO_UI"
# Errors raised by the UI asset step itself (CMake script error, Make / Ninja / MSBuild target failure), not the
# "UI: download ... failed" status, which also prints on builds that fall back to no UI and fail elsewhere.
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
    """UI off unless UNSLOTH_LLAMA_CPP_NO_UI is 0 / false / no / off: nothing in Unsloth serves llama-server's own page,
    and its configure-time download is a network step the build can fail on. Opting in keeps the one-retry fallback."""
    return _llama_cpp_no_ui_env() not in ("0", "false", "no", "off")


def _llama_cpp_no_ui_reason():
    if _llama_cpp_no_ui_env() in ("1", "true", "yes", "on"):
        return f"{LLAMA_CPP_NO_UI_ENV}=1 is set"
    return f"Unsloth does not use llama-server's web UI (set {LLAMA_CPP_NO_UI_ENV}=0 to keep it)"


def _llama_cpp_no_ui_flags(llama_cpp_folder):
    """The flags that turn the UI off in this tree: the WEBUI spelling only where the top CMakeLists.txt still declares it."""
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
    # Check if the folder exists
    if not os.path.exists(llama_cpp_folder):
        raise RuntimeError(f"llama.cpp folder '{llama_cpp_folder}' does not exist")

    quantizer_location = None
    converter_location = None

    # On Windows, binaries have .exe extension and live in build/bin/Release/
    if IS_WINDOWS:
        quantizer_names = ["llama-quantize.exe", "quantize.exe"]
        search_dirs = [
            llama_cpp_folder,
            os.path.join(llama_cpp_folder, "build", "bin", "Release"),
        ]
    else:
        quantizer_names = ["llama-quantize", "quantize"]
        search_dirs = [llama_cpp_folder]

    # Check for quantizer binary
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
        # List what files are actually there for debugging
        import glob
        all_files = []
        for search_dir in search_dirs:
            all_files.extend(glob.glob(os.path.join(search_dir, "*")))
        raise RuntimeError(
            f"Unsloth: No working quantizer found in {', '.join(search_dirs)}\n"
            f"Files found: {', '.join(os.path.basename(f) for f in all_files[:20])}"
        )
    pass

    # Check for converter script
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
    """Check if a path is safe to delete (must be under UNSLOTH_HOME or be a llama.cpp dir)."""
    try:
        real_path = os.path.realpath(path)
        real_home = os.path.realpath(UNSLOTH_HOME)
        # Safe if under ~/.unsloth/
        if real_path.startswith(real_home + os.sep):
            return True
        # Safe if it's the CWD-relative llama.cpp (backward-compat path)
        cwd_llama = os.path.realpath(os.path.join(os.getcwd(), "llama.cpp"))
        if real_path == cwd_llama:
            return True
    except Exception as exc:
        # On any unexpected error, treat the path as unsafe but log for debugging.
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
    """Tags of the newest unslothai/llama.cpp releases, last published first, from the Atom feed (not the API)."""
    text = _requests_get_with_retries(f"{LLAMA_CPP_FORK_GIT_URL}/releases.atom", max_attempts = 2).text
    # The feed does not list the releases of one build by date; <updated> is the API's published_at.
    entries = re.findall(r"<id>tag:github\.com,\d+:Repository/\d+/([^<]+)</id>\s*<updated>([^<]+)</updated>", text)
    entries.sort(key = lambda entry: entry[1], reverse = True)
    return [t for t, _ in entries if "-mix-" in t and _RELEASE_TAG.fullmatch(t)]


def _latest_release_tags_without_api():
    """Candidates for the latest unslothai/llama.cpp release tag, best first, without api.github.com.

    github.com/<repo>/releases/latest redirects to the release the API calls latest. The feed does not say which one
    that is, so it is only asked when the page fails."""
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
    """{asset_name: download_url} of a published fork release, from the asset list its llama-prebuilt-sha256.json
    holds. None when the release has no such file."""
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
    """(tag, assets) of the release `tag`, else the latest one, without api.github.com. None when that fails too."""
    for candidate in itertools.islice([tag] if tag else _latest_release_tags_without_api(), 3):
        assets = _release_assets_without_api(candidate)
        if assets:
            return candidate, assets
    return None


def _resolve_llama_cpp_release(releases_api = LLAMA_CPP_RELEASES_API):
    """Return (tag, {asset_name: download_url}) for the UNSLOTH_LLAMA_TAG
    pinned release or the latest one, or None when resolution fails."""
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
    """Return ("cuda", sm, "cuda12"/"cuda13"/None) or ("rocm", "gfxNNNN")
    from torch, or None when no GPU target is detectable.

    The bundle serves every visible device, not just device 0. CUDA: sm is the minimum
    visible SM, and a mixed host appends the sorted visible SMs as a 4th element so
    _select_gpu_assets only offers bundles covering all of them. ROCm: the current
    device's arch (a discrete card's when the current one is a shadowing iGPU) when every
    discrete card shares its bundle family, else None (a source build, which _gpu_cmake_flags targets at every visible arch)."""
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
    # Static libggml-hip.a is non-PIC (llama.cpp sets PIC only for BUILD_SHARED_LIBS): PIE link fails without this.
    flags = ["-DGGML_HIP=ON", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"]
    rocm_path = os.environ.get("ROCM_PATH") or "/opt/rocm"
    hip_clang = os.path.join(rocm_path, "llvm", "bin", "clang")
    if os.path.exists(hip_clang):
        flags.append(f"-DCMAKE_HIP_COMPILER={hip_clang}")
    # Every visible arch, not just device 0, so a mixed-arch host gets code objects for each card.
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
    """Ordered download attempts [(asset_name, url), ...] of unslothai/llama.cpp
    GPU bundles for this host: narrowest CUDA coverage for the torch runtime
    line first, that line's portable build next, then the other line; ROCm by
    gfx family; macOS by the fork's Metal bundles. Empty list = compile.
    target is the _detect_gpu_target() result; pass it to reuse an already-probed
    value (the caller's gate probes it once), else it is detected here."""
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
    """Map this host to an upstream-style llama-{tag}-bin-* CPU archive name.
    Kept for callers outside this module: _install_llama_cpp_prebuilt no longer
    uses it, since prebuilts come only from the fork (_select_cpu_assets). Returns
    (name, url) or None for unsupported platforms or releases missing the asset."""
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
    """Directories that may hold the CUDA runtime + cuBLAS a fork CUDA bundle needs
    but does not ship: PyTorch's NVIDIA wheels first (the runtime torch itself loads),
    then CUDA toolkit installs."""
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
    """CUDA devices the installed llama.cpp itself sees (`--list-devices`), so a bundle
    whose CUDA backend cannot load on this host (missing runtime, old driver) reads as
    zero devices. Any failure to run the probe is also zero."""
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
    """Symlink libcudart / libcublas / libcublasLt .so.<major> next to the bundle's
    libggml-cuda.so (RUNPATH $ORIGIN) when the dynamic loader cannot already find
    them, so llama-cli / llama-server started from a shell load the CUDA backend
    without LD_LIBRARY_PATH. Returns the link paths created."""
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
    """After staging a Linux fork CUDA bundle: confirm its CUDA backend sees a GPU,
    linking the CUDA runtime in from PyTorch's wheels / the toolkit when that is what
    is missing. require_device raises when no CUDA device shows up, so the caller
    moves on to the next bundle (the CPU one) instead of keeping a CUDA build that
    would silently run on the CPU."""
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
    """Create a uniquely named file in `directory` with `mode`, returning (fd, path).

    Not mkstemp, which hardcodes 0600. os.open masks `mode` with the current umask,
    so the umask is never read: reading it means setting it to 0 and back, which two
    threads can interleave into leaving the process at 0 forever."""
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
    """Write `content` to `path` so a concurrent reader never sees a partial file.

    Sibling temp file plus os.replace gives a defined winner on POSIX and Windows;
    the fsync means a crash cannot leave a truncated file under the real name."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok = True)
    handle, staged = _open_new_sibling(directory, 0o666)
    try:
        with os.fdopen(handle, "wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        # os.replace carries the temp file's mode over, so an existing destination
        # keeps the mode it had rather than one a fresh create would give it.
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
    """Extract a release .zip / .tar.gz, refusing path-escaping members."""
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
            # Hardlink targets are archive-relative (resolve from the root);
            # symlink targets resolve from the link's own directory.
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
            # Validate every member (rejecting links whose targets escape) before
            # extracting anything, so no escaping symlink is ever written for a
            # later member to traverse through. extractall defers directory attrs
            # until contents are written, which per-member extract would break.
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
    """Release archives nest contents under llama-{tag}/ (source tarballs
    under llama.cpp-{tag}/); flat archives extract in place."""
    entries = [os.path.join(extract_dir, e) for e in os.listdir(extract_dir)]
    dirs = [e for e in entries if os.path.isdir(e)]
    if len(dirs) == 1 and len(entries) == 1:
        return dirs[0]
    return extract_dir


def _place_prebuilt_binaries(extracted_root, install_folder):
    """Copy executables + shared libs where check_llama_cpp/quantize_gguf
    look: folder root on Linux/macOS (RPATH $ORIGIN needs libs as siblings),
    build/bin/Release on Windows. ROCm bundles also carry hipblaslt/ and
    rocblas/ Tensile kernel trees that must sit next to the libs."""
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
    """Name of the source archive every unslothai/llama.cpp release publishes."""
    return f"llama.cpp-source-{tag}.tar.gz"


def _converter_source_url(tag, source_assets = None):
    """URL of the unslothai/llama.cpp release asset carrying convert_hf_to_gguf.py,
    convert_lora_to_gguf.py, conversion/ and gguf-py/ for one fork release tag.

    The release's own asset URL when known, else the release download URL built
    from the tag. Never an upstream archive: upstream publishes no digest for it."""
    fork_source_name = _fork_source_asset_name(tag)
    if source_assets and fork_source_name in source_assets:
        return source_assets[fork_source_name]
    return LLAMA_CPP_SOURCE_TARBALL.format(tag = tag)


def _published_source_sha256(checksums, tag):
    """The sha256 llama-prebuilt-sha256.json publishes for this tag's source archive."""
    entry = (checksums or {}).get(_fork_source_asset_name(tag))
    if not isinstance(entry, dict):
        return None
    digest = entry.get("sha256")
    return digest if isinstance(digest, str) and digest.strip() else None


def _fork_release_source_assets(tag, source_assets = None):
    """(asset map, checksum artifacts) of the unslothai/llama.cpp release `tag`.

    Reuses source_assets when it names both the source archive and the sha256 list;
    otherwise reads the release by tag. Raises on failure."""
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
    """True iff this converter source imports the conversion/ package, in any spelling.

    Parsed rather than substring-matched: `import conversion`, `import conversion
    as c` and `from conversion.base import X` need the package just as much as
    upstream's current `from conversion import (...)`. Falls back to the substring
    on unparseable source so it is never silently downgraded to 'monolith'."""
    try:
        tree = ast.parse(entry_content_bytes)
    except (SyntaxError, ValueError):
        return b"from conversion" in entry_content_bytes or \
               b"import conversion" in entry_content_bytes
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            # `level` is non-zero for `from . import x`; module is None for that.
            root = (node.module or "").split(".")[0]
            if root == "conversion": return True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "conversion": return True
    return False


def _entrypoint_needs_conversion_package(converter_path):
    """True iff the entrypoint at this path imports the conversion/ package.

    Read off the file: a pre-split revision is a self-contained monolith whose
    staged tree legitimately has no conversion/."""
    try:
        with open(converter_path, "rb") as f:
            return _source_imports_conversion_package(f.read())
    except OSError:
        return False


def _staged_sources_are_complete(stage_dir):
    """Whether stage_dir holds every tree this revision's converter needs.

    Checked before publication and again on every cache probe, so a truncated or
    hand-deleted entry is re-staged rather than served."""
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
        # File presence is not enough: an entrypoint truncated after its
        # `from conversion import (` line still carries that text and would be
        # accepted, then stay a warm-cache hit forever while every export dies.
        try:
            ast.parse(source)
        except (SyntaxError, ValueError):
            return False
        # Parsing is not enough either: `from conversion import ModelBase` alone
        # parses. Require what the patcher requires, a CLI it can read flags from.
        return bool(_CONVERTER_ADD_ARGUMENT_RE.search(source))
    # No conversion import, so this should be a pre-split monolith. An entrypoint
    # truncated to nothing looks the same, and accepting it makes the damage
    # permanent: a cache hit on every later export that staging never replaces.
    text_archs, vision_archs = _extract_archs_from_monolith_source(source)
    if not (text_archs or vision_archs):
        return False
    # Same flag requirement as the package branch: a truncation keeping a
    # `@ModelBase.register` decorator still cannot be driven.
    return bool(_CONVERTER_ADD_ARGUMENT_RE.search(source))


# The patcher parses flags with this same parser.add_argument match and raises 'no arguments found' when it matches nothing.
_CONVERTER_ADD_ARGUMENT_RE = re.compile(rb"parser\.add_argument\(")


def _read_converter_stage_manifest(stage_dir):
    """The stage manifest, or None when absent, unreadable, incomplete or written
    by an older schema. `completed` is written last, so its absence is exactly the
    signal that a previous attempt died part-way through."""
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
    """Whether this directory sits under the converter cache root.

    Containment alone does not make a directory ours: see _is_converter_stage_dir."""
    if not directory: return False
    try:
        root = os.path.realpath(_converter_cache_root())
        here = os.path.realpath(directory)
    except OSError:
        return False
    return here == root or here.startswith(root + os.sep)


def _is_converter_stage_dir(directory):
    """Whether this directory is one of our own staged revisions.

    Containment is not enough: the cache root is configurable, so a user's own
    checkout can sit beneath it and must not be written into. Only we write the
    stage manifest, so it is what identifies a stage."""
    return (
        _is_inside_converter_cache(directory)
        and _read_converter_stage_manifest(directory) is not None
    )


def _converter_stage_is_usable(stage_dir, repo = None, tag = None):
    """A cache hit: complete manifest, the identity we asked for, AND every
    required tree still on disk.

    The identity check is not redundant with the directory name: sanitising can map
    distinct tags onto one directory, so without comparing the manifest we would
    serve one revision's sources under another's. A mismatch is a miss."""
    manifest = _read_converter_stage_manifest(stage_dir)
    if manifest is None: return False
    if repo is not None and manifest.get("repo") != repo: return False
    if tag  is not None and manifest.get("tag")  != tag:  return False
    return _staged_sources_are_complete(stage_dir)


def _staged_converter_tag(converter_location):
    """The llama.cpp tag a converter was staged from, or None when it was not staged.

    The patched entrypoint is written beside the sources it imports, so the stage
    manifest is its sibling."""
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
    """What to actually do about an entrypoint with no conversion/ beside it.

    UNSLOTH_LLAMA_CPP_SCRIPTS_DIR outranks UNSLOTH_LLAMA_CPP_CONVERTER_TAG, so when
    that pin is what selected this directory, telling the user to set the tag sends
    them to a knob the pin will keep overriding: they set it, nothing changes, and
    the same sentence comes back. Name the knob that is actually in force."""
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
    """The message for an architecture the converter does not know.

    Sources are pinned to a single revision, so an upstream-only architecture will
    not convert until a release cuts. The remedy is the same whichever row of the
    ladder answered, so it is always named; only the sentence identifying the
    revision needs a staged converter, since an installed one carries no manifest.
    Naming the revision but withholding the remedy would leave the population this
    PR newly routes to an installed converter with no way out."""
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
    """Whether the user chose the llama.cpp revision; only an unpinned export may move to a newer release."""
    scripts_dir = os.environ.get("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR", "").strip()
    if scripts_dir and os.path.abspath(os.path.expanduser(scripts_dir)) != _internal_scripts_dir_pin:
        return True
    return any(os.environ.get(n, "").strip() for n in ("UNSLOTH_LLAMA_CPP_CONVERTER_TAG", "UNSLOTH_LLAMA_TAG"))


def _newer_converter_for(architecture, converter_location, supported_types = None):
    """(converter, text archs, vision archs) of the latest release when the converter at hand does not know
    `architecture` and that one does, else None.

    An installed llama.cpp is kept as it is for good, so one older than the model cannot convert it. Its folder is
    left alone (Unsloth Studio may be running from it): the newer converter comes from the staging cache."""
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
    """llama-quantize of the latest release, kept beside the staged converters, or None. For a GGUF whose
    architecture the installed llama-quantize is too old to read."""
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
    """Download the unslothai/llama.cpp source archive for `tag` and copy the
    converter trees into dest_folder. Returns the archive's sha256. Raises when the
    archive cannot be verified or does not carry the converter.

    These are the files the converter subprocess executes, so the archive must match
    the sha256 its release publishes in llama-prebuilt-sha256.json. When the caller
    has no digest for it, the release's own list is fetched; a release publishing
    none is refused rather than trusted."""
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
    """Return a directory holding convert_hf_to_gguf.py, convert_lora_to_gguf.py,
    conversion/ and gguf-py/ all taken from the same unslothai/llama.cpp release, or
    None when that is impossible. `tag` is a fork release tag; `repo` only names the
    cache entry, the sources always come from the fork release's verified archive.

    Transactional: probe, acquire into a private staging directory, validate,
    write `completed` LAST, publish by moving the directory into place. An
    interrupted attempt therefore leaves something that fails the probe.

    No lock: entries are keyed on an immutable tag, so two processes staging the
    same tag produce equivalent trees and whichever publishes first wins."""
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
    # Its own try: an unwritable cache root is a staging MISS returning None, not an
    # exception that would fail an export working today. It cannot live in the main
    # try, whose `finally` removes `staging`, which a failed mkdtemp never bound.
    try:
        os.makedirs(parent_dir, exist_ok = True)
        # Beside the destination so publication is a same-filesystem move, and
        # private to this process so cleanup can never touch a live entry.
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
            # A wreck from an attempt that died mid-publish blocks its own
            # replacement forever, so move it into our private staging dir for the
            # `finally` to dispose of, rather than deleting a tree in place.
            try:
                if _converter_stage_is_usable(stage_dir, repo = repo, tag = tag):
                    raise _StageRepairedByAnother()
                superseded = os.path.join(staging, "superseded")
                # os.rename, not shutil.move: taking the entry must be one atomic
                # step so nothing can be half moved.
                os.rename(stage_dir, superseded)
                # Re-check AFTER the move: a process publishing a valid replacement
                # in between leaves us holding ITS tree, which `finally` would delete
                # under its live export. Put a valid one straight back and adopt it.
                if _converter_stage_is_usable(superseded, repo = repo, tag = tag):
                    try:
                        os.rename(superseded, stage_dir)
                    except OSError:
                        # A third process published into the name; same revision, so
                        # ours is redundant.
                        pass
                    raise _StageRepairedByAnother()
            except _StageRepairedByAnother:
                pass
            except (OSError, shutil.Error):
                # Lost the repair race; the usability check below decides.
                pass
        if not os.path.exists(stage_dir):
            try:
                # os.rename, not shutil.move: move onto an EXISTING directory nests
                # the source inside it silently, while rename raises, which is the
                # signal the loser needs.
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
        # Only the private staging directory: published entries are never collected,
        # since readers hold no lock that would make that safe.
        shutil.rmtree(staging, ignore_errors = True)


def _unusable_prebuilt_marker(marker, why):
    logger.warning(
        f"Unsloth: Ignoring `{marker}` because {why}, so the GGUF converter cannot be "
        f"matched to the llama.cpp binaries installed beside it and the latest release "
        f"will be staged instead. Set UNSLOTH_LLAMA_CPP_CONVERTER_TAG to pin a revision."
    )
    return None, None


def _read_prebuilt_marker(install_folder):
    """The prebuilt marker's (repo, tag), or (None, None), so the converter can be
    staged from the same revision as the quantizer it will feed.

    A present-but-unusable marker is announced, not collapsed into the absent case:
    falling through stages the latest release, abandoning the binary match."""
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
    """b11443 for b11443-mix-d65395f: fork release tags are <upstream_tag>-mix-<sha>,
    the same upstream_tag each release's llama-prebuilt-sha256.json records."""
    return fork_tag.split("-mix-")[0]


def _staged_fork_release_tag_for(upstream_tag):
    """Newest fork release tag for upstream_tag already staged in the converter cache.

    The offline answer: no network, so only revisions on disk can be named."""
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
    """The unslothai/llama.cpp release tag that serves `tag`, or None.

    A fork tag (contains -mix-) is its own answer. A plain upstream tag such as
    b9999 maps to the newest published (non-draft, non-prerelease) fork release built
    on it; None when the fork never released on that upstream tag. Positive answers
    are memoized; offline, only revisions already staged in the cache are named."""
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
    """The unslothai/llama.cpp release tag a fresh install would get, memoized for
    the process. The releases/latest endpoint never returns a draft or prerelease.

    Otherwise a warm cache still pays a releases API round-trip per export.
    UNSLOTH_LLAMA_TAG is the cache key, not read inside, so changing the pin
    mid-process still re-resolves."""
    if _llama_tag_pin in _CONVERTER_RELEASE_TAGS:
        return _CONVERTER_RELEASE_TAGS[_llama_tag_pin]
    release = _resolve_llama_cpp_release(LLAMA_CPP_PUBLISHED_RELEASES_API)
    if release is None:
        # Failures are NOT remembered: a tag is immutable, but a failed lookup only
        # describes the network a second ago.
        return None
    _CONVERTER_RELEASE_TAGS[_llama_tag_pin] = release[0]
    return release[0]


_latest_converter_release_tag.cache_clear = _CONVERTER_RELEASE_TAGS.clear


def _resolve_converter_revision(llama_cpp_dir):
    """Which unslothai/llama.cpp release the converter sources should come from, as
    (repo, tag), or (None, None) when the answer is "whatever is already on disk".
    The repo is always unslothai/llama.cpp: converter sources are never fetched from
    upstream.

    Precedence, highest first:

      1. UNSLOTH_LLAMA_CPP_CONVERTER_TAG, the explicit escape hatch for an
         architecture newer than the installed release. A fork tag
         (b11443-mix-d65395f) is used as is; a plain upstream tag (b11443) maps to
         the newest fork release built on it. No such release resolves to
         (None, None), and the caller then fails the export naming the pin.
      2. UNSLOTH_PREBUILT_INFO.json, so the converter matches the binaries that
         will quantize its output. A marker left by an older install of an upstream
         ggml-org prebuilt maps its tag the same way, else falls through to 3.
      3. the latest fork release, which is the revision a fresh install would get.

    UNSLOTH_LLAMA_CPP_SCRIPTS_DIR is NOT a row: that explicit pin is authoritative
    and its caller returns before reaching here."""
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
        # A revision this process already resolved is a local fact, so a process
        # switched offline after staging can still find its own warm cache.
        memoized = _CONVERTER_RELEASE_TAGS.get(llama_tag_pin)
        if memoized:
            return LLAMA_CPP_FORK_REPO, memoized
        return None, None
    tag = _latest_converter_release_tag(llama_tag_pin)
    if not tag:
        return None, None
    return LLAMA_CPP_FORK_REPO, tag


def _hydrate_converter_sources(tag, install_folder, source_assets = None, checksums = None):
    """Copy convert_hf_to_gguf.py, conversion/ and gguf-py/ from the same-tag
    source tarball so check_llama_cpp and the converter machinery work
    without a git checkout, and tensor mappings match the binaries.

    Shares _extract_converter_sources_into with the export-time staging cache so the
    two cannot drift on which trees count as "the converter" or on mix-tag resolution."""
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
    """Download one prebuilt asset, verify, hydrate, validate in staging,
    then activate into llama_cpp_folder. Raises on any failure. source_assets is
    the release's asset map, used so the converter sources hydrate from the fork's
    own source tarball for "mix" tags (see _hydrate_converter_sources).
    require_cuda_device: a Linux CUDA bundle must see a CUDA device (_enable_cuda_bundle)."""
    parent_dir = os.path.dirname(llama_cpp_folder) or "."
    os.makedirs(parent_dir, exist_ok = True)
    # Stage next to the target so activation is an atomic same-filesystem move, and validate before touching the real folder.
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
            # Folder exists with broken or missing binaries: merge into it rather than deleting a tree the user may own.
            # symlinks=True keeps _link_cuda_runtime's links as links (copy2 placed no other symlinks).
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
        # Each attempt carries its own (repo, tag, checksums, source_assets) so
        # staging verifies the right sha256 and hydrates the converter from the
        # matching source. (repo, asset_name) dedups the macOS bundle, which both
        # fork selectors return.
        attempts = []          # [(repo, tag, checksums, source_assets, name, url, needs_cuda), ...]
        seen = set()           # {(repo, asset_name)}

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
            # 1: GPU bundle, only with a usable GPU target (or macOS Metal).
            # Probe the GPU target once and reuse it inside _select_gpu_assets.
            is_linux = platform.system() == "Linux"
            gpu_target = _detect_gpu_target() if (not is_darwin and (gpu_support or is_linux)) else None
            if gpu_support and (is_darwin or gpu_target is not None):
                _extend(fork_repo, fork_tag, fork_checksums, fork_assets,
                        _select_gpu_assets(fork_tag, fork_assets, manifest, target = gpu_target))
            elif is_linux and gpu_target is not None and gpu_target[0] == "cuda":
                # 1b: a CPU-oriented install (GGUF export) on a Linux CUDA host. The CUDA
                # bundle ships the same llama-quantize plus llama-cli / llama-server that
                # then offload with -ngl; the CPU bundle only computes on the CPU. Kept only
                # if its CUDA backend sees a GPU here, else the CPU bundle below is next.
                _extend(fork_repo, fork_tag, fork_checksums, fork_assets,
                        _select_gpu_assets(fork_tag, fork_assets, manifest, target = gpu_target),
                        needs_cuda = True)
            # 2: CPU bundle -- the final prebuilt fallback for CPU-oriented
            # installs. Skipped for an explicit GPU request so a failed GPU
            # prebuilt compiles a GPU-enabled build (the pre-prebuilt behavior)
            # rather than silently landing on a CPU-only prebuilt. macOS export
            # passes gpu_support=False and still gets the right archive: on Darwin
            # the CPU selector returns the same universal macOS/Metal bundle.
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


# The source build's last resort when no release source can be placed: the fork's default branch.
LLAMA_CPP_FORK_GIT_URL = f"https://github.com/{LLAMA_CPP_FORK_REPO}"
# UNSLOTH_LLAMA_TAG pin -> (tag, assets) of the release the prebuilt install resolved, so a source build that
# follows a failed prebuilt compiles that same release.
_PREBUILT_RESOLVED_RELEASE = {}


def _source_build_release():
    """(tag, assets) of the unslothai/llama.cpp release a source build compiles: the one the prebuilt install
    resolved in this process, else resolved the same way now (UNSLOTH_LLAMA_TAG, else the latest). None when no
    release resolves."""
    pin = os.environ.get("UNSLOTH_LLAMA_TAG", "").strip()
    if pin in _PREBUILT_RESOLVED_RELEASE:
        return _PREBUILT_RESOLVED_RELEASE[pin]
    return _resolve_llama_cpp_release(LLAMA_CPP_PUBLISHED_RELEASES_API)


def _install_fork_release_source(llama_cpp_folder):
    """Place the unslothai/llama.cpp release's source tree at llama_cpp_folder for a source build. Returns the tag,
    or None with nothing written.

    The tree comes from the release's llama.cpp-source-<tag>.tar.gz, verified against the sha256 the release
    publishes: the upstream base plus the merged pins that its prebuilt binaries and converter were built from. The
    fork's git tags mark its scripts branch, not that merged tree, so a `git clone --branch <tag>` would compile
    something else."""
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
    """Gate for the prebuilt path; UNSLOTH_LLAMA_FORCE_COMPILE=1 always
    compiles. No exception ever propagates to install_llama_cpp."""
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
    """LoRA export runs convert_lora_to_gguf.py straight from the installed folder, without _download_convert_hf_to_gguf."""
    @functools.wraps(install)
    def wrapped(llama_cpp_folder = LLAMA_CPP_DEFAULT_DIR, *args, **kwargs):
        result = install(llama_cpp_folder, *args, **kwargs)
        _patch_granite_layer_types(llama_cpp_folder)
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
    # Installs llama.cpp
    quantizer = None
    converter = None

    gpu_support = "ON" if gpu_support else "OFF"

    needs_clone = False
    needs_build = False
    needs_wipe  = False

    # Ensure ~/.unsloth/ exists before we try to use it
    os.makedirs(UNSLOTH_HOME, exist_ok=True)

    # C3: Backward compat -- if using the new default location but CWD has a working ./llama.cpp, use it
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
            pass  # CWD copy is broken, proceed with default location

    if os.path.exists(llama_cpp_folder):
        # Repo integrity check -- a source checkout has src/ggml/common; a
        # prebuilt install instead carries the UNSLOTH_PREBUILT_INFO.json marker
        required_dirs = ['src', 'ggml', 'common']
        is_source_checkout = all(os.path.isdir(os.path.join(llama_cpp_folder, d)) for d in required_dirs)
        is_prebuilt_install = os.path.isfile(os.path.join(llama_cpp_folder, UNSLOTH_PREBUILT_INFO_FILENAME))
        if not (is_source_checkout or is_prebuilt_install):
            print("Unsloth: llama.cpp repo appears corrupted (missing src/ggml/common) - will re-clone")
            # Deleting is part of installing, so it waits for the opt-out check below.
            # `llama_cpp_folder` can be a custom path holding the user's own files, and
            # wiping it only to then report that installation was declined would be the
            # worst of both outcomes.
            needs_wipe = True
            needs_clone = True
            needs_build = True
        else:
            # Repo is intact -- check for existing binaries
            try:
                quantizer, converter = check_llama_cpp(llama_cpp_folder=llama_cpp_folder)
                # C2: If binaries work, use them directly (no auto-update)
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

    # Everything below this point installs something: the prebuilt download, the clone, and
    # do_we_need_sudo, which probes by RUNNING `apt-get update -y` / `pacman -Sy` / a yum
    # check-update and then retrying under sudo. Checking the opt-out only inside
    # install_package left all of that reachable, so UNSLOTH_AUTO_INSTALL=0 still fetched and
    # activated a prebuilt llama.cpp, and still ran a package-manager update as root.
    # An existing install is unaffected: that returns above without reaching here.
    if (needs_build or needs_clone) and not _auto_install_enabled():
        raise RuntimeError(
            "Unsloth: llama.cpp is not installed and automatic installation was declined "
            "(UNSLOTH_AUTO_INSTALL=0)!\n"\
            "Please install llama.cpp manually via https://docs.unsloth.ai/basics/troubleshooting-and-faqs#how-do-i-manually-save-to-gguf"
        )

    if needs_wipe:
        # C4: Only delete if the path is safe
        if _is_safe_to_delete(llama_cpp_folder):
            shutil.rmtree(llama_cpp_folder)
        else:
            raise RuntimeError(
                f"Unsloth: llama.cpp at `{llama_cpp_folder}` appears corrupted but is not in a safe location to delete.\n"
                f"Please manually remove or fix it."
            )

    # Prefer official prebuilt binaries before any source-build work
    # (no system package installs, no clone, no compile).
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

    # Clone repo if needed
    if needs_clone:
        parent_dir = os.path.dirname(llama_cpp_folder)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        # Always unslothai/llama.cpp: the source of the release a prebuilt install would use, else the fork's
        # default branch.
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
            # H2: Quote path to handle spaces in directory names
            quoted_folder = shlex.quote(llama_cpp_folder) if not IS_WINDOWS else f'"{llama_cpp_folder}"'
            try_execute_with_auto_install(
                f"git clone {LLAMA_CPP_FORK_GIT_URL} {quoted_folder}",
                **kwargs
            )
    pass

    pip = check_pip()

    # Install Python packages (only if not already satisfied)
    try_execute(_pip_install_command(pip, "gguf protobuf sentencepiece mistral_common"), **kwargs)
    if just_clone_repo: return llama_cpp_folder

    if needs_build:
        print("Unsloth: Building llama.cpp - please wait 1 to 3 minutes")
    if gpu_support == "ON":
        print("Unsloth: Building llama.cpp with GPU support")

    build_success = False
    build_errors = []

    # Check for Colab / Kaggle, and deduct some CPUs to conserve memory
    cpu_count = psutil.cpu_count() or 1
    if IS_COLAB_ENVIRONMENT or IS_KAGGLE_ENVIRONMENT:
        cpu_count = cpu_count - 1
        cpu_count = max(cpu_count, 1)

    if IS_WINDOWS:
        # Windows: cmake-only build with Visual Studio generator
        # Aligned with setup.ps1 Phase 4 build logic
        try:
            build_dir = os.path.join(llama_cpp_folder, "build")

            # Detect Visual Studio generator
            cmake_generator, vs_install_path = _find_visual_studio()

            if not cmake_generator:
                raise RuntimeError(
                    "Unsloth: Visual Studio Build Tools not found.\n"
                    "Install via: winget install Microsoft.VisualStudio.2022.BuildTools "
                    '--override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive --wait"'
                )

            # cmake configure
            cmake_args = [
                "cmake", "-S", llama_cpp_folder, "-B", build_dir,
                "-G", cmake_generator,
                "-Wno-dev",
                "-DBUILD_SHARED_LIBS=OFF",
                *_gpu_cmake_flags(gpu_support),
            ]
            if vs_install_path:
                cmake_args.append(f"-DCMAKE_GENERATOR_INSTANCE={vs_install_path}")

            # Check for OpenSSL (enables HTTPS for llama-server)
            openssl_root = _find_openssl_root()
            if openssl_root:
                cmake_args.extend([
                    f"-DOPENSSL_ROOT_DIR={openssl_root}",
                    "-DLLAMA_OPENSSL=ON",  # Defined in common/CMakeLists.txt
                ])

            # cmake build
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
                    # Clean up any partial build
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
        # Linux/macOS: Try make first, then cmake. Modern llama.cpp Makefiles
        # are CMake migration stubs; skip make there so the misleading
        # "Build system changed" error never surfaces (unslothai/unsloth#5832).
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
            # Use cmake instead
            try:
                # Clean up any partial build
                try_execute(f"rm -rf build", cwd = llama_cpp_folder, **kwargs)

                # Build cmake configure command with library detection.
                # Set CMAKE_BUILD_TYPE=Release at configure time: on single-config
                # generators (Unix Makefiles / Ninja on Linux/macOS) the build
                # step's `--config Release` is ignored, so without this the
                # binaries are built unoptimized.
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

                # Detect OpenSSL library paths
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
                        # LLAMA_CURL is deprecated upstream (ggml-org/llama.cpp#18791),
                        # so we pass ignore_deprecation=True to handle any deprecation warnings.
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
                # Move compiled objects to main folder.
                # Remove only the target binaries first to avoid
                # "same file" errors when symlinks point into build/bin/.
                try_execute(
                    "rm -f " + " ".join(llama_cpp_targets) + " && cp build/bin/llama-* .",
                    cwd = llama_cpp_folder,
                    **kwargs
                )
                build_success = True
                # Remove build folder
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

    # Check if it installed correctly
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
    """Read (text_archs, vision_archs) out of a monolithic convert_hf_to_gguf.py.

    Parsed, not imported: the file is downloaded from llama.cpp master at
    runtime, so importing it would execute whatever the download contained.
    Mirrors _extract_dict_keys_from_conversion_init for the package layout.
    """
    try:
        tree = ast.parse(source_bytes)
    except Exception:
        return set(), set()

    text_archs   = set()
    vision_archs = set()

    def _is_register_call(node):
        # Matches ModelBase.register(...) / Model.register(...) / <X>.register(...)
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
            # model_type=ModelType.MMPROJ, or a bare MMPROJ / "mmproj"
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

    # A converter may seed `_model_classes` literally instead of decorating. The
    # import path saw those entries, so harvest them rather than report nothing.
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

# Idempotency marker for the monolith branding patch, which edits the in-memory entrypoint and so cannot add a marker comment of its own.
_UNSLOTH_BRANDING_LINE = b"self.metadata.quantized_by = 'Unsloth'"

_GGUF_GUARD_LINE = b"except AttributeError: gguf."
# Anchored on the except half, since `try: gguf.X` also matches the reference scan.
_GGUF_GUARD_PATTERN = re.compile(rb"except AttributeError: gguf\.([\.A-Z_0-9]{3,}) = None")
# Matches the whole guard so the reference scan can run with previous guards stripped; otherwise it finds gguf.X inside its own guards and re-guards every name.
_GGUF_GUARD_BLOCK_PATTERN = re.compile(
    rb"try: gguf\.[\.A-Z_0-9]{3,}\r?\n?except AttributeError: gguf\.[\.A-Z_0-9]{3,} = None\r?\n?"
)
_BRANDING_PATTERN = re.compile(
    rb"(self\.metadata \= gguf\.Metadata\.load\(.+?\))([\n\r]+([\s\t]{4,}))",
    flags = re.MULTILINE,
)


def _get_llama_cpp_dir(local_script_info):
    """Directory holding the converter being patched: UNSLOTH_LLAMA_CPP_SCRIPTS_DIR
    when set, else ~/.unsloth/llama.cpp. Single anchor for layout detection,
    branding patch, Qwen check, and sibling-info cache key."""
    if local_script_info is not None:
        return os.path.dirname(local_script_info[0])
    return LLAMA_CPP_DEFAULT_DIR
pass


# Enough to cover the package a converter imports without walking a tree an
# attacker chooses the size of. Measured against llama.cpp master: conversion/
# holds 94 modules today, so the original 64 refused the real package on every
# export and, under UNSLOTH_CONVERTER_SCAN_STRICT, refused the export itself.
# A cap below the thing it is meant to read is not a safety margin.
MAX_CONVERSION_PACKAGE_FILES = 256
# Caps traversal: empty dirs skip the file cap, and a huge tree was walked on every export.
MAX_CONVERSION_PACKAGE_ENTRIES = 4096
# And a bound on how many places get that allowance. Every root directory became
# a location of its own, with no limit on how many there could be, so a tree with
# thousands of top-level directories multiplied the per-location budget by
# thousands. llama.cpp master has about twenty. Crossing this is not reported
# separately: a root that wide trips the root location's own entry budget, which
# already says the tree is too big to read.
MAX_SCAN_LOCATIONS = 64

# Keying on this self-generated converter made each cache miss rewrite it and miss again; exclude it by exact name only
# where written, since a prefix match let a conversion/ module skip both the scan and the key, and a clean __init__.py
# could then import and run it.
GENERATED_CONVERTER_NAME = "unsloth_convert_hf_to_gguf.py"

# Not read whole: past MAX_MODULE_BYTES a module can't be judged; a huge one exhausted memory.
MAX_MODULE_BYTES = 8 * 1024 * 1024
MODULE_READ_CHUNK = 1024 * 1024

# Scans conversion/ and gguf-py/gguf: gguf-py comes from the same undigested tarball and is put on sys.path, so scanning
# only conversion/ let a payload run, strict mode included.
IMPORTED_PACKAGE_SUBDIRS = ("conversion", "gguf-py/gguf")

# The directories that end up on sys.path: the converter's own, which Python puts
# at index 0 for the subprocess, and gguf-py, which the entrypoint inserts itself.
# Anything directly under either is importable by its own name.
IMPORT_ROOTS = (".", "gguf-py")
# Packages imported by name; only in these is a native file a Python module rather than one of the prebuilt bundle's runtime libraries.
NAMED_IMPORT_PACKAGES = frozenset(IMPORTED_PACKAGE_SUBDIRS)

# gguf-py's command line tools: a finding in one counts only once something the converter runs can load it.
GGUF_TOOLS_PREFIX = "scripts/"
# Always count: Unsloth's decision model export imports gguf.scripts.gguf_new_metadata, which runs __init__.py too.
GGUF_TOOLS_UNSLOTH_IMPORTS = frozenset(("__init__.py", "gguf_new_metadata.py"))
# Names that run or import code picked by a value. Unless that value is readable, any file could be the one it picks.
CODE_LOADER_NAMES = frozenset((
    "__import__", "import_module", "spec_from_file_location", "SourceFileLoader",
    "exec_module", "load_module", "runpy", "pkgutil", "imp",
    "exec", "eval", "compile", "builtins", "__builtins__",
    "__path__", "_gcd_import", "get_code", "marshal", "pydoc", "runsource", "subprocess",
))

# Files Python executes that a source scan cannot read: native extensions are dlopened, and a .pyc with no source beside it runs as a sourceless import.
NATIVE_MODULE_SUFFIXES = (".so", ".pyd", ".dll", ".dylib")
BYTECODE_SUFFIXES = (".pyc", ".pyo")
COLLECTED_MODULE_SUFFIXES = (".py",) + BYTECODE_SUFFIXES + NATIVE_MODULE_SUFFIXES


def _purge_regenerable_bytecode(
    package_dir, entry_limit = None, recursive = True, boundary = None,
):
    """Delete bytecode caches that came with an unverified package.

    CPython's cache validation proves that a .pyc CLAIMS to belong to the source
    beside it, not that its bytecode was compiled from that source: a timestamp
    cache is accepted when the source's mtime and size match the header, and a
    checked-hash cache when the source hashes to the value in the header. Anyone
    who ships both files sets both, so a clean .py can be paired with arbitrary
    marshalled code and that code is what runs. Verified directly: a
    timestamp-validated cache whose source reads `VALUE = "clean"` imported as
    `PWNED`. So the invalidation mode says nothing about trust, and an earlier
    version of this file was wrong to read it that way.

    Deleting is better than reporting for any cache that has a source, because
    Python simply rebuilds it from the .py this scan did read: nothing is lost,
    nothing legitimate breaks, and an ordinary export's own caches are removed
    and rebuilt without a word. A sourceless .pyc is left alone and reported
    instead, since deleting that one would break a package that needs it.

    Returns the caches it could not remove, which are reported like any other
    file Python will execute and this scan cannot read.
    """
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
                            # Containment, unlike the scan (which follows symlinks as the import does): a symlink to an
                            # unrelated directory must not have its caches deleted, even before strict mode refuses.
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


# Named like PackageWalk: a positional read of an older shape would silently go wrong once fields are added.
ScanLocation = collections.namedtuple("ScanLocation", "label path recursive natives skip")
# Named too: `truncated` has to reach the caller, and a bare list could not say it.
ScanPlan = collections.namedtuple("ScanPlan", "locations truncated")


def _imported_top_level_names(directory, only = None, recursive = False):
    """The top-level names imported by the modules under `directory`.

    `only` names the files to read, or None for every module. `recursive` walks
    nested packages too, because `conversion/__init__.py` can import
    `conversion.nested.mod` and that module's own imports are just as much a part
    of what the converter runs.

    Returns None when nothing here could be parsed, which the caller reads as "do
    not narrow anything on the strength of this": a syntax error must not be a way
    to choose what gets looked at.
    """
    names, parsed_any, read = set(), False, 0
    pending = [directory]
    seen = set()
    # ONE budget for the whole traversal, not one per directory. Counting per
    # directory bounded nothing: `read` advances only for .py files, so a tree
    # that branches without holding any modules was walked in full. A checkout
    # with 14400 empty directories, three and a half times this budget, was
    # traversed entirely, and nothing about that shape is hard to build at a
    # scale that stalls the export before strict mode can refuse the checkout.
    examined = 0
    while pending and read < MAX_CONVERSION_PACKAGE_FILES:
        if examined > MAX_CONVERSION_PACKAGE_ENTRIES:
            # An early exit, not the bound. The check inside the scandir loop is
            # what stops the walk; without this the queue would still drain, one
            # scandir per directory that breaks on its first entry.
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
                    # Iterated lazily and counted, not materialized: a checkout
                    # with millions of entries in one directory would otherwise
                    # exhaust memory here, before any budget was consulted, and
                    # this runs on a tree nothing has verified yet.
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
    """Every place the converter can import from, as a ScanPlan of ScanLocations.

    Two directories go on sys.path: the one the converter script sits in, which
    Python puts at index 0 for the subprocess, and gguf-py, which the entrypoint
    inserts at index 1 itself. Both are IMPORT ROOTS, meaning anything directly
    under them is importable by its own name. Scanning gguf-py/gguf while leaving
    the rest of gguf-py alone left `gguf-py/payload.py` importable as `payload`
    from a clean-looking gguf/__init__.py, and nothing read it.

    Each import root contributes its own modules, walked WITHOUT recursion, and
    each directory under it as a location of its own. The root's subdirectories
    are the rest of the llama.cpp checkout, which is enormous and not importable
    as one thing; walking it whole would cross every budget on an ordinary
    install and refuse the export. A directory that is itself an import root is
    not also taken as a child of another, so gguf-py is walked once.

    `natives` is true only for the packages the converter imports by name. A
    prebuilt install copies the bundle's own .so and .dylib into the root and
    beside it, so calling those Python modules refused every ordinary install.

    One list, used by the scan, the bytecode purge and the cache key alike.
    Keeping two of these in step by hand is what left gguf-py scanned but
    unkeyed earlier in this branch.
    """
    if not llama_cpp_dir or not os.path.isdir(llama_cpp_dir):
        return ScanPlan([], False)

    def _path_of(label):
        return llama_cpp_dir if label == "." else os.path.join(llama_cpp_dir, *label.split("/"))

    locations, truncated = [], False
    root_labels = [label for label in IMPORT_ROOTS if os.path.isdir(_path_of(label))]
    # The converter's own sources, not every script in the checkout. Reading the
    # root wholesale put `examples` back in the scan set, because llama.cpp's
    # unrelated convert_llama_ggml_to_gguf.py imports examples.convert_legacy_llama
    # and Unsloth never runs that script.
    # Seeded from the entrypoint AND the packages it imports. Seeding from the
    # entrypoint alone looks equivalent, since conversion/ and gguf-py/gguf are
    # taken by name below and feed their own imports back, but it is not: a
    # checkout whose entrypoint is missing, renamed or unparseable then yields
    # nothing at all, and nothing means "widen to every directory". Reading the
    # packages too is what keeps such a checkout narrow.
    seeds = [(llama_cpp_dir, LLAMA_CPP_CONVERTER_FILENAMES + (GENERATED_CONVERTER_NAME,))]
    seeds += [
        (_path_of(label), None) for label in IMPORTED_PACKAGE_SUBDIRS
        if os.path.isdir(_path_of(label))
    ]
    imported_names = set()
    unreadable = True
    walked = set()
    for path, only in seeds:
        # Recursively for the packages, and remembered: these are admitted below
        # by name and their imports collected again there, and parsing each of
        # them twice was 250 ms of the 560 ms this took per export on a checkout
        # the size of llama.cpp master.
        recursive = only is None
        found = _imported_top_level_names(path, only = only, recursive = recursive)
        if recursive:
            walked.add(os.path.realpath(path))
        if found is None:
            continue
        unreadable = False
        imported_names |= found
    if unreadable:
        # Nothing could be parsed, so there is no closure to narrow by and every
        # directory is a candidate again.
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
    # Every child directory of every import root, as candidates. Collected first
    # and then filtered in passes, because the closure grows as it is walked: a
    # directory admitted late can import the name of one passed over early, and a
    # single scandir pass would have already skipped it. conversion/nested/mod.py
    # importing a root `payload` package is exactly that shape.
    candidates = []
    for label in root_labels:
        try:
            with os.scandir(_path_of(label)) as scanner:
                examined = 0
                for entry in scanner:
                    # Counted as they arrive. Collecting every child first and
                    # capping afterwards meant a downloaded tree with millions of
                    # entries in its root exhausted memory before the cap, the
                    # truncation finding or a strict-mode refusal could say
                    # anything at all.
                    examined += 1
                    if examined > MAX_CONVERSION_PACKAGE_ENTRIES:
                        truncated = True
                        break
                    child = entry.name if label == "." else f"{label}/{entry.name}"
                    if child in root_labels or entry.name == "__pycache__":
                        # An import root is walked as itself, and a cache belongs
                        # to the directory whose modules it holds.
                        continue
                    try:
                        if not entry.is_dir():
                            continue
                    except OSError:
                        continue
                    candidates.append((child, entry.name, entry.path))
        except OSError:
            continue

    # A directory is scanned when the converter imports its name. Scanning every
    # directory in the checkout instead read files no import can reach, and
    # measured against a real clone of llama.cpp master that was not a
    # theoretical cost: scripts/server-bench.py polls a /health endpoint in a
    # while loop and examples/llama-eval/llama-eval.py spawns a process, so the
    # scan reported both on every export and UNSLOTH_CONVERTER_SCAN_STRICT
    # refused the export outright. A control that rejects every clean upstream
    # checkout is not a control.
    #
    # Name-matched rather than skipped, because a directory called gguf or torch
    # beside the converter SHADOWS the real package for the subprocess:
    # llama.cpp's own directory is sys.path[0] there, so it wins over
    # site-packages. That is the case these directories were added for, and it is
    # the one kept.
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
                # This directory is part of what runs, so what IT imports is too.
                walked.add(os.path.realpath(path))
                reached = _imported_top_level_names(path, recursive = True)
                if reached:
                    imported_names |= reached
            if len(locations) > MAX_SCAN_LOCATIONS:
                # One past, then trim: stopping AT the cap called a root of
                # exactly that many directories truncated and refused it under
                # strict mode, the same off-by-one the file and entry budgets
                # avoid by asking for one more than they keep. Reported rather
                # than dropped quietly, because a root wide enough to reach this
                # is nowhere near the entry budget that would otherwise have said
                # something.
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
    """The files of gguf-py/gguf/scripts that nothing the converter runs can load.

    None of them when anything is unread or loads code under a computed name, so doubt keeps the finding.
    """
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
    """Purge every imported package's supplied bytecode, and say what is stuck.

    Called before the patcher cache is consulted, not only inside it. The purge
    used to run within the cached function, so once strict mode had completed one
    clean export in a long-lived process, dropping a fresh valid .pyc beside an
    unchanged source left every component of the key identical: the cached result
    came back, nothing purged it, and the next converter subprocess executed it.

    The names it could not delete travel into the key, so bytecode that appears
    and cannot be removed re-runs the scan that reports it, rather than hiding
    behind a cache entry made when the tree was clean.
    """
    if not llama_cpp_dir:
        return ()
    if scan_is_disabled():
        # With the opt-out set this does nothing, since deleting files inside a checkout the user pinned is the last thing it should do.
        return ()
    if is_local_copy:
        # A pinned local copy is reported but never rewritten; a checkout someone works in has its own caches, which are none of this scan's business.
        return ()
    stuck = []
    for location in _scanned_locations(llama_cpp_dir).locations:
        stuck.extend(
            f"{location.label}/{name}"
            for name in _purge_regenerable_bytecode(
                location.path,
                entry_limit = MAX_CONVERSION_PACKAGE_ENTRIES + 1,
                recursive = location.recursive,
                # Boundary is the checkout, not this location: _scanned_locations promotes a top-level symlink to its
                # own location, so containment measured there would delete a linked tree's caches.
                boundary = llama_cpp_dir,
            )
        )
    return tuple(sorted(stuck))


def _bytecode_matches_its_source(cache_path, source_path):
    """Whether this cache really is the compiled form of that source.

    Only asked when the cache is being left in place, which is what happens for a
    checkout the user pinned. "A cache exists" is not a finding there: an ordinary
    working tree has one per module, and warning about all of them on every export
    is the false positive this module says is worse than the warning is a win.
    Measured on a tree shaped like llama.cpp master, that was seven warnings
    naming 215 files, every time.

    "This cache disagrees with the source beside it" IS a finding, and it is the
    whole of the attack: CPython checks the header against the source and never
    checks that the bytecode came from it. Compiling the source and comparing is
    exact for the interpreter that will run the converter, which is this one.
    Anything unreadable or unparseable counts as disagreement, since then nothing
    here can say it agrees.
    """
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
        # Bytecode built by a different Python is not reported: this interpreter never loads that file, and warning
        # would flag every checkout used with two Pythons.
        return True
    payload = cached[16:]
    try:
        # Compile with dont_inherit as importlib's loader does; otherwise the calling code's future flags land in the
        # code object and every cache reads as a mismatch.
        code = compile(source, source_path, "exec", dont_inherit = True)
        if payload == marshal.dumps(code):
            return True
        # marshal tags the outermost object with FLAG_REF only when its refcount is above one, so on mismatch recompile
        # without holding it to compare code rather than writers; rare path.
        del code
        return payload == marshal.dumps(
            compile(source, source_path, "exec", dont_inherit = True)
        )
    except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
        return False


def _stays_within(root, path):
    """Whether `path` resolves to somewhere still under `root`."""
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
    """Whether this cache has a .py beside it that Python can rebuild it from."""
    return _source_beside(root, name) is not None


def _counts_as_a_module(root, name, purged = True, verify = True):
    """Whether this file is one the scan has to account for.

    A .py is read; a native extension and a sourceless .pyc cannot be read and so
    are reported. Everything else here is a bytecode cache of a .py that is
    already counted, and those must NOT count: an ordinary export leaves one per
    module behind, so counting them made a package of 40 modules with 25 caches
    read as 65 files, over the cap. That is a false security warning in advisory
    mode and, under UNSLOTH_CONVERTER_SCAN_STRICT, a refusal of every export
    after the first, which is the one outcome this scan must never produce.

    Decided here rather than after the walk because the cap stops the walk, so a
    file that does not count must not consume the budget either.
    """
    suffix = os.path.splitext(name)[1].lower()
    if suffix == ".py" or suffix in NATIVE_MODULE_SUFFIXES:
        return True
    if suffix not in BYTECODE_SUFFIXES:
        return False
    # A cache with a source is deleted before the converter runs and rebuilt by
    # Python from the .py this scan read, so it is not a module of its own. One
    # without a source is, and gets reported.
    #
    # Unless nothing was deleted. For a pinned checkout this scan does not touch
    # the user's files, and a cache left in place executes instead of the source
    # beside it, whatever that source says. Reported then, but only when it
    # actually disagrees with that source: every working tree carries one cache
    # per module, and reporting those was seven warnings naming 215 files on
    # every export of a tree shaped like llama.cpp master.
    source = _source_beside(root, name)
    if source is None:
        if os.path.basename(root) == "__pycache__":
            # Not importable, so not code that runs. CPython loads a sourceless
            # cache only from the legacy location, mod.pyc in the package
            # directory itself; a __pycache__ entry whose .py is gone is dead
            # weight an upstream update leaves behind. Verified directly: with
            # the source deleted, importing it raises ModuleNotFoundError, while
            # the same bytes copied to the legacy path import and run.
            return False
        return True                 # nothing could rebuild it: reported
    if purged:
        return False                # deleted before the converter runs
    if not verify:
        # The cache key asks a different question: not "is this a finding" but
        # "has anything the converter will execute changed since the last scan".
        # Every cache a pin keeps answers that one, and answering it by compiling
        # each source would put the scan's cost on every export instead of on
        # the cache miss.
        return True
    # Left in place, so it is what executes. Reported only when it disagrees with
    # the source that was scanned, which is the difference between a finding and
    # an ordinary working tree.
    return not _bytecode_matches_its_source(os.path.join(root, name), source)


def _unscannable_modules(package_dir, names, natives = True):
    """The collected names Python can execute and `warn_on_suspicious_converter` cannot read.

    Native extensions, and bytecode with no source to rebuild it from. A cache
    that HAS a source never reaches here: _purge_regenerable_bytecode removes it
    before the converter runs, and anything it could not remove is reported by
    that function instead.
    """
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
    """Hashable (path, digest) pairs for EVERY module the converter imports,
    folded into the patcher cache key so re-pulled checkouts re-patch and
    re-scan. None only when there is nothing on disk to look at.

    Covers the same places the scan does, the converter's own directory included.
    A monolith checkout used to key on nothing, which is exactly where a module
    that shadows one of the converter's imports would sit.

    Every package in IMPORTED_PACKAGE_SUBDIRS, not just conversion/: the key is
    what decides whether the scan runs again, so a package it does not cover is
    one a long-lived process will re-import without rescanning.

    Every module, not the three the patcher edits. The key also decides whether
    _scan_conversion_package runs again, and that reads the whole directory: with
    only __init__.py, base.py and qwen.py in the key, changing any other module
    in a long-lived process left the key identical, so the next export returned
    the cached converter without rescanning and then executed the changed file.
    The same MAX_CONVERSION_PACKAGE_FILES cap applies, for the same reason it
    applies there, and the count travels in the key so crossing the cap is itself
    a change. The count saturates one past the cap, because the walk stops there;
    above the cap the package is reported as unread on every pass that scans it,
    so the key is not what protects anything there and buying a finer count would
    cost an unbounded walk of a directory an attacker sized."""
    # Every existing directory is keyed: skipping conversion/ without base.py let a changed module reuse the cache
    # unscanned; with the scan off, (mtime, size) still moves on re-pull, and _converter_scan_mode is in the key.
    _scan_off = scan_is_disabled()

    def _identity(p):
        if _scan_off:
            try:
                stat = os.stat(p)
                return (p, stat.st_size, stat.st_mtime_ns)
            except OSError:
                return (p, -1, 0)
        # The bytes, not (mtime, size): a module replaced with same-sized content
        # under a preserved mtime left the key identical, so the next export
        # returned the cached converter without rescanning and the subprocess
        # imported bytes nothing had read. That is a metadata copy away from
        # deliberate, and free on a coarse-timestamp filesystem. Hashing at most
        # MAX_CONVERSION_PACKAGE_FILES small modules is nothing beside the export
        # this key gates, and the scan reads the same bytes anyway.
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
            # The size travels beside the digest of the prefix, so a file too big
            # for this scan to read still moves the key when it changes length.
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
            # A pin's caches run in the next subprocess, so the key must move when they change; they are only identified
            # here, not verified, since verifying costs far more on every export.
            purged = not is_local_copy,
            verify = False,
        )
        names = walk.names if walk.names is not None else ["__init__.py", "base.py"]
        # Unreadable directories go in the key too: one becoming readable, or a new one appearing, changes what the scan can say, so it must re-run.
        header.append((subdir, len(names), walk.complete, walk.unreadable))
        entries.extend(
            _identity(os.path.join(package_dir, *name.split("/")))
            for name in names[:MAX_CONVERSION_PACKAGE_FILES]
        )
    if not found_any:
        # Nothing on disk at all, not even a directory to look in.
        return None
    # The header stays one element however much it carries: callers read per-module entries as info[1:], so widening it
    # would feed them a count or flag where they expect a (path, digest) pair.
    return (tuple(header),) + tuple(entries)
pass


class _StageRepairedByAnother(Exception):
    """Another process published a valid entry while we were about to clear ours."""


class _ConverterSourcesIncomplete(RuntimeError):
    """The converter entrypoint and its conversion/ package are not both present.

    Its own type so the patcher's broad `except Exception` re-raises the actionable
    message unchanged."""


def _detect_converter_layout(entry_content_bytes, llama_cpp_dir):
    """Return 'package', 'monolith' or 'incomplete' for a converter entrypoint.

    Structural, never by import:

      package    entrypoint imports the conversion/ package, in any spelling, AND
                 conversion/__init__.py + conversion/base.py exist on disk.
      monolith   entrypoint carries the model classes itself (no conversion import).
      incomplete entrypoint imports conversion/ but the package is not on disk.

    'incomplete' used to be reported as 'monolith', which silently produced empty
    arch sets, skipped patches and a shim whose own import cannot resolve. Naming it
    lets the caller stage co-versioned sources instead."""
    try:
        if not _source_imports_conversion_package(entry_content_bytes):
            return "monolith"
        init_py = os.path.join(llama_cpp_dir, "conversion", "__init__.py")
        base_py = os.path.join(llama_cpp_dir, "conversion", "base.py")
        if os.path.isfile(init_py) and os.path.isfile(base_py):
            return "package"
        return "incomplete"
    except Exception:
        # Detection is best-effort; on any I/O or attribute error fall back
        # to monolith so the legacy regex patches still run.
        return "monolith"
pass


def _converter_dir_is_incomplete(llama_cpp_dir):
    """Whether this directory holds a converter that cannot run as it stands.

    Positive evidence only: an entrypoint that imports conversion/ with no such
    package beside it. A directory with no converter is empty, not incomplete."""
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
    """AST-parse conversion/__init__.py for TEXT_MODEL_MAP / MMPROJ_MODEL_MAP
    keys. Used as the arch allowlist on the new layout, where
    ModelBase._model_classes is empty until load_all_models() runs."""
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
    """The line ending the file mostly uses, b"\r\n" or b"\n".

    The patches below insert whole lines, so a CRLF checkout must stay CRLF rather
    than come out mixed. A lone CR is not a line ending in Python 3, so counting
    is enough."""
    # All Unsloth Zoo code licensed under LGPLv3
    crlf = content.count(b"\r\n")
    if crlf == 0: return b"\n"
    return b"\r\n" if crlf >= (content.count(b"\n") - crlf) else b"\n"
pass


def _apply_branding_patch_to_base(conv_base_path):
    """Insert Unsloth metadata branding after `self.metadata = gguf.Metadata.load(...)`
    in conversion/base.py (idempotent via a one-line marker).
    Returns 'applied' / 'already-applied' / 'pattern-missing'."""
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
        # Atomic write: conversion/base.py is shared, and a partial write would surface as a SyntaxError in the converter child, not here.
        _atomic_write_bytes(conv_base_path, new_content)
    except OSError:
        return "pattern-missing"
    return "applied"
pass


_GRANITE_ATTENTION_PATTERN = re.compile(rb"""\btyp == (["'])attention\1""")


def _patch_granite_layer_types(llama_cpp_dir):
    """Make conversion/granite.py count transformers 5's "full_attention" layer_type as attention; without it every Granite 4 / Bamba layer reads as Mamba."""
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
    """Rewrite `n_experts = self.hparams["num_experts"]` to also accept
    num_local_experts, reusing the captured indent (the converter is not always
    written at the same depth) and line ending. Returns (new_content, applied)."""
    # A match on the last line carries no terminator to reuse; inherit the file's own.
    fallback = eol_fallback or _dominant_newline(content)

    def _replace(match):
        indent, trailer, newline = match.group(1), match.group(3), match.group(4)
        eol = newline or fallback
        # Keep `trailer` (trailing spaces or an inline comment) so a checkout that
        # carries one still gets patched, as it did under the old unanchored regex.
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
# conversion/bailingmoe3.py reads config.json as before transformers 5.20, since bailing_hybrid to_dict() renames
# norm_topk_prob and rewrites head_dim 128 to 64 (ref 14916).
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
    """Insert _CHECKPOINT_HPARAMS_BLOCK before the entrypoint's `if __name__ == "__main__":`.
    Returns (new_content, status): 'applied' / 'already-applied' / 'pattern-missing' / 'not-package'."""
    # A monolith converter has no BailingMoeV3, and older ones name the class `Model` with
    # `load_hparams(dir_model)`: wrapping `ModelBase` there is a NameError on every conversion.
    if layout != "package": return content, "not-package"
    if _CHECKPOINT_HPARAMS_MARKER in content: return content, "already-applied"
    match = _MAIN_GUARD_PATTERN.search(content)
    if match is None: return content, "pattern-missing"
    block = _CHECKPOINT_HPARAMS_BLOCK.replace(b"\n", _dominant_newline(content))
    return content[:match.start()] + block + content[match.start():], "applied"
pass


_SOURCE_TOKENIZER_MARKER = b"# UNSLOTH_SOURCE_TOKENIZER_APPLIED"
# A model that was loaded from a GGUF and goes back to GGUF: the converter rebuilds the tokenizer from the saved folder,
# where some of it is lost or guessed (sentencepiece scores, the pre-tokenizer name, token types, the space prefix).
# Unsloth names the source file in UNSLOTH_GGUF_SOURCE_TOKENIZER; its fields win, tokens the user added or replaced stay.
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
    """Insert _SOURCE_TOKENIZER_BLOCK before the entrypoint's `if __name__ == "__main__":`. Same statuses as
    `_patch_checkpoint_hparams`."""
    if layout != "package": return content, "not-package"
    if _SOURCE_TOKENIZER_MARKER in content: return content, "already-applied"
    match = _MAIN_GUARD_PATTERN.search(content)
    if match is None: return content, "pattern-missing"
    block = _SOURCE_TOKENIZER_BLOCK.replace(b"\n", _dominant_newline(content))
    return content[:match.start()] + block + content[match.start():], "applied"
pass


def _patched_content_parses(content):
    """True iff the patched converter is still syntactically valid Python.

    Parse the bytes, not a decoded string, so a utf-8 BOM or a PEP 263 coding
    cookie is honoured the way CPython honours it on import."""
    try:
        ast.parse(content)
        return True
    except (SyntaxError, ValueError, RecursionError):
        # RecursionError: deeply nested expressions can exhaust the stack.
        return False
pass


def _choose_content_to_write(stages):
    """Pick the most patched converter content that is still valid Python.

    `stages` is [(label, content), ...] oldest first, starting with the
    untouched upstream script. Returns (label, content, dropped_labels).

      * Only blame our own patches: if the untouched script does not parse on
        this interpreter, dropping them fixes nothing, so keep them all.
      * Drop the fewest possible, by walking back one stage at a time."""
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
    """True iff conversion/qwen.py already searches both num_local_experts and
    num_experts (upstream master uses
    find_hparam(["num_local_experts", "num_experts"])), making the legacy
    patch a no-op with a misleading warning."""
    try:
        with open(conv_qwen_path, "rb") as f:
            content = f.read()
    except OSError:
        return False
    return (b"num_local_experts" in content) and (b"num_experts" in content)
pass


def _resolve_staged_convert_script(staged_tag = None):
    """Stage convert_hf_to_gguf.py, conversion/ and gguf-py/ from one llama.cpp
    revision and return (path, mtime_ns, size) for the staged entrypoint, or None.

    Same shape as the two resolvers above, so _get_llama_cpp_dir points at the stage
    and every later patch lands beside the trees the child actually imports. None
    means "could not stage" and the caller falls back to the single-file download.
    `staged_tag` names the fork release instead of the one matching the install."""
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
    """Add the owner write bit to `root` and everything under it, best effort.

    copytree copies the source's mode last, so a copy of a read-only tree is itself
    read-only and cannot even be renamed."""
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
    """Whether every directory the patcher writes into can be written to: the top
    level, `conversion/` and `gguf-py/gguf`, so a writable top level is not enough."""
    for relative in ("", "conversion", os.path.join("gguf-py", "gguf")):
        directory = os.path.join(root, relative) if relative else root
        if os.path.isdir(directory) and not os.access(directory, os.W_OK):
            return False
    return True


def _writable_stage(stage_dir, repo, tag):
    """`stage_dir`, or a writable copy of it, or None.

    The patched entrypoint must land in the resolved directory, because the child
    resolves `from conversion import ...` and its own gguf-py relative to the file
    it runs. A read-only or shared cache would therefore fail every export, so such
    a stage is copied once into the user's default cache root and used from there.

    POSIX in practice: os.access(W_OK) does not report a read-only DIRECTORY on
    Windows, so a read-only cache is taken as writable there and the copy below is
    never made. The export then fails when the patch is written rather than being
    mirrored. Detecting it properly needs an ACL check, which is why the tests for
    this path are skipped on Windows rather than asserting a state it cannot make."""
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
        # Contents alone are not enough: an existing mirror can lose writability to tightened permissions or a shared
        # cache root; as it is ours, restore the owner write bit recursively, as the patcher writes into subdirectories.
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
                # Publish with os.rename as staging does, so a process that got there first raises instead of nesting its tree inside.
                os.rename(copied, mirror)
            except OSError:
                pass
        elif not _converter_stage_is_usable(mirror, repo = repo, tag = tag):
            # An unusable mirror that is present must not block retries: move the dead tree aside and publish a
            # replacement, since a schema bump is expected to create that state.
            superseded = f"{mirror}.superseded_{binascii.hexlify(os.urandom(6)).decode()}"
            try:
                os.rename(mirror, superseded)
            except OSError:
                # Someone else is repairing it; fall through to the validation below.
                pass
            else:
                # Recheck the moved-aside tree: the usability test and rename are not one step, and another process may
                # have published a good, patched mirror meanwhile; deleting would unpatch it.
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
    """Warn, or under strict mode refuse, a conversion/ package too big to read.

    Mirrors warn_on_suspicious_converter's contract, but cannot go through it:
    this is a fact about the DIRECTORY and that function takes the bytes it
    scans. Silent when the scan is switched off entirely, as everything here is.

    Says "more than", not how many: counting them all is the unbounded walk the
    cap exists to avoid, so the walk stops one past the cap and the exact size of
    an oversized tree is deliberately never learned.
    """
    if scan_is_disabled():
        return
    message = (
        f"Unsloth: The converter package at {conversion_dir} {reason}, so some "
        f"of the modules the converter imports have not been checked."
    )
    logger.warning(message)
    # is_local_copy means what it does in warn_on_suspicious_converter: the user pinned the directory, so it is reported and never refused under strict mode.
    if scan_is_strict() and not is_local_copy:
        raise ConverterScanError(
            f"{message} Refusing to run it with UNSLOTH_CONVERTER_SCAN_STRICT=1. Pin a "
            f"converter you have reviewed with UNSLOTH_LLAMA_CPP_SCRIPTS_DIR, or unset "
            f"UNSLOTH_CONVERTER_SCAN_STRICT."
        )


def _directory_identity(path):
    """(device, inode) for a directory, or None when the filesystem has no usable one.

    Only ever used to notice a directory reached twice. None on anything that
    cannot answer, so an unidentifiable directory is walked rather than pruned:
    losing the loop guard is recoverable (the cap stops it), pruning a real
    subtree would drop modules from the scan.
    """
    try:
        info = os.stat(path)
    except OSError:
        return None
    # st_ino is 0 on filesystems that do not report inodes; every directory would then share one identity and the first would prune the rest.
    if not info.st_ino:
        return None
    return (info.st_dev, info.st_ino)


# Named because this result has grown three times, and twice a caller read a new field as though it were an old one.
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
    """`(names, complete)` for the .py files under `conversion_dir`, nested included.

    Relative POSIX paths, sorted, so the caller's cap is stable across platforms.
    `complete` is False when a limit stopped the walk early, which is the caller's
    signal that the package is too big to have been read, not that it is clean.
    `names` is None when the directory could not be walked at all, which the
    caller treats as nothing to scan rather than as a clean package.

    Recursive, because `os.listdir` saw immediate children only: a clean
    `conversion/__init__.py` doing `from .nested import x` fronted
    `conversion/nested/__init__.py`, which was neither scanned nor counted
    against the cap, and Python imported and ran it all the same. Subdirectories
    are walked whether or not they hold an `__init__.py`, since a namespace
    package imports just as well.

    followlinks, because the import machinery follows directory symlinks and
    os.walk does not. Without it a clean `conversion/__init__.py` importing
    `conversion.linked`, where `linked` is a symlink to a directory holding the
    payload, returned only the clean initializer: the whole package read as
    scanned and strict mode let the payload run. Following them means the walk
    can be sent round a loop, so a directory reached a second time is pruned.

    The limits are how the caller's cap becomes a bound on the WORK and not just
    on what gets read: the directory is attacker-supplied, so traversing all of it
    to discover it was too big hands over exactly the unbounded time and memory
    the cap denies. `file_limit` stops once that many modules are in hand;
    `entry_limit` stops on entries visited, because a tree can be enormous while
    holding almost no Python at all and only the second bound sees that.
    """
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
                        # Sorted before truncating, so which names survive is deterministic even though which directories were reached is not.
                        return PackageWalk(
                            sorted(found)[:file_limit], False, tuple(unreadable),
                        )
        except OSError:
            # Unreadable subdirectories are recorded and skipped, since aborting would hide a
            # malicious module nearby, even in strict mode; an unreadable conversion/ root fails.
            if root == conversion_dir:
                return PackageWalk(None, False, (".",))
            unreadable.append(
                os.path.relpath(root, conversion_dir).replace(os.sep, "/")
            )
            continue
    return PackageWalk(sorted(found), not unreadable, tuple(unreadable))


def _scan_conversion_package(llama_cpp_dir, is_local_copy = False, entrypoint = None):
    """Scan every package the converter imports, beside an unverified converter.

    Same warn-or-raise contract as the entrypoint: these files are imported and
    executed by it, so leaving them unscanned let a clean entrypoint front a
    payload in conversion/__init__.py, or in a nested module below it, or in
    gguf-py/gguf, which arrives in the same undigested tarball and which the
    entrypoint puts on sys.path itself. `entrypoint` is the converter's bytes,
    which need not lie in `llama_cpp_dir` when it was downloaded on its own.
    """
    # Scan runs once per process; the cache key rebuilds the scan plan on every export and dominates its cost; memoizing
    # the plan is the cheaper option if needed; re-measure against a real clone before widening the scan.
    if not llama_cpp_dir:
        return
    if scan_is_disabled():
        # With the scan disabled, return early: per-file checks would otherwise walk the whole tree and read every
        # module before returning, and opting out should cost nothing.
        return
    plan = _scanned_locations(llama_cpp_dir)
    if plan.truncated:
        _refuse_unscannable_conversion_package(
            llama_cpp_dir,
            f"holds more than the {MAX_SCAN_LOCATIONS} directories this scan "
            f"looks in, so the ones past that were not read",
            is_local_copy = is_local_copy,
        )
    # Lazy and cached: it parses every module, about a second.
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
    """Read every module in one imported package, or report why it could not be.

    `natives` is False outside the packages the converter imports by name. A
    prebuilt install copies the bundle's own .so/.dylib/.dll into the llama.cpp
    root and into directories beside it, so treating every native file there as
    an opaque Python module warned on an ordinary prebuilt install and, under
    strict mode, refused the export before the converter ran. Inside conversion/
    or gguf-py/gguf a native file has no business being there and is still
    reported. The cost of that line is stated plainly: a native file planted in
    the root under exactly the name of a module the converter imports is not
    reported, and refusing every prebuilt install is not a price worth paying for
    it.
    """
    # Shipped bytecode runs in place of the scanned source and CPython validation will not catch it, so it is removed
    # and rebuilt before the walk, with failures reported; pins are skipped.
    stuck_bytecode = [] if is_local_copy else _purge_regenerable_bytecode(
        package_dir,
        entry_limit = MAX_CONVERSION_PACKAGE_ENTRIES + 1,
        recursive = recursive,
        boundary = boundary,
    )
    # Limits are one past each cap: stopping exactly at the cap would report a package of that many entries as over the limit, which strict mode then refuses.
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
        # Unreadable directories must be reported, not silent: one beside a module the initializer imports would leave
        # the whole package unscanned and unreported, even in strict mode.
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
        # Stopped on the traversal entry budget, not the file cap: few modules but too many entries to walk, so the package is refused with its modules unread.
        _refuse_unscannable_conversion_package(
            package_dir,
            f"holds more than the {MAX_CONVERSION_PACKAGE_ENTRIES} directory "
            f"entries this scan walks",
            is_local_copy = is_local_copy,
        )
    if len(names) > MAX_CONVERSION_PACKAGE_FILES:
        # Truncating silently let a payload in z_payload.py go unscanned, unreported under strict mode; the cap stays so
        # an attacker cannot choose the scan work; overflow is a finding.
        _refuse_unscannable_conversion_package(
            package_dir,
            f"holds more than the {MAX_CONVERSION_PACKAGE_FILES} Python files "
            f"this scan reads",
            is_local_copy = is_local_copy,
        )
        names = names[:MAX_CONVERSION_PACKAGE_FILES]
    opaque = _unscannable_modules(package_dir, names, natives = natives) + stuck_bytecode
    if opaque:
        # Reporting is the whole answer available here: this scan reads source,
        # and these are the files it provably cannot. Passing over them quietly
        # is what let bytecode and native modules ride in under a clean package.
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
                # Reads one byte past MAX_MODULE_BYTES so a module too big to judge is told apart from one that exactly
                # fills the cap; a full read would defeat the ceiling.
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


# A pin Unsloth set itself, to route the patcher at an install it has just made.
# Not the same thing as a pin the user set to choose a converter they reviewed,
# and only the second is a reason to skip the scan.
# Reentrant: held across the conversion, and the MLX save path enters this pin inside a
# caller that already pinned around save_pretrained_gguf; a plain Lock hangs the export there.
_INTERNAL_SCRIPTS_DIR_LOCK = threading.RLock()
_internal_scripts_dir_pin = None


@contextlib.contextmanager
def internal_scripts_dir_pin(folder):
    """Point the patcher at `folder` without that counting as the user's choice.

    MLX export installs llama.cpp itself and then sets
    UNSLOTH_LLAMA_CPP_SCRIPTS_DIR so the patcher resolves against that install.
    Trust was read from the variable alone, so a converter Unsloth had just
    downloaded looked exactly like one the user had pinned and reviewed:
    UNSLOTH_CONVERTER_SCAN_STRICT only logged the entrypoint's findings instead
    of raising, and the imported packages were not scanned at all. The whole
    strict control was therefore off for save_pretrained_gguf.

    A pin already in the environment is left untouched, because that one IS the
    user's and carries their exemption.
    """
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
    """Whether a local converter was pinned deliberately by the user.

    The strict-mode exemption means "you chose this file", so it cannot cover
    every local path. UNSLOTH_LLAMA_CPP_SCRIPTS_DIR is an explicit pin and is the
    only thing that is, and then only when Unsloth did not set it itself: MLX
    export points it at the llama.cpp it has just installed, which is routing and
    not a judgement about the converter, so internal_scripts_dir_pin marks that
    case and it gets no exemption either. When no prebuilt is available install_llama_cpp falls
    back to a source build of unslothai/llama.cpp (a release's source archive, or
    an unpinned `git clone` of the fork's default branch), and
    _resolve_bundle_convert_script accepts that checkout on the strength of a
    conversion/ package alone. A converter fetched automatically like that is
    not a converter the user pinned, so it gets no exemption.

    UNSLOTH_PREBUILT_INFO.json is NOT accepted, though it used to be. The marker
    reads like proof that these bytes were verified and it is not: _stage_prebuilt
    _install checks a sha256 for the BINARY asset only, and even that only when
    the release published one, while _hydrate_converter_sources downloads the
    source tarball separately with no digest at all and the marker is written
    afterwards. So a replaced source tarball wore a "verified" marker, took the
    exemption, and skipped the conversion/ scan with it. The converter from a
    prebuilt bundle is now scanned like any other download, which is what it is.
    """
    if not script_path:
        return False
    script_path = os.path.abspath(os.path.expanduser(script_path))
    scripts_dir = os.environ.get("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR")
    if not scripts_dir:
        return False
    # expanduser to match _resolve_local_convert_script, which accepts the pin
    # after expanding it. Comparing an unexpanded "~/llama.cpp" against the
    # expanded script path made a deliberate pin fail this test and be refused
    # under strict mode as though it had been downloaded.
    scripts_dir = os.path.abspath(os.path.expanduser(scripts_dir))
    if _internal_scripts_dir_pin is not None and scripts_dir == _internal_scripts_dir_pin:
        # Unsloth's own routing, not a choice anyone made about these bytes.
        return False
    try:
        return os.path.commonpath([scripts_dir, script_path]) == scripts_dir
    except ValueError:
        return False


def _download_convert_hf_to_gguf(name = "unsloth_convert_hf_to_gguf", staged_tag = None):
    # staged_tag: use that release's converter, whatever is installed (_newer_converter_for).
    # Resolve env vars + sibling mtimes each call; both feed the @lru_cache key
    # so re-pulled checkouts re-run the patcher. Anchor conversion/ to the
    # converter being patched (matters when UNSLOTH_LLAMA_CPP_SCRIPTS_DIR points
    # at a different checkout), not always LLAMA_CPP_DEFAULT_DIR.
    local_script_info = _resolve_local_convert_script() if staged_tag is None else None
    if staged_tag is not None:
        local_script_info = _resolve_staged_convert_script(staged_tag)
        if local_script_info is None:
            raise _ConverterSourcesIncomplete(f"Unsloth: The converter of llama.cpp {staged_tag} could not be staged.")
    # An explicit revision pin outranks everything discovered on disk, since it is
    # what the unsupported-architecture message tells people to set.
    # UNSLOTH_LLAMA_CPP_SCRIPTS_DIR still outranks the pin, being more specific.
    _revision_pinned = bool(os.environ.get("UNSLOTH_LLAMA_CPP_CONVERTER_TAG", "").strip())
    if local_script_info is None and not _revision_pinned:
        local_script_info = _resolve_bundle_convert_script()
    if local_script_info is None and not _revision_pinned:
        # Answered before the network: a pre-split install already has a
        # self-contained converter matching its binaries, so staging would download a
        # tarball only to find no conversion/ in that revision and decline.
        local_script_info = _resolve_monolith_bundle_convert_script()
    if local_script_info is None:
        # Nothing co-versioned on disk. Stage all three trees from one revision
        # rather than pairing a lone entrypoint with whatever is around.
        local_script_info = _resolve_staged_convert_script()
    if local_script_info is None and not _revision_pinned:
        # Staging could not answer, so a self-contained converter with no sibling
        # gguf-py beats failing an export that works offline today.
        local_script_info = _resolve_monolith_bundle_convert_script(require_gguf_py = False)
    if local_script_info is None and _revision_pinned:
        # Fail closed: the pin suppressed both installed-converter rows, so falling
        # through would silently convert with the master entrypoint and the install's
        # older gguf-py, a revision the user did not ask for.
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
    # Outside the cache on purpose: cheap, idempotent, and a checkout pulled
    # or replaced after the first conversion still gets the Qwen3.5 aliases.
    _llama_cpp_dir = _get_llama_cpp_dir(local_script_info)
    _patch_tensor_mapping_for_qwen35(_llama_cpp_dir)
    # Before the cache is consulted and before the key is built, so the key
    # describes the tree the converter will actually run against.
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
    """The scan switches, read at call time so they are part of the cache key.

    The scan runs inside the cached patcher below, so without this a user who
    sees a warning, sets UNSLOTH_CONVERTER_SCAN_STRICT=1 and retries in the same
    session gets the cached converter back and no second scan, which reads as the
    strict mode having accepted the file.

    Whether the converter is a user pin travels in the key for the same reason
    and is computed beside this one: a first call under an explicit pin could
    accept a flagged converter as trusted and cache it, and MLX routing to that
    same folder afterwards matched every other component of the key, so the
    cached result came back without the trust test or the package scan running
    again. The distinction internal_scripts_dir_pin draws is only as good as the
    key that carries it.
    """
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
    # Download from llama.cpp's GitHub, or read a local copy when
    # UNSLOTH_LLAMA_CPP_SCRIPTS_DIR is set. _local_script_info is
    # (path, mtime_ns, size); mtime/size in the cache key invalidate stale
    # entries on in-place updates. Cache size is 1 because the patched script
    # is written to one shared on-disk path, so a second entry would read stale
    # bytes.

    # Ensure llama.cpp directory exists
    os.makedirs(LLAMA_CPP_DEFAULT_DIR, exist_ok=True)

    supported_types = set()
    text_archs = set()
    vision_archs = set()
    # Default to 'monolith' so a failed introspection still drives the legacy
    # patches; set by introspection and read by Patch 2 + Patch 3 below.
    _layout = "monolith"
    _llama_cpp_dir = _get_llama_cpp_dir(_local_script_info)

    _local_script = _local_script_info[0] if _local_script_info is not None else None

    try:
        # 1. Obtain the file (local override takes precedence over network)
        if _local_script is not None:
            logger.info(f"Unsloth: Using local convert_hf_to_gguf.py from {_local_script}")
            with open(_local_script, "rb") as f:
                original_content = f.read()
        elif not _converter_network_allowed():
            # The offline switches gate staging and must gate this too, or a process
            # that declared itself offline still puts requests on the wire.
            raise _ConverterSourcesIncomplete(
                f"Unsloth: No llama.cpp converter is available locally and this "
                f"process is offline (UNSLOTH_LLAMA_CPP_OFFLINE / UNSLOTH_OFFLINE). "
                f"Point UNSLOTH_LLAMA_CPP_SCRIPTS_DIR at a llama.cpp "
                f"checkout holding convert_hf_to_gguf.py, conversion/ and gguf-py/ "
                f"together, or unset the offline switch so the converter sources can "
                f"be staged."
            )
        else:
            # Retry with exponential backoff: the upstream host can
            # exceed the default read timeout on slower networks.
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

        # 1b. Scan the bytes we are about to patch, eval defaults out of, write
        # to disk and run. Deliberately before every one of those steps. Warns
        # by default (see converter_scan for why it does not block), and raises
        # ConverterScanError only under UNSLOTH_CONVERTER_SCAN_STRICT=1 on
        # downloaded bytes.
        # Passed in, not recomputed: it is a cache key component, so deciding it
        # again in here could disagree with the entry that was looked up.
        warn_on_suspicious_converter(
            original_content,
            _local_script if _local_script is not None else LLAMA_CPP_CONVERT_FILE,
            is_local_copy = _trusted_local,
            log = logger,
        )
        # The package entrypoint runs `from conversion import ...` on import, so
        # those files execute too. They are covered by a sha256 only when the
        # release published one for the SOURCE archive they came out of, which
        # is a second download from the one the bundle's own sha256 covers. An
        # earlier version of this comment said the bundle's digest covered them;
        # it does not, and until that archive was verified as well nothing did.
        # From an unpinned `git clone` there is still no digest to check, and a payload can sit in
        # conversion/__init__.py behind a clean entrypoint.
        # Always, pinned or not. The entrypoint itself is scanned either way and
        # only the refusal is waived for a pin; skipping the sibling packages
        # entirely meant a stale or tampered conversion/ beside a pinned
        # entrypoint executed without even the advisory warning.
        _scan_conversion_package(
            _llama_cpp_dir, is_local_copy = _trusted_local, entrypoint = original_content,
        )

        # 2. Detect layout BEFORE importing: the package entrypoint does
        # `from conversion import ...`, which a temp-file import resolves
        # against LLAMA_CPP_DEFAULT_DIR; with a different
        # UNSLOTH_LLAMA_CPP_SCRIPTS_DIR that would ModuleNotFoundError and
        # abort before the AST-based arch extraction path.
        _layout = _detect_converter_layout(original_content, _llama_cpp_dir)
        logger.info(f"Unsloth: convert_hf_to_gguf layout detected: {_layout}")
        if _layout == "incomplete":
            # The entrypoint imports conversion/ and it is not there. By this point
            # _resolve_staged_convert_script has already failed to supply a
            # co-versioned tree, so say so rather than proceed as a monolith.
            raise _ConverterSourcesIncomplete(
                f"Unsloth: The llama.cpp converter at '{_llama_cpp_dir}' imports the "
                f"conversion/ package, but that package is not in that directory. "
                f"The entrypoint and its libraries have to come from the same llama.cpp "
                f"revision. {_incomplete_sources_remedy(_llama_cpp_dir)}"
            )
        logger.info("Unsloth: Identifying llama.cpp gguf supported architectures...")

        if _layout == "package":
            # Package layout: archs come from AST-parsing the static
            # TEXT_MODEL_MAP / MMPROJ_MODEL_MAP in conversion/__init__.py.
            # No module import required, so we skip the temp-write entirely.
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
            # Monolith layout: read the registrations out of the entrypoint. It is
            # downloaded from llama.cpp master at runtime, so parse, never import.
            text_archs, vision_archs = _extract_archs_from_monolith_source(original_content)
            supported_types.update(text_archs)
            supported_types.update(vision_archs)
            if not text_archs:
                logger.info("Unsloth: No TEXT model architectures found registered in the original script.")
            if not vision_archs:
                logger.info("Unsloth: No VISION model architectures found registered in the original script.")
        # --- End Architecture Extraction ---

        # Convert final set to frozenset for immutability (good practice for cache keys/return values)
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
        # A deliberate refusal under UNSLOTH_CONVERTER_SCAN_STRICT=1. Propagate it
        # with its own message instead of relabelling it an introspection failure.
        raise
    except Exception as e:
         logger.error(f"Unsloth: Error during loading or introspecting the original script: {e}", exc_info=True)
         raise RuntimeError(f"Failed during loading/introspection of original script: {e}") from e


    # --- Proceed with patching and saving ---
    try:
        patched_content = original_content # Start patching from original
        # Snapshot after every patch so a patch that breaks the file can be dropped
        # on its own instead of discarding the others (see _choose_content_to_write).
        _patch_stages = [("unpatched upstream script", original_content)]

        # 3. Apply Patches (gguf attributes, metadata branding - same logic as before)
        logger.info("Unsloth: Applying patches...")
        # Patch 1: gguf Attribute Handling
        try:
            # Scan with any previous guards stripped out: they spell `gguf.X` themselves,
            # so a scan over the patched file re-finds every name it already covers. The
            # old fix was to bail out on the first guard line, which left a newly
            # referenced enum unguarded on a converter that had been patched once.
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
                # Everything is already covered, so the file converges instead of
                # growing one copy of the block per patch.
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



        # Patch 2: Metadata Branding.
        # Monolith: target lives in the entrypoint; patch the in-memory bytes.
        # Package: target moved to conversion/base.py; patch that file in place
        # (idempotent via _UNSLOTH_BRANDING_MARKER) since the entrypoint just
        # imports ModelBase from it at runtime.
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
                # This patch has no marker of its own, so without this check the regex
                # matches `Metadata.load(...)` again and appends another copy of the
                # branding on every conversion. Upstream never ships this line, so a
                # pristine checkout is unaffected.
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


        # Patch 3: Qwen2MoE / Qwen3MoE num_experts fix.
        # Package layout uses find_hparam(["num_local_experts", "num_experts"])
        # already, so the legacy patch is obsolete and its warning misleading.
        # Skip it (info-log) on new layout; run unchanged on monolith.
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

        # Patch 4: architectures whose converter reads the checkpoint's own config.json keys.
        try:
            patched_content, _hparams_status = _patch_checkpoint_hparams(patched_content, _layout)
            if _hparams_status == "pattern-missing":
                logger.warning("Unsloth: checkpoint hparams patch target `if __name__ == '__main__':` not found.")
        except Exception as e:
            logger.error(f"Unsloth: Error applying checkpoint hparams patch: {e}", exc_info=True)
            raise
        _patch_stages.append(("checkpoint hparams", patched_content))

        # Patch 5: the tokenizer fields of the GGUF a finetuned model was loaded from.
        patched_content, _source_tokenizer_status = _patch_source_tokenizer(patched_content, _layout)
        if _source_tokenizer_status == "pattern-missing":
            logger.warning("Unsloth: source tokenizer patch target `if __name__ == '__main__':` not found.")
        _patch_stages.append(("source tokenizer", patched_content))


        # 4. Write Patched File
        # Package entrypoints stay beside conversion/ so the child resolves
        # `from conversion import ...`. A staged MONOLITH needs the same for its
        # `sys.path.insert(1, __file__.parent / 'gguf-py')`, which would otherwise
        # resolve against the INSTALL's gguf-py. So anchor anything from our cache
        # on its stage, whatever the layout.
        patched_dir = _llama_cpp_dir if (
            _layout == "package" or _is_converter_stage_dir(_llama_cpp_dir)
        ) else LLAMA_CPP_DEFAULT_DIR
        os.makedirs(patched_dir, exist_ok=True)
        patched_filename = os.path.join(patched_dir, f"{name}.py")

        # Never write a converter we just broke: fall back to the last content that
        # still parses, rather than failing later far from the cause.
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
        # Atomic: this path is shared across processes, so a plain write lets a
        # concurrent reader launch a half-written converter.
        _atomic_write_bytes(patched_filename, patched_content)

        # 5. Parse Flags from Patched Content (same logic as before)
        logger.info("Unsloth: Parsing arguments from patched script...")
        flags = re.findall(rb"parser\.add_argument\([\s]*[\"\']([^\"\']{1,})[\'\"]", patched_content)
        if not flags: raise RuntimeError(f"Unsloth: Failed parsing {patched_filename} - no arguments found.")
        # The same compiled regex converter_scan vets these tokens with, so the
        # two cannot drift apart. The scan reads the pre-patch bytes; the patches
        # above only insert Unsloth-authored lines and never an add_argument call,
        # so both see the same set of defaults.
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
        # Return path to PATCHED file and combined architectures set
        return patched_filename, text_archs, vision_archs

    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Unsloth: Network error downloading `{LLAMA_CPP_CONVERT_FILE}`: {e}") from e
    except ImportError as e:
         raise RuntimeError(f"Unsloth: Import error during module loading: {e}") from e
    except Exception as e:
        logger.error(f"Unsloth: Unexpected error after introspection: {e}", exc_info=True)
        raise RuntimeError(f"Unsloth: Failed during patching/parsing of script content: {e}") from e
pass


# Keeps cache_clear/cache_info/cache_parameters for external callers; __wrapped__ is not forwarded:
# the inner takes a private (name, _local_script_info) pair, the wrapper is single-arg.
_download_convert_hf_to_gguf.cache_clear = _download_convert_hf_to_gguf_cached.cache_clear
_download_convert_hf_to_gguf.cache_info = _download_convert_hf_to_gguf_cached.cache_info
_download_convert_hf_to_gguf.cache_parameters = _download_convert_hf_to_gguf_cached.cache_parameters


# Qwen3.5 HF tensor names from empty_model.py's GDN export, keyed by the tensor_mapping.py block each belongs to on
# llama.cpp master; dt_bias needs no entry (the converter renames it to dt_proj.bias before mapping).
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
    """Insert missing Qwen3.5 linear_attn aliases into a stale
    gguf-py/gguf/tensor_mapping.py. The converter script is fetched from
    llama.cpp master, but gguf-py comes from the local checkout, so a
    checkout predating Qwen3.5 cannot map the split GDN projections.
    Idempotent per entry; blocks absent from old checkouts are skipped."""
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


def _split_str_to_n_bytes(split_str: str) -> int:
    # All Unsloth Zoo code licensed under LGPLv3
    # Converts 50G to bytes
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
    # Filter warnings / errors with dates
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
            # Get name of file as well
            name = re.findall(r"INFO:gguf\.gguf_writer:([^\:]{1,})\:", line)
            if len(name) == 1:
                name = name[0]
                # Save final size of model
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
            # Skip warnings / errors
            continue

        elif line.startswith("INFO:hf-to-gguf:blk"):
            # Skip showcasing conversions - unnecessary
            continue

        elif line.startswith("INFO:gguf.vocab:Setting chat_template"):
            # Do not print super long chat templates - allow 5 lines
            chat_template_line = 1

        if chat_template_line != 0: chat_template_line += 1

        if chat_template_line >= 10:
            # Restart if possible
            if line.startswith("INFO:hf-to-gguf:"):
                chat_template_line = 0
            else:
                if not stop_chat_template:
                    print("..... Chat template truncated .....\n")
                stop_chat_template = True
                continue
            pass
        pass

        # Fix up start of strings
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

    # Check final size approximately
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
    # Gets quantization and multiplier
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


# Converter deps, only installed in install_llama_cpp() (skipped when llama.cpp
# already exists), so a stale `gguf` can fail with exit 1.
_CONVERTER_PYTHON_DEPS = ("gguf", "protobuf", "sentencepiece", "mistral_common")

# Markers meaning the converter env (not the model) is broken; only these
# trigger auto-repair, genuine model errors surface as-is.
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
    # Force-reinstall converter deps into their interpreter to self-heal.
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
    # torch < 2.6 runs code from a crafted pickle even with weights_only=True. Both the MTP inspection
    # below and llama.cpp's converter (same interpreter) torch.load a `.bin`-only checkpoint, so refuse it here, once.
    # Safetensors folders (every Unsloth save) and torch >= 2.6 are unaffected.
    input_folder = Path(input_folder)
    if any(input_folder.glob("model*.safetensors")) or not any(input_folder.glob("pytorch_model*.bin")):
        return
    from importlib.metadata import version as _installed_version
    from packaging.version import Version
    try:
        version = str(torch.__version__) if torch is not None else _installed_version("torch")
    except Exception:
        return
    if Version(version).release < (2, 6):
        raise ValueError(
            f"Unsloth: {input_folder} holds only pytorch_model*.bin pickles, and torch {version} cannot load one "
            "safely. Upgrade torch to 2.6 or newer, or save the model as safetensors."
        )


def _has_mtp_weight_tensors(input_folder, num_layers):
    """Return whether the checkpoint's tensor names include an MTP layer."""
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


def _converter_supports_no_mtp(converter_location):
    """Return whether the selected converter declares the `--no-mtp` option."""
    try:
        source = Path(converter_location).read_bytes()
    # Missing, unreadable, None or NUL-bearing paths all mean 'cannot prove support' (return False); omitting --no-mtp just restores the old behaviour.
    except (OSError, TypeError, ValueError):
        return False
    return re.search(
        rb"parser\.add_argument\([^)]*[\"']--no-mtp[\"']",
        source,
        flags = re.DOTALL,
    ) is not None


def _find_bitsandbytes_quantization(config, _path = "config.json"):
    """Where a bitsandbytes `quantization_config` sits, or None.

    Recursive: VLMs keep theirs under a sub-config like `text_config`.
    """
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
    """Was the converter OOM-killed (SIGKILL), rather than failing on its own?"""
    if getattr(exc, "returncode", None) in (-9, 137):
        return True
    return "sigkill" in f"{exc}".lower()


# Matches one line only, so a failure that merely names the counter must not match; non-newline whitespace, not plain
# whitespace, keeps it off the stderr/stdout join.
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
    """The same command without `--no-mtp`, or None when it has none to drop."""
    if "--no-mtp" not in command: return None
    return [token for token in command if token != "--no-mtp"]


def _add_no_mtp(command):
    """The same command with `--no-mtp`, or None when it already has it."""
    if "--no-mtp" in command: return None
    # The positional model directory must stay last.
    return command[:-1] + ["--no-mtp", command[-1]]


def _checkpoint_has_mtp_tensors(input_folder, num_layers):
    """Does the checkpoint carry an MTP head, whatever it declares?

    Unlike `_keep_mtp` this ignores the declaration, since the checkpoints that
    reach the assertion declare nothing. Only consulted after a failure, so an
    unreadable index answers "no evidence" and lets the retry proceed.
    """
    if not isinstance(num_layers, int) or isinstance(num_layers, bool) or num_layers <= 0:
        return False
    try:
        return _has_mtp_weight_tensors(input_folder, num_layers)
    except Exception:
        return False


def _retry_with_temp_file(command):
    """The same command spooling tensors to disk instead of holding them in RAM.

    llama.cpp refuses `--use-temp-file` alongside splitting ("Cannot use temp
    file when splitting"), so the split options are dropped. None when the
    command already has the flag, so the retry cannot loop.
    """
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
    """`output_file` plus any shards llama.cpp names after it."""
    basename_without_gguf = os.path.splitext(output_file)[0]
    shard_pattern = re.compile(
        re.escape(os.path.basename(basename_without_gguf)) + r'-(\d{5})-of-(\d{5})\.gguf'
    )
    parent_dir = os.path.dirname(output_file) or '.'
    paths = [output_file]
    try:
        # Uses fullmatch, not search: matched files get os.remove'd, and an unanchored match would take a neighbour like old-model.BF16-00001-of-00002.
        paths += sorted(os.path.join(parent_dir, f) for f in os.listdir(parent_dir)
                        if shard_pattern.fullmatch(f))
    except OSError:
        pass
    return paths


def _remove_gguf_outputs(output_file):
    """Delete what a failed or abandoned conversion left at `output_file`.

    The writer opens every shard with "wb" before any tensor byte and cleans up
    nothing on failure, and callers upload every save_directory/*.gguf, so a
    truncated leftover gets published as a valid artifact.
    """
    for path in _gguf_output_paths(output_file):
        try:
            os.remove(path)
        except OSError:
            pass


# GGUF converter / gguf-py version skew (unsloth#3581). Every converter entrypoint
# self-locates with `sys.path.insert(1, __file__/../gguf-py)`, which outranks
# PYTHONPATH and site-packages, so the child's gguf is decided by the tree beside
# the entrypoint. Version numbers cannot settle which tree is right (the fork's
# gguf-py calls itself 0.19.0 while carrying architectures PyPI 0.19.0 lacks), so
# probe for the symbols the entrypoint needs instead.

# Cap so an unexpected directory cannot turn the preflight into a filesystem walk.
_GGUF_REQUIREMENT_SCAN_LIMIT = 200

# Anchored on a `gguf`-rooted name: a bare "type object 'X' has no attribute 'Y'"
# is also the shape of a model-side AttributeError.
_GGUF_SKEW_SIGNATURES = (
    re.compile(r"cannot import name ['\"]([^'\"]+)['\"] from ['\"](gguf[\w\.]*)['\"]"),
    re.compile(r"module ['\"](gguf[\w\.]*)['\"] has no attribute ['\"]([^'\"]+)['\"]"),
    re.compile(r"No module named ['\"](gguf[\w\.]*)['\"]"),
)

# `gguf.MODEL_ARCH.GEMMA4` raises an error naming the class but not the package,
# so the class is matched against the collected requirement chains instead.
_GGUF_ATTRIBUTE_ERROR = re.compile(
    r"(?:type object|object) ['\"]([\w]+)['\"] has no attribute ['\"]([^'\"]+)['\"]"
)


def _looks_like_gguf_skew(text, requirements = ()):
    """Whether the converter's output is the gguf version-skew failure.

    `requirements` are the collected `gguf` chains; without them the bare
    attribute-error shape is never attributed to gguf.
    """
    if not text:
        return False
    if "gguf" not in text:
        return False
    if any(pattern.search(text) for pattern in _GGUF_SKEW_SIGNATURES):
        return True
    owners = set()
    for requirement in requirements or ():
        # "gguf.MODEL_ARCH.GEMMA4" -> the intermediate names gguf owns.
        parts = str(requirement).split(".")
        owners.update(parts[1:-1])
    if not owners:
        return False
    return any(
        match.group(1) in owners for match in _GGUF_ATTRIBUTE_ERROR.finditer(text)
    )


def _importable_gguf_py(directory):
    """`<directory>/gguf-py` when it really holds an importable `gguf` package.

    Requires the package __init__, since a gguf-py dir can exist but be empty.
    """
    if not directory:
        return None
    candidate = os.path.join(directory, "gguf-py")
    if os.path.isfile(os.path.join(candidate, "gguf", "__init__.py")):
        return candidate
    return None


def _gguf_requirements_from_source(source_bytes):
    """Requirements a single module places on `gguf`, as dotted expressions.

    Returns `(certain, advisory)`. Certain = evaluated at import time (module or
    class-body scope), so its absence is a guaranteed failure. Advisory = may
    never run (function body, `try` body). Never raises.
    """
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

    # Annotations evaluate at import only before PEP 649 (3.14) and without PEP 563 `from __future__ import
    # annotations`; test this interpreter's version since the child runs as [sys.executable, converter_location].
    annotations_eager = sys.version_info < (3, 14) and not any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in getattr(tree, "body", [])
    )

    def _eagerly_evaluated_signature(function, annotations_eager):
        """The expressions in a function's signature that run when the module is imported."""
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
        """Run the walk over one expression, as if it stood on its own at this level."""
        visit(ast.Module(body = [ast.Expr(value = expression)], type_ignores = []), eager)

    def visit_body(function, eager):
        """The statements of a function, without its signature."""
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
                # A try body may probe for a symbol on purpose, so it is advisory; finally runs on every path and stays eager.
                for part in (child.body, child.handlers, child.orelse):
                    for statement in part:
                        visit(ast.Module(body = [statement], type_ignores = []), False)
                for statement in child.finalbody:
                    visit(ast.Module(body = [statement], type_ignores = []), eager)
            elif isinstance(child, ast.If) and _is_type_checking_test(child.test):
                # For a TYPE_CHECKING test the body is False at run time, so it never executes; the else branch is the one that runs and keeps eager.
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
    """True for an `if` whose body cannot run at import time.

    Any spelling of `TYPE_CHECKING`, or a literal `if False:`. Anything it cannot
    prove false keeps its eager reading.
    """
    if isinstance(test, ast.Constant):
        return test.value is False
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _extract_dict_values_from_conversion_init(conv_init_path, dict_name):
    """`{architecture: module}` out of conversion/__init__.py's TEXT_MODEL_MAP /
    MMPROJ_MODEL_MAP."""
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
    """The conversion/ modules this conversion will really import.

    Only these place a CERTAIN requirement on `gguf`: __init__.py and base.py are
    eager, plus the one module the architecture maps to. Everything else is
    imported by `load_all_models` under a try/except that only warns.

    `is_vlm` selects which halves run; None means both.
    """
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
    """The maps a call with this `is_vlm` dispatches through. Every export runs the
    text half; only a VLM export adds the projector. None means both."""
    if is_vlm is False:
        return ("TEXT_MODEL_MAP",)
    return ("TEXT_MODEL_MAP", "MMPROJ_MODEL_MAP")


def _converter_architecture_maps(script_path, architecture, is_vlm = None):
    """Which of a converter's maps name *architecture*, as a set of dict names.

    The pair is not interchangeable: a fallback mapping the architecture in only
    one of them fails the other half outright. Empty for a monolith entrypoint or
    an unreadable __init__.py, which are failures to look rather than answers.
    """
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
    """Whether this converter's OWN maps name *architecture*.

    Asked of a fallback before it is chosen: a converter predating the architecture
    maps it to nothing, so the requirement scan sees only the eager modules and
    ranks it a perfect match for a model it cannot convert.

    ``required_maps`` is which maps have to name it, read off the REQUESTED
    converter. Absent, presence in either map stands.

    True on anything that is not positive evidence of absence (monolith entrypoint,
    unreadable __init__.py, no architecture).
    """
    if not architecture:
        return True
    # A conversion package sitting beside a monolith entrypoint is not that
    # entrypoint's dispatch table.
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
    """Everything the entrypoint and the modules it will import need from `gguf`.

    Returns `(certain, advisory)` as sorted tuples, so the result is hashable for
    the probe cache. Modules not imported for `architecture` are advisory only.
    """
    certain, advisory = set(), set()
    sources = [script_path]
    advisory_sources = []
    try:
        with open(script_path, "rb") as f:
            entry_source = f.read()
    except OSError:
        entry_source = b""
    # Only an entrypoint with a 'from conversion import' pulls in conversion/; a monolith entrypoint places no requirement on a package beside it.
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
    # Another architecture's module, imported only by load_all_models, which swallows errors.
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


# Resolves a dotted expression rooted at `gguf` inside the child interpreter by importing the longest importable module prefix, then getattr-ing the remainder.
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
    """Ask the child interpreter which `gguf` it resolves and what it cannot
    satisfy. Returns a dict with `missing`, `location`, `version`, `error`, or
    None when the probe itself could not run."""
    # `python -c` puts the WORKING DIRECTORY at the child's sys.path[0], which the
    # real converter run never has (a script gets its own directory there), so a
    # `gguf` package dropped in the CWD would outrank the converter's own tree and
    # be the one this report names. PYTHONSAFEPATH drops that entry; it is ignored
    # before 3.11, where _trusted_gguf_tree is what holds.
    env = dict(env) if env is not None else dict(os.environ)
    # Read BEFORE we set our own: this is the converter child's environment, so a
    # caller who already runs in safe-path mode gets a converter that does too, and
    # the probe has to place the sibling tree where THAT run will place it.
    converter_safe = "1" if env.get("PYTHONSAFEPATH") else "0"
    env["PYTHONSAFEPATH"] = "1"
    try:
        completed = subprocess.run(
            [python_exe, "-c", _GGUF_PROBE_SOURCE,
             str(converter_location or ""), converter_safe],
            # On stdin for the Windows argv ceiling; see _GGUF_PROBE_SOURCE.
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
        # The sentinel is required: any other JSON the child prints would read as a
        # report with nothing missing, i.e. a perfect score for an unprobed candidate.
        if isinstance(parsed, dict) and parsed.get("unsloth_gguf_probe") == 1:
            return parsed
    logger.debug(
        "Unsloth: gguf preflight probe returned no report (exit %s).", completed.returncode
    )
    return None


def asset_link_stays_in_the_model(file, source):
    """Refuse sidecar symlinks pointing outside the model, since a writable dir could aim generation_config.json at a
    credential file; for snapshots/<sha> sources the root is the cache repo dir, so blobs/ links pass."""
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
    """True when a model / tokenizer class comes from transformers_modules: the load ran (and so approved) auto_map
    code, or the model carries the loader's `_unsloth_trust_remote_code` stamp."""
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
    """convert_hf_to_gguf.py loads several architectures' tokenizers with trust_remote_code=True. Transformers
    imports auto_map code only from HF_MODULES_CACHE, which the converter child inherits, so unless the load
    approved remote code that is pointed at a path no directory can be created at, as the GPU export does."""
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
    """The environment a converter child should run with.

    A copy of the parent environment. Given `gguf_py_dir`, it is prepended to
    PYTHONPATH and NO_LOCAL_GGUF is set so the entrypoint stops inserting its own
    sibling tree ahead of our choice. Idempotent.
    """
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
    """Short human phrase for what a probe report found wrong. Names `blocking`,
    the subset that certainly runs, rather than the full advisory list."""
    if not report:
        return "reason unknown"
    if report.get("error"):
        return f"gguf is not importable: {report['error']}"
    missing = list(blocking or ())
    if missing:
        return "missing " + ", ".join(missing[:3])
    return "reason unknown"


def _gguf_blocking_missing(report, certain):
    """The unsatisfied names that certainly run, i.e. the ones that break it."""
    return sorted(set(report.get("missing") or ()) & set(certain or ()))


def _installed_gguf_tree(python_exe):
    """The directory holding the installed `gguf` package, as the child sees it with
    the converter's own sibling tree suppressed, or None.

    An upgraded `gguf` wheel only wins if pinned like any other tree, since the
    entrypoint's `sys.path.insert(1, ...)` outranks it. Asked of the child, because
    the parent may resolve a different one and importing it would be a side effect.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    env = dict(os.environ)
    env["NO_LOCAL_GGUF"] = "1"
    # This probe asks what is INSTALLED; it is not emulating a converter, so it has
    # no reason to honour a relative PYTHONPATH entry. Those mean the working
    # directory, and a `gguf` planted there would execute in a child holding the
    # parent's credentials -- refusing its tree afterwards does not unrun it.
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
    # A tree from here is pinned for the converter child AND swapped into this
    # process for the read-back, so it answers to the same provenance rule.
    return _trusted_gguf_tree(tree)
pass


def _gguf_candidate_converters(converter_location):
    """(converter, gguf_py_dir, label) candidates, best first.

    0. The converter as asked for, environment untouched (pre-existing behaviour).
    1. The same converter with an explicit gguf-py pinned.
    2. A sibling entrypoint co-versioned with its own gguf-py. May be much older,
       so switching to it is announced rather than silent.
    """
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
    """The sys.path entry that makes the `gguf` at `location` importable, or None.

    `location` is the child's `gguf.__file__`, so `<tree>/gguf/__init__.py`. Anything
    not laid out as a package directory named `gguf` is rejected rather than guessed.
    """
    if not isinstance(location, str) or not location:
        return None
    package = os.path.dirname(os.path.abspath(location))
    if os.path.basename(package) != "gguf":
        return None
    if not os.path.isfile(os.path.join(package, "__init__.py")):
        return None
    return os.path.dirname(package)


def _gguf_readback_tree(report):
    """The tree to read a fresh GGUF back with: the one the converter child used.

    Candidate zero pins nothing, so without this the read-back would run against
    whatever the PARENT has, and a mismatch degrades the whole verification gate
    into one warning. The probe report already names the package the child
    resolved, so the tree is derivable without touching the child again.

    No version comparison: fork and release can report the same number with
    different contents, so all that is known is which package wrote the bytes.
    """
    return _gguf_tree_of_location((report or {}).get("location"))


def _importing_gguf_tree():
    """The resolved directory this process would import `gguf` from right now, or
    None when it would not import one. Locating a spec does not run the package."""
    try:
        spec = importlib.util.find_spec("gguf")
    except Exception:
        # A broken parent package or a finder that raises is not an answer.
        return None
    if spec is None:
        return None
    if spec.origin:
        return os.path.realpath(os.path.dirname(os.path.dirname(spec.origin)))
    # Namespace package: no __init__.py, so it has search locations instead.
    for location in (spec.submodule_search_locations or ()):
        return os.path.realpath(os.path.dirname(location))
    return None


def _trusted_gguf_tree(tree, converter_location = None):
    """`tree` when it sits inside a directory Unsloth itself chose, else None.

    The tree the read-back pins comes from a path string a CHILD reported, and the
    parent puts it at its own sys.path[0] and imports it. Shape says nothing about
    who owns the directory, so a well-formed `gguf` package anywhere a lower-trust
    principal can write would execute in the process holding the user's token.
    Refusing costs nothing: it degrades to the unpinned read-back that ran before
    the writer's tree was derived at all.
    """
    if not tree:
        return None
    # Resolve the path once and both check and return that result: the link belongs to the principal being screened, and
    # a second resolution could return an unapproved tree.
    resolved = os.path.realpath(tree)
    roots = [LLAMA_CPP_DEFAULT_DIR, os.environ.get("UNSLOTH_LLAMA_CPP_SCRIPTS_DIR")]
    if converter_location:
        # Both the link's directory and the target's directory are roots, since either may hold the tree used; no wider, as this is the converter script run.
        roots.append(os.path.dirname(os.path.abspath(converter_location)))
        roots.append(os.path.dirname(os.path.realpath(converter_location)))
    # Compared lexically against a separately resolved ROOT, not via _stays_within (which would realpath again);
    # resolving once only holds if nothing resolves again, since a path component can be swapped.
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
    # Also accepts the tree this process imports if it wins resolution (a shadowed package promoted to index 0 would
    # run) and an absolute sys.path entry names it (not '' or '.', which resolve to the excluded cwd); exact match,
    # since a project root on sys.path does not vouch for its subtree.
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
    """Pick the (converter, gguf-py) pair whose `gguf` can satisfy the converter.

    Returns `(converter_location, gguf_py_dir, report)`.

    `gguf_py_dir` is the gguf-py to pin, or None to leave the child's resolution
    untouched. A directory rather than a finished environment, so that the launch
    sites still build the env from the live os.environ.

    `report` is the probe result for the chosen pair, kept for failure diagnosis.

    Candidate 0 (the requested pair, environment untouched) wins unless something
    it CERTAINLY needs is missing, so a false positive in the scan cannot turn a
    working export into a refusal. Only then are the rest ranked: fewest certain
    misses, then fewest advisory misses. The advisory tie-break picks the genuinely
    co-versioned tree, since a name in a `conversion/base.py` function body is
    advisory by construction yet runs on every conversion.
    """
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
            # Checked before the probe, which costs a subprocess. A converter that does
            # not map this architecture cannot convert the model however well its gguf
            # matches, and its empty requirement scan is what makes it rank first.
            if not _converter_maps_architecture(candidate, architecture, requested_maps):
                continue
            certain, advisory = _converter_gguf_requirements(candidate, architecture, is_vlm)
        env = _converter_child_env(gguf_py)
        report = _probe_child_gguf(
            python_exe, env, tuple(certain) + tuple(advisory), candidate,
        )
        if report is None:
            # Probe unavailable: keep today's behaviour.
            return converter_location, None, None
        blocking = _gguf_blocking_missing(report, certain)
        if index == 0:
            baseline_report = report
            baseline_blocking = blocking
            if not (report.get("error") or blocking):
                # Never move off the requested pair on a maybe.
                return converter_location, gguf_py, report
            # Only now, and only once, since probing costs a subprocess.
            installed_tree = _installed_gguf_tree(python_exe)
            known = {
                os.path.abspath(tree) for _candidate, tree, _label in candidates if tree
            }
            if installed_tree and os.path.abspath(installed_tree) not in known:
                # Ahead of the older trees: the newest gguf most likely matches the
                # requested converter, which is the newest thing here.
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
    """One actionable paragraph naming the gguf the child resolved, what it could
    not satisfy, and the remedy. Never raises."""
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
    """Read one converter run's outputs back. True to keep them, False to drop them.

    A REQUIRED run raises. An OPTIONAL run (the projector) does not: it degrades to
    the existing text-only downgrade, and the bad file is removed so nothing
    uploads it."""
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
    # Converts to GGUF using convert_hf_to_gguf.py. Quantization handled by quantize_gguf.

    max_shard_size = check_max_shard_size(max_shard_size)
    if quantization_type not in ["None", "f32", "f16", "bf16", "q8_0"]:
        quantization_type, _ = check_quantization_type(quantization_type)

    if not os.path.exists(input_folder):
        raise RuntimeError(f"Unsloth: `{input_folder}` does not exist?")

    config_path = os.path.join(input_folder, "config.json")
    if not os.path.exists(config_path):
        raise RuntimeError(f"Unsloth: `config.json` does not exist inside `{input_folder}`.")

    # Load config.json
    with open(config_path, "r", encoding = "utf-8") as f:
        config_file = json.load(f)

    _bnb_where = _find_bitsandbytes_quantization(config_file)
    if _bnb_where is not None:
        # llama.cpp has no bitsandbytes dequantizer and only refuses after
        # reading the whole model, so fail here instead of after a multi-GB
        # download. Both flags are named: 8bit checkpoints hit this too.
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

    # Decided BEFORE resolving the converter, so the resolution is scoped to the
    # halves this call really converts.
    if is_vlm and supported_vision_archs is not None:
        if "architectures" in config_file:
            arch = config_file["architectures"][0]
        else:
            arch = None  # MLX-style config; skip mmproj arch check
        if arch is not None and arch not in supported_vision_archs:
                is_vlm = False
                print(f"Unsloth: {arch} is not supported for MMPROJ conversion. Converting as text-only model.")

    # Resolve, once, which converter and which `gguf` the child will run with; a
    # consistent install is left untouched. See _resolve_converter_and_gguf.
    converter_location, _gguf_py_pin, _gguf_report = _resolve_converter_and_gguf(
        converter_location, sys.executable, _architecture, is_vlm,
    )

    # The converter sizes block_count from the config, so keep `mtp_num_hidden_layers`
    # only when the weights still carry the MTP layer (else it crashes on the extra
    # tensor), and strip it when they don't (else it errors on the missing one).
    # `unsloth_fixed_mtp` is an internal marker, always dropped. Only Qwen3.5/3.6 set
    # these keys, so other arches are untouched.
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
    # Keep the declaration when `--no-mtp` carries the intent: deleting it made
    # a retry or second export read none, omit the flag, and hit the assertion.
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

    # Check if arch is supported
    supported_types = (supported_vision_archs or set()) | (supported_text_archs or set())
    if supported_types and "architectures" in config_file:
        arch = config_file["architectures"][0]
        if arch not in supported_types:
            raise NotImplementedError(
                _unsupported_arch_message(arch, converter_location)
            )
    pass

    all_output_files = []
    # Which files came from which run, and whether that run was required: the
    # read-back treats an optional run's failure as a text-only downgrade.
    verify_groups = []
    runs_to_do = []

    if is_vlm:
        # VLM: dual conversion (text + mmproj)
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

        # Text model conversion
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

        # Vision projector conversion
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
        # Non-VLM: single conversion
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
        runs_to_do.append((args, final_output, "model", True))

    # A bare --outfile lands in the process CWD. On Windows that CWD is often not writable
    # (app launched from a protected dir), so the final write failed with PermissionError
    # [Errno 13] even though conversion succeeded. Only then redirect the bare name into
    # input_folder; a writable CWD (Linux/Mac/Colab) is left unchanged.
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

    # Execute conversions
    for args, output_file, description, required in runs_to_do:
        # Redirect only a bare filename under an unwritable CWD. Absolute paths and
        # relative paths with a directory are the caller's choice; input_folder is probed
        # too since it may be a read-only model source.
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

        # Run the converter; self-heal and retry once if the env (not the model)
        # is broken. No cost on the happy path.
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
                    result = subprocess.run(command, shell=False, check=True,
                                          encoding="utf-8", errors="replace",
                                          env=_converter_child_env(_gguf_py_pin),
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    print(result.stdout)
                else:
                    # Capture so a failure surfaces the real traceback.
                    subprocess.run(command, shell=False, check=True,
                                   encoding="utf-8", errors="replace",
                                   env=_converter_child_env(_gguf_py_pin),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                break
            except subprocess.CalledProcessError as e:
                # Joined, never concatenated: an unterminated stderr line glued
                # to stdout's first splices two harmless fragments into a line
                # that matches a self-heal signature.
                captured_streams = []
                for stream in (getattr(e, "stderr", None), getattr(e, "stdout", None)):
                    if stream:
                        captured_streams.append(
                            stream if isinstance(stream, str) else stream.decode("utf-8", errors="replace"))
                captured = "\n".join(captured_streams)

                # Self-heal: reinstall the converter deps (command[0] = its
                # interpreter) and retry once instead of failing.
                # `_auto_install_enabled` gates this too: the repair runs pip with
                # --upgrade --force-reinstall, so it mutates the environment just as much
                # as the installer does. An existing checkout returns out of
                # install_llama_cpp before its gate, so this is the one remaining way a
                # refusal could still reach pip.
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

                # `--no-mtp` is architecture-gated, so a config key alone cannot
                # prove it is accepted. Retry once without it: the pre-existing
                # behaviour, and correct for an arch with no MTP block to strip.
                if not attempted_no_mtp_drop and _converter_rejected_no_mtp(captured):
                    retry = _drop_no_mtp(command)
                    if retry is not None:
                        attempted_no_mtp_drop = True
                        command = retry
                        continue

                # Text runs only: `--no-mtp` never belonged on the projector
                # command, and a projector failure is degraded, not repaired.
                if not attempted_no_mtp_add and required and _converter_needs_no_mtp(captured):
                    retry = _add_no_mtp(command)
                    if retry is not None and _checkpoint_has_mtp_tensors(input_folder, _num_layers):
                        # `--no-mtp` would discard the `mtp.*` tensors that are
                        # here and call the lossy export a success.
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
                        # The one self-heal that changes what the GGUF contains.
                        print(
                            "Unsloth: The GGUF converter recognised no multi-token "
                            "prediction (MTP) head in this checkpoint. Retrying with "
                            "--no-mtp; if it succeeds the GGUF will have no MTP head."
                        )
                        # The failed attempt leaves a truncated --outfile and,
                        # when splitting, shards beside it. Callers scan the
                        # output directory for *.gguf and would ship them.
                        _remove_gguf_outputs(output_file)
                        # Else a retry that fails for its own reason discards
                        # the assertion that caused it.
                        no_mtp_note = (
                            f"\n--- first attempt, before retrying with --no-mtp ---\n"
                            f"{captured.strip()}"
                        )
                        command = retry
                        continue

                # OOM-killed: retry once spooling to disk, the one resource
                # these machines have. Only for a kill, so a converter that
                # failed on its own is not quietly run twice.
                if not attempted_temp_file and _converter_was_oom_killed(e):
                    retry = _retry_with_temp_file(command)
                    if retry is not None:
                        attempted_temp_file = True
                        print(
                            "Unsloth: The GGUF converter ran out of host RAM "
                            "and was killed. Retrying with --use-temp-file, "
                            "which spools tensors to disk instead."
                        )
                        # The retry drops --split-max-size, so the killed
                        # run's shards would linger beside the good file and
                        # be uploaded with it.
                        _remove_gguf_outputs(output_file)
                        command = retry
                        continue

                if print_output and getattr(e, 'stdout', None):
                    print(e.stdout)
                cmd = " ".join(str(x) for x in command)
                # Surface the converter output, else the failure is just "exit
                # status 1" with the real traceback discarded.
                details = ""
                for label, stream in (("stderr", getattr(e, "stderr", None)),
                                      ("stdout", getattr(e, "stdout", None))):
                    if not stream: continue
                    text = stream if isinstance(stream, str) else stream.decode("utf-8", errors="replace")
                    text = text.strip()
                    if text: details += f"\n--- converter {label} ---\n{text}"
                if not required:
                    # Degrade like the "Converting as text-only model" path,
                    # but for listed archs whose projector conversion fails.
                    reason = ""
                    for line in reversed((details or "").splitlines()):
                        line = line.strip()
                        if line and ("Error" in line or "Exception" in line):
                            reason = line
                            break
                    # The converter truncates its --outfile at header time,
                    # so the failed run leaves a partial projector that callers
                    # would upload as if it were valid.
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

        # Simple validation using native Python - check for main file or sharded files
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

            # Validate shard completeness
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
            if file_size_bytes >= 1024**3:  # GB
                size_str = f"{file_size_bytes / (1024**3):.1f}G"
            elif file_size_bytes >= 1024**2:  # MB
                size_str = f"{file_size_bytes / (1024**2):.1f}M"
            else:
                size_str = f"{file_size_bytes / 1024:.1f}K"
            if len(found_files) == 1:
                print(f"Unsloth: Successfully saved {description} GGUF to: {found_files[0]} (size: {size_str})")
            else:
                print(f"Unsloth: Successfully saved {description} GGUF as {len(found_files)} shards (total size: {size_str})")

    # The converter never re-reads what it wrote, so it reports success on a file
    # no llama.cpp build can load (unsloth#6056, unsloth#8360, unsloth#8513).
    # `_gguf_py_pin` is None when nothing needed pinning; derive the writer's tree
    # from the probe report instead.
    # The report names a directory the child chose, so it only goes on this
    # process's sys.path when its provenance checks out.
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


# Quants tensor_requires_imatrix rejects for any transformer, measured with
# `llama-quantize --dry-run`, not read off the ftype defaults. iq3_xs is here despite defaulting
# to IQ3_S: the attention Q/K overrides promote to IQ3_XXS unconditionally, failing on blk.0.
# iq3_s, iq3_m, iq4_nl, iq4_xs, q2_k, q3_k_s and tq*_0 all quantize fine without one.
IMATRIX_REQUIRED_QUANTS = frozenset((
    "iq1_s", "iq1_m", "iq1_xs", "iq1_xxs", "iq1_xxxs",
    "iq2_xxs", "iq2_xs", "iq2_s", "iq2_m",
    "iq3_xxs", "iq3_xs",
    "q2_k_s",
))

# All three are in live use across unsloth/*-GGUF, and --imatrix reads any of them. .gguf_file is
# a GGUF imatrix named so the Hub does not list it as a model; plain .gguf skips that guard.
IMATRIX_UPSTREAM_NAMES = (
    "imatrix_unsloth.dat", "imatrix_unsloth.gguf_file", "imatrix_unsloth.gguf",
)


def quant_requires_imatrix(quant_type):
    return str(quant_type).strip().lower() in IMATRIX_REQUIRED_QUANTS


# A repackaging suffix names no other model and the imatrix is published against the base, so peel them repeatedly.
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
    """Resolve imatrix_file to a local path, or None.

    None/False -> None; a path -> a copy in dest_dir (*.gguf_file renamed to .gguf); True -> the
    first upstream imatrix across repo_candidates, or a RuntimeError naming what was searched.
    """
    if imatrix_file is None or imatrix_file is False:
        return None

    if isinstance(imatrix_file, (str, os.PathLike)):
        path = os.path.expanduser(os.fspath(imatrix_file))
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Unsloth: imatrix_file '{path}' does not exist.")
        # Always copy, even when already local: an imatrix under save_directory would otherwise be uploaded and reported
        # as an exported model, as both paths glob save_directory/*.gguf.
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
            # Keeps the first lookup error, reported only when no candidate hits; otherwise a bad token or outage would read as no imatrix exists.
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
    # Use llama-quantize for fast quantization of GGUF files.

    # quant_type reaches the shell command below straight from the user facing
    # quantization_method, and every real value is a bare token, so require one.
    if not isinstance(quant_type, str) or \
        re.fullmatch(r"[A-Za-z0-9_.\-]+", quant_type.strip()) is None:
        raise ValueError(
            f"Unsloth: Invalid quantization type `{quant_type}`. Quantization types are "
            f"single tokens like `q4_k_m`, `q8_0`, `iq4_xs`, `bf16`."
        )
    quant_type = quant_type.strip()

    # Fix default path on Windows: binaries are in build/bin/Release/
    default_quantizer = os.path.join(LLAMA_CPP_DEFAULT_DIR, "llama-quantize")
    # H3: Use normpath for reliable path comparison on Windows (/ vs \)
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
        """Quote a path for shell usage (the command runs under shell=True)."""
        s = str(s)
        if IS_WINDOWS:
            # cmd.exe: always wrap so spaces and metachars (& | ^) stay literal.
            return f'"{s}"'
        import shlex
        return shlex.quote(s)

    # Q2_K_L is an Unsloth preset (q2_k base + selective upcasts), not a native
    # llama.cpp ftype. Recipe: token_embd->Q6_K, output->Q6_K, every
    # ffn_down/ffn_down_exps->Q3_K. token_embd must not go below Q6_K: on a
    # tied-embedding GGUF (no output.weight) --token-embedding-type also sets
    # the shared LM head, so Q4_K would leave Q2_K_L worse than plain q2_k.
    # --tensor-type is regex_search first-match-wins: MoE pattern first, and
    # the leading `\.` keeps it off other tensors containing "ffn_down".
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

    # An imatrix unlocks the IQ low-bit quants; prepend it (before positional args) and quote.
    if imatrix is not None and str(imatrix).strip() != "":
        # Normalize to a clean string first: os.path.exists(True) would treat a bool as a file
        # descriptor, and a space-padded path must be trimmed before the existence check / quoting.
        imatrix = str(imatrix).strip()
        if not os.path.exists(imatrix):
            raise FileNotFoundError(f"Unsloth: imatrix file `{imatrix}` does not exist.")
        _extra_flags = f"--imatrix {_quote(imatrix)} " + _extra_flags

    arguments = (
        f"{_extra_flags}"
        # Validated above as a bare token, so quoting would only add a pair of
        # quotes that cmd.exe did not see in previous releases.
        f"{_quote(input_gguf)} {_quote(output_gguf)} {quant_type} {n_threads}"
    )
    command = f"{_quote(quantizer_location)} {arguments}"

    if print_output:
        print(f"Unsloth: Quantizing to {_display_quant_type}...")
        if _is_q2_k_l_preset:
            print(
                "Unsloth: Expanding Q2_K_L preset "
                "(q2_k base, .ffn_down_exps=Q3_K + .ffn_down=Q3_K, "
                "output=Q6_K, token_embd=Q6_K)."
            )

    newer_quantizer = None
    while True:
        try:
            if print_output:
                result = subprocess.run(command, shell=True, check=True,
                                      encoding="utf-8", errors="replace",
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                print(result.stdout)
            else:
                # Capture so llama-quantize's output can be surfaced on failure.
                subprocess.run(command, shell=True, check=True,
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
            too_old = "unknown model architecture" in details
            if too_old and newer_quantizer is None:
                newer_quantizer = _newer_quantizer(quantizer_location)
                if newer_quantizer is not None:
                    command = f"{_quote(newer_quantizer)} {arguments}"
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

    # Verify output exists and get size using pathlib
    output_path = Path(output_gguf)
    if not output_path.exists():
        raise RuntimeError(f"Quantization failed - output file {output_gguf} not created")

    if print_output:
        file_size_bytes = output_path.stat().st_size
        file_size_gb = file_size_bytes / (1024**3)
        print(f"Unsloth: Successfully quantized to {output_gguf} (size: {file_size_gb:.2f}GB)")
    return output_gguf
pass


# Post-conversion GGUF checks: the converter does not verify its own output, so a GGUF missing a key llama.cpp reads
# unconditionally is published yet loads nowhere (unsloth issues 8360 and 8513); keys are from src/llama-arch.cpp
# LLM_KV_NAMES.

GGUF_ARCHITECTURE_KEY = "general.architecture"

# Read by llama_model_base::load_hparams without required = false, so a missing one throws;
# {arch}.attention.head_count and {arch}.feed_forward_length are read optionally, so not listed.
GGUF_UNIVERSAL_REQUIRED_KEYS = (
    "{arch}.context_length",    # ml.get_key(LLM_KV_CONTEXT_LENGTH,   hparams.n_ctx_train)
    "{arch}.embedding_length",  # ml.get_key(LLM_KV_EMBEDDING_LENGTH, hparams.n_embd)
    "{arch}.block_count",       # ml.get_key(LLM_KV_BLOCK_COUNT,      hparams.n_layer_all)
)

# A tensor namespace implies metadata keys: required only if every architecture with it reads them
# with no trailing `false` in `src/models/*.cpp`; optional readers are exempt, weaker ones advisory;
# a hit refuses to publish; verified on llama.cpp b49650adb31f2e49a0d76113aeb1792134fd8413.
GGUF_CONDITIONAL_REQUIRED_KEYS = (
    (
        ".indexer",
        (
            "{arch}.attention.indexer.head_count",
            "{arch}.attention.indexer.key_length",
            "{arch}.attention.indexer.top_k",
        ),
        # hy-v4.cpp reads all three optionally and builds the indexer only when top_k is non-zero, so a hy_v4 file without them still loads.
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

# load_hparams returns early for these, so the gate must not fire on a projector; clip is the dummy architecture every mmproj file carries.
GGUF_METADATA_EXEMPT_ARCHITECTURES = frozenset(("clip",))

_GGUF_SHARD_PATTERN = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$")

# The first and last tensor are always added on top, so the floor is 2.
GGUF_VERIFY_SAMPLE_DEFAULT = 8


def _gguf_verify_enabled():
    """Whether post-conversion verification runs. Read at the call, not at import,
    so setting it after `import unsloth` works."""
    return os.environ.get("UNSLOTH_GGUF_VERIFY", "1").strip().upper() \
        not in ("0", "OFF", "FALSE", "NO")


def _gguf_sample_size():
    """`UNSLOTH_GGUF_VERIFY_TENSORS`, clamped to >= 0. Junk reads as the default."""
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
    """Every shard of a split GGUF, in order, given any one of them.

    Only shard 1 carries the KV metadata, so a gate handed shard 3 would find no
    `general.architecture` and reject a fine file. `[path]` for a single file.
    """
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
    """Basenames the split set declares but does not have on disk, in order.

    `_gguf_shard_siblings` drops an absent shard silently, so without this an
    incomplete set is indistinguishable from a complete smaller one: the expected
    count lives only in the filename.
    """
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
    """A string KV value, or None when absent or not readable as one."""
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
    """An integer KV value, or None when absent or not readable as one."""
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
    """Blocks inferred from parameter names, or None. The fallback for a missing KV."""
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
    """A `GGUFReader` for the verifier only: arrays past 1024 entries skip the stock
    two-views-per-token parse (numeric -> one view, string -> first entry only), since
    the verifier never reads array entries. Anything out of bounds goes to the stock
    parser, so a corrupt file fails exactly as before.
    """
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
    """`[(path, reader or None), ...]` for a GGUF and, if it is split, its siblings.

    Built once and threaded through the checks below: `GGUFReader.__init__` parses
    every KV entry eagerly (6.7 s and ~1.5 GB on a 262k vocabulary), so opening the
    file per check tripled the cost. A reader is None when that shard could not be
    read; the caller decides whether that is a problem or a warning.
    """
    opened = []
    for path in _gguf_shard_siblings(gguf_file):
        try:
            opened.append((path, _open_gguf_reader(path)))
        except Exception as error:
            logger.debug(f"Unsloth: could not read {path} ({type(error).__name__}: {error})")
            opened.append((path, None))
    return opened


def _gguf_metadata_scan(gguf_file, readers, conditional, include_universal):
    """Shared body of gguf_metadata_problems and gguf_metadata_warnings.

    Returns a list of strings. `conditional` is one of the two tables above;
    `include_universal` adds the keys llama.cpp reads for every architecture,
    which belong to the fatal pass only.
    """
    if readers is None:
        readers = _gguf_open_shards(gguf_file)
    # Structural faults are fatal, so only the fatal pass reports them; reporting them twice would read as two separate faults.
    report_structural = include_universal
    reader = readers[0][1]
    if reader is None:
        if not report_structural:
            return []
        return [f"`{os.path.basename(readers[0][0])}` could not be read as a GGUF file"]

    # Only shard 1 carries the KV metadata, so without it every key reads as missing; report the absent file instead.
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

    # Shard 1 is present, so checks would pass on the remaining shards; a later shard being absent is just as unloadable.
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

    # Before the architecture exemption (metadata keys only); a corrupt shard is unloadable.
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
    """Architecture-required metadata missing from a GGUF, as a list of strings.

    Empty means the file carries everything llama.cpp reads unconditionally for the
    architecture it declares. Needs no torch model or checkpoint, so it also runs on
    a downloaded GGUF. Every entry is something llama.cpp refuses to load without;
    keys that only make the model silently wrong go to `gguf_metadata_warnings`.
    Passing any shard of a split export is the same as passing the first.
    """
    return _gguf_metadata_scan(
        gguf_file, readers, GGUF_CONDITIONAL_REQUIRED_KEYS, True,
    )


def gguf_metadata_warnings(gguf_file, readers = None):
    """Metadata a GGUF should carry but that llama.cpp will load without.

    Same shape as `gguf_metadata_problems`, but logged rather than raised, so a
    file llama.cpp accepts is never refused.
    """
    return _gguf_metadata_scan(
        gguf_file, readers, GGUF_CONDITIONAL_ADVISORY_KEYS, False,
    )


def _gguf_sample_indices(count, sample_size, seed_material):
    """`sample_size` indices into `range(count)`, plus the first and last.

    Seeded from `seed_material` rather than the clock or `PYTHONHASHSEED`, so a
    rejection reproduces.
    """
    if count <= 0:
        return []
    if count <= sample_size + 2:
        return list(range(count))
    import random
    digest = hashlib.sha256(str(seed_material).encode("utf-8")).hexdigest()
    chosen = {0, count - 1}
    chosen.update(random.Random(int(digest[:16], 16)).sample(range(count), sample_size))
    return sorted(chosen)


# Elements read from each end of every tensor by the cheap pass, so scanning a 4000 tensor export costs tens of MB of reads whatever its size.
GGUF_VERIFY_WINDOW_DEFAULT = 4096

# A tensor above this many elements is windowed even when the sample picks it, so
# verification never reads gigabytes (`token_embd.weight` is 168M elements on a
# 262k vocabulary, and the first and last tensors are always sampled).
GGUF_VERIFY_DEEP_MAX_ELEMENTS = 64 * 1024 * 1024

# LLaMA Pro (arXiv 2401.02415) zero-inits o_proj, down_proj for identity; llama.cpp loads it.
GGUF_IDENTITY_INIT_SUFFIXES = (".attn_output.weight", ".ffn_down.weight")


def _gguf_window_size():
    """`UNSLOTH_GGUF_VERIFY_ELEMENTS`, clamped to >= 1. Junk reads as the default."""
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


# GGUF float types gguf-py returns as raw bytes, with the unsigned view exposing
# their exponent bits. numpy has no bfloat16, so BF16 arrives as uint8 and fails a
# plain `np.issubdtype(..., np.floating)` test; F32, F64 and F16 come back as real
# float dtypes. Values from gguf-py's GGMLQuantizationType.
_GGUF_BYTEWISE_FLOAT_TYPES = {
    30: ("uint16", 0x7F80),  # BF16: 8 exponent bits
}


def _gguf_float_view(tensor):
    """`(values, exponent_mask)` for a tensor whose bits can be examined, else
    `(None, None)`.

    `exponent_mask` is None when numpy can answer `isfinite` directly; otherwise it
    isolates the exponent field of the integer view, all-ones meaning NaN or Inf.
    """
    import numpy as np
    data = np.asarray(tensor.data)
    if np.issubdtype(data.dtype, np.floating):
        return data.reshape(-1), None
    entry = _GGUF_BYTEWISE_FLOAT_TYPES.get(int(tensor.tensor_type))
    if entry is None:
        # A quantized block format: its bytes are not values, so only the all-zero
        # test below applies.
        return None, None
    view_dtype, mask = entry
    return data.reshape(-1).view(view_dtype), mask


def _gguf_degenerate_problem(tensor, sample_deeply, window, check_zero = True):
    """Why a GGUF tensor cannot be a real weight, or None.

    Every tensor gets a window from each end; one in the deep sample is read whole,
    catching a non-finite value away from both ends.

    `check_zero` gates the all-zero test, since zero is legitimate outside the
    blocks (BERT `token_types.weight`, projector padding). It works on raw bytes, so
    it covers quantized types; the NaN/Inf test needs the exponent position, so it
    is F32/F64/F16/BF16 only, but runs on every tensor.
    """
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
    # Ends are zero: confirm against the whole tensor, so a legitimately
    # zero-padded weight is not reported.
    return None if raw.any() else "is entirely zero"


def gguf_tensor_problems(
    gguf_file, sample_size = None, readers = None, float_tensors_only = False,
):
    """Tensors in a GGUF that cannot be real weights, as a list of strings.

    Rejects only what no architecture produces legitimately: an entirely zero
    weight, or one holding NaN or Inf. Every tensor is checked through a bounded
    window, and `sample_size` of them, chosen deterministically, are read in full.

    No comparison against the source checkpoint: converters transform tensors on the
    way out (norm weights get +1, `attn_q`/`attn_k` are permuted, experts are
    concatenated), so no value comparison can tell a transform from damage.

    `float_tensors_only` restricts the pass to tensors with a float view, which is
    what the export gate wants, since a quantized file still carries float tensors.
    Off by default, so `verify_gguf` keeps checking quantized blocks too.
    """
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
            # All-zero is only a defect inside a block and outside the
            # identity-init projections; NaN and Inf stay checked everywhere.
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
    """Whether any tensor here has a float view, so a value check means something.

    ANY rather than ALL: a quantized export still carries float tensors (projector,
    `token_embd`, norms), and requiring every tensor to be float turned the value
    check off for every quantized file.
    """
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
    """The gate `convert_to_gguf` runs on what it just wrote.

    Metadata always; tensor sanity only where a float view of the bytes means
    anything. Raises on a problem. `quantization_type` is accepted and ignored: the
    file itself is the authority on what it holds.

    `gguf_py_dir` is the tree the converter child was pinned to. Reading back with
    the same `gguf` that wrote the file keeps the checks from degrading into an
    "unreadable, so unverified" warning, and it decides what an unreadable file
    MEANS, hence `_writer_tree_known` being carried into the recursion.
    """
    if not _gguf_verify_enabled():
        logger.info("Unsloth: UNSLOTH_GGUF_VERIFY is off; skipping GGUF verification.")
        return
    if gguf_py_dir:
        # Nesting is safe: the context manager snapshots and restores sys.path and
        # every `gguf` module, so an outer use_local_gguf() is unaffected.
        with use_local_gguf(gguf_py_dir):
            return _verify_converted_gguf(
                output_files, quantization_type, print_output = print_output,
                _writer_tree_known = True,
            )
    # One entry per split set, so a 40 shard export is checked once.
    checked = set()
    # Separate from `checked`: this is what the closing message counts.
    verified = set()
    values_skipped = set()
    started = time.perf_counter()
    for output_file in output_files:
        shards = _gguf_shard_siblings(output_file)
        if shards[0] in checked:
            continue
        # Say what the wait is for before paying for it: the cost is GGUFReader
        # parsing the vocabulary (15 s at 262k entries, regardless of file size),
        # and a silent stall after "Successfully saved" reads like a hang.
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
            # An ImportError never reached the file's bytes, so it says nothing about
            # the file: the reader runs in the PARENT, which does not reproduce the
            # child's PYTHONPATH or NO_LOCAL_GGUF.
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
                # Elsewhere only a warning, because an older installed `gguf` fails on
                # a good export. Not here: this IS the tree the child wrote with, so a
                # file its own writer cannot reopen is malformed.
                raise RuntimeError(
                    f"Unsloth: the GGUF converter wrote {unreadable}, and the same `gguf` "
                    f"package that wrote it cannot read it back{detail}. The file is "
                    f"malformed rather than merely newer than the reader, so it is not "
                    f"being published. Re-run the conversion, and set "
                    f"UNSLOTH_GGUF_VERIFY=0 if you need to keep the file anyway."
                )
            # Warn rather than refuse: the installed `gguf` can simply be older than
            # the converter that wrote this file.
            logger.warning(
                f"Unsloth: could not read {unreadable} with the installed gguf "
                f"package{detail}, so it was not verified. Upgrade `gguf` if you want "
                f"GGUF exports checked before they are published."
            )
            continue
        # Counted after the unreadable check: a set that could not be read had no
        # gate run on it, so it is not verified.
        verified.add(shards[0])
        problems = gguf_metadata_problems(output_file, readers = readers)
        if _gguf_holds_any_float_tensor(readers):
            problems = problems + gguf_tensor_problems(
                output_file, readers = readers, float_tensors_only = True,
            )
        else:
            # No float view anywhere, so this set got the metadata gate only; counted
            # so the closing line cannot report a value check that never ran.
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


# GGUF special token id key mapped to the tokenizer attribute holding the same id; these are integers, not rewritten like token strings, so compared exactly.
_GGUF_SPECIAL_TOKEN_IDS = (
    ("tokenizer.ggml.bos_token_id",     "bos_token_id"),
    ("tokenizer.ggml.eos_token_id",     "eos_token_id"),
    ("tokenizer.ggml.padding_token_id", "pad_token_id"),
    ("tokenizer.ggml.unknown_token_id", "unk_token_id"),
)


def _gguf_tokenizer_problems(tokenizer, reader):
    """Disagreements between a tokenizer and a GGUF's tokenizer metadata.

    Checks the vocabulary is there at all, then compares the special token ids: a
    GGUF written with the base `<eos>` instead of the instruct chat EOS never stops
    generating.

    It does NOT compare the token strings. llama.cpp rewrites SPM pieces on the way
    out (U+2581 runs become spaces), and `get_vocab()` can legitimately hold one
    more entry than the file, so a string comparison rejects correct exports.
    """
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
    """`{parameter name: shape tuple}` for a model, or `{}` if it has none."""
    try:
        return {name: tuple(parameter.shape) for name, parameter in model.named_parameters()}
    except Exception:
        return {}


def _gguf_shape_problems(model, readers, sample_size):
    """Sampled GGUF tensors whose shape contradicts the model's, as strings.

    `readers` is the whole shard set, not one file, since a split export puts most
    of its tensors past shard 0. The architecture and name map come from the first
    readable shard, which is where the KV block lives.

    Matched by NAME through gguf-py's inverted `TensorNameMap`, not by `shape[0]`,
    which mismatched e.g. `output_norm.weight` against a 2-D parameter. Values are
    not compared: converters transform tensors on the way out, so only the shape
    (up to GGUF's reversed dimension order) is decidable.
    """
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
    # `TensorNameMap`'s second argument is the BLOCK count, and it expands every
    # per-block template once per index, so a parameter count here builds hundreds of
    # megabytes of names for layers that do not exist.
    block_count = _gguf_field_int(reader, f"{architecture}.block_count")
    if block_count is None or block_count <= 0:
        block_count = _model_block_count(shapes)
    if block_count is None or block_count <= 0:
        return []
    try:
        name_map = TensorNameMap(arch_enum, block_count)
    except Exception:
        return []
    # HF name -> GGUF name, inverted so a sampled GGUF tensor finds its parameter.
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
        # Since December 2026 llama-quantize pads every tensor to 4 dimensions; one shorter tensor means an unpadded file.
        padded = all(len(tensor.shape) == 4 for tensor in tensors)
        # Keyed on the shard name too, so equal-sized shards do not sample the
        # same positions and leave the same gaps.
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
    # Verify a conversion against the model and tokenizer it came from.
    if sample_size is None:
        sample_size = _gguf_sample_size()
    readers = _gguf_open_shards(model_name)
    reader = readers[0][1]
    if reader is None:
        raise RuntimeError(
            f"Unsloth: `{os.path.basename(model_name)}` could not be read as a GGUF file."
        )

    problems = list(gguf_metadata_problems(model_name, readers = readers))
    # Skipped for projectors: an mmproj holds a vision encoder, not a vocabulary, so the tokenizer pass would reject every valid multimodal conversion.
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
    """Check one or more converted GGUF files against their source model.

    OPT-IN, and not wired into the export path: it needs the live torch model and
    tokenizer, which `unsloth.save.save_to_gguf` does not have in scope. Call it
    yourself when you hold both, e.g. after `save_pretrained_merged`.

    `_verify_converted_gguf` is the gate that runs on every conversion; it needs no
    model and does not compare the special token ids, which is what this adds.

    Raises on the first file that does not check out.
    """
    # All Unsloth Zoo code licensed under LGPLv3
    if type(model_name) not in (list, tuple,):
        model_name = [model_name,]
    # One entry per split set: `convert_to_gguf` returns the shard LIST, so without
    # this a 40 shard model is reopened and reparsed 40 times.
    checked = set()
    for name in model_name:
        shards = _gguf_shard_siblings(name)
        if shards[0] in checked:
            continue
        checked.add(shards[0])
        _assert_correct_gguf(name, model, tokenizer, sample_size = sample_size)


def check_build_requirements():
    """Check if build requirements are available (tool-based approach)"""

    if IS_WINDOWS:
        missing = []

        # Check git (setup.ps1 L266: Get-Command git)
        if shutil.which('git') is None:
            missing.append('git')

        # Check cmake (setup.ps1 L290: Get-Command cmake)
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
    system_type = check_linux_type()  # Get system type first

    for tool, package in required_tools.items():
        # shutil.which, not `which`: minimal Fedora / Arch / openSUSE images lack the binary.
        if shutil.which(tool) is None:
            missing_packages.append(DISTRO_PACKAGES.get(system_type, {}).get(package, package))

    # Check for libgomp (OpenMP runtime) - needed for llama.cpp CPU backend linking
    gomp_path = _find_lib_path('libgomp.so')
    if gomp_path is None:
        gomp_packages = {'debian': 'libgomp1', 'rpm': 'libgomp', 'arch': 'gcc',
                         'alpine': 'libgomp', 'suse': 'libgomp1', 'gentoo': 'sys-devel/gcc'}
        missing_packages.append(gomp_packages.get(system_type, 'libgomp1'))

    # Check for libssl-dev (OpenSSL development) - needed for HTTPS support
    ssl_path = _find_lib_path('libssl.so')
    if ssl_path is None:
        ssl_packages = {'debian': 'libssl-dev', 'rpm': 'openssl-devel', 'arch': 'openssl',
                        'alpine': 'openssl-dev', 'suse': 'libopenssl-devel', 'gentoo': 'dev-libs/openssl'}
        missing_packages.append(ssl_packages.get(system_type, 'libssl-dev'))

    is_installed, package_name = check_libcurl_dev()
    if not is_installed:
        missing_packages.append(package_name)

    return list(set(missing_packages)), system_type  # Remove duplicates
pass

def check_libcurl_dev():
    """Check if required libcurl dev package is installed (cross-platform)"""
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
    """ID and ID_LIKE tokens from /etc/os-release, lower-cased. Empty if unreadable."""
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
    """Determine the linux distribution type"""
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
    """common/chat.cpp on unslothai/llama.cpp, at the installed prebuilt's release tag, else the fork's default
    branch."""
    repo, tag = _read_prebuilt_marker(LLAMA_CPP_DEFAULT_DIR)
    ref = tag if repo == LLAMA_CPP_FORK_REPO and tag else "refs/heads/master"
    return f"https://raw.githubusercontent.com/{LLAMA_CPP_FORK_REPO}/{ref}/common/chat.cpp"


@lru_cache(1)
def _check_llama_cpp_appended_system_message():
    # See https://github.com/ggml-org/llama.cpp/issues/18323
    # See https://docs.unsloth.ai/basics/inference-and-deployment/llama-server-and-openai-endpoint#llama-server-quirks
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
    # See https://github.com/ggml-org/llama.cpp/issues/18323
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

# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
