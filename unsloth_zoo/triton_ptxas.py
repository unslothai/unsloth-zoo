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

"""Keep Triton on its own Blackwell ptxas when the system one is older.

Importing flashinfer sets ``TRITON_PTXAS_BLACKWELL_PATH`` to the system ``ptxas`` whenever that is CUDA 13 or
newer, even when it is older than the ptxas-blackwell Triton bundles. Triton then emits PTX for the older version
and every later sm_100+ compile uses it, so kernels needing a newer PTX ISA (the MXFP4 hardware e2m1 convert, PTX
9.2) silently fall back, or fail to compile once picked. flashinfer keeps an existing value, so pinning the bundled
path here, before vLLM pulls flashinfer in, keeps Triton's default. A newer system ptxas is left for flashinfer to
choose; a user-set value is never touched.

RTX 50 / RTX PRO Blackwell / DGX Spark (sm_120, sm_121): ptxas of CUDA 12.8 to 13.4 calls one routine per 64-bit division
or remainder. When a kernel uses only the low 32 bits of the result, the next call can overwrite it before it is read: a
compiled gather then reads the wrong row. The PTX is right. fix_sm120_division makes the low half depend on the high
half, so the result stays whole, and writes `rem` as a - (a / b) * b, which is exact.
On Linux a small script in front of ptxas does so: Inductor's compile workers inherit its path, and Triton hashes its
version text into every cache key. Windows compiles in this process, so there Triton is patched."""

from __future__ import annotations

import functools
import hashlib
import inspect
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

__all__ = ["fix_sm120_division", "keep_newest_blackwell_ptxas", "rewrite_division"]

_ENV = "TRITON_PTXAS_BLACKWELL_PATH"


def _version_tuple(text):
    match = re.search(r"(\d+)\.(\d+)", str(text or ""))
    return (int(match.group(1)), int(match.group(2))) if match else None


def _system_ptxas_version(path):
    out = subprocess.run([path, "--version"], capture_output = True, text = True, timeout = 30)
    match = re.search(r"release (\d+)\.(\d+)", (out.stdout or "") + (out.stderr or ""))
    return (int(match.group(1)), int(match.group(2))) if match else None


def keep_newest_blackwell_ptxas():
    """Returns the path pinned, else None. Never raises."""
    try:
        if os.environ.get(_ENV):
            return None  # user (or an earlier flashinfer import) chose; never override
        from importlib.util import find_spec
        if find_spec("flashinfer") is None or find_spec("triton") is None:
            return None
        import torch
        from unsloth_zoo.rocm_build import is_rocm_torch
        if is_rocm_torch(torch) or getattr(torch.version, "cuda", None) is None:
            return None
        from triton.backends.nvidia.compiler import get_ptxas
        tool = get_ptxas(100)  # env unset, so this is Triton's bundled ptxas-blackwell
        bundled, bundled_version = getattr(tool, "path", None), _version_tuple(getattr(tool, "version", None))
        if not bundled or bundled_version is None or not os.path.isfile(bundled):
            return None  # Triton without a ptxas-blackwell tool object (older layouts)
        system = shutil.which("ptxas")
        if not system or os.path.realpath(system) == os.path.realpath(bundled):
            return None
        system_version = _system_ptxas_version(system)
        # flashinfer only switches to a CUDA 13+ system ptxas; a newer or equal one is a fine choice.
        if system_version is None or system_version[0] < 13 or system_version >= bundled_version:
            return None
        os.environ[_ENV] = bundled
        return bundled
    except Exception:
        return None


_DIVISION_TAG = "unsloth/sm12x-division-1"
_DIVISION = re.compile(
    r"^([ \t]*)(@!?%\w+[ \t]+)?(rem|div)\.([su]64)[ \t]+([^,;]+),[ \t]*([^,;]+),[ \t]*([^,;]+);", re.MULTILINE)
# The top bit of the launch number is always 0, which ptxas cannot know: the quotient stays as it is, both halves in use.
_KEEP = (
    "mov.u64 %uslz, %gridid; shr.u64 %uslz, %uslz, 63; shr.u64 %uslp, %uslq, 32; and.b64 %uslp, %uslp, %uslz; "
    "or.b64 %uslq, %uslq, %uslp;")


def _new_division(sed = False):
    """{op: replacement}: groups are indent, predicate, (op,) type, result, a, b."""
    kind, to, a, b = (r"\3", r"\4", r"\5", r"\6") if sed else (r"\4", r"\5", r"\6", r"\7")
    head = rf"\1{{ .reg .b64 %uslq, %uslp, %uslz; div.{kind} %uslq, {a}, {b}; {_KEEP} "
    return {
        "rem": head + rf"mul.lo.{kind} %uslp, %uslq, {b}; \2sub.{kind} {to}, {a}, %uslp; }}",
        "div": head + rf"\2mov.b64 {to}, %uslq; }}",
    }


# The same rewrite for sed. Paths are absolute: a compile worker may have another PATH.
_WRAPPER = r"""#!/bin/sh
# Written by unsloth_zoo/triton_ptxas.py: ptxas that keeps 64-bit divisions and remainders on sm_120 / sm_121.
ptxas=@PTXAS@
file= arch=
for arg in "$@"; do
    case "$arg" in
        --version) "$ptxas" "$@" && echo "@TAG@"; exit ;;
        --gpu-name=sm_12*) arch=1 ;;
        *.ptx) file=$arg ;;
    esac
done
if [ -n "$arch" ] && [ -n "$file" ] && @GREP@ -Eq "(rem|div)\.[su]64" "$file"; then
    @SED@ -E -i @EDITS@ "$file"
fi
exec "$ptxas" "$@"
"""


def _sed_edits():
    find = r"^([ \t]*)(@!?%[A-Za-z0-9_]+[ \t]+)?@OP@\.([su]64)[ \t]+([^,;]+),[ \t]*([^,;]+),[ \t]*([^,;]+);"
    return " ".join("-e " + shlex.quote(f"s/{find.replace('@OP@', op)}/{new}/") for op, new in _new_division(sed = True).items())


def rewrite_division(ptx):
    """PTX in which no 64-bit quotient or remainder can be lost."""
    new = _new_division()
    return _DIVISION.sub(lambda m: m.expand(new[m.group(3)]), ptx)


def _any_sm12x():
    import torch
    from unsloth_zoo.rocm_build import is_rocm_torch
    if is_rocm_torch(torch) or getattr(torch.version, "cuda", None) is None or not torch.cuda.is_available():
        return False
    return any(torch.cuda.get_device_capability(i)[0] == 12 for i in range(torch.cuda.device_count()))


def _tag_fx_cache(tag):
    # A cached FX graph brings its binaries along and starts them by path, past Triton's cache key.
    try:
        import torch.compiler.config as config
        tags = [t for t in config.cache_key_tag.split(",") if t]
        if tag not in tags:
            from unsloth_zoo.torch_config import set_torch_config
            set_torch_config(config, "cache_key_tag", ",".join(tags + [tag]))
    except Exception:
        pass  # torch without the setting


def _ptxas_for_sm120(triton):
    """(environment variable, path) of the ptxas Triton runs for sm_120."""
    tool = triton["get_ptxas"]
    takes_arch = bool(inspect.signature(tool).parameters)
    if not takes_arch:
        name = "TRITON_PTXAS_PATH"  # Triton 3.4 / 3.5: one ptxas for every card
        try:  # Inductor names torch's own ptxas here before its first kernel, and only if nothing is set
            from torch._inductor.runtime.compile_tasks import _set_triton_ptxas_path
            _set_triton_ptxas_path()
        except Exception:
            pass
        found = tool()
    else:
        old_layout = "knobs" not in triton  # Triton 3.3 keeps the dash
        name = "TRITON_PTXAS-BLACKWELL_PATH" if old_layout else _ENV
        found = tool(120)
        if not old_layout and not os.environ.get(_ENV):
            # flashinfer leaves a set variable alone, so make its choice for it: a CUDA 13+ system ptxas.
            # keep_newest_blackwell_ptxas ran first and has set the variable if the system one is older.
            from importlib.util import find_spec
            system = shutil.which("ptxas") if find_spec("flashinfer") is not None else None
            version = _system_ptxas_version(system) if system else None
            if version is not None and version[0] >= 13:
                return name, system
    return name, found[0] if isinstance(found, tuple) else found.path


def _write_wrapper(ptxas):
    """(path of a working wrapper for `ptxas` or None, why not)."""
    sed, grep = shutil.which("sed"), shutil.which("grep")
    if sed is None or grep is None:
        return None, "sed or grep is missing"
    text = _WRAPPER.replace("@PTXAS@", shlex.quote(ptxas)).replace("@TAG@", _DIVISION_TAG)
    text = text.replace("@SED@", shlex.quote(sed)).replace("@GREP@", shlex.quote(grep)).replace("@EDITS@", _sed_edits())
    name = "unsloth-ptxas-" + hashlib.sha256(text.encode()).hexdigest()[:16]
    home = os.environ.get("TRITON_HOME") or os.path.expanduser("~")
    why = ""
    # Beside Triton's own cache; a fresh private folder where that is read-only or noexec.
    for folder in (lambda: os.path.join(home, ".triton", "unsloth"), lambda: tempfile.mkdtemp(prefix = "unsloth_ptxas_")):
        try:
            folder = folder()
            os.makedirs(folder, exist_ok = True)
            path = os.path.join(folder, name)
            handle, part = tempfile.mkstemp(dir = folder)
            with os.fdopen(handle, "w") as f:
                f.write(text)
            os.chmod(part, 0o755)
            os.replace(part, path)
            if _wrapper_works(path, folder):
                return path, ""
            why = f"{path} does not work"
        except Exception as error:
            why = f"{type(error).__name__}: {error}"
    return None, why


def _wrapper_works(path, folder):
    """Runs both of its jobs once: the version text, and the rewrite of a file (which ptxas itself then refuses)."""
    out = subprocess.run([path, "--version"], capture_output = True, text = True, timeout = 30).stdout
    if _DIVISION_TAG not in out or not _version_tuple(out):
        return False
    line = "\trem.s64\t%rd3, %rd1, %rd2;\n\tdiv.u64\t%rd3, %rd1, 7;\n"
    handle, probe = tempfile.mkstemp(suffix = ".ptx", dir = folder)
    try:
        with os.fdopen(handle, "w") as f:
            f.write(line)
        subprocess.run([path, "--gpu-name=sm_120", probe, "-o", probe + ".o"], capture_output = True, timeout = 30)
        with open(probe) as f:
            return f.read() == rewrite_division(line)
    finally:
        os.remove(probe)


def _patch_triton_backend(backend):
    make_cubin, key = backend.make_cubin, backend.hash

    @functools.wraps(make_cubin)
    def fixed_make_cubin(self, src, *args, **kwargs):
        return make_cubin(self, rewrite_division(src) if self.target.arch // 10 == 12 else src, *args, **kwargs)

    def fixed_hash(self):
        return key(self) + (f"-{_DIVISION_TAG}" if self.target.arch // 10 == 12 else "")

    backend.make_cubin, backend.hash, backend._unsloth_division = fixed_make_cubin, fixed_hash, True


def fix_sm120_division():
    """Returns "ptxas" or "triton" (where the rewrite sits), else None. Never raises: what cannot be fixed builds as
    before, with one line that says so. UNSLOTH_SM120_DIVISION_FIX=0: off."""
    try:
        if os.environ.get("UNSLOTH_SM120_DIVISION_FIX", "1") == "0" or not _any_sm12x():
            return None
    except Exception:
        return None
    try:
        from triton.backends import backends
        backend = backends["nvidia"].compiler
        if getattr(backend, "_unsloth_division", False):
            return "triton"
        # Triton 3.3 loads this module a second time, outside sys.modules; the class knows the one in use.
        triton = backend.make_cubin.__globals__
        where = None
        if sys.platform != "win32":
            name, ptxas = _ptxas_for_sm120(triton)
            # A child process inherits the variable, and with it the wrapper.
            inherited = os.path.basename(ptxas).startswith("unsloth-ptxas-")
            wrapper, why = (ptxas, "") if inherited else _write_wrapper(ptxas)
            if wrapper is not None:
                os.environ[name] = wrapper
                for cached in (*map(triton.get, ("_path_to_binary", "get_ptxas", "get_ptxas_version")), backend.hash):
                    getattr(cached, "cache_clear", lambda: None)()
                where = "ptxas"
            else:
                # Right as well, but torch.compile's worker processes do not have it, so their builds are not used.
                print(f"Unsloth: torch.compile takes longer on this card: the ptxas fix runs in this process only ({why}).")
        if where is None:
            _patch_triton_backend(backend)
            where = "triton"
        _tag_fx_cache(_DIVISION_TAG)
        return where
    except ImportError:
        return None  # no Triton
    except Exception as error:
        print(
            f"Unsloth: kernels build without the ptxas fix for this card ({type(error).__name__}: {error}). "
            "Compiled lookups can read wrong rows."
        )
        return None
