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

"""Opt-in ROCm TunableOp GEMM tuning that carries across sequence lengths (UNSLOTH_ROCM_TUNABLEOP=1, torch >= 2.15).

TunableOp alone only reuses a tuned GEMM for the exact shape it was tuned at, so packed / variable-length batches
miss on almost every step. torch 2.15 adds wildcard fallback: with tuning off, a concrete miss is served by a stored
row whose '*' fields match anything. The first training step is tuned as usual; before the second forward every
tuned row whose token dimension equals that step's token count gets a wildcard twin, then tuning stops and wildcard
fallback starts. The table is kept under ~/.cache/unsloth/tunableop, keyed by torch / HIP version and the model's
linear shapes (UNSLOTH_ROCM_TUNABLEOP_FILE overrides); a later run that finds it skips tuning. A wildcard hit is only a kernel choice: a kernel that cannot run the shape
falls back to the default GEMM. Off by default, a no-op off ROCm, before torch 2.15, or when the user already set
any PYTORCH_TUNABLEOP_* variable."""

import hashlib
import os
import re

try:
    from .rocm_build import is_rocm_torch
except ImportError:  # loaded by file path (tests)
    import importlib.util as _importlib_util

    _spec = _importlib_util.spec_from_file_location(
        "_unsloth_zoo_rocm_build", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rocm_build.py")
    )
    _rocm_build = _importlib_util.module_from_spec(_spec)
    _spec.loader.exec_module(_rocm_build)
    is_rocm_torch = _rocm_build.is_rocm_torch

__all__ = ["ENV", "enabled", "available", "wildcard_rows", "table_text", "install_tunableop", "TUNABLEOP_STATE"]

ENV = "UNSLOTH_ROCM_TUNABLEOP"
FILE_ENV = "UNSLOTH_ROCM_TUNABLEOP_FILE"
# Per-candidate tuning budget: 15 ms tuned Qwen3-0.6B / 1.7B LoRA in 165 s / 431 s on gfx1151.
MAX_TUNING_MS = 15
_GEMM_SIG = re.compile(r"^([nt]{2})_(\d+)_(\d+)_(\d+)_ld_(\d+)_(\d+)_(\d+)$")
_API = ("enable", "tuning_enable", "wildcard_fallback_enable", "get_results", "get_validators", "read_file",
        "set_filename", "set_max_tuning_duration")
TUNABLEOP_STATE = {}


def enabled(environ = None):
    value = (environ if environ is not None else os.environ).get(ENV, "")
    return value.strip().lower() in ("1", "on", "true", "yes")


def available(torch_module):
    """ROCm torch with the torch 2.15 wildcard fallback API."""
    try:
        if not is_rocm_torch(torch_module):
            return False
        tun = getattr(torch_module.cuda, "tunable", None)
        return tun is not None and all(callable(getattr(tun, name, None)) for name in _API)
    except Exception:
        return False


def _user_owns(environ):
    return any(k.startswith("PYTORCH_TUNABLEOP_") for k in environ)


def wildcard_rows(results, tokens):
    """Wildcard twins of tuned plain GEMM rows whose M, N or K equals the step's token count (exactly one of them, so a
    model dimension that happens to equal the token count is never widened). Leading dims equal to it widen too."""
    tokens = str(int(tokens))
    have = {(str(r[0]), str(r[1])) for r in results}
    out = []
    for r in results:
        op, sig = str(r[0]), str(r[1])
        m = _GEMM_SIG.match(sig)
        if m is None or not op.startswith("Gemm"):
            continue
        dims, lds = m.groups()[1:4], m.groups()[4:7]
        if sum(d == tokens for d in dims) != 1:
            continue
        sub = lambda xs: "_".join("*" if x == tokens else x for x in xs)
        wild = f"{m.group(1)}_{sub(dims)}_ld_{sub(lds)}"
        if (op, wild) not in have:
            have.add((op, wild))
            out.append((op, wild, *[str(x) for x in r[2:]]))
    return out


def table_text(validators, rows):
    lines = [f"Validator,{v[0]},{v[1]}" for v in validators]
    lines += [",".join(str(x) for x in r) for r in rows]
    return "\n".join(lines) + "\n"


def _shape_key(model):
    shapes = set()
    try:
        for module in model.modules():
            weight = getattr(module, "weight", None)
            shape = tuple(getattr(weight, "shape", ()) or ())
            if len(shape) == 2:
                shapes.add(tuple(int(x) for x in shape))
    except Exception:
        return "unknown"
    return hashlib.sha256(repr(sorted(shapes)).encode("utf-8")).hexdigest()[:16]


def _table_path(torch_module, model, environ):
    path = environ.get(FILE_ENV, "").strip()
    if path:
        return os.path.realpath(os.path.expanduser(path))
    home = os.path.expanduser("~")
    if home == "~" or not os.path.isdir(home):
        return None
    tag = re.sub(r"[^A-Za-z0-9.+-]", "_", f"{torch_module.__version__}_{getattr(torch_module.version, 'hip', '')}")
    return os.path.join(home, ".cache", "unsloth", "tunableop", f"tunableop_{tag}_{_shape_key(model)}.csv")


def _tokens(args, kwargs):
    x = kwargs.get("input_ids")
    if x is None and args:
        x = args[0]
    if x is not None and hasattr(x, "numel") and getattr(x, "dim", lambda: 0)() >= 1:
        return int(x.numel())
    e = kwargs.get("inputs_embeds")
    if e is not None and hasattr(e, "shape") and len(e.shape) >= 2:
        n = 1
        for s in e.shape[:-1]:
            n *= int(s)
        return n
    return None


def _finalize(tun, path, tokens):
    results = list(tun.get_results() or ())
    rows = list(results) + (wildcard_rows(results, tokens) if tokens else [])
    text = table_text(list(tun.get_validators() or ()), rows)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding = "utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)
    tun.tuning_enable(False)
    tun.read_file(path)
    tun.wildcard_fallback_enable(True)
    TUNABLEOP_STATE.update(phase = "wildcard", tokens = tokens, rows = len(rows), wildcard_rows = len(rows) - len(results))


def install_tunableop(torch_module, model, environ = None):
    """Called from prepare_model_for_training. Returns the table path when TunableOp was set up, else None."""
    environ = environ if environ is not None else os.environ
    if not enabled(environ) or _user_owns(environ) or not available(torch_module) or model is None:
        return None
    path = _table_path(torch_module, model, environ)
    if path is None:
        return None
    tun = torch_module.cuda.tunable
    os.makedirs(os.path.dirname(path), exist_ok = True)
    # TunableOp writes its own copy at exit: point it at the same table, never the working directory.
    tun.set_filename(path, False)
    tun.enable(True)
    if os.path.isfile(path):
        # Tuned before for these shapes: no tuning, wildcard fallback from the first step.
        tun.tuning_enable(False)
        tun.read_file(path)
        tun.wildcard_fallback_enable(True)
        TUNABLEOP_STATE.update(phase = "cached", path = path)
        return path
    tun.wildcard_fallback_enable(False)
    tun.set_max_tuning_duration(MAX_TUNING_MS)
    tun.tuning_enable(True)
    TUNABLEOP_STATE.update(phase = "tuning", path = path)
    seen = {"calls": 0, "tokens": None}

    def pre_hook(module, args, kwargs):
        seen["calls"] += 1
        if seen["calls"] == 1:
            seen["tokens"] = _tokens(args, kwargs)
            return None
        handle.remove()
        try:
            _finalize(tun, path, seen["tokens"])
        except Exception as e:
            tun.tuning_enable(False)
            TUNABLEOP_STATE.update(phase = "error", error = repr(e))
        return None

    handle = model.register_forward_pre_hook(pre_hook, with_kwargs = True)
    return path
