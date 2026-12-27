# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Opt-in ROCm TunableOp (torch >= 2.15); no-op when any PYTORCH_TUNABLEOP_* variable is set."""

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
# Per-candidate tuning budget.
MAX_TUNING_MS = 15
_GEMM_SIG = re.compile(r"^([nt]{2})_(\d+)_(\d+)_(\d+)_ld_(\d+)_(\d+)_(\d+)$")
_API = ("enable", "tuning_enable", "wildcard_fallback_enable", "get_results", "get_validators", "read_file",
        "set_filename", "set_max_tuning_duration")
TUNABLEOP_STATE = {}


def enabled(environ = None):
    value = (environ if environ is not None else os.environ).get(ENV, "")
    return value.strip().lower() in ("1", "on", "true", "yes")


def available(torch_module):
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
    """Exactly one of M, N, K may equal the token count, so an equal model dimension is never widened."""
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
        dims, lds = ("_".join("*" if x == tokens else x for x in xs) for xs in (dims, lds))
        wild = f"{m.group(1)}_{dims}_ld_{lds}"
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
                # Entries are per dtype: a bf16 table cannot serve the same model trained in fp16.
                shapes.add((*(int(x) for x in shape), str(getattr(weight, "dtype", ""))))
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


def _partial(path):
    # TunableOp appends rows while tuning: an interrupted run must not leave a table that looks finished.
    return f"{path}.partial"


def _finalize(tun, path, tokens):
    results = list(tun.get_results() or ())
    rows = list(results) + (wildcard_rows(results, tokens) if tokens else [])
    text = table_text(list(tun.get_validators() or ()), rows)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding = "utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)
    tun.tuning_enable(False)
    tun.set_filename(path, False)
    tun.read_file(path)
    tun.wildcard_fallback_enable(True)
    try:
        os.remove(_partial(path))
    except OSError:
        pass
    TUNABLEOP_STATE.update(phase = "wildcard", tokens = tokens, rows = len(rows), wildcard_rows = len(rows) - len(results))


def _watch_backward(model, seen):
    """False while hooks await a gradient, True when nothing can be watched."""
    try:
        params = [p for p in model.parameters() if getattr(p, "requires_grad", False)]
    except Exception:
        return True
    if not params:
        return True
    hooks = []

    def on_grad(grad):
        seen["backward"] = True
        while hooks:
            hooks.pop().remove()

    for param in params:
        try:
            hooks.append(param.register_hook(on_grad))
        except Exception:
            pass
    return not hooks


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
    # Never the default tunableop_results.csv in the working directory.
    tun.set_filename(path, False)
    tun.enable(True)
    tun.tuning_enable(False)
    # read_file is False when torch rejects the table (another hipBLASLt / rocBLAS / GPU arch): retune.
    if os.path.isfile(path) and tun.read_file(path):
        tun.wildcard_fallback_enable(True)
        TUNABLEOP_STATE.update(phase = "cached", path = path)
        return path
    tun.set_filename(_partial(path), False)
    tun.wildcard_fallback_enable(False)
    tun.set_max_tuning_duration(MAX_TUNING_MS)
    tun.tuning_enable(True)
    TUNABLEOP_STATE.update(phase = "tuning", path = path)
    seen = {"calls": 0, "tokens": None}

    grad_enabled = getattr(torch_module, "is_grad_enabled", lambda: True)
    # Several forwards can precede the first backward (chunked GRPO): finalize once a backward has run.
    seen["backward"] = _watch_backward(model, seen)

    def pre_hook(module, args, kwargs):
        # Eval, generation and warm-up forwards run no backward, so they do not count as steps.
        if not grad_enabled():
            return None
        seen["calls"] += 1
        if seen["calls"] == 1:
            seen["tokens"] = _tokens(args, kwargs)
            return None
        if not seen["backward"]:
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
