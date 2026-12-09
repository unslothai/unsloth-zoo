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
"""Make Triton's `Autotuner.run` / `Autotuner.warmup` safe to call from several threads.

Triton's Autotuner keeps the current call's arguments on the instance: `run` sets `self.nargs`
on entry, reads it while building the key, pruning and benchmarking, and sets it back to None on
return. Two threads launching the same autotuned kernel at once (autograd runs the backward of
each CUDA device on its own thread, so a model split over GPUs with `device_map` does exactly
this; Studio also launches from worker threads) can see the other thread's arguments or None,
which fails with `TypeError: 'NoneType' object is not a mapping`, mostly during the cold tuning
pass where the window is seconds long. Triton 3.2 through 3.8 all have the pattern.

A lock around every launch costs about 2 us per launch of a small kernel, so the lock is only
taken on the cold path. A launch whose key is already tuned (and whose config has no pre_hook)
builds the key exactly as Triton does, looks it up and launches the kernel directly, never
touching `self.nargs`, so it cannot disturb a tuning pass running on another thread and does
not wait for it. A miss, or a config with a pre_hook, takes the lock and calls Triton's own
`run`, which checks the cache again and tunes only if no other thread has done it meanwhile.
The lock is re-entrant so a hook or benchmark that launches another autotuned kernel on the
same thread does not deadlock. If the installed Triton's `run` does not look like the one this
mirrors, every call takes the lock instead. Kill switch: UNSLOTH_SERIALIZE_AUTOTUNE=0.
"""

__all__ = [
    "AUTOTUNE_LOCK",
    "install_autotune_lock",
]

import functools
import inspect
import os
import threading

AUTOTUNE_LOCK = threading.RLock()
_ATTR = "_unsloth_autotune_locked"

# The hot path below mirrors these lines of Triton's Autotuner.run (identical in 3.2 to 3.8).
_HOT_PATH_SOURCE = (
    "self.nargs = dict(zip(self.arg_names, args))",
    "all_args = {**self.nargs, **kwargs}",
    "_args = {k: v for (k, v) in all_args.items() if k in self.arg_names}",
    "key = [_args[key] for key in self.keys if key in _args]",
    'if hasattr(arg, "dtype"):',
    "key.append(str(arg.dtype))",
    "if key not in self.cache:",
    "config = self.cache[key]",
    "config = self.configs[0]",
    "self.best_config = config",
    "if config.pre_hook is not None:",
    "ret = self.fn.run(",
)


def _hot_path_matches(run):
    try:
        source = inspect.getsource(run)
    except Exception:
        return False
    return all(line in source for line in _HOT_PATH_SOURCE)


def _locked(method):
    lock = AUTOTUNE_LOCK

    @functools.wraps(method)
    def locked(self, *args, **kwargs):
        with lock:
            return method(self, *args, **kwargs)

    setattr(locked, _ATTR, True)
    return locked


def _locked_cold_path(original_run):
    lock = AUTOTUNE_LOCK

    @functools.wraps(original_run)
    def run(self, *args, **kwargs):
        configs = self.configs
        if len(configs) > 1:
            keys = getattr(self, "keys", None)
            if keys is None:
                with lock:
                    return original_run(self, *args, **kwargs)
            arg_names = self.arg_names
            all_args = dict(zip(arg_names, args))
            if kwargs:
                all_args.update(kwargs)
            _args = {k: v for (k, v) in all_args.items() if k in arg_names}
            key = [_args[k] for k in keys if k in _args]
            for arg in _args.values():
                if hasattr(arg, "dtype"):
                    key.append(str(arg.dtype))
            key = tuple(key)
            cache = self.cache
            if key not in cache:
                with lock:
                    return original_run(self, *args, **kwargs)
            config = cache[key]
        else:
            config = configs[0]
        if config.pre_hook is not None:
            # The hook reads self.nargs inside Triton's run.
            with lock:
                return original_run(self, *args, **kwargs)
        self.best_config = config
        return self.fn.run(*args, **kwargs, **config.all_kwargs())

    setattr(run, _ATTR, True)
    return run


def install_autotune_lock():
    """Make Autotuner.run and Autotuner.warmup thread safe. Idempotent; returns True if installed."""
    if os.environ.get("UNSLOTH_SERIALIZE_AUTOTUNE", "1") == "0":
        return False
    try:
        from triton.runtime import autotuner as _autotuner
    except Exception:
        return False
    Autotuner = getattr(_autotuner, "Autotuner", None)
    if not isinstance(Autotuner, type):
        return False
    installed = False
    for name in ("run", "warmup"):
        method = Autotuner.__dict__.get(name)
        if method is None or not callable(method):
            continue
        if getattr(method, _ATTR, False):
            installed = True
            continue
        if name == "run" and _hot_path_matches(method):
            wrapped = _locked_cold_path(method)
        else:
            wrapped = _locked(method)
        setattr(Autotuner, name, wrapped)
        installed = True
    return installed
