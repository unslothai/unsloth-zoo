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

"""Default LoRA init seed for get_peft_model(random_state = None); importing it needs neither torch nor mlx."""

import contextlib
import functools
import inspect
import random
import threading

__all__ = [
    "LORA_INIT_BASE_SEED",
    "seed_default_lora_init",
    "next_default_lora_seed",
    "reset_default_lora_seed_counter",
]

LORA_INIT_BASE_SEED = 3407

_lock = threading.Lock()
_calls = [0]
_local = threading.local()

# Accelerator modules whose generators torch.manual_seed / transformers.set_seed seed besides torch's CPU one.
_TORCH_DEVICE_MODULES = ("cuda", "xpu", "npu", "mlu", "musa", "hpu", "mps")


def next_default_lora_seed():
    with _lock:
        seed = LORA_INIT_BASE_SEED + _calls[0]
        _calls[0] += 1
    return seed


def reset_default_lora_seed_counter():
    """Tests only: restart the omitted-seed counter, as in a fresh process."""
    with _lock:
        _calls[0] = 0


def _save_host_rng():
    py_state = random.getstate()
    try:
        import numpy as np
        np_state = np.random.get_state()
    except Exception:
        np, np_state = None, None

    def restore():
        random.setstate(py_state)
        if np is not None:
            np.random.set_state(np_state)

    return restore


def _restore_lazy_seeds(module, tracker):
    saved = dict(vars(tracker))

    def restore(_):
        if not module.is_initialized():
            vars(tracker).clear()
            vars(tracker).update(saved)

    return restore


@contextlib.contextmanager
def _preserve_torch_rng():
    import torch

    restore_host = _save_host_rng()
    cpu_state = torch.get_rng_state()
    device_states = []
    for name in _TORCH_DEVICE_MODULES:
        module = getattr(torch, name, None)
        try:
            if module is None or not module.is_available():
                continue
            # Never initialize an idle backend (CPU route on a GPU host): its seeds only queue, so restore the queue.
            tracker = getattr(module, "_lazy_seed_tracker", None)
            if tracker is not None and not module.is_initialized():
                device_states.append((_restore_lazy_seeds(module, tracker), None))
                continue
            if hasattr(module, "get_rng_state_all"):
                device_states.append((module.set_rng_state_all, module.get_rng_state_all()))
            else:  # torch.mps has a single generator
                device_states.append((module.set_rng_state, module.get_rng_state()))
        except Exception:
            continue
    try:
        yield
    finally:
        restore_host()
        torch.set_rng_state(cpu_state)
        for set_state, states in device_states:
            set_state(states)


@contextlib.contextmanager
def _preserve_mlx_rng():
    import mlx.core as mx

    # Newer MLX (0.32.5 checked) has a read-only key: it stays seeded, deterministic as the explicit 3407 default was.
    state = mx.random.state
    saved = list(state) if isinstance(state, list) else None
    restore_host = _save_host_rng()
    try:
        yield
    finally:
        restore_host()
        if saved is not None:
            state[:] = saved


_PRESERVERS = {"torch": _preserve_torch_rng, "mlx": _preserve_mlx_rng}


def _random_state_default(signature):
    parameter = signature.parameters.get("random_state")
    if parameter is None or parameter.default is inspect.Parameter.empty:
        return None
    return parameter.default


def seed_default_lora_init(fn = None, *, backend = "torch"):
    if fn is None:
        return functools.partial(seed_default_lora_init, backend = backend)
    preserve = _PRESERVERS[backend]
    signature = inspect.signature(fn)
    has_parameter = "random_state" in signature.parameters
    default = _random_state_default(signature)

    @functools.wraps(fn)
    def get_peft_model(*args, **kwargs):
        depth = getattr(_local, "depth", 0)
        if depth:  # an outer get_peft_model already chose and scoped the seed
            return fn(*args, **kwargs)
        if has_parameter:
            try:
                bound = signature.bind_partial(*args, **kwargs)
            except TypeError:
                return fn(*args, **kwargs)  # let the body raise its own error
            random_state = bound.arguments.get("random_state", default)
        else:
            bound = None
            random_state = kwargs.get("random_state", None)
        _local.depth = depth + 1
        try:
            if random_state is not None:
                return fn(*args, **kwargs)
            seed = next_default_lora_seed()
            if bound is not None:
                bound.arguments["random_state"] = seed
                args, kwargs = bound.args, bound.kwargs
            else:
                kwargs["random_state"] = seed
            with preserve():
                return fn(*args, **kwargs)
        finally:
            _local.depth = depth

    get_peft_model._unsloth_default_lora_seed = True
    return get_peft_model
