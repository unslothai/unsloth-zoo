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

"""Default LoRA init seed for get_peft_model(random_state = None).

An omitted random_state seeds the adapter init from LORA_INIT_BASE_SEED plus a per-process call counter, inside a
scope that saves and restores every global RNG the seeding touches. So:
- the first call draws the same adapter as random_state = 3407, in every fresh process and on every rank;
- a later call (LoRA, merge, LoRA again) draws a new basis instead of re-drawing the first one;
- the caller's torch / numpy / random streams continue exactly as if get_peft_model never ran.
An explicit random_state keeps its old behaviour: the global seed is set and stays set.
Importing this module needs neither torch nor mlx.
"""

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

# Accelerator modules whose generators transformers.set_seed seeds besides torch's CPU one.
_TORCH_DEVICE_MODULES = ("cuda", "xpu", "npu", "mlu", "musa", "hpu")


def next_default_lora_seed():
    with _lock:
        seed = LORA_INIT_BASE_SEED + _calls[0]
        _calls[0] += 1
    return seed


def reset_default_lora_seed_counter():
    """Tests only: the next omitted random_state behaves like the first one of a fresh process."""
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
            device_states.append((module, module.get_rng_state_all()))
        except Exception:
            continue
    try:
        yield
    finally:
        restore_host()
        torch.set_rng_state(cpu_state)
        for module, states in device_states:
            module.set_rng_state_all(states)


@contextlib.contextmanager
def _preserve_mlx_rng():
    import mlx.core as mx

    # Older MLX exposes the global key as a list we can write back. Newer MLX (0.32.5 checked) exposes a read-only
    # view with no Python setter, so the global key is left where the seeded init leaves it: still deterministic,
    # as the explicit 3407 default always was there.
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
    """Decorate a get_peft_model whose body seeds the init from its random_state argument.

    When random_state is None (and no outer get_peft_model already holds the scope), the body runs with
    random_state = next_default_lora_seed() inside a scope that restores the global RNGs afterwards.
    """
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
