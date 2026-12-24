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

"""Less Python time per torch.compile graph, with the same graphs and kernels. Most of a cold first step is Dynamo,
AOT autograd and Inductor running on one CPU core, and some of that work is only repeated:

- sympy keeps 1000 results per function, too few for one decoder layer with two dynamic dimensions (raise_sympy_cache)
- the garbage collector walks the growing graph again and again (fewer_collections_while_compiling)
- Python 3.13 parses the source of every traced line for the ^^^^ marks of a stack text (plain_stack_texts)

UNSLOTH_FASTER_TRACING=0 leaves all three alone."""

__all__ = ["patch_faster_tracing", "raise_sympy_cache"]

import os
import sys

_SYMPY_CACHE_SIZE = 16384
_GC_THRESHOLD = 50000
_FLAG = "_unsloth_faster_tracing"
_STATE = {"threshold": None}
# sha256 of sympy.core.cache's private __cacheit in 1.13.1 and 1.14.0; another text is left alone.
_KNOWN_CACHEIT = ("352447deeada",)


def _enabled():
    return os.environ.get("UNSLOTH_FASTER_TRACING", "1").strip().lower() not in ("0", "off", "false", "no")


def raise_sympy_cache():
    """sympy reads SYMPY_CACHE_SIZE once, at import, and torchvision or torch._dynamo have often imported it by now: give
    its cached functions a larger lru_cache in place. A size the user set stays. Returns how many were changed."""
    if "SYMPY_CACHE_SIZE" in os.environ or "SYMPY_USE_CACHE" in os.environ:
        return 0
    import functools
    import hashlib
    import inspect

    import sympy.core.cache as cache

    make = getattr(cache, "__cacheit", None)
    source = inspect.getsource(make) if make is not None else ""
    if hashlib.sha256(source.encode()).hexdigest()[:12] not in _KNOWN_CACHEIT:
        return 0
    size = getattr(cache, "SYMPY_CACHE_SIZE", None)
    if not isinstance(size, int) or not 0 < size < _SYMPY_CACHE_SIZE:
        return 0
    changed = 0
    for wrapper in cache.CACHE:
        code = getattr(wrapper, "__code__", None)
        if code is None or "cfunc" not in code.co_freevars:
            continue
        cell = wrapper.__closure__[code.co_freevars.index("cfunc")]
        small = cell.cell_contents
        if getattr(small, "cache_parameters", dict)() != {"maxsize": size, "typed": True}:
            continue
        large = functools.lru_cache(_SYMPY_CACHE_SIZE, typed = True)(small.__wrapped__)
        wrapper.cache_info, wrapper.cache_clear = large.cache_info, large.cache_clear
        cell.cell_contents = large
        changed += 1
    if changed:
        cache.SYMPY_CACHE_SIZE = _SYMPY_CACHE_SIZE
        # Functions of sympy modules imported later.
        cache.cacheit = make(_SYMPY_CACHE_SIZE)
    return changed


def _compile_started(*args):
    import gc

    threshold = gc.get_threshold()
    if _STATE["threshold"] is None and gc.isenabled() and 0 < threshold[0] < _GC_THRESHOLD:
        _STATE["threshold"] = threshold
        gc.set_threshold(_GC_THRESHOLD, *threshold[1:])


def _compile_ended(*args):
    import gc

    threshold, _STATE["threshold"] = _STATE["threshold"], None
    # Set by someone else in between: theirs stays.
    if threshold is not None and gc.get_threshold()[0] == _GC_THRESHOLD:
        gc.set_threshold(*threshold)


def fewer_collections_while_compiling():
    """A higher first threshold, not gc.disable(): other threads and a very large graph still get collected."""
    from torch._dynamo import callback, config

    if hasattr(config, "gc_gen2_threshold_during_compile"):
        return False   # torch 2.15 defers full collections itself while it compiles
    # Not a flag: torch._dynamo.reset() removes all callbacks.
    if _compile_started not in callback.callback_handler.start_callbacks:
        callback.on_compile_start(_compile_started)
        callback.on_compile_end(_compile_ended)
    return True


def plain_stack_texts():
    """Dynamo stores the user's stack as text on every node. Without column numbers the text has no ^^^^ line, and
    Python 3.13 has no reason to parse the statement for it."""
    if sys.version_info < (3, 13):
        return False
    import inspect
    import re
    import traceback
    import types

    import torch._dynamo.output_graph as output_graph

    if getattr(output_graph.traceback, _FLAG, False):
        return True
    # The module has to use it exactly as this shim answers: a text built from_list(frames).format().
    uses = [u.replace("\n", "").replace(" ", "") for u in re.findall(r"traceback\.StackSummary\.from_list\([^()]*\)\s*\.\w+\(\)", inspect.getsource(output_graph))]
    calls = inspect.getsource(output_graph).count("StackSummary.from_list")
    if output_graph.traceback is not traceback or not uses or len(uses) != calls or not all(u.endswith(".format()") for u in uses):
        return False
    summary = traceback.FrameSummary

    class StackSummary(traceback.StackSummary):
        @classmethod
        def from_list(cls, frames):
            return traceback.StackSummary.from_list([
                summary(f.filename, f.lineno, f.name, lookup_line = False, line = f.line)
                if type(f) is summary else f
                for f in frames
            ])

    module = types.ModuleType("traceback", traceback.__doc__)
    module.__dict__.update(traceback.__dict__)
    module.StackSummary = StackSummary
    setattr(module, _FLAG, True)
    output_graph.traceback = module
    return True


def patch_faster_tracing():
    """Idempotent; a step that this torch does not offer is left out."""
    if not _enabled():
        return False
    for step in (raise_sympy_cache, fewer_collections_while_compiling, plain_stack_texts):
        try:
            step()
        except Exception as error:
            if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
                from unsloth_zoo.log import logger

                logger.warning(f"Unsloth: {step.__name__} left out: {error}")
    return True
