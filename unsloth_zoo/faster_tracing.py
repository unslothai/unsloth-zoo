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

"""Less Python time per torch.compile graph, with the same graphs and kernels. UNSLOTH_FASTER_TRACING=0 turns it off."""

__all__ = ["patch_faster_tracing", "raise_sympy_cache"]

import os
import sys

_SYMPY_CACHE_SIZE = 16384
_GC_THRESHOLD = 50000
_LAST_TESTED_PYTHON = (3, 14)
_FLAG = "_unsloth_faster_tracing"
_STATE = {"threshold": None}
# sha256 of sympy.core.cache's private __cacheit in 1.13.1 to 1.14.0; another text is left alone.
_KNOWN_CACHEIT = ("352447deeada",)


def _enabled():
    return os.environ.get("UNSLOTH_FASTER_TRACING", "1").strip().lower() not in ("0", "off", "false", "no")


def raise_sympy_cache():
    """1000 results per function are too few for one decoder layer. sympy reads SYMPY_CACHE_SIZE only at import, which
    torch._dynamo has done by now, so swap the caches in place. Returns how many were changed."""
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
    """The collector walks the growing graph again and again. Not gc.disable(): other threads still get collected."""
    from torch._dynamo import callback, config

    if hasattr(config, "gc_gen2_threshold_during_compile"):
        return False   # torch 2.15 defers full collections itself while it compiles
    # Not a flag: torch._dynamo.reset() removes all callbacks.
    if _compile_started not in callback.callback_handler.start_callbacks:
        # End first: a start without an end would leave the threshold raised.
        callback.on_compile_end(_compile_ended)
        callback.on_compile_start(_compile_started)
    return True


def plain_stack_texts():
    """Python 3.13 parses the statement of every traced line for the ^^^^ marks of Dynamo's stack texts. Without column
    numbers it does not; the text then has the first line of a statement, as on Python 3.12."""
    if not (3, 13) <= sys.version_info[:2] <= _LAST_TESTED_PYTHON:
        return False
    import inspect
    import re
    import traceback
    import types

    import torch._dynamo.output_graph as output_graph

    if getattr(output_graph.traceback, _FLAG, False):
        return True
    # The module has to use it exactly as this shim answers: a text built from_list(frames).format().
    source = inspect.getsource(output_graph)
    known = len(re.findall(r"traceback\.StackSummary\.from_list\([^()]*\)\s*\.format\(\)", source))
    # Any other use than in an annotation.
    uses = len(re.findall(r"StackSummary\s*[.(),]", source))
    if output_graph.traceback is not traceback or not known or known != uses:
        return False
    summary = traceback.FrameSummary

    class StackSummary(traceback.StackSummary):
        @classmethod
        def from_list(cls, frames):
            return traceback.StackSummary.from_list([
                summary(f.filename, f.lineno, f.name, lookup_line = False, line = f.line)
                if type(f) is summary and not f.locals else f
                for f in frames
            ])

    module = types.ModuleType("traceback", traceback.__doc__)
    module.__dict__.update(traceback.__dict__)
    module.StackSummary = StackSummary
    setattr(module, _FLAG, True)
    output_graph.traceback = module
    return True


def _nonlocals_only(func):
    """inspect.getclosurevars for a caller that reads .nonlocals: without disassembling the function for its globals."""
    import inspect
    import types

    if inspect.ismethod(func):
        func = func.__func__
    if not inspect.isfunction(func):
        raise TypeError(f"{func!r} is not a Python function")
    names = func.__code__.co_freevars
    return types.SimpleNamespace(
        nonlocals = {name: cell.cell_contents for name, cell in zip(names, func.__closure__ or ())})


def _generated_block(lines, func):
    """inspect.getblock of a kernel Inductor wrote, without tokenizing it. None where the plain rule (the block ends at
    the first line that is not indented) might not hold."""
    import dis

    start = 0
    # Its decorators: "@...(", indented arguments, ")".
    while start < len(lines) and lines[start][0] in "@) ":
        start += 1
    if start == len(lines) or not lines[start].startswith("def ") or not lines[start].rstrip().endswith(":"):
        return None
    last = start
    for index in range(start + 1, len(lines)):
        line = lines[index]
        if not line.strip():
            continue
        if line[0] not in " \t":
            if not (line[0].isalpha() or line[0] in "_@"):
                return None
            break
        if '"""' in line or "'''" in line or line.rstrip().endswith("\\"):
            return None
        last = index
    if last == start or lines[last].lstrip().startswith("#"):
        return None
    # Code past the block: the unindented line was inside a bracket.
    if max(line for _, line in dis.findlinestarts(func.__code__) if line) > func.__code__.co_firstlineno + last:
        return None
    return lines[: last + 1]


def _source_lines(func):
    import inspect

    if inspect.isfunction(func) and func.__name__.startswith("triton_") and not hasattr(func, "__wrapped__"):
        lines, start = inspect.findsource(func)
        block = _generated_block(lines[start:], func)
        if block is not None:
            return block, start + 1
    return inspect.getsourcelines(func)


def plain_kernel_inspection():
    """Triton tokenizes and disassembles every kernel function when it is loaded, also from the cache: 14 s of Python for
    340 kernels, under the lock that tracing needs. The answers are the same, so the kernels keep their cache keys."""
    import inspect
    import re
    import types

    if "triton" not in sys.modules:
        return False   # this host may refuse to load it; where Unsloth uses it, it is loaded by now
    import triton.runtime.jit as jit

    if getattr(jit.inspect, _FLAG, False):
        return True
    if jit.inspect is not inspect or not getattr(jit, "__file__", "").endswith("jit.py"):
        return False   # the stand-in of hosts without a GPU, or someone else's
    source = inspect.getsource(jit)
    module = types.ModuleType("inspect", inspect.__doc__)
    module.__dict__.update(inspect.__dict__)
    module.getsourcelines = _source_lines
    module.getsource = lambda func: "".join(_source_lines(func)[0])   # Triton 3.2 and 3.3
    uses = source.count("getclosurevars")
    if uses and uses == len(re.findall(r"inspect\.getclosurevars\([\w.]+\)\.nonlocals\b", source)):
        module.getclosurevars = _nonlocals_only
    setattr(module, _FLAG, True)
    jit.inspect = module
    return True


def patch_faster_tracing():
    """Idempotent; a step that this torch does not offer is left out."""
    if not _enabled():
        return False
    for step in (raise_sympy_cache, fewer_collections_while_compiling, plain_stack_texts, plain_kernel_inspection):
        try:
            step()
        except Exception as error:
            if os.environ.get("UNSLOTH_ENABLE_LOGGING", "0") == "1":
                from unsloth_zoo.log import logger

                logger.warning(f"Unsloth: {step.__name__} left out: {error}")
    return True
