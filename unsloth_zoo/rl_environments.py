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
    "check_python_modules",
    "check_signal_escape_patterns",
    "create_locked_down_function",
    "execute_with_time_limit",
    "Benchmarker",
    "is_port_open",
    "launch_openenv",
]

import ast
import inspect
import sys
import sysconfig
from pathlib import Path
import functools
import importlib
import types
import __future__
import builtins as _py_builtins
import unicodedata
import os, gc, time, statistics, math, warnings
import collections
import io
import pickle
import itertools
import numpy as np
import signal
import contextlib
from contextlib import contextmanager
from functools import wraps
import threading
import errno
from typing import Callable, TypeVar, Any, Tuple
T = TypeVar("T")


@functools.lru_cache
def _stdlib_names():
    """
    Build a set of canonical stdlib top-level module/package names.
    Uses sys.stdlib_module_names when available (3.10+), with a
    filesystem fallback for older versions/edge cases.
    """
    names = {m.lower() for m in getattr(sys, "stdlib_module_names", set())}
    names |= {m.lower() for m in sys.builtin_module_names}
    names.add("__future__") # special-case

    # Fallback/augmentation: scan the stdlib directory
    try:
        stdlib_dir = Path(sysconfig.get_path("stdlib"))
        if stdlib_dir.exists():
            for p in stdlib_dir.iterdir():
                if p.name == "site-packages":
                    continue
                if p.suffix == ".py":
                    names.add(p.stem.lower())
                elif p.is_dir() and (p / "__init__.py").exists():
                    names.add(p.name.lower())
    except Exception:
        # conservative fallback; the names set above will still work well
        pass
    return names
pass

def check_python_modules(code: str):
    """
    Checks if function only calls Python standard library functions and nothing more
    Return (ok: bool, details: dict)

    ok == True  -> all absolute imports are from the stdlib.
    ok == False -> details['non_stdlib'] lists offending top-level modules.

    details includes:
      - stdlib: sorted list of stdlib imports found
      - non_stdlib: sorted list of non-stdlib imports found
      - relative_imports: count of relative imports (always allowed here)
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, {
            "error": f"SyntaxError: {e}",
            "stdlib": [],
            "non_stdlib": [],
            "relative_imports": 0,
        }

    abs_imports = set()
    relative_count = 0
    _STDLIB_SET = _stdlib_names()

    class Visitor(ast.NodeVisitor):
        def visit_Import(self, node: ast.Import):
            for alias in node.names:
                abs_imports.add(alias.name.split(".")[0])
        def visit_ImportFrom(self, node: ast.ImportFrom):
            nonlocal relative_count
            if (node.level or 0) > 0:
                relative_count += 1
            else:
                if node.module:
                    abs_imports.add(node.module.split(".")[0])

    Visitor().visit(tree)

    stdlib_found = sorted(m for m in abs_imports if m.lower() in _STDLIB_SET)
    non_stdlib = sorted(m for m in abs_imports if m.lower() not in _STDLIB_SET)

    return len(non_stdlib) == 0, {
        "stdlib": stdlib_found,
        "non_stdlib": non_stdlib,
        "relative_imports": relative_count,
    }
pass


def check_signal_escape_patterns(code: str):
    """
    Check if code contains patterns that could escape signal-based timeouts.

    This performs static analysis (no execution) to detect code patterns that
    could bypass SIGALRM-based timeout enforcement. Use this to decide whether
    to use backend="process" instead of backend="signal".

    Returns (safe: bool, details: dict)

    safe == True  -> no escape patterns detected (signal backend should work).
    safe == False -> escape patterns found (recommend backend="process").

    details includes:
      - signal_tampering: list of signal manipulation patterns found
      - exception_catching: list of exception catching patterns found
      - warnings: list of warning messages

    Signal Tampering Patterns (code can disable/ignore the timeout signal):
    -----------------------------------------------------------------------
    1. signal.signal(SIGALRM, SIG_IGN) - Ignores the alarm signal entirely
       Example that escapes:
           import signal
           signal.signal(signal.SIGALRM, signal.SIG_IGN)
           while True: pass  # Runs forever, timeout never fires

    2. signal.setitimer(ITIMER_REAL, 0) - Disables the timer completely
       Example that escapes:
           import signal
           signal.setitimer(signal.ITIMER_REAL, 0)
           while True: pass  # Timer disabled, runs forever

    3. signal.alarm(0) - Cancels any pending alarm
       Example that escapes:
           import signal
           signal.alarm(0)
           while True: pass  # Alarm cancelled, runs forever

    4. signal.pthread_sigmask(SIG_BLOCK, [SIGALRM]) - Blocks signal delivery
       Example that escapes:
           import signal
           signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGALRM])
           while True: pass  # Signal blocked, runs forever

    Exception Catching Patterns (only dangerous INSIDE A LOOP):
    -----------------------------------------------------------
    The signal backend raises TimeoutError when time expires. If code catches
    this exception INSIDE A LOOP, it can suppress the timeout and continue.

    NOTE: Exception catching OUTSIDE a loop is safe because control returns
    to the caller after the handler. These patterns are only flagged when
    detected inside a while/for loop.

    5. except TimeoutError in loop - Catches and continues looping
       ESCAPES (inside loop):
           while True:
               try:
                   do_work()
               except TimeoutError:
                   pass  # Caught! Loop continues, runs forever

       SAFE (outside loop):
           try:
               do_work()
           except TimeoutError:
               return "default"  # Returns to caller, does NOT escape

    6. except Exception in loop - Catches TimeoutError (inherits from Exception)
       ESCAPES (inside loop):
           while True:
               try:
                   do_work()
               except Exception:
                   pass  # TimeoutError caught, runs forever

    7. except BaseException in loop - Catches everything including TimeoutError

    8. Bare except: in loop - Catches all exceptions
       ESCAPES (inside loop):
           while True:
               try:
                   do_work()
               except:
                   pass  # All exceptions caught, runs forever

    Why use backend="process" instead:
    ----------------------------------
    The process backend runs code in a subprocess and uses SIGKILL to terminate
    it on timeout. SIGKILL cannot be caught, ignored, or blocked by any code,
    making it immune to all escape patterns above.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, {
            "error": f"SyntaxError: {e}",
            "signal_tampering": [],
            "exception_catching": [],
            "warnings": [],
        }

    signal_tampering = []
    exception_catching = []
    warnings = []

    class SignalEscapeVisitor(ast.NodeVisitor):
        def __init__(self):
            self.imports_signal = False
            self.signal_aliases = {"signal"}
            self.loop_depth = 0  # Track if we're inside a loop

        def visit_Import(self, node: ast.Import):
            for alias in node.names:
                if alias.name == "signal":
                    self.imports_signal = True
                    if alias.asname:
                        self.signal_aliases.add(alias.asname)
            self.generic_visit(node)

        def visit_ImportFrom(self, node: ast.ImportFrom):
            if node.module == "signal":
                self.imports_signal = True
                for alias in node.names:
                    if alias.name in ("signal", "SIGALRM", "SIG_IGN", "setitimer",
                                      "ITIMER_REAL", "pthread_sigmask", "SIG_BLOCK", "alarm"):
                        self.signal_aliases.add(alias.asname or alias.name)
            self.generic_visit(node)

        def visit_While(self, node: ast.While):
            self.loop_depth += 1
            self.generic_visit(node)
            self.loop_depth -= 1

        def visit_For(self, node: ast.For):
            self.loop_depth += 1
            self.generic_visit(node)
            self.loop_depth -= 1

        def visit_Call(self, node: ast.Call):
            func = node.func
            func_name = None

            if isinstance(func, ast.Attribute):
                if isinstance(func.value, ast.Name):
                    if func.value.id in self.signal_aliases:
                        func_name = f"signal.{func.attr}"
                elif isinstance(func.value, ast.Attribute):
                    pass
            elif isinstance(func, ast.Name):
                # Direct call like setitimer(...) after from signal import setitimer
                if func.id in ("signal", "setitimer", "alarm", "pthread_sigmask"):
                    func_name = func.id

            if func_name:
                if func_name in ("signal.signal", "signal"):
                    if len(node.args) >= 1:
                        arg0 = node.args[0]
                        if _ast_name_matches(arg0, ("SIGALRM", "signal.SIGALRM")):
                            signal_tampering.append({
                                "type": "signal_handler_override",
                                "line": node.lineno,
                                "description": "Overrides SIGALRM handler",
                            })

                elif func_name in ("signal.setitimer", "setitimer"):
                    if len(node.args) >= 1:
                        arg0 = node.args[0]
                        if _ast_name_matches(arg0, ("ITIMER_REAL", "signal.ITIMER_REAL")):
                            signal_tampering.append({
                                "type": "timer_manipulation",
                                "line": node.lineno,
                                "description": "Manipulates ITIMER_REAL timer",
                            })

                elif func_name in ("signal.alarm", "alarm"):
                    signal_tampering.append({
                        "type": "alarm_manipulation",
                        "line": node.lineno,
                        "description": "Manipulates alarm timer",
                    })

                elif func_name in ("signal.pthread_sigmask", "pthread_sigmask"):
                    signal_tampering.append({
                        "type": "signal_mask",
                        "line": node.lineno,
                        "description": "Modifies signal mask (may block SIGALRM)",
                    })

            self.generic_visit(node)

        def visit_ExceptHandler(self, node: ast.ExceptHandler):
            # Only flag except handlers inside a loop, where they can suppress the timeout; outside a loop the exception propagates after the handler.
            if self.loop_depth == 0:
                self.generic_visit(node)
                return

            if node.type is None:
                exception_catching.append({
                    "type": "bare_except_in_loop",
                    "line": node.lineno,
                    "description": "Bare except in loop catches TimeoutError and continues looping",
                })
            elif isinstance(node.type, ast.Name):
                if node.type.id in ("TimeoutError", "BaseException", "Exception"):
                    exception_catching.append({
                        "type": f"catches_{node.type.id}_in_loop",
                        "line": node.lineno,
                        "description": f"Catches {node.type.id} in loop - may suppress timeout and continue",
                    })
            elif isinstance(node.type, ast.Tuple):
                for elt in node.type.elts:
                    if isinstance(elt, ast.Name):
                        if elt.id in ("TimeoutError", "BaseException", "Exception"):
                            exception_catching.append({
                                "type": f"catches_{elt.id}_in_loop",
                                "line": node.lineno,
                                "description": f"Catches {elt.id} in loop - may suppress timeout and continue",
                            })
            self.generic_visit(node)

    def _ast_name_matches(node, names):
        """Check if an AST node matches any of the given names."""
        if isinstance(node, ast.Name):
            return node.id in names
        elif isinstance(node, ast.Attribute):
            full_name = []
            current = node
            while isinstance(current, ast.Attribute):
                full_name.append(current.attr)
                current = current.value
            if isinstance(current, ast.Name):
                full_name.append(current.id)
            full_name = ".".join(reversed(full_name))
            return full_name in names
        return False

    visitor = SignalEscapeVisitor()
    visitor.visit(tree)

    if visitor.imports_signal and not signal_tampering:
        warnings.append("Code imports 'signal' module - review manually for safety")

    is_safe = len(signal_tampering) == 0 and len(exception_catching) == 0

    return is_safe, {
        "signal_tampering": signal_tampering,
        "exception_catching": exception_catching,
        "warnings": warnings,
    }
pass


def _is_docstring_stmt(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(getattr(node, "value", None), ast.Constant)
        and isinstance(node.value.value, str)
    )
pass

def _is_safe_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    # -1 parses as UnaryOp(Constant); -"a" / -None would raise at definition time.
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float, complex))
    if isinstance(node, ast.Tuple):
        return all(_is_safe_literal(e) for e in node.elts)
    return False
pass

def _ensure_no_calls_in_signature(func: ast.AST, *, require_constant_defaults: bool = True):
    args = func.args
    sig_nodes = []

    for d in args.defaults:
        if require_constant_defaults and not _is_safe_literal(d):
            raise RuntimeError("Only simple literal default argument values are allowed.")
        sig_nodes.append(d)
    for d in args.kw_defaults:
        if d is not None:
            if require_constant_defaults and not _is_safe_literal(d):
                raise RuntimeError("Only simple literal default keyword argument values are allowed.")
            sig_nodes.append(d)

    for group in (
        getattr(args, "posonlyargs", []),
        args.args,
        args.kwonlyargs,
        [args.vararg] if args.vararg else [],
        [args.kwarg] if args.kwarg else [],
    ):
        for a in group:
            if getattr(a, "annotation", None) is not None:
                sig_nodes.append(a.annotation)
    if getattr(func, "returns", None) is not None:
        sig_nodes.append(func.returns)

    for node in sig_nodes:
        for n in ast.walk(node):
            if isinstance(n, ast.Call):
                raise RuntimeError("Function signature contains a call (disallowed).")
            if isinstance(n, (ast.Lambda, ast.Yield, ast.YieldFrom, ast.Await)):
                raise RuntimeError("Function signature contains executable constructs (disallowed).")
pass


def validate_single_function_source(
    source: str,
    *,
    allow_async: bool = False,
    allow_decorators: bool = False,
    allow_nested_defs: bool = False,
    require_constant_defaults: bool = True,
):
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as e:
        raise RuntimeError(f"SyntaxError: {e}") from e

    body = list(tree.body)
    if body and _is_docstring_stmt(body[0]):
        body = body[1:]

    if not body:
        raise RuntimeError("No function found.")
    if len(body) != 1:
        raise RuntimeError("Only a single top-level function is allowed.")

    func = body[0]
    if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise RuntimeError("Top-level node must be a function definition.")
    if isinstance(func, ast.AsyncFunctionDef) and not allow_async:
        raise RuntimeError("Async functions are not allowed.")
    if func.decorator_list and not allow_decorators:
        raise RuntimeError("Decorators are not allowed (they execute at definition time).")

    if not allow_nested_defs:
        for n in ast.walk(func):
            if n is func:
                continue
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                raise RuntimeError("Nested functions/classes are not allowed.")

    _ensure_no_calls_in_signature(func, require_constant_defaults=require_constant_defaults)
    return tree, func
pass


# Excludes os/subprocess/socket/ctypes; string's Formatter.get_field reaches builtins; str.format
# checked in _reject_dunder_access; dataclasses sys.modules lookup fails for synthetic globals.
_SAFE_IMPORT_MODULES = frozenset({
    "abc", "array", "bisect", "cmath", "collections", "collections.abc", "copy",
    "decimal", "enum", "fractions", "functools", "heapq", "itertools", "math",
    "numbers", "operator", "random", "re", "statistics", "textwrap", "time",
    "typing", "unicodedata",
})

# Denied per member, module kept: operator.attrgetter walks dunders from a string; functools wraps/update_wrapper copy
# assigned names like __globals__; get_type_hints and ForwardRef/evaluate_forward_ref run strings (denied on all
# versions); clock_settime and enum.global_enum mutate host state; enum.pickle_by_enum_name returns the real getattr.
_DENIED_MODULE_ATTRS = frozenset({
    "functools.update_wrapper",
    "functools.wraps",
    "time.clock_settime",
    "time.clock_settime_ns",
    "enum.global_enum",
    "enum.pickle_by_enum_name",
    "operator.attrgetter",
    "operator.methodcaller",
    "typing.ForwardRef",
    "typing.evaluate_forward_ref",
    "typing.get_type_hints",
    # register() runs get_type_hints on string annotations.
    "functools.singledispatch",
    "functools.singledispatchmethod",
})

# `case int(x)` binds the subject; other positional patterns getattr __match_args__ names.
_SELF_MATCHING_TYPES = frozenset({
    "bool", "bytearray", "bytes", "dict", "float", "frozenset", "int", "list",
    "set", "str", "tuple",
})

# Interpreter walks reach real builtins unseen by checks; indexing __import__ restores them.
_DENIED_ATTR_NAMES = frozenset({
    "ag_await", "ag_code", "ag_frame",
    "cr_await", "cr_code", "cr_frame", "cr_origin",
    "f_back", "f_builtins", "f_code", "f_globals", "f_lasti", "f_lineno",
    "f_locals", "f_trace",
    "gi_code", "gi_frame", "gi_running", "gi_yieldfrom",
    "tb_frame", "tb_lasti", "tb_lineno", "tb_next",
    # ABCMeta.register adds a virtual subclass to a host ABC (collections.abc.Sequence, numbers.Number) for the whole process.
    "register",
})
# 3.14 ForwardRef.evaluate runs its string with the real builtins; denied only where it exists.
if sys.version_info >= (3, 14):
    _DENIED_ATTR_NAMES = _DENIED_ATTR_NAMES | {"evaluate"}

# Def names escape the Name/Attribute walk; __setattr__/__getattr__ would hook copy helpers.
_ALLOWED_DUNDER_DEFS = frozenset({
    "__abs__", "__add__", "__bool__", "__call__", "__contains__", "__enter__",
    "__eq__", "__exit__", "__float__", "__floordiv__", "__ge__", "__getitem__",
    "__gt__", "__hash__", "__index__", "__init__", "__int__", "__iter__",
    "__le__", "__len__", "__lt__", "__mod__", "__mul__", "__ne__", "__neg__",
    "__next__", "__pos__", "__pow__", "__repr__", "__round__", "__setitem__",
    "__str__", "__sub__", "__truediv__",
})


class _SafeModule:
    """
    Facade over an allowlisted module.

    Returning the real module is not enough: modules re-export other modules,
    and `random._os` / `typing.sys` lead straight back to the capabilities the
    allowlist removes. Denies private names, and nested modules unless their
    dotted name is allowlisted too.
    """
    __slots__ = ("_module", "_name")

    def __init__(self, module, name):
        object.__setattr__(self, "_module", module)
        object.__setattr__(self, "_name", name)

    def __getattr__(self, attr):
        if attr.startswith("_"):
            raise AttributeError(
                f"Access to '{self._name}.{attr}' is not allowed in generated code."
            )
        if f"{self._name}.{attr}" in _DENIED_MODULE_ATTRS:
            raise AttributeError(
                f"Access to '{self._name}.{attr}' is not allowed in generated code."
            )
        value = getattr(self._module, attr)
        if isinstance(value, types.ModuleType):
            dotted = f"{self._name}.{attr}"
            if dotted not in _SAFE_IMPORT_MODULES:
                raise AttributeError(
                    f"Access to module '{dotted}' is not allowed in generated code."
                )
            return _SafeModule(value, dotted)
        # Registries are host state (`copy.dispatch_table[cls] = f` rewires every copy.copy): read-only view.
        if type(value) is dict:
            return types.MappingProxyType(value)
        if type(value) in (list, set, bytearray):
            return {list: tuple, set: frozenset, bytearray: bytes}[type(value)](value)
        return value

    def __repr__(self):
        return f"<safe module '{self._name}'>"
pass


def _safe_import(name, globals = None, locals = None, fromlist = (), level = 0):
    """
    __import__ replacement for generated code: only _SAFE_IMPORT_MODULES
    resolve, and always behind a _SafeModule facade.

    Dotted names reach here in full (`import collections.abc` passes
    "collections.abc"), so allowlist membership is checked on the whole name.
    """
    if level != 0:
        raise ImportError("Relative imports are not allowed in generated code.")
    if name not in _SAFE_IMPORT_MODULES:
        raise ImportError(f"Import of '{name}' is not allowed in generated code.")
    if fromlist:
        return _SafeModule(importlib.import_module(name), name)
    # A bare `import a.b` binds `a`, so hand back the root; the facade re-checks `a.b` when the attribute is reached.
    root = name.split(".")[0]
    importlib.import_module(name)
    return _SafeModule(importlib.import_module(root), root)
pass


def _allowlist_builtins():
    """
    Safe builtins for generated code: enough for the list/numeric/sorting work
    the RL prompts ask for, minus every capability primitive (open, eval, exec,
    compile, input, getattr, globals, vars, breakpoint, and __import__ except
    the shim above).
    """
    names = (
        "abs", "all", "any", "ascii", "bin", "bool", "bytes", "callable", "chr",
        "complex", "dict", "divmod", "enumerate", "filter", "float", "format",
        "frozenset", "hash", "hex", "id", "int", "isinstance", "issubclass",
        "iter", "len", "list", "map", "max", "min", "next", "oct", "ord", "pow",
        "print", "range", "repr", "reversed", "round", "set", "slice", "sorted",
        "str", "sum", "tuple", "type", "zip",
        # hasattr is yes/no only; object/super expose nothing new without a rejected dunder.
        "bytearray", "classmethod", "hasattr", "object", "property",
        "staticmethod", "super",
        # Generated code routinely uses try/except.
        "ArithmeticError", "AssertionError", "AttributeError", "BaseException",
        "Exception", "FloatingPointError", "IndexError", "KeyError",
        "MemoryError", "NotImplementedError", "OverflowError", "RecursionError",
        "RuntimeError", "StopIteration", "TypeError", "ValueError",
        "ZeroDivisionError",
    )
    exposed = {name: getattr(_py_builtins, name) for name in names}
    # Comparison/arithmetic dunders return NotImplemented: a reachable value, not a capability.
    exposed["NotImplemented"] = _py_builtins.NotImplemented
    # Required for `class` statements.
    exposed["__build_class__"] = _py_builtins.__build_class__
    exposed["__name__"] = "__user_code__"
    exposed["__import__"] = _safe_import
    exposed[_ATTR_TARGET_GUARD] = _attr_target_guard
    return exposed
pass


# Allowlisted modules expose real classes; type(x) reaches any host class, so `Counter.most_common =
# f` would rewrite the host class for later evaluations and reward code; _guard_attribute_targets
# refuses stores on classes generated code did not define (instances stay assignable).
_ATTR_TARGET_GUARD = "__unsloth_attr_target__"


def _is_host_class(cls):
    # Host classes: published under their qualname; generated classes stay assignable.
    if getattr(cls, "__module__", None) == "__user_code__":
        return False
    target = sys.modules.get(getattr(cls, "__module__", None) or "")
    try:
        for part in cls.__qualname__.split("."):
            target = getattr(target, part)
    except AttributeError:
        return False
    return target is cls
pass


def _attr_target_guard(obj):
    if isinstance(obj, type) and _is_host_class(obj):
        raise AttributeError(
            f"Assigning attributes on '{getattr(obj, '__qualname__', obj)}' is not allowed in generated code."
        )
    return obj
pass


class _GuardAttributeTargets(ast.NodeTransformer):
    # `X.a = v` becomes `guard(X).a = v`; X is evaluated once, in order, in every target form.
    def visit_Attribute(self, node):
        self.generic_visit(node)
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            node.value = ast.copy_location(
                ast.Call(
                    func = ast.Name(id = _ATTR_TARGET_GUARD, ctx = ast.Load()),
                    args = [node.value],
                    keywords = [],
                ),
                node.value,
            )
        return node
pass


def _bound_identifiers(tree):
    # Every identifier a strategy can bind besides plain Names (which _reject_dunder_access already checks).
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            yield node.arg
        elif isinstance(node, ast.alias):
            yield node.asname or node.name.split(".")[0]
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            yield from node.names
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler)):
            yield getattr(node, "name", None)
        else:
            for field in ("name", "rest"):  # MatchAs / MatchStar / MatchMapping (3.10+)
                if type(node).__name__.startswith("Match"):
                    yield getattr(node, field, None)
pass


def _guard_attribute_targets(tree):
    # The guard is found by name lookup, so the strategy must not be able to bind that name anywhere.
    if _ATTR_TARGET_GUARD in set(_bound_identifiers(tree)):
        raise RuntimeError(f"Name '{_ATTR_TARGET_GUARD}' is not allowed in generated code.")
    return ast.fix_missing_locations(_GuardAttributeTargets().visit(tree))
pass


# ast.Match* nodes are missing before 3.10 and this module imports on 3.9; an empty tuple makes the isinstance check false.
_MATCH_CLASS_NODES = tuple(
    node for node in (getattr(ast, "MatchClass", None),) if node is not None
)


def _annotation_nodes(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        arguments = node.args
        params = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                  arguments.vararg, arguments.kwarg]
        yield from (p.annotation for p in params if p is not None and p.annotation is not None)
        if node.returns is not None:
            yield node.returns
    elif isinstance(node, ast.AnnAssign):
        yield node.annotation


_TYPING_MODULES = frozenset({"typing", "typing_extensions"})


# Missing on older Pythons (match 3.10+, PEP 695 3.12+): an empty tuple matches nothing.
def _ast_nodes(*names):
    return tuple(node for node in (getattr(ast, name, None) for name in names) if node is not None)


_NAMED_BINDING_NODES = _ast_nodes("MatchAs", "MatchStar", "TypeVar", "ParamSpec", "TypeVarTuple")
_MATCH_MAPPING_NODES = _ast_nodes("MatchMapping")


def _bound_names(tree):
    # Bound names, plus the Literal / typing names only real typing imports bind.
    bound, literal_names, typing_names = set(), {"Literal"}, set(_TYPING_MODULES)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) or (
            _NAMED_BINDING_NODES and isinstance(node, _NAMED_BINDING_NODES)
        ):
            if node.name:
                bound.add(node.name)
        elif _MATCH_MAPPING_NODES and isinstance(node, _MATCH_MAPPING_NODES):
            if node.rest:
                bound.add(node.rest)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _TYPING_MODULES:
                    typing_names.add(alias.asname or alias.name)
                else:
                    bound.add(alias.asname or alias.name.partition(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if node.module in _TYPING_MODULES and alias.name == "Literal":
                    literal_names.add(alias.asname or alias.name)
                else:
                    bound.add(alias.asname or alias.name)
    return bound, literal_names - bound, typing_names - bound


# Quoted names that resolve to a real builtin or module the code could not name itself.
_UNSAFE_FORWARD_REFS = frozenset(dir(_py_builtins)) | frozenset(
    getattr(sys, "stdlib_module_names", ())
) | frozenset(sys.builtin_module_names) | frozenset(
    name.partition(".")[0] for name in list(sys.modules)
)


def _is_plain_forward_ref(value):
    # One name lookup, never code; NFKC first, as the compiler folds "ｅｖａｌ" to "eval".
    value = unicodedata.normalize("NFKC", value)
    return (
        value.isidentifier() and not value.startswith("_")
        and value not in _UNSAFE_FORWARD_REFS
    )


def _annotation_strings(annotation, literal_names, typing_names):
    # Literal["W"] values and plain forward refs ("Matrix") are never run as code.
    stack = [annotation]
    while stack:
        sub = stack.pop()
        if isinstance(sub, ast.Subscript) and (
            (isinstance(sub.value, ast.Name) and sub.value.id in literal_names)
            or (isinstance(sub.value, ast.Attribute) and sub.value.attr == "Literal"
                and isinstance(sub.value.value, ast.Name)
                and sub.value.value.id in typing_names)
        ):
            # Only the Literal's own string values are exempt; anything nested is still scanned.
            values = sub.slice.elts if isinstance(sub.slice, ast.Tuple) else [sub.slice]
            stack.extend(
                v for v in values if not (isinstance(v, ast.Constant) and isinstance(v.value, str))
            )
            continue
        if (
            isinstance(sub, ast.Constant) and isinstance(sub.value, str)
            and not _is_plain_forward_ref(sub.value)
        ):
            yield sub
        stack.extend(ast.iter_child_nodes(sub))


_FORMAT_METHODS = frozenset({"format", "format_map"})


def _format_fields_are_safe(text, depth = 0):
    # str.format resolves `.name` / `[key]` fields via getattr / getitem, unseen by the Attribute check.
    import _string
    if depth > 2:
        return False
    try:
        for _, field, spec, _ in _string.formatter_parser(text):
            if field is not None:
                _, rest = _string.formatter_field_name_split(field)
                for _, name in rest:
                    if isinstance(name, str) and (
                        name.startswith("_") or name in _DENIED_ATTR_NAMES
                    ):
                        return False
            if spec and not _format_fields_are_safe(spec, depth + 1):
                return False
    except ValueError:
        return False
    return True


def _reject_dunder_access(tree):
    """
    Restricted builtins alone do not stop `().__class__.__bases__[0].__subclasses__()`,
    which walks from any literal to already-imported classes (subprocess.Popen
    included) using only attribute access. Generated code has no reason to touch
    dunders, so refuse them outright.
    """
    bindings = None
    for node in ast.walk(tree):
        # Definition names are plain strings on the node, invisible to the Name and Attribute checks below, so they get their own fail-closed rule.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name.startswith("__") and node.name not in _ALLOWED_DUNDER_DEFS:
                raise RuntimeError(
                    f"Defining '{node.name}' is not allowed in generated code."
                )
        # Attributes starting with one underscore are refused: private ones reach modules and internals (random._os, ABCMeta._abc_impl).
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise RuntimeError(
                f"Attribute '{node.attr}' is not allowed in generated code."
            )
        if isinstance(node, ast.Attribute) and node.attr in _DENIED_ATTR_NAMES:
            raise RuntimeError(
                f"Attribute '{node.attr}' is not allowed in generated code."
            )
        # Only a literal template can be checked; refuse `.format` on anything else.
        if isinstance(node, ast.Attribute) and node.attr in _FORMAT_METHODS:
            template = node.value
            if not (
                isinstance(template, ast.Constant) and isinstance(template.value, str)
                and _format_fields_are_safe(template.value)
            ):
                raise RuntimeError(
                    f"'.{node.attr}' is only allowed on a string literal without "
                    "private or dunder fields in generated code."
                )
        # Annotations are strings here; anything evaluating them runs text the walk saw as a literal.
        for annotation in _annotation_nodes(node):
            if bindings is None:
                bindings = _bound_names(tree)
            for _ in _annotation_strings(annotation, *bindings[1:]):
                raise RuntimeError(
                    "String annotations are not allowed in generated code."
                )
        # Names starting with two underscores are refused; a bare _ or _total local is ordinary and reaches nothing on its own.
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise RuntimeError(
                f"Name '{node.id}' is not allowed in generated code."
            )
        # kwd_attrs reads an attribute with no Attribute node; the Name rule refuses it.
        if _MATCH_CLASS_NODES and isinstance(node, _MATCH_CLASS_NODES):
            if node.patterns and bindings is None:
                bindings = _bound_names(tree)
            # A rebound `int = K` is no longer the builtin, so it gets no exemption.
            if node.patterns and not (
                isinstance(node.cls, ast.Name) and node.cls.id in _SELF_MATCHING_TYPES
                and node.cls.id not in bindings[0]
            ):
                raise RuntimeError(
                    "Positional class patterns are only allowed on builtin types in generated code."
                )
            for attr in (node.kwd_attrs or []):
                if attr.startswith("_") or attr in _DENIED_ATTR_NAMES or attr in _FORMAT_METHODS:
                    raise RuntimeError(
                        f"Attribute '{attr}' is not allowed in generated code."
                    )
pass


def load_single_function(
    source: str,
    *,
    allow_async: bool = True,
    allow_decorators: bool = True,
    allow_nested_defs: bool = True,
    require_constant_defaults: bool = True,
    builtins_policy: str = "full",  # "full" or "allowlist"
):
    """
    builtins_policy:
      - "full": expose the standard Python builtins (what you asked for).
      - "allowlist": expose a small safe subset (shown below).
    """
    tree, func_node = validate_single_function_source(
        source,
        allow_async = allow_async,
        allow_decorators = allow_decorators,
        allow_nested_defs = allow_nested_defs,
        require_constant_defaults = require_constant_defaults,
    )

    if builtins_policy == "full":
        exposed_builtins = _py_builtins.__dict__
    elif builtins_policy == "allowlist":
        exposed_builtins = _allowlist_builtins()
        # Only meaningful alongside the restricted builtins above.
        _reject_dunder_access(tree)
        tree = _guard_attribute_targets(tree)
    else:
        raise ValueError("builtins_policy must be 'full' or 'allowlist'")

    glob = {"__builtins__": exposed_builtins}
    loc = {}

    try:
        code = compile(
            tree,
            filename = "<user_code>",
            mode = "exec",
            flags = __future__.annotations.compiler_flag, # annotations become strings
            dont_inherit = True,
        )
        exec(code, glob, loc)
    except Exception as e:
        raise RuntimeError(f"Failed while defining the function: {e}") from e

    fn = loc.get(func_node.name) or glob.get(func_node.name)
    if not isinstance(fn, types.FunctionType):
        raise RuntimeError("Compiled object is not a function.")
    return fn
pass

def create_locked_down_function(function, *, builtins_policy: str = "allowlist"):
    """
    Creates a singular Python function which disallows globals.

    Defaults to builtins_policy = "allowlist": generated code cannot reach
    __import__ / open / eval / exec / compile, import outside
    _SAFE_IMPORT_MODULES, or walk dunder attributes. Pass "full" for the old
    permissive behaviour.

    Defence in depth, not a real sandbox. It does not bound CPU or recursion, and
    memory only when run in a child with memory_limit_mb / UNSLOTH_RL_REWARD_MAX_MEMORY_MB
    set (see execute_with_time_limit). Run genuinely untrusted code in a container.
    """
    f = load_single_function(function, builtins_policy = builtins_policy)
    # An empty dict is not enough: CPython injects the real builtins module into any globals without a __builtins__ key, undoing the policy.
    exposed_builtins = (
        _py_builtins.__dict__ if builtins_policy == "full" else _allowlist_builtins()
    )
    locked = types.FunctionType(
        f.__code__,
        {"__builtins__": exposed_builtins},
        f.__name__,
        f.__defaults__,
        f.__closure__,
    )
    # Assigned because the constructor's kwdefaults parameter is recent, though __kwdefaults__ is writable on all
    # supported versions; without it, def f(x, *, k = 1) loses k and raises TypeError.
    locked.__kwdefaults__ = f.__kwdefaults__
    # Full builtins can reach signal itself, so only a separate process bounds them.
    if builtins_policy == "full" or _catches_everything(ast.parse(function)):
        # The id keeps each instance's globals separate in the helper, as they are in-process.
        locked._unsloth_catch_all = (function, builtins_policy, next(_catch_all_ids))
    return locked
pass


def _retry_eintr(func, *args):
    while True:
        try:
            return func(*args)
        except OSError as e:
            if getattr(e, "errno", None) == errno.EINTR:
                continue
            raise
pass

# Raising in these frames would skip time_limit's teardown.
_CONTEXTMANAGER_FRAMES = frozenset((
    contextlib._GeneratorContextManager.__enter__.__code__,
    contextlib._GeneratorContextManager.__exit__.__code__,
))
# After the deadline SIGALRM re-fires at this period until the body unwinds.
_TIME_LIMIT_REFIRE_S = 0.01
# Cleanup still unwinding the first timeout gets this long before re-fires raise.
_TIME_LIMIT_CLEANUP_GRACE_S = 1.0

class _TimeLimitExceeded(BaseException):
    # Re-fires raise this so `except Exception` cannot catch it; time_limit converts it.
    pass

def _timeout_unwinding():
    # A timeout still unwinding through finally / except / __exit__: let that cleanup run.
    exc = sys.exc_info()[1]
    for _ in range(32):
        if exc is None:
            return False
        if isinstance(exc, (TimeoutError, _TimeLimitExceeded)):
            return True
        exc = exc.__context__
    return False

@contextmanager
def time_limit(seconds: float, *, strict: bool = True, leeway: float = 0.05):
    """
    Enforce a wall-clock time limit using SIGALRM/ITIMER_REAL.

    - Earliest deadline wins (respects any currently armed ITIMER_REAL).
    - EINTR-safe setup/teardown; resists Ctrl+C during cleanup.
    - strict=True: 'fail-closed' — if body returns after the deadline and the
      SIGALRM handler didn't get to run, raise TimeoutError on exit anyway.
    - Unix-like OS, main thread only. Process-wide SIGALRM: not composable with other users.
    """
    if seconds <= 0:
        raise ValueError("seconds must be > 0")
    if not hasattr(signal, "setitimer"):
        raise NotImplementedError("time_limit requires Unix setitimer/SIGALRM support")
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("time_limit must be used from the main thread")

    start = time.monotonic()
    deadline_at = start + seconds

    old_handler = signal.getsignal(signal.SIGALRM)
    prev_remaining, prev_interval = signal.getitimer(signal.ITIMER_REAL)

    # Always respect any already-armed timer: take the earlier deadline.
    deadline = seconds if prev_remaining <= 0.0 else min(seconds, prev_remaining)

    fired = False  # set by our handler
    fired_at = 0.0
    stopping = False

    def _handler(signum, frame):
        nonlocal fired, fired_at
        if stopping:
            return
        # Re-fire until the body unwinds: a one-shot alarm is lost once generated code swallows it.
        signal.setitimer(signal.ITIMER_REAL, _TIME_LIMIT_REFIRE_S)
        if frame is not None and frame.f_code in _CONTEXTMANAGER_FRAMES:
            return
        if fired:
            if _timeout_unwinding() and time.monotonic() - fired_at < _TIME_LIMIT_CLEANUP_GRACE_S:
                return
            raise _TimeLimitExceeded()
        fired = True
        fired_at = time.monotonic()
        raise TimeoutError(f"Timed out after {deadline:g}s")

    setattr(_handler, "__time_limit_handler__", True)

    _retry_eintr(signal.signal, signal.SIGALRM, _handler)
    try:
        # Ensure blocking syscalls are interrupted (avoid SA_RESTART)
        try:
            signal.siginterrupt(signal.SIGALRM, True)
        except (AttributeError, OSError):
            pass

        _retry_eintr(signal.setitimer, signal.ITIMER_REAL, deadline)
        yield
    except _TimeLimitExceeded:
        raise TimeoutError(f"Timed out after {deadline:g}s") from None
    finally:
        stopping = True
        # Make teardown atomic wrt SIGINT and robust to EINTR
        old_sigint = signal.getsignal(signal.SIGINT)
        try:
            _retry_eintr(signal.signal, signal.SIGINT, signal.SIG_IGN)
            try:
                _retry_eintr(signal.setitimer, signal.ITIMER_REAL, 0.0)  # cancel ours
            finally:
                _retry_eintr(signal.signal, signal.SIGALRM, old_handler)

            if prev_remaining != 0.0 or prev_interval != 0.0:
                elapsed = max(time.monotonic() - start, 0.0)
                remaining = max(prev_remaining - elapsed, 0.0)
                _retry_eintr(signal.setitimer, signal.ITIMER_REAL, remaining, prev_interval)
        finally:
            _retry_eintr(signal.signal, signal.SIGINT, old_sigint)

        # ---- Fail-closed check (only if no TimeoutError was raised inside) ----
        if strict and not fired:
            now = time.monotonic()
            if now > deadline_at + leeway:
                # Wall time was exceeded but the handler never ran, typically because the body spent a long time in non-cooperative C code.
                raise TimeoutError(
                    f"Exceeded time limit ({seconds:g}s) without interrupt; "
                    f"elapsed ≈ {now - start:.3f}s. "
                    "The protected code likely blocked in a C extension or another SIGALRM user clobbered the timer."
                )
pass

import multiprocessing as mp
from multiprocessing import util as mp_util
import traceback

class RemoteTracebackError(RuntimeError):
    pass

_MEMORY_LIMIT_ENV = "UNSLOTH_RL_REWARD_MAX_MEMORY_MB"
_memory_limit_warned = False

def _resolve_memory_limit(memory_limit_mb = None):
    """Bytes a reward child may allocate, from the argument or UNSLOTH_RL_REWARD_MAX_MEMORY_MB; None = unbounded."""
    if memory_limit_mb is None:
        value = os.environ.get(_MEMORY_LIMIT_ENV, "").strip()
        if not value:
            return None
        try:
            memory_limit_mb = float(value)
        except ValueError:
            raise ValueError(f"Unsloth: {_MEMORY_LIMIT_ENV} must be a number of MiB, got {value!r}")
    if not math.isfinite(memory_limit_mb):
        raise ValueError(f"Unsloth: the reward memory limit must be a finite number of MiB, got {memory_limit_mb!r}")
    if memory_limit_mb <= 0:
        return None
    if not sys.platform.startswith("linux"):
        global _memory_limit_warned
        if not _memory_limit_warned:
            _memory_limit_warned = True
            warnings.warn("Unsloth: the RL reward memory limit is Linux only and is ignored on " + sys.platform, stacklevel = 3)
    return int(memory_limit_mb * 1024 * 1024)
pass

def _data_segment_bytes():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmData:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0
pass

def _apply_memory_limit(limit_bytes):
    """
    Caps new private memory in this (child) process at limit_bytes on top of what it already maps.

    RLIMIT_DATA, not RLIMIT_AS: a child forked from a CUDA trainer inherits a huge virtual address space,
    so an address space cap fails at once. Since Linux 4.7 RLIMIT_DATA also counts anonymous mmaps, which
    is where large Python and numpy allocations go, and a refused allocation raises MemoryError.
    The budget is relative because a forked child already holds the trainer's heap. Linux only.
    """
    if not limit_bytes or not sys.platform.startswith("linux"):
        return False
    try:
        import resource
        cap = _data_segment_bytes() + limit_bytes
        _, hard = resource.getrlimit(resource.RLIMIT_DATA)
        if hard != resource.RLIM_INFINITY:
            cap = min(cap, hard)
        # The hard limit too, so the reward cannot raise it back.
        resource.setrlimit(resource.RLIMIT_DATA, (cap, cap))
        return True
    except (ImportError, OSError, ValueError):
        return False
pass

# Module level, not nested: spawn and forkserver pickle the process target.
def _subprocess_child(entry_conn, f, a, kw, memory_limit = None):
    try:
        _apply_memory_limit(memory_limit)
        res = f(*a, **(kw or {}))
        entry_conn.send(("ok", res))
    except BaseException as e:
        entry_conn.send(("err", (e.__class__.__name__, str(e), traceback.format_exc())))
    finally:
        try:
            entry_conn.close()
        except Exception:
            pass
pass

def _run_in_subprocess(func, seconds, args, kwargs, *, start_method="spawn", kill_grace=1.0, memory_limit=None):
    ctx = mp.get_context(start_method)
    parent_conn, child_conn = ctx.Pipe(duplex=False)

    generated = any(_is_generated_code(v) for v in (func, *args, *(kwargs or {}).values()))
    proc = ctx.Process(target=_subprocess_child, args=(child_conn, func, args, kwargs, memory_limit))
    proc.daemon = False
    proc.start()
    child_conn.close()

    try:
        if parent_conn.poll(seconds):
            try:
                data = parent_conn.recv_bytes()
            except EOFError:
                # The child died without replying (killed, or out of memory while replying).
                proc.join(kill_grace)
                raise RemoteTracebackError(f"Child process exited with code {proc.exitcode} before replying")
            # Alive after replying means stuck past the deadline (e.g. an exit finalizer): kill it.
            proc.join(kill_grace)
            if proc.is_alive():
                proc.kill()
                proc.join()
            # Generated replies use the restricted unpickler: a generated __reduce__ would run here past the deadline.
            kind, payload = (_result_loads if generated else pickle.loads)(data)
            if kind == "ok":
                return payload
            else:
                name, msg, tb = payload
                raise RemoteTracebackError(f"{name}: {msg}\nRemote traceback:\n{tb}")
        else:
            proc.terminate()
            proc.join(kill_grace)
            if proc.is_alive():
                try:
                    proc.kill()  # POSIX+Py3.7+, Windows uses TerminateProcess under the hood
                finally:
                    proc.join()
            raise TimeoutError(f"Timed out after {seconds:g}s")
    except KeyboardInterrupt:
        # Ensure no orphan on Ctrl+C
        try:
            proc.terminate()
            proc.join(kill_grace)
            if proc.is_alive():
                proc.kill()
                proc.join()
        finally:
            raise
    finally:
        try:
            parent_conn.close()
        except Exception:
            pass
pass

_VALID_START_METHODS = frozenset({"fork", "spawn", "forkserver"})

# Handler names that provably cannot catch the re-fires' BaseException subclass.
_NARROW_EXCEPTIONS = frozenset(
    name for name, value in vars(_py_builtins).items()
    if isinstance(value, type) and issubclass(value, Exception)
)

def _catches_everything(tree):
    bound = _bound_names(tree)[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            names = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
            if not all(isinstance(n, ast.Name) and n.id in _NARROW_EXCEPTIONS and n.id not in bound for n in names):
                return True
        elif isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
            if node.finalbody:  # can return / continue, or raise something an outer handler eats
                return True
        elif isinstance(node, (ast.With, ast.AsyncWith)):  # __exit__ can return True, even one built by type()
            return True
    return False
pass

# A fresh interpreter, not a fork: forking a process that holds a model is slow and pins its pages.
_CATCH_ALL_HELPER = """
import sys
# `-c` puts the working directory first on sys.path (Python < 3.11 has no -P); the helper needs only the stdlib, numpy
# and this file, so drop it before any import: a pickle.py in a shared cwd such as /tmp must not run here.
if not getattr(sys.flags, "safe_path", False) and sys.path and sys.path[0] in ("", "."):
    del sys.path[0]
import importlib.util
from multiprocessing.connection import Connection
spec = importlib.util.spec_from_file_location("_unsloth_rl_sandbox", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module._catch_all_helper_main(
    Connection(int(sys.argv[2]), writable = False), Connection(int(sys.argv[3]), readable = False),
    memory_limit = int(sys.argv[4]) if len(sys.argv) > 4 else 0,
)
"""

_catch_all_ids = itertools.count()
_DEFERRED_BODY = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR

def _runs_in_helper(value):
    # Async and generator functions return an object without running their body, so they stay in-process.
    return (
        getattr(value, "_unsloth_catch_all", None) is not None
        and not (value.__code__.co_flags & _DEFERRED_BODY)
    )
pass

# (process, request conn, reply conn, owner pid, memory limit); replaced only after a timeout kills it.
_catch_all_helper = None
_KEEP_LIMIT = object()
# Last limit a caller asked for, so a restart after the helper dies keeps it.
_catch_all_limit = _KEEP_LIMIT

# The helper can write any bytes to the reply pipe: rebuild only plain data (pickle's "Restricting Globals").
_INERT_GLOBALS = _NARROW_EXCEPTIONS | {"complex", "set", "frozenset", "bytearray", "range", "slice"}

class _InertUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "builtins" and name in _INERT_GLOBALS:
            return getattr(_py_builtins, name)
        raise pickle.UnpicklingError(f"Unsloth: strategy helper replied with {module}.{name}")
pass

def _inert_loads(data):
    return _InertUnpickler(io.BytesIO(data)).load()
pass

def _send_inert(conn, reply):
    try:
        data = pickle.dumps(reply)
        _inert_loads(data)
    except Exception as e:
        data = pickle.dumps((False, RuntimeError(
            f"Unsloth: a strategy may only return or raise plain data and builtin exceptions: {e!r}"
        )))
    conn.send_bytes(data)
pass

def _catch_all_helper_main(requests_conn, replies_conn, memory_limit = 0):
    _apply_memory_limit(memory_limit)  # after the imports, so they do not count against the budget
    _send_inert(replies_conn, None)  # ready: imports done, so the first call is not charged for them
    compiled = collections.OrderedDict()
    while True:
        try:
            (source, policy, key), args, kwargs = requests_conn.recv()
        except (EOFError, OSError):
            return
        try:
            fn = compiled.get(key)
            if fn is None:
                if len(compiled) >= 256:
                    compiled.popitem(last = False)
                fn = compiled[key] = create_locked_down_function(source, builtins_policy = policy)
            else:
                compiled.move_to_end(key)
            reply = (True, fn(*args, **kwargs))
        except BaseException as e:
            reply = (False, e)
        _send_inert(replies_conn, reply)
pass

def _stop_catch_all_helper():
    global _catch_all_helper
    helper, _catch_all_helper = _catch_all_helper, None
    if helper is None or helper[3] != os.getpid():
        return
    process, requests_conn, replies_conn = helper[:3]
    process.kill()
    process.wait()
    requests_conn.close()
    replies_conn.close()
pass

def _ensure_catch_all_helper(memory_limit = _KEEP_LIMIT):
    global _catch_all_helper, _catch_all_limit
    helper = _catch_all_helper
    if memory_limit is _KEEP_LIMIT:
        # A restart keeps the last requested limit; a first start reads the environment.
        memory_limit = _catch_all_limit if _catch_all_limit is not _KEEP_LIMIT else _resolve_memory_limit()
    _catch_all_limit = memory_limit
    if (
        helper is not None and helper[3] == os.getpid() and helper[0].poll() is None
        and helper[4] == memory_limit
    ):
        return True
    _stop_catch_all_helper()
    from multiprocessing.connection import Connection
    request_r, request_w = os.pipe()
    reply_r, reply_w = os.pipe()
    try:
        process = subprocess.Popen(
            [
                sys.executable, "-c", _CATCH_ALL_HELPER, os.path.abspath(__file__), str(request_r), str(reply_w),
                str(memory_limit or 0),
            ],
            pass_fds = (request_r, reply_w), stdin = subprocess.DEVNULL,
        )
    except (OSError, ValueError):  # ValueError: pass_fds on Windows
        for fd in (request_r, request_w, reply_r, reply_w):
            os.close(fd)
        return False
    os.close(request_r)
    os.close(reply_w)
    _catch_all_helper = (
        process, Connection(request_w, readable = False), Connection(reply_r, writable = False), os.getpid(),
        memory_limit,
    )
    try:
        if _catch_all_helper[2].poll(60):
            _inert_loads(_catch_all_helper[2].recv_bytes())
            return True
    except (EOFError, OSError, pickle.UnpicklingError):
        pass
    _stop_catch_all_helper()
    return False
pass

def _call_in_catch_all_helper(fn, deadline, seconds, args, kwargs):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"Timed out after {seconds:g}s")
    try:
        if not _ensure_catch_all_helper():
            raise RuntimeError("Unsloth: could not restart the strategy helper process")
        requests_conn, replies_conn = _catch_all_helper[1:3]
        requests_conn.send((fn._unsloth_catch_all, args, kwargs))
        if not replies_conn.poll(max(deadline - time.monotonic(), 0.0)):
            raise TimeoutError(f"Timed out after {seconds:g}s")
        ok, value = _inert_loads(replies_conn.recv_bytes())
    except BaseException:
        # Interrupted mid-call, its next reply would answer the wrong request.
        _stop_catch_all_helper()
        raise
    if not ok:
        raise value
    return value
pass

def _is_generated_code(value):
    return isinstance(value, types.FunctionType) and value.__code__.co_filename == "<user_code>"
pass

_RESULT_GLOBALS = frozenset(
    [("builtins", name) for name in _INERT_GLOBALS | {"bool", "bytes", "dict", "float", "int", "list", "str", "tuple"}]
    + [(module, name) for module in ("numpy.core.multiarray", "numpy._core.multiarray") for name in ("_reconstruct", "scalar")]
    # Protocol 5 (Python 3.14 default) rebuilds contiguous arrays with _frombuffer.
    + [(module, "_frombuffer") for module in ("numpy.core.numeric", "numpy._core.numeric")]
    + [("numpy", "ndarray"), ("numpy", "dtype")]
    + [("collections", name) for name in ("Counter", "OrderedDict", "defaultdict", "deque")]
)

class _ResultUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _RESULT_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Unsloth: a function given generated code may only return plain data, numpy arrays and "
            f"builtin exceptions from the process backend, not {module}.{name}"
        )
pass

def _result_loads(data):
    return _ResultUnpickler(io.BytesIO(data)).load()
pass

def _stop_generated_code_at_deadline(value, deadline, seconds):
    # Generated code can swallow the TimeoutError raised inside it; re-raise it in the caller.
    if not (isinstance(value, types.FunctionType) and value.__code__.co_filename == "<user_code>"):
        return value
    # Code that may absorb any exception runs in the killable helper (in-process if none started).
    if _runs_in_helper(value) and _catch_all_helper is not None:
        @wraps(value)
        def in_helper(*args, **kwargs):
            return _call_in_catch_all_helper(value, deadline, seconds, args, kwargs)
        return in_helper

    @wraps(value)
    def guarded(*args, **kwargs):
        if time.monotonic() < deadline:
            result = value(*args, **kwargs)
            if time.monotonic() < deadline:
                return result
        raise TimeoutError(f"Timed out after {seconds:g}s")
    return guarded
pass

def execute_with_time_limit(
    seconds: float,
    *,
    backend: str = "signal",
    start_method: str = "fork",
    kill_grace: float = 1.0,
    memory_limit_mb: float = None,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """
    Decorator that enforces a time limit.

    backend:
      - "signal": uses SIGALRM (fast, in-process; only cooperative C code).
      - "process": runs function in a child and kills it on timeout (robust).
      - "auto": uses signal backend if function source is safe, otherwise process.

    If backend="signal" but the function contains patterns that could escape
    signal-based timeouts (detected via check_signal_escape_patterns), or if
    the function source cannot be inspected, automatically falls back to
    the process backend.

    start_method (only used when backend="process" or auto fallback):
      - "fork": copies parent process memory (fast, works in notebooks/Colab).
      - "spawn": starts fresh Python interpreter (slower, safer for CUDA).
      - "forkserver": reuses a server process for forking (balance of both).

    memory_limit_mb (default: the UNSLOTH_RL_REWARD_MAX_MEMORY_MB env var, else unbounded):
      Linux only. Caps how much new memory the function may allocate when it runs in a
      child process (the process backend, and the strategy helper used for generated code
      that can catch every exception). Going over raises MemoryError in the child, which
      comes back as RemoteTracebackError (process backend) or MemoryError (helper), and the
      trainer process is untouched. Code run in-process by the signal backend is not capped:
      a limit there would apply to the trainer itself.
    """
    if seconds <= 0:
        raise ValueError("seconds must be > 0")
    if start_method not in _VALID_START_METHODS:
        raise ValueError(
            f"Unsloth: start_method must be one of {sorted(_VALID_START_METHODS)}, got {start_method!r}"
        )

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        effective_backend = backend
        if backend in ("signal", "auto"):
            try:
                source = inspect.getsource(func)
                safe, _ = check_signal_escape_patterns(source)
                if not safe:
                    effective_backend = "process"
                elif backend == "auto":
                    effective_backend = "signal"
            except (OSError, TypeError):
                # Cannot inspect source (built-in, lambda, etc.) - use process
                effective_backend = "process"

        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            if effective_backend == "signal":
                if any(_runs_in_helper(v) for v in (*args, *kwargs.values())):
                    # Started before the clock, not on the strategy's time.
                    _ensure_catch_all_helper(_resolve_memory_limit(memory_limit_mb))
                deadline = time.monotonic() + seconds
                args = tuple(_stop_generated_code_at_deadline(a, deadline, seconds) for a in args)
                kwargs = {k: _stop_generated_code_at_deadline(v, deadline, seconds) for k, v in kwargs.items()}
                with time_limit(seconds):
                    return func(*args, **kwargs)
            elif effective_backend == "process":
                return _run_in_subprocess(func, seconds, args, kwargs,
                                          start_method=start_method, kill_grace=kill_grace,
                                          memory_limit=_resolve_memory_limit(memory_limit_mb))
            else:
                raise ValueError("backend must be 'signal', 'process', or 'auto'")
        return wrapper
    return decorator
pass

class Benchmarker:
    """
    Benchmarks functions correctly by wiping cache away
    Benchmarker(trials = 1, timeout = 10).benchmark(output_function["matmul"], [(A_list, B_list)])
    """
    def __init__(self, trials = 3, loops = 1, timeout = 30):
        self.buffer = np.zeros(2 * 1024 * 1024 * 1024, dtype = np.uint8)
        self.trials = trials
        self.loops = loops
        assert timeout > 0 # Cannot be 0 since it won't work!
        self.timeout = timeout
    def thrash(self):
        # Edit the buffer to wipe cache lines
        self.buffer ^= 1
        return int(self.buffer[::4096].sum())

    def benchmark(self, function, arguments):
        assert len(arguments) == self.loops
        samples = []
        exceptions = []
        timed_out = 0
        for _ in range(self.trials):
            gc.collect()
            gc.disable()
            self.thrash()
            t_start = time.perf_counter_ns()
            for i in range(self.loops):
                try:
                    with time_limit(self.timeout):
                        function(*arguments[i])
                except TimeoutError as e:
                    timed_out += 1
                except Exception as e:
                    exceptions.append(str(e))
            t_end = time.perf_counter_ns()
            gc.enable()
            samples.append((t_end - t_start) // max(1, self.loops))
        return {
            "median_ns": int(statistics.median(samples)),
            "mean_ns": int(statistics.fmean(samples)),
            "stdev_ns": int(statistics.pstdev(samples) if len(samples) > 1 else 0),
            "exceptions" : exceptions,
            "timeouts" : timed_out,
        }
pass

####################
##### Open Env #####
####################
import socket
import requests
import random
import subprocess

def is_port_open(host, port):
    """ Check if the port like localhost:8000 is open or closed

    Family comes from getaddrinfo, not AF_INET, and every candidate is tried: an
    IPv6 host is unreachable over AF_INET, and a dual-stack `localhost` resolves
    to both families with the listener on only one.
    """
    try:
        candidates = socket.getaddrinfo(host, port, type = socket.SOCK_STREAM)
    except socket.error as e:
        print(f"Socket error: {e}")
        return False
    for family, socktype, proto, _, sockaddr in candidates:
        # AF_INET6 without IPv6 raises EAFNOSUPPORT inside the try; raising there would skip a reachable candidate behind it.
        sock = None
        try:
            sock = socket.socket(family, socktype, proto)
            sock.settimeout(1)  # Set a timeout for the connection attempt
            # Unmodified: rebuilding (host, port) would drop an AF_INET6 scope_id.
            if sock.connect_ex(sockaddr) == 0:
                return True  # Port is open
        except socket.error as e:
            print(f"Socket error: {e}")
        finally:
            if sock is not None: sock.close()
    return False # Port is closed or connection failed
pass


def _get_openenv_pythonpath(working_directory: str) -> str:
    """
    Auto-detect OpenEnv version and return correct PYTHONPATH.

    OpenEnv structure changed at commit 83dda10 ("move envs to root"):
    - New structure (commit 151+): envs/ at root, openenv in src/
    - Old structure (commits 514-152): envs/ in src/
    """
    root_client = os.path.join(working_directory, "envs", "openspiel_env", "client.py")
    src_client = os.path.join(working_directory, "src", "envs", "openspiel_env", "client.py")
    src_path = os.path.join(working_directory, "src")

    if os.path.exists(root_client):
        # New structure: envs at root + openenv in src
        return f"{working_directory}{os.pathsep}{src_path}"
    elif os.path.exists(src_client):
        # Old structure: everything in src
        return src_path
    else:
        return f"{working_directory}{os.pathsep}{src_path}"


# Endpoint -> our Popen; /health can't prove a child is ours (same port, other address).
_OPENENV_CHILDREN = {}

# Held on every access: poll() releases the GIL, so get-poll-pop races (python/cpython#87664).
_OPENENV_CHILDREN_LOCK = threading.Lock()

# Endpoints claimed but not yet spawned onto; the lock makes each operation atomic, not check-then-spawn-then-register;
# without a claim two launches both spawn and orphan one child.
_OPENENV_RESERVED = set()

# The process whose exit hook is installed
_OPENENV_EXIT_PID = None


def _reinit_openenv_lock_after_fork():
    """ Replace the registry lock in a forked child.

    fork copies the lock but not the thread owning it, so one held at fork time is
    inherited locked forever and the child's first registry call blocks (CPython
    bpo-6721). The notebook path forks per move, so this is reachable.
    """
    global _OPENENV_CHILDREN_LOCK
    _OPENENV_CHILDREN_LOCK = threading.Lock()
pass
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child = _reinit_openenv_lock_after_fork)
pass


def _reserve_openenv_endpoint(client_host, port):
    """ Claim this endpoint for the caller, or report that someone already has. """
    with _OPENENV_CHILDREN_LOCK:
        key = (client_host, port)
        if key in _OPENENV_RESERVED or key in _OPENENV_CHILDREN:
            return False
        _OPENENV_RESERVED.add(key)
        return True
pass


def _register_openenv_child(client_host, port, child):
    """ Hand the endpoint over from the reservation to the child now holding it.

    The spawning pid is recorded because poll() only means anything in the process
    that started the child; see _openenv_child_alive.
    """
    global _OPENENV_EXIT_PID
    with _OPENENV_CHILDREN_LOCK:
        _OPENENV_CHILDREN[(client_host, port)] = (child, os.getpid())
        _OPENENV_RESERVED.discard((client_host, port))
        if _OPENENV_EXIT_PID != os.getpid():
            # Not atexit: forked multiprocessing workers skip that on older Pythons
            mp_util.Finalize(None, _stop_openenv_children, exitpriority = -1)
            _OPENENV_EXIT_PID = os.getpid()
pass


def _stop_openenv_children():
    """ At exit, stop the servers this process started: nothing else can reuse them. """
    with _OPENENV_CHILDREN_LOCK:
        children = [(key, child) for key, (child, owner_pid) in _OPENENV_CHILDREN.items() if owner_pid == os.getpid()]
    for key, child in children:
        _discard_openenv_child(*key, child)
pass


def _openenv_pid_is_alive(pid):
    """ Does this pid still exist, without signalling or reaping it?

    Windows needs the Win32 API instead: CPython maps every signal except
    CTRL_C_EVENT and CTRL_BREAK_EVENT onto TerminateProcess(handle, sig), so
    os.kill(pid, 0) there kills the server it was asked about.
    """
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_INVALID_PARAMETER = 87
        kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            # 87 alone means no such pid; access denied and friends mean it exists.
            return ctypes.get_last_error() != ERROR_INVALID_PARAMETER
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0) # Signal 0 asks without delivering or reaping
    except ProcessLookupError:
        return False
    except PermissionError:
        return True          # exists, just not ours to signal
    except OSError:
        return True          # unanswerable, so do not call a live server dead
    return not _openenv_pid_is_zombie(pid)
pass


def _openenv_pid_is_zombie(pid):
    """ Has this pid exited without being reaped?

    A zombie still answers os.kill(pid, 0) while its listening socket is long
    gone, so pid existence alone re-opens the squatter hole a port away.
    Windows has no such state, and would pay a `ps` process to learn that.
    """
    if os.name == "nt": return False
    try:
        with open(f"/proc/{pid}/stat", "rb") as file:
            # comm sits in parentheses and may contain spaces, so split after the last ')'.
            return file.read().rsplit(b")", 1)[-1].split()[:1] == [b"Z"]
    except OSError:
        pass # No procfs: macOS and the BSDs answer through ps instead
    try:
        state = subprocess.run(
            ["ps", "-o", "state=", "-p", str(pid)],
            capture_output = True, text = True, timeout = 10,
        ).stdout.strip()
    except Exception:
        return False         # unanswerable, so do not call a live server dead
    return state[:1] == "Z"  # multi-letter on BSD ('Z+'), so read the first only
pass


def _release_openenv_endpoint(client_host, port, child = None):
    """ Give the endpoint up, removing the child record only if it is still `child`.

    Compare-and-delete: an unconditional pop removes whatever is stored, which
    after a lost spawn race is another launch's live child.
    """
    with _OPENENV_CHILDREN_LOCK:
        key = (client_host, port)
        _OPENENV_RESERVED.discard(key)
        entry = _OPENENV_CHILDREN.get(key, None)
        if child is not None and entry is not None and entry[0] is child:
            _OPENENV_CHILDREN.pop(key, None)
pass


def _discard_openenv_child(client_host, port, child):
    """ Free the endpoint and stop a child this launch gave up on, else it keeps serving untracked. """
    _release_openenv_endpoint(client_host, port, child)
    try:
        if child.poll() is None:
            child.kill()
            child.wait(timeout = 5)
    except Exception:
        pass
pass


# An open port plus a live child does not prove the child bound it: another process can take the port before uvicorn
# binds, and uvicorn does not exit the instant it loses a bind; the child's own announcement is the proof.
_UVICORN_BOUND = ("Uvicorn running on",)
_UVICORN_BIND_FAILED = ("address already in use", "error while attempting to bind")
# Trials to wait for the uvicorn bound announcement on an already-open port before falling back; only a reworded startup
# log reaches this, and failing a legitimate launch to close a race is worse.
_UVICORN_BOUND_GRACE_TRIALS = 300
# Seconds for the first and second /health request: a server on a busy machine is slow, not gone.
_OPENENV_HEALTH_TIMEOUTS = (1, 5)


def _watch_openenv_child_output(child):
    """ Collect the child's stderr in a thread, returning the growing line list.

    Draining matters on its own: stderr is a pipe nobody reads, so a chatty
    uvicorn would eventually block on a full one.
    """
    return _OpenEnvChildOutput(child)


class _OpenEnvChildOutput:
    """ Drain the child's stderr for its whole life, keeping only a bounded tail.

    Draining stops a chatty uvicorn blocking on a full pipe, but the reader
    outlives launch_openenv, so retaining every line would trade that bounded
    backpressure for an OOM. The verdict is latched as each line arrives rather
    than re-scanned, so a flood cannot evict the announcement before it is read.
    """
    def __init__(self, child, keep_lines = 50):
        self.bound = False
        self.bind_failed = False
        self.tail = collections.deque(maxlen = keep_lines)
        self.thread = threading.Thread(target = self._read, args = (child,), daemon = True)
        self.thread.start()

    def describe(self):
        self.thread.join(timeout = 0.5) # An exited child's last lines may still be in the pipe
        output = "".join(self.tail.copy()).strip()
        return f"\nThe server's last output:\n{output}" if output else ""

    def _read(self, child):
        # A child with no stderr pipe is not an error; a raise here would be unhandled.
        stream = getattr(child, "stderr", None)
        if stream is None: return
        try:
            for line in stream:
                self.tail.append(line)
                if not self.bound and any(m in line for m in _UVICORN_BOUND):
                    self.bound = True
                if not self.bind_failed:
                    lowered = line.lower()
                    if any(m in lowered for m in _UVICORN_BIND_FAILED):
                        self.bind_failed = True
        except Exception:
            pass
pass


def _reap_exited_openenv_children():
    """ Drop and reap every registered child that has already exited.

    poll() is what reaps, and an entry is otherwise only polled if its own
    endpoint comes up again, which usually never happens. Holding the Popen also
    suppresses the interpreter's own reaping, so an unswept registry leaves zombies.
    """
    with _OPENENV_CHILDREN_LOCK:
        for key, (child, owner_pid) in list(_OPENENV_CHILDREN.items()):
            # Only the spawning process can poll, and so only it can reap.
            if owner_pid != os.getpid(): continue
            if child.poll() is not None:
                _OPENENV_CHILDREN.pop(key, None)
pass


def _openenv_url(client_host, port):
    """ http://host:port, bracketing an IPv6 literal as RFC 3986 3.2.2 requires

    Unbracketed, `http://::1:9000` reads as host `` with the rest as the port.
    A colon cannot appear in a DNS name, so it identifies the literal.
    """
    if ":" in client_host: client_host = f"[{client_host}]"
    return f"http://{client_host}:{port}"
pass


def _openenv_child_alive(client_host, port):
    """ Is the child we spawned on this endpoint still the process holding it?

    A forked worker inherits this registry but is not the parent of anything in
    it, so poll() there calls waitpid on a process that is not its child, gets
    ECHILD, and CPython caches returncode 0 -- reporting a live server as dead.
    The RL notebooks reach this on every move, because execute_with_time_limit
    falls back to a forked process for a strategy with a bare except in a loop.
    So off-process the question is put to the OS instead, and nothing is reaped
    or removed, since neither is this process's to do.
    """
    with _OPENENV_CHILDREN_LOCK:
        entry = _OPENENV_CHILDREN.get((client_host, port), None)
        if entry is None: return False
        child, owner_pid = entry
        if owner_pid != os.getpid():
            return _openenv_pid_is_alive(child.pid)
        if child.poll() is not None:
            _OPENENV_CHILDREN.pop((client_host, port), None)
            return False
        return True
pass


def launch_openenv(
    port : int = 8111,
    openenv_process = None,
    working_directory : str = None,
    server : str = "envs.openspiel_env.server.app:app",
    environment = {},
    openenv_class = None,
    host : str = "127.0.0.1",
):
    """ Finds a new port or checks if the old open port actually works

    `host` is the interface the server binds, defaulting to loopback because the
    OpenEnv app authenticates nobody, so a wider bind publishes the training run's
    environment to every network the host is on. Pass it if a remote worker must
    reach the server.

    `openenv_process` is reused ONLY when this process spawned the child holding
    `port`. An externally managed server is therefore not adopted even when it is
    healthy and yours: a second uvicorn is spawned and the passed client dropped.
    /health cannot distinguish it from a process that took the port.
    """
    assert type(environment) is dict
    assert type(port) is int and port >= 0 and port <= (65535-1)
    assert type(working_directory) is str
    assert openenv_class is not None
    assert type(server) is str
    assert type(host) is str and host != ""

    # Auto-fix PYTHONPATH for OpenEnv compatibility
    correct_pythonpath = _get_openenv_pythonpath(working_directory)
    if environment.get("PYTHONPATH") != correct_pythonpath:
        environment = dict(environment)  # Don't mutate original
        environment["PYTHONPATH"] = correct_pythonpath

    # Client shares server family, not localhost; a :: server (IPV6_V6ONLY) ignores 127.0.0.1.
    client_host = {"0.0.0.0" : "127.0.0.1", "::" : "::1"}.get(host, host)
    localhost = _openenv_url(client_host, port)
    _reap_exited_openenv_children()

    def check_openenv_works(process):
        if process is not None:
            # Adopting a stranger hands it the training loop's rewards.
            if not _openenv_child_alive(client_host, port):
                if hasattr(process, "close"):
                    try: process.close()
                    except: pass
                return None
            for timeout in _OPENENV_HEALTH_TIMEOUTS:
                try:
                    request = requests.get(f"{localhost}/health", timeout = timeout).content
                except Exception:
                    request = None
                if request is None:
                    # requests turns a time_limit alarm into a read timeout: let the repeated alarm raise here
                    time.sleep(0.05)
                    continue
                if b"healthy" not in request and hasattr(process, "close"):
                    try: process.close()
                    except: pass
                    return None
                return process
        return None

    if openenv_process is not None:
        with _OPENENV_CHILDREN_LOCK:
            old_child, owner_pid = _OPENENV_CHILDREN.get((client_host, port), (None, None))
        openenv_process = check_openenv_works(openenv_process)
        # Giving up on our server without stopping it leaks it. A forked worker leaves its parent's alone.
        if openenv_process is None and owner_pid == os.getpid():
            _discard_openenv_child(client_host, port, old_child)

    trials = 0
    child_output = None
    def count_failed_try():
        nonlocal trials
        trials += 1
        if trials == 30:
            output = "" if child_output is None else child_output.describe()
            raise TimeoutError(f"Unsloth: We tried launching a new OpenEnv process 30 times, but we still failed :({output}")

    while openenv_process is None:
        # Port ID must be less than uint16_MAX
        port = random.randint(9000, 65535-1)
        localhost = _openenv_url(client_host, port)
        # Held already: uvicorn could not bind and we would talk to the holder. A closed port says nothing about
        # another launch of ours heading there.
        if is_port_open(client_host, port) or not _reserve_openenv_endpoint(client_host, port):
            count_failed_try()
            continue
        openenv_child = None
        try:
            print(f"Unsloth: Creating new OpenEnv process at port = {port}", end = "")
            openenv_child = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", server, "--host", host, "--port", str(port)],
                env = environment,
                stdout = subprocess.DEVNULL, # Nobody reads it: the access log would fill a pipe and hang the server
                stderr = subprocess.PIPE,
                text = True,
                errors = "replace", # One undecodable byte would end the stderr reader
                cwd = working_directory,
            )
            _register_openenv_child(client_host, port, openenv_child)
            child_output = _watch_openenv_child_output(openenv_child)
            wait_trials = 0
            while True:
                if child_output.bound: break
                # A dead child, or one that reported losing the bind, never will.
                if child_output.bind_failed or openenv_child.poll() is not None:
                    _release_openenv_endpoint(client_host, port, openenv_child)
                    break
                if is_port_open(client_host, port) and wait_trials >= _UVICORN_BOUND_GRACE_TRIALS:
                    # Unrecognised startup log: accept the open port as before.
                    break
                time.sleep(0.01)
                if wait_trials % 10 == 0:
                    print(".", end = "")
                wait_trials += 1
                if wait_trials == 6000:
                    raise TimeoutError(
                        "Unsloth: We tried launching a new OpenEnv Localhost for 60 seconds, but we still failed :("
                        + child_output.describe()
                    )
            print()
            with _OPENENV_CHILDREN_LOCK:
                entry = _OPENENV_CHILDREN.get((client_host, port), None)
                ours = entry is not None and entry[0] is openenv_child
            if ours:
                openenv_process = check_openenv_works(openenv_class(base_url = localhost))
        except BaseException:
            # Ctrl-C, a time limit or a failing client: the caller never gets this server, so do not leave it behind.
            _discard_openenv_child(client_host, port, openenv_child)
            raise
        if openenv_process is None:
            _discard_openenv_child(client_host, port, openenv_child)
            count_failed_try()
    if openenv_process is not None:
        return port, openenv_process
