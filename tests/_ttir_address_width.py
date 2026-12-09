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

"""Test helper: compile Triton kernels for a CUDA target on a CPU-only host and find 32-bit
products that feed a pointer offset.

``compile_only()`` patches the Triton driver so every ``kernel[grid](...)`` launch compiles
(warmup) instead of running, and records each kernel's TTIR. ``narrow_products(ttir)`` runs an
interval analysis over the TTIR and returns every i32 ``arith.muli`` / ``arith.shli`` whose
mathematical result can leave the int32 range and that reaches the offset operand of a
``tt.addptr``. Known ranges: constants, ``tt.make_range``, program ids (x below 2**31, y and z
below 65536, the CUDA grid limits), ``scf.for`` induction variables between their bounds, and
everything derived from those by arithmetic; any other value (kernel arguments, loads, loop
carried values) spans its whole type. A kernel's int64 specialization is clean when this
returns nothing."""

from __future__ import annotations

import contextlib
import re
from types import SimpleNamespace

import torch

I32 = (-(2**31), 2**31 - 1)
I64 = (-(2**63), 2**63 - 1)

_DEF = re.compile(r"^\s*(%[\w.$-]+)(?::(\d+))?\s*=\s*([\w.]+)\s*(.*)$")
_VALUE = re.compile(r"%[\w.$-]+(?:#\d+)?")
_FOR = re.compile(r"scf\.for\s+(%[\w.$-]+)\s*=\s*(%[\w.$-]+(?:#\d+)?)\s+to\s+(%[\w.$-]+(?:#\d+)?)\s+step\s+(%[\w.$-]+(?:#\d+)?)")
_BLOCK_ARGS = re.compile(r"\^bb\d+\((.*)\)\s*:")
_FUNC = re.compile(r"tt\.func\s+(?:public\s+|private\s+)?@[\w$]+\((.*)\)\s*(?:->|attributes|\{)")
_ARG = re.compile(r"(%[\w.$-]+):\s*([^,{]+?)(?=\s*(?:\{|loc|,|$))")


def _width(type_text):
    text = type_text.strip()
    if text.startswith("tensor<"):
        text = text[len("tensor<"):].rsplit(">", 1)[0].split("x")[-1]
    m = re.fullmatch(r"i(\d+)", text.strip())
    return int(m.group(1)) if m else None


def _full(width):
    if width is None or width >= 64:
        return I64
    if width == 1:
        return (0, 1)
    return (-(2 ** (width - 1)), 2 ** (width - 1) - 1)


def _strip_loc(text):
    """Drop every balanced loc(...) attribute."""
    out, i = [], 0
    while True:
        j = text.find("loc(", i)
        if j < 0 or (j > 0 and (text[j - 1].isalnum() or text[j - 1] in "_#")):
            if j < 0:
                out.append(text[i:])
                break
            out.append(text[i:j + 4])
            i = j + 4
            continue
        out.append(text[i:j])
        depth, k = 0, j + 3
        while k < len(text):
            depth += text[k] == "("
            depth -= text[k] == ")"
            k += 1
            if depth == 0:
                break
        i = k
    return "".join(out).rstrip()


class _Op(SimpleNamespace):
    pass


def _parse(ttir):
    """Map each SSA value to its defining op (name, operands, result type, raw text).

    MLIR numbers values per region, so sibling regions (scf.if / else, consecutive loops, reduce bodies)
    reuse names: each definition gets a unique key, and operands resolve through the enclosing regions."""
    defs = {}
    scopes = [{}]
    counts = {}

    def define(name, op):
        n = counts.get(name, 0)
        counts[name] = n + 1
        key = name if n == 0 else f"{name}~{n}"
        scopes[-1][name] = key
        defs[key] = op

    def resolve(name):
        for scope in reversed(scopes):
            if name in scope:
                return scope[name]
        return name

    for raw in ttir.splitlines():
        line = _strip_loc(raw).strip()
        if line.startswith("}"):
            if len(scopes) > 1:
                scopes.pop()
        opens = line.endswith("{")
        fm = _FUNC.search(line)
        if fm:
            if opens:
                scopes.append({})
            for name, typ in _ARG.findall(fm.group(1)):
                define(name, _Op(name="arg", operands=[], type=typ, text=line))
            continue
        bm = _BLOCK_ARGS.search(line)
        if bm and not _DEF.match(line):
            for name, typ in _ARG.findall(bm.group(1)):
                define(name, _Op(name="blockarg", operands=[], type=typ, text=line))
            continue
        m = _DEF.match(line)
        if not m and line.startswith("scf.for "):
            m = _DEF.match("%__loop" + str(len(defs)) + " = " + line)
        if not m:
            if opens:
                scopes.append({})
            continue
        name, count, opname, rest = m.groups()
        # Result type: the text after the last " : " (and after "->" for casts / splats).
        typ = rest.rsplit(" : ", 1)[-1] if " : " in rest else rest
        if "->" in typ:
            typ = typ.rsplit("->", 1)[-1]
        if " to " in typ and opname.startswith("arith."):
            typ = typ.rsplit(" to ", 1)[-1]
        operand_text = rest.split(" : ", 1)[0] if " : " in rest else rest
        if opname == "scf.for":
            fm2 = _FOR.search(line)
            iv, lb, ub, step = fm2.groups()
            bounds = [resolve(v) for v in (lb, ub, step)]
            iv_type = line.rsplit(" : ", 1)[-1].rstrip(" {")
            results = int(count) if count else 1
            for i in range(results):
                define(f"{name}#{i}", _Op(name="loopresult", operands=[], type="", text=line))
            define(name, _Op(name="loopresult", operands=[], type="", text=line))
            # The induction variable and iter_args live in the loop body's region.
            scopes.append({})
            define(iv, _Op(name="scf.for.iv", operands=bounds, type=iv_type, text=line))
            for arg in re.findall(r"(%[\w.$-]+)\s*=", line.split("iter_args", 1)[-1]) if "iter_args" in line else []:
                define(arg, _Op(name="iterarg", operands=[], type="", text=line))
            continue
        operands = [resolve(v) for v in _VALUE.findall(operand_text)]
        if count:
            for i in range(int(count)):
                define(f"{name}#{i}", _Op(name=opname, operands=operands, type=typ, text=line))
        define(name, _Op(name=opname, operands=operands, type=typ, text=line))
        if opens:
            scopes.append({})
    return defs


def _mul(a, b):
    products = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
    return (min(products), max(products))


class _Ranges:
    def __init__(self, defs):
        self.defs = defs
        self.memo = {}

    def math(self, name):
        """Mathematical (unwrapped) interval of the value's defining op."""
        if name in self.memo:
            return self.memo[name]
        self.memo[name] = _full(_width(self.defs[name].type)) if name in self.defs else I64
        result = self._compute(name)
        self.memo[name] = result
        return result

    def value(self, name):
        """Interval the stored value can take: wrapped results span the whole type."""
        op = self.defs.get(name)
        lo, hi = self.math(name)
        full = _full(_width(op.type)) if op is not None else I64
        if lo < full[0] or hi > full[1]:
            return full
        return (lo, hi)

    def _compute(self, name):
        op = self.defs.get(name)
        if op is None:
            return I64
        full = _full(_width(op.type))
        o = op.operands
        n = op.name
        try:
            if n == "arith.constant":
                if "true" in op.text:
                    return (1, 1)
                if "false" in op.text:
                    return (0, 0)
                m = re.search(r"(?:dense<|=\s*arith\.constant\s+)(-?\d+)\b(?![.e])", op.text)
                if m and _width(op.type) is not None:
                    v = int(m.group(1))
                    return (v, v)
                return full
            if n == "tt.make_range":
                start = int(re.search(r"start = (-?\d+)", op.text).group(1))
                end = int(re.search(r"end = (-?\d+)", op.text).group(1))
                return (start, end - 1)
            if n == "tt.get_program_id":
                return (0, 2**31 - 1) if " x " in f" {op.text} " or op.text.split("tt.get_program_id", 1)[1].strip().startswith("x") else (0, 65535)
            if n == "tt.get_num_programs":
                axis = op.text.split("tt.get_num_programs", 1)[1].strip()
                return (1, 2**31 - 1) if axis.startswith("x") else (1, 65535)
            if n in ("tt.splat", "tt.broadcast", "tt.expand_dims", "tt.reshape", "tt.trans",
                     "ttg.convert_layout", "arith.extsi", "arith.index_cast"):
                return self.value(o[0])
            if n == "arith.extui":
                lo, hi = self.value(o[0])
                if lo < 0:
                    w = _width(self.defs[o[0]].type)
                    return (0, 2**w - 1) if w else I64
                return (lo, hi)
            if n == "arith.trunci":
                lo, hi = self.value(o[0])
                return (lo, hi) if full[0] <= lo and hi <= full[1] else full
            if n == "arith.addi":
                a, b = self.value(o[0]), self.value(o[1])
                return (a[0] + b[0], a[1] + b[1])
            if n == "arith.subi":
                a, b = self.value(o[0]), self.value(o[1])
                return (a[0] - b[1], a[1] - b[0])
            if n == "arith.muli":
                return _mul(self.value(o[0]), self.value(o[1]))
            if n == "arith.shli":
                b = self.value(o[1])
                if b[0] < 0 or b[1] > 62:
                    return (I64[0] * 2, I64[1] * 2)
                return _mul(self.value(o[0]), (2 ** b[0], 2 ** b[1]))
            if n in ("arith.divui", "arith.remui", "arith.minui", "arith.maxui"):
                # Unsigned: the signed bounds below hold only when both operands are nonnegative.
                a, b = self.value(o[0]), self.value(o[1])
                if a[0] < 0 or b[0] < 0:
                    return full
            if n in ("arith.divsi", "arith.floordivsi", "arith.ceildivsi", "arith.divui"):
                a, b = self.value(o[0]), self.value(o[1])
                if b[0] >= 1:
                    bound = max(abs(a[0]), abs(a[1]))
                    lo = -bound if a[0] < 0 else 0
                    return (lo, bound)
                return full
            if n in ("arith.remsi", "arith.remui"):
                a, b = self.value(o[0]), self.value(o[1])
                m = max(abs(b[0]), abs(b[1]))
                if m == 0:
                    return full
                return (0 if a[0] >= 0 else -(m - 1), m - 1)
            if n in ("arith.shrsi", "arith.shrui"):
                a = self.value(o[0])
                if a[0] >= 0:
                    return (0, a[1])
                return full if n == "arith.shrui" else a
            if n == "arith.andi":
                a, b = self.value(o[0]), self.value(o[1])
                if a[0] >= 0 or b[0] >= 0:
                    return (0, min(x[1] for x in (a, b) if x[0] >= 0))
                return full
            if n in ("arith.minsi", "arith.minui"):
                a, b = self.value(o[0]), self.value(o[1])
                return (min(a[0], b[0]), min(a[1], b[1]))
            if n in ("arith.maxsi", "arith.maxui"):
                a, b = self.value(o[0]), self.value(o[1])
                return (max(a[0], b[0]), max(a[1], b[1]))
            if n == "arith.select":
                a, b = self.value(o[1]), self.value(o[2])
                return (min(a[0], b[0]), max(a[1], b[1]))
            if n == "arith.cmpi":
                return (0, 1)
            if n == "scf.for.iv":
                lb, ub = self.value(o[0]), self.value(o[1])
                return (lb[0], max(lb[0], ub[1] - 1))
        except (IndexError, KeyError, AttributeError):
            return full
        return full


def narrow_products(ttir):
    """[(line, interval)] for each i32 multiply / shift that can wrap and reaches an addptr offset."""
    defs = _parse(ttir)
    ranges = _Ranges(defs)
    roots = []
    for name, op in defs.items():
        if op.name == "tt.addptr" and len(op.operands) >= 2:
            roots.append(op.operands[1])
    seen, found = set(), {}
    stack = list(roots)
    while stack:
        name = stack.pop()
        if name in seen or name not in defs:
            continue
        seen.add(name)
        op = defs[name]
        if op.name in ("arith.muli", "arith.shli") and _width(op.type) == 32:
            lo, hi = ranges.math(name)
            if lo < I32[0] or hi > I32[1]:
                found[op.text] = (lo, hi)
        if op.name in ("tt.load", "arg", "blockarg", "iterarg", "loopresult"):
            continue
        stack.extend(op.operands)
    return sorted(found.items())


class _FakeDriver:
    """Active-driver stand-in: compile for a CUDA target, never touch a device."""

    def __init__(self, capability):
        from triton.backends.compiler import GPUTarget

        self._target = GPUTarget("cuda", capability, 32)

    def get_current_target(self):
        return self._target

    def get_current_device(self):
        return 0

    def get_current_stream(self, *args):
        return 0

    def get_active_torch_device(self):
        return torch.device("cpu")

    def get_device_interface(self):
        return torch.cuda


@contextlib.contextmanager
def compile_only(capability = 100, shared_memory = 232448):
    """Within the block, Triton launches compile for sm<capability> and record TTIR instead of running.

    Yields a dict {kernel name: [ttir, ...]} (one entry per specialization compiled); its "__grids__"
    entry lists (kernel name, launch grid) for every launch."""
    from triton.runtime import driver
    from triton.runtime.jit import JITFunction

    compiled = {}
    grids = []
    real_run = JITFunction.run
    # The private slot, not driver.active: a host without a usable CUDA driver cannot create one.
    real_driver = driver._active

    # The fake target's binaries land in each kernel's device-0 cache (and the attn_gym tuners keep
    # winners picked under it); both are restored on exit so later real launches compile for the real GPU.
    device_caches = {}
    winners = {}

    def run(self, *args, grid, warmup, **kwargs):
        if self not in device_caches and hasattr(self, "device_caches"):
            device_caches[self] = dict(self.device_caches)
            # Start from an empty cache so the binder is rebuilt for the fake target: a device-0 entry
            # left by an earlier real launch would compile for the real GPU and its kernel dicts would
            # pick up this block's specializations.
            self.device_caches.clear()
        launch_grid = grid(dict(zip(self.arg_names, args), **kwargs)) if callable(grid) else grid
        grids.append((self.fn.__name__, tuple(launch_grid) + (1,) * (3 - len(launch_grid))))
        kernel = real_run(self, *args, grid = grid, warmup = True, **kwargs)
        if kernel is not None:
            ttir = kernel.asm["ttir"]
            bucket = compiled.setdefault(self.fn.__name__, [])
            if ttir not in bucket:
                bucket.append(ttir)
        return kernel

    major = capability // 10
    props = SimpleNamespace(
        shared_memory_per_block_optin = shared_memory, major = major, minor = capability % 10,
        multi_processor_count = 148, name = f"fake sm{capability}",
    )
    patches = [
        (JITFunction, "run", run),
        (torch.cuda, "get_device_capability", lambda *a, **k: (major, capability % 10)),
        (torch.cuda, "get_device_properties", lambda *a, **k: props),
    ]
    try:
        from unsloth_zoo._vendored.attn_gym._backends.triton.tune import TritonTuner
    except Exception:
        TritonTuner = None
    if TritonTuner is not None:
        real_tuner_run = TritonTuner._run

        def tuner_run(self, grid, args):
            if self not in winners:
                winners[self] = dict(self._winners)
                self._winners.clear()
            return real_tuner_run(self, grid, args)

        patches.append((TritonTuner, "_run", tuner_run))
    saved = [(obj, attr, getattr(obj, attr)) for obj, attr, _ in patches]
    compiled["__grids__"] = grids
    driver.set_active(_FakeDriver(capability))
    try:
        for obj, attr, value in patches:
            setattr(obj, attr, value)
        yield compiled
    finally:
        for obj, attr, value in saved:
            setattr(obj, attr, value)
        driver._active = real_driver
        for kernel, cache in device_caches.items():
            kernel.device_caches.clear()
            kernel.device_caches.update(cache)
        for tuner, picked in winners.items():
            tuner._winners.clear()
            tuner._winners.update(picked)
