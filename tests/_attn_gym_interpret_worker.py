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

"""Subprocess worker for tests/test_attn_gym_ports.py: one interpreted gather_attn case on CPU.

    TRITON_INTERPRET=1 python tests/_attn_gym_interpret_worker.py '<json case>'

Runs the vendored fused Triton path (as on SM100), and the vendored eager reference in float64 (oracle) and in
bf16 (stock) on the same bf16-rounded inputs, and prints one JSON line: per-tensor error of fused and of stock
relative to the fp64 magnitude, the kernels
that launched, and (deterministic cases) whether two runs were bitwise equal. An exception prints
{"error": ...} instead."""

import json
import os
import sys

os.environ["TRITON_INTERPRET"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))

import torch  # noqa: E402

torch.set_num_threads(4)
import unsloth_zoo  # noqa: E402,F401
import _attn_gym_interpret  # noqa: E402  (patches the interpreter's bf16 tl.dot)
from _attn_gym_compile_cases import forced_int64, fused_gather_attn  # noqa: E402
from triton.runtime.interpreter import InterpretedFunction  # noqa: E402

from unsloth_zoo._vendored.attn_gym.sparse.gather_attn import RopePair, gather_attn  # noqa: E402


def _record_launches():
    launched = []
    real = InterpretedFunction.__getitem__

    def getitem(self, grid):
        launched.append(self.fn.__name__)
        return real(self, grid)

    InterpretedFunction.__getitem__ = getitem
    return launched


def _inputs(case):
    g = torch.Generator().manual_seed(case.get("seed", 0))
    b, h, s, d = case.get("batch", 1), case["heads"], case.get("seq", 24), case["head_dim"]
    rope, k, n = case.get("rope", 0), case.get("topk", 16), case.get("pool", case.get("seq", 24))
    bf = torch.bfloat16
    t = lambda *shape: (torch.randn(*shape, generator = g) * 0.5).to(bf)  # noqa: E731
    x = dict(q = t(b, h, s, d), kv = t(b, 1, n, d), sink = torch.randn(h, generator = g))
    idx = torch.randint(-1, n, (b, s, k), generator = g, dtype = torch.int32)
    # Unique slots per row (the reference and the kernels both count a repeated slot twice).
    for bi in range(b):
        for si in range(s):
            row = idx[bi, si]
            seen = set()
            for j in range(k):
                v = int(row[j])
                if v in seen:
                    row[j] = -1
                seen.add(v)
    x["idx"] = idx
    if rope:
        x["q_rope"], x["kv_rope"] = t(b, h, s, rope), t(b, 1, n, rope)
    x["grad"] = t(b, h, s, d)
    return x


def _run(x, case, impl, dtype):
    leaves = {name: x[name].to(dtype).detach().requires_grad_() for name in ("q", "kv", "sink", "q_rope", "kv_rope") if name in x}
    q, kv = leaves["q"], leaves["kv"]
    if "q_rope" in leaves:
        q, kv = RopePair(q, leaves["q_rope"]), RopePair(kv, leaves["kv_rope"])
    window = case.get("window", 8)
    sink = leaves["sink"] if impl == "reference" else leaves["sink"].float()
    scale = case["head_dim"] ** -0.5
    if impl == "reference":
        out = gather_attn(q, kv if window else None, kv, x["idx"], sink, sliding_window_size = window,
                          impl = "reference", scale = scale)
    else:
        out = fused_gather_attn(q, kv if window else None, kv, x["idx"], sink, sliding_window_size = window,
                                scale = scale)
    (out.to(dtype) * x["grad"].to(dtype)).sum().backward()
    result = {"out": out.detach()}
    result.update({f"d{name}": leaf.grad.detach() for name, leaf in leaves.items()})
    return result


def main(case):
    if _attn_gym_interpret.INTERPRETER_UNAVAILABLE:
        return {"skip": "Triton interpreter bf16 tl.dot patch: " + _attn_gym_interpret.INTERPRETER_UNAVAILABLE}
    x = _inputs(case)
    ref = _run(x, case, "reference", torch.float64)
    stock = _run(x, case, "reference", torch.bfloat16)
    launched = _record_launches()
    capability = tuple(case.get("capability", (10, 0)))
    torch.use_deterministic_algorithms(bool(case.get("deterministic")))
    with _attn_gym_interpret.cpu_gather_attn(capability), forced_int64(bool(case.get("int64"))):
        ours = _run(x, case, "fused", torch.bfloat16)
        again = _run(x, case, "fused", torch.bfloat16) if case.get("deterministic") else None
    errors = {
        name: float((ours[name].double() - ref[name]).abs().max() / ref[name].abs().max().clamp_min(1e-30))
        for name in ref
    }
    stock_errors = {
        name: float((stock[name].double() - ref[name]).abs().max() / ref[name].abs().max().clamp_min(1e-30))
        for name in ref
    }
    report = {"errors": errors, "stock_errors": stock_errors, "kernels": sorted(set(launched))}
    if again is not None:
        report["bitwise_repeat"] = all(torch.equal(ours[name], again[name]) for name in ours)
    return report


if __name__ == "__main__":
    try:
        print(json.dumps(main(json.loads(sys.argv[1]))))
    except Exception as error:  # reported, the test asserts on it
        print(json.dumps({"error": f"{type(error).__name__}: {error}"[:2000]}))
