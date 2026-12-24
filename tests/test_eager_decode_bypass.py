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

import os
import subprocess
import sys
import textwrap
from pathlib import Path

ZOO = Path(__file__).resolve().parents[1]


def _run(body):
    # Fresh interpreter: the compile helpers read UNSLOTH_COMPILE_DISABLE at import time.
    env = dict(os.environ)
    env.pop("UNSLOTH_COMPILE_DISABLE", None)
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(body)],
        capture_output = True, text = True, env = env, cwd = str(ZOO),
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def test_compiled_regions_run_eager_only_inside_eager_decode():
    out = _run("""
        import torch
        from unsloth_zoo.temporary_patches.utils import (
            torch_compile_with_fallback, torch_compiler_disable_unless_decode,
            unsloth_eager_decode, eager_decode_active,
        )
        from unsloth_zoo.temporary_patches.common import unwrap_already_compiled

        frames = torch._dynamo.utils.counters["stats"]
        def calls():
            return frames["calls_captured"], frames["unique_graphs"]

        for fullgraph in (True, False):
            def f(x): return x * 2 + 1
            g = torch_compile_with_fallback(fullgraph = fullgraph, dynamic = True)(f)
            assert hasattr(g, "get_compiler_config"), "lost the compiled marker"
            assert unwrap_already_compiled(g) is f, "unwrap no longer reaches the original"
            x = torch.ones(3)
            torch._dynamo.reset(); frames.clear()
            with torch.no_grad(), unsloth_eager_decode():
                assert eager_decode_active()
                y = g(x)
            assert not eager_decode_active()
            assert frames["unique_graphs"] == 0, "compiled during eager decode"
            with torch.no_grad():
                g(x)
            assert frames["unique_graphs"] == 1, "compiled path no longer taken outside"
            with unsloth_eager_decode():  # grad on: training, never bypassed
                assert not eager_decode_active()
            assert torch.equal(y, x * 2 + 1)

        # An outer compile traces the compiled path even inside the scope.
        def h(x): return x - 1
        h = torch_compile_with_fallback(fullgraph = True, dynamic = True)(h)
        outer = torch.compile(lambda x: h(x) * 3, backend = "eager", fullgraph = True)
        with torch.no_grad(), unsloth_eager_decode():
            assert torch.equal(outer(torch.ones(2)), torch.zeros(2))

        # Another thread never sees this thread's scope, and nested scopes restore their own.
        import threading
        other = []
        with torch.no_grad(), unsloth_eager_decode():
            t = threading.Thread(target = lambda: other.append(eager_decode_active()))
            t.start(); t.join()
            with unsloth_eager_decode():
                pass
            assert eager_decode_active()
        assert other == [False] and not eager_decode_active()

        # Dynamo never reads the flag, so entering and leaving the scope does not recompile.
        calls = torch.compile(lambda x: h(x) + 1, backend = "eager", fullgraph = True)
        torch._dynamo.reset(); frames.clear()
        with torch.no_grad():
            for _ in range(3):
                calls(torch.ones(2))
                with unsloth_eager_decode():
                    calls(torch.ones(2))
        assert frames["unique_graphs"] == 1, frames

        seen = []
        @torch_compiler_disable_unless_decode
        def d(x):
            seen.append(torch.compiler.is_compiling())
            return x + 1
        with torch.no_grad(), unsloth_eager_decode():
            d(torch.ones(1))
        assert seen == [False]
        print("OK")
    """)
    assert "OK" in out


def test_a_compiled_patch_runs_eager_only_inside_eager_decode():
    # Gemma 4's MLP is compiled by patch_function: compiled during decode, its 4-bit layers would miss the eager kernels.
    out = _run("""
        import torch
        from unsloth_zoo.temporary_patches.utils import patch_function, unsloth_eager_decode

        seen = []
        class Inner(torch.nn.Module):
            def forward(self, x):
                seen.append(torch.compiler.is_compiling())
                return x * 2
        class MLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = Inner()
            def forward(self, x): return self.inner(x)

        def forward(self, x): return self.inner(x) + 1
        for fullgraph in (True, False):
            assert patch_function(MLP, "forward", forward, fullgraph = fullgraph)
            torch._dynamo.reset(); seen.clear()
            m, x = MLP(), torch.ones(3)
            with torch.no_grad(), unsloth_eager_decode():
                y = m(x)
            assert seen == [False], (fullgraph, seen)
            seen.clear()
            with torch.no_grad():
                assert torch.equal(m(x), y)
            assert True in seen, (fullgraph, seen)
        print("OK")
    """)
    assert "OK" in out


def test_a_hook_can_send_one_module_to_its_eager_forward():
    # Models that keep their compiled regions in decode: only the MLPs that hold 4-bit layers step aside.
    out = _run("""
        import torch
        from unsloth_zoo.temporary_patches.utils import (
            EAGER_FORWARD_HOOK, patch_function, torch_compile_with_fallback)

        seen = []
        class A(torch.nn.Module):
            def forward(self, x): return x
        def forward(self, x):
            seen.append(torch.compiler.is_compiling())
            return x + 1
        assert patch_function(A, "forward", forward, fullgraph = False)
        generated = torch_compile_with_fallback(fullgraph = False, dynamic = True)(forward)
        a, b, x = A(), A(), torch.ones(3)
        EAGER_FORWARD_HOOK[0] = lambda args, kwargs: args[0] is a
        with torch.no_grad():
            for call in (A.forward, generated):
                torch._dynamo.reset(); seen.clear()
                call(a, x)
                assert seen == [False], seen
                seen.clear()
                call(b, x)
                assert True in seen, seen
            # An enclosing compile never asks the hook.
            EAGER_FORWARD_HOOK[0] = lambda args, kwargs: 1 / 0
            torch.compile(lambda m, x: m(x), backend = "eager")(a, x)
        print("OK")
    """)
    assert "OK" in out
