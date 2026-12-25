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

"""ptxas can drop the result of a 64-bit division or remainder on sm_120 / sm_121 (RTX 50, RTX PRO Blackwell, DGX Spark):
a kernel block that spans two rows then reads both from the same one. fix_sm120_division rewrites both in the PTX.
Triton builds for a card that is not there, so all but the last test run on a CPU."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("_zoo_sm120_division_under_test", ROOT / "unsloth_zoo" / "triton_ptxas.py")
tp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tp)

PTX = """.reg .b64 %rd<9>;
\trem.s64\t%rd3, %rd1, %rd2;
\tdiv.u64 %rd3, %rd3, 512;
\t@%p1 rem.u64 %rd4, %rd1, %rd2;
\t@!%p2 div.s64 %rd4, %rd4, %rd2;
\trem.s32 %r3, %r1, %r2;
\tdiv.rn.f64 %fd3, %fd1, %fd2;
$L__div_s64:
"""
KEEP = ("mov.u64 %uslz, %gridid; shr.u64 %uslz, %uslz, 63; shr.u64 %uslp, %uslq, 32; and.b64 %uslp, %uslp, %uslz; "
        "or.b64 %uslq, %uslq, %uslp;")
NEW = "\t{ .reg .b64 %uslq, %uslp, %uslz; div."
FIXED = f""".reg .b64 %rd<9>;
{NEW}s64 %uslq, %rd1, %rd2; {KEEP} mul.lo.s64 %uslp, %uslq, %rd2; sub.s64 %rd3, %rd1, %uslp; }}
{NEW}u64 %uslq, %rd3, 512; {KEEP} mov.b64 %rd3, %uslq; }}
{NEW}u64 %uslq, %rd1, %rd2; {KEEP} mul.lo.u64 %uslp, %uslq, %rd2; @%p1 sub.u64 %rd4, %rd1, %uslp; }}
{NEW}s64 %uslq, %rd4, %rd2; {KEEP} @!%p2 mov.b64 %rd4, %uslq; }}
\trem.s32 %r3, %r1, %r2;
\tdiv.rn.f64 %fd3, %fd1, %fd2;
$L__div_s64:
"""

# The index arithmetic of a compiled gather, cut down to what still loses a result at blocks of two or more rows.
KERNEL = '''
import triton.language as tl
@triton.jit
def rows(out, n, count: tl.int64, step: tl.int64, DIVIDE: tl.constexpr, XBLOCK: tl.constexpr):
    x = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)
    first = (x // 512) // count if DIVIDE else (x // 512) % count
    tl.store(out + x, (first + (x // step - 127)).to(tl.int32), x < n)
'''


_HEAD = """
import os, sys, types
package = types.ModuleType("unsloth_zoo"); package.__path__ = [os.path.join(sys.argv[1], "unsloth_zoo")]  # skips its __init__
sys.modules["unsloth_zoo"] = package
import unsloth_zoo.triton_ptxas as tp
import torch, triton
def card(capability, cuda = "13.0"):
    torch.version.cuda, torch.version.hip = cuda, None
    torch.cuda.is_available, torch.cuda.device_count = (lambda: True), (lambda: 1)
    torch.cuda.get_device_capability = lambda i = 0: capability
"""


def _run(code, tmp_path):
    """In a fresh process: the guard changes the environment and Triton for good."""
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_CACHE_DIR = str(tmp_path / "cache"), TRITON_HOME = str(tmp_path / "home"))
    for name in ("TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH"):
        env.pop(name, None)
    script = tmp_path / "child.py"  # Triton reads a kernel's source from its file
    script.write_text(_HEAD + code)
    out = subprocess.run([sys.executable, str(script), str(ROOT)], env = env, capture_output = True, text = True, timeout = 600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-4000:]
    return out.stdout.split()


def test_rewrite():
    assert tp.rewrite_division(PTX) == FIXED
    assert tp.rewrite_division(FIXED) == FIXED


@pytest.fixture
def fake_ptxas(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_HOME", str(tmp_path / "home"))
    tool = tmp_path / "with space" / "ptxas"
    tool.parent.mkdir()
    tool.write_text("#!/bin/sh\nif [ \"$1\" = --version ]; then echo 'tools, release 13.3, V13.3.33'; exit; fi\n"
                    "for a in \"$@\"; do case $a in *.ptx) cat \"$a\";; esac; done\nexit 7\n")
    tool.chmod(0o755)
    return str(tool)


@pytest.mark.skipif(sys.platform == "win32", reason = "a shell script")
@pytest.mark.parametrize("arch, text", [("sm_120a", FIXED), ("sm_121", FIXED), ("sm_100a", PTX), ("sm_89", PTX)])
def test_wrapper_rewrites_only_sm12x(fake_ptxas, tmp_path, arch, text):
    wrapper, _ = tp._write_wrapper(fake_ptxas)
    assert wrapper.startswith(str(tmp_path / "home"))
    source = tmp_path / "k.ptx"
    source.write_text(PTX)
    out = subprocess.run([wrapper, "-v", f"--gpu-name={arch}", str(source), "-o", "x"], capture_output = True, text = True)
    assert (out.returncode, out.stdout) == (7, text)
    version = subprocess.run([wrapper, "--version"], capture_output = True, text = True).stdout
    assert "release 13.3" in version and tp._DIVISION_TAG in version


@pytest.mark.skipif(sys.platform == "win32", reason = "a shell script")
def test_wrapper_without_a_writable_home(fake_ptxas, tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("TRITON_HOME", str(tmp_path / "file"))
    assert os.path.isfile(tp._write_wrapper(fake_ptxas)[0])


@pytest.mark.skipif(sys.platform == "win32", reason = "a shell script")
@pytest.mark.parametrize("missing", ["sh", "sed", "rewrite", "exec"])
def test_wrapper_that_cannot_work_is_not_used(fake_ptxas, monkeypatch, missing):
    if missing == "sh": monkeypatch.setattr(tp, "_WRAPPER", tp._WRAPPER.replace("#!/bin/sh", "#!/no/such/sh"))
    if missing == "sed": monkeypatch.setattr(tp.shutil, "which", lambda name: None)
    if missing == "rewrite": monkeypatch.setattr(tp.shutil, "which", lambda name: "/bin/true")
    if missing == "exec": monkeypatch.setattr(tp.os, "chmod", lambda *args: None)  # a noexec folder answers the same way
    wrapper, why = tp._write_wrapper(fake_ptxas)
    assert wrapper is None and why


def test_only_sm12x_on_nvidia_gets_it(tmp_path):
    code = """
before = dict(os.environ)
for args in (((10, 0),), ((8, 9),), ((7, 5),), ((12, 0), None)):
    card(*args); assert tp.fix_sm120_division() is None
os.environ["UNSLOTH_SM120_DIVISION_FIX"] = "0"
card((12, 0)); assert tp.fix_sm120_division() is None
del os.environ["UNSLOTH_SM120_DIVISION_FIX"]
assert dict(os.environ) == before
card((12, 1)); print(tp.fix_sm120_division())
first = dict(os.environ)
assert tp.fix_sm120_division() and dict(os.environ) == first  # a child process, or a second import
"""
    assert _run(code, tmp_path) == ["triton" if sys.platform == "win32" else "ptxas"]


_BUILD = KERNEL + '''
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
card((12, 0))
def build(divide):
    types = {"out": "*i32", "n": "i32", "count": "i64", "step": "i64", "DIVIDE": "constexpr", "XBLOCK": "constexpr"}
    source = ASTSource(rows, types, {"DIVIDE": divide, "XBLOCK": 1024}, {})
    kernel = triton.compile(source, target = GPUTarget("cuda", 120, 32), options = dict(num_warps = 4))
    return kernel.hash, kernel.asm["cubin"]
before = build(False) + build(True)
where = tp.fix_sm120_division()
after = build(False) + build(True)
tag = torch.compiler.config.cache_key_tag if hasattr(torch.compiler.config, "cache_key_tag") else tp._DIVISION_TAG
assert tp._DIVISION_TAG in tag.split(",")
assert before[0] != after[0] and before[2] != after[2]
print(where, b"rem_s64" in before[1], b"rem_s64" in after[1], before[3] == after[3])
'''


@pytest.mark.parametrize("where", ["ptxas", "triton"])
def test_rewrite_reaches_the_machine_code(tmp_path, where):
    """Fails without the guard: the machine code calls ptxas's 64-bit remainder routine, and the division stays as it was."""
    if where == "ptxas" and sys.platform == "win32": pytest.skip("Windows patches Triton")
    no_wrapper = "tp._write_wrapper = lambda ptxas: (None, 'no shell')\n" if where == "triton" else ""
    out = _run(no_wrapper + _BUILD, tmp_path)
    assert out[-4:] == [where, "True", "False", "False"]
    assert ("shell)." in out) == (where == "triton" and sys.platform != "win32")  # says why


def test_a_failure_builds_as_before(tmp_path):
    code = "tp._patch_triton_backend = tp._write_wrapper = lambda *args: 1 / 0\n" + _BUILD
    code = code.replace("in tag.split", "not in tag.split").replace("!= after", "== after")
    out = _run(code, tmp_path)
    assert out[-4:] == ["None", "True", "True", "True"] and "ZeroDivisionError:" in " ".join(out)


@pytest.mark.skipif(sys.platform == "win32", reason = "Windows patches Triton")
def test_the_users_own_ptxas_stays_in_use(tmp_path, monkeypatch):
    monkeypatch.setenv("OWN_PTXAS", str(tmp_path / "my ptxas"))
    code = """
import inspect, shutil
from triton.backends import backends
card((12, 0))
inner = backends["nvidia"].compiler.make_cubin.__globals__
def now():
    get = inner["get_ptxas"]
    found = get(120) if inspect.signature(get).parameters else get()
    return found[0] if isinstance(found, tuple) else found.path
own = os.environ["OWN_PTXAS"]
shutil.copy(now(), own)
for name in ("TRITON_PTXAS_PATH", "TRITON_PTXAS_BLACKWELL_PATH", "TRITON_PTXAS-BLACKWELL_PATH"): os.environ[name] = own
for name in ("get_ptxas", "_path_to_binary"): getattr(inner.get(name), "cache_clear", lambda: None)()
print(tp.fix_sm120_division(), own in open(now()).read())
"""
    assert _run(code, tmp_path) == ["ptxas", "True"]


_GPU = '''
if not (torch.cuda.is_available() and torch.version.cuda): print("NOCARD"); sys.exit()
''' + KERNEL + '''
tp.fix_sm120_division()
n = 512 * 64 * 64
x = torch.arange(n)
for divide, first in ((False, (x // 512) % 64), (True, (x // 512) // 64)):
    want = (first + x // 32768 - 127).int()
    for block in (512, 1024, 2048, 4096):
        for warps in (1, 4):
            out = torch.zeros(n, dtype = torch.int32, device = "cuda")
            rows[(triton.cdiv(n, block),)](out, n, 64, 32768, DIVIDE = divide, XBLOCK = block, num_warps = warps)
            wrong = (out.cpu() != want).view(-1, 512).any(1).sum().item()
            assert wrong == 0, (divide, block, warps, wrong)
# DeepSeek-V4.1's sliding window: token t reads the 127 slots before it. Inductor's own kernel, block size and compile workers.
def window(kv):
    rows = kv.shape[1] - 1
    end = torch.arange(rows, device = kv.device)[:, None]
    slots = (end - 127).clamp(min = 0) + torch.arange(min(rows, 128), device = kv.device)
    return kv[torch.zeros(1, 1, 1, dtype = torch.long, device = kv.device), torch.where(slots > end, rows, slots)[None]]
for s in (65, 66, 131):
    kv = torch.arange(s, device = "cuda").float()[None, :, None].repeat(1, 1, 512)
    assert torch.equal(torch.compile(window, dynamic = True)(kv), window(kv)), s
print("RIGHT")
'''


def test_rows_on_this_card(tmp_path):
    out = _run(_GPU, tmp_path)[-1]
    if out == "NOCARD": pytest.skip("needs an NVIDIA GPU")
    assert out == "RIGHT"
