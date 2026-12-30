# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""RX 9070 / R9700: hipBLASLt's size tables are changed to avoid matmul kernels with wrong results."""

import contextlib
import hashlib
import importlib.util
import io
import json
import mmap
import os
import pathlib
import re
import struct
import subprocess
import sys
import types
import zlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("_rocm_gemm_tables_under_test", ROOT / "unsloth_zoo" / "rocm_gemm_tables.py")
gt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gt)

GOOD, BAD = "Cijk_Ailk_Bljk_BBS_BH_MT64x64x32_MI16x16x1_SN", "Cijk_Ailk_Bljk_BBS_BH_MT128x128x32_MI16x16x1_SN"
OTHER = "Cijk_Ailk_Bljk_BBS_BH_MT16x16x32_MI16x16x1_SN"
NAME = "TensileLibrary_BB_BB_HA_Bias_SAV_UA_Type_BB_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat"


def pack(x):
    """msgpack as Tensile writes it: shortest form, numbers of kernels in 5 bytes."""
    if isinstance(x, dict):
        assert len(x) < 16
        return bytes([0x80 | len(x)]) + b"".join(pack(k) + pack(v) for k, v in x.items())
    if isinstance(x, list):
        return b"\xdc" + struct.pack(">H", len(x)) + b"".join(map(pack, x)) if len(x) > 15 else \
            bytes([0x90 | len(x)]) + b"".join(map(pack, x))
    if isinstance(x, str):
        b = x.encode()
        return (bytes([0xa0 | len(b)]) if len(b) < 32 else b"\xd9" + bytes([len(b)])) + b
    if isinstance(x, float):
        return b"\xcb" + struct.pack(">d", x)
    if x < 128:
        return bytes([x])
    if x < 256:
        return b"\xcc" + bytes([x])
    return b"\xcd" + struct.pack(">H", x) if x < 65536 else b"\xce" + struct.pack(">I", x)


def unpack(b, i = 0):
    t = b[i]
    if t < 0x80:
        return t, i + 1
    if t in (0xcc, 0xcd, 0xce):
        n = {0xcc: 1, 0xcd: 2, 0xce: 4}[t]
        return int.from_bytes(b[i + 1:i + 1 + n], "big"), i + 1 + n
    if t == 0xcb:
        return struct.unpack(">d", b[i + 1:i + 9])[0], i + 9
    if 0xa0 <= t < 0xc0 or t == 0xd9:
        n, i = (t & 31, i + 1) if t != 0xd9 else (b[i + 1], i + 2)
        return b[i:i + n].decode(), i + n
    if t >> 4 == 8:
        out, i = {}, i + 1
        for _ in range(t & 15):
            k, i = unpack(b, i)
            out[k], i = unpack(b, i)
        return out, i
    n, i = (t & 15, i + 1) if t != 0xdc else (int.from_bytes(b[i + 1:i + 3], "big"), i + 3)
    out = []
    for _ in range(n):
        x, i = unpack(b, i)
        out.append(x)
    return out, i


def library(kernels, table, matching = "GridBasedMatching"):
    solutions = [{"name": n, "kernelName": n, "index": i, "ideals": {}, "linearModel": {}} for i, n in kernels.items()]
    rows = [{"predicate": {"type": matching}, "library": {"type": "Matching", "table": table, "distance": "x"}}]
    return pack({"solutions": solutions, "library": {"type": "Problem", "rows": rows}})


KERNELS = {107283: GOOD, 107284: BAD, 107285: OTHER, 107286: GOOD}
TABLE = [
    {"key": [512, 1024, 1, 16384], "index": 107284},
    {"key": [512, 1024, 1, 8192], "index": 107286},
    {"key": [64, 64, 1, 32], "index": 107283},
    {"key": [100, 90, 1, 32], "index": 107284, "speed": 2.5},
    {"key": [4096, 16, 1, 1024], "index": 107285},
] + [{"key": [n, 7, 1, 200], "index": 107285} for n in range(1, 20)]


SLOW_TABLE = [
    {"key": [2112, 4096, 1, 4096], "index": 107285},
    {"key": [4096, 1088, 1, 2048], "index": 107285},
    {"key": [2112, 4160, 1, 8192], "index": 107286},
    {"key": [4160, 1088, 1, 2048], "index": 107283},
    {"key": [128, 4096, 1, 4096], "index": 107285},
    {"key": [2112, 4096, 1, 64], "index": 107285},
    {"key": [2112, 1024, 1, 4096], "index": 107285},
    {"key": [4096, 4096, 1, 4096], "index": 107286},
]


def table_of(data):
    return unpack(data)[0]["library"]["rows"][0]["library"]["table"]


def test_only_the_bad_entries_change():
    data = library(KERNELS, TABLE)
    assert table_of(data) == TABLE
    new = gt.patched_table(data)
    assert len(new) == len(data)
    before, after = unpack(data)[0], unpack(new)[0]
    assert after["solutions"] == before["solutions"]
    want = [dict(e) for e in TABLE]
    want[0]["index"], want[3]["index"] = 107286, 107283  # the nearest size that uses a good kernel
    assert table_of(new) == want


def test_4096_columns_or_rows_get_the_kernels_beside_them():
    data = library(KERNELS, SLOW_TABLE)
    want = [dict(e) for e in SLOW_TABLE]
    want[0]["index"], want[1]["index"] = 107286, 107283
    for right in (gt.GOOD, gt.GOOD + gt.BAD):
        new = gt.faster_table(data, right)
        assert table_of(new) == want and unpack(new)[0]["solutions"] == unpack(data)[0]["solutions"]
        assert gt._proven(data, new, slow = True) and not gt._proven(data, new) and gt._proven(data, data, slow = True)
    near = [*SLOW_TABLE, {"key": [2112, 4160, 1, 4096], "index": 107283}]
    assert table_of(gt.faster_table(library(KERNELS, near), gt.GOOD))[0]["index"] == 107286


def test_4096_never_gets_a_kernel_with_wrong_results():
    beside = [{**e, "index": 107284} if 4160 in e["key"] else e for e in SLOW_TABLE]
    data = library(KERNELS, beside)
    assert gt.faster_table(data, gt.GOOD) == data
    new = gt.faster_table(data, gt.GOOD + gt.BAD)  # right since ROCm 7.14
    assert [e["index"] for e in table_of(new)[:2]] == [107284, 107284]
    assert gt._proven(data, new, wrong = False, slow = True) and not gt._proven(data, new, slow = True)
    safe = gt.faster_table(gt.patched_table(data), gt.GOOD)
    assert gt.entries_left(safe) == [] and gt._proven(data, safe, slow = True)


def test_4096_leaves_other_products_alone():
    turned = {n: name.replace("Ailk_Bljk", "Alik_Bljk") for n, name in KERNELS.items()}
    for data in (library(turned, SLOW_TABLE), library(KERNELS, TABLE), library(KERNELS, SLOW_TABLE[:2])):
        assert gt.faster_table(data, gt.GOOD) == data
    number = {**KERNELS, 70000: GOOD}
    del number[107283], number[107286]
    small = {n % 65536: name for n, name in number.items() if n != 70000} | {70000: GOOD}
    table = [{**e, "index": 70000 if e["index"] in (107283, 107286) else e["index"] % 65536} for e in SLOW_TABLE]
    data = library(small, table)
    assert gt.faster_table(data, gt.GOOD) == data


def test_second_name_of_a_kernel():
    """ROCm 10.2 names the source of a kernel too."""
    data = library(KERNELS, TABLE)
    for name in (GOOD, BAD, OTHER):
        one = pack("kernelName") + pack(name)
        data = data.replace(one, one[:-1] + one[-1:] + pack("customKernel") + pack({"name": name + "1_v2"}))
    data = data.replace(b"\x85\xa4name" + pack(GOOD), b"\x86\xa4name" + pack(GOOD))
    for name in (BAD, OTHER):
        data = data.replace(b"\x85\xa4name" + pack(name), b"\x86\xa4name" + pack(name))
    assert unpack(data)[0]["solutions"][1]["customKernel"] == {"name": BAD + "1_v2"}
    assert table_of(gt.patched_table(data)) == table_of(gt.patched_table(library(KERNELS, TABLE)))


def test_rocm_10_layout(install):
    torch, source, root = install
    for p in list(source.iterdir()):
        chip = source / ("gfx1200" if "gfx1200" in p.name else "gfx1201")
        chip.mkdir(exist_ok = True)
        (chip / (p.name + ".zlib")).write_bytes(zlib.compress(p.read_bytes()))
        p.unlink()
    env = {}
    assert gt.protect(torch, {"gfx1201"}, env, root, say = lambda _: None) == "tables"
    folder = pathlib.Path(env[gt.LIBPATH])
    # hipBLASLt does not look into chip subfolders where the variable is set.
    assert sorted(p.name for p in folder.iterdir()) == list(gt._files(source))
    assert not any(p.is_dir() for p in folder.iterdir())
    new = zlib.decompress((folder / (NAME + ".zlib")).read_bytes())
    assert new == gt.patched_table(library(KERNELS, TABLE)) and gt.entries_left(new) == []
    assert len(gt.entries_left(library(KERNELS, TABLE))) == 2


def test_not_needed_is_remembered(install, monkeypatch):
    torch, source, root = install
    clean = library({1000: GOOD, 1001: OTHER}, [{"key": [4, 4, 1, 4], "index": 1001}])
    for p in source.iterdir():
        if "_BB_" in p.name:
            p.write_bytes(clean)
    env, said = {}, []
    assert gt.protect(torch, {"gfx1201"}, env, root, say = said.append) == "not needed"
    monkeypatch.setattr(gt, "patched_table", None)
    assert gt.protect(torch, {"gfx1201"}, env, root, say = said.append) == "not needed"
    assert env == {} and said == []


def test_right_tables_need_no_folder(install, monkeypatch):
    """A home that cannot be written must not cost the fast kernels where no kernel is wrong."""
    torch, source, root = install
    for p in source.iterdir():
        if "_BB_" in p.name:
            p.write_bytes(library({1000: GOOD, 1001: OTHER}, [{"key": [4, 4, 1, 4], "index": 1001}]))

    def refuse(*_a, **_k):
        raise PermissionError("read-only")
    monkeypatch.setattr(gt.os, "makedirs", refuse)
    env, said = {}, []
    assert gt.protect(torch, {"gfx1201"}, env, root, say = said.append) == "not needed"
    assert env == {} and said == []


@pytest.mark.parametrize("closed", [False, True])
def test_the_line_cannot_stop_the_import(install, monkeypatch, closed):
    torch, _, root = install

    def refuse(*_a, **_k):
        raise PermissionError(13, "read-only", "C:\\Users\\\u0141ukasz")
    monkeypatch.setattr(gt.tempfile, "mkdtemp", refuse)
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding = "cp1252", write_through = True)
    if closed:
        out.close()
    monkeypatch.setattr(sys, "stdout", out)
    env = {}
    how = gt.protect(torch, {"gfx1201"}, env, root)
    monkeypatch.undo()
    assert how == "rocblas" and env == {gt.USE_HIPBLASLT: "0"}
    assert closed or raw.getvalue().count(b"\n") == 1 and b"u0141ukasz" in raw.getvalue()


def test_one_line_per_run(install, monkeypatch):
    torch, _, root = install
    torch.version = types.SimpleNamespace(hip = "7.13.99004", rocm = "7.13.0")
    said = []
    assert gt.protect(torch, {"gfx1201"}, {}, root, say = said.append) == "tables"
    assert gt.protect(torch, {"gfx1201"}, {"LOCAL_RANK": "1"}, root, say = said.append) == "tables"
    monkeypatch.setattr(gt.multiprocessing, "parent_process", lambda: "a process")
    assert gt.protect(torch, {"gfx1201"}, {}, root, say = said.append) == "tables"
    assert len(said) == 1 and "\n" not in said[0]
    assert "ROCm 7.13.0" in said[0] and "ROCm 7.14 or newer" in said[0] and f"{gt.ENV}=0" in said[0]


def test_child_with_its_own_rocm(install):
    torch, _, root = install
    env = {"PATH": "/bin"}
    gt.protect(torch, {"gfx1201"}, env, root, say = lambda _: None)
    assert gt.LIBPATH in env and gt.without_our_tables(env, root) == {"PATH": "/bin"}
    mine = {gt.LIBPATH: "/my/own"}
    assert gt.without_our_tables(mine, root) == mine


START = """
import importlib.util, sys, types
spec = importlib.util.spec_from_file_location("gt", sys.argv[1])
gt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gt)
env = {}
sys.stdin.readline()
print(gt.protect(types.SimpleNamespace(__file__ = sys.argv[2]), {"gfx1201"}, env, sys.argv[3], say = lambda _: None), env[gt.LIBPATH])
"""


def test_many_processes_at_once(install):
    torch, source, root = install
    run = [subprocess.Popen([sys.executable, "-c", START, gt.__file__, torch.__file__, root], stdin = subprocess.PIPE,
                            stdout = subprocess.PIPE, text = True) for _ in range(6)]
    for p in run:
        p.stdin.write("\n")
        p.stdin.flush()
    got = {p.communicate(timeout = 120)[0].strip() for p in run}
    assert len(got) == 1 and all(p.returncode == 0 for p in run)
    how, folder = got.pop().split(" ", 1)
    assert how == "tables" and os.listdir(root) == [os.path.basename(folder)]
    assert list(gt._files(folder)) == list(gt._files(source))


def test_no_bad_kernel_no_change():
    data = library({1000: GOOD, 1001: OTHER}, [{"key": [4, 4, 1, 4], "index": 1001}])
    assert gt.patched_table(data) is data


def test_list_of_exact_sizes_without_a_good_kernel():
    table = [{"key": [1280, 77, 1, 1280], "index": 107284, "speed": 1.5}, {"key": [128, 5, 1, 9], "index": 107285, "speed": 1.0}]
    data = library({107284: BAD, 107285: OTHER}, table, "EqualityMatching")
    got = table_of(gt.patched_table(data))
    assert got == [{"key": [0, 0, 0, 0], "index": 107284, "speed": 1.5}, table[1]]


@pytest.mark.parametrize("data", [
    library({107284: BAD, 107285: OTHER}, [{"key": [4, 4, 1, 4], "index": 107284}]),  # no good kernel, nearest size wins
    library(KERNELS, [{"key": [4, 4, 1, 4], "index": 107999}]),  # a kernel the file does not list
    library(KERNELS, TABLE).replace(b"\xa6ideals", b"\xa6idealz"),
    library(KERNELS, TABLE).replace(b"\x92\xa3key", b"\x92\xa3kex", 1) + b"\xa3key",  # an entry of another form
])
def test_unknown_layout_is_refused(data):
    with pytest.raises(ValueError):
        gt.patched_table(data)


def _open(path, *args, **kwargs):
    if path == "/proc/self/maps":
        raise OSError("hidden")
    return open(path, *args, **kwargs)


@pytest.fixture(autouse = True)
def no_card_of_this_machine(monkeypatch):
    """On a Radeon this process has loaded the real hipBLASLt, and `import unsloth_zoo` has set its folder."""
    monkeypatch.setattr(gt, "open", _open, raising = False)
    for name in (gt.LIBPATH, gt.USE_HIPBLASLT, gt.ENV, gt.ENV_FAST):
        monkeypatch.delenv(name, raising = False)


@pytest.fixture
def install(tmp_path):
    folder = tmp_path / "site" / "torch" / "lib" / "hipblaslt" / "library"
    folder.mkdir(parents = True)
    (folder / NAME).write_bytes(library(KERNELS, TABLE))
    (folder / NAME.replace("BB", "SS")).write_bytes(library(KERNELS, TABLE))
    (folder / NAME.replace("gfx1201", "gfx1200")).write_bytes(library(KERNELS, TABLE))
    (folder / "TensileLibrary_lazy_gfx1201.dat").write_bytes(b"lazy")
    (folder / "Kernels.so-000-gfx1201.hsaco").write_bytes(b"code")
    return types.SimpleNamespace(__file__ = str(tmp_path / "site" / "torch" / "__init__.py")), folder, str(tmp_path / "cache")


def test_folder(install):
    torch, source, root = install
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    env = {}
    assert gt.protect(torch, {"gfx1201", "gfx1036"}, env, root) == "tables"
    folder = pathlib.Path(env[gt.LIBPATH])
    assert gt.USE_HIPBLASLT not in env and folder.parent == pathlib.Path(root)
    assert {p.name for p in folder.iterdir()} == set(before)
    changed = [p.name for p in folder.iterdir() if p.read_bytes() != before[p.name]]
    assert changed == [NAME]
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before
    stamp = folder.stat().st_mtime_ns
    again = {gt.LIBPATH: str(folder)}  # inherited from a parent process
    assert gt.protect(torch, {"gfx1201"}, again, root) == "tables" and again == env
    assert folder.stat().st_mtime_ns == stamp and len(os.listdir(root)) == 1
    stamp, data = (source / NAME).stat().st_mtime_ns, (source / NAME).read_bytes()
    (source / NAME).write_bytes(library(KERNELS, [{**TABLE[0], "index": 107286}, *TABLE[1:]]))
    assert (source / NAME).stat().st_size == len(data)
    os.utime(source / NAME, ns = (stamp, stamp))
    assert gt.protect(torch, {"gfx1201"}, again, root) == "tables" and again != env


@pytest.mark.skipif(sys.platform == "win32", reason = "reads /proc")
def test_the_loaded_library_comes_first(install, monkeypatch, tmp_path):
    torch, source, _ = install
    assert gt.library_folder(torch) == os.path.realpath(source)
    loaded = tmp_path / "rocm" / "lib"
    (loaded / "hipblaslt" / "library").mkdir(parents = True)
    (loaded / "libhipblaslt.so.1").write_bytes(b"x" * 4096)
    monkeypatch.setattr(gt, "open", open, raising = False)
    with open(loaded / "libhipblaslt.so.1", "rb") as f, mmap.mmap(f.fileno(), 0, access = mmap.ACCESS_READ):
        maps = pathlib.Path("/proc/self/maps")
        if not maps.exists() or str(loaded) not in maps.read_text(errors = "replace"):
            pytest.skip("no /proc")
        real = [line for line in maps.read_text(errors = "replace").splitlines() if "libhipblaslt.so" in line and str(loaded) not in line]
        assert real or gt.library_folder(torch) == os.path.realpath(loaded / "hipblaslt" / "library")


def know(monkeypatch, *tables, version = (7, 14)):
    monkeypatch.setattr(gt, "FAST_TABLES", {version: {hashlib.sha256(t).hexdigest() for t in tables}})


def test_the_measured_tables():
    assert set(gt.FAST_TABLES) == {(7, 13), (7, 14), (7, 15), (7, 16), (7, 17)}
    assert all(len(v) == 4 and all(re.fullmatch("[0-9a-f]{64}", h) for h in v) for v in gt.FAST_TABLES.values())


def rocm(torch, hip, name):
    torch.version, torch.__version__ = types.SimpleNamespace(hip = hip, rocm = name), "2.11.0+rocm" + name
    return torch


@pytest.mark.parametrize("env", [{}, {gt.ENV_FAST: "0"}, {gt.ENV: "0"}])
def test_4096_with_a_rocm_whose_kernels_are_right(install, monkeypatch, env):
    torch, source, root = install
    torch, data = rocm(torch, "7.14.60850", "7.14.1"), library(KERNELS, TABLE + SLOW_TABLE)
    for p in source.iterdir():
        if "_Ailk_Bljk_" in p.name:
            p.write_bytes(data)
    know(monkeypatch, data)
    said, start = [], dict(env)
    how = gt.protect(torch, {"gfx1201"}, env, root, say = said.append)
    assert said == []
    if start:
        assert how == ("off" if gt.ENV in start else "not needed") and env == start and not os.path.isdir(root)
        return
    folder = pathlib.Path(env[gt.LIBPATH])
    assert how == "faster" and [p.name for p in folder.iterdir() if p.read_bytes() != (source / p.name).read_bytes()] == [NAME]
    assert (folder / NAME).read_bytes() == gt.faster_table(data, gt.GOOD + gt.BAD) != data
    again = dict(env)
    assert gt.protect(torch, {"gfx1201"}, again, root, say = said.append) == "faster" and again == env and len(os.listdir(root)) == 1
    assert gt.protect(torch, {"gfx1200"}, {}, root) is None


@pytest.mark.parametrize("hip, name, how", [("7.13.99004", "7.13.0", "tables"), ("7.14.60850", "7.14.1", "not needed"),
                                            ("7.17.26434", "10.2", "not needed"), ("7.2.26015", "7.2", "tables")])
def test_4096_only_in_the_measured_tables(install, monkeypatch, hip, name, how):
    torch, source, root = install
    data = library(KERNELS, TABLE + SLOW_TABLE)
    (source / NAME).write_bytes(data)
    other = data.replace(b"\xa8distance\xa1x", b"\xa8distance\xa1y")
    assert len(other) == len(data) and other != data
    version = tuple(map(int, hip.split(".")[:2]))
    for tables in ({version: {hashlib.sha256(other).hexdigest()}}, {(9, 9): {hashlib.sha256(data).hexdigest()}}):
        monkeypatch.setattr(gt, "FAST_TABLES", tables)
        env = {}
        assert gt.protect(rocm(torch, hip, name), {"gfx1201"}, env, root, say = lambda _: None) == how
        assert (gt.LIBPATH in env) == (how == "tables")
        assert not env or (pathlib.Path(env[gt.LIBPATH]) / NAME).read_bytes() == gt.patched_table(data)


def card_with_a_measured_table():
    import torch

    return torch.cuda.is_available() and gt._version(torch)[0] in gt.FAST_TABLES \
        and str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")).split(":")[0] in gt.ARCHES


def test_4096_forward_and_backward_on_the_card():
    if not card_with_a_measured_table():
        pytest.skip("needs an R9700 or RX 9070 with a measured ROCm")
    code = """if 1:
        import json, torch, unsloth_zoo
        from torch.profiler import ProfilerActivity, profile
        def kernels(run):
            with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
                out = run()
                torch.cuda.synchronize()
            return out, sorted({e.name for e in p.events() if "Cijk_" in e.name})
        said = {}
        for wide, out in ((4096, 14336), (4096, 128), (2048, 14336)):
            layer = torch.nn.Linear(wide, out, bias = False, device = "cuda", dtype = torch.bfloat16).requires_grad_(False)
            x = torch.ones(1024, wide, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
            y, forward = kernels(lambda: layer(x))
            said[f"{wide} {out}"] = [forward, kernels(lambda: y.backward(y.detach()))[1]]
        print("SAID", json.dumps(said))"""
    said = {}
    for fast in ("0", "1"):
        env = {**os.environ, gt.ENV_FAST: fast, "PYTHONPATH": str(ROOT)}
        out = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True, timeout = 300)
        said[fast] = json.loads(out.stdout.rsplit("SAID ", 1)[1]) if "SAID " in out.stdout else pytest.fail(out.stderr[-2000:])
    assert all(forward and backward for case in said.values() for forward, backward in case.values())
    changed = {size: [old != new for old, new in zip(said["0"][size], said["1"][size])] for size in said["0"]}
    assert changed == {"4096 14336": [False, True], "4096 128": [False, False], "2048 14336": [False, False]}


def test_4096_in_many_processes_and_with_a_read_only_install(install):
    torch, source, root = install
    data = library(KERNELS, SLOW_TABLE)
    (source / NAME).write_bytes(data)
    modes = {p: p.stat().st_mode for p in [source, *source.iterdir()]}
    for p in modes:
        p.chmod(0o555 if p.is_dir() else 0o444)
    code = f"""if 1:
        import importlib.util, sys, types
        s = importlib.util.spec_from_file_location("gt", {str(ROOT / "unsloth_zoo" / "rocm_gemm_tables.py")!r})
        gt = importlib.util.module_from_spec(s); s.loader.exec_module(gt)
        gt.FAST_TABLES = {{(7, 14): {{{hashlib.sha256(data).hexdigest()!r}}}}}
        torch = types.SimpleNamespace(__file__ = {torch.__file__!r}, version = types.SimpleNamespace(hip = "7.14.1"), __version__ = "2.11.0")
        env = {{}}
        print(gt.protect(torch, {{"gfx1201"}}, env, {root!r}), env[gt.LIBPATH])"""
    try:
        runs = [subprocess.Popen([sys.executable, "-c", code], stdout = subprocess.PIPE, text = True) for _ in range(6)]
        said = {p.communicate()[0].strip() for p in runs}
    finally:
        for p, mode in modes.items():
            p.chmod(mode)
    assert len(said) == 1 and len(os.listdir(root)) == 1
    how, folder = said.pop().split(" ", 1)
    assert how == "faster" and (pathlib.Path(folder) / NAME).read_bytes() == gt.faster_table(data, gt.GOOD + gt.BAD)
    assert (source / NAME).read_bytes() == data


@pytest.mark.parametrize("fast", ["1", "0"])
def test_4096_and_wrong_kernels_together(install, monkeypatch, fast):
    torch, source, root = install
    data = library(KERNELS, TABLE + SLOW_TABLE)
    know(monkeypatch, data, version = (7, 13))
    rocm(torch, "7.13.99004", "7.13.0")
    (source / NAME).write_bytes(data)
    env = {gt.ENV_FAST: fast}
    assert gt.protect(torch, {"gfx1201"}, env, root, say = lambda _: None) == "tables"
    new, safe = (pathlib.Path(env[gt.LIBPATH]) / NAME).read_bytes(), gt.patched_table(data)
    assert new == (gt.faster_table(safe, gt.GOOD) if fast == "1" else safe) and gt.entries_left(new) == []


def test_4096_cannot_cost_the_protection(install, monkeypatch):
    torch, source, root = install
    data = library(KERNELS, TABLE + SLOW_TABLE)
    (source / NAME).write_bytes(data)
    rocm(torch, "7.13.99004", "7.13.0")
    know(monkeypatch, data, version = (7, 13))

    def fails(*_a):
        raise ValueError("another layout")
    monkeypatch.setattr(gt, "faster_table", fails)
    env = {}
    assert gt.protect(torch, {"gfx1201"}, env, root, say = lambda _: None) == "tables"
    assert gt.entries_left((pathlib.Path(env[gt.LIBPATH]) / NAME).read_bytes()) == []
    know(monkeypatch, data)
    env = {}
    assert gt.protect(rocm(torch, "7.14.60850", "7.14.1"), {"gfx1201"}, env, root) == "not needed" and env == {}


def fast_install(install, monkeypatch, hip = "7.14.60850"):
    torch, source, root = install
    data = library(KERNELS, TABLE + SLOW_TABLE)
    (source / NAME).write_bytes(data)
    version = tuple(map(int, hip.split(".")[:2]))
    know(monkeypatch, data, version = version)
    return rocm(torch, hip, "x"), source, root, gt.faster_table(data, gt.GOOD + gt.BAD) if version >= gt.RIGHT_SINCE else \
        gt.faster_table(gt.patched_table(data), gt.GOOD)


@pytest.mark.parametrize("hip, how", [("7.13.99004", "tables"), ("7.14.60850", "faster")])
@pytest.mark.parametrize("zipped", [False, True])
@pytest.mark.parametrize("damage", ["deleted", "empty", "short", "link", "all", "sudo"])
def test_a_damaged_folder_is_not_used(install, monkeypatch, hip, how, zipped, damage):
    torch, source, root, want = fast_install(install, monkeypatch, hip)
    name = NAME
    if zipped:
        name = NAME + ".zlib"
        (source / name).write_bytes(zlib.compress((source / NAME).read_bytes()))
        (source / NAME).unlink()
    env = {}
    assert gt.protect(torch, {"gfx1201"}, env, root, say = lambda _: None) == how
    first = pathlib.Path(env[gt.LIBPATH])
    table = (first / name).read_bytes()
    if damage == "sudo":
        real = gt.os.stat
        def stat(path, *a, **k):
            if os.path.dirname(str(path)) == str(first):
                raise PermissionError(13, "not yours")
            return real(path, *a, **k)
        monkeypatch.setattr(gt.os, "stat", stat)
    elif damage in ("empty", "short"):
        (first / name).write_bytes(table[:-9] if damage == "short" else b"")
    else:
        for p in list(first.iterdir()):
            if damage == "all" or p.name == {"deleted": name, "link": "Kernels.so-000-gfx1201.hsaco"}[damage]:
                p.unlink()
    for _ in range(2):
        env = {}
        assert gt.protect(torch, {"gfx1201"}, env, root, say = lambda _: None) == how
        second = pathlib.Path(env[gt.LIBPATH])
        assert second.name == first.name + "_2" and gt._read(str(second / name)) == want
        assert sorted(p.name for p in second.iterdir()) == sorted(p.name for p in source.iterdir())
    assert sorted(os.listdir(root)) == [first.name, second.name]


def test_folders_that_break_again_and_again(install, monkeypatch):
    torch, _, root, _ = fast_install(install, monkeypatch)
    for how in ("faster", "faster", "faster", "not needed", "not needed"):
        env = {}
        assert gt.protect(torch, {"gfx1201"}, env, root) == how and (gt.LIBPATH in env) == (how == "faster")
        if env:
            os.remove(os.path.join(env[gt.LIBPATH], NAME))
    assert len(os.listdir(root)) == 3


def test_no_home(install, monkeypatch, tmp_path):
    torch, _, _, want = fast_install(install, monkeypatch)
    monkeypatch.setattr(gt.os.path, "expanduser", lambda path: path)
    monkeypatch.chdir(tmp_path)
    env = {}
    assert gt.protect(torch, {"gfx1201"}, env) == "faster"
    monkeypatch.chdir(tmp_path.parent)
    assert (pathlib.Path(env[gt.LIBPATH]) / NAME).read_bytes() == want

    def deleted():
        raise FileNotFoundError(2, "No such file or directory")
    monkeypatch.setattr(gt.os, "getcwd", deleted)
    monkeypatch.setattr(gt, "_cache_root", lambda: os.path.join(gt.os.getcwd(), "~"))
    for start, how in (({}, "not needed"), ({gt.LIBPATH: "/of/a/parent"}, "user")):
        env = dict(start)
        assert gt.protect(torch, {"gfx1201"}, env) == how and env == start


@pytest.mark.parametrize("hip", ["7.13.99004", "7.14.60850", "7.99.1", "7.2.1"])
@pytest.mark.parametrize("safe, fast", [("1", "1"), ("1", "0"), ("0", "1"), ("0", "0")])
def test_both_switches(install, monkeypatch, hip, safe, fast):
    torch, source, root, _ = fast_install(install, monkeypatch)
    data, version = (source / NAME).read_bytes(), tuple(map(int, hip.split(".")[:2]))
    monkeypatch.setattr(gt, "FAST_TABLES", {v: {hashlib.sha256(data).hexdigest()} for v in ((7, 13), (7, 14))})
    wrong, measured = version < (7, 14), version in ((7, 13), (7, 14))
    start = {gt.ENV: safe, gt.ENV_FAST: fast}
    env, want = dict(start), data
    how = gt.protect(rocm(torch, hip, "x"), {"gfx1201"}, env, root, say = lambda _: None)
    if safe == "1":
        want = gt.patched_table(data) if wrong else data
        if fast == "1" and measured:
            want = gt.faster_table(want, gt.GOOD if wrong else gt.GOOD + gt.BAD)
    if want == data:
        assert how == ("off" if safe == "0" else "not needed") and env == start and not os.path.exists(root)
    else:
        assert how == ("tables" if wrong else "faster") and (pathlib.Path(env[gt.LIBPATH]) / NAME).read_bytes() == want


def test_other_cards_and_versions_read_no_file(install, monkeypatch):
    torch, _, root = install

    def read(*_a, **_k):
        raise AssertionError("a file was read")
    for name in ("library_folder", "build_folder", "_files", "_read"):
        monkeypatch.setattr(gt, name, read)
    for hip in ("7.13.99004", "7.14.60850", "7.2.1", None):
        for archs in (set(), {"gfx1200"}, {"gfx1100", "gfx1036"}, {"gfx1151"}, {"gfx90a"}, {"gfx942"}):
            env = {}
            assert gt.protect(rocm(torch, hip, "x"), archs, env, root) is None and env == {}
    assert gt.protect(rocm(torch, "7.99.1", "x"), {"gfx1201"}, env, root) == "not needed" and env == {}


@pytest.mark.parametrize("used", [False, True])
def test_4096_after_products_before_the_import(install, monkeypatch, used):
    torch, source, root = install
    (source / NAME).write_bytes(library(KERNELS, SLOW_TABLE))
    know(monkeypatch, library(KERNELS, SLOW_TABLE))
    monkeypatch.setattr(gt, "_runs_bad_kernel", None)
    env, card = {}, rocm(Card(torch.__file__, used, True), "7.14.60850", "7.14.1")
    assert gt.protect(card, {"gfx1201"}, env, root) == "faster" and gt.LIBPATH in env
    gt.check_late(card, env, say = None)
    assert (env == {}) == used and card.made == []
    assert gt.settle(card, on("cuda"), env) == (not used) and env == {}


def test_no_symbolic_links(install, monkeypatch):
    def refuse(*_a, **_k):
        raise OSError("privilege not held")
    monkeypatch.setattr(gt.os, "symlink", refuse)
    torch, source, root = install
    env = {}
    assert gt.protect(torch, {"gfx1201"}, env, root) == "tables"
    assert len(os.listdir(env[gt.LIBPATH])) == len(os.listdir(source))


@pytest.mark.parametrize("env, how", [
    ({gt.ENV: "0"}, "off"), ({gt.ENV: "rocblas"}, "rocblas"), ({gt.LIBPATH: "/my/own"}, "user"), ({gt.USE_HIPBLASLT: "1"}, "user"),
])
def test_switches(install, env, how):
    torch, _, root = install
    before = dict(env)
    assert gt.protect(torch, {"gfx1201"}, env, root) == how
    assert env == ({**before, gt.USE_HIPBLASLT: "0"} if how == "rocblas" else before)


def test_other_cards_are_left_alone(install):
    env = {}
    assert gt.protect(install[0], {"gfx1151", "gfx1100", "gfx90a"}, env, install[2]) is None and env == {}


@pytest.mark.parametrize("asked, how", [(None, None), ("1", None), ("0", None), ("all", "tables"), ("rocblas", "rocblas")])
def test_rx_9060_only_if_asked(install, asked, how):
    """Same kernels by name, but no wrong product was seen there."""
    env = {} if asked is None else {gt.ENV: asked}
    assert gt.protect(install[0], {"gfx1200"}, env, install[2], say = lambda _: None) == how
    assert len(env) == (asked is not None) + (how is not None)


@pytest.mark.parametrize("hip, rocm, version, how", [
    ("7.14.60850", "7.14.1", "2.11.0+rocm7.14.1", "not needed"), ("7.17.26434", None, "2.16.0+rocm10.2", "not needed"),
    ("8.0.1", None, "3.0.0", "not needed"), ("7.13.99004", "7.13.0", "2.11.0+rocm7.13.0", "tables"),
    ("7.2.26015", None, "2.14.1+rocm7.2", "tables"), (None, None, "2.11.0", "tables")])
def test_newer_rocm_is_left_alone(install, hip, rocm, version, how):
    torch, _, root = install
    torch.version, torch.__version__ = types.SimpleNamespace(hip = hip, rocm = rocm), version
    for asked in ("1", "all"):
        env, said = {gt.ENV: asked}, []
        assert gt.protect(torch, {"gfx1201"}, env, root, say = said.append) == how
        assert (gt.LIBPATH in env) == (how == "tables") == len(said)
        assert not said or rocm is None or f"ROCm {rocm}" in said[0]
        assert not said or "+rocm" not in version or f"ROCm {version.split('+rocm')[1]}" in said[0]
    env = {gt.ENV: "rocblas"}
    assert gt.protect(torch, {"gfx1201"}, env, root, say = lambda _: None) == "rocblas"


def test_which_good_kernel(monkeypatch):
    """A timed name matches under this file's number, up to 3 settings renamed; else neighbours."""
    kernels = {**KERNELS, 107283: GOOD + "_LDSB1_CLR1_EPS0_SIA3_SS0", 107286: GOOD + "_LDSB0_CLR0_EPS1_SIA1_SS1"}
    old = library(kernels, TABLE)

    def chosen(*timed):
        monkeypatch.setattr(gt, "PREFERRED", timed)
        new = gt.patched_table(old)
        assert gt._proven(old, new)
        return gt._read_table(new)[1][0][1]

    size = (512, 1000, 16000)
    assert chosen() == 107286
    assert chosen(("Ailk_Bljk", "MT64x64x32_LDSB1_CLR1_EPS0_SIA3_SS0", (size,))) == 107283
    assert chosen(("Ailk_Bljk", "MT64x64x32_LDSB1_CLR1_EPS0_SUM1_VWA1_PGR2", (size,))) == 107283
    assert chosen(("Ailk_Bljk", "MT64x64x32_LDSB1_CLR1_SUM1_VWA1_PGR2_NLCA1", (size,))) == 107286  # 4 of 6 are not found
    assert chosen(("Alik_Bljk", "MT64x64x32_LDSB1_CLR1_EPS0_SIA3_SS0", (size,))) == 107286
    assert chosen(("Ailk_Bljk", "MT64x64x32_LDSB1_CLR1_EPS0_SIA3_SS0", ((8, 8, 32),))) == 107286
    assert chosen(("Ailk_Bljk", "MT64x64x64_LDSB1_CLR1_EPS0_SIA3_SS0", (size,))) == 107286
    first, second = "MT64x64x32_LDSB1_CLR1_EPS0_SIA3_SS0", "MT64x64x32_LDSB0_CLR0_EPS1_SIA1_SS1"
    for lines, number in (((first, second), 107283), ((second, first), 107286), (("MT64x64x64_SS0", first), 107283)):
        assert chosen(*(("Ailk_Bljk", name, (size,)) for name in lines)) == number  # the first one that this file has
    assert gt._most_used([5, 7, 7, 5, 9]) == 5 and gt._most_used([5, 7, 7]) == 7


def test_proof_of_a_changed_table():
    old = library(KERNELS, TABLE)
    new = gt.patched_table(old)
    assert gt._proven(old, new) and not gt._proven(old, old)
    kernels, entries = gt._read_table(old)
    good = {e[1] for e in entries if gt._is(kernels[e[1]], gt.GOOD)}
    other = next(n for n, name in kernels.items() if not gt._is(name, gt.GOOD) and not gt._is(name, gt.BAD))
    bad = next(e for e in entries if gt._is(kernels[e[1]], gt.BAD))
    fine = next(e for e in entries if e[1] in good)

    def number(entry, value):
        out = bytearray(new)
        out[entry[2] + 1:entry[3]] = value.to_bytes(entry[3] - entry[2] - 1, "big")
        return bytes(out)

    assert not gt._proven(old, number(bad, bad[1]))
    assert not gt._proven(old, number(bad, other))  # a family nobody has tested
    assert not gt._proven(old, number(bad, 60000))
    assert not gt._proven(old, number(fine, next(g for g in good if g != fine[1]) if len(good) > 1 else other))
    assert not gt._proven(old, new[:-1]) and not gt._proven(old, new + b"x")
    name = new.index(b"Cijk_")
    assert not gt._proven(old, new[:name + 6] + bytes([new[name + 6] ^ 1]) + new[name + 7:])


@pytest.mark.parametrize("damage", ["check", "layout", "missing", "read-only"])
def test_falls_back_to_rocblas(install, monkeypatch, damage):
    torch, source, root = install
    if damage == "check":
        monkeypatch.setattr(gt, "patched_table", lambda data: data[:-1] + b"?")
    elif damage == "layout":
        (source / NAME).write_bytes(library(KERNELS, TABLE).replace(b"\xa6ideals", b"\xa6idealz"))
    elif damage == "missing":
        torch = types.SimpleNamespace(__file__ = os.path.join(root, "nowhere", "torch", "__init__.py"))
        monkeypatch.setattr(gt, "library_folder", lambda _t: None)
    else:
        def refuse(*_a, **_k):
            raise PermissionError("read-only")
        monkeypatch.setattr(gt.tempfile, "mkdtemp", refuse)
    env = {}
    assert gt.protect(torch, {"gfx1201"}, env, root) == "rocblas"
    assert env == {gt.USE_HIPBLASLT: "0"} and gt.STATE["error"]
    assert not os.path.isdir(root) or os.listdir(root) == []


class Card:
    """Fake torch: whether its card has run products, and which kernel names a profile shows."""

    bfloat16, version = "bf16", None

    def __init__(self, file, used, bad):
        self.__file__, self.bad, self.made = file, bad, []
        self.free = 8 << 30
        self.cuda = types.SimpleNamespace(is_initialized = lambda: True, device_count = lambda: 1,
                                          max_memory_allocated = lambda _i: 512 if used else 0,
                                          mem_get_info = lambda _device = None: (self.free, 16 << 30),
                                          synchronize = lambda: None)

    def ones(self, *size, **kw):
        self.made.append((size, kw["dtype"]))
        x = types.SimpleNamespace(sum = lambda: types.SimpleNamespace(item = lambda: 512.0))
        return type("T", (), {"__matmul__": lambda a, b: x})()


@pytest.mark.parametrize("asked", ["1", "rocblas"])
@pytest.mark.parametrize("used, bad", [(False, True), (True, False), (True, None), (True, True)])
def test_products_before_the_import(install, monkeypatch, asked, used, bad):
    torch, _, root = install
    looked = []
    monkeypatch.setattr(gt, "_runs_bad_kernel", lambda t: looked.append(1) or t.bad)
    env, said, card = {gt.ENV: asked}, [], Card(torch.__file__, used, bad)
    how = gt.protect(card, {"gfx1201"}, env, root, say = lambda _: None)
    name, value = (gt.LIBPATH, env[gt.LIBPATH]) if how == "tables" else (gt.USE_HIPBLASLT, "0")
    assert env == {gt.ENV: asked, name: value}
    gt.check_late(card, env, say = said.append)
    assert card.made == [] and len(looked) == used
    assert env == ({gt.ENV: asked} if used else {gt.ENV: asked, name: value})
    if used and bad:
        assert gt.STATE["how"] == "too late" and len(said) == 1 and said[0].endswith(f"start Python with {name}={value}")
    else:
        assert gt.STATE["how"] == how and said == []


@pytest.mark.parametrize("before, after, runs", [(300 << 20, 300 << 20, 1), (60 << 20, 60 << 20, 0), (8 << 30, 60 << 20, 0),
                                                 (None, None, 0)])
def test_no_test_product_on_a_full_card(install, monkeypatch, before, after, runs):
    """It can be the first one of its thread, and hipBLASLt ends the process when its handle does not fit."""
    import torch.profiler

    fake, _, root = install
    env, said, card = {}, [], Card(fake.__file__, True, None)
    card.free = before
    if before is None:
        card.cuda.mem_get_info = lambda _device = None: 1 / 0

    @contextlib.contextmanager
    def profile(**_):
        card.free = after  # another thread's work while the profiler starts
        yield types.SimpleNamespace(events = lambda: [])

    monkeypatch.setattr(torch.profiler, "profile", profile)
    assert gt.protect(card, {"gfx1201"}, env, root, say = lambda _: None) == "tables"
    tables = env[gt.LIBPATH]
    gt.check_late(card, env, say = said.append)
    assert len(card.made) == 2 * runs and gt.STATE["how"] == "tables"
    # Without a product here nothing may have read the setting: the process's first one still has to find it.
    assert env == ({} if runs else {gt.LIBPATH: tables})
    assert len(said) == (after == 60 << 20) and all(gt.LIBPATH in text for text in said)


def on(*devices):
    return types.SimpleNamespace(parameters = lambda: iter([types.SimpleNamespace(device = types.SimpleNamespace(type = d)) for d in devices]))


@pytest.mark.parametrize("asked", ["1", "rocblas"])
def test_settle(install, asked):
    """One small product reads the setting, not before the model is on a card."""
    torch, _, root = install
    env, card = {gt.ENV: asked}, Card(torch.__file__, True, True)
    gt.protect(card, {"gfx1201"}, env, root, say = lambda _: None)
    assert not gt.settle(card, on("cpu", "meta"), env) and len(env) == 2 and card.made == []
    card.free = 60 << 20
    assert not gt.settle(card, on("cuda"), env) and len(env) == 2 and card.made == []
    card.free = 8 << 30
    assert gt.settle(card, on("cpu", "cuda"), env) and env == {gt.ENV: asked} and card.made == [((8, 8), "bf16")]
    assert not gt.settle(card, on("cuda"), env) and len(card.made) == 1


def test_settle_leaves_the_rest(install):
    torch, _, root = install
    failing = types.SimpleNamespace(ones = lambda *_a, **_k: 1 / 0, bfloat16 = None, __file__ = torch.__file__)
    env = {}
    assert gt.protect(failing, {"gfx1201"}, env, root, say = lambda _: None) == "tables"
    assert not gt.settle(failing, on("cuda"), env) and gt.LIBPATH in env  # the first product that works will read it
    mine = {gt.LIBPATH: "/my/own"}
    assert gt.protect(torch, {"gfx1201"}, mine, root) == "user"
    assert not gt.settle(Card(torch.__file__, False, False), on("cuda"), mine) and mine == {gt.LIBPATH: "/my/own"}
    gt.STATE.clear()
    assert gt.protect(torch, {"gfx1100"}, root = root) is None
    assert not gt.settle(torch, on("cuda"))  # os.environ takes names only


@pytest.mark.parametrize("asked", ["1", "rocblas"])
def test_worker_processes_get_the_setting_after_settle(install, asked):
    """vLLM's engine runs in processes that do not import unsloth."""
    torch, _, root = install
    env, card = {gt.ENV: asked}, Card(torch.__file__, False, False)
    gt.protect(card, {"gfx1201"}, env, root, say = lambda _: None)
    protected = dict(env)
    with gt.for_children(env):
        assert env == protected
    assert env == protected and len(env) == 2  # not read here yet: it stays
    assert gt.settle(card, on("cuda"), env) and env == {gt.ENV: asked}
    child = "import os; print(os.environ.get('HIPBLASLT_TENSILE_LIBPATH') or os.environ.get('ROCBLAS_USE_HIPBLASLT'))"
    with pytest.raises(RuntimeError), gt.for_children(env):
        assert env == protected
        run = subprocess.run([sys.executable, "-c", child], env = dict(os.environ, **env), capture_output = True, text = True)
        assert run.stdout.strip() == next(v for k, v in protected.items() if k != gt.ENV)
        raise RuntimeError("the engine did not start")
    assert env == {gt.ENV: asked}
    # The caller of load_vllm starts `vllm serve`, so the setting stays until the next model settles.
    assert gt.put_back(env) and env == protected and not gt.put_back(env)
    assert gt.settle(card, on("cuda"), env) and env == {gt.ENV: asked}


def test_vllm_starts_inside_for_children():
    source = (ROOT / "unsloth_zoo" / "vllm_utils.py").read_text(encoding = "utf-8")
    start = source.index("rocm_gemm_tables.for_children():")
    assert start < source.index("AsyncLLMEngine.from_engine_args(", start) < source.index("llm = LLM(**engine_args)", start) < start + 1500
    assert "        if return_args:\n            _warn_padded_vocab_for_serve(config)\n            rocm_gemm_tables.put_back()" in source


def test_other_cards_run_nothing(install, monkeypatch):
    torch, _, root = install
    seen = []
    monkeypatch.setattr(gt, "_runs_bad_kernel", lambda _t: seen.append("profile"))
    env, card = {}, Card(torch.__file__, True, True)
    for how, archs, start in ((None, {"gfx1100"}, {}), ("off", {"gfx1201"}, {gt.ENV: "0"}), ("user", {"gfx1201"}, {gt.LIBPATH: "/mine"})):
        gt.STATE.clear()
        env = dict(start)
        assert gt.protect(card, archs, env, root, say = seen.append) == how
        gt.check_late(card, env, say = seen.append)
        with gt.for_children(env):
            assert env == start
        assert not gt.settle(card, on("cuda"), env) and env == start and card.made == seen == []


def test_every_loader_settles(monkeypatch):
    from unsloth_zoo import tokenizer_utils

    seen = []
    monkeypatch.setattr(tokenizer_utils.rocm_gemm_tables, "settle", lambda _torch, model: seen.append(model))
    model = object()
    assert tokenizer_utils.patch_tokenizer(model, None) == (model, None) and seen == [model]
    assert tokenizer_utils.patch_tokenizer(None, None) == (None, None) and seen == [model]


def test_slow_kernels_do_not_help_where_hipblaslt_is_wanted(install):
    torch, source, root = install
    env, said = {gt.ENV: "rocblas", "TORCH_BLAS_PREFER_HIPBLASLT": "1"}, []
    before = dict(env)
    assert gt.protect(torch, {"gfx1201"}, env, root, say = said.append) == "unprotected"
    assert env == before and "TORCH_BLAS_PREFER_HIPBLASLT" in said[0]
