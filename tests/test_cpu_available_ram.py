# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import builtins

import pytest


def _fake_tree(tmp_path, monkeypatch, cgroup_line, files):
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc" / "meminfo").write_text("MemTotal: 67108864 kB\nMemAvailable: 50331648 kB\n")  # 48 GiB free
    (tmp_path / "proc" / "cgroup").write_text(cgroup_line)
    for rel, text in files.items():
        path = tmp_path / "cg" / rel
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(text)
    real_open = builtins.open

    def fake_open(file, *args, **kwargs):
        name = str(file)
        if name == "/proc/meminfo":
            name = str(tmp_path / "proc" / "meminfo")
        elif name == "/proc/self/cgroup":
            name = str(tmp_path / "proc" / "cgroup")
        elif name.startswith("/sys/fs/cgroup"):
            name = str(tmp_path / "cg") + name[len("/sys/fs/cgroup"):]
        return real_open(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", fake_open)


GiB = 1 << 30


@pytest.mark.parametrize("files, expected", [
    ({"jobs/memory.max": str(8 * GiB), "jobs/memory.current": str(6 * GiB),
      "jobs/train/memory.max": "max", "jobs/train/memory.current": str(GiB)}, 2 * GiB),
    ({"jobs/memory.max": str(8 * GiB), "jobs/memory.current": str(GiB),
      "jobs/train/memory.max": str(3 * GiB), "jobs/train/memory.current": str(GiB)}, 2 * GiB),
    # The read model file counts as used but is reclaimable; mapped libraries stay.
    ({"jobs/train/memory.max": str(4 * GiB), "jobs/train/memory.current": str(3 * GiB),
      "jobs/train/memory.stat": f"anon {GiB}\ninactive_file {GiB}\nactive_file {GiB}\n"}, 2 * GiB),
    ({"jobs/memory.max": "max", "jobs/memory.current": "0", "jobs/train/memory.max": "max",
      "jobs/train/memory.current": "0"}, 48 * GiB),
    ({}, 48 * GiB),
])
def test_available_ram_caps_by_every_cgroup_ancestor(tmp_path, monkeypatch, files, expected):
    from unsloth_zoo.cpu import runtime
    _fake_tree(tmp_path, monkeypatch, "0::/jobs/train\n", files)
    assert runtime.available_ram() == expected
