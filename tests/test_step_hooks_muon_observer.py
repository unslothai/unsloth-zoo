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

"""Zoo's global optimizer step hooks (MoE readiness epoch, CPU causal-pad verdicts) are pure counters marked
_unsloth_step_observer, so Unsloth's Muon distributed_ns still splits Newton-Schulz across DDP ranks with them
registered, bitwise equal to a local step."""
import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import datetime  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

TESTS = os.path.dirname(os.path.abspath(__file__))
SHAPES = [(48, 32), (48, 48), (48, 48), (16, 48), (24, 40), (48,)]
STEPS = 3


def _muon_path():
    root = os.environ.get("UNSLOTH_SRC")
    if not root:
        spec = importlib.util.find_spec("unsloth")  # locates the package without importing it
        if spec is None or not spec.submodule_search_locations:
            return None
        root = os.path.dirname(list(spec.submodule_search_locations)[0])
    path = os.path.join(root, "unsloth", "optimizers", "muon.py")
    return path if os.path.exists(path) else None


def _load_muon():
    path = _muon_path()
    spec = importlib.util.spec_from_file_location("_zoo_observer_muon", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _zoo_hooks():
    from unsloth_zoo.cpu import ops
    from unsloth_zoo.temporary_patches import moe_ready_epoch
    return {"moe_ready_epoch": moe_ready_epoch._step_hook, "cpu_causal_pad": ops.invalidate_causal_pad_verdicts}


def test_zoo_step_hooks_are_marked_observers():
    for name, hook in _zoo_hooks().items():
        assert getattr(hook, "_unsloth_step_observer", False) is True, name


def test_registered_step_hooks_are_all_marked():
    import re
    root = os.path.dirname(TESTS)
    for path in ("unsloth_zoo/cpu/ops.py", "unsloth_zoo/temporary_patches/moe_ready_epoch.py"):
        source = open(os.path.join(root, path), encoding = "utf-8").read()
        names = set(re.findall(r"register_optimizer_step_(?:pre|post)_hook\((\w+)\)", source))
        assert names, path
        for name in names:
            assert f"{name}._unsloth_step_observer = True" in source, (path, name)


def _run(M, seed, **kwargs):
    g = torch.Generator().manual_seed(seed)
    params = [torch.nn.Parameter(torch.randn(s, generator = g) * 0.1) for s in SHAPES]
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "use_muon": True},
        {"params": [p for p in params if p.ndim < 2], "use_muon": False},
    ]
    opt = M.UnslothMuon(groups, lr = 0.02, weight_decay = 0.1, ns_dtype = torch.float32, **kwargs)
    for step in range(STEPS):
        gg = torch.Generator().manual_seed(1000 * seed + step)
        for p in params:
            p.grad = torch.randn(p.shape, generator = gg)
        opt.step()
    return params


def _worker(rank, world, port, out, which):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        import torch.distributed as dist
        from torch.optim.optimizer import register_optimizer_step_post_hook

        dist.init_process_group("gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 60))
        M = _load_muon()
        handles = [register_optimizer_step_post_hook(h) for n, h in _zoo_hooks().items() if which in (n, "both")]
        calls, ns = [], M._orthogonalize_owned

        def counted(holder, *args, **kwargs):
            calls.append(holder[0].shape[0])
            return ns(holder, *args, **kwargs)

        M._orthogonalize_owned = counted
        owned = _run(M, 0, distributed_ns = True, process_group = dist.group.WORLD)
        owned_calls = list(calls)
        calls.clear()
        local = _run(M, 0, distributed_ns = False)
        out.put(dict(
            rank = rank, owned_calls = owned_calls, local_calls = list(calls),
            equal = all(torch.equal(a, b) for a, b in zip(owned, local)),
        ))
        for h in handles:
            h.remove()
        dist.barrier()
        dist.destroy_process_group()
    except BaseException:
        out.put(dict(rank = rank, error = traceback.format_exc()))
        raise


@pytest.mark.skipif(_muon_path() is None, reason = "needs unsloth's optimizers/muon.py (set UNSLOTH_SRC)")
@pytest.mark.skipif(not torch.distributed.is_available(), reason = "needs torch.distributed")
@pytest.mark.parametrize("which", ["moe_ready_epoch", "cpu_causal_pad", "both"])
def test_muon_distributed_ns_splits_with_zoo_step_hooks(which):
    import torch.multiprocessing as mp
    M = _load_muon()
    if not hasattr(M, "_vetoing_hooks"):
        pytest.skip("this unsloth's Muon has no distributed_ns observer support")
    sys.path.insert(0, TESTS)
    from _rendezvous_port import free_port

    world = 2
    out = mp.get_context("spawn").Queue()
    try:
        mp.start_processes(_worker, args = (world, free_port(), out, which), nprocs = world, join = True,
                           start_method = "spawn")
    finally:
        rows = []
        while not out.empty():
            rows.append(out.get(timeout = 5))
        errors = [r["error"] for r in rows if "error" in r]
        assert not errors, errors
    assert len(rows) == world
    for r in rows:
        assert r["equal"], r
        # Split: each rank orthogonalizes only its share, together exactly the local work.
        assert sum(r["owned_calls"]) < sum(r["local_calls"]), r
    assert sum(sum(r["owned_calls"]) for r in rows) == sum(rows[0]["local_calls"])
