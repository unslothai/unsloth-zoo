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

"""CPU bfloat16 stochastic rounding on DTensor weights (native FSDP2 / tensor parallel on a CPU mesh), world 2 on
gloo. Before, DTensor shards were skipped and took torch's round-to-nearest step, so a CPU-mesh FSDP2 bfloat16 full
finetune lost every update below half a bfloat16 spacing. Each rank now steps its local shard; the noise index mixes
in where the shard starts, so replicas round identically and different shards draw different noise."""

import os
import socket
import traceback

import pytest
import torch

pytest.importorskip("unsloth_zoo.cpu.stochastic_rounding")

if not hasattr(torch, "_fused_adamw_"):
    pytest.skip("torch without fused AdamW", allow_module_level = True)
if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
    pytest.skip("needs torch.distributed with gloo", allow_module_level = True)

SEED = 3407
STEPS = 3
LR = 1e-3  # below half the bfloat16 spacing at 1.0: round to nearest never moves a 1.0 weight


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init(rank, world, port):
    import datetime

    import torch.distributed as dist

    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = str(rank), WORLD_SIZE = str(world))
    dist.init_process_group("gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120))
    return dist


def _env(native):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    os.environ["UNSLOTH_CPU_SR_NATIVE"] = native
    os.environ.pop("UNSLOTH_BF16_STOCHASTIC_ROUNDING", None)


def _bits(t):
    return t.detach().contiguous().view(torch.int16)


def _dtensor_worker(rank, world, port, out, native):
    try:
        _env(native)
        dist = _init(rank, world, port)
        from torch.distributed.device_mesh import init_device_mesh

        try:
            from torch.distributed.tensor import Replicate, Shard, distribute_tensor
        except ImportError:  # torch < 2.5
            from torch.distributed._tensor import Replicate, Shard, distribute_tensor
        from unsloth_zoo.cpu import stochastic_rounding as sr

        mesh = init_device_mesh("cpu", (world,))
        g = torch.Generator().manual_seed(1)
        half = torch.randn(512, 600, generator = g) * 0.05
        full = {  # same values on every rank; both row shards hold the same values and gradients
            "row": (torch.cat([half, half]), [Shard(0)]),
            "rep": (torch.randn(300, generator = g) * 0.05, [Replicate()]),
            "ones": (torch.ones(64, 128), [Shard(0)]),
        }
        grads = {k: [torch.randn(w.shape, generator = g) * 1e-2 for _ in range(STEPS)] for k, (w, _) in full.items()}
        grads["row"] = [torch.cat([x[:512], x[:512]]) for x in grads["row"]]
        params = {
            k: torch.nn.Parameter(distribute_tensor(w.to(torch.bfloat16), mesh, pl)) for k, (w, pl) in full.items()
        }
        opt = torch.optim.AdamW(list(params.values()), lr = LR, weight_decay = 0.01, fused = True)
        assert sr.enable_cpu_bf16_stochastic_rounding(opt, seed = SEED)
        # Reference: zoo's eager step on plain copies of this rank's shards, keyed as a shard is keyed.
        ref = {}
        for i, (k, p) in enumerate(params.items()):
            q = torch.nn.Parameter(p._local_tensor.detach().clone())
            offset = rank * q.shape[0] * q.shape[1] if full[k][1][0].is_shard() else 0
            index = i if offset == 0 else (i + offset * 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF
            ref[k] = (q, torch.optim.AdamW([q], lr = LR, weight_decay = 0.01, fused = True), index)
        # Round to nearest (torch's own step) on the same shards.
        nearest = {k: torch.nn.Parameter(p._local_tensor.detach().clone()) for k, p in params.items()}
        nearest_opt = torch.optim.AdamW(list(nearest.values()), lr = LR, weight_decay = 0.01, fused = True)
        stale = (params["row"] * params["row"]).sum()
        for step in range(STEPS):
            for k, p in params.items():
                p.grad = distribute_tensor(grads[k][step].to(torch.bfloat16), mesh, full[k][1])
                q, ref_opt, index = ref[k]
                q.grad = p.grad._local_tensor.clone()
                sr._step_bf16_weight(ref_opt, q, index, ref_opt.param_groups[0], SEED)
                nearest[k].grad = p.grad._local_tensor.clone()
            opt.step()
            nearest_opt.step()
            if step == 0:
                try:
                    stale.backward()
                    stale_refused = False
                except RuntimeError as exc:
                    stale_refused = "modified by an inplace operation" in str(exc)
        result = {
            "rank": rank,
            "weights": opt.__dict__.get("_unsloth_cpu_sr_weights", 0),
            "native_calls": opt.__dict__.get("_unsloth_cpu_sr_native_calls", 0),
            "equal_zoo": {k: bool(torch.equal(_bits(p._local_tensor), _bits(ref[k][0]))) for k, p in params.items()},
            "moments_equal_zoo": {
                k: all(torch.equal(opt.state[p][key]._local_tensor, ref[k][1].state[ref[k][0]][key])
                       for key in ("exp_avg", "exp_avg_sq"))
                for k, p in params.items()
            },
            "state_dtensor": all(type(opt.state[p]["exp_avg"]).__name__ == "DTensor" for p in params.values()),
            "dtype_kept": all(p._local_tensor.dtype == torch.bfloat16 for p in params.values()),
            "stale_refused": stale_refused,
            "ones_moved": float((params["ones"]._local_tensor.float() != 1).float().mean()),
            "ones_moved_nearest": float((nearest["ones"].detach().float() != 1).float().mean()),
            "rep": _bits(params["rep"]._local_tensor).tolist(),
            "row": _bits(params["row"]._local_tensor)[:8, :8].tolist(),
        }
        gathered = [None] * world
        dist.all_gather_object(gathered, result)
        if rank == 0:
            out.put({"ranks": gathered})
        dist.destroy_process_group()
    except Exception:
        out.put({"error": traceback.format_exc()[-3000:]})


def _fsdp2_worker(rank, world, port, out, native):
    """Real fully_shard on a CPU mesh: every bfloat16 weight is a DTensor whose shard steps stochastically."""
    try:
        _env(native)
        dist = _init(rank, world, port)
        from torch.distributed.device_mesh import init_device_mesh

        try:
            from torch.distributed.fsdp import fully_shard
        except ImportError:
            from torch.distributed._composable.fsdp import fully_shard
        from unsloth_zoo.cpu import stochastic_rounding as sr

        mesh = init_device_mesh("cpu", (world,))
        model = torch.nn.Sequential(torch.nn.Linear(128, 64), torch.nn.Linear(64, 128))
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(1.0)
        model = model.to(torch.bfloat16)
        for layer in model:
            fully_shard(layer, mesh = mesh)
        fully_shard(model, mesh = mesh)
        params = list(model.parameters())
        opt = torch.optim.AdamW(params, lr = LR, weight_decay = 0.0, fused = True)
        assert sr.enable_cpu_bf16_stochastic_rounding(opt, seed = SEED)
        g = torch.Generator().manual_seed(100)
        for step in range(4):
            x = torch.randn(8, 128, generator = g).to(torch.bfloat16)
            try:
                model(x).float().pow(2).mean().backward()
            except AttributeError as exc:  # older torch's FSDP2 needs accelerator streams
                if step == 0 and "record_event" in str(exc):
                    if rank == 0:
                        out.put({"skip": f"FSDP2 on CPU unsupported by torch {torch.__version__}"})
                    dist.destroy_process_group()
                    return
                raise
            opt.step()
            opt.zero_grad(set_to_none = True)
        moved = [float((p.full_tensor().float() != 1).float().mean()) for p in params]
        result = {
            "n": len(params),
            "dtensor": all(type(p).__name__ == "DTensor" for p in params),
            "weights": opt.__dict__.get("_unsloth_cpu_sr_weights", 0),
            "moved": moved,
        }
        gathered = [None] * world
        dist.all_gather_object(gathered, result)
        if rank == 0:
            out.put({"ranks": gathered})
        dist.destroy_process_group()
    except Exception:
        out.put({"error": traceback.format_exc()[-3000:]})


def _run(worker, native):
    import torch.multiprocessing as mp

    if native == "1":
        from unsloth_zoo.cpu.stochastic_rounding_native import native_sr_available

        os.environ["UNSLOTH_CPU_SR_NATIVE"] = "1"
        if not native_sr_available():
            pytest.skip("zoo's native CPU step cannot be built here")
    out = mp.get_context("spawn").Queue()
    mp.start_processes(worker, args = (2, _port(), out, native), nprocs = 2, join = True, start_method = "spawn")
    results = []
    while not out.empty():
        results.append(out.get(timeout = 5))
    assert len(results) == 1 and "error" not in results[0], results[0].get("error", results) if results else results
    if "skip" in results[0]:
        pytest.skip(results[0]["skip"])
    return results[0]["ranks"]


@pytest.mark.parametrize("native", ["1", "0"], ids = ["native", "eager"])
def test_dtensor_shards_round_stochastically(native):
    r0, r1 = _run(_dtensor_worker, native)
    for r in (r0, r1):
        assert r["weights"] == 3, r  # every DTensor weight steps here, none in torch's round to nearest
        if native == "1":
            assert r["native_calls"] == STEPS, r
        assert all(r["equal_zoo"].values()), r["equal_zoo"]
        assert all(r["moments_equal_zoo"].values()), r["moments_equal_zoo"]
        assert r["state_dtensor"] and r["dtype_kept"] and r["stale_refused"], r
        # Round to nearest leaves every 1.0 weight in place; stochastic rounding moves about LR / 2**-8 of them.
        assert r["ones_moved_nearest"] == 0.0, r
        assert 0.1 < r["ones_moved"] < 0.6, r
    # Replicas of one weight round alike; the two row shards (same inputs, different starts) draw different noise.
    assert r0["rep"] == r1["rep"]
    assert r0["row"] != r1["row"]


@pytest.mark.parametrize("native", ["1", "0"], ids = ["native", "eager"])
def test_fsdp2_cpu_mesh_keeps_small_updates(native):
    for r in _run(_fsdp2_worker, native):
        assert r["dtensor"] and r["weights"] == r["n"], r
        assert all(m > 0 for m in r["moved"]), r  # every weight started at 1.0: only stochastic rounding moves it
