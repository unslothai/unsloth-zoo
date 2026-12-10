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

"""coalesced_full_tensors is bitwise DTensor.full_tensor() with one all_gather per bucket, and the FSDP2
LoRA gather (_lora_state_dict) uses it. CPU only: gloo torchrun ranks."""

import json
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]

_HELPER_WORKER = """
import importlib.util, json, os, sys
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
spec = importlib.util.spec_from_file_location("cg", sys.argv[2])
cg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cg)
dist.init_process_group("gloo")
rank, W = dist.get_rank(), dist.get_world_size()
calls = [0]
orig = dist.all_gather_into_tensor
def counted(*a, **k):
    calls[0] += 1
    return orig(*a, **k)
dist.all_gather_into_tensor = counted
def raw(t):
    return t.contiguous().view(-1).view(torch.uint8)
torch.manual_seed(0)
mesh = init_device_mesh("cpu", (W,))
cases = [((5, 3), Shard(0), torch.bfloat16), ((1, 7), Shard(0), torch.float32), ((4, 9), Shard(1), torch.float16),
         ((6, 2), Replicate(), torch.float32), ((3,), Shard(0), torch.float64), ((0, 4), Shard(0), torch.float32),
         ((33, 5), Shard(1), torch.bfloat16), ((7, 3), Shard(-1), torch.float32), ((8, 8), Shard(0), "fp8")]
fulls, dts = [], []
for shape, pl, dt in cases:
    if dt == "fp8":
        if not hasattr(torch, "float8_e4m3fn"):
            continue
        full = torch.randn(shape).to(torch.float8_e4m3fn)
        # gloo has no float8 collectives: build the shards by hand.
        local = full.view(torch.uint8).chunk(W, dim = 0)
        local = (local[rank] if rank < len(local) else full.view(torch.uint8)[:0]).view(full.dtype).contiguous()
        d = DTensor.from_local(local, mesh, [pl], run_check = False, shape = full.shape, stride = full.stride())
    else:
        full = torch.randn(shape).to(dt)
        d = distribute_tensor(full, mesh, [pl])
        assert torch.equal(d.full_tensor(), full)
    fulls.append(full)
    dts.append(d)
inputs = dts + [torch.ones(2)]
res = {}
calls[0] = 0
out = cg.coalesced_full_tensors(inputs)
res["one"] = calls[0]
res["equal"] = all(o.dtype == f.dtype and o.shape == f.shape and o.is_contiguous() and torch.equal(raw(o), raw(f))
                   for o, f in zip(out, fulls))
res["plain_passthrough"] = out[-1] is inputs[-1]
rp = torch.nn.Parameter(distribute_tensor(torch.randn(3, 2), mesh, [Replicate()]), requires_grad = False)
res["replicated_plain"] = type(cg.coalesced_full_tensors([rp])[0]) is torch.Tensor
mm = DeviceMesh("meta", list(range(W)), _init_backend = False)
mt = DTensor.from_local(torch.empty(2, 3, device = "meta"), mm, [Shard(0)], run_check = False,
                        shape = (2 * W, 3), stride = (3, 1))
res["meta_mesh"] = cg.coalesced_full_tensors([mt], fallback = lambda t: "fallback")[0]
with torch.autocast("cpu", dtype = torch.float16):
    amp = cg.coalesced_full_tensors(inputs)
res["autocast_equal"] = all(o.dtype == f.dtype and torch.equal(raw(o), raw(f)) for o, f in zip(amp, fulls))
# gloo has no float8 collectives, so per-tensor full_tensor() cases skip fp8.
no_fp8 = [(d, f) for d, f in zip(dts, fulls) if f.element_size() > 1]
os.environ["UNSLOTH_COALESCED_GATHER_BUCKET_MB"] = "0.00001"
calls[0] = 0
small = cg.coalesced_full_tensors([d for d, _ in no_fp8])
res["tiny_buckets"] = calls[0]
res["tiny_equal"] = all(torch.equal(raw(a), raw(f)) for a, (_, f) in zip(small, no_fp8))
bad = []
for v in ("inf", "nan", "x"):
    os.environ["UNSLOTH_COALESCED_GATHER_BUCKET_MB"] = v
    calls[0] = 0
    r = cg.coalesced_full_tensors(inputs)
    bad.append(calls[0] == 1 and all(torch.equal(raw(a), raw(b)) for a, b in zip(r[:-1], fulls)))
res["bad_bucket_env"] = bad
os.environ.pop("UNSLOTH_COALESCED_GATHER_BUCKET_MB")
os.environ["UNSLOTH_COALESCED_GATHER"] = "0"
calls[0] = 0
off = cg.coalesced_full_tensors([d for d, _ in no_fp8])
res["killswitch"] = calls[0]
res["killswitch_equal"] = all(torch.equal(o, f) for o, (_, f) in zip(off, no_fp8))
os.environ.pop("UNSLOTH_COALESCED_GATHER")
g = distribute_tensor(torch.randn(6, 3), mesh, [Shard(0)]).requires_grad_()
calls[0] = 0
cg.coalesced_full_tensors([g])[0].sum().backward()
res["grad"] = [calls[0], g.grad is not None and torch.equal(g.grad.full_tensor(), torch.ones(6, 3))]
meta = DTensor.from_local(torch.empty(3, 7, device = "meta"), mesh, [Shard(0)], run_check = False,
                          shape = (3 * W, 7), stride = (7, 1))
calls[0] = 0
m = cg.coalesced_full_tensors([meta])[0]
res["meta"] = [calls[0], m.is_meta and tuple(m.shape) == (3 * W, 7)]
# Each tensor fits a bucket, two do not: one collective per tensor, still bitwise.
many = [torch.randn(8, 8) for _ in range(4)]
os.environ["UNSLOTH_COALESCED_GATHER_BUCKET_MB"] = "0.0005"
calls[0] = 0
r = cg.coalesced_full_tensors([distribute_tensor(x, mesh, [Shard(0)]) for x in many])
os.environ.pop("UNSLOTH_COALESCED_GATHER_BUCKET_MB")
res["multi_bucket"] = [calls[0], all(torch.equal(a, b) for a, b in zip(r, many))]
class Sub(torch.Tensor):
    pass
sub_full = torch.randn(4 * W, 3)
sd = DTensor.from_local(sub_full.chunk(W)[rank].clone().as_subclass(Sub), mesh, [Shard(0)], run_check = False)
calls[0] = 0
r = cg.coalesced_full_tensors([sd], fallback = lambda t: "fallback")
res["subclass_calls"] = [calls[0], r[0]]
class NoView(torch.Tensor):
    block = False
    @classmethod
    def __torch_function__(cls, func, types, args = (), kwargs = None):
        if NoView.block and func in (torch.Tensor.view_as, torch.Tensor.view):
            raise NotImplementedError("no view")
        return super().__torch_function__(func, types, args, kwargs or {})
nv = DTensor.from_local(torch.randn(2, 3).as_subclass(NoView), mesh, [Shard(0)], run_check = False,
                        shape = (2 * W, 3), stride = (3, 1))
NoView.block = True  # to_local() now raises, like wrapper subclasses without aten.view
nv_out = []
for ks in ("1", "0"):
    os.environ["UNSLOTH_COALESCED_GATHER"] = ks
    nv_out += cg.coalesced_full_tensors([nv], fallback = lambda t: "fallback")
os.environ.pop("UNSLOTH_COALESCED_GATHER")
NoView.block = False
res["noview"] = nv_out
res["sharded"] = sum(1 for d in dts if d.placements[0].is_shard())
if W == 4:
    m2 = init_device_mesh("cpu", (2, 2), mesh_dim_names = ("dp", "tp"))
    a, b = torch.randn(10, 6), torch.randn(5, 4).bfloat16()
    two = [distribute_tensor(a, m2, [Replicate(), Shard(0)]), distribute_tensor(b, m2, [Shard(1), Replicate()]),
           distribute_tensor(a, m2, [Shard(0), Shard(1)])]
    calls[0] = 0
    r = cg.coalesced_full_tensors(two)
    res["mesh2d"] = [torch.equal(r[0], a), torch.equal(r[1], b), torch.equal(r[2], a)]
    res["mesh2d_calls"] = calls[0]
    # A mesh over ranks 0-1 only: ranks 2-3 are outside it and take full_tensor().
    sub = DeviceMesh("cpu", [0, 1])
    c = torch.randn(7, 3)
    d = distribute_tensor(c, sub, [Shard(0)])
    calls[0] = 0
    r = cg.coalesced_full_tensors([d])[0]
    res["submesh"] = torch.equal(r, c) if rank < 2 else tuple(r.shape) == tuple(d.full_tensor().shape)
    res["submesh_calls"] = calls[0]
    # A mesh axis listing ranks out of process-group order: packing would swap rows, so per tensor.
    flipped = DeviceMesh("cpu", list(range(W))[::-1])
    e = torch.randn(8, 4)
    calls[0] = 0
    r = cg.coalesced_full_tensors([distribute_tensor(e, flipped, [Shard(0)])])[0]
    res["flipped"] = [calls[0], torch.equal(r, e)]
res["rank"] = rank
json.dump(res, open(os.path.join(sys.argv[1], "rank%d.json" % rank), "w"))
dist.destroy_process_group()
"""

_FSDP2_WORKER = """
import json, os, sys
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
dist.init_process_group("gloo")
rank = dist.get_rank()
import unsloth_zoo.vllm_utils as vu
assert vu.__file__.startswith(sys.argv[2]), vu.__file__

class Lora(torch.nn.Module):
    def __init__(self, i, o, r):
        super().__init__()
        self.base_layer = torch.nn.Linear(i, o, bias = False)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(i, r, bias = False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(r, o, bias = False)})

class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # Odd rows (r = 3, o = 7): uneven Shard(0) splits.
        self.q = Lora(8, 8, 3)
        self.o = Lora(8, 7, 3)

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Block() for _ in range(6)])

torch.manual_seed(0)
model = Model().to(torch.bfloat16)
full = {k: v.detach().clone() for k, v in model.state_dict().items() if ".lora_" in k}
mesh = init_device_mesh("cpu", (2,))
for layer in model.layers:
    fully_shard(layer, mesh = mesh)
fully_shard(model, mesh = mesh)
assert all(isinstance(p, DTensor) for n, p in model.named_parameters() if ".lora_" in n)
calls = {"gather": 0, "full_tensor": 0}
orig_gather, orig_full = dist.all_gather_into_tensor, DTensor.full_tensor
def gather(*a, **k):
    calls["gather"] += 1
    return orig_gather(*a, **k)
def full_tensor(self, *a, **k):
    calls["full_tensor"] += 1
    return orig_full(self, *a, **k)
dist.all_gather_into_tensor, DTensor.full_tensor = gather, full_tensor
head = vu._lora_state_dict(model)
res = {"head_calls": dict(calls), "tensors": len(full)}
os.environ["UNSLOTH_COALESCED_GATHER"] = "0"
calls.update(gather = 0, full_tensor = 0)
base = vu._lora_state_dict(model)
res["base_calls"] = dict(calls)
def raw(t):
    return t.contiguous().view(-1).view(torch.uint8)
res["keys"] = list(head) == list(base) == [k for k in full]
res["equal_base"] = all(torch.equal(raw(head[k]), raw(base[k])) and head[k].dtype == base[k].dtype for k in full)
res["equal_full"] = all(torch.equal(raw(head[k]), raw(v)) for k, v in full.items())
res["plain"] = not any(isinstance(v, DTensor) for v in head.values())
json.dump(res, open(os.path.join(sys.argv[1], "rank%d.json" % rank), "w"))
dist.destroy_process_group()
"""


def _free_port():
    from _rendezvous_port import free_port

    return free_port()


def _run(tmp_path, worker, ranks, *args):
    script = tmp_path / "worker.py"
    script.write_text(textwrap.dedent(worker))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_ALLOW_CPU = "1", OMP_NUM_THREADS = "1",
               PYTHONPATH = os.pathsep.join([str(_ROOT), os.environ.get("PYTHONPATH", "")]))
    if sys.platform == "win32":
        env["USE_LIBUV"] = "0"  # Windows torch builds ship without libuv
    env.pop("UNSLOTH_COALESCED_GATHER", None)
    env.pop("UNSLOTH_COALESCED_GATHER_BUCKET_MB", None)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes", "1", "--nproc-per-node", str(ranks),
           "--master-addr", "127.0.0.1", "--master-port", str(_free_port()), str(script), str(tmp_path), *args]
    r = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 300, cwd = tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(ranks)]


@pytest.mark.parametrize("ranks", [2, 4])
def test_coalesced_full_tensors_bitwise_one_collective(tmp_path, ranks):
    helper = str(_ROOT / "unsloth_zoo" / "coalesced_gather.py")
    for res in _run(tmp_path, _HELPER_WORKER, ranks, helper):
        assert res["replicated_plain"] and res["meta_mesh"] == "fallback", res
        assert res["equal"] and res["plain_passthrough"] and res["autocast_equal"], res
        assert res["one"] == 1, res  # every dtype and shard dim in one bucket
        assert res["tiny_buckets"] == 0 and res["tiny_equal"], res  # over the bucket cap: per-tensor full_tensor()
        assert res["bad_bucket_env"] == [True, True, True], res  # unparsable cap: default 32 MiB
        assert res["grad"] == [0, True], res  # grad mode + requires_grad: differentiable full_tensor()
        assert res["multi_bucket"] == [4, True], res
        assert res["meta"] == [0, True], res  # meta shards: full_tensor()
        assert res["noview"] == ["fallback", "fallback"], res  # no to_local() before routing a subclass
        assert res["subclass_calls"] == [0, "fallback"], res  # tensor subclass shards: the caller's fallback
        assert res["killswitch"] == 0 and res["killswitch_equal"], res  # UNSLOTH_COALESCED_GATHER=0: full_tensor()
        if ranks == 4:
            # tp group and dp group: one each; Shard on both mesh dims falls back to full_tensor().
            assert res["mesh2d"] == [True, True, True] and res["mesh2d_calls"] == 2, res
            assert res["flipped"] == [0, True], res
            assert res["submesh"] and res["submesh_calls"] == (1 if res["rank"] < 2 else 0), res


def test_fsdp2_lora_state_dict_coalesced(tmp_path):
    for res in _run(tmp_path, _FSDP2_WORKER, 2, str(_ROOT)):
        assert res["keys"] and res["equal_base"] and res["equal_full"] and res["plain"], res
        assert res["head_calls"] == {"gather": 1, "full_tensor": 0}, res
        assert res["base_calls"] == {"gather": 0, "full_tensor": res["tensors"]} and res["tensors"] == 24, res
