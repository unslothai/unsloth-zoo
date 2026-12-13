# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU SFT with a vocab-parallel tensor parallel lm_head (unsloth's tp_native) scores each rank's vocab rows.

The chunked CE forward (cpu/ops.patch_chunked_causal_lm_loss) only read a plain head weight, so a head sharded by
vocab rows took the stock forward: its instance forward all-gathered the whole-vocabulary float32 logits on every
rank each step. The chunked forward now calls unsloth's vocab_parallel_cross_entropy (what the GPU forward calls)
with recompute=False (each rank keeps its 1/tp logits for backward) and only per-row statistics cross ranks. Loss and gradients equal one process with a replicated head; batches
with no supervised target keep the stock forward."""

import importlib.util
import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch

if not torch.distributed.is_available():
    pytest.skip("torch.distributed unavailable", allow_module_level = True)

ZOO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_WORKER = textwrap.dedent(
    r"""
    import datetime, json, os, sys
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("UNSLOTH_FORCE_CPU", "1")
    sys.path.insert(0, sys.argv[1])
    out_path = sys.argv[2]
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    import unsloth  # noqa: F401  (tp_native lives in unsloth)
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import Qwen3Config, Qwen3ForCausalLM
    import unsloth_zoo
    from unsloth_zoo.cpu.ops import patch_chunked_causal_lm_loss
    from unsloth.models import tp_native

    assert os.path.realpath(unsloth_zoo.__file__).startswith(os.path.realpath(sys.argv[1])), unsloth_zoo.__file__
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout = datetime.timedelta(seconds = 120))
    V = 512
    cfg = Qwen3Config(vocab_size = V, hidden_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
                      num_key_value_heads = 2, head_dim = 16, intermediate_size = 128, tie_word_embeddings = False,
                      max_position_embeddings = 64)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).float()
    for name, p in model.named_parameters():
        p.requires_grad_(name.endswith("self_attn.q_proj.weight") or name == "model.norm.weight")
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, V, (2, 24), generator = g)
    cases = {
        "labels": dict(labels = ids.clone()),
        "completion": dict(labels = ids.masked_fill(torch.arange(24) < 16, -100)),
        # Pre-shifted targets that differ from labels shifted by one: the path must score shift_labels, not labels.
        "shifted": dict(labels = ids.clone(), shift_labels = torch.nn.functional.pad(ids.roll(3, 1)[:, 1:], (0, 1), value = -100)),
        # logits_to_keep scores only the last positions: the stock forward, so the loss matches it.
        "keep": dict(labels = ids[:, -8:].contiguous(), logits_to_keep = 8),
    }
    ref = {}
    for key, kw in cases.items():
        model.zero_grad()
        loss = model(input_ids = ids, num_items_in_batch = torch.tensor(29), **kw).loss
        loss.backward()
        ref[key] = (float(loss), model.model.norm.weight.grad.clone(), model.model.layers[0].self_attn.q_proj.weight.grad.clone())
    assert patch_chunked_causal_lm_loss(model)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tp_native.apply_tensor_parallel(model, mesh["tp"], config = tp_native.TPConfig(vocab_parallel_head = True))
    assert tp_native.vocab_parallel_active(model.lm_head)
    result = {}
    def full(t):
        return t.full_tensor() if hasattr(t, "full_tensor") else t
    for key, kw in cases.items():
        model.zero_grad()
        before = dict(tp_native.VOCAB_PARALLEL_CALLS)
        model._unsloth_cpu_chunked_ce_active = True
        try:
            out = model(input_ids = ids, num_items_in_batch = torch.tensor(29), **kw)
        finally:
            model._unsloth_cpu_chunked_ce_active = False
        out.loss.backward()
        loss, norm_ref, q_ref = ref[key]
        torch.testing.assert_close(full(model.model.norm.weight.grad), norm_ref, rtol = 1e-4, atol = 2e-6)
        torch.testing.assert_close(full(model.model.layers[0].self_attn.q_proj.weight.grad), q_ref, rtol = 1e-4, atol = 2e-6)
        result[key] = dict(
            loss = float(out.loss), ref = loss,
            gather = tp_native.VOCAB_PARALLEL_CALLS["gather"] - before["gather"],
            ce = tp_native.VOCAB_PARALLEL_CALLS["cross_entropy"] - before["cross_entropy"],
        )
    # Every target ignored: the stock forward (its NaN mean), not a zero loss from the sharded CE.
    before = dict(tp_native.VOCAB_PARALLEL_CALLS)
    model._unsloth_cpu_chunked_ce_active = True
    try:
        out = model(input_ids = ids, labels = torch.full_like(ids, -100))
    finally:
        model._unsloth_cpu_chunked_ce_active = False
    result["ignored"] = dict(nan = bool(torch.isnan(out.loss)), ce = tp_native.VOCAB_PARALLEL_CALLS["cross_entropy"] - before["cross_entropy"])
    # A hook on rank 0 only: every rank keeps the stock forward together instead of entering different collectives.
    handle = model.lm_head.register_forward_hook(lambda *a: None) if rank == 0 else None
    before = dict(tp_native.VOCAB_PARALLEL_CALLS)
    model._unsloth_cpu_chunked_ce_active = True
    try:
        out = model(input_ids = ids, labels = ids.clone())
    finally:
        model._unsloth_cpu_chunked_ce_active = False
    out.loss.backward()
    if handle is not None:
        handle.remove()
    result["rank_hook"] = dict(gather = tp_native.VOCAB_PARALLEL_CALLS["gather"] - before["gather"],
                               ce = tp_native.VOCAB_PARALLEL_CALLS["cross_entropy"] - before["cross_entropy"])
    with open(out_path + f".{rank}", "w") as f:
        json.dump(result, f)
    dist.destroy_process_group()
    """
)


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _unsloth_keeps_local_logits():
    """unsloth's vocab_parallel_cross_entropy takes recompute (else the CPU forward keeps the stock loss)."""
    import ast

    spec = importlib.util.find_spec("unsloth")
    if spec is None or not spec.submodule_search_locations:
        return None
    path = os.path.join(list(spec.submodule_search_locations)[0], "models", "tp_native.py")
    if not os.path.exists(path):
        return None
    tree = ast.parse(open(path, encoding = "utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "vocab_parallel_cross_entropy":
            return any(a.arg == "recompute" for a in node.args.args + node.args.kwonlyargs)
    return False


def test_cpu_sft_vocab_parallel_head_scores_shards_like_one_process(tmp_path):
    keeps = _unsloth_keeps_local_logits()
    if keeps is None:
        pytest.skip("unsloth (tp_native) is not installed")
    if not keeps:
        pytest.skip("this unsloth's vocab_parallel_cross_entropy has no recompute option: the stock loss is kept")
    script = tmp_path / "worker.py"
    script.write_text(_WORKER)
    out = tmp_path / "result.json"
    port = _free_port()
    procs = []
    for rank in range(2):
        env = dict(os.environ, RANK = str(rank), WORLD_SIZE = "2", LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = "2",
                   MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), CUDA_VISIBLE_DEVICES = "",
                   OMP_NUM_THREADS = "1")
        procs.append(subprocess.Popen([sys.executable, str(script), ZOO, str(out)], env = env,
                                      stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True))
    logs = [p.communicate(timeout = 600)[0] for p in procs]
    for p, log in zip(procs, logs):
        assert p.returncode == 0, log[-4000:]
    for rank in range(2):
        res = json.loads((tmp_path / f"result.json.{rank}").read_text())
        for key in ("labels", "completion", "shifted", "keep"):
            r = res[key]
            sharded = key != "keep"
            assert (r["gather"], r["ce"]) == ((0, 1) if sharded else (1, 0)), (rank, key, r)
            assert r["loss"] == pytest.approx(r["ref"], rel = 1e-5), (rank, key, r)
        assert res["rank_hook"] == {"gather": 1, "ce": 0}, (rank, res["rank_hook"])
        assert res["ignored"] == {"nan": True, "ce": 0}, (rank, res["ignored"])


def test_vocab_parallel_ce_needs_the_no_recompute_option(monkeypatch):
    """Replaying the projection is slower than the gathered stock loss on CPU: without recompute the stock stays."""
    import types

    from unsloth_zoo.cpu import ops

    head = torch.nn.Linear(4, 8, bias = False)

    def sharded_forward(self, x):
        return x

    stub = types.ModuleType("unsloth.models.tp_native")
    stub._vocab_head_forward = sharded_forward
    stub.vocab_parallel_active = lambda h: True
    head._unsloth_vocab_parallel = True
    head.forward = types.MethodType(sharded_forward, head)
    monkeypatch.setitem(sys.modules, "unsloth.models.tp_native", stub)

    def old(head, hidden_states, labels, n_items = None, logit_softcapping = 0, shift = True):
        return None

    def new(head, hidden_states, labels, n_items = None, logit_softcapping = 0, shift = True, recompute = True):
        return recompute

    stub.vocab_parallel_cross_entropy = old
    assert ops._vocab_parallel_ce(head) is None
    stub.vocab_parallel_cross_entropy = new
    loss = ops._vocab_parallel_ce(head)
    assert loss is not None and loss(head, None, None) is False
    head.register_forward_hook(lambda *a: None)
    assert ops._vocab_parallel_ce(head) is None
