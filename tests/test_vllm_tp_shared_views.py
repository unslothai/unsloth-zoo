# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Per-rank tensor parallel views of vLLM's shards alias them and gather back to the whole HF weights."""

import json
import os
import pathlib
import subprocess
import sys
import textwrap
import types

import pytest

import unsloth_zoo.vllm_utils as vu

_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _free_port():
    from _rendezvous_port import free_port

    return free_port()


def _torchrun(tmp_path, code, nproc = 2, timeout = 240, **extra_env):
    script = tmp_path / "worker.py"
    script.write_text(textwrap.dedent(code))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", UNSLOTH_ALLOW_CPU = "1",
               PYTHONPATH = os.pathsep.join([str(_ROOT), os.environ.get("PYTHONPATH", "")]), **extra_env)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes", "1", "--nproc-per-node", str(nproc),
           "--master-addr", "127.0.0.1", "--master-port", str(_free_port()), str(script), str(tmp_path)]
    return subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = timeout, cwd = tmp_path)


def _config(**overrides):
    values = dict(num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 60, model_type = "llama")
    values.update(overrides)
    return types.SimpleNamespace(**values)


def test_tp_check_accepts_16bit_and_refuses_the_rest():
    info = (0, 0, 2)
    assert vu._check_vllm_tensor_parallel(1, _config()) == 1
    assert vu._check_vllm_tensor_parallel(2, _config(), launch_info = info) == 2
    refusals = [
        (dict(use_bitsandbytes = True), "16-bit weights only"),
        (dict(is_fp8 = True), "16-bit weights only"),
        (dict(fp8_mode = "row"), "16-bit weights only"),
        (dict(use_async = True), "synchronous colocated LLM"),
        (dict(use_engine = True), "synchronous colocated LLM"),
        (dict(return_args = True), "synchronous colocated LLM"),
        (dict(expert_parallel = True), "synchronous colocated LLM"),
        (dict(is_vision_model = True), "text models only"),
        (dict(launch_info = None), "needs torchrun"),
        (dict(launch_info = (0, 0, 3)), "divide the torchrun world size"),
    ]
    for kwargs, text in refusals:
        args = dict(launch_info = info)
        args.update(kwargs)
        with pytest.raises(NotImplementedError, match = text):
            vu._check_vllm_tensor_parallel(2, _config(), **args)
    with pytest.raises(NotImplementedError, match = "16-bit weights only"):
        vu._check_vllm_tensor_parallel(2, _config(quantization_config = {"quant_method": "fp8"}), launch_info = info)
    # kv_heads % tp != 0 (vLLM would replicate key / value heads) and kv_heads < tp both refuse.
    for kv in (3, 1):
        with pytest.raises(NotImplementedError, match = "divisible by tp"):
            vu._check_vllm_tensor_parallel(2, _config(num_key_value_heads = kv), launch_info = info)


def test_tp_seed_is_shared_within_a_tp_group(tmp_path):
    r = _torchrun(tmp_path, """
        import json, os, sys
        import torch.distributed as dist
        import unsloth_zoo.vllm_utils as vu
        info = vu._torchrun_launch_info()
        engine_args = {"seed": 3, "tensor_parallel_size": 2}
        vu._setup_vllm_external_launcher(engine_args, info)
        json.dump(engine_args, open(os.path.join(sys.argv[1], "r%d.json" % dist.get_rank()), "w"))
        dist.barrier()  # a rank that leaves first can close the group while its peer is still joining
        dist.destroy_process_group()
    """)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for i in range(2):
        args = json.load(open(tmp_path / f"r{i}.json"))
        assert args["seed"] == 3 and args["distributed_executor_backend"] == "external_launcher", args


@pytest.mark.parametrize("settings, active, inside", [
    ("expandable_segments:True", True, "expandable_segments:False"),
    ("max_split_size_mb:512,expandable_segments:True", True, "max_split_size_mb:512,expandable_segments:False"),
    ("expandable_segments:False", True, None),
    ("max_split_size_mb:512", True, None),
    ("", True, None),
    ("expandable_segments:True", False, None),
])
def test_expandable_segments_are_off_only_while_a_tp_engine_starts(monkeypatch, settings, active, inside):
    import torch
    import unsloth_zoo.gradient_checkpointing as gc

    calls = []
    monkeypatch.setattr(gc, "_host_allocator_settings", lambda: settings)
    monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", calls.append, raising = False)
    with pytest.raises(RuntimeError, match = "engine"):
        with vu._scoped_no_expandable_segments(active):
            assert calls == ([] if inside is None else [inside])
            raise RuntimeError("engine")
    assert calls == ([] if inside is None else [inside, settings])


def test_expandable_segments_use_the_older_setter_before_torch_2_10(monkeypatch):
    import torch
    import torch.cuda.memory

    calls = []
    monkeypatch.delattr(torch._C, "_accelerator_getAllocatorSettings", raising = False)
    monkeypatch.delattr(torch._C, "_accelerator_setAllocatorSettings", raising = False)
    monkeypatch.setattr(torch.cuda.memory, "_set_allocator_settings", calls.append, raising = False)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with vu._scoped_no_expandable_segments(True):
        assert calls == ["expandable_segments:False"]
    assert calls == ["expandable_segments:False", "expandable_segments:True"]


def test_the_engine_start_runs_without_expandable_segments():
    import ast
    import inspect

    tree = ast.parse(textwrap.dedent(inspect.getsource(vu.load_vllm)))
    scoped = [node for node in ast.walk(tree) if isinstance(node, ast.With)
              and any("_scoped_no_expandable_segments(tensor_parallel_size > 1)" == ast.unparse(item.context_expr)
                      for item in node.items)]
    assert len(scoped) == 1
    built = {ast.unparse(n.func) for n in ast.walk(scoped[0]) if isinstance(n, ast.Call)}
    assert "LLM" in built


_VIEWS_WORKER = """
    import json, os, sys, types
    import torch, torch.nn as nn
    import torch.distributed as dist
    import unsloth_zoo.vllm_utils as vu

    dist.init_process_group("gloo")
    rank, tp = dist.get_rank(), dist.get_world_size()
    H, NQ, NKV, D, I, L = 16, 4, 2, 4, 24, 2
    V, VPAD = int(os.environ.get("W_V", "60")), 64
    UNTIED = os.environ.get("W_UNTIED", "0") == "1"
    g = torch.Generator().manual_seed(0)
    full = {}
    def rand(*shape):
        return torch.randn(*shape, generator = g, dtype = torch.float32).to(torch.bfloat16)
    for kk in range(L):
        p = f"model.layers.{kk}."
        for name, shape in (("self_attn.q_proj", (NQ * D, H)), ("self_attn.k_proj", (NKV * D, H)),
                            ("self_attn.v_proj", (NKV * D, H)), ("self_attn.o_proj", (H, NQ * D)),
                            ("mlp.gate_proj", (I, H)), ("mlp.up_proj", (I, H)), ("mlp.down_proj", (H, I))):
            full[p + name + ".weight"] = rand(*shape)
        full[p + "self_attn.q_proj.bias"] = rand(NQ * D)
        full[p + "self_attn.k_proj.bias"] = rand(NKV * D)
        full[p + "self_attn.v_proj.bias"] = rand(NKV * D)
        full[p + "input_layernorm.weight"] = rand(H)
        full[p + "post_attention_layernorm.weight"] = rand(H)
    full["model.embed_tokens.weight"] = rand(V, H)
    full["lm_head.weight"] = rand(V, H)
    full["model.norm.weight"] = rand(H)

    # vLLM's per-rank layout (vllm/model_executor/layers/linear.py, vocab_parallel_embedding.py).
    class ColumnParallelLinear(nn.Module):
        def __init__(self, parts, output_sizes = None):
            super().__init__()
            local = [x.chunk(tp, 0)[rank] for x in parts]
            self.weight = nn.Parameter(torch.cat(local, 0).contiguous(), requires_grad = False)
            self.tp_size, self.input_size = tp, parts[0].shape[1]
            self.output_size = sum(x.shape[0] for x in parts)
            if output_sizes is not None:
                self.output_sizes = output_sizes
                self.output_partition_sizes = [s // tp for s in output_sizes]
            self.bias = None
    class QKVParallelLinear(ColumnParallelLinear): pass
    class MergedColumnParallelLinear(ColumnParallelLinear): pass
    class RowParallelLinear(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.weight = nn.Parameter(w.chunk(tp, 1)[rank].contiguous(), requires_grad = False)
            self.tp_size, self.input_size, self.output_size, self.bias = tp, w.shape[1], w.shape[0], None
    class VocabParallelEmbedding(nn.Module):
        def __init__(self, w):
            super().__init__()
            padded = torch.cat([w, torch.zeros(VPAD - V, H, dtype = w.dtype)], 0)
            self.weight = nn.Parameter(padded.chunk(tp, 0)[rank].contiguous(), requires_grad = False)
            self.tp_size, self.org_vocab_size, self.num_added_embeddings = tp, V, 0
            self.num_embeddings_padded, self.num_embeddings_per_partition = VPAD, VPAD // tp
            self.shard_indices = types.SimpleNamespace(org_vocab_start_index = rank * (VPAD // tp))
            self.bias = None
    class ParallelLMHead(VocabParallelEmbedding): pass
    class Norm(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.weight = nn.Parameter(w.clone(), requires_grad = False)

    layers = nn.ModuleList()
    for kk in range(L):
        p = f"model.layers.{kk}."
        layer = nn.Module()
        layer.self_attn = nn.Module()
        qkv = [full[p + f"self_attn.{x}_proj.weight"] for x in "qkv"]
        layer.self_attn.qkv_proj = QKVParallelLinear(qkv, [NQ * D, NKV * D, NKV * D])
        bias = [full[p + f"self_attn.{x}_proj.bias"] for x in "qkv"]
        layer.self_attn.qkv_proj.bias = nn.Parameter(
            torch.cat([b.chunk(tp, 0)[rank] for b in bias], 0), requires_grad = False)
        layer.self_attn.o_proj = RowParallelLinear(full[p + "self_attn.o_proj.weight"])
        layer.mlp = nn.Module()
        layer.mlp.gate_up_proj = MergedColumnParallelLinear(
            [full[p + "mlp.gate_proj.weight"], full[p + "mlp.up_proj.weight"]], [I, I])
        layer.mlp.down_proj = RowParallelLinear(full[p + "mlp.down_proj.weight"])
        layer.input_layernorm = Norm(full[p + "input_layernorm.weight"])
        layer.post_attention_layernorm = Norm(full[p + "post_attention_layernorm.weight"])
        layers.append(layer)
    inner = nn.Module()
    inner.model = nn.Module()
    inner.model.layers = layers
    inner.model.embed_tokens = VocabParallelEmbedding(full["model.embed_tokens.weight"])
    inner.model.norm = Norm(full["model.norm.weight"])
    if UNTIED:
        inner.lm_head = ParallelLMHead(full["lm_head.weight"])
    runner = types.SimpleNamespace(model = inner)
    llm = types.SimpleNamespace(llm_engine = types.SimpleNamespace(
        model_executor = types.SimpleNamespace(driver_worker = types.SimpleNamespace(model_runner = runner))))

    class Group:  # vLLM GroupCoordinator stand-in over the gloo world
        world_size, ranks, rank_in_group, cpu_group = tp, list(range(tp)), rank, None
        def all_gather(self, t, dim = 0):
            out = [torch.empty_like(t) for _ in range(tp)]
            dist.all_gather(out, t.contiguous())
            with torch.inference_mode():  # vLLM's all_gather op returns an inference tensor
                return torch.cat(out, dim)
    vu._vllm_tp_group = lambda: Group()
    torch.cuda.get_device_capability = lambda *a, **k: (8, 0)
    config = types.SimpleNamespace(
        model_type = "llama", vocab_size = V, tie_word_embeddings = not UNTIED, num_attention_heads = NQ,
        num_key_value_heads = NKV, hidden_size = H)
    _, sd = vu.get_vllm_state_dict(llm, config = config)

    storages = {}
    for kk in range(L):
        a, m = inner.model.layers[kk].self_attn, inner.model.layers[kk].mlp
        p = f"model.layers.{kk}."
        for name, owner in (("self_attn.q_proj", a.qkv_proj), ("self_attn.k_proj", a.qkv_proj),
                            ("self_attn.v_proj", a.qkv_proj), ("self_attn.o_proj", a.o_proj),
                            ("mlp.gate_proj", m.gate_up_proj), ("mlp.up_proj", m.gate_up_proj),
                            ("mlp.down_proj", m.down_proj)):
            storages[p + name + ".weight"] = owner.weight.untyped_storage().data_ptr()
        for x in "qkv":
            storages[p + f"self_attn.{x}_proj.bias"] = a.qkv_proj.bias.untyped_storage().data_ptr()

    result = {"keys": sorted(sd), "views": {}}
    for key, ptr in storages.items():
        view = sd[key]
        layout = vu.vllm_tp_layout(view)
        dim = layout[0] if layout is not None else 0
        parts = [torch.empty_like(view) for _ in range(tp)]
        dist.all_gather(parts, view.contiguous())
        whole = torch.cat(parts, dim)
        result["views"][key] = dict(
            layout = layout, alias = view.untyped_storage().data_ptr() == ptr,
            bitwise = whole.shape == full[key].shape and bool(torch.equal(whole, full[key])),
        )
    emb = sd["model.embed_tokens.weight"]
    result["embed"] = dict(
        bitwise = bool(torch.equal(emb, full["model.embed_tokens.weight"])), layout = vu.vllm_tp_layout(emb),
        copy = emb.untyped_storage().data_ptr() != inner.model.embed_tokens.weight.untyped_storage().data_ptr(),
    )
    result["lm_head_is_embed"] = sd["lm_head.weight"] is emb
    emb[0] = 0  # zero_pad_embedding_rows writes the gathered table in place
    result["embed"]["writable"] = not emb.is_inference()
    if UNTIED:
        head = sd["lm_head.weight"]
        parts = [torch.empty_like(head) for _ in range(tp)]
        dist.all_gather(parts, head.contiguous())
        result["lm_head"] = dict(
            layout = vu.vllm_tp_layout(head), shape = list(head.shape),
            alias = head.untyped_storage().data_ptr() == inner.lm_head.weight.untyped_storage().data_ptr(),
            bitwise = bool(torch.equal(head, full["lm_head.weight"])) or bool(
                torch.equal(torch.cat(parts, 0), full["lm_head.weight"])),
        )
    json.dump(result, open(os.path.join(sys.argv[1], "r%d.json" % rank), "w"))
    dist.destroy_process_group()
"""


def test_tp_state_dict_views_alias_the_shards_at_their_offsets(tmp_path):
    r = _torchrun(tmp_path, _VIEWS_WORKER)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for rank in range(2):
        out = json.load(open(tmp_path / f"r{rank}.json"))
        assert len(out["views"]) == 2 * 10
        for key, v in out["views"].items():
            assert v["alias"], (rank, key)
            assert v["bitwise"], (rank, key)
            row = key.endswith(("o_proj.weight", "down_proj.weight"))
            dim, full_shape, tp, ranks = v["layout"]
            assert (dim, tp, ranks) == ((1 if row else 0), 2, [0, 1]), (key, v["layout"])
        assert out["views"]["model.layers.0.self_attn.k_proj.weight"]["layout"][1] == [8, 16]
        assert out["views"]["model.layers.0.self_attn.o_proj.weight"]["layout"][1] == [16, 16]
        assert out["views"]["model.layers.1.mlp.up_proj.weight"]["layout"][1] == [24, 16]
        assert out["views"]["model.layers.1.self_attn.v_proj.bias"]["layout"][1] == [8]
        assert out["embed"] == {"bitwise": True, "layout": None, "copy": True, "writable": True}
        assert out["lm_head_is_embed"]


@pytest.mark.parametrize("vocab, vocab_parallel, alias, expect", [
    (64, "1", "1", "view"),    # unpadded vocab + vocab-parallel head: vLLM's rows, no copy
    (64, "1", "0", "shard"),   # UNSLOTH_VLLM_TP_ALIAS=0: the same rows, cloned
    (64, "0", "1", "whole"),   # replicated head: the gathered whole copy, as before
    (60, "1", "1", "whole"),   # vLLM pads 60 -> 64 rows: its shards are not V / tp rows, so gather
])
def test_tp_untied_lm_head_is_a_vocab_row_view_only_when_layouts_match(tmp_path, vocab, vocab_parallel, alias, expect):
    r = _torchrun(tmp_path, _VIEWS_WORKER, W_UNTIED = "1", W_V = str(vocab),
                  UNSLOTH_TP_VOCAB_PARALLEL = vocab_parallel, UNSLOTH_VLLM_TP_ALIAS = alias)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for rank in range(2):
        head = json.load(open(tmp_path / f"r{rank}.json"))["lm_head"]
        assert head["bitwise"], head
        if expect == "whole":
            assert head["layout"] is None and head["shape"] == [vocab, 16] and not head["alias"], head
        else:
            assert head["layout"] == [0, [vocab, 16], 2, [0, 1]] and head["shape"] == [vocab // 2, 16], head
            assert head["alias"] == (expect == "view"), head


def test_tp_state_dict_refuses_layers_outside_phase_one():
    class Attn(types.SimpleNamespace): pass
    layer = types.SimpleNamespace(self_attn = Attn(qkv_proj = object(), o_proj = object()),
                                  mlp = types.SimpleNamespace(experts = object()))
    inner = types.SimpleNamespace(model = types.SimpleNamespace(layers = [layer]), packed_modules_mapping = {})
    with pytest.raises(NotImplementedError, match = "dense text decoders only"):
        vu._check_vllm_tp_state_dict_model(inner, types.SimpleNamespace(model_type = "llama"), False)
    with pytest.raises(NotImplementedError, match = "vision models"):
        vu._check_vllm_tp_state_dict_model(inner, types.SimpleNamespace(model_type = "llama"), True)


def test_tp_group_generate_concatenates_different_prompts_and_slices_back(monkeypatch):
    calls = []

    class Group:
        world_size, rank_in_group, cpu_group = 2, 1, None

    def gather(group, payload):
        other = (["a", "b"], *payload[1:])
        return [other, payload], False

    synced = []
    monkeypatch.setattr(vu, "_vllm_tp_group", lambda: Group())
    monkeypatch.setattr(vu, "_tp_group_equal_inputs", gather)
    monkeypatch.setattr(vu, "_sync_tp_sampling_rng", lambda group: synced.append(group))
    monkeypatch.setattr(vu, "_check_tp_outputs_agree", lambda group, outputs: synced.append(len(outputs)))

    def generate(prompts, sampling_params = None, **kwargs):
        calls.append(list(prompts))
        return [f"out:{p}" for p in prompts]

    llm = types.SimpleNamespace(generate = generate)
    vu._install_tp_group_generate(llm)
    assert llm.generate(["c"], None) == ["out:c"]
    assert calls == [["a", "b", "c"]]

    monkeypatch.setattr(vu, "_tp_group_equal_inputs", lambda group, payload: ([payload, payload], True))
    assert llm.generate(["c"], None) == ["out:c"]
    assert calls[-1] == ["c"]
    # Each generate syncs the RNG, then checks the outputs (3 requests, then 1).
    assert synced == [synced[0], 3, synced[0], 1]


_RNG_WORKER = """
    import json, os, random, sys
    import numpy, torch
    import torch.distributed as dist
    import unsloth_zoo.vllm_utils as vu
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    class Group:
        world_size, ranks, rank_in_group, cpu_group = 2, [0, 1], rank, None
    random.seed(10 + rank); numpy.random.seed(10 + rank); torch.manual_seed(10 + rank)
    vu._sync_tp_sampling_rng(Group())
    draws = [random.random(), float(numpy.random.rand()), float(torch.rand(1))]
    outputs = [type("O", (), {"outputs": [type("C", (), {"token_ids": [1, 2, rank]})()]})()]
    try:
        vu._check_tp_outputs_agree(Group(), outputs)
        diverged = None
    except RuntimeError as e:
        diverged = str(e)
    json.dump({"draws": draws, "diverged": diverged}, open(os.path.join(sys.argv[1], "r%d.json" % rank), "w"))
    dist.destroy_process_group()
"""


def test_tp_rng_sync_and_divergence_check(tmp_path):
    """Per-rank seeds (TRL set_seed(device_specific = True)) are replaced by the tp group's first rank's; differing tokens raise."""
    r = _torchrun(tmp_path, _RNG_WORKER)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    outs = [json.load(open(tmp_path / f"r{i}.json")) for i in range(2)]
    assert outs[0]["draws"] == outs[1]["draws"]
    for out in outs:
        assert "generated different tokens" in out["diverged"]



_AGREE_WORKER = """
    import json, os, sys, types
    import torch
    import torch.distributed as dist
    import unsloth_zoo.vllm_utils as vu
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    group = types.SimpleNamespace(world_size = 2, cpu_group = None)
    C = lambda tokens, finish = "length", stop = None, index = 0: types.SimpleNamespace(
        token_ids = tokens, finish_reason = finish, stop_reason = stop, index = index)
    R = lambda *completions: types.SimpleNamespace(outputs = list(completions))
    same = [R(C([1, 2])), R(C([3]))]
    cases = {
        "equal": (same, same),
        "none": ([], []),
        "tokens": (same, [R(C([1, 2])), R(C([4]))]),
        "grouping": ([R(C([1])), R(C([2], index = 0))], [R(C([1]), C([2], index = 0))]),
        "empty_request": ([], [R()]),
        "finish_reason": ([R(C([1], "stop"))], [R(C([1], "length"))]),
        "stop_reason": ([R(C([1], "stop", 7))], [R(C([1], "stop", None))]),
    }
    calls = []
    for name in ("all_gather", "all_gather_object"):
        original = getattr(dist, name)
        def counting(*a, _name = name, _original = original, **k):
            calls.append(_name); return _original(*a, **k)
        setattr(dist, name, counting)
    report = {}
    for name, (a, b) in cases.items():
        calls.clear()
        try:
            vu._check_tp_outputs_agree(group, a if rank == 0 else b)
            report[name] = [True, list(calls)]
        except RuntimeError as e:
            assert "generated different tokens" in str(e)
            report[name] = [False, list(calls)]
    json.dump(report, open(os.path.join(sys.argv[1], "r%d.json" % rank), "w"))
    dist.destroy_process_group()
"""


def test_tp_outputs_agree_frames_requests_and_stop_reasons(tmp_path):
    """Regrouped completions, an empty request and changed stop reasons count as divergence; one fixed size gather."""
    r = _torchrun(tmp_path, _AGREE_WORKER)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    expect = {"equal": True, "none": True, "tokens": False, "grouping": False, "empty_request": False,
              "finish_reason": False, "stop_reason": False}
    for i in range(2):
        report = json.load(open(tmp_path / f"r{i}.json"))
        assert {k: v[0] for k, v in report.items()} == expect
        assert all(v[1] == ["all_gather"] for v in report.values()), report


_LORA_IDS_WORKER = """
    import types
    import torch.distributed as dist
    import unsloth_zoo.vllm_utils as vu
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    group = types.SimpleNamespace(world_size = 2, rank_in_group = rank, ranks = [0, 1], cpu_group = None)
    vu._vllm_tp_group = lambda: group
    for name in [n for n in vars(vu) if n.startswith("patch_") and n != "patch_vllm"]:
        setattr(vu, name, lambda *a, **k: None)
    vu.vllm_lora_add = types.SimpleNamespace(install = lambda: None)
    if rank == 0:
        vu.LORA_REQUEST_ID = 4
        vu._RESERVED_LORA_IDS.add(4)
    vu.patch_vllm()
    llm = types.SimpleNamespace(generate = lambda prompts, params = None, **kwargs: [])
    vu._install_tp_group_generate(llm)
    request = types.SimpleNamespace(lora_int_id = vu._next_auto_lora_id())
    llm.generate(["a"], None, lora_request = request)
    assert request.lora_int_id == 5
    dist.destroy_process_group()
"""


def test_tp_ranks_with_different_earlier_adapters_agree_on_the_next_id(tmp_path):
    r = _torchrun(tmp_path, _LORA_IDS_WORKER)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def test_tp_group_generate_concatenates_per_prompt_lora_requests(monkeypatch):
    class Group:
        world_size, rank_in_group, cpu_group = 2, 1, None

    seen = {}
    monkeypatch.setattr(vu, "_vllm_tp_group", lambda: Group())
    monkeypatch.setattr(vu, "_sync_tp_sampling_rng", lambda group: None)
    monkeypatch.setattr(vu, "_check_tp_outputs_agree", lambda group, outputs: None)
    lora = lambda i: types.SimpleNamespace(lora_int_id = i)

    def generate(prompts, sampling_params = None, **kwargs):
        seen["lora"] = [r.lora_int_id for r in kwargs["lora_request"]]
        return [f"out:{p}" for p in prompts]

    llm = types.SimpleNamespace(generate = generate)
    vu._install_tp_group_generate(llm)
    other = (["a"], None, [1], [lora(1)])
    monkeypatch.setattr(vu, "_tp_group_equal_inputs", lambda group, payload: ([other, payload], False))
    assert llm.generate(["b"], None, lora_request = [lora(2)]) == ["out:b"]
    assert seen["lora"] == [1, 2]

    single = (["a"], None, 1, None)
    monkeypatch.setattr(vu, "_tp_group_equal_inputs", lambda group, payload: ([single, payload], False))
    with pytest.raises(RuntimeError, match = "per-prompt lora_request lists"):
        llm.generate(["b"], None, lora_request = [lora(2)])


def test_generate_batches_pads_tp_ranks_to_equal_calls(monkeypatch):
    group = types.SimpleNamespace(cpu_group = "tp")
    monkeypatch.setattr(vu, "_vllm_tp_group", lambda: group)
    reduced = []

    def all_reduce(value, op, group = None):
        reduced.append(group)
        return 3

    monkeypatch.setattr(vu, "_all_reduce_int", all_reduce)
    calls = []
    llm = types.SimpleNamespace(_unsloth_tensor_parallel = 2,
                                generate = lambda batch, **kw: calls.append(list(batch)) or list(batch))
    assert vu.generate_batches(llm, ["a"], n_batches = 1) == ["a"]
    assert calls == [["a"], [], []]
    assert reduced == ["tp"]


def test_tp_engine_keeps_attention_lora_targets():
    """The attention fold is off at tp > 1, so vLLM LoRA must keep the attention targets."""
    import ast, inspect
    src = inspect.getsource(vu.load_vllm)
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.If) and "_MERGED_ROLLOUT_PUNICA_MODULES" in ast.unparse(node.body[0]):
            assert "tensor_parallel_size" in ast.unparse(node.test)
            break
    else:
        raise AssertionError("attention-only lora_target_modules branch not found")


def test_memory_estimate_is_per_tp_rank(monkeypatch):
    gib = 1024 ** 3
    monkeypatch.setattr(vu, "get_mem_info", lambda: (15 * gib, 15 * gib))
    config = types.SimpleNamespace(
        vocab_size = 32000, hidden_size = 4096, max_position_embeddings = 32768, num_hidden_layers = 32,
        intermediate_size = 11008, num_attention_heads = 32, num_key_value_heads = 8, tie_word_embeddings = False,
    )
    kw = dict(max_seq_length = 4096, gpu_memory_utilization = 0.9, account_for_gradients = False,
              weight_bytes = 16 * gib)
    one = vu.approximate_vllm_memory_usage(config, **kw)
    two = vu.approximate_vllm_memory_usage(config, tensor_parallel_size = 2, **kw)
    assert one[0] < 4096 <= two[0]
    assert vu.approximate_vllm_memory_usage(config, tensor_parallel_size = 1, **kw) == one


_EQUAL_WORKER = """
    import json, os, sys, types
    import torch
    import torch.distributed as dist
    import unsloth_zoo.vllm_utils as vu
    dist.init_process_group("gloo")
    group = types.SimpleNamespace(world_size = 2, cpu_group = None)
    lora = [types.SimpleNamespace(lora_int_id = 1, tensors = {"w": torch.ones(4)})]
    _, same = vu._tp_group_equal_inputs(group, (["a"], None, [1], lora))
    _, differ = vu._tp_group_equal_inputs(group, (["a", str(dist.get_rank())], None, [1], lora))
    json.dump({"same": same, "differ": differ}, open(os.path.join(sys.argv[1], "r%d.json" % dist.get_rank()), "w"))
    dist.destroy_process_group()
"""


def test_tp_equal_inputs_ignore_tensor_bearing_lora_requests(tmp_path):
    r = _torchrun(tmp_path, _EQUAL_WORKER)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for i in range(2):
        assert json.load(open(tmp_path / f"r{i}.json")) == {"same": True, "differ": False}


_DIGEST_WORKER = """
    import json, os, pickle, sys, types
    import torch.distributed as dist
    import unsloth_zoo.vllm_utils as vu
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    group = types.SimpleNamespace(world_size = world, cpu_group = None)
    received = []
    original = dist.all_gather_object
    def counting(out, obj, group = None):
        original(out, obj, group = group)
        received.append(sum(len(pickle.dumps(x)) for i, x in enumerate(out) if i != rank))
    dist.all_gather_object = counting
    # TRL's vllm_tensor_parallel_size > 1 hands every rank the same gathered token prompts.
    shared = [{"prompt_token_ids": list(range(1000, 1000 + 4096))} for _ in range(16)]
    own = [{"prompt_token_ids": [rank] * 4096}]
    steps = []
    for prompts in (shared, shared, shared, own, shared, shared):
        received.clear()
        gathered, same = vu._tp_group_equal_inputs(group, (prompts, None, 1, None))
        rows = None if gathered is None else [p["prompt_token_ids"][0] for x in gathered for p in x[0]]
        steps.append({"same": same, "bytes": sum(received), "calls": len(received), "rows": rows if not same else None})
    json.dump(steps, open(os.path.join(sys.argv[1], "r%d.json" % rank), "w"))
    dist.destroy_process_group()
"""


@pytest.mark.parametrize("nproc", [2, 4])
def test_tp_equal_inputs_exchange_a_digest_once_ranks_matched(tmp_path, nproc):
    """Equal inputs: after the first full gather, ranks exchange a digest, not every rank's prompt list."""
    r = _torchrun(tmp_path, _DIGEST_WORKER, nproc = nproc)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    full = None
    for i in range(nproc):
        steps = json.load(open(tmp_path / f"r{i}.json"))
        assert [s["same"] for s in steps] == [True, True, True, False, True, True]
        full = steps[0]["bytes"]
        assert full > 100_000 * (nproc - 1) and steps[0]["calls"] == 1
        # Digest only: no full prompt list crosses ranks.
        for k in (1, 2, 5):
            assert steps[k]["calls"] == 1 and steps[k]["bytes"] < 200 * nproc, steps[k]
        # Unequal inputs after a match: digest, then the full gather, concatenated in rank order.
        assert steps[3]["calls"] == 2 and steps[3]["rows"] == list(range(nproc))
        # Back on equal inputs, the first call is a full gather again.
        assert steps[4]["calls"] == 1 and steps[4]["bytes"] >= full


def test_tp_equal_inputs_digest_opt_out(tmp_path):
    r = _torchrun(tmp_path, _DIGEST_WORKER, UNSLOTH_VLLM_TP_INPUT_DIGEST = "0")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for i in range(2):
        steps = json.load(open(tmp_path / f"r{i}.json"))
        assert [s["same"] for s in steps] == [True, True, True, False, True, True]
        assert all(s["calls"] == 1 and s["bytes"] > 4096 for s in steps)


_SCHEDULER_WORKER = """
    import json, os, sys, types
    import torch.distributed as dist
    import unsloth_zoo.vllm_utils as vu
    gib = 1024 ** 3
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    info = (rank, int(os.environ["LOCAL_RANK"]), world)
    # 16 GiB cards; rank 1 has 8 GiB free, every other rank 14 GiB. TP2 engines: (0, 1) and (2, 3).
    free = 8 * gib if rank == 1 else 14 * gib
    vu.get_mem_info = lambda: (free, 16 * gib)
    config = types.SimpleNamespace(
        vocab_size = 32000, hidden_size = 4096, max_position_embeddings = 32768, num_hidden_layers = 32,
        intermediate_size = 11008, num_attention_heads = 32, num_key_value_heads = 8, tie_word_embeddings = False,
    )
    tokens, seqs, _, left_gb = vu.approximate_vllm_memory_usage(
        config, max_seq_length = 2048, gpu_memory_utilization = 0.9, account_for_gradients = False,
        weight_bytes = 6 * gib, tensor_parallel_size = 2,
    )

    def plan(tokens, seqs, left_gb):
        return [vu._fit_max_seq_length_to_kv_cache(2048, tokens), seqs, *vu._vllm_scheduler_table(left_gb)]

    local = plan(tokens, seqs, left_gb)
    explicit = (2048, 256, -1)
    a_tokens, a_seqs, a_left = vu._vllm_tp_engine_min(
        info, 2, (tokens, seqs, int(left_gb * gib)), explicit = explicit)
    agreed = plan(a_tokens, a_seqs, a_left / gib)
    try:
        vu._vllm_tp_engine_min(info, 2, (1,), explicit = (2048, 64 if rank == 1 else 256, -1))
        mismatch = None
    except ValueError as error:
        mismatch = str(error)
    json.dump({"local": local, "agreed": agreed, "mismatch": mismatch},
              open(os.path.join(sys.argv[1], "r%d.json" % rank), "w"))
    dist.destroy_process_group()
"""


def test_tp_engine_ranks_agree_on_the_scheduler_plan(tmp_path):
    """Each TP engine plans from its tightest rank; another engine in the same torchrun keeps its own plan."""
    r = _torchrun(tmp_path, _SCHEDULER_WORKER, nproc = 4)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = [json.load(open(tmp_path / f"r{i}.json")) for i in range(4)]
    # Without agreement the two ranks of engine (0, 1) plan different schedulers.
    assert out[0]["local"] != out[1]["local"]
    # Engine (0, 1) takes rank 1's plan on both ranks; engine (2, 3) is untouched by rank 1.
    assert out[0]["agreed"] == out[1]["agreed"] == out[1]["local"]
    assert out[2]["agreed"] == out[3]["agreed"] == out[2]["local"] == out[0]["local"]
    # Explicit limits are compared, never reduced: only engine (0, 1) disagrees, on both of its ranks.
    assert out[0]["mismatch"] and out[1]["mismatch"] and "max_num_seqs" in out[0]["mismatch"]
    assert out[2]["mismatch"] is None and out[3]["mismatch"] is None


def test_tp_engine_min_needs_no_collective_off_tp(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("collective on a single-engine path")

    monkeypatch.setattr(vu, "_all_gather_ints", boom)
    monkeypatch.setattr(vu, "_init_torchrun_process_group", boom)
    assert vu._vllm_tp_engine_min(None, 2, (4096, 32), explicit = (1, 2)) == [4096, 32]
    assert vu._vllm_tp_engine_min((0, 0, 2), 1, (4096, 32)) == [4096, 32]
    assert vu._vllm_tp_engine_min((0, 0, 2), None, (4096, 32)) == [4096, 32]


def test_load_vllm_agrees_before_clamp_and_on_retry():
    import inspect
    src = inspect.getsource(vu.load_vllm)
    first = src.index("_vllm_tp_engine_min(")
    assert first < src.index("_fit_max_seq_length_to_kv_cache(") < src.index("_vllm_scheduler_table(")
    assert src.index("_vllm_tp_engine_min(", first + 1) > src.index("_external_launcher_retry_agreed(")
