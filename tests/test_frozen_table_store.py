# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import gc
import json
import mmap
import os
import shutil
import sys
import threading

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from unsloth_zoo import frozen_table_store as fts
from unsloth_zoo.frozen_table_store import (
    FROZEN_TABLE_STATS,
    FrozenTableStore,
    UnslothFrozenTableEmbedding,
    make_fp8_block_decode,
    reset_frozen_table_stats,
    resolve_tensor_locations,
)


def _write_sharded(tmp_path, shards, prefix="t", files=2, extra=True):
    """Unrelated tensors are interleaved so offsets are not page aligned."""
    weight_map = {}
    per_file = [{} for _ in range(files)]
    for i, t in enumerate(shards):
        f = i % files
        per_file[f][f"{prefix}.shard_{i}.weight"] = t.contiguous()
        if extra:
            per_file[f][f"pad_{i}"] = torch.arange(7 + i, dtype=torch.int8)
    for f, tensors in enumerate(per_file):
        name = f"model-{f:05d}.safetensors"
        save_file(tensors, str(tmp_path / name))
        weight_map.update(dict.fromkeys(tensors, name))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return str(index), [f"{prefix}.shard_{i}.weight" for i in range(len(shards))]


@pytest.fixture
def bf16_table(tmp_path):
    torch.manual_seed(0)
    sizes = [37, 64, 1, 50]
    shards = [torch.randn(n, 20).to(torch.bfloat16) for n in sizes]
    index, names = _write_sharded(tmp_path, shards)
    return index, names, torch.cat(shards)


def _ids_with_edges(full):
    n = full.shape[0]
    edges = torch.tensor([0, 36, 37, 100, 101, 102, n - 1, 0, 37, 37, n - 1])
    rand = torch.randint(0, n, (5, 13))
    return [edges, rand, edges.view(1, -1).repeat(3, 1), torch.empty(0, dtype=torch.long)]


@pytest.mark.parametrize("reader", ["mmap", "pread"])
@pytest.mark.parametrize("mode", ["disk", "ram", "gpu"])
def test_gather_matches_embedding_oracle(bf16_table, reader, mode):
    index, names, full = bf16_table
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode=mode, reader=reader)
    assert store.num_rows == full.shape[0]
    for ids in _ids_with_edges(full):
        got = store.gather(ids)
        ref = F.embedding(ids, full)
        assert got.dtype == torch.bfloat16 and got.shape == ref.shape
        assert torch.equal(got, ref)
        assert torch.equal(store.gather(ids, dtype=torch.float32), ref.float())
    with pytest.raises(IndexError):
        store.gather(torch.tensor([full.shape[0]]))
    with pytest.raises(IndexError):
        store.gather(torch.tensor([-1]))
    store.close()


def test_madvise_page_aligned_and_real(bf16_table, monkeypatch):
    index, names, _ = bf16_table
    locs = resolve_tensor_locations(index, names=names)
    assert any(loc.offset % mmap.PAGESIZE for loc in locs.values())
    calls = []
    real = fts._madvise

    def spy(mm, start, length, advice):
        calls.append((start, length, advice))
        return real(mm, start, length, advice)

    monkeypatch.setattr(fts, "_madvise", spy)
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    rand = [c for c in calls if c[2] == getattr(mmap, "MADV_RANDOM", None)]
    if hasattr(mmap, "MADV_RANDOM"):
        assert len(rand) == len(names)
        for start, length, _ in rand:
            assert start % mmap.PAGESIZE == 0
            covered = [loc for loc in locs.values() if start <= loc.offset and loc.offset + loc.nbytes <= start + length]
            assert covered, (start, length)
        assert len(store.madvise_calls) == len(names)
    store.close()

    calls.clear()
    FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="ram").close()
    if hasattr(mmap, "MADV_WILLNEED"):
        assert any(c[2] == mmap.MADV_WILLNEED and c[0] % mmap.PAGESIZE == 0 for c in calls)


@pytest.mark.parametrize("widened", [False, True])
def test_fp8_e8m0_planes_match_reference(tmp_path, monkeypatch, widened):
    """widened stores fp32 scales, like Unsloth's converted DeepSeek-V4.1, and must decode without e8m0."""
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch without float8_e4m3fn")
    if not widened and not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("raw e8m0 scales need torch.float8_e8m0fnu")
    torch.manual_seed(0)
    n, dim, block = 300, 64, 32
    weight = (torch.randn(n, dim) * 4).to(torch.float8_e4m3fn)
    exponents = torch.randint(110, 140, (n, dim // block))
    scale_values = torch.pow(2.0, (exponents - 127).float())  # what e8m0 bytes 110..139 decode to
    stored = scale_values if widened else exponents.to(torch.uint8).view(torch.float8_e8m0fnu)
    save_file({"layers.1.engram.embed.weight": weight, "x": torch.ones(3), "layers.1.engram.embed.scale": stored},
              str(tmp_path / "model.safetensors"))
    if widened:
        monkeypatch.delattr(torch, "float8_e8m0fnu", raising=False)
    store = FrozenTableStore.from_checkpoint(
        str(tmp_path), {"weight": ["layers.1.engram.embed.weight"], "scale": ["layers.1.engram.embed.scale"]},
        decode=make_fp8_block_decode(block), mode="disk",
    )
    ids = torch.randint(0, n, (4, 9, 6))
    ids[0, 0, :3] = torch.tensor([0, n - 1, 0])
    # DeepseekV41EngramEmbedding.forward, fp8 branch
    values = F.embedding(ids, weight)
    scales = F.embedding(ids, scale_values)
    ref = (values.float().unflatten(-1, (-1, block)) * scales.unsqueeze(-1)).flatten(-2)
    got = store.gather(ids)
    assert got.dtype == torch.float32
    assert torch.equal(got, ref)
    store.close()


def test_module_has_no_tensors_and_memoizes_under_checkpoint(bf16_table):
    index, names, full = bf16_table
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="not bound"):
        emb(torch.tensor([1]))
    emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk"))
    proj = torch.nn.Linear(20, 3)
    model = torch.nn.ModuleDict({"emb": emb, "proj": proj})
    assert [n for n, _ in model.named_parameters()] == ["proj.weight", "proj.bias"]
    assert list(model.named_buffers()) == []
    assert set(model.state_dict()) == {"proj.weight", "proj.bias"}
    assert emb.weight.is_meta
    model.to(torch.float64)
    assert emb.table_dtype == torch.float64
    model.to(torch.float32)

    tokens = torch.randint(0, 50, (2, 7))

    def block(x):
        ids = (tokens * 3 + 1) % full.shape[0]  # fresh tensor on every (re)compute, as in Qwen4Exp
        return proj(emb(ids) * x).sum()

    x = torch.ones(2, 7, 20, requires_grad=True)
    reset_frozen_table_stats()
    out = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
    out.backward()
    assert FROZEN_TABLE_STATS["gathers"] == 1
    assert FROZEN_TABLE_STATS["memo_hits"] == 1
    ref_rows = F.embedding((tokens * 3 + 1) % full.shape[0], full.float())
    assert torch.allclose(x.grad, ref_rows * proj.weight.sum(0))
    assert torch.equal(emb((tokens * 3 + 1) % full.shape[0]), ref_rows)
    fts.frozen_table_next_step()
    emb((tokens * 3 + 1) % full.shape[0])
    emb((tokens * 3 + 2) % full.shape[0])
    assert FROZEN_TABLE_STATS["gathers"] == 3
    assert proj.weight.grad is not None and x.grad is not None


def test_memo_never_serves_stale_rows_and_runs_under_inference_mode(bf16_table):
    index, names, full = bf16_table
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk"))
    ref = full.float()
    ids = torch.tensor([0, 3])
    assert torch.equal(emb(ids), F.embedding(ids, ref))
    ids.fill_(5)  # updated in place: the cached rows belong to the old values
    assert torch.equal(emb(ids), F.embedding(ids, ref))
    with torch.inference_mode():
        inf_ids = torch.tensor([[1, 2], [7, 7]])
        assert torch.equal(emb(inf_ids), F.embedding(inf_ids, ref))
        assert torch.equal(emb(inf_ids), F.embedding(inf_ids, ref))


def test_bind_errors_are_loud(bf16_table, tmp_path):
    index, names, full = bf16_table
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
    model.layers[1].emb = UnslothFrozenTableEmbedding(full.shape[0], 20)
    with pytest.raises(RuntimeError, match="could not find"):
        fts.bind_frozen_tables(model, index)
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    with pytest.raises(ValueError, match="rows"):
        UnslothFrozenTableEmbedding(full.shape[0] + 1, 20).bind(store)
    with pytest.raises(TypeError):
        import pickle
        pickle.dumps(store)


modeling = None
try:
    import transformers.models.qwen4_exp.modeling_qwen4_exp as modeling  # noqa: F811
except Exception:
    pass
needs_qwen4 = pytest.mark.skipif(modeling is None, reason="transformers without qwen4_exp")


def _tiny_config():
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
    text = dict(
        model_type="qwen4_exp_text", num_hidden_layers=4, hidden_size=64, head_dim=16, num_attention_heads=4,
        num_key_value_heads=2, hc_count=2, hc_lowrank=16, full_attention_interval=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"], linear_conv_kernel_dim=4,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
        moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=4, num_experts_per_tok=2,
        ple_embed_dim=128, ple_layer_ids=[2], ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=8,
        ngram_vocab_size_base=1009, split_ngram_parts=4, make_ngram_vocab_size_divisible_by=4,
        indexer_head_dim=16, indexer_n_heads=2, indexer_kv_heads=1, indexer_budget=8, indexer_compress_ratio=4,
        mtp_num_hidden_layers=0, vocab_size=1000, bos_token_id=1, eos_token_id=2, pad_token_id=None,
        partial_rotary_factor=0.25, max_position_embeddings=512, tie_word_embeddings=False,
        rope_parameters={"mrope_interleaved": True, "mrope_section": [1, 1, 0], "partial_rotary_factor": 0.25,
                         "rope_theta": 10000000, "rope_type": "default"},
    )
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                  num_position_embeddings=64, patch_size=16, spatial_merge_size=2, temporal_patch_size=2,
                  in_channels=3, deepstack_visual_indexes=[])
    return Qwen4ExpConfig(text_config=text, vision_config=vision, tie_word_embeddings=False)


@pytest.fixture(scope="module")
def tiny_qwen4(tmp_path_factory):
    if modeling is None:
        pytest.skip("transformers without qwen4_exp")
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))  # the reference GDN kernels crawl when oversubscribed
    from unsloth_zoo.temporary_patches.qwen4_exp import patch_qwen4_exp_frozen_table
    assert patch_qwen4_exp_frozen_table(modeling)
    path = tmp_path_factory.mktemp("tiny_qwen4")
    torch.manual_seed(0)
    model = modeling.Qwen4ExpForConditionalGeneration(_tiny_config())  # from_config: a real table
    emb = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    assert type(emb) is torch.nn.Embedding
    with torch.no_grad():
        emb.weight.normal_(0, 1)
    model.to(torch.bfloat16).save_pretrained(str(path), max_shard_size="40KB")
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    shard_keys = sorted(k for k in index if "ngram_embedding.shard_" in k)
    assert len(shard_keys) == 4 and len(set(index.values())) > 1
    yield str(path), shard_keys
    torch.set_num_threads(threads)


class _SliceSpy:
    def __init__(self, key, real, log):
        self._key, self._real, self._log = key, real, log

    def __getitem__(self, idx):
        self._log.append(self._key)
        return self._real[idx]

    def __getattr__(self, name):
        return getattr(self._real, name)


class _OpenSpy:
    def __init__(self, real, log):
        self._real, self._log = real, log

    def get_slice(self, key):
        return _SliceSpy(key, self._real.get_slice(key), self._log)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _load(path, mode, monkeypatch, dtype, log=None):
    import transformers.modeling_utils as mu
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", mode)
    if log is not None:
        real_open = mu.safe_open
        monkeypatch.setattr(mu, "safe_open", lambda *a, **k: _OpenSpy(real_open(*a, **k), log))
    model = modeling.Qwen4ExpForConditionalGeneration.from_pretrained(path, dtype=dtype)
    monkeypatch.undo() if log is not None else None
    return model


@needs_qwen4
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tiny_qwen4_disk_load_matches_normal_load(tiny_qwen4, monkeypatch, dtype):
    path, shard_keys = tiny_qwen4
    ref_log = []
    ref = _load(path, "gpu", monkeypatch, dtype, log=ref_log)
    assert set(shard_keys) <= set(ref_log)  # the spy sees shard reads on the normal path
    ref_emb = ref.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    assert type(ref_emb) is torch.nn.Embedding and ref_emb.weight.dtype == dtype

    log = []
    model = _load(path, "disk", monkeypatch, dtype, log=log)
    emb = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    assert isinstance(emb, UnslothFrozenTableEmbedding) and emb.is_bound
    assert emb.frozen_table_store.mode == "disk"
    assert emb.table_dtype == dtype
    assert log and not [k for k in log if "ngram_embedding" in k and "shard_" in k], sorted(set(log))[:5]
    assert not [n for n, _ in model.named_parameters() if "ngram_embedding" in n]
    assert not [n for n, _ in model.named_buffers() if "ngram_embedding.weight" in n]
    # state_dict holds the checkpoint's own shard tensors as zero-copy views of the mapped files.
    sd = model.state_dict()
    assert sorted(k for k in sd if "ngram_embedding" in k) == shard_keys
    table_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    assert set(ref.state_dict()) - set(sd) == {table_key}
    assert torch.equal(torch.cat([sd[k] for k in shard_keys]).to(dtype), ref.state_dict()[table_key])
    from unsloth_zoo.device_map_planner import drop_no_placement_modules
    assert drop_no_placement_modules(model) == []
    assert model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding is emb
    for k, v in model.state_dict().items():
        if k not in shard_keys:
            assert torch.equal(v, ref.state_dict()[k]), k

    torch.manual_seed(1)
    ids = torch.randint(3, 1000, (2, 24))
    ids[0, 10] = 2  # eos inside the sequence: n-gram reset
    labels = ids.clone()
    reset_frozen_table_stats()
    for m in (ref, model):
        m.train()
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    out_ref = ref(input_ids=ids, labels=labels)
    out_ref.loss.backward()
    out = model(input_ids=ids, labels=labels)
    out.loss.backward()
    assert torch.equal(out.logits, out_ref.logits)
    assert torch.equal(out.loss, out_ref.loss)
    grads_ref = {n: p.grad for n, p in ref.named_parameters() if p.grad is not None}
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    grads_ref.pop("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight", None)
    assert set(grads) == set(grads_ref)
    for n in grads:
        assert torch.equal(grads[n], grads_ref[n]), n
    assert grads["model.language_model.layers.1.ple.key_proj.weight"].abs().sum() > 0
    # one disk gather for forward + checkpoint recompute
    assert FROZEN_TABLE_STATS["gathers"] == 1
    assert FROZEN_TABLE_STATS["memo_hits"] >= 1
    assert FROZEN_TABLE_STATS["unique_rows"] <= 2 * 24 * 16


@needs_qwen4
def test_tiny_qwen4_disk_model_saves_and_reloads(tiny_qwen4, monkeypatch, tmp_path):
    path, shard_keys = tiny_qwen4
    model = _load(path, "disk", monkeypatch, torch.bfloat16)
    model.load_state_dict(model.state_dict())
    out = tmp_path / "saved"
    model.save_pretrained(str(out), max_shard_size="40KB")
    with pytest.raises(ValueError, match="Save to a different directory"):
        model.save_pretrained(path)   # would overwrite the files the table streams from
    saved = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert sorted(k for k in saved if "ngram_embedding" in k) == shard_keys
    ids = torch.randint(3, 1000, (1, 16))
    with torch.no_grad():
        want = _load(path, "gpu", monkeypatch, torch.bfloat16)(input_ids=ids).logits
        for mode in ("gpu", "disk"):
            got = _load(str(out), mode, monkeypatch, torch.bfloat16)(input_ids=ids).logits
            assert torch.equal(got, want), mode


@needs_qwen4
def test_tiny_qwen4_disk_model_state_dict_reloads(tiny_qwen4, monkeypatch, tmp_path):
    import warnings
    from safetensors.torch import load_file
    path, shard_keys = tiny_qwen4
    model = _load(path, "disk", monkeypatch, torch.bfloat16)
    out = tmp_path / "checkpoint-1"
    model.save_pretrained(str(out), max_shard_size="40KB")
    saved = {}
    for fn in sorted(set(json.loads((out / "model.safetensors.index.json").read_text())["weight_map"].values())):
        saved.update(load_file(str(out / fn)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        assert not model.load_state_dict(model.state_dict(), strict=True).unexpected_keys
        result = model.load_state_dict(saved, strict=False)
    assert not [k for k in result.unexpected_keys if "ngram_embedding" in k]
    torch.manual_seed(2)
    other = {k: (torch.randn_like(v.float()).to(v.dtype) if "ngram_embedding" in k else v) for k, v in saved.items()}
    with pytest.warns(UserWarning, match="bind_frozen_tables"):
        result = model.load_state_dict(other, strict=False)
    assert sorted(k for k in result.unexpected_keys if "ngram_embedding" in k) == shard_keys
    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match="ngram_embedding"):
        model.load_state_dict(other, strict=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_table_is_read_in_its_checkpoint_dtype(tmp_path, dtype):
    torch.manual_seed(0)
    shards = [torch.randn(n, 6).to(dtype) for n in (5, 9)]
    index, names = _write_sharded(tmp_path, shards)
    full = torch.cat(shards)
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    ids = torch.tensor([0, 4, 5, 13, 4])
    assert torch.equal(store.gather(ids), full[ids])
    assert torch.equal(store.gather(ids, dtype=torch.float64), full[ids].double())
    store.close()


@needs_qwen4
def test_tiny_qwen4_from_config_keeps_real_table(tiny_qwen4, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "disk")
    model = modeling.Qwen4ExpForConditionalGeneration(_tiny_config())
    emb = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    assert type(emb) is torch.nn.Embedding


@needs_qwen4
@pytest.mark.parametrize("mode", ["disk", "gpu", "auto"])
def test_tiny_qwen4_missing_table_is_loud(tiny_qwen4, monkeypatch, tmp_path, mode):
    path, shard_keys = tiny_qwen4
    from safetensors.torch import load_file
    index = json.loads((open(os.path.join(path, "model.safetensors.index.json")).read()))
    tensors = {}
    for f in sorted(set(index["weight_map"].values())):
        tensors.update(load_file(os.path.join(path, f)))
    for k in shard_keys:
        tensors.pop(k)
    save_file(tensors, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    for f in os.listdir(path):
        if f.endswith(".json") and "index" not in f:
            (tmp_path / f).write_text(open(os.path.join(path, f)).read())
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", mode)
    with pytest.raises(RuntimeError, match="could not find frozen table") as stopped:
        modeling.Qwen4ExpForConditionalGeneration.from_pretrained(str(tmp_path))
    message = str(stopped.value)
    assert str(tmp_path / "model.safetensors") in message and "ngram_embedding.weight" in message
    assert "UNSLOTH_FROZEN_TABLE" not in message
    exec(message[message.index("from unsloth_zoo"):].replace("path/to/the/start/checkpoint", path))
    repaired = modeling.Qwen4ExpForConditionalGeneration.from_pretrained(str(tmp_path))
    complete = modeling.Qwen4ExpForConditionalGeneration.from_pretrained(path)
    ids = torch.arange(50)[None]
    tables = [m.model.language_model.layers[1].ple.ple_embedding.ngram_embedding for m in (repaired, complete)]
    assert torch.equal(tables[0](ids), tables[1](ids))
    with pytest.raises(ValueError, match="has no lookup table"):
        fts.copy_missing_tables(path, str(tmp_path))


def test_copy_missing_tables_leaves_a_table_stored_in_another_layout(tmp_path):
    name = "model.language_model.layers.{}.ple.ple_embedding.ngram_embedding."
    start, saved = tmp_path / "start", tmp_path / "saved"
    start.mkdir(), saved.mkdir()
    save_file({name.format(i) + f"shard_{j}.weight": torch.full((2, 4), 1.0) for i in (1, 2) for j in (0, 1)},
              str(start / "model.safetensors"))
    save_file({name.format(1) + "weight": torch.zeros(4, 4)}, str(saved / "model.safetensors"))
    assert fts.copy_missing_tables(str(start), str(saved)) == [name.format(2) + f"shard_{j}.weight" for j in (0, 1)]
    index = json.loads((saved / "model.safetensors.index.json").read_text())["weight_map"]
    assert index[name.format(1) + "weight"] == "model-weights.safetensors" and len(index) == 3
    with pytest.raises(ValueError, match="has no lookup table"):
        fts.copy_missing_tables(str(start), str(saved))


@needs_qwen4
@pytest.mark.parametrize("mode", ["gpu", "auto"])
def test_tiny_qwen4_table_under_another_name_still_loads(tiny_qwen4, monkeypatch, tmp_path, mode):
    path, shard_keys = tiny_qwen4
    from safetensors.torch import load_file
    index = json.loads((open(os.path.join(path, "model.safetensors.index.json")).read()))
    tensors = {}
    for f in sorted(set(index["weight_map"].values())):
        tensors.update(load_file(os.path.join(path, f)))
    prefix = shard_keys[0].split("ngram_embedding.shard_")[0]
    for k in shard_keys:
        tensors[k.replace(prefix + "ngram_embedding.", "my_table.")] = tensors.pop(k)
    save_file(tensors, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    for f in os.listdir(path):
        if f.endswith(".json") and "index" not in f:
            (tmp_path / f).write_text(open(os.path.join(path, f)).read())
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", mode)
    cls = modeling.Qwen4ExpForConditionalGeneration
    model = cls.from_pretrained(str(tmp_path), key_mapping={r"^my_table\.": prefix + "ngram_embedding."})
    complete = cls.from_pretrained(path)
    tables = [m.model.language_model.layers[1].ple.ple_embedding.ngram_embedding.weight for m in (model, complete)]
    assert torch.equal(*tables)


@needs_qwen4
@pytest.mark.parametrize("mode", ["disk", "gpu", "auto"])
def test_tiny_qwen4_text_only_and_adapter_folder_load(tiny_qwen4, monkeypatch, tmp_path, mode):
    pytest.importorskip("peft")
    from peft import AutoPeftModelForCausalLM, LoraConfig, get_peft_model
    path, _ = tiny_qwen4
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", mode)
    text = modeling.Qwen4ExpForCausalLM.from_pretrained(path)
    get_peft_model(text, LoraConfig(target_modules=["q_proj"], task_type="CAUSAL_LM")).save_pretrained(str(tmp_path))
    again = AutoPeftModelForCausalLM.from_pretrained(str(tmp_path)).get_base_model()
    ids = torch.arange(50)[None]
    full = modeling.Qwen4ExpForConditionalGeneration.from_pretrained(path).model.language_model
    want = full.layers[1].ple.ple_embedding.ngram_embedding(ids)
    native = modeling.Qwen4ExpForCausalLM.from_pretrained(path)
    native.load_adapter(str(tmp_path))
    folder = modeling.Qwen4ExpForCausalLM.from_pretrained(str(tmp_path))
    for model in (text, again, native, folder):
        assert torch.equal(model.model.layers[1].ple.ple_embedding.ngram_embedding(ids), want)


def test_lookup_compiles_fullgraph_without_recompiles(bf16_table):
    index, names, full = bf16_table
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk"))
    torch._dynamo.reset()
    fn = torch.compile(lambda ids, x: emb(ids) * x, fullgraph=True, backend="aot_eager", dynamic=True)
    for n in (5, 9, 17):
        ids = torch.randint(0, full.shape[0], (2, n))
        assert torch.equal(fn(ids, torch.ones(2, n, 20)), F.embedding(ids, full.float()))


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_lookup_cast_after_compile_recompiles_with_the_new_dtype(bf16_table, backend):
    # The table owns no tensor, so only the op's own arguments can tell a compiled graph its dtype changed.
    from torch._dynamo.testing import CompileCounterWithBackend
    if backend == "inductor":
        from _cpu_compiler_skip import skip_without_cpu_inductor
        skip_without_cpu_inductor()
    index, names, full = bf16_table
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk"))
    torch._dynamo.reset()
    counter = CompileCounterWithBackend(backend)
    fn = torch.compile(lambda ids: emb(ids) * 1.5, fullgraph=True, backend=counter, dynamic=True)
    ids = torch.randint(0, full.shape[0], (2, 7))
    torch.testing.assert_close(fn(ids), F.embedding(ids, full.float()) * 1.5)
    emb.double()
    out = fn(ids)
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, F.embedding(ids, full.double()) * 1.5)
    assert counter.frame_count == 2
    torch._dynamo.reset()


def test_direct_bind_checks_the_row_shape(bf16_table):
    index, names, full = bf16_table
    emb = UnslothFrozenTableEmbedding(full.shape[0], 7, dtype=torch.float32)
    with pytest.raises(ValueError, match="rows decode to"):
        emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk"))


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to replace a file that is mapped, so a stale mapping cannot arise")
def test_a_file_replaced_at_the_same_path_is_mapped_again(tmp_path):
    shards = [torch.full((3, 4), 1.0, dtype=torch.bfloat16)]
    index, names = _write_sharded(tmp_path, shards, files=1)
    first = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    import os as _os, time as _t
    _t.sleep(0.01)
    _write_sharded(tmp_path, [torch.full((3, 4), 7.0, dtype=torch.bfloat16)], files=1)
    second = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    assert second.gather(torch.tensor([0])).float().unique().tolist() == [7.0]
    first.close(), second.close()


def test_full_finetuning_keeps_the_ngram_table_trainable_in_auto_mode(monkeypatch):
    from unsloth_zoo.temporary_patches.qwen4_exp import _ngram_table_wanted
    monkeypatch.setattr(fts, "_SMALL_TABLE_BYTES", 0)
    monkeypatch.setattr(fts, "_available_host_bytes", lambda: 1 << 40)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "auto")
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "0")
    assert _ngram_table_wanted(1000, 16, torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_ENABLE_FULL_FINETUNING", "1")
    assert not _ngram_table_wanted(1000, 16, torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "disk")
    assert _ngram_table_wanted(1000, 16, torch.bfloat16)


def test_exported_shards_do_not_share_a_storage(bf16_table):
    index, names, full = bf16_table
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    emb.bind(store)
    emb.checkpoint_suffixes = {"weight": [f"shard_{i}.weight" for i in range(len(names))]}
    sd = emb.state_dict()
    ptrs = [t.untyped_storage().data_ptr() for t in sd.values()]
    assert len(set(ptrs)) == len(ptrs)   # a save must not see tied views and clone them into RAM
    assert torch.equal(torch.cat(list(sd.values())), full)


def test_deepcopy_registers_its_own_lookup(bf16_table):
    import copy, gc
    index, names, full = bf16_table
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk"))
    twin = copy.deepcopy(emb)
    assert twin._handle != emb._handle and twin.frozen_table_store is emb.frozen_table_store
    twin.to(torch.float64)
    ids = torch.tensor([0, 5, 99])
    assert emb(ids).dtype == torch.float32 and twin(ids).dtype == torch.float64
    del emb
    gc.collect()
    assert torch.equal(twin(ids), full[ids].double())


def test_lookup_op_is_tagged_cudagraph_unsafe():
    tag = getattr(torch._C.Tag, "cudagraph_unsafe", None)
    if tag is None or fts._LOOKUP_OP is None:
        pytest.skip("torch without the cudagraph_unsafe tag or custom_op")
    assert tag in torch.ops.unsloth_zoo.frozen_table_lookup_v2.default.tags


def test_exported_tensors_outlive_the_store(bf16_table):
    import gc
    index, names, full = bf16_table
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk"))
    emb.checkpoint_suffixes = {"weight": [f"shard_{i}.weight" for i in range(len(names))]}
    sd = emb.state_dict()
    del emb
    gc.collect()
    assert torch.equal(torch.cat([t.clone() for t in sd.values()]), full)   # still mapped, no dangling pointer


def test_pinned_staging_is_owned_by_one_gather_at_a_time(bf16_table, monkeypatch):
    import threading
    index, names, full = bf16_table
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    inside, overlap = [0], [False]
    real = store._gather_raw_unique

    def spy(*a, **k):
        inside[0] += 1
        overlap[0] |= inside[0] > 1
        try:
            __import__("time").sleep(0.01)
            return real(*a, **k)
        finally:
            inside[0] -= 1
    monkeypatch.setattr(store, "_gather_raw_unique", spy)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(store, "_staging_buffer", lambda plane, rows, pin: torch.empty((rows, plane.row_bytes), dtype=torch.uint8))
    dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)

    class _Dev:
        def __init__(self, d): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    class _Ev:
        def record(self, *a): pass
    monkeypatch.setattr(torch.cuda, "device", _Dev)
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d=None: None)
    threads = [threading.Thread(target=store.gather_raw_unique, args=(torch.tensor([1, 2, 3]), dev)) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not overlap[0]


needs_fp8 = pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason="torch without float8_e4m3fn")


def _fp8_table(rows=64, cols=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    full = torch.randn(rows, cols, generator=g) * 0.05
    scale = torch.tensor([float(full.abs().max()) / 448.0], dtype=torch.bfloat16)
    q = (full / scale.float()).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q, scale


@needs_fp8
@pytest.mark.parametrize("mode", ["disk", "ram"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fp8_tensor_scaled_rows_match_fp8_embedding(tmp_path, mode, dtype):
    q, scale = _fp8_table()
    index, names = _write_sharded(tmp_path, list(torch.chunk(q, 4)))
    decode = fts.make_fp8_tensor_scaled_decode("F8_E4M3", scale)
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, decode=decode, mode=mode)
    ids = torch.tensor([[0, 15, 16, 17, 63, 63, 31]])
    # transformers' FP8Embedding casts the rows and the scale to the load dtype, then multiplies.
    want = q[ids].to(dtype) * scale.to(dtype)
    got = store.gather(ids, dtype=dtype)
    assert got.dtype == dtype and torch.equal(got, want)
    store.close()


@needs_fp8
def test_fp8_rows_never_decode_without_their_scale(tmp_path):
    q, _ = _fp8_table()
    index, names = _write_sharded(tmp_path, list(torch.chunk(q, 4)))
    with pytest.raises(ValueError, match="needs its scale"):
        FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    with pytest.raises(ValueError, match="per-tensor scaled table"):
        fts.make_fp8_tensor_scaled_decode("F8_E4M3", torch.ones(4))


@needs_fp8
def test_bind_reads_the_fp8_table_scale_and_refuses_a_missing_one(tmp_path):
    q, scale = _fp8_table()
    module = UnslothFrozenTableEmbedding(64, 16, dtype=torch.bfloat16)
    model = torch.nn.Module()
    model.tbl = module
    bare = tmp_path / "bare"
    bare.mkdir()
    index, _ = _write_sharded(bare, list(torch.chunk(q, 4)), prefix="tbl")
    with pytest.raises(RuntimeError, match="without a per-tensor weight_scale"):
        fts.bind_frozen_tables(model, index, mode="disk")
    scaled = tmp_path / "scaled"
    scaled.mkdir()
    index, names = _write_sharded(scaled, list(torch.chunk(q, 4)), prefix="tbl")
    save_file({"tbl.weight_scale": scale}, str(scaled / "scale.safetensors"))
    wm = json.loads(open(index).read())
    wm["weight_map"]["tbl.weight_scale"] = "scale.safetensors"
    open(index, "w").write(json.dumps(wm))
    fts.bind_frozen_tables(model, index, mode="disk")
    ids = torch.tensor([3, 40, 63])
    with torch.no_grad():
        assert torch.equal(module(ids), q[ids].to(torch.bfloat16) * scale)
    sd = model.state_dict()
    assert torch.equal(sd["tbl.weight_scale"], scale)
    assert sorted(k for k in sd if k.startswith("tbl.shard_")) == sorted(names)


def _block_scaled_shards(kind, rows=64, cols=64):
    """Tensors of a table with a scale per block of each row, and the values by the formats' own definitions."""
    g = torch.Generator().manual_seed(1)
    size = 32 if kind == "mxfp8" else 16
    if kind == "mxfp8":
        codes = (torch.randn(rows, cols, generator=g) * 16).clamp(-448, 448).to(torch.float8_e4m3fn)
        scales = torch.randint(110, 125, (rows, cols // size), generator=g).to(torch.uint8)
        values, factor, extra = codes.double(), 2.0 ** (scales.double() - 127), {}
    else:
        codes = torch.randint(0, 256, (rows, cols // 2), generator=g).to(torch.uint8)
        scales = (torch.randint(1, 60, (rows, cols // size), generator=g) / 16).to(torch.float8_e4m3fn)
        level = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        level += [-x for x in level]
        values = torch.tensor([[v for b in row for v in (level[b & 15], level[b >> 4])] for row in codes.tolist()],
                              dtype=torch.float64)
        extra = {"tbl.weight_scale_2": torch.tensor([1 / 800.0])}
        factor = scales.double() * extra["tbl.weight_scale_2"].double()
    want = (values.view(rows, -1, size) * factor[..., None]).view(rows, cols)
    tensors = dict(extra)
    for i, (c, s) in enumerate(zip(codes.chunk(4), scales.chunk(4))):
        tensors |= {f"tbl.shard_{i}.weight": c.contiguous(), f"tbl.shard_{i}.weight_scale": s.contiguous()}
    return tensors, want


@needs_fp8
@pytest.mark.parametrize("mode", ["disk", "ram"])
@pytest.mark.parametrize("kind", ["mxfp8", "nvfp4"])
def test_tables_with_a_scale_per_block_are_decoded(tmp_path, kind, mode):
    tensors, want = _block_scaled_shards(kind)
    path = str(tmp_path / "model.safetensors")
    save_file(tensors, path)
    model = torch.nn.Module()
    model.tbl = UnslothFrozenTableEmbedding(64, 64, dtype=torch.float32)
    fts.bind_frozen_tables(model, path, mode=mode)
    ids = torch.tensor([[0, 15, 16, 63], [31, 32, 48, 0]])
    with torch.no_grad():
        torch.testing.assert_close(model.tbl(ids), want[ids].float(), rtol=1e-6, atol=0)
    # The stored planes keep their names; a full save writes the decoded rows, which any loader reads.
    sd = model.state_dict()
    assert set(sd) == set(tensors) and all(torch.equal(sd[k].view(-1), tensors[k].view(-1)) for k in sd)
    with fts.full_table_export():
        full = model.state_dict()
    assert list(full) == ["tbl.weight"]
    torch.testing.assert_close(full["tbl.weight"], want.float(), rtol=1e-6, atol=0)
    for saved in (sd, full):  # a resume loads either back
        assert model.load_state_dict(saved, strict=True).unexpected_keys == []
    with pytest.raises(RuntimeError, match="Unexpected key"), pytest.warns(UserWarning, match="not loaded"):
        model.load_state_dict({"tbl.weight": full["tbl.weight"] * 2})


@needs_fp8
def test_block_scales_that_do_not_fit_the_rows_stop(tmp_path):
    tensors, _ = _block_scaled_shards("mxfp8")
    for i in range(4):
        tensors[f"tbl.shard_{i}.weight_scale"] = tensors[f"tbl.shard_{i}.weight_scale"][:, :1].contiguous()
    path = str(tmp_path / "model.safetensors")
    save_file(tensors, path)
    model = torch.nn.Module()
    model.tbl = UnslothFrozenTableEmbedding(64, 64)
    with pytest.raises(RuntimeError, match="without a per-tensor weight_scale"):
        fts.bind_frozen_tables(model, path, mode="disk")


@needs_fp8
@pytest.mark.parametrize("fault", ["wide blocks", "no weight_scale_2", "two weight_scale_2", "a shard without scales"])
def test_an_nvfp4_table_that_cannot_be_decoded_stops(tmp_path, fault):
    tensors, _ = _block_scaled_shards("nvfp4")
    match = "stored as NVFP4"
    if fault == "wide blocks":
        for i in range(4):
            tensors[f"tbl.shard_{i}.weight_scale"] = tensors[f"tbl.shard_{i}.weight_scale"][:, :2].contiguous()
    elif fault == "no weight_scale_2":
        del tensors["tbl.weight_scale_2"]
    elif fault == "two weight_scale_2":
        tensors["tbl.weight_scale_2"] = torch.ones(2)
    else:
        del tensors["tbl.shard_2.weight_scale"]
        match = "expected"
    path = str(tmp_path / "model.safetensors")
    save_file(tensors, path)
    model = torch.nn.Module()
    model.tbl = UnslothFrozenTableEmbedding(64, 64)
    with pytest.raises(RuntimeError, match=match):
        fts.bind_frozen_tables(model, path, mode="disk")


@needs_fp8
@pytest.mark.parametrize("kind", ["mxfp8", "nvfp4"])
def test_block_scaled_decode_without_the_float8_view_is_bitwise_equal(monkeypatch, kind):
    if kind == "mxfp8":
        decode, width, scale = fts.make_mxfp8_decode(256, 8), 256, torch.arange(256).to(torch.uint8).view(32, 8)
    else:
        decode, width = fts.make_nvfp4_decode(512, 32, torch.tensor([1 / 800.0])), 256
        scale = torch.arange(256).to(torch.uint8).repeat(4).view(32, 32)
    codes = (torch.arange(32)[:, None] * 7 + torch.arange(width)).to(torch.uint8)
    planes = {"weight": codes, "weight_scale": scale}
    want = decode(planes, torch.bfloat16)
    monkeypatch.setattr(fts, "_fp8_view_supported", lambda device: False)
    assert torch.equal(decode(planes, torch.bfloat16).view(torch.int16), want.view(torch.int16))


@needs_fp8
def test_provenance_tells_another_weight_scale_2(tmp_path):
    tensors, _ = _block_scaled_shards("nvfp4")
    models = []
    for name in ("a", "b"):
        path = str(tmp_path / f"{name}.safetensors")
        save_file(tensors, path)
        model = torch.nn.Module()
        model.tbl = UnslothFrozenTableEmbedding(64, 64)
        fts.bind_frozen_tables(model, path, mode="disk")
        models.append(fts.frozen_table_provenance(model))
        tensors["tbl.weight_scale_2"] = tensors["tbl.weight_scale_2"] * 2
    assert fts.compare_frozen_table_provenance(models[0], models[0]) == []
    assert fts.compare_frozen_table_provenance(*models) == ["tbl: decoder scale differs from the saved base table"]


@needs_fp8
@pytest.mark.parametrize("sharded, reads", [(True, 4), (False, 4)])  # counts before scales per block were read
def test_a_table_with_one_scale_reads_no_more_headers(tmp_path, monkeypatch, sharded, reads):
    q = torch.randn(64, 32).to(torch.float8_e4m3fn)
    path, _ = _scaled_fp8_checkpoint(tmp_path, q, torch.tensor([0.5]), sharded=sharded)
    calls, header = [], fts.read_safetensors_header
    monkeypatch.setattr(fts, "read_safetensors_header", lambda p: calls.append(p) or header(p))
    model = torch.nn.Module()
    model.tbl = UnslothFrozenTableEmbedding(64, 32, dtype=torch.float32)
    fts.bind_frozen_tables(model, path, mode="disk")
    ids = torch.arange(64)
    assert torch.equal(model.tbl(ids), q.float() * 0.5)
    assert len(calls) <= reads and model.tbl.frozen_table_store.planes.keys() == {"weight"}


def _scaled_fp8_checkpoint(tmp_path, q, scale, sharded=True):
    if not sharded:
        save_file({"tbl.weight": q, "tbl.weight_scale": scale}, str(tmp_path / "model.safetensors"))
        return str(tmp_path / "model.safetensors"), ["tbl.weight"]
    index, names = _write_sharded(tmp_path, list(torch.chunk(q, 4)), prefix="tbl")
    save_file({"tbl.weight_scale": scale}, str(tmp_path / "scale.safetensors"))
    wm = json.loads(open(index).read())
    wm["weight_map"]["tbl.weight_scale"] = "scale.safetensors"
    open(index, "w").write(json.dumps(wm))
    return index, names


@needs_fp8
@pytest.mark.parametrize("sharded", [True, False])
@pytest.mark.parametrize("dequantize", [True, None, False])
def test_dequantized_fp8_table_full_save_writes_scaled_rows(tmp_path, dequantize, sharded):
    """A dequantized FP8 load drops quantization_config, so a full save must write decoded rows."""
    import types
    q, scale = _fp8_table()
    index, names = _scaled_fp8_checkpoint(tmp_path, q, scale, sharded)
    model = torch.nn.Module()
    model.tbl = UnslothFrozenTableEmbedding(64, 16, dtype=torch.bfloat16)
    quantizer = None if dequantize is None else types.SimpleNamespace(
        quantization_config=types.SimpleNamespace(quant_method="fp8", dequantize=dequantize))
    fts.bind_frozen_tables(model, index, mode="disk", quantizer=quantizer)
    want = q.to(torch.bfloat16) * scale
    stored = sorted(names) + ["tbl.weight_scale"]
    assert sorted(model.state_dict()) == stored
    with fts.full_table_export():
        sd = model.state_dict()
    if dequantize is False:  # FP8 kept: the config keeps quantization_config, the scale goes with the shards
        assert sorted(sd) == stored
        return
    assert sorted(sd) == ["tbl.weight"] and torch.equal(sd["tbl.weight"], want)
    assert not model.load_state_dict({"tbl.weight": want.clone()}, strict=True).unexpected_keys
    supplied = model.state_dict()
    assert fts._prepare_full_table_save(model, (), {"state_dict": supplied})
    assert sorted(supplied) == ["tbl.weight"] and torch.equal(supplied["tbl.weight"], want)
    supplied["tbl.weight"] = marker = want.clone()
    assert fts._prepare_full_table_save(model, (), {"state_dict": supplied}) and supplied["tbl.weight"] is marker


@pytest.fixture(scope="module")
def tiny_qwen4_fp8(tiny_qwen4, tmp_path_factory):
    """The tiny Qwen4Exp re-saved the way unsloth/Qwen3.8-Flash-Next-FP8 stores its table."""
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch without float8_e4m3fn")
    try:
        from transformers.integrations.finegrained_fp8 import FP8Embedding  # noqa: F401
        import accelerate  # noqa: F401
    except Exception:
        pytest.skip("transformers without FP8Embedding, or no accelerate")
    from safetensors.torch import load_file
    src, shard_keys = tiny_qwen4
    out = tmp_path_factory.mktemp("tiny_qwen4_fp8")
    index = json.loads(open(os.path.join(src, "model.safetensors.index.json")).read())["weight_map"]
    tables = {}
    for fn in sorted(set(index.values())):
        tables.update({k: v for k, v in load_file(os.path.join(src, fn)).items() if k in shard_keys})
    amax = max(float(v.float().abs().max()) for v in tables.values())
    scale = torch.tensor([amax / 448.0], dtype=torch.bfloat16)
    prefix = shard_keys[0].split(".shard_")[0]
    weight_map, linears = {}, set()
    for fn in sorted(set(index.values())):
        sd = load_file(os.path.join(src, fn))
        new = {}
        for k, v in sd.items():
            if k in tables:
                new[k] = (v.float() / scale.float()).clamp(-448, 448).to(torch.float8_e4m3fn)
            else:
                new[k] = v
                if k.endswith(".weight") and v.dim() == 2:
                    linears.add(k[: -len(".weight")])
                if ".mlp.experts." in k:
                    # With a GPU, transformers' fused FP8Experts would read unscaled bf16 weights as FP8 (NaN).
                    linears.add(k.split(".mlp.experts.")[0] + ".mlp.experts")
        if index[shard_keys[0]] == fn:
            new[prefix + ".weight_scale"] = scale
        save_file(new, str(out / fn), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(new, fn))
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    cfg = json.loads(open(os.path.join(src, "config.json")).read())
    cfg["quantization_config"] = {
        "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
        "modules_to_not_convert": sorted(linears) + ["lm_head"],
        "modules_to_convert": [prefix.split("model.language_model.", 1)[-1]],
    }
    (out / "config.json").write_text(json.dumps(cfg))
    return str(out), shard_keys, prefix


@needs_qwen4
def test_tiny_qwen4_fp8_disk_load_matches_fp8_embedding(tiny_qwen4_fp8, monkeypatch, tmp_path):
    path, shard_keys, prefix = tiny_qwen4_fp8
    ref = _load(path, "gpu", monkeypatch, torch.bfloat16)
    ref_emb = ref.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    assert type(ref_emb).__name__ == "FP8Embedding"
    model = _load(path, "disk", monkeypatch, torch.bfloat16)
    emb = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    assert isinstance(emb, UnslothFrozenTableEmbedding) and emb.is_bound
    ids = torch.arange(0, emb.num_embeddings, 97).unsqueeze(0)
    x = torch.randint(3, 1000, (1, 24))
    with torch.no_grad():
        assert torch.equal(emb(ids), ref_emb(ids))
        assert torch.equal(model(input_ids=x).logits, ref(input_ids=x).logits)
    sd = model.state_dict()
    assert sorted(k for k in sd if ".shard_" in k and "ngram_embedding" in k) == shard_keys
    assert torch.equal(sd[prefix + ".weight_scale"], ref.state_dict()[prefix + ".weight_scale"].to(torch.bfloat16))
    # transformers may fail to save a dequantized FP8 load, so check only if the reference model saves.
    try:
        ref.save_pretrained(str(tmp_path / "ref_saved"))
    except ValueError:
        return
    out = tmp_path / "saved"
    model.save_pretrained(str(out))
    with torch.no_grad():
        want = ref(input_ids=x).logits
        for mode in ("gpu", "disk"):
            got = _load(str(out), mode, monkeypatch, torch.bfloat16)(input_ids=x).logits
            assert torch.equal(got, want), mode


@needs_qwen4
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids = ["bf16", "fp32"])
def test_an_fp8_table_loaded_as_an_ordinary_embedding_is_scaled(tiny_qwen4_fp8, monkeypatch, tmp_path, dtype):
    """Without an fp8 quantization_config, transformers casts the fp8 rows and drops weight_scale."""
    path, shard_keys, prefix = tiny_qwen4_fp8
    src = tmp_path / "plain"
    shutil.copytree(path, src)
    cfg = json.loads((src / "config.json").read_text())
    del cfg["quantization_config"]
    (src / "config.json").write_text(json.dumps(cfg))
    stored = _load(str(src), "disk", monkeypatch, dtype)
    plain = _load(str(src), "gpu", monkeypatch, dtype)
    emb = plain.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    assert type(emb) is torch.nn.Embedding and emb.weight.dtype == dtype
    ids = torch.arange(0, emb.num_embeddings, 97).unsqueeze(0)
    x = torch.randint(3, 1000, (1, 24))
    with torch.no_grad():
        want = stored.model.language_model.layers[1].ple.ple_embedding.ngram_embedding(ids)
        assert want.abs().max() < 100 and torch.equal(emb(ids).to(want.dtype), want)
        assert torch.equal(plain(input_ids = x).logits, stored(input_ids = x).logits)


def test_resident_table_gathers_without_unique_or_memo(bf16_table):
    index, names, full = bf16_table
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="gpu", device=torch.device("cpu"))
    assert store.resident_on(torch.device("cpu"))
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(store)
    proj = torch.nn.Linear(20, 3)
    tokens = torch.randint(0, 50, (2, 7))

    def block(x):
        return proj(emb((tokens * 3 + 1) % full.shape[0]) * x).sum()

    x = torch.ones(2, 7, 20, requires_grad=True)
    reset_frozen_table_stats()
    torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False).backward()
    ref_rows = F.embedding((tokens * 3 + 1) % full.shape[0], full.float())
    assert torch.allclose(x.grad, ref_rows * proj.weight.sum(0))
    assert FROZEN_TABLE_STATS["resident_gathers"] == FROZEN_TABLE_STATS["gathers"] == 2
    assert FROZEN_TABLE_STATS["memo_hits"] == 0 and not emb._memo
    assert FROZEN_TABLE_STATS["unique_rows"] == 0
    for ids in _ids_with_edges(full):
        assert torch.equal(store.gather(ids), F.embedding(ids, full))
    store.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [None, torch.float32])
def test_resident_cuda_lookup_never_syncs_the_host(bf16_table, dtype):
    index, names, full = bf16_table
    dev = torch.device("cuda", torch.cuda.current_device())
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="gpu", device=dev)
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(store)
    ids = torch.randint(0, full.shape[0], (4, 33), device=dev)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = store.gather(ids, dtype=dtype)
        a = emb(ids)
        b = emb(ids.clone())  # a memo would compare the clone with its snapshot on the host
    finally:
        torch.cuda.set_sync_debug_mode(0)
    ref = F.embedding(ids.cpu(), full)
    assert torch.equal(got.cpu(), ref if dtype is None else ref.to(dtype))
    assert torch.equal(a.cpu(), ref.float()) and torch.equal(b.cpu(), ref.float())
    store.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mode", ["ram", "disk"])
def test_host_table_cuda_lookup_syncs_once(bf16_table, mode):
    import warnings

    index, names, full = bf16_table
    dev = torch.device("cuda", torch.cuda.current_device())
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode=mode))
    ids = torch.randint(0, full.shape[0], (4, 33), device=dev)
    other = (ids + 1) % full.shape[0]
    torch.cuda.synchronize()

    def syncs(fn):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                out = fn()
            finally:
                torch.cuda.set_sync_debug_mode(0)
        return out, sum("synchroniz" in str(w.message) for w in caught)

    a, n_new = syncs(lambda: emb(ids))
    _, n_same = syncs(lambda: emb(ids))
    _, n_clone = syncs(lambda: emb(ids.clone()))
    b, n_other = syncs(lambda: emb(other))
    assert (n_new, n_same, n_clone, n_other) == (1, 1, 1, 1)
    ref = full.float()
    assert torch.equal(a.cpu(), F.embedding(ids.cpu(), ref)) and torch.equal(b.cpu(), F.embedding(other.cpu(), ref))
    emb.frozen_table_store.close()


def test_memo_sees_a_reused_cpu_ids_buffer_rewritten_without_a_version_bump(bf16_table):
    """A buffer refilled through numpy or .data keeps its key, so the memo must compare values."""
    index, names, full = bf16_table
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk"))
    ref = full.float()
    buf = torch.tensor([[1, 2, 3]])
    first = emb(buf)
    assert torch.equal(first, F.embedding(buf, ref))
    version = buf._version
    buf.numpy()[:] = [[40, 41, 42]]
    assert buf._version == version
    assert torch.equal(emb(buf), F.embedding(buf, ref))
    buf.data.copy_(torch.tensor([[5, 5, 6]]))
    assert buf._version == version
    assert torch.equal(emb(buf), F.embedding(buf, ref))
    reset_frozen_table_stats()
    assert torch.equal(emb(buf), F.embedding(buf, ref))
    assert FROZEN_TABLE_STATS["memo_hits"] == 1
    emb.frozen_table_store.close()


def _one_f_one_b(emb, proj, full, slots):
    fts.set_frozen_table_memo_slots(torch.nn.ModuleDict({"emb": emb}), slots)
    tokens = [torch.randint(0, 50, (2, 7), generator=torch.Generator().manual_seed(s)) for s in (11, 12)]

    def block(x, t):
        ids = (t * 3 + 1) % full.shape[0]  # fresh ids on every (re)compute, as in Qwen4Exp / DeepSeek-V4.1
        return proj(emb(ids) * x).sum()

    xs = [torch.ones(2, 7, 20, requires_grad=True) for _ in tokens]
    fts.frozen_table_next_step()
    reset_frozen_table_stats()
    outs = [torch.utils.checkpoint.checkpoint(block, x, t, use_reentrant=False) for x, t in zip(xs, tokens)]
    for out in outs:
        out.backward()
    for x, t in zip(xs, tokens):
        rows = F.embedding((t * 3 + 1) % full.shape[0], full.float())
        assert torch.allclose(x.grad, rows * proj.weight.sum(0))
    return fts.frozen_table_step_stats(), FROZEN_TABLE_STATS["gathers"]


def test_bounded_memo_serves_every_in_flight_micro_batch(bf16_table):
    index, names, full = bf16_table
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk"))
    proj = torch.nn.Linear(20, 3)
    stats, gathers = _one_f_one_b(emb, proj, full, slots=1)
    assert stats == {"memo_hits": 0, "memo_misses": 4} and gathers == 4
    stats, gathers = _one_f_one_b(emb, proj, full, slots=2)
    assert stats == {"memo_hits": 2, "memo_misses": 2} and gathers == 2
    assert len(emb._memo) == 2
    fts.frozen_table_next_step()
    assert fts.frozen_table_step_stats() == {"memo_hits": 0, "memo_misses": 0}
    assert emb._memo == []
    emb(torch.tensor([1, 2]))
    emb(torch.tensor([3, 4]))
    assert len(emb._memo) == 2
    assert fts.set_frozen_table_memo_slots(torch.nn.ModuleDict({"emb": emb}), 1) == 1 and len(emb._memo) == 1
    emb._memo = None  # model code resetting the memo the old way still means "empty"
    emb(torch.tensor([1, 2]))
    assert len(emb._memo) == 1
    emb.frozen_table_store.close()


def test_bounded_memo_never_hands_one_micro_batch_another_ones_rows(bf16_table, monkeypatch):
    """Flip: with the value check disabled, a same-shape micro-batch gets the wrong rows."""
    index, names, full = bf16_table
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk"))
    proj = torch.nn.Linear(20, 3)
    _one_f_one_b(emb, proj, full, slots=4)
    monkeypatch.setattr(fts.torch, "equal", lambda a, b: True)
    with pytest.raises(AssertionError):
        _one_f_one_b(emb, proj, full, slots=4)
    emb.frozen_table_store.close()


def test_memo_slots_default_from_the_environment(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_MEMO_SLOTS", "5")
    assert UnslothFrozenTableEmbedding(4, 2).memo_slots == 5
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_MEMO_SLOTS", "0")
    assert UnslothFrozenTableEmbedding(4, 2).memo_slots == 1


def _model_with(store):
    emb = UnslothFrozenTableEmbedding(store.num_rows, 20, dtype=torch.float32).bind(store)
    return torch.nn.ModuleDict({"base_model": torch.nn.ModuleDict({"model": torch.nn.ModuleDict({"ngram": emb})})})


def test_provenance_matches_the_same_table_and_catches_another(bf16_table, tmp_path):
    import shutil

    index, names, full = bf16_table
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    saved = fts.frozen_table_provenance(_model_with(store))
    assert saved["format"] == "unsloth_frozen_tables" and list(saved["tables"]) == ["ngram"]  # PEFT prefix dropped
    table = saved["tables"]["ngram"]
    assert table["num_rows"] == full.shape[0] and len(table["tensors"]) == len(names)
    assert all(len(f["header_sha256"]) == 64 and f["size"] > 0 for f in table["files"].values())
    assert json.loads(json.dumps(saved)) == saved
    again = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="ram")
    bare = torch.nn.ModuleDict({"ngram": UnslothFrozenTableEmbedding(again.num_rows, 20).bind(again)})
    assert fts.compare_frozen_table_provenance(saved, fts.frozen_table_provenance(bare)) == []
    other = tmp_path / "other"
    other.mkdir()
    src = os.path.dirname(index)
    for f in os.listdir(src):
        if os.path.isfile(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), other / f)
    loc = resolve_tensor_locations(str(other / os.path.basename(index)), names=[names[1]])[names[1]]
    with open(loc.path, "r+b") as f:
        f.seek(loc.offset + 3)
        byte = f.read(1)
        f.seek(loc.offset + 3)
        f.write(bytes([byte[0] ^ 0xFF]))
    changed = FrozenTableStore.from_checkpoint(str(other / os.path.basename(index)), {"weight": names}, mode="disk")
    problems = fts.compare_frozen_table_provenance(saved, fts.frozen_table_provenance(_model_with(changed)))
    assert problems == [f"ngram: {names[1]} contents differ from the saved base table"], problems
    assert fts.frozen_table_provenance(torch.nn.Linear(2, 2)) is None
    in_memory = UnslothFrozenTableEmbedding(4, 20)
    in_memory.frozen_table_store = object()
    assert fts.frozen_table_provenance(torch.nn.ModuleDict({"t": in_memory})) is None
    assert fts.compare_frozen_table_provenance(saved, None) == ["ngram: no such frozen table bound in this model"]
    for s in (store, again, changed):
        s.close()


def test_provenance_reads_the_hub_repo_and_revision():
    path = os.path.join("/x", "hub", "models--org--Some-Model", "snapshots", "abc123", "model-00001.safetensors")
    assert fts._hub_identity(path) == ("org/Some-Model", "abc123")
    assert fts._hub_identity("/data/local/model.safetensors") == (None, None)


def test_memo_shared_across_threads_never_serves_another_threads_rows(bf16_table):
    """DataParallel replicas sharing a memo may miss, never raise or mix up rows."""
    import threading

    index, names, full = bf16_table
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="ram")
    emb = UnslothFrozenTableEmbedding(store.num_rows, 20, dtype=torch.float32).bind(store)
    emb.memo_slots = 2
    errors = []

    def worker(seed):
        g = torch.Generator().manual_seed(seed)
        try:
            for _ in range(200):
                ids = torch.randint(0, full.shape[0], (3, 7), generator=g)
                for _ in range(2):  # the forward, then its checkpoint recompute
                    if not torch.equal(emb(ids), F.embedding(ids, full).float()):
                        errors.append(seed)
                        return
        except Exception as e:
            errors.append(repr(e))

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not errors, errors
    assert len(emb._memo) <= 2
    store.close()


def test_provenance_of_a_hub_cache_snapshot_names_the_repo_revision_and_files(bf16_table, tmp_path):
    """Provenance must read the hub snapshot path, not the blob it links to."""
    index, names, _ = bf16_table
    src = os.path.dirname(index)
    repo = tmp_path / "hub" / "models--org--Some-Model"
    (repo / "blobs").mkdir(parents=True)
    snap = repo / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    files = sorted(f for f in os.listdir(src) if os.path.isfile(os.path.join(src, f)))
    for i, f in enumerate(files):
        blob = repo / "blobs" / f"{i:064x}"
        with open(os.path.join(src, f), "rb") as r, open(blob, "wb") as w:
            w.write(r.read())
        os.symlink(os.path.relpath(blob, snap), snap / f)
    store = FrozenTableStore.from_checkpoint(str(snap / os.path.basename(index)), {"weight": names}, mode="disk")
    table = store.provenance()
    assert (table["repo_id"], table["revision"]) == ("org/Some-Model", "abc123")
    assert set(table["files"]) <= set(files) and all(t["file"] in files for t in table["tensors"])
    assert torch.equal(store.gather(torch.tensor([0, 1])), FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk").gather(torch.tensor([0, 1])))
    store.close()


@needs_fp8
def test_provenance_records_and_compares_the_fp8_decoder_scale(tmp_path):
    q, scale = _fp8_table()
    index, names = _write_sharded(tmp_path, list(torch.chunk(q, 4)))

    def model(s):
        decode = fts.make_fp8_tensor_scaled_decode("F8_E4M3", s)
        store = FrozenTableStore.from_checkpoint(index, {"weight": names}, decode=decode, mode="disk")
        return torch.nn.ModuleDict({"ngram": UnslothFrozenTableEmbedding(store.num_rows, 16).bind(store)})

    saved = fts.frozen_table_provenance(model(scale))
    assert fts.compare_frozen_table_provenance(saved, fts.frozen_table_provenance(model(scale))) == []
    problems = fts.compare_frozen_table_provenance(saved, fts.frozen_table_provenance(model(scale * 2)))
    assert problems == ["ngram: decoder scale differs from the saved base table"], problems


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("mode", ["ram", "disk"])
def test_cuda_memo_never_serves_rows_for_values_written_through_data(bf16_table, mode):
    """A ``.data`` write keeps address, shape and version: a key-only hit would serve stale rows."""
    index, names, full = bf16_table
    dev = torch.device("cuda", torch.cuda.current_device())
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode=mode))
    fts.set_frozen_table_memo_slots(torch.nn.ModuleDict({"e": emb}), 2)
    a = torch.tensor([[1, 2, 3]], device=dev)
    b = torch.tensor([[4, 5, 6]], device=dev)
    emb(a)
    emb(b)
    a.data.copy_(torch.tensor([[40, 41, 42]], device=dev))
    assert torch.equal(emb(a).cpu(), F.embedding(a.cpu(), full.float()))
    emb.frozen_table_store.close()


def test_provenance_describes_the_mapping_already_bound(bf16_table, tmp_path):
    import shutil

    index, names, full = bf16_table
    copy_dir = tmp_path / "copy"
    copy_dir.mkdir()
    src = os.path.dirname(index)
    for f in os.listdir(src):
        if os.path.isfile(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), copy_dir / f)
    copy_index = str(copy_dir / os.path.basename(index))
    store = FrozenTableStore.from_checkpoint(copy_index, {"weight": names}, mode="disk")
    reference = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk").provenance()
    other = [torch.randn(n, 20).to(torch.bfloat16) for n in (37, 64, 1, 50)]
    (tmp_path / "new").mkdir()
    _write_sharded(tmp_path / "new", other)
    for f in os.listdir(tmp_path / "new"):
        if f.endswith(".safetensors"):
            tmp = copy_dir / (f + ".tmp")
            shutil.copy(tmp_path / "new" / f, tmp)
            os.replace(tmp, copy_dir / f)
    got = store.provenance()
    assert [t["sample_sha256"] for t in got["tensors"]] == [t["sample_sha256"] for t in reference["tensors"]]
    assert {k: v["header_sha256"] for k, v in got["files"].items()} == {
        k: v["header_sha256"] for k, v in reference["files"].items()
    }
    store.close()


def test_provenance_header_digest_refuses_an_implausible_or_short_header(tmp_path):
    import struct

    huge = tmp_path / "huge.safetensors"
    huge.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
    short = tmp_path / "short.safetensors"
    short.write_bytes(struct.pack("<Q", 64) + b"{}")
    for path, match in ((huge, "implausible"), (short, "short read")):
        mapped = fts._MappedFile(str(path))
        try:
            with pytest.raises(ValueError, match=match):
                fts._header_sha256(mapped)
        finally:
            mapped.close()


def test_gather_refuses_host_ids_that_are_not_a_cpu_integer_copy_of_ids(bf16_table):
    index, names, full = bf16_table
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    ids = torch.tensor([[1, 2], [3, 4]])
    assert torch.equal(store.gather(ids, host_ids=ids.clone()), F.embedding(ids, full))
    for bad in (torch.tensor([1, 2, 3, 4]), torch.tensor([[1, 2, 3, 4]]), ids.float(), ids.to("meta")):
        with pytest.raises((TypeError, ValueError), match="host_ids"):
            store.gather(ids, host_ids=bad)
    store.close()


def test_memo_serves_steady_state_one_f_one_b_without_evicting_a_waiting_micro_batch(bf16_table):
    """F1 F2 B1 F3 B2 F4 B3 B4 with two slots: FIFO serves every recompute, MRU would not."""
    index, names, full = bf16_table
    emb = UnslothFrozenTableEmbedding(full.shape[0], 20, dtype=torch.float32)
    emb.bind(FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk"))
    proj = torch.nn.Linear(20, 3)
    fts.set_frozen_table_memo_slots(torch.nn.ModuleDict({"emb": emb}), 2)
    tokens = {i: torch.randint(0, 50, (2, 7), generator=torch.Generator().manual_seed(20 + i)) for i in range(1, 5)}
    xs = {i: torch.ones(2, 7, 20, requires_grad=True) for i in tokens}

    def block(x, t):
        return proj(emb((t * 3 + 1) % full.shape[0]) * x).sum()

    fts.frozen_table_next_step()
    reset_frozen_table_stats()
    outs = {}
    for op in "F1 F2 B1 F3 B2 F4 B3 B4".split():
        i = int(op[1])
        if op[0] == "F":
            outs[i] = torch.utils.checkpoint.checkpoint(block, xs[i], tokens[i], use_reentrant=False)
        else:
            outs.pop(i).backward()
    for i, t in tokens.items():
        assert torch.allclose(xs[i].grad, F.embedding((t * 3 + 1) % full.shape[0], full.float()) * proj.weight.sum(0))
    assert fts.frozen_table_step_stats() == {"memo_hits": 4, "memo_misses": 4}
    assert FROZEN_TABLE_STATS["gathers"] == 4
    emb.frozen_table_store.close()


def test_provenance_keys_ignore_compile_ddp_fsdp_and_peft_wrappers():
    table = {"num_rows": 3, "tensors": [{"name": "t", "plane": "weight", "dtype": "BF16", "shape": [3, 2],
                                         "sample_sha256": "x"}]}
    wrapped = "module._orig_mod.base_model.model.model.layers.0._fsdp_wrapped_module.ngram"
    assert fts._table_key(wrapped) == "model.layers.0.ngram"
    for saved_key, live_key in ((wrapped, "model.layers.0.ngram"), ("model.layers.0.ngram", wrapped)):
        saved = {"tables": {saved_key: table}}
        assert fts.compare_frozen_table_provenance(saved, {"tables": {live_key: table}}) == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_resident_out_of_range_ids_raise_index_error_with_the_debug_check(bf16_table):
    """Runs in a child process: the CUDA assert kills the context."""
    import subprocess
    import sys

    index, names, _ = bf16_table
    script = (
        "import sys, torch\n"
        "from unsloth_zoo.frozen_table_store import FrozenTableStore\n"
        "dev = torch.device('cuda', 0)\n"
        f"store = FrozenTableStore.from_checkpoint({index!r}, {{'weight': {names!r}}}, mode='gpu', device=dev)\n"
        "try:\n"
        "    store.gather(torch.tensor([0, store.num_rows], device=dev)); torch.cuda.synchronize()\n"
        "except IndexError as e:\n"
        "    print('INDEXERROR', e)\n"
        "print('OK', store.gather(torch.tensor([1], device=dev)).shape)\n"
    )
    # Skip unsloth_zoo's GPU init in the child: the store needs only torch.
    env = dict(os.environ, UNSLOTH_FROZEN_TABLE_CHECK_IDS="1", UNSLOTH_ZOO_DISABLE_GPU_INIT="1")
    out = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "INDEXERROR" in out.stdout and "OK" in out.stdout, (out.stdout, out.stderr[-800:])


def test_provenance_compare_keeps_the_row_order_of_shards():
    """Reordered shards hold other rows at the same ids."""
    def t(name):
        return {"name": name, "plane": "weight", "dtype": "BF16", "shape": [3, 2], "sample_sha256": name}

    saved = {"tables": {"ngram": {"num_rows": 6, "tensors": [t("shard_0"), t("shard_1")]}}}
    live = {"tables": {"ngram": {"num_rows": 6, "tensors": [t("shard_1"), t("shard_0")]}}}
    assert fts.compare_frozen_table_provenance(saved, live) == ["ngram: weight shards are in another row order"]


def test_resident_on_accepts_strings_and_the_current_accelerator(bf16_table):
    index, names, _ = bf16_table
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="gpu", device=torch.device("cpu"))
    assert store.resident_on("cpu") and store.resident_on(torch.device("cpu"))
    store.close()
    if torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
        store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="gpu", device=dev)
        assert store.resident_on("cuda") and store.resident_on(torch.device("cuda")) and store.resident_on(str(dev))
        assert not store.resident_on("cpu")
        store.close()


def test_memo_keeps_one_entry_unless_asked_for_more(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FROZEN_TABLE_MEMO_SLOTS", raising=False)
    assert UnslothFrozenTableEmbedding(4, 2).memo_slots == 1


def test_host_backed_gather_never_casts_ids_on_their_device(bf16_table):
    from torch.utils._python_dispatch import TorchDispatchMode

    index, names, full = bf16_table
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    casts = []

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            src = args[0] if args else None
            if (
                isinstance(src, torch.Tensor) and src.device.type == "meta" and src.dtype == torch.int32
                and kwargs.get("dtype", args[1] if len(args) > 1 and isinstance(args[1], torch.dtype) else None)
                == torch.int64
            ):
                casts.append(func)
            return func(*args, **kwargs)

    ids = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    with Record():
        out = store.gather(ids.to("meta"), host_ids=ids)
    assert out.shape == (2, 2, 20) and casts == [], casts
    store.close()


def test_provenance_reads_the_hub_repo_and_revision_from_a_windows_path():
    path = r"C:\Users\me\.cache\huggingface\hub\models--org--Some-Model\snapshots\abc123\model-00001.safetensors"
    assert fts._hub_identity(path) == ("org/Some-Model", "abc123")


@pytest.mark.parametrize("kind", [classmethod, staticmethod], ids=["classmethod", "staticmethod"])
def test_load_hook_keeps_the_markers_of_patches_below_it(monkeypatch, kind):
    from transformers.modeling_utils import PreTrainedModel

    def _load_pretrained_model(*args, **kwargs):
        return "loaded"

    _load_pretrained_model._some_patch_marker = True
    monkeypatch.setattr(PreTrainedModel, "_load_pretrained_model", kind(_load_pretrained_model))
    monkeypatch.setattr(fts, "_LOAD_HOOK_INSTALLED", [False])
    monkeypatch.setattr(fts, "_install_save_guard", lambda cls: None)
    assert fts.install_frozen_table_load_hook()
    hooked = PreTrainedModel.__dict__["_load_pretrained_model"].__func__
    assert hooked._unsloth_frozen_table_hook and hooked.__wrapped__ is _load_pretrained_model
    assert getattr(hooked, "_some_patch_marker", False)


def test_lookup_op_registers_where_schema_inference_needs_real_types(monkeypatch):
    # torch 2.4 infer_schema rejects string annotations; the op must still register there.
    import unsloth_zoo.frozen_table_store as fts

    seen = []

    def strict_custom_op(name, mutates_args = (), **kwargs):
        def wrap(fn):
            if any(isinstance(v, str) for v in fn.__annotations__.values()):
                raise ValueError(f"Parameter has unsupported type annotation: {fn.__annotations__}")
            seen.append(fn.__annotations__)

            class _Op:
                def register_fake(self, fake):
                    return fake

            return _Op()

        return wrap

    monkeypatch.setattr(torch.library, "custom_op", strict_custom_op)
    assert fts._make_lookup_op() is not None
    assert seen and seen[0]["ids"] is torch.Tensor


def test_threaded_mmap_reads_match_one_thread_and_share_one_pool(tmp_path, monkeypatch):
    g = torch.Generator().manual_seed(0)
    full = torch.randn(5000, 40, generator=g).to(torch.bfloat16)
    index, names = _write_sharded(tmp_path, list(torch.split(full, [1700, 1300, 2000])))
    ids = torch.randint(0, 5000, (3, 997), generator=g)
    got = {}
    for threads in ("1", "16"):
        monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_READ_THREADS", threads)
        stores = [FrozenTableStore.from_checkpoint(index, {"weight": names}, mode=mode) for mode in ("disk", "ram")]
        assert all(s.read_threads == int(threads) for s in stores)
        calls = []
        real = fts._read_pool
        monkeypatch.setattr(fts, "_read_pool", lambda n: calls.append(n) or real(n))
        got[threads] = [s.gather(ids) for s in stores]
        assert calls == ([] if threads == "1" else [16, 16])
        pools = {id(real(16)) for _ in range(3)}
        assert len(pools) == 1
        monkeypatch.setattr(fts, "_read_pool", real)
        for s in stores:
            s.close()
    for a, b in zip(got["1"], got["16"]):
        assert torch.equal(a, full[ids]) and torch.equal(b, full[ids])


@pytest.mark.skipif(sys.platform != "linux", reason="fork with torch is Linux only")
def test_threaded_mmap_reads_work_in_forked_child(tmp_path, monkeypatch):
    full = torch.randn(5000, 40).to(torch.bfloat16)
    index, names = _write_sharded(tmp_path, [full])
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_READ_THREADS", "8")
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    ids = torch.randint(0, 5000, (4, 900))
    assert torch.equal(store.gather(ids), full[ids])
    pid = os.fork()
    if pid == 0:
        import faulthandler
        faulthandler.dump_traceback_later(20, exit=True)
        torch.set_num_threads(1)
        os._exit(0 if torch.equal(store.gather(ids), full[ids]) else 1)
    assert os.waitpid(pid, 0)[1] == 0
    store.close()


@pytest.mark.parametrize("mode", ["disk", "ram"])
def test_threaded_mmap_reads_under_inference_mode(tmp_path, monkeypatch, mode):
    full = torch.randn(5000, 40).to(torch.bfloat16)
    index, names = _write_sharded(tmp_path, [full])
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_READ_THREADS", "8")
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode=mode)
    ids = torch.randint(0, 5000, (4, 900))
    with torch.inference_mode():
        assert torch.equal(store.gather(ids), full[ids])
    assert torch.equal(store.gather(ids), full[ids])
    store.close()


@pytest.mark.skipif(sys.platform != "linux", reason="fork with torch is Linux only")
def test_forked_child_gets_a_free_read_pool_lock(monkeypatch):
    fts._READ_POOL_LOCK.acquire()
    try:
        pid = os.fork()
        if pid == 0:
            ok = fts._READ_POOL_LOCK.acquire(timeout=5) and fts._READ_POOL[0] is None
            os._exit(0 if ok else 1)
    finally:
        fts._READ_POOL_LOCK.release()
    assert os.waitpid(pid, 0)[1] == 0


def _disk_store(tmp_path, monkeypatch, threads):
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_READ_THREADS", str(threads))
    monkeypatch.setattr(fts, "_READ_CHUNK_BYTES", 1)
    full = torch.randn(4096, 40).to(torch.bfloat16)
    index, names = _write_sharded(tmp_path, list(torch.split(full, [2048, 2048])))
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk", reader="mmap")
    return store, store.planes["weight"], full


def test_mmap_read_worker_start_failure_reads_inline_and_leaves_no_late_writer(tmp_path, monkeypatch):
    # CPython queues a work item before starting its thread, so submit() can raise after it can run.
    store, plane, full = _disk_store(tmp_path, monkeypatch, 4)
    queued = []

    class FailingPool:
        def submit(self, fn, *args):
            queued.append((fn, args))
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(fts, "_read_pool", lambda n: FailingPool())
    ids = torch.arange(0, 4096, 3)
    out = torch.empty((ids.numel(), plane.row_bytes), dtype=torch.uint8)
    store._read_mmap(plane, ids, out)
    assert torch.equal(out.view(torch.bfloat16), full[ids])
    assert len(queued) == 1
    out.fill_(7)
    for fn, args in queued:
        fn(*args)
    assert bool((out == 7).all())
    store.close()


def test_mmap_serial_read_copies_one_tile_at_a_time(tmp_path, monkeypatch):
    store, plane, full = _disk_store(tmp_path, monkeypatch, 1)
    real_take, sizes = fts.np.take, []

    def take(source, ids, *args, **kwargs):
        sizes.append(len(ids))
        return real_take(source, ids, *args, **kwargs)

    monkeypatch.setattr(fts.np, "take", take)
    ids = torch.arange(0, 4096, 3)
    out = torch.empty((ids.numel(), plane.row_bytes), dtype=torch.uint8)
    store._read_mmap(plane, ids, out)
    assert torch.equal(out.view(torch.bfloat16), full[ids])
    assert sizes and max(sizes) <= 64 and sum(sizes) == ids.numel()
    store.close()


def test_mmap_read_concurrency_never_exceeds_the_stores_thread_count(tmp_path, monkeypatch):
    import time

    fts._read_pool(8)
    store, plane, full = _disk_store(tmp_path, monkeypatch, 2)
    lock, live, peak = threading.Lock(), [0], [0]
    real_take = fts.np.take

    def take(*args, **kwargs):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.002)
        try:
            return real_take(*args, **kwargs)
        finally:
            with lock:
                live[0] -= 1

    monkeypatch.setattr(fts.np, "take", take)
    ids = torch.arange(4096)
    out = torch.empty((ids.numel(), plane.row_bytes), dtype=torch.uint8)
    store._read_mmap(plane, ids, out)
    assert torch.equal(out.view(torch.bfloat16), full[ids])
    assert 1 <= peak[0] <= 2
    store.close()


def test_mmap_read_error_joins_every_reader_before_raising(tmp_path, monkeypatch):
    store, plane, full = _disk_store(tmp_path, monkeypatch, 4)
    real_take = fts.np.take
    calls = [0]

    def take(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 3:
            raise OSError("injected read failure")
        return real_take(*args, **kwargs)

    monkeypatch.setattr(fts.np, "take", take)
    ids = torch.arange(4096)
    out = torch.empty((ids.numel(), plane.row_bytes), dtype=torch.uint8)
    with pytest.raises(OSError, match="injected"):
        store._read_mmap(plane, ids, out)
    monkeypatch.setattr(fts.np, "take", real_take)
    store.close()


def test_mmap_read_interrupted_submit_waits_out_the_running_reader(tmp_path, monkeypatch):
    # An interrupted submit() must wait out the running reader, and the queued one must write nothing.
    from concurrent.futures import ThreadPoolExecutor

    store, plane, full = _disk_store(tmp_path, monkeypatch, 4)
    executor = ThreadPoolExecutor(max_workers = 4)
    held, release = threading.Event(), threading.Event()
    real_take = fts.np.take

    def take(array, ids, **kwargs):
        if threading.current_thread() is not threading.main_thread() and not held.is_set():
            held.set()
            assert release.wait(10)
        return real_take(array, ids, **kwargs)

    class InterruptingPool:
        calls = 0

        def submit(self, fn, *args):
            InterruptingPool.calls += 1
            future = executor.submit(fn, *args)
            if InterruptingPool.calls == 2:
                assert held.wait(10)
                threading.Timer(0.2, release.set).start()
                raise KeyboardInterrupt
            return future

    monkeypatch.setattr(fts.np, "take", take)
    monkeypatch.setattr(fts, "_read_pool", lambda n: InterruptingPool())
    ids = torch.arange(4096)
    out = torch.empty((ids.numel(), plane.row_bytes), dtype = torch.uint8)
    with pytest.raises(KeyboardInterrupt):
        store._read_mmap(plane, ids, out)
    assert release.is_set()
    out.fill_(7)
    executor.shutdown(wait = True)  # the queued reader runs now
    assert bool((out == 7).all())
    store.close()


def test_mmap_reads_inline_after_a_worker_failed_to_start(tmp_path, monkeypatch):
    store, plane, full = _disk_store(tmp_path, monkeypatch, 4)
    submits = []

    class FailingPool:
        def submit(self, fn, *args):
            submits.append(fn)
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(fts, "_read_pool", lambda n: FailingPool())
    ids = torch.arange(0, 4096, 3)
    out = torch.empty((ids.numel(), plane.row_bytes), dtype = torch.uint8)
    for _ in range(3):
        store._read_mmap(plane, ids, out)
        assert torch.equal(out.view(torch.bfloat16), full[ids])
    assert len(submits) == 1
    store.close()


def test_mmap_reads_into_inference_mode_staging_after_a_failed_worker_start(tmp_path, monkeypatch):
    # Pinned staging made under inference_mode is reused under no_grad; inline reads must still write it.
    store, plane, full = _disk_store(tmp_path, monkeypatch, 4)

    class FailingPool:
        def submit(self, fn, *args):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(fts, "_read_pool", lambda n: FailingPool())
    ids = torch.arange(0, 4096, 3)
    with torch.inference_mode():
        out = torch.empty((ids.numel(), plane.row_bytes), dtype = torch.uint8)
        store._read_mmap(plane, ids, out)
    with torch.no_grad():
        store._read_mmap(plane, ids, out)
    assert torch.equal(out.view(torch.bfloat16), full[ids])
    store.close()


def test_mmap_read_concurrency_holds_across_concurrent_callers(tmp_path, monkeypatch):
    import time

    fts._read_pool(8)
    store, plane, full = _disk_store(tmp_path, monkeypatch, 2)
    lock, live, peak = threading.Lock(), [0], [0]
    real_take = fts.np.take

    def take(*args, **kwargs):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.002)
        try:
            return real_take(*args, **kwargs)
        finally:
            with lock:
                live[0] -= 1

    monkeypatch.setattr(fts.np, "take", take)
    ids = torch.arange(4096)
    outs = [torch.empty((ids.numel(), plane.row_bytes), dtype = torch.uint8) for _ in range(2)]
    callers = [threading.Thread(target = store._read_mmap, args = (plane, ids, o)) for o in outs]
    for t in callers:
        t.start()
    for t in callers:
        t.join()
    for o in outs:
        assert torch.equal(o.view(torch.bfloat16), full[ids])
    assert 1 <= peak[0] <= 2, peak[0]
    store.close()


def test_threaded_pread_lookup_returns_the_rows(tmp_path):
    # Guards an import the threaded pread path needs to wait on its futures.
    full = torch.randn(4096, 40).to(torch.bfloat16)
    index, names = _write_sharded(tmp_path, list(torch.split(full, [2048, 2048])))
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk", reader="pread", pread_threads=2)
    plane = store.planes["weight"]
    ids = torch.arange(0, 4096, 2)
    out = torch.empty((ids.numel(), plane.row_bytes), dtype=torch.uint8)
    store._read_pread(plane, ids, out)
    assert torch.equal(out.view(torch.bfloat16), full[ids])
    store.close()


@pytest.mark.skipif(sys.platform != "linux", reason="fork with torch is Linux only")
def test_forked_child_does_not_inherit_held_read_slots(tmp_path, monkeypatch):
    full = torch.randn(5000, 40).to(torch.bfloat16)
    index, names = _write_sharded(tmp_path, [full])
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_READ_THREADS", "8")
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    ids = torch.randint(0, 5000, (4, 900))
    assert torch.equal(store.gather(ids), full[ids])
    slots = store._read_slots
    slots = slots[1] if isinstance(slots, tuple) else slots
    for _ in range(store.read_threads):  # parent readers mid-read at fork time
        slots.acquire()
    try:
        pid = os.fork()
        if pid == 0:
            import faulthandler
            faulthandler.dump_traceback_later(10, exit=True)
            torch.set_num_threads(1)
            os._exit(0 if torch.equal(store.gather(ids), full[ids]) else 1)
        assert os.waitpid(pid, 0)[1] == 0
    finally:
        for _ in range(store.read_threads):
            slots.release()
    store.close()


def test_a_table_larger_than_the_ram_is_decoded_into_a_file(tmp_path, monkeypatch):
    monkeypatch.setattr(fts, "_available_host_bytes", lambda: 10_000)
    monkeypatch.setattr(fts, "_SMALL_TABLE_BYTES", 0)
    assert fts._decoded_table_folder(1 << 20) is None
    folder = tmp_path / "saved"
    with fts.decoded_tables_beside(folder):
        assert fts._decoded_table_folder(4_000) is None
        table = fts.decoded_table_buffer((1000, 64), torch.bfloat16)
        assert folder.is_dir()
        if os.name != "nt":  # already deleted; Windows deletes it with the last tensor on it
            assert not any(folder.iterdir())
        table.copy_(torch.arange(1000)[:, None].expand(1000, 64))
        assert torch.equal(table[:, 7], torch.arange(1000).to(torch.bfloat16))
        monkeypatch.setattr(fts.shutil, "disk_usage", lambda _: type("U", (), {"free": 200_000}))
        with pytest.raises(RuntimeError, match = "free disk space"):
            fts.decoded_table_buffer((1000, 64), torch.bfloat16)
    assert fts._SAVE_FOLDER.get() is None
    del table
    gc.collect()
    assert not any(folder.iterdir())


def test_a_full_save_with_little_ram_leaves_only_the_checkpoint(tmp_path, monkeypatch):
    from safetensors.torch import load_file, save_file

    monkeypatch.setattr(fts, "_available_host_bytes", lambda: 10_000)
    monkeypatch.setattr(fts, "_SMALL_TABLE_BYTES", 0)
    want = torch.randn(3000, 64, generator = torch.Generator().manual_seed(0)).to(torch.bfloat16)
    folder = tmp_path / "saved"
    files, temporary = [], fts.tempfile.TemporaryFile
    monkeypatch.setattr(fts.tempfile, "TemporaryFile", lambda **kw: files.append(kw["dir"]) or temporary(**kw))
    with fts.decoded_tables_beside(folder):
        table = fts.decoded_table_buffer(want.shape, want.dtype)
        table.copy_(want)
        save_file({"weight": table}, str(folder / "model.safetensors"))
    assert files == [str(folder)]
    del table
    gc.collect()
    assert [p.name for p in folder.iterdir()] == ["model.safetensors"]
    assert torch.equal(load_file(str(folder / "model.safetensors"))["weight"], want)
