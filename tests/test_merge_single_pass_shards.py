# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A plain merged_16bit export writes each shard once from its source, byte-identical to copy-then-overwrite."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import os
import shutil
from types import SimpleNamespace

import pytest
import torch

import _merge_e2e_helpers as H

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _build(tmp_path, shard_size = "5GB", tied = False, with_bias = False, lora_bias = False, base_bias = False):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    if not H.family_available("llama"):
        pytest.skip(reason = "installed transformers has no LlamaForCausalLM")
    base = str(tmp_path / "base")
    config = H.make_spec("llama").config
    config.tie_word_embeddings = tied
    if with_bias or lora_bias or base_bias: config.attention_bias = config.mlp_bias = True
    torch.manual_seed(H.SEED)
    AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(
        base, safe_serialization = True, max_shard_size = shard_size)
    model = AutoModelForCausalLM.from_pretrained(base, dtype = torch.float32)
    model.config._name_or_path = base
    peft_model = get_peft_model(model, LoraConfig(
        r = 4, lora_alpha = 8, lora_dropout = 0.0, bias = "all" if with_bias else "none", target_modules = TARGETS,
        **({"lora_bias": True} if lora_bias else {})))
    H.seed_lora(peft_model)
    return base, peft_model


def _digests(directory):
    out = {}
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            with open(path, "rb") as f:
                out[name] = hashlib.sha256(f.read()).hexdigest()
    return out


def _count_shard_copies(monkeypatch):
    from unsloth_zoo import saving_utils as S

    copies = []
    real_copy = S._copy_file_from_source
    def _copy(src, target_dir, filename):
        if str(filename).endswith(".safetensors"):
            copies.append(filename)
        return real_copy(src, target_dir, filename)
    monkeypatch.setattr(S, "_copy_file_from_source", _copy)
    return copies


def _fake_cached_hub(monkeypatch, tmp_path, base):
    # A hub-cache snapshot (links into blobs/); only the Hub calls are faked.
    from huggingface_hub.errors import LocalEntryNotFoundError
    from unsloth_zoo import saving_utils as S

    repo = tmp_path / "hub" / "models--fake--repo"
    snapshot = repo / "snapshots" / ("0" * 40)
    (repo / "blobs").mkdir(parents = True)
    snapshot.mkdir(parents = True)
    names = sorted(os.listdir(base))
    for name in names:
        data = open(os.path.join(base, name), "rb").read()
        blob = repo / "blobs" / hashlib.sha256(data).hexdigest()
        blob.write_bytes(data)
        os.chmod(blob, 0o444)
        (snapshot / name).symlink_to(os.path.join("..", "..", "blobs", blob.name))
    shards = [n for n in names if n.endswith(".safetensors")]

    class _FS:
        def __init__(self, *a, **k):
            pass
        def ls(self, name, detail = True, **k):
            return [{"name": f"{name}/{f}", "size": os.path.getsize(snapshot / f)} for f in shards]

    def _hf_hub(repo_id, filename, local_dir = None, local_files_only = False, **k):
        path = snapshot / filename
        if local_files_only and local_dir is None and path.exists():
            return str(path)
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(S, "determine_base_model_source", lambda *a, **k: ("fake/repo", False, "hub", False, None))
    monkeypatch.setattr(S, "HfFileSystem", _FS)
    monkeypatch.setattr(S, "hf_hub_download", _hf_hub)
    monkeypatch.setattr(S, "snapshot_download", lambda repo_id, local_dir = None, **k: local_dir)
    monkeypatch.setattr(S, "_get_hf_cache_dir", lambda: tmp_path / "hub")
    return "fake/repo"


@pytest.mark.parametrize("source", ["local", "cache"])
@pytest.mark.parametrize("shard_size", ["5GB", "20KB"])
@pytest.mark.parametrize("tied", [False, True])
def test_shards_are_written_once_and_match_the_copy_path(tmp_path, monkeypatch, source, shard_size, tied):
    base, peft_model = _build(tmp_path, shard_size, tied)
    model_name = base if source == "local" else _fake_cached_hub(monkeypatch, tmp_path, base)
    n_shards = len([f for f in os.listdir(base) if f.endswith(".safetensors")])

    monkeypatch.setenv("UNSLOTH_MERGE_SINGLE_PASS", "0")
    copied_path = str(tmp_path / "copied")
    copies = _count_shard_copies(monkeypatch)
    H.run_merge(peft_model, model_name, copied_path, save_dtype = None)
    assert len(copies) == n_shards

    monkeypatch.setenv("UNSLOTH_MERGE_SINGLE_PASS", "1")
    single = str(tmp_path / "single")
    copies.clear()
    H.run_merge(peft_model, model_name, single, save_dtype = None)
    # No full copy of a base shard lands in the export before the merge rewrites it.
    assert copies == []
    assert _digests(single) == _digests(copied_path)
    base_tensors, merged = H.read_safetensors_dir(base), H.read_safetensors_dir(single)
    assert any(not torch.equal(merged[k], base_tensors[k]) for k in merged if "q_proj" in k)
    assert not [f for f in os.listdir(single) if f.startswith(".unsloth-")]
    if source == "cache":
        for blob in (tmp_path / "hub" / "models--fake--repo" / "blobs").iterdir():
            assert os.stat(blob).st_mode & 0o222 == 0


def test_reexport_over_a_previous_export_is_identical(tmp_path, monkeypatch):
    base, peft_model = _build(tmp_path, "20KB")
    fresh, out = str(tmp_path / "fresh"), str(tmp_path / "out")
    H.run_merge(peft_model, base, fresh, save_dtype = None)
    H.run_merge(peft_model, base, out, save_dtype = None)
    copies = _count_shard_copies(monkeypatch)
    H.run_merge(peft_model, base, out, save_dtype = None)
    assert copies == []
    assert _digests(out) == _digests(fresh)


def test_failed_merge_keeps_the_previous_export_shard(tmp_path, monkeypatch):
    from unsloth_zoo import saving_utils as S

    base, peft_model = _build(tmp_path, "20KB")
    out = str(tmp_path / "out")
    H.run_merge(peft_model, base, out, save_dtype = None)
    before = _digests(out)

    calls = []
    real = S._write_tensor_direct_torch
    def _write_then_fail(*a, **k):
        calls.append(1)
        if len(calls) > 3:
            raise KeyboardInterrupt
        return real(*a, **k)
    monkeypatch.setattr(S, "_write_tensor_direct_torch", _write_then_fail)
    with pytest.raises(KeyboardInterrupt):
        H.run_merge(peft_model, base, out, save_dtype = None)
    # The shard being written is staged: the previous export stays whole, nothing is left behind.
    assert _digests(out) == before
    assert not [f for f in os.listdir(out) if f.startswith(".unsloth-")]


def _shard_bytes(tmp_path, tensors):
    from safetensors.torch import save_file

    path = str(tmp_path / "src.safetensors")
    save_file(tensors, path, metadata = {"format": "pt"})
    return path


@pytest.mark.parametrize("early", [1, 1 << 40])
@pytest.mark.parametrize("kernel_copy", [
    pytest.param(True, marks = pytest.mark.skipif(not hasattr(os, "copy_file_range"), reason = "os.copy_file_range is Linux only")),
    False,
])
def test_writer_matches_copy_then_overwrite_in_any_write_order(tmp_path, monkeypatch, kernel_copy, early):
    import json
    import mmap
    from unsloth_zoo import saving_utils as S
    from unsloth_zoo.saving_utils import _SinglePassShardWriter

    monkeypatch.setattr(_SinglePassShardWriter, "_EARLY", early)
    monkeypatch.setattr(S, "_on_an_ssd", lambda fd: True)

    torch.manual_seed(0)
    tensors = {f"t{i}": torch.randn(3 + i, 5, dtype = torch.bfloat16) for i in range(6)}
    tensors["norm"] = torch.ones(7, dtype = torch.float32)
    src = _shard_bytes(tmp_path, tensors)
    with open(src, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    replace = {"t4": -tensors["t4"], "t1": tensors["t1"] * 2, "t5": tensors["t5"] + 1}

    expected = str(tmp_path / "expected.safetensors")
    shutil.copyfile(src, expected)
    with open(expected, "r+b") as f:
        mm = mmap.mmap(f.fileno(), 0)
        for key, value in replace.items():
            a, b = header[key]["data_offsets"]
            mm[8 + n + a: 8 + n + b] = value.reshape(-1).view(torch.uint8).numpy().tobytes()
        mm.flush(); mm.close()

    out = str(tmp_path / "out.safetensors")
    writer = _SinglePassShardWriter(src, out)
    writer._kernel_copy = kernel_copy
    for key, value in replace.items():  # t4 before t1: one write lands behind the cursor
        a, b = header[key]["data_offsets"]
        writer[8 + n + a: 8 + n + b] = memoryview(value.reshape(-1).view(torch.uint8).numpy())
    with pytest.raises(IndexError):
        writer[8 + n: 8 + n + 1] = memoryview(b"\x00\x00")
    assert (writer._syncing is not None) == (early == 1 and hasattr(os, "fdatasync"))
    writer.commit()
    writer.close()
    assert open(out, "rb").read() == open(expected, "rb").read()
    assert os.stat(out).st_mode & 0o200
    assert sorted(os.listdir(tmp_path)) == ["expected.safetensors", "out.safetensors", "src.safetensors"]


LINUX = pytest.mark.skipif(not hasattr(os, "fdatasync"), reason = "early writes to disk are Linux only")


@LINUX
@pytest.mark.parametrize("ends", ["commit", "next write"])
def test_a_failed_early_write_to_disk_is_never_published(tmp_path, monkeypatch, ends):
    """The kernel tells a failed write to one sync only, so the later sync in `commit` would pass."""
    from unsloth_zoo import saving_utils as S
    from unsloth_zoo.saving_utils import _SinglePassShardWriter

    src = _shard_bytes(tmp_path, {"a": torch.zeros(4), "b": torch.ones(4)})
    out, size = tmp_path / "out.safetensors", os.path.getsize(src)
    out.write_bytes(b"previous")
    real, told = os.fdatasync, []

    def full_disk(fd):
        if told: return real(fd)
        told.append(fd)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fdatasync", full_disk)
    monkeypatch.setattr(S, "_on_an_ssd", lambda fd: True)
    monkeypatch.setattr(_SinglePassShardWriter, "_EARLY", 1)
    writer = _SinglePassShardWriter(src, str(out))
    writer[size - 32: size - 16] = b"1" * 16
    writer._disk.submit(int).result()
    if ends == "next write":
        with pytest.raises(OSError, match = "No space"):
            writer[size - 16: size] = b"2" * 16
    with pytest.raises(OSError, match = "No space"):
        writer.commit()
    writer.close()
    assert told and out.read_bytes() == b"previous"
    assert sorted(os.listdir(tmp_path)) == ["out.safetensors", "src.safetensors"]


@LINUX
def test_close_waits_for_the_sync_that_still_runs(tmp_path, monkeypatch):
    import threading
    from unsloth_zoo import saving_utils as S
    from unsloth_zoo.saving_utils import _SinglePassShardWriter

    monkeypatch.setattr(S, "_on_an_ssd", lambda fd: True)

    src = _shard_bytes(tmp_path, {"a": torch.zeros(4)})
    size, go, state = os.path.getsize(src), threading.Event(), []
    monkeypatch.setattr(os, "fdatasync", lambda fd: (go.wait(10), state.append(writer._out.closed)))
    monkeypatch.setattr(_SinglePassShardWriter, "_EARLY", 1)
    writer = _SinglePassShardWriter(src, str(tmp_path / "out.safetensors"))
    writer[size - 16: size] = b"1" * 16
    threading.Timer(0.2, go.set).start()
    writer.close()
    assert state == [False]
    assert os.listdir(tmp_path) == ["src.safetensors"]


@LINUX
@pytest.mark.parametrize("ssd, cached, early", [(True, False, True), (False, True, True), (False, False, False)])
def test_early_writes_never_compete_with_reads_for_a_hard_disk(tmp_path, monkeypatch, ssd, cached, early):
    from unsloth_zoo import saving_utils as S

    src = _shard_bytes(tmp_path, {"a": torch.zeros(4), "b": torch.ones(4)})
    size, asked = os.path.getsize(src), []
    monkeypatch.setattr(S, "_on_an_ssd", lambda fd: ssd)
    monkeypatch.setattr(S, "_in_page_cache", lambda fd, start, length: asked.append((start, length)) or cached)
    monkeypatch.setattr(S._SinglePassShardWriter, "_EARLY", 16)
    writer = S._SinglePassShardWriter(src, str(tmp_path / "out.safetensors"))
    writer[size - 32: size - 16] = b"1" * 16
    assert (writer._syncing is not None) == early
    assert asked == ([] if ssd else [(size - 16, 16)])
    writer[size - 16: size] = b"2" * 16
    writer.commit()
    writer.close()
    assert open(tmp_path / "out.safetensors", "rb").read() == open(src, "rb").read()[:-32] + b"1" * 16 + b"2" * 16


@LINUX
def test_the_page_cache_is_asked_not_guessed(tmp_path):
    from unsloth_zoo.saving_utils import _in_page_cache, _on_an_ssd

    path, size = tmp_path / "f", 8 << 20
    path.write_bytes(os.urandom(size))
    with open(path, "r+b") as f:
        os.fsync(f.fileno())
        assert _in_page_cache(f.fileno(), 5000, size)
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if _in_page_cache(f.fileno(), 0, size): pytest.skip(reason = "this file system keeps its files in RAM")
        assert _in_page_cache(f.fileno(), size, size)  # nothing left to read
        f.read()
        assert _in_page_cache(f.fileno(), 0, size)
        assert _on_an_ssd(f.fileno()) in (True, False)
    assert not _in_page_cache(10 ** 6, 0, size) and not _on_an_ssd(10 ** 6)


def test_writer_close_without_commit_leaves_destination(tmp_path):
    from unsloth_zoo.saving_utils import _SinglePassShardWriter

    src = _shard_bytes(tmp_path, {"a": torch.zeros(4)})
    out = tmp_path / "out.safetensors"
    out.write_bytes(b"previous")
    writer = _SinglePassShardWriter(src, str(out))
    writer.close()
    assert out.read_bytes() == b"previous"
    assert sorted(os.listdir(tmp_path)) == ["out.safetensors", "src.safetensors"]


def _moe(tmp_path, family, shard_size, attention_only = False):
    """A tiny MoE with LoRA on its experts, attention, router and lm_head, whichever way this transformers names them."""
    import transformers as T
    from peft import LoraConfig, get_peft_model

    H.set_offline_cpu_env()
    if not H.family_available(family):
        pytest.skip(reason = f"installed transformers has no {family}")
    if family == "mixtral":
        config = T.MixtralConfig(**H._common(num_local_experts = 12, num_experts_per_tok = 2))
    elif family == "lfm2_moe":
        config = T.Lfm2MoeConfig(**H._common(moe_intermediate_size = 48, num_experts = 12, num_experts_per_tok = 2,
                                             num_dense_layers = 0, layer_types = ["full_attention"] * 2))
    else:
        config = H.make_spec(family).config
        if hasattr(config, "num_experts"): config.num_experts = 12   # 10 sorts before 2 in the shard
    base = str(tmp_path / "base")
    torch.manual_seed(H.SEED)
    T.AutoModelForCausalLM.from_config(config).to(torch.bfloat16).save_pretrained(
        base, safe_serialization = True, max_shard_size = shard_size)
    model = T.AutoModelForCausalLM.from_pretrained(base, dtype = torch.float32)
    model.config._name_or_path = base
    if attention_only:
        peft_model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]))
        H.seed_lora(peft_model)
        return base, peft_model
    linear = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    stacks = [n for n, p in model.named_parameters() if p.dim() == 3 and n.endswith(("gate_up_proj", "down_proj"))]
    if not stacks and not any(".experts." in n for n in linear):
        pytest.skip(reason = f"this transformers has no expert LoRA for {family}")
    router = [n for n, p in model.named_parameters() if n.endswith((".gate.weight", ".router.weight"))
              and n[: -len(".weight")] not in linear] if stacks else []
    peft_model = get_peft_model(model, LoraConfig(
        r = 4, lora_alpha = 8, bias = "none", target_modules = linear, target_parameters = (stacks + router) or None))
    H.seed_lora(peft_model)
    return base, peft_model


@pytest.mark.parametrize("shard_size", ["5GB", "20KB"])
@pytest.mark.parametrize("family", ["qwen3_moe", "mixtral", "lfm2_moe", "granitemoe", "gpt_oss"])
def test_moe_shards_are_written_once_and_match_the_copy_path(tmp_path, monkeypatch, family, shard_size):
    from unsloth_zoo import saving_utils as S

    base, peft_model = _moe(tmp_path, family, shard_size)
    copied, single = str(tmp_path / "copied"), str(tmp_path / "single")
    monkeypatch.setenv("UNSLOTH_MERGE_SINGLE_PASS", "0")
    H.run_merge(peft_model, base, copied, save_dtype = None)

    monkeypatch.setenv("UNSLOTH_MERGE_SINGLE_PASS", "1")
    copies, late, real_experts = _count_shard_copies(monkeypatch), [], S._merge_moe_experts_file
    def _experts(mm, *args, **kwargs):
        if not isinstance(mm, S._SinglePassShardWriter): return real_experts(mm, *args, **kwargs)
        real_write = type(mm).__setitem__
        def _write(self, index, data):
            if index.start < self._cursor: late.append(index)
            return real_write(self, index, data)
        with monkeypatch.context() as patch:
            patch.setattr(type(mm), "__setitem__", _write)
            return real_experts(mm, *args, **kwargs)
    monkeypatch.setattr(S, "_merge_moe_experts_file", _experts)
    H.run_merge(peft_model, base, single, save_dtype = None)
    assert copies == []
    assert late == []   # an expert behind the cursor means its base bytes were already written
    assert _digests(single) == _digests(copied)
    before, after = H.read_safetensors_dir(base), H.read_safetensors_dir(single)
    experts = [k for k in before if (".experts." in k or "sparse_moe." in k) and before[k].dim() >= 2]
    assert experts and all(not torch.equal(before[k], after[k]) for k in experts if not k.endswith("bias"))
    expected = _digests(copied)
    H.run_merge(peft_model, base, copied, save_dtype = None)   # over an earlier export
    assert copies == [] and _digests(copied) == expected


def _expert_shard(tmp_path, fused, roles, dtype = torch.float32):
    """One shard and one LoRA per role, all keyed on the same experts module."""
    from collections import defaultdict
    from unsloth_zoo.saving_utils import LoraStats

    torch.manual_seed(0)
    E, r, I, D = 12, 2, 6, 4
    prefix = "model.layers.0.mlp.experts"
    if fused:
        tensors = {f"{prefix}.down_proj": torch.randn(E, D, I), f"{prefix}.gate_up_proj": torch.randn(E, 2 * I, D)}
    else:
        tensors = {f"{prefix}.{e}.{name}.weight": torch.randn(*((D, I) if name == "down_proj" else (I, D)))
                   for e in range(E) for name in ("down_proj", "gate_proj", "up_proj")}
    tensors["model.norm.weight"] = torch.ones(D)
    tensors = {k: v.to(dtype) for k, v in tensors.items()}
    src = _shard_bytes(tmp_path, tensors)
    lora = defaultdict(lambda: None)
    for depth, role in enumerate(roles):
        rows, cols = (D, I) if role == "down_proj" else (2 * I, D)
        lora[prefix + ".base_layer" * depth] = LoraStats(
            None, torch.randn(E * r, cols), torch.randn(rows, E * r), 0.5, parameter_name = role)
    return src, tensors, lora


def _merge_one(directory, lora, source = None):
    from unsloth_zoo import saving_utils as S

    S._merge_and_overwrite_lora(
        save_directory = str(directory), filename = "model.safetensors", lora_weights = lora,
        output_dtype = None, model_class_name = "Qwen3MoeForCausalLM", source_path = source)
    return (directory / "model.safetensors").read_bytes()


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("per_linear", [False, True])
def test_expert_stack_lifetime(tmp_path, monkeypatch, single, per_linear):
    import weakref
    from safetensors.torch import load_file
    from unsloth_zoo import saving_utils as S

    roles = ("down_proj", "gate_up_proj")
    src, tensors, lora = _expert_shard(tmp_path, True, roles, torch.bfloat16)
    if per_linear:
        lora.clear()
        for role in roles:
            prefix = "model.layers.0.mlp.experts." + role
            _, cols, rows = tensors[prefix].shape
            lora[prefix + "s.0"] = S.LoraStats(None, torch.randn(2, cols), torch.randn(rows, 2), 0.5)

    # Cross a layer boundary so both down and gate/up have a next read.
    tensors.update({k.replace("layers.0.", "layers.1."): v.clone()
                    for k, v in tensors.items() if ".experts." in k})
    lora.update({k.replace("layers.0.", "layers.1."): v for k, v in lora.items()})
    src = _shard_bytes(tmp_path, tensors)
    previous = []
    store, merge = S._store_merged, S._merge_moe_experts_file

    def track_stack(weight, dtype, key):
        result = store(weight, dtype, key)
        if ".experts." in key and weight.ndim == 3:
            previous.extend((weakref.ref(weight), weakref.ref(result)))
        return result

    def check_next_read(file, **kwargs):
        class Reader:
            def get_tensor(self, key):
                assert all(ref() is None for ref in previous)
                tensor = file.get_tensor(key)
                previous.append(weakref.ref(tensor))
                return tensor

        return merge(file = Reader(), **kwargs)

    monkeypatch.setattr(S, "_store_merged", track_stack)
    monkeypatch.setattr(S, "_merge_moe_experts_file", check_next_read)
    if not single:
        shutil.copyfile(src, tmp_path / "model.safetensors")
    _merge_one(tmp_path, lora, source = src if single else None)
    assert len(previous) == 12
    saved = load_file(str(tmp_path / "model.safetensors"))
    for key in tensors:
        if ".experts." in key:
            assert not torch.equal(tensors[key], saved[key])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("roles", [("down_proj", "down_proj"), ("gate_up_proj", "down_proj", "gate_up_proj")])
def test_two_loras_on_one_expert_tensor_both_reach_the_file(tmp_path, fused, roles, dtype):
    from safetensors.torch import load_file

    src, tensors, lora = _expert_shard(tmp_path, fused, roles, dtype)
    source_bytes = open(src, "rb").read()
    folders = [tmp_path / name for name in ("copied", "single", "first")]
    for folder in folders: folder.mkdir()
    shutil.copyfile(src, folders[0] / "model.safetensors")
    shutil.copyfile(src, folders[2] / "model.safetensors")
    copied = _merge_one(folders[0], lora)
    assert _merge_one(folders[1], lora, source = src) == copied
    assert open(src, "rb").read() == source_bytes

    # And it is a sum: leaving out the last LoRA changes the tensors it shares with an earlier one.
    last = lora.pop(list(lora)[-1])
    _merge_one(folders[2], lora)
    both, one = (load_file(str(folder / "model.safetensors")) for folder in folders[1:])
    shared = [k for k in tensors if ("down_proj" in k) == (last.parameter_name == "down_proj") and "experts" in k]
    assert shared and all(not torch.equal(both[k], one[k]) and not torch.equal(one[k], tensors[k]) for k in shared)


def test_a_failed_expert_write_never_publishes_the_shard(tmp_path, monkeypatch):
    from unsloth_zoo import saving_utils as S

    src, _, lora = _expert_shard(tmp_path, False, ("gate_up_proj", "down_proj"))
    out = tmp_path / "out"
    out.mkdir()
    calls, real = [], S._SinglePassShardWriter._copy_to
    def _full_disk_once(self, end):
        calls.append(end)
        if len(calls) == 5: raise OSError(28, "No space left on device")
        return real(self, end)
    monkeypatch.setattr(S._SinglePassShardWriter, "_copy_to", _full_disk_once)
    with pytest.raises(RuntimeError, match = "No space left"):
        _merge_one(out, lora, source = src)
    assert os.listdir(out) == []


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("single", [False, True])
def test_an_expert_that_cannot_be_written_stops_the_export(tmp_path, monkeypatch, fused, single):
    from unsloth_zoo import saving_utils as S

    src, _, lora = _expert_shard(tmp_path, fused, ("gate_up_proj", "down_proj"))
    out = tmp_path / "out"
    out.mkdir()
    if not single: shutil.copyfile(src, out / "model.safetensors")
    def _no_memory(data): raise MemoryError("no memory for the merged tensor")
    monkeypatch.setattr(S, "memoryview", _no_memory, raising = False)   # fails before the shard sees the write
    with pytest.raises(RuntimeError, match = "no memory for the merged tensor"):
        _merge_one(out, lora, source = src if single else None)
    if single: assert os.listdir(out) == []


@pytest.mark.skipif(os.name == "nt", reason = "POSIX file modes")
@pytest.mark.parametrize("mode", [0o600, 0o644])
def test_a_shard_that_gains_a_trained_head_keeps_the_base_shard_mode(tmp_path, mode):
    from transformers import AutoModelForSequenceClassification
    from peft import LoraConfig, get_peft_model

    base, _ = _build(tmp_path)
    shard = os.path.join(base, "model.safetensors")
    os.chmod(shard, mode)
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels = 3, dtype = torch.float32)
    model.config._name_or_path = base
    peft_model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj"], task_type = "SEQ_CLS"))
    out, old_umask = str(tmp_path / "out"), os.umask(0o022)
    try: H.run_merge(peft_model, base, out, save_dtype = torch.bfloat16)
    finally: os.umask(old_umask)
    assert "score.weight" in H.read_safetensors_dir(out)
    assert os.stat(os.path.join(out, "model.safetensors")).st_mode & 0o777 == mode


@pytest.mark.parametrize("mode", ["plain", "disabled", "bias", "lora_bias", "base_bias"])
def test_shard_merge_skips_frozen_disk_reads(tmp_path, monkeypatch, mode):
    from types import SimpleNamespace
    from unsloth_zoo import block_swap as bs

    base, model = _build(tmp_path, "20KB", **({"with_bias" if mode == "bias" else mode: True} if "bias" in mode else {}))
    monkeypatch.setenv("UNSLOTH_DEFER_SWAPPED_MERGE", "0" if mode == "disabled" else "1")
    if mode == "bias":
        with torch.no_grad():
            model.get_base_model().model.layers[0].self_attn.q_proj.base_layer.bias.fill_(0.25)
    if mode == "lora_bias":
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_B" in name and name.endswith(".bias"): p.fill_(0.125)
    H.run_merge(model, base, str(tmp_path / "expected"), save_dtype = torch.bfloat16)
    layer = model.get_base_model().model.layers[0]
    params = [p for _, p in bs._swappable(layer)]
    saved = [p.detach().clone() for p in params]
    assert params
    reads = []

    def host_views():
        reads.append(1)
        return [x.clone() for x in saved]

    swap = bs.BlockSwap.__new__(bs.BlockSwap)
    swap.blocks = [SimpleNamespace(
        params = params, index = {id(p): i for i, p in enumerate(params)},
        sig = [(tuple(p.shape), p.dtype, p.device, 0) for p in params],
        compressed = lambda: False, disk = object(), host_views = host_views,
    )]
    hook = layer._register_state_dict_hook(swap._state_dict(0))
    bs._LIVE_SWAPS.add(swap)
    try:
        for p in params:
            p.data = p.new_empty(0)
        H.run_merge(model, base, str(tmp_path / "merged"), save_dtype = None)
        assert _digests(tmp_path / "merged") == _digests(tmp_path / "expected")
        if mode == "bias":
            bias = H.read_safetensors_dir(str(tmp_path / "merged"))["model.layers.0.self_attn.q_proj.bias"]
            assert torch.all(bias == 0.25)
        if mode == "lora_bias":
            before, after = H.read_safetensors_dir(base), H.read_safetensors_dir(str(tmp_path / "merged"))
            for name in ("self_attn.q_proj", "mlp.down_proj"):
                key = f"model.layers.0.{name}.bias"
                assert torch.equal(after[key], (before[key].float() + 2 * 0.125).to(after[key].dtype))
        assert bool(reads) == (mode not in ("plain", "base_bias"))
        assert getattr(bs._ADAPTER_SAVE, "deferred", None) is None
        reads.clear()
        state = layer.state_dict()
        assert reads and all(not x.is_meta and x.numel() for x in state.values())
    finally:
        hook.remove()
        bs._LIVE_SWAPS.discard(swap)
        for p, x in zip(params, saved):
            p.data = x


def _packed_gpt_oss(tmp_path, monkeypatch, attention_only = False):
    from pathlib import Path
    from safetensors.torch import load_file, save_file

    monkeypatch.setattr(H, "_MOE_I", 64)  # multiples of 32 for MXFP4
    base, model = _moe(tmp_path, "gpt_oss", "5GB", attention_only)
    path = Path(base) / "model.safetensors"
    tensors = load_file(path)
    packed = {}
    for key, t in tensors.items():
        if ".experts." in key and t.ndim == 3:
            e, h, o = t.shape
            packed[key + "_blocks"] = torch.randint(256, (e, o, h // 32, 16), dtype = torch.uint8)
            packed[key + "_scales"] = torch.full((e, o, h // 32), 119, dtype = torch.uint8)
        else:
            packed[key] = t.clone()
    assert any(k.endswith("_blocks") for k in packed)
    del tensors, t
    save_file(packed, str(path), metadata = {"format": "pt"})
    config = Path(base) / "config.json"
    cfg = json.loads(config.read_text())
    cfg["quantization_config"] = {"quant_method": "mxfp4"}
    config.write_text(json.dumps(cfg))
    return base, model, path


@pytest.mark.parametrize("source", ["local", "cache"])
def test_mxfp4_reads_packed_shard_from_source(tmp_path, monkeypatch, source):
    from unsloth_zoo import saving_utils as S

    base, model, path = _packed_gpt_oss(tmp_path, monkeypatch)
    original = _digests(base)
    name = base
    if source == "cache":
        name = _fake_cached_hub(monkeypatch, tmp_path, base)
        monkeypatch.setattr(S, "determine_base_model_source", lambda *a, **kw: (name, False, "hub", True, "mxfp4"))
    calls = _count_shard_copies(monkeypatch)
    monkeypatch.setenv("UNSLOTH_MERGE_SINGLE_PASS", "0")
    H.run_merge(model, name, str(tmp_path / "copied"), save_dtype = torch.bfloat16)
    assert calls == [path.name]
    calls.clear()
    monkeypatch.setenv("UNSLOTH_MERGE_SINGLE_PASS", "1")
    for _ in range(2):
        H.run_merge(model, name, str(tmp_path / "direct"), save_dtype = torch.bfloat16)
    assert not calls
    assert _digests(tmp_path / "direct") == _digests(tmp_path / "copied")
    assert _digests(base) == original
    if source == "cache":
        assert _digests(tmp_path / "hub" / "models--fake--repo" / "snapshots" / ("0" * 40)) == original


def _counted_push(monkeypatch, tmp_path, model, name, quota, temporary = False, failing = None, save_method = "merged_16bit"):
    from unsloth_zoo import saving_utils as S

    base, sent, held = tmp_path / "base", {}, [0]
    known = {p.stat().st_ino for p in tmp_path.rglob("*") if p.is_file()} if not temporary else set()

    def used():
        files = {p.stat().st_ino: min(p.stat().st_size, getattr(p.stat(), "st_blocks", 1 << 40) * 512) for p in tmp_path.rglob("*") if p.is_file() and not p.is_symlink()}
        now = sum(size for ino, size in files.items() if ino not in known)
        held[0] = max(held[0], now)
        return now

    class Hub:
        def upload_folder(self, folder_path, **kw):
            used()
            assert not [f for f in os.listdir(folder_path) if f.endswith(".safetensors")]
        def upload_file(self, path_or_fileobj, path_in_repo, **kw):
            used()
            with open(path_or_fileobj, "rb") as f: data = f.read()
            if path_in_repo == failing: raise OSError("the network is gone")
            if path_in_repo.endswith(".safetensors"): sent[path_in_repo] = hashlib.sha256(data).hexdigest()
        def list_repo_files(self, *a, **kw):
            return list(sent)

    monkeypatch.setattr(S, "create_huggingface_repo", lambda **kw: ("me", "me/out", Hub()))
    usage, start = shutil.disk_usage(tmp_path), used()
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free = max(quota + start - used(), 0)))
    monkeypatch.setattr(S.tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir(exist_ok = True)

    def resolver(*args, **kwargs):
        return name
    resolver.is_temporary_copy = temporary
    S.merge_and_overwrite_lora(
        resolver, model = model, save_directory = "me/out", push_to_hub = True, low_disk_space_usage = True, token = "offline",
        output_dtype = torch.bfloat16, save_method = save_method,
    )
    return sent, held[0]


@pytest.mark.parametrize("source", ["local", "cache", "temporary"])
def test_a_push_needs_room_for_one_shard(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    base, model = _build(tmp_path, "20KB")
    before = _digests(base)
    H.run_merge(model, base, str(tmp_path / "expected"), save_dtype = torch.bfloat16)
    expected = {f: d for f, d in _digests(tmp_path / "expected").items() if f.endswith(".safetensors")}
    shutil.rmtree(tmp_path / "expected")
    sizes = [os.path.getsize(os.path.join(base, f)) for f in expected]
    name = _fake_cached_hub(monkeypatch, tmp_path, base) if source == "cache" else base
    if source == "cache":
        from pathlib import Path
        import huggingface_hub
        from unsloth_zoo import saving_utils as S
        monkeypatch.setattr(S, "_resolve_hub_commit", lambda *a, **k: "0" * 40)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo_id, filename, **k: str(Path(base) / filename))
        monkeypatch.setattr(S, "snapshot_download", lambda repo_id, local_dir, **k: shutil.copy(Path(base) / "model.safetensors.index.json", local_dir))
    one_shard = max(sizes) * 5 // 4
    assert one_shard < sum(sizes)

    for name_of_switch in ("UNSLOTH_PUSH_ONE_SHARD", "UNSLOTH_MERGE_SINGLE_PASS"):
        with monkeypatch.context() as m:
            m.setenv(name_of_switch, "0")
            with pytest.raises(RuntimeError, match = "disk space"):
                _counted_push(m, tmp_path, model, name, one_shard)
    with monkeypatch.context() as m, pytest.raises(RuntimeError, match = "disk space"):
        _counted_push(m, tmp_path, model, name, max(sizes) - 1)
    assert _digests(base) == before

    sent, held = _counted_push(monkeypatch, tmp_path, model, name, one_shard, temporary = source == "temporary")
    assert sent == expected
    if source == "temporary":
        assert held < sum(sizes) + min(sizes)
    else:
        assert held < one_shard + 50_000
        assert _digests(base) == before


@pytest.mark.parametrize("why", ["restacked", "partial_cache"])
def test_a_push_that_needs_every_shard_still_asks_for_all(tmp_path, monkeypatch, why):
    from unsloth_zoo import saving_utils as S

    monkeypatch.chdir(tmp_path)
    base, model = _build(tmp_path, "20KB")
    before, name = _digests(base), base
    if why == "restacked":
        monkeypatch.setattr(S, "has_single_experts", lambda *a: True)
    else:
        name = _fake_cached_hub(monkeypatch, tmp_path, base)
        monkeypatch.setattr(S, "_resolve_hub_commit", lambda *a, **k: "0" * 40)
        monkeypatch.setattr(S, "_try_copy_all_from_cache", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match = "disk space"):
        _counted_push(monkeypatch, tmp_path, model, name, max(os.path.getsize(p) for p in (tmp_path / "base").glob("*.safetensors")) * 5 // 4)
    assert _digests(base) == before


def _cold_hub(monkeypatch, tmp_path, base):
    import huggingface_hub
    from pathlib import Path
    from types import SimpleNamespace
    from huggingface_hub.errors import LocalEntryNotFoundError
    from safetensors import safe_open
    from unsloth_zoo import saving_utils as S

    name, downloads = _fake_cached_hub(monkeypatch, tmp_path, base), []
    for file in (tmp_path / "hub").rglob("*"):
        if file.is_file(): os.chmod(file, 0o644)  # Windows does not delete read-only files
    shutil.rmtree(tmp_path / "hub")
    shards = {p.name: p.stat().st_size for p in sorted(Path(base).glob("*.safetensors"), reverse = True)}

    class FS:
        def __init__(self, *a, **k):
            pass
        def ls(self, repo, detail = True, **k):
            return [{"name": f"{repo}/{f}", "size": size} for f, size in shards.items()] + [
                {"name": f"{repo}/model.safetensors.index.json", "size": 1}]

    def download(repo_id, filename, local_dir = None, local_files_only = False, **k):
        if filename not in shards: return str(Path(base) / filename)
        if local_files_only: raise LocalEntryNotFoundError("cold")
        assert not (Path(local_dir) / filename).exists()
        downloads.append(filename)
        return shutil.copyfile(Path(base) / filename, Path(local_dir) / filename)

    def header(self, repo_id, filename, **k):
        with open(Path(base) / filename, "rb") as f: entries = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        entries.pop("__metadata__", None)
        return SimpleNamespace(tensors = {k: SimpleNamespace(**v) for k, v in entries.items()})

    monkeypatch.setattr(S, "HfFileSystem", FS)
    monkeypatch.setattr(S, "_resolve_hub_commit", lambda *a, **k: "0" * 40)
    monkeypatch.setattr(S, "_cached_file_matching_revision", lambda *a, **k: None)
    monkeypatch.setattr(S, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub.HfApi, "parse_safetensors_file_metadata", header)
    return name, downloads


@pytest.mark.skipif(os.name == "nt", reason = "needs sparse files")
@pytest.mark.parametrize("trained_head", [False, True])
def test_the_first_push_downloads_one_shard_at_a_time(tmp_path, monkeypatch, trained_head):
    from unsloth_zoo import saving_utils as S

    monkeypatch.chdir(tmp_path)
    base, model = _build(tmp_path, "20KB")
    if trained_head:
        monkeypatch.setattr(S, "_unbacked_trained_tensors", lambda *a, **k: {"extra.weight": torch.arange(4.0)})
    H.run_merge(model, base, str(tmp_path / "expected"), save_dtype = torch.bfloat16)
    expected = {f: d for f, d in _digests(tmp_path / "expected").items() if f.endswith(".safetensors")}
    shutil.rmtree(tmp_path / "expected")
    name, downloads = _cold_hub(monkeypatch, tmp_path, base)
    one_shard = max(os.path.getsize(os.path.join(base, f)) for f in expected) * 5 // 4
    if trained_head: one_shard += 64 * 1024 * 1024

    with monkeypatch.context() as m, pytest.raises(OSError, match = "network"):
        _counted_push(m, tmp_path, model, name, one_shard if not trained_head else 10**12, failing = sorted(expected)[1])
    # Its shard would stay for good, and the next try would need room for two.
    assert not (tmp_path / "me" / "out").exists()
    downloads.clear()
    with monkeypatch.context() as m:
        whole = S._write_stand_in
        made = []
        m.setattr(S, "_write_stand_in", lambda *a: made.append(a[1]) or whole(*a))
        if trained_head: m.setattr(S, "_save_size_in_bytes", lambda *a, **k: 2 * one_shard)
        sent, held = _counted_push(m, tmp_path, model, name, one_shard)
    assert sent == expected and sorted(downloads) == sorted(expected) and len(made) == len(expected)
    sizes = [os.path.getsize(os.path.join(base, f)) for f in expected]
    assert trained_head or held < max(sizes) + min(sizes) + 40_000
    gc.collect()  # the first push's error holds its stand-in folder until collected
    assert not [p for p in tmp_path.rglob("*.safetensors") if p.parent.name != "base"]


@pytest.mark.skipif(os.name == "nt", reason = "needs sparse files")
def test_the_first_push_without_readable_headers_asks_for_all(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.chdir(tmp_path)
    base, model = _build(tmp_path, "20KB")
    name, downloads = _cold_hub(monkeypatch, tmp_path, base)
    def broken(*a, **k):
        raise OSError("no header")
    monkeypatch.setattr(huggingface_hub.HfApi, "parse_safetensors_file_metadata", broken)
    one_shard = max(p.stat().st_size for p in (tmp_path / "base").glob("*.safetensors")) * 5 // 4
    with monkeypatch.context() as m, pytest.raises(RuntimeError, match = "disk space"):
        _counted_push(m, tmp_path, model, name, one_shard)
    assert not downloads
    sent, _ = _counted_push(monkeypatch, tmp_path, model, name, 10**12)
    assert len(sent) == len(downloads) == 3


@pytest.mark.skipif(os.name == "nt", reason = "needs sparse files")
@pytest.mark.parametrize("fault", ["never_fetched", "in_the_folder", "download_fails"])
def test_a_shard_without_its_weights_is_never_uploaded(tmp_path, monkeypatch, fault):
    import inspect
    from unsloth_zoo import saving_utils as S

    monkeypatch.chdir(tmp_path)
    base, model = _build(tmp_path, "20KB")
    name, downloads = _cold_hub(monkeypatch, tmp_path, base)
    sizes = {p.name: p.stat().st_size for p in (tmp_path / "base").glob("*.safetensors")}
    uploads, error = [], "never downloaded"
    if fault == "download_fails":
        error, real = "the network is gone", S._download_shard_over_previous_export
        def fetch(repo_id, filename, *args, **kwargs):
            if len(downloads) == 1: raise RuntimeError(error)
            return real(repo_id, filename, *args, **kwargs)
        monkeypatch.setattr(S, "_download_shard_over_previous_export", fetch)
    else:
        source = inspect.getsource(S.merge_and_overwrite_lora)
        line = {
            "never_fetched": "        _fetch_shard(filename)\n        file_path = os.path.join(save_directory, filename)",
            "in_the_folder": "    fix_tokenizer_config_json(tokenizer, save_directory)\n    if push_to_hub:\n        upload_items()",
        }[fault]
        assert source.count(line) == 1
        broken = line.replace("_fetch_shard(filename)", "pass") if fault == "never_fetched" else line.replace(
            "        upload_items()", "        [shutil.copy(path, save_directory) for path in _stand_ins.values()]\n        upload_items()")
        scope = {}
        exec("from __future__ import annotations\n" + source.replace(line, broken), vars(S), scope)
        monkeypatch.setattr(S, "merge_and_overwrite_lora", scope["merge_and_overwrite_lora"])
    real_remove = os.remove
    monkeypatch.setattr(S.os, "remove", lambda path, *a, **k: (uploads.append(os.path.basename(path)), real_remove(path, *a, **k))[1])
    with pytest.raises(RuntimeError, match = error):
        _counted_push(monkeypatch, tmp_path, model, name, max(sizes.values()) * 5 // 4)
    assert [f for f in uploads if f in sizes] == (downloads if fault == "download_fails" else [])
    assert not (tmp_path / "me" / "out").exists()


def test_a_4bit_push_on_a_small_disk_still_says_so(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base, model = _build(tmp_path, "20KB")
    with pytest.raises(RuntimeError, match = "disk space"):
        _counted_push(monkeypatch, tmp_path, model, base, max(p.stat().st_size for p in (tmp_path / "base").glob("*.safetensors")) * 5 // 4,
                      save_method = "forced_merged_4bit")


def test_a_base_that_cannot_be_moved_is_read_where_it_is(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base, model = _build(tmp_path, "20KB")
    before = _digests(base)
    H.run_merge(model, base, str(tmp_path / "expected"), save_dtype = torch.bfloat16)
    expected = {f: d for f, d in _digests(tmp_path / "expected").items() if f.endswith(".safetensors")}
    shutil.rmtree(tmp_path / "expected")
    replace = os.replace
    def locked(source, target, *args, **kwargs):
        if os.path.dirname(source) == base: raise PermissionError("in use")
        return replace(source, target, *args, **kwargs)
    monkeypatch.setattr(os, "replace", locked)
    sent, _ = _counted_push(monkeypatch, tmp_path, model, base, max(os.path.getsize(os.path.join(base, f)) for f in expected) * 5 // 4, temporary = True)
    assert sent == expected and _digests(base) == before


def _broken_push(monkeypatch, tmp_path, broken, **kwargs):
    from types import SimpleNamespace
    from unsloth_zoo import saving_utils as S

    base, model = _build(tmp_path, "20KB")
    folders = []
    def upload_folder(folder_path, **kw):
        folders.append(os.path.abspath(folder_path))
    def upload_file(path_or_fileobj, path_in_repo, **kw):
        if path_in_repo.endswith(".safetensors"): broken()
    hub = SimpleNamespace(upload_folder = upload_folder, upload_file = upload_file, list_repo_files = lambda *a, **k: [])
    monkeypatch.setattr(S, "create_huggingface_repo", lambda **kw: ("me", "me/out", hub))
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(S.tempfile, "tempdir", str(tmp_path / "tmp"))
    arguments = dict(save_directory = "me/out", push_to_hub = True, low_disk_space_usage = True, token = "offline", output_dtype = torch.bfloat16)
    S.merge_and_overwrite_lora(lambda *a, **k: base, model = model, **{**arguments, **kwargs})
    return folders


@pytest.mark.parametrize("fails", [True, False])
@pytest.mark.parametrize("there", ["folder", "file", "link", "dangling", "made_meanwhile"])
def test_a_push_never_deletes_what_it_did_not_make(tmp_path, monkeypatch, there, fails):
    from unsloth_zoo import saving_utils as S

    monkeypatch.chdir(tmp_path)
    target, mine = tmp_path / "me" / "out", tmp_path / "mine"
    target.parent.mkdir()
    def make():
        (target if there != "link" else mine).mkdir()
        (target if there != "link" else mine).joinpath("notes.txt").write_text("mine")
    if there == "file": target.write_text("mine")
    elif there == "made_meanwhile":
        real = S.create_lora_statistics
        monkeypatch.setattr(S, "create_lora_statistics", lambda *a, **k: (make(), real(*a, **k))[1])
    elif there == "folder": make()
    else:
        try: target.symlink_to(mine, target_is_directory = True)
        except OSError: pytest.skip("no symlinks here")
        if there == "link": make()
    def broken():
        if fails: raise OSError("the network is gone")
    with pytest.raises(OSError, match = "network") if fails else contextlib.nullcontext():
        folders = _broken_push(monkeypatch, tmp_path, broken)
        assert all(f.startswith(str(tmp_path / "tmp")) for f in folders)
    if there == "file": assert target.read_text() == "mine"
    elif there == "dangling": assert target.is_symlink() and not mine.exists()
    else: assert sorted(os.listdir(target)) == ["notes.txt"] and (target / "notes.txt").read_text() == "mine"
    assert target.is_symlink() == (there in ("link", "dangling"))


def test_ctrl_c_removes_the_folder_that_was_made_not_one_of_that_name_elsewhere(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    other = tmp_path / "elsewhere"
    (other / "me" / "out").mkdir(parents = True)
    def broken():
        os.chdir(other)
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        _broken_push(monkeypatch, tmp_path, broken)
    assert (other / "me" / "out").is_dir() and not (tmp_path / "me" / "out").exists()


def test_a_failed_cleanup_keeps_the_first_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    def broken():
        def locked(path, *a, **k): raise PermissionError("in use")
        for name in ("rmdir", "unlink"): monkeypatch.setattr(os, name, locked)
        raise OSError("the network is gone")
    with pytest.raises(OSError, match = "network"):
        _broken_push(monkeypatch, tmp_path, broken)
    monkeypatch.undo()
    assert (tmp_path / "me" / "out").is_dir()


@pytest.mark.parametrize("kwargs", [dict(push_to_hub = False), dict(low_disk_space_usage = False)])
def test_other_saves_keep_their_files_after_an_error(tmp_path, monkeypatch, kwargs):
    from unsloth_zoo import saving_utils as S

    monkeypatch.chdir(tmp_path)
    def broken(*a, **k): raise OSError("broken")
    monkeypatch.setattr(S, "_remove_previous_export_weights", broken)
    monkeypatch.setattr(S, "_remove_previous_remote_weights", broken)
    with pytest.raises(OSError, match = "broken"):
        _broken_push(monkeypatch, tmp_path, lambda: None, **kwargs)
    assert list((tmp_path / "me" / "out").glob("*.safetensors"))


def test_a_refused_push_leaves_no_empty_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free = 1))
    with pytest.raises(RuntimeError, match = "disk space"):
        _broken_push(monkeypatch, tmp_path, lambda: None)
    assert not (tmp_path / "me" / "out").exists()


def test_two_uploads_at_once_each_remove_their_own_folder(tmp_path):
    import threading
    from unsloth_zoo import saving_utils as S

    started, failed = threading.Event(), threading.Event()
    def upload(name, body):
        (tmp_path / name).mkdir()
        S._UPLOAD_FOLDERS.get().append(str(tmp_path / name))
        body()
    push = S._removes_a_broken_upload(upload)
    def wait():
        started.set()
        assert failed.wait(30)
    def fail(): raise OSError("the network is gone")
    def outer():
        with pytest.raises(OSError): push("inner", fail)
        assert (tmp_path / "outer").is_dir() and not (tmp_path / "inner").exists()

    other = threading.Thread(target = push, args = ("second", wait))
    other.start()
    assert started.wait(30)
    with pytest.raises(OSError): push("first", fail)
    failed.set()
    other.join()
    push("outer", outer)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["outer", "second"]


def _split_like_gpt_oss_20b(path):
    from safetensors.torch import load_file, save_file

    shards, weight_map = [{}, {}, {}], {}
    for k, v in load_file(path).items():
        i = 0 if ".layers.0." in k else 1 if ".layers.1." in k else 2
        shards[i][k] = v.clone()
    path.unlink()
    for i, shard in enumerate(shards):
        name = f"model-{i:05d}-of-00002.safetensors"
        save_file(shard, path.parent / name, metadata = {"format": "pt"})
        weight_map.update(dict.fromkeys(shard, name))
    index = path.parent / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weight_map}))


@pytest.mark.parametrize("source", ["local", "cache", "cold"])
def test_mxfp4_push_keeps_one_packed_shard(tmp_path, monkeypatch, source):
    from transformers import AutoConfig
    from unsloth_zoo import saving_utils as S

    if source == "cold" and os.name == "nt":
        pytest.skip("needs sparse files")
    monkeypatch.chdir(tmp_path)
    base, model, path = _packed_gpt_oss(tmp_path, monkeypatch, attention_only = True)
    _split_like_gpt_oss_20b(path)
    before = _digests(base)
    sizes = [p.stat().st_size for p in path.parent.glob("*.safetensors")]
    quota = max(sizes) + 24 * 1024
    assert quota < sum(sizes)
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_PUSH_ONE_SHARD", "0")
        expected, full = _counted_push(m, tmp_path, model, base, 10**9, save_method = "mxfp4")
        assert full >= sum(sizes) and len(expected) == len(sizes)
        assert any(expected[f] != before[f] for f in expected)
    name = base
    if source != "local":
        if source == "cold":
            name, downloads = _cold_hub(monkeypatch, tmp_path, base)
        else:
            import huggingface_hub
            name = _fake_cached_hub(monkeypatch, tmp_path, base)
            monkeypatch.setattr(S, "_resolve_hub_commit", lambda *a, **k: "0" * 40)
            monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo_id, filename, **k: str(path.parent / filename))
            monkeypatch.setattr(S, "snapshot_download", lambda repo_id, local_dir, **k: shutil.copy(path.parent / "model.safetensors.index.json", local_dir))
        config = AutoConfig.from_pretrained(base)
        monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **k: config)
        monkeypatch.setattr(S, "determine_base_model_source", lambda *a, **k: (name, False, "hub", True, "mxfp4"))
    for switch in ("UNSLOTH_PUSH_ONE_SHARD", "UNSLOTH_MERGE_SINGLE_PASS"):
        with monkeypatch.context() as m, pytest.raises(RuntimeError, match = "disk space"):
            m.setenv(switch, "0")
            _counted_push(m, tmp_path, model, name, quota, save_method = "mxfp4")
    sent, held = _counted_push(monkeypatch, tmp_path, model, name, quota, save_method = "mxfp4")
    assert sent == expected and held <= quota
    assert before == _digests(base)
    if source == "cold":
        assert sorted(downloads) == sorted(sent)
    if source == "local":
        with monkeypatch.context() as m, pytest.raises(OSError, match = "network"):
            _counted_push(m, tmp_path, model, name, quota, failing = sorted(expected)[1], save_method = "mxfp4")
        assert not (tmp_path / "me" / "out").exists()
        assert _digests(base) == before


def _written_16bit(path):
    from unsloth_zoo import saving_utils as S
    header = S._read_shard_header(path)[1]
    return S._dequantized_shard_bytes(path, 2) - sum(
        v["data_offsets"][1] - v["data_offsets"][0] for k, v in header.items() if k.endswith("_scales"))


def _mxfp4_source(monkeypatch, tmp_path, base, source):
    import huggingface_hub
    from unsloth_zoo import saving_utils as S

    if source == "local": return base, []
    if source == "cold": name, downloads = _cold_hub(monkeypatch, tmp_path, base)
    else:
        name, downloads = _fake_cached_hub(monkeypatch, tmp_path, base), []
        monkeypatch.setattr(S, "_resolve_hub_commit", lambda *a, **k: "0" * 40)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo_id, filename, **k: os.path.join(base, filename))
    monkeypatch.setattr(S, "determine_base_model_source", lambda *a, **k: (name, False, "hub", True, "mxfp4"))
    return name, downloads


@pytest.mark.parametrize("source", ["local", "cache", "cold"])
def test_16bit_push_of_mxfp4_counts_the_packed_and_the_16bit_shard(tmp_path, monkeypatch, source):
    import huggingface_hub
    from pathlib import Path
    from unsloth_zoo import saving_utils as S

    if source == "cold" and os.name == "nt":
        pytest.skip("needs sparse files")
    monkeypatch.chdir(tmp_path)
    base, model, path = _packed_gpt_oss(tmp_path, monkeypatch)
    _split_like_gpt_oss_20b(path)
    before = _digests(base)
    shards = list(path.parent.glob("*.safetensors"))
    needed = max(_written_16bit(p) + (p.stat().st_size if source == "cold" else 0) for p in shards)
    name, downloads = _mxfp4_source(monkeypatch, tmp_path, base, source)
    cached = _digests(tmp_path / "hub" / "models--fake--repo" / "blobs") if source == "cache" else None
    headers, indexes, held = [], [], []
    header, export, replace = huggingface_hub.HfApi.parse_safetensors_file_metadata, S._export_index_atomically, os.replace
    monkeypatch.setattr(huggingface_hub.HfApi, "parse_safetensors_file_metadata",
                        lambda self, repo_id, filename, **k: (headers.append(filename), header(self, repo_id, filename, **k))[1])
    monkeypatch.setattr(S, "_export_index_atomically", lambda *a, **k: (indexes.append(json.loads(a[2])), export(*a, **k))[1])
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_PUSH_ONE_SHARD", "0")
        expected, _ = _counted_push(m, tmp_path, model, name, 10**9)
    order = downloads[:]
    assert len(expected) == 3 and all(expected[f] != before[f] for f in expected)
    downloads.clear()
    assert _counted_push(monkeypatch, tmp_path, model, name, 10**9)[0] == expected
    assert downloads == order and not headers
    downloads.clear()
    def measure(src, dst, *a, **k):
        folder = Path(dst).resolve().parent
        arrived = source == "cold" and not Path(dst).exists()  # a download, not yet the merge
        if Path(dst).name in expected and Path(src).resolve().parent.parent == folder and not arrived:
            held.append(sum(p.stat().st_size for p in folder.rglob("*.safetensors")))
        return replace(src, dst, *a, **k)
    monkeypatch.setattr(os, "replace", measure)
    with monkeypatch.context() as m, pytest.raises(RuntimeError, match = "disk space"):
        _counted_push(m, tmp_path, model, name, needed - 1)
    assert not held and not downloads
    # The merge keeps 5% of the disk free.
    quota = needed * 100 // 95 + 24 * 1024
    with monkeypatch.context() as m, pytest.raises(OSError, match = "network"):
        _counted_push(m, tmp_path, model, name, quota, failing = sorted(expected)[1])
    assert not (tmp_path / "me" / "out").exists()
    assert not os.listdir(tmp_path / "tmp")
    held.clear(), downloads.clear()
    sent, _ = _counted_push(monkeypatch, tmp_path, model, name, quota)
    assert sent == expected and before == _digests(base) and not os.listdir(tmp_path / "tmp")
    assert len(indexes) == 3 and indexes[0] == indexes[1] == indexes[2] and set(indexes[0]["weight_map"].values()) == set(sent)
    assert len(held) == 3 and max(held) <= needed
    assert sorted(downloads) == (sorted(sent) if source == "cold" else [])
    if cached: assert cached == _digests(tmp_path / "hub" / "models--fake--repo" / "blobs")


@pytest.mark.parametrize("source", ["local", "cache"])
def test_16bit_push_of_mxfp4_that_fits_is_not_refused_for_the_free_5_percent(tmp_path, monkeypatch, source):
    from unsloth_zoo import saving_utils as S

    monkeypatch.chdir(tmp_path)
    base, model, path = _packed_gpt_oss(tmp_path, monkeypatch)
    _split_like_gpt_oss_20b(path)
    needed = max(map(_written_16bit, path.parent.glob("*.safetensors")))
    name, _ = _mxfp4_source(monkeypatch, tmp_path, base, source)
    # A 4-bit model: the check of the whole size lets it through.
    monkeypatch.setattr(S, "_save_size_in_bytes", lambda *a, **k: needed // 2)
    usage = shutil.disk_usage(tmp_path)
    def push(free):
        with monkeypatch.context() as m:
            m.setattr(S, "_source_config_dict", lambda *a, _real = S._source_config_dict, **k: (
                m.setattr(shutil, "disk_usage", lambda path: usage._replace(free = free)), _real(*a, **k))[1])
            return _counted_push(m, tmp_path, model, name, 10**9)[0]
    if source == "cache":
        monkeypatch.setattr(S, "_hub_shard_headers", lambda *a, **k: pytest.fail("the files are here"))
    with pytest.raises(RuntimeError, match = "disk space"): push(needed - needed // 50)
    assert len(push(needed)) == 3


def test_16bit_push_of_mxfp4_that_cannot_go_one_by_one_asks_for_the_headers_once(tmp_path, monkeypatch):
    import huggingface_hub
    from unsloth_zoo import saving_utils as S

    if os.name == "nt": pytest.skip("needs sparse files")
    monkeypatch.chdir(tmp_path)
    base, model, path = _packed_gpt_oss(tmp_path, monkeypatch)
    _split_like_gpt_oss_20b(path)
    name, downloads = _mxfp4_source(monkeypatch, tmp_path, base, "cold")
    asked, real = [], S._hub_shard_headers
    monkeypatch.setattr(S, "_hub_shard_headers", lambda *a, **k: (asked.append(1), real(*a, **k))[1])
    monkeypatch.setattr(S, "has_single_experts", lambda *a, **k: True)
    biggest = max(p.stat().st_size for p in path.parent.glob("*.safetensors"))
    with pytest.raises(RuntimeError, match = "disk space"): _counted_push(monkeypatch, tmp_path, model, name, biggest * 5 // 4)
    assert len(asked) == 2 and not downloads  # Once for the folder, once for the temporary one.


@pytest.mark.parametrize("missing", [0, 1, 2])
@pytest.mark.parametrize("source", ["local", "cold"])
def test_mxfp4_push_of_a_base_that_misses_a_file_stops_before_the_hub(tmp_path, monkeypatch, source, missing):
    from unsloth_zoo import saving_utils as S

    monkeypatch.chdir(tmp_path)
    name, model, path = _packed_gpt_oss(tmp_path, monkeypatch, attention_only = True)
    _split_like_gpt_oss_20b(path)
    gone = path.parent / f"model-{missing:05d}-of-00002.safetensors"
    gone.unlink()
    if source == "cold":
        name, _ = _cold_hub(monkeypatch, tmp_path, name)
        monkeypatch.setattr(S, "determine_base_model_source", lambda *a, **k: (name, False, "hub", True, "mxfp4"))
    monkeypatch.setattr(S, "_prepare_shard_merge", lambda **k: pytest.fail("this creates the repository"))
    for switch in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_PUSH_ONE_SHARD", switch)
        with pytest.raises(RuntimeError, match = f"incomplete.*{gone.name}"):
            _counted_push(monkeypatch, tmp_path, model, name, 10**9, save_method = "mxfp4")


@pytest.mark.parametrize("push", [False, True])
@pytest.mark.parametrize("source", ["local", "cold"])
@pytest.mark.parametrize("kind", ["16bit", "mxfp4_to_16bit", "mxfp4"])
def test_a_base_that_misses_a_file_is_never_merged(tmp_path, monkeypatch, kind, source, push):
    from pathlib import Path
    from unsloth_zoo import saving_utils as S

    monkeypatch.chdir(tmp_path)
    if kind == "16bit":
        name, model = _build(tmp_path, "20KB")
        gone = sorted(Path(name).glob("*.safetensors"))[1]
    else:
        name, model, path = _packed_gpt_oss(tmp_path, monkeypatch, attention_only = True)
        _split_like_gpt_oss_20b(path)
        gone = path.parent / "model-00001-of-00002.safetensors"
    gone.unlink()
    if source == "cold":
        name, downloads = _cold_hub(monkeypatch, tmp_path, name)
        found = (name, False, "hub", kind != "16bit", None if kind == "16bit" else "mxfp4")
        monkeypatch.setattr(S, "determine_base_model_source", lambda *a, **k: found)
    monkeypatch.setattr(S, "create_huggingface_repo", lambda **k: pytest.fail("this creates the repository"))
    with pytest.raises(RuntimeError, match = f"incomplete.*{gone.name}"):
        S.merge_and_overwrite_lora(
            lambda *a, **k: name, model = model, save_directory = "me/out", push_to_hub = push, low_disk_space_usage = True,
            token = "offline", output_dtype = torch.bfloat16, save_method = "mxfp4" if kind == "mxfp4" else "merged_16bit",
        )
    assert not (tmp_path / "me").exists()
    if source == "cold": assert not downloads


def test_an_index_of_an_older_save_does_not_stop_a_merge(tmp_path):
    base, model = _build(tmp_path)
    with open(os.path.join(base, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}, f)
    H.run_merge(model, base, str(tmp_path / "out"), save_dtype = torch.bfloat16)
    assert (tmp_path / "out" / "model.safetensors").is_file()


@pytest.mark.parametrize("attention_only", [True, False])
def test_mxfp4_push_goes_file_by_file_only_without_expert_lora(tmp_path, monkeypatch, attention_only):
    from unsloth_zoo import saving_utils as S

    class Stop(Exception): pass
    def prepare(**kwargs):
        assert (kwargs["keeps_one_shard"] is not None) == attention_only
        raise Stop
    base, model, path = _packed_gpt_oss(tmp_path, monkeypatch, attention_only)
    monkeypatch.setattr(S, "_prepare_shard_merge", prepare)
    with pytest.raises(Stop):
        _counted_push(monkeypatch, tmp_path, model, base, 10**9, save_method = "mxfp4")


@pytest.mark.parametrize("cold", [False, True])
@pytest.mark.parametrize("kind", ["tables", "new_tokens", "new_tokens_lora", "new_tokens_tables", "new_tokens_no_config", "classifier", "two_heads", "big_head_32bit"])
def test_a_push_of_trained_tables_needs_room_for_a_few_shards(tmp_path, monkeypatch, kind, cold):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

    if cold and os.name == "nt": pytest.skip("needs sparse files")
    monkeypatch.chdir(tmp_path)
    H.set_offline_cpu_env()
    base, config = str(tmp_path / "base"), H.make_spec("llama").config
    for name, value in dict(
        tie_word_embeddings = False, num_hidden_layers = 12 if kind == "two_heads" else 8, hidden_size = 1024, intermediate_size = 2048,
        num_attention_heads = 8, num_key_value_heads = 8, vocab_size = 4096,
    ).items(): setattr(config, name, value)
    if kind == "new_tokens": config.intermediate_size = 4096 + 64  # the new table gets the shape of an MLP weight
    torch.manual_seed(H.SEED)
    classify, wide = kind in ("classifier", "two_heads", "big_head_32bit"), kind == "big_head_32bit"
    auto = AutoModelForSequenceClassification if classify and kind != "classifier" else AutoModelForCausalLM
    auto.from_config(config).to(torch.float32 if wide else torch.bfloat16).save_pretrained(base, max_shard_size = "21MB")
    if classify:
        model = AutoModelForSequenceClassification.from_pretrained(
            base, num_labels = 6000 if wide else 3, dtype = torch.float32, ignore_mismatched_sizes = True)
        if kind == "two_heads": model.classifier = torch.nn.Linear(1024, 7)
    else:
        model = AutoModelForCausalLM.from_pretrained(base, dtype = torch.float32)
    if kind.startswith("new_tokens"): model.resize_token_embeddings(4096 + 64)
    if kind == "new_tokens_no_config":  # like some Gemma 3 configs
        path = tmp_path / "base" / "config.json"
        path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != "vocab_size"}))
    model.config._name_or_path = base
    tables = ["embed_tokens", "lm_head"]
    model = get_peft_model(model, LoraConfig(
        r = 4, target_modules = TARGETS + (tables if kind == "new_tokens_lora" else []),
        modules_to_save = ["score", "classifier"][:1 + (kind == "two_heads")] if classify else tables if kind.endswith("tables") else None,
    ))
    H.seed_lora(model)
    trained = [m.modules_to_save["default"] for m in model.base_model.model.modules() if getattr(m, "modules_to_save", None) is not None]
    for module in trained: module.weight.data.add_(0.125)

    H.run_merge(model, base, str(tmp_path / "expected"), save_dtype = torch.bfloat16)
    expected = {f: d for f, d in _digests(tmp_path / "expected").items() if f.endswith(".safetensors")}
    shutil.rmtree(tmp_path / "expected")
    sizes = [os.path.getsize(os.path.join(base, f)) for f in expected]
    assert len(sizes) >= 6
    name = _cold_hub(monkeypatch, tmp_path, base)[0] if cold else base

    files = {"tables": 1, "two_heads": 3}.get(kind, 2)
    room = files * max(sizes)
    if files > 1:
        room += 4 * (2 * 64 * 1024 if kind.startswith("new_tokens") else sum(p.numel() for m in trained for p in m.parameters()))
    enough = -(-(room + 64 * 1024**2 * (files > 1)) * 100 // 95) + 1
    assert enough * 0.95 < sum(sizes)
    with monkeypatch.context() as m, pytest.raises(RuntimeError, match = "disk space"):
        _counted_push(m, tmp_path, model, name, enough - 4096)
    sent, held = _counted_push(monkeypatch, tmp_path, model, name, enough)
    assert sent == expected
    assert held < room + 2 * 1024**2


def test_mxfp4_push_with_a_trained_head_still_asks_for_all(tmp_path, monkeypatch):
    from peft import LoraConfig, get_peft_model

    monkeypatch.chdir(tmp_path)
    base, model, path = _packed_gpt_oss(tmp_path, monkeypatch, attention_only = True)
    _split_like_gpt_oss_20b(path)
    model = get_peft_model(model.unload(), LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], modules_to_save = ["lm_head"]))
    H.seed_lora(model)
    with pytest.raises(RuntimeError, match = "disk space"):
        _counted_push(
            monkeypatch, tmp_path, model, base, max(p.stat().st_size for p in path.parent.glob("*.safetensors")) + 24 * 1024,
            save_method = "mxfp4")


@pytest.mark.parametrize("source", ["source", "in place"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("trained_head", [False, True])
def test_new_tokens_are_merged_without_a_second_file_or_table(tmp_path, monkeypatch, source, dtype, trained_head):
    from collections import defaultdict
    from types import SimpleNamespace
    from safetensors.torch import load_file, save_file
    from unsloth_zoo import saving_utils as S

    torch.manual_seed(0)
    rows, cols, new = 9000, 16, 3
    base = {
        "model.a.weight": torch.randn(7, 3), "model.embed_tokens.weight": torch.randn(rows, cols),
        "model.layers.0.mlp.up_proj.weight": torch.randn(24, 16), "model.z": torch.randn(5), "lm_head.weight": torch.randn(rows, cols),
    }
    base = {k: v.to(dtype) for k, v in base.items()}
    live = torch.cat([base["model.embed_tokens.weight"], torch.ones(new, cols, dtype = dtype)])
    live[[5, 8999]] += 1
    head = torch.cat([base["lm_head.weight"] * 2, torch.ones(new, cols, dtype = dtype)])
    lora = defaultdict(lambda: None)
    lora["model.layers.0.mlp.up_proj"] = S.LoraStats(None, torch.randn(2, 16), torch.randn(24, 2), 0.5)
    vocab = {"model.embed_tokens": (live, None)}
    if trained_head:
        lora["lm_head"] = S.LoraStats(SimpleNamespace(weight = head), None, None, 0)
    else:
        vocab["lm_head"] = head, None
    path = tmp_path / "base.safetensors"
    save_file(base, str(path), metadata = {"format": "pt"})

    def merge(name):
        folder = tmp_path / name
        folder.mkdir()
        if source == "in place": shutil.copyfile(path, folder / "model.safetensors")
        S._merge_and_overwrite_lora(
            save_directory = str(folder), filename = "model.safetensors", lora_weights = lora, output_dtype = dtype,
            model_class_name = "LlamaForCausalLM", source_path = str(path) if source == "source" else None, vocab_modules = vocab)
        assert os.listdir(folder) == ["model.safetensors"]
        return (folder / "model.safetensors").read_bytes()

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_MERGE_GROWN_SLOTS", "0")
        expected = merge("two files")
    chunks, live_rows = [], S._with_live_vocab_rows
    monkeypatch.setattr(S, "_with_live_vocab_rows", lambda W, live: chunks.append(len(live)) or live_rows(W, live))
    if source == "source" or os.name != "nt":
        monkeypatch.setattr(S, "_stream_rewrite_resized_shard", lambda *a, **k: pytest.fail("a second file was written"))
    assert merge("one file") == expected
    if source == "source" or os.name != "nt": assert chunks == [8192, 811] * (1 if trained_head else 2)
    with monkeypatch.context() as m:
        m.setattr(S._SinglePassShardWriter, "_kernel_copy", property(lambda self: False, lambda self, value: None), raising = False)
        assert merge("plain copy") == expected
    saved = load_file(str(tmp_path / "one file" / "model.safetensors"))
    assert torch.equal(saved["model.embed_tokens.weight"], live) and torch.equal(saved["lm_head.weight"], head)
    assert torch.equal(saved["model.z"], base["model.z"]) and torch.equal(saved["model.a.weight"], base["model.a.weight"])
    assert not torch.equal(saved["model.layers.0.mlp.up_proj.weight"], base["model.layers.0.mlp.up_proj.weight"])


def test_a_disk_without_room_for_the_longer_file_still_says_so(tmp_path, monkeypatch):
    from collections import defaultdict
    from safetensors.torch import save_file
    from unsloth_zoo import saving_utils as S

    table = torch.randn(64, 8)
    save_file({"model.embed_tokens.weight": table}, str(tmp_path / "model.safetensors"), metadata = {"format": "pt"})
    before = (tmp_path / "model.safetensors").read_bytes()
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage._replace(free = 4096))
    monkeypatch.delenv("UNSLOTH_ALLOW_NON_ATOMIC_RESIZED_REWRITE", raising = False)
    with pytest.raises(RuntimeError, match = "not enough free disk"):
        S._merge_and_overwrite_lora(
            save_directory = str(tmp_path), filename = "model.safetensors", lora_weights = defaultdict(lambda: None),
            output_dtype = torch.float32, model_class_name = "LlamaForCausalLM",
            vocab_modules = {"model.embed_tokens": (torch.cat([table, table[:1]]), None)})
    assert os.listdir(tmp_path) == ["model.safetensors"] and (tmp_path / "model.safetensors").read_bytes() == before


@pytest.mark.parametrize("tables_first", [False, True])
@pytest.mark.parametrize("source", ["source", "in place"])
def test_several_longer_tables_in_one_file_and_a_write_that_fails(tmp_path, monkeypatch, source, tables_first):
    from collections import defaultdict
    from safetensors.torch import load
    from unsloth_zoo import saving_utils as S

    if source == "in place" and os.name == "nt": pytest.skip("Windows rewrites the file afterwards")
    torch.manual_seed(0)
    tables = {f"model.{name}.weight": torch.randn(rows, cols).half() for name, rows, cols in (
        ("embed_tokens", 8192, 6), ("embed_tokens_per_layer", 8191, 10), ("lm_head", 100, 6))}
    rest = {"model.count": torch.arange(5).to(torch.uint8), "model.empty": torch.zeros(0, 4).half(), "model.z": torch.randn(7).half()}
    base, header, offset = {**tables, **rest} if tables_first else {**rest, **tables}, {}, 0
    for key, value in base.items():
        header[key] = {"dtype": "U8" if value.dtype == torch.uint8 else "F16", "shape": list(value.shape), "data_offsets": [offset, offset + value.nbytes]}
        offset += value.nbytes
    header = json.dumps(header).encode()
    path, folder = tmp_path / "base.safetensors", tmp_path / "out"
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"".join(v.numpy().tobytes() for v in base.values()))
    folder.mkdir()
    longer = {key: torch.cat([value.float(), torch.randn(8193, value.shape[1])]) for key, value in tables.items()}

    def merge():
        shutil.copyfile(path, folder / "model.safetensors")
        S._merge_and_overwrite_lora(
            save_directory = str(folder), filename = "model.safetensors", lora_weights = defaultdict(lambda: None),
            output_dtype = torch.float16, model_class_name = "LlamaForCausalLM", source_path = str(path) if source == "source" else None,
            vocab_modules = {key[:-len(".weight")]: (value, None) for key, value in longer.items()})
        return (folder / "model.safetensors").read_bytes()

    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_MERGE_GROWN_SLOTS", "0")
        expected = merge()
    monkeypatch.setattr(S, "_stream_rewrite_resized_shard", lambda *a, **k: pytest.fail("a second file was written"))
    assert merge() == expected
    saved = load(expected)
    assert all(torch.equal(saved[k], v.half()) for k, v in longer.items()) and all(torch.equal(saved[k], v) for k, v in rest.items())

    live_rows, calls = S._with_live_vocab_rows, []
    def full_disk(W, live):
        calls.append(len(live))
        if len(calls) == 4: raise OSError(28, "No space left on device")
        return live_rows(W, live)
    monkeypatch.setattr(S, "_with_live_vocab_rows", full_disk)
    with pytest.raises(RuntimeError, match = "No space left"): merge()
    assert os.listdir(folder) == ["model.safetensors"] and (folder / "model.safetensors").read_bytes() == path.read_bytes()


@pytest.mark.parametrize("new", [0, 11])
def test_a_trained_table_that_is_a_view_of_a_larger_buffer_goes_into_its_slot(tmp_path, monkeypatch, new):
    # FSDP2 gathers a table with an uneven number of rows into a buffer with spare rows.
    from collections import defaultdict
    from safetensors.torch import load_file, save_file
    from unsloth_zoo import saving_utils as S

    base = {"model.embed_tokens.weight": torch.randn(64, 8), "lm_head.weight": torch.randn(64, 8), "model.z": torch.randn(3)}
    save_file(base, str(tmp_path / "base.safetensors"), metadata = {"format": "pt"})
    folder = tmp_path / "out"
    folder.mkdir()
    tables = {name: torch.randn(64 + new + 1, 8)[:-1] for name in ("model.embed_tokens", "lm_head")}
    assert all(t.untyped_storage().nbytes() > t.nbytes for t in tables.values())
    lora = defaultdict(lambda: None)
    lora.update({name: S.LoraStats(SimpleNamespace(weight = table), None, None, 0) for name, table in tables.items()})
    monkeypatch.setattr(S, "_stream_rewrite_resized_shard", lambda *a, **k: pytest.fail("a second file was written"))
    S._merge_and_overwrite_lora(
        save_directory = str(folder), filename = "model.safetensors", lora_weights = lora, output_dtype = torch.float32,
        model_class_name = "LlamaForCausalLM", source_path = str(tmp_path / "base.safetensors"))
    saved = load_file(str(folder / "model.safetensors"))
    assert all(torch.equal(saved[f"{name}.weight"], table) for name, table in tables.items())
    assert torch.equal(saved["model.z"], base["model.z"])
