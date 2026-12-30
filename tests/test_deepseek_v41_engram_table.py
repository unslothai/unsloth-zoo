# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The port reference uses UNSLOTH_FROZEN_TABLE=gpu."""

import json
import os
import re

import pytest
import torch
from safetensors.torch import load_file, save_file

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _dsv41_impl import available  # noqa: E402

IMPLS = available()
IMPL = IMPLS[0] if IMPLS else None
modeling = IMPL.modeling if IMPL is not None else None
NATIVE = IMPL is not None and IMPL.name == "native"
needs_impl = pytest.mark.skipif(
    IMPL is None, reason="needs a DeepSeek-V4.1 implementation (transformers port, or unsloth's native module)"
)

from unsloth_zoo import frozen_table_store as fts  # noqa: E402
from unsloth_zoo.frozen_table_store import FROZEN_TABLE_STATS, UnslothFrozenTableEmbedding, reset_frozen_table_stats  # noqa: E402

needs_fp8 = pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason="torch without float8_e8m0fnu")


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {t: i for i, t in enumerate("abcdefgh")}
    vocab["<pad>"] = 8
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="a"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _config(tok):
    DeepseekV41TextConfig = IMPL.TextConfig
    _, compressed = modeling.build_compressed_token_map(tok)
    extra = {}
    if NATIVE:
        primes, offsets = modeling.engram_layout((1, 2), 4, 2, 64)
        extra = dict(engram_num_embeddings=[o[-1] + p[-1][-1] for o, p in zip(offsets, primes)],
                     engram_pad_token_id=8, kv_source_layer_ids=[1, 3], index_source_layer_ids=[1, 2, 3, 4],
                     candidate_source_layer_id=3)
    else:
        extra = dict(engram_num_embeddings=[700, 700], engram_pad_id=8)
    return DeepseekV41TextConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=1, num_hidden_layers=5,
        compress_ratios=[0, 2, 2, 1, 1], num_experts_per_tok=2, moe_intermediate_size=64, max_position_embeddings=128,
        vocab_size=len(tok), head_dim=32, qk_rope_head_dim=8, q_lora_rank=32, o_groups=2, o_lora_rank=16,
        n_routed_experts=4, n_shared_experts=1, sliding_window=8, hc_mult=2, index_n_heads=2, index_head_dim=32,
        index_topk=2, candidate_topk_blocks=4, candidate_block_size=4, num_nextn_predict_layers=0,
        tie_word_embeddings=False, engram_layer_ids=[1, 2], engram_vocab_size=64,
        engram_n_heads=2, engram_head_dim=32, engram_max_ngram_size=4,
        engram_compressed_vocab_size=compressed, dspark_noise_token_id=len(tok) - 1, **extra,
    )


TABLES = ("model.engram_tables.1", "model.engram_tables.2")


@pytest.fixture(scope="module")
def tiny_dsv41(tmp_path_factory):
    from unsloth_zoo.temporary_patches.deepseek_v41 import patch_deepseek_v41_engram_table
    IMPL.register()
    os.environ["UNSLOTH_FROZEN_TABLE"] = "disk"
    try:
        assert patch_deepseek_v41_engram_table() or NATIVE
    finally:
        os.environ.pop("UNSLOTH_FROZEN_TABLE", None)
    tok = _tokenizer()
    torch.manual_seed(0)
    model = modeling.DeepseekV41ForCausalLM(_config(tok))   # from_config: real tables
    if NATIVE:
        assert isinstance(model.model.engram_tables["1"], UnslothFrozenTableEmbedding)
        text = model.config.get_text_config()
        for layer, rows in zip(text.engram_layer_ids, text.engram_num_embeddings):
            model.model.set_engram_table(layer, torch.randn(rows, text.engram_head_dim) * 0.5)
    else:
        assert type(model.model.engram_tables["1"]) is modeling.DeepseekV41EngramEmbedding
        with torch.no_grad():
            for t in model.model.engram_tables.values():
                t.weight.normal_(0, 0.5)
    bf16 = tmp_path_factory.mktemp("dsv41_bf16")
    model.to(torch.bfloat16).save_pretrained(str(bf16))
    tok.save_pretrained(str(bf16))
    # fp8 e4m3 rows and one e8m0 scale per 32 channels, as in the released checkpoint.
    fp8 = tmp_path_factory.mktemp("dsv41_fp8")
    files = [f for f in os.listdir(bf16) if f.endswith(".safetensors")]
    linears = sorted(n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear))
    weights = {t + ".weight": t + ".weight_scale_inv" for t in TABLES}
    weights.update({f"model.layers.{t.rsplit('.', 1)[-1]}.engram.embed.weight":
                     f"model.layers.{t.rsplit('.', 1)[-1]}.engram.embed.scale" for t in TABLES})
    e8m0 = True
    if NATIVE:
        import importlib
        e8m0 = not importlib.import_module(IMPL.modeling.__name__.rsplit(".", 1)[0] + ".convert").released_needs_conversion()
    for f in os.listdir(bf16):
        src = os.path.join(bf16, f)
        if f in files:
            sd, new = load_file(src), {}
            for k, v in sd.items():
                if k in weights.values():
                    continue
                if k in weights:
                    blocks = v.float().unflatten(-1, (-1, 32))
                    scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-12) / 448.0)))
                    new[k] = (blocks / scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn).flatten(-2)
                    new[weights[k]] = scale.to(torch.float8_e8m0fnu) if e8m0 else scale
                else:
                    new[k] = v
            save_file(new, os.path.join(fp8, f), metadata={"format": "pt"})
        elif os.path.isfile(src):
            with open(src, "rb") as a, open(os.path.join(fp8, f), "wb") as b:
                b.write(a.read())
    cfg = json.loads(open(os.path.join(fp8, "config.json")).read())
    cfg["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32],
                                  "scale_fmt": "ue8m0", "modules_to_not_convert": linears + ["lm_head"]}
    open(os.path.join(fp8, "config.json"), "w").write(json.dumps(cfg))
    return {"bf16": str(bf16), "fp8": str(fp8)}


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

    def __enter__(self):
        self._real.__enter__()
        return self

    def __exit__(self, *exc):
        return self._real.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _load(path, mode, monkeypatch, log=None):
    import transformers.modeling_utils as mu
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", mode)
    if log is not None:
        real_open = mu.safe_open
        monkeypatch.setattr(mu, "safe_open", lambda *a, **k: _OpenSpy(real_open(*a, **k), log))
    model = modeling.DeepseekV41ForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    if NATIVE:
        model.bind_tokenizer(_tokenizer())
    if log is not None:
        monkeypatch.setattr(mu, "safe_open", real_open)
    return model


@needs_impl
@pytest.mark.parametrize("kind", ["bf16", pytest.param("fp8", marks=needs_fp8)])
def test_disk_engram_matches_the_ports_table(tiny_dsv41, monkeypatch, kind):
    path = tiny_dsv41[kind]
    ref = _load(path, "gpu", monkeypatch)
    if NATIVE:
        assert {t.frozen_table_store.mode for t in ref.model.engram_tables.values()} == {"gpu"}
    else:
        assert type(ref.model.engram_tables["1"]) is modeling.DeepseekV41EngramEmbedding
    log = []
    model = _load(path, "disk", monkeypatch, log=log)
    tables = model.model.engram_tables
    assert all(isinstance(t, UnslothFrozenTableEmbedding) and t.is_bound for t in tables.values())
    assert {t.frozen_table_store.mode for t in tables.values()} == {"disk"}
    assert log and not [k for k in log if "engram_tables" in k or "engram.embed" in k], sorted(set(log))[:6]
    assert not [n for n, _ in model.named_parameters() if "engram_tables" in n]
    assert len(tables["1"].frozen_table_store.planes) == (2 if kind == "fp8" else 1)   # a bf16 save's scale is unused
    rows = min(t.num_embeddings for t in tables.values())
    ids = (torch.arange(0, 700, 7) % rows).view(1, 4, 25)
    with torch.no_grad():
        for k in tables:
            assert torch.equal(tables[k](ids), ref.model.engram_tables[k](ids)), k
    # Tables gather outside the layers, so recompute never reads them.
    x = torch.randint(0, 8, (2, 24))
    reset_frozen_table_stats()
    for m in (ref, model):
        m.train()
    out_ref = ref(input_ids=x, labels=x)
    out_ref.loss.backward()
    out = model(input_ids=x, labels=x)
    out.loss.backward()
    assert torch.equal(out.logits, out_ref.logits) and torch.equal(out.loss, out_ref.loss)
    grads_ref = {n: p.grad for n, p in ref.named_parameters() if p.grad is not None and "engram_tables" not in n}
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert set(grads) == set(grads_ref)
    for n in grads:
        assert torch.equal(grads[n], grads_ref[n]), n
    assert grads["model.layers.1.engram.wkv.weight"].abs().sum() > 0
    assert FROZEN_TABLE_STATS["gathers"] >= 2
    if NATIVE:
        assert not [k for k in model.state_dict() if "engram_tables" in k]
        return
    # fp8 is exported decoded, as raw fp8 plus scales would reload raw.
    sd = model.state_dict()
    if kind == "bf16":
        assert {k for k in sd if "engram_tables" in k} == {f"{t}.weight" for t in TABLES}
    else:
        assert not [k for k in sd if "engram_tables" in k]
        with fts.full_table_export():
            sd = model.state_dict()
        assert {k for k in sd if "engram_tables" in k} == {f"{t}.weight" for t in TABLES}
        for t in TABLES:
            assert torch.equal(sd[t + ".weight"], ref.state_dict()[t + ".weight"]), t
        # Trainer / FSDP full-state saves collect a state_dict before save_pretrained.
        supplied = model.state_dict()
        assert fts._prepare_full_table_save(model, (), {"state_dict": supplied})
        for t in TABLES:
            assert torch.equal(supplied[t + ".weight"], ref.state_dict()[t + ".weight"]), t
        calls = []
        monkeypatch.setattr(UnslothFrozenTableEmbedding, "_decode_all", lambda self, *a, **k: calls.append(1))
        monkeypatch.setattr(model, "_hf_peft_config_loaded", True, raising=False)
        assert not fts._prepare_full_table_save(model, (), {"state_dict": {}}) and calls == []


@needs_impl
@pytest.mark.parametrize("kind", ["bf16", pytest.param("fp8", marks=needs_fp8)])
def test_a_save_from_a_collected_state_dict_keeps_the_tables(tiny_dsv41, tmp_path, monkeypatch, kind):
    """Expert / pipeline parallel and FSDP saves hand save_pretrained the state dict they gathered."""
    model = _load(tiny_dsv41[kind], "disk", monkeypatch)
    collected = {k: v for k, v in model.state_dict().items() if "engram_tables" not in k}
    model.save_pretrained(str(tmp_path / "alone"))
    model.save_pretrained(str(tmp_path / "given"), state_dict=collected)
    alone, given = ({k: v for f in sorted((tmp_path / d).glob("*.safetensors")) for k, v in load_file(str(f)).items()}
                    for d in ("alone", "given"))
    assert set(alone) == set(given)
    # Transformers 5 writes the released names back.
    assert sum(k.endswith(("engram_tables.1.weight", "engram_tables.2.weight", "engram.embed.weight")) for k in given) == 2
    assert all(torch.equal(alone[k], given[k]) for k in alone)
    again = _load(str(tmp_path / "given"), "disk", monkeypatch)
    for key, table in model.model.engram_tables.items():
        ids = torch.arange(table.num_embeddings)[None]
        assert torch.equal(again.model.engram_tables[key](ids), table(ids)), key


@needs_impl
@pytest.mark.parametrize("kind", ["bf16", pytest.param("fp8", marks=needs_fp8)])
@pytest.mark.parametrize("shard_size", ["50KB", "5GB"])
def test_the_stop_names_every_missing_table_and_its_lines_repair_the_folder(
    tiny_dsv41, tmp_path, monkeypatch, kind, shard_size
):
    model = _load(tiny_dsv41["bf16"], "disk", monkeypatch)
    collected = {k: v for k, v in model.state_dict().items() if "engram_tables" not in k}
    trained = {k: v.clone() for k, v in collected.items()}
    monkeypatch.setattr(fts, "_prepare_full_table_save", lambda *a: False)   # as saved before
    monkeypatch.setattr(sys.modules[type(model).__module__], "_engram_table_entries", lambda m: {}, raising=False)
    model.save_pretrained(str(tmp_path), state_dict=collected, max_shard_size=shard_size)
    with pytest.raises(RuntimeError, match="could not find frozen tables") as stopped:
        _load(str(tmp_path), "disk", monkeypatch)
    message = str(stopped.value)
    assert all(f"{t}.weight" in message for t in TABLES) and str(tmp_path) in message
    exec(message[message.index("from unsloth_zoo"):].replace("path/to/the/start/checkpoint", tiny_dsv41[kind]))
    again, start = _load(str(tmp_path), "disk", monkeypatch), _load(tiny_dsv41[kind], "disk", monkeypatch)
    for key, table in start.model.engram_tables.items():
        ids = torch.arange(table.num_embeddings)[None]
        assert torch.equal(again.model.engram_tables[key](ids).float(), table(ids).float()), key
    kept = again.state_dict()
    assert all(torch.equal(kept[k], v) for k, v in trained.items())


def _tensors(folder):
    return {k: v for f in sorted(os.listdir(folder)) if f.endswith(".safetensors")
            for k, v in load_file(os.path.join(folder, f)).items()}


def _write(folder, tensors, source, shards=1):
    names = sorted(tensors)
    os.makedirs(folder)
    files = [f"model-{i + 1:05d}-of-{shards:05d}.safetensors" for i in range(shards)] if shards > 1 else ["model.safetensors"]
    for i, file in enumerate(files):
        save_file({k: tensors[k] for k in names[i::shards]}, os.path.join(folder, file), metadata={"format": "pt"})
    if shards > 1:
        index = {"metadata": {}, "weight_map": {k: files[i % shards] for i, k in enumerate(names)}}
        open(os.path.join(folder, "model.safetensors.index.json"), "w").write(json.dumps(index))
    for f in os.listdir(source):
        if f.endswith(".json") and "index" not in f:
            open(os.path.join(folder, f), "w").write(open(os.path.join(source, f)).read())
    return str(folder)


def _layer_of_table(name):
    found = re.search(r"(?:engram_tables\.(\d+)|layers\.(\d+)\.engram\.embed)\.", name)
    return found and (found[1] or found[2])


@needs_impl
@pytest.mark.parametrize("kind", ["bf16", pytest.param("fp8", marks=needs_fp8)])
@pytest.mark.parametrize("shards", [1, 3])
def test_a_second_repair_from_another_start_keeps_the_tables_of_the_first(tiny_dsv41, tmp_path, monkeypatch, kind, shards):
    full = _tensors(tiny_dsv41["bf16"])
    table = {k: _layer_of_table(k) for k in full if _layer_of_table(k)}
    saved = _write(tmp_path / "saved", {k: v for k, v in full.items() if k not in table}, tiny_dsv41["bf16"], shards)
    first = _write(tmp_path / "first", {k: v for k, v in full.items() if table.get(k) != "2"}, tiny_dsv41["bf16"])
    # The other start is a released checkpoint: its names must not make the repaired folder look like a release.
    released = {f"layers.{_layer_of_table(k)}.engram.embed.{'weight' if k.endswith('.weight') else 'scale'}": v
                for k, v in _tensors(tiny_dsv41[kind]).items() if _layer_of_table(k)}
    second = _write(tmp_path / "second", released, tiny_dsv41[kind])
    assert {table[k] for k in fts.copy_missing_tables(first, saved)} == {"1"}
    before = {f: open(os.path.join(saved, f), "rb").read() for f in os.listdir(saved) if f.endswith(".safetensors")}
    added = fts.copy_missing_tables(second, saved)
    assert [k for k in added if k.endswith(".weight")] == ["model.engram_tables.2.weight"]
    assert not any(k.startswith("layers.") for k in added)
    assert all(open(os.path.join(saved, f), "rb").read() == data for f, data in before.items())
    with pytest.raises(ValueError, match="has no lookup table"):
        fts.copy_missing_tables(second, saved)
    again = _load(saved, "disk", monkeypatch)
    for key, start in (("1", "bf16"), ("2", kind)):
        rows = _load(tiny_dsv41[start], "disk", monkeypatch).model.engram_tables[key]
        ids = torch.arange(rows.num_embeddings)[None]
        assert torch.equal(again.model.engram_tables[key](ids).float(), rows(ids).float()), key


@needs_impl
@needs_fp8
@pytest.mark.parametrize("rows", ["fp8", "fp4"])
def test_native_engram_names_bind_and_decode_like_the_port(tmp_path, rows):
    # fp4: NVIDIA's NVFP4 repos store the table as MXFP4, two e2m1 values per byte.
    from unsloth_zoo.temporary_patches.deepseek_v41 import _frozen_engram
    emb = modeling.DeepseekV41EngramEmbedding(96, 64)
    ref = modeling.DeepseekV41EngramEmbedding(96, 64)
    g = torch.Generator().manual_seed(0)
    q = (torch.randn(96, 64, generator=g) * 50).clamp(-448, 448).to(torch.float8_e4m3fn)
    s = torch.exp2(torch.randint(-8, 4, (96, 2), generator=g).float()).to(torch.float8_e8m0fnu)
    stored = q
    if rows == "fp4":
        e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        codes = torch.randint(0, 16, (96, 64), generator=g)
        q = torch.cat([e2m1, -e2m1])[codes].to(torch.float8_e4m3fn)
        stored = (codes[:, 0::2] | codes[:, 1::2] << 4).to(torch.uint8)
    save_file({"layers.14.engram.embed.weight": stored, "layers.14.engram.embed.scale": s,
               "layers.14.engram.wkv.weight": torch.zeros(4, 4)}, str(tmp_path / "m.safetensors"))
    with torch.no_grad():
        ref.weight = torch.nn.Parameter(q, requires_grad=False)
        ref.weight_scale_inv = torch.nn.Parameter(s, requires_grad=False)
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.engram_tables = torch.nn.ModuleDict({"14": _frozen_engram(modeling, "14", emb)})
    # The quantizer is the load's; model.hf_quantizer is attached only afterwards.
    import types
    kept = types.SimpleNamespace(quantization_config=types.SimpleNamespace(quant_method="fp8", dequantize=False))
    assert getattr(model, "hf_quantizer", None) is None
    fts.bind_frozen_tables(model, str(tmp_path / "m.safetensors"), mode="disk", quantizer=kept)
    table = model.model.engram_tables["14"]
    ids = torch.tensor([[0, 5, 95, 40]])
    with torch.no_grad():
        want = ref(ids)                       # The port keeps the fp8 table (dequantize=False).
        got = table(ids)
        assert got.dtype == torch.float32 and torch.equal(got, want)
    # Kept fp8 exports the raw rows and scales, which reload with the quantization config.
    sd = model.state_dict()
    assert torch.equal(sd["model.engram_tables.14.weight"].view(torch.uint8), stored.view(torch.uint8))
    assert torch.equal(sd["model.engram_tables.14.weight_scale_inv"].view(torch.uint8), s.view(torch.uint8))
    save_file({k: v.contiguous() for k, v in sd.items()}, str(tmp_path / "again.safetensors"))
    model.model.engram_tables["14"] = _frozen_engram(modeling, "14", emb)
    fts.bind_frozen_tables(model, str(tmp_path / "again.safetensors"), mode="disk", quantizer=kept)
    with torch.no_grad():
        assert torch.equal(model.model.engram_tables["14"](ids), want)


def test_fp8_kept_load_returns_float32_rows():
    from unsloth_zoo.temporary_patches.deepseek_v41 import _fp8_weights_kept
    import types
    qc = types.SimpleNamespace(quant_method="fp8", dequantize=False)
    assert _fp8_weights_kept(types.SimpleNamespace(hf_quantizer=types.SimpleNamespace(quantization_config=qc)))
    qc.dequantize = True
    assert not _fp8_weights_kept(types.SimpleNamespace(hf_quantizer=types.SimpleNamespace(quantization_config=qc)))
    assert not _fp8_weights_kept(torch.nn.Module())


@needs_impl
def test_from_config_and_gpu_mode_keep_the_ports_table(tiny_dsv41, monkeypatch):
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "disk")
    model = modeling.DeepseekV41ForCausalLM(_config(_tokenizer()))
    if NATIVE:
        assert isinstance(model.model.engram_tables["1"], UnslothFrozenTableEmbedding)
        assert not [n for n, _ in model.named_parameters() if "engram_tables" in n]
        ref = _load(tiny_dsv41["bf16"], "gpu", monkeypatch)
        assert {t.frozen_table_store.mode for t in ref.model.engram_tables.values()} == {"gpu"}
        return
    assert type(model.model.engram_tables["1"]) is modeling.DeepseekV41EngramEmbedding
    ref = _load(tiny_dsv41["bf16"], "gpu", monkeypatch)
    assert type(ref.model.engram_tables["2"]) is modeling.DeepseekV41EngramEmbedding


def test_native_engram_constructor_refuses_a_table_it_cannot_bind(monkeypatch):
    import unsloth_zoo.frozen_table_store as fts
    from unsloth_zoo.temporary_patches.deepseek_v41 import make_deepseek_v41_engram_table

    monkeypatch.setattr(fts, "install_frozen_table_load_hook", lambda: False)
    with pytest.raises(RuntimeError, match = "load hook"):
        make_deepseek_v41_engram_table("1", 64, 8)
    monkeypatch.undo()
    table = make_deepseek_v41_engram_table("1", 64, 8)
    assert hasattr(table, "frozen_table_store") and not list(table.parameters())
