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

import glob
import json
import os
import sys

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")


def _base(folder, arch, tied = False, **kwargs):
    import tokenizers
    import transformers
    from transformers import PreTrainedTokenizerFast

    torch.manual_seed(0)
    config = getattr(transformers, arch + "Config")(
        vocab_size = 256, hidden_size = 128, intermediate_size = 256, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 2, max_position_embeddings = 128,
        tie_word_embeddings = tied, bos_token_id = 2, eos_token_id = 2, pad_token_id = 1, **kwargs,
    )
    getattr(transformers, arch + "ForCausalLM")(config).save_pretrained(folder)
    vocab = {"<unk>": 0, "<pad>": 1, "<eos>": 2, **{f"t{i}": i for i in range(3, 256)}}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token = "<unk>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object = tok, unk_token = "<unk>", pad_token = "<pad>",
                            eos_token = "<eos>").save_pretrained(folder)


def _qlora(folder, quant_type, storage = torch.uint8, add_tokens = False, skip = None, **kwargs):
    from transformers import BitsAndBytesConfig
    from unsloth_zoo.cpu.loader import FastCPUModel

    quantization_config = BitsAndBytesConfig(
        load_in_4bit = True, bnb_4bit_quant_type = quant_type, bnb_4bit_use_double_quant = quant_type == "nf4",
        bnb_4bit_compute_dtype = torch.float32, bnb_4bit_quant_storage = storage, llm_int8_skip_modules = skip,
    )
    model, tokenizer = FastCPUModel.from_pretrained(
        str(folder), max_seq_length = 64, load_in_4bit = True, dtype = torch.float32, local_files_only = True,
        quantization_config = quantization_config, use_gradient_checkpointing = False,
    )
    if getattr(model, "_unsloth_cpu_4bit_skipped", None) is not None:
        pytest.skip(reason = f"the CPU loader fell back from 4-bit: {model._unsloth_cpu_4bit_skipped}")
    if add_tokens:
        from unsloth_zoo.tokenizer_utils import add_new_tokens
        add_new_tokens(model, tokenizer, new_tokens = ["<new_a>", "<new_b>"])
    kwargs.setdefault("target_modules", ["q_proj", "v_proj"])
    model = FastCPUModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = 0, random_state = 3, **kwargs)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.02)  # nonzero B; a zero LoRA delta would make the merge check vacuous
    return model, tokenizer


# bitsandbytes 4-bit code tables, written out so the reference does not reuse bitsandbytes' own decoder.
_NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
        -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
        0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
        0.7229568362236023, 1.0]
_FP4 = [x / 12 for x in (0, 0.0625, 8.0, 12.0, 4.0, 6.0, 2.0, 3.0, -0.0, -0.0625, -8.0, -12.0, -4.0, -6.0, -2.0, -3.0)]


@pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
def test_dequant_export_embedding_lora(tmp_path, monkeypatch, quant_type):
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.cpu import loader

    _base(tmp_path / "base", "Llama")
    model, tokenizer = _qlora(tmp_path / "base", quant_type, use_rslora = True,
                              target_modules = ["model.embed_tokens", "q_proj", "v_proj"])
    layer = model.get_input_embeddings()
    with torch.no_grad():
        layer.lora_embedding_A["default"].normal_(0, 0.02)
        base = layer.base_layer.weight.clone()
        expected = layer(torch.arange(base.shape[0]))
    assert not torch.equal(base, expected)
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    monkeypatch.setattr(loader, "_WRITE_CAST_ELEMENTS", 37 * base.shape[1])
    out = tmp_path / "merged"
    model.save_pretrained_merged(str(out), tokenizer, dtype = torch.float32, max_shard_size = "64KB")
    dense = AutoModelForCausalLM.from_pretrained(str(out), local_files_only = True)
    torch.testing.assert_close(dense.get_input_embeddings().weight, expected, atol = 1e-6, rtol = 1e-5)
    assert torch.equal(dense.get_output_embeddings().weight, model.get_output_embeddings().weight)
    assert torch.equal(base, layer.base_layer.weight) and not layer.merged
    with model.disable_adapter():
        assert loader._stream_merge_source(model) is None


def _gemma_base(folder, monkeypatch, arch, tied):
    import transformers

    text = arch if arch in ("Gemma", "Gemma2") else arch + "Text"
    if not hasattr(transformers, text + "Config"):
        pytest.skip(reason = f"this transformers has no {arch}")
    monkeypatch.setattr(transformers, arch + "Config", getattr(transformers, text + "Config"), raising = False)
    _base(folder, arch, tied = tied, head_dim = 32)


@pytest.mark.parametrize("arch", ["Gemma", "Gemma2", "Gemma3", "Gemma4"])
@pytest.mark.parametrize("tied", [True, False], ids = ["tied", "untied"])
def test_dequant_export_scaled_vocabulary(tmp_path, monkeypatch, arch, tied):
    import transformers
    from unsloth_zoo.cpu import loader

    _gemma_base(tmp_path / "base", monkeypatch, arch, tied)
    model, tokenizer = _qlora(tmp_path / "base", "nf4", add_tokens = True)
    inputs = model.get_input_embeddings()
    with torch.no_grad():
        inputs.weight[256:].add_(1)
    ids = torch.tensor([[4, 256, 257, 9]])
    with torch.no_grad():
        expected = model.eval()(input_ids = ids).logits
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    out = tmp_path / "merged"
    model.save_pretrained_merged(str(out), tokenizer, dtype = torch.float32, max_shard_size = "64KB")
    dense = transformers.AutoModelForCausalLM.from_pretrained(str(out), local_files_only = True, dtype = torch.float32)
    assert torch.equal(dense.get_input_embeddings().weight, inputs.weight)
    assert torch.equal(dense.get_output_embeddings().weight, model.get_output_embeddings().weight)
    with torch.no_grad():
        torch.testing.assert_close(dense(input_ids = ids).logits, expected, atol = 1e-4, rtol = 1e-4)
    table = inputs.modules_to_save["default"]
    if type(table) is not torch.nn.Embedding:
        table.register_buffer("extra_state", torch.tensor(1.0))
        assert loader._stream_merge_source(model) is None


@pytest.mark.parametrize("load_in_4bit", [True, False], ids = ["4bit", "dense"])
@pytest.mark.parametrize("trained", ["embed_tokens", "lm_head", "rows"])
def test_export_scaled_vocabulary_trained_in_part(tmp_path, monkeypatch, trained, load_in_4bit):
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.cpu.loader import FastCPUModel

    _gemma_base(tmp_path / "base", monkeypatch, "Gemma3", True)
    kwargs = {"trainable_token_indices": [7, 9]} if trained == "rows" else {"modules_to_save": [trained]}
    if load_in_4bit:
        model, tokenizer = _qlora(tmp_path / "base", "nf4", **kwargs)
    else:
        model, tokenizer = FastCPUModel.from_pretrained(
            str(tmp_path / "base"), max_seq_length = 64, load_in_4bit = False, dtype = torch.float32,
            local_files_only = True, use_gradient_checkpointing = False)
        model = FastCPUModel.get_peft_model(model, r = 8, target_modules = ["q_proj", "v_proj"], **kwargs)
    with torch.no_grad():
        if trained == "rows":
            model.get_input_embeddings().token_adapter.trainable_tokens_delta["default"].add_(1)
        else:
            table = model.get_input_embeddings() if trained == "embed_tokens" else model.get_output_embeddings()
            table.weight[7].add_(1)
        ids = torch.tensor([[4, 7, 9, 11]])
        expected = model.eval()(input_ids = ids).logits
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    out = tmp_path / "merged"
    model.save_pretrained_merged(str(out), tokenizer, dtype = torch.float32)
    dense = AutoModelForCausalLM.from_pretrained(str(out), local_files_only = True, dtype = torch.float32)
    assert dense.config.tie_word_embeddings == (trained == "rows")
    with torch.no_grad():
        torch.testing.assert_close(dense(input_ids = ids).logits, expected, atol = 1e-4, rtol = 1e-4)


def test_dequant_export_checkpoint_rename(tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM

    folder, out = tmp_path / "base", tmp_path / "merged"
    _base(folder, "GPTNeoX")
    model, tokenizer = _qlora(folder, "nf4", target_modules = ["query_key_value"])
    model.eval()
    ids = torch.arange(4, 36).view(2, 16)
    with torch.no_grad():
        expected = model(input_ids = ids).logits
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    model.save_pretrained_merged(str(out), tokenizer, dtype = torch.float32, max_shard_size = "64KB")
    state = _read(out)
    assert set(state) == set(_read(folder))
    assert set(json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]) == set(state)
    dense, info = AutoModelForCausalLM.from_pretrained(str(out), local_files_only = True, output_loading_info = True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert torch.equal(dense.get_output_embeddings().weight, model.get_base_model().get_output_embeddings().weight)
    with torch.no_grad():
        torch.testing.assert_close(dense(input_ids = ids).logits, expected, atol = 1e-5, rtol = 1e-5)


def test_stream_rename_rejects_conversions(monkeypatch):
    loading = pytest.importorskip("transformers.core_model_loading")
    if not hasattr(loading, "revert_weight_conversion"):
        pytest.skip("transformers 4.x: unsloth stubs core_model_loading")
    from unsloth_zoo.cpu.loader import _prepare_stream_save_layout

    entries = [(k, None, torch.float32, 4, (2, 2)) for k in ("a", "b")]
    original = list(entries)
    for convert in (
        lambda m, s: {"x": s["a"].T, "b": s["b"]},
        lambda m, s: {"x": s["a"], "y": s["a"]},
        lambda m, s: {"x": torch.cat(list(s.values()))},
    ):
        monkeypatch.setattr(loading, "revert_weight_conversion", convert)
        assert not _prepare_stream_save_layout(None, entries, allow_rename = True)
        assert entries == original


def _scale_blocks(values, scales, blocksize):
    return values * scales.float()[torch.arange(values.numel()) // blocksize]


def _decode_4bit(packed, state):
    """Two codes per byte, even index in the high nibble, whatever dtype holds the bytes; trailing padding dropped."""
    raw = packed.reshape(-1).view(torch.uint8)
    rows, cols = state.shape
    codes = torch.stack([raw >> 4, raw & 0xF], 1).reshape(-1)[: rows * cols].long()
    table = torch.tensor(_NF4 if state.quant_type == "nf4" else _FP4, dtype = torch.float32)
    absmax = state.absmax.float()
    if state.nested:
        absmax = _scale_blocks(state.state2.code.float()[state.absmax.reshape(-1).long()], state.state2.absmax,
                               state.state2.blocksize) + state.offset
    return _scale_blocks(table[codes], absmax, state.blocksize).reshape(rows, cols).to(state.dtype)


def _reference(model):
    hf = model.get_base_model()
    modules = dict(hf.named_modules())
    ref, decoded, adapted = {}, 0, 0
    for name, p in hf.named_parameters():
        if ".lora_" in name:
            continue
        key = name.replace(".base_layer.", ".")
        state = getattr(p, "quant_state", None)
        if state is not None:
            decoded += 1
            value = _decode_4bit(p.data, state).float()
        else:
            value = p.detach().float().clone()
        layer = modules[key.rsplit(".", 1)[0]]
        if name.endswith(".base_layer.weight"):
            adapted += 1
            value = value + (layer.lora_B["default"].weight.float() @ layer.lora_A["default"].weight.float()) \
                * layer.scaling["default"]
        ref[key] = value
    assert decoded > adapted == 2
    return ref


def _read(folder):
    from safetensors.torch import load_file

    tensors = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
        tensors.update(load_file(path))
    return tensors


@pytest.mark.parametrize("arch, quant_type, storage", [
    ("Llama", "nf4", torch.uint8), ("Qwen2", "fp4", torch.uint8),
    ("Llama", "nf4", torch.bfloat16), ("Qwen2", "fp4", torch.float16), ("Llama", "nf4", torch.float32),
])
def test_dequant_opt_in_exports_dense_merged_weights(tmp_path, monkeypatch, arch, quant_type, storage):
    from transformers import AutoModelForCausalLM

    _base(tmp_path / "base", arch)
    model, tokenizer = _qlora(tmp_path / "base", quant_type, storage)
    packed = [p for p in model.parameters() if isinstance(p, bnb.nn.Params4bit)]
    assert packed and all(p.dtype == storage for p in packed)
    ref = _reference(model)
    live = {k: v.clone() for k, v in model.state_dict().items()}

    for choice in (None, "original"):
        if choice is None:
            monkeypatch.delenv("UNSLOTH_QLORA_MERGE_BASE", raising = False)
        else:
            monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", choice)
        with pytest.raises(NotImplementedError, match = "4-bit"):
            model.save_pretrained_merged(str(tmp_path / f"refused_{choice}"), tokenizer, save_method = "merged_16bit")

    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    for name, kwargs in (("fp32", dict(dtype = torch.float32)), ("default", {})):
        out = tmp_path / name
        model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit", max_shard_size = "64KB",
                                     **kwargs)
        config = json.loads((out / "config.json").read_text())
        assert "quantization_config" not in config
        tensors = _read(out)
        assert set(tensors) == set(ref)
        dtypes = {t.dtype for t in tensors.values()}
        assert len(dtypes) == 1
        dtype = dtypes.pop()
        assert dtype == torch.float32 if name == "fp32" else dtype in (torch.float16, torch.bfloat16)
        for key, value in ref.items():
            assert tensors[key].shape == value.shape, key
            assert torch.equal(tensors[key], value.to(dtype)), key
        dense, info = AutoModelForCausalLM.from_pretrained(str(out), dtype = torch.float32, output_loading_info = True)
        assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
        assert not hasattr(dense.config, "quantization_config")
    after = model.state_dict()
    # Packed bytes can encode NaNs in the floating storage dtype.
    assert set(after) == set(live)
    for key, value in live.items():
        assert after[key].dtype == value.dtype and after[key].shape == value.shape
        assert torch.equal(after[key].reshape(-1).view(torch.uint8), value.reshape(-1).view(torch.uint8)), key


@pytest.mark.parametrize("quant_type, rs", [("nf4", False), ("fp4", True)])
def test_dequant_export_keeps_scaled_lora_bias(tmp_path, monkeypatch, quant_type, rs):
    from transformers import AutoModelForCausalLM

    _base(tmp_path / "base", "Qwen2")
    model, tokenizer = _qlora(tmp_path / "base", quant_type, lora_bias = True, use_rslora = rs)
    model.eval()
    ids = torch.arange(4, 36).view(2, 16)
    with torch.no_grad():
        expected = model(input_ids = ids).logits
    out = tmp_path / "merged"
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit", dtype = torch.float32,
                                 max_shard_size = "64KB")
    state = _read(out)
    checked = 0
    for path, layer in model.get_base_model().named_modules():
        if not getattr(layer, "lora_bias", {}).get("default", False):
            continue
        b = layer.base_layer.bias.detach().float()
        d = layer.lora_B["default"].bias.detach().float()
        scale = 16 / (8 ** 0.5 if rs else 8)
        assert d.count_nonzero() and torch.equal(state[path + ".bias"], b + d * scale)
        checked += 1
    assert checked == 2
    dense = AutoModelForCausalLM.from_pretrained(str(out), local_files_only = True)
    with torch.no_grad():
        torch.testing.assert_close(dense.eval()(input_ids = ids).logits, expected, atol = 1e-5, rtol = 0)
        assert torch.equal(model(input_ids = ids).logits, expected)


def test_dequant_export_refuses_lora_bias_without_base_bias(tmp_path, monkeypatch):
    _base(tmp_path / "base", "Llama")
    model, tokenizer = _qlora(tmp_path / "base", "nf4", lora_bias = True)
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    _assert_refused(model, tokenizer, tmp_path / "merged")


def test_gguf_stages_the_dequantized_qlora_merge(tmp_path, monkeypatch):
    from unsloth_zoo import llama_cpp

    _base(tmp_path / "base", "Llama")
    model, tokenizer = _qlora(tmp_path / "base", "nf4")
    ref = _reference(model)
    out = tmp_path / "gguf"
    staged = out / "merged_16bit"

    class ReachedConverter(Exception):
        pass

    def stop_before_install(**kwargs):
        raise ReachedConverter

    monkeypatch.setattr(llama_cpp, "install_llama_cpp", stop_before_install)
    monkeypatch.delenv("UNSLOTH_QLORA_MERGE_BASE", raising = False)
    with pytest.raises(NotImplementedError, match = "4-bit"):
        model.save_pretrained_gguf(str(out), tokenizer)
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    with pytest.raises(ReachedConverter):
        model.save_pretrained_gguf(str(out), tokenizer)
    assert "quantization_config" not in json.loads((staged / "config.json").read_text())
    weights = _read(staged)
    assert weights.keys() == ref.keys()
    for name, weight in weights.items():
        assert weight.dtype == torch.float32
        assert torch.equal(weight, ref[name]), name


@pytest.mark.parametrize("tied", [False, True])
def test_dequant_export_keeps_active_vocabulary_tables(tmp_path, monkeypatch, tied):
    from transformers import AutoModelForCausalLM

    _base(tmp_path / "base", "Llama", tied = tied)
    model, tokenizer = _qlora(tmp_path / "base", "nf4", add_tokens = True)
    inputs, outputs = model.get_input_embeddings(), model.get_output_embeddings()
    assert (inputs.weight is outputs.weight) == tied
    with torch.no_grad():
        inputs.weight[256].add_(1)
        outputs.weight[257].sub_(2)
    expected = [module.weight.detach().clone() for module in (inputs, outputs)]
    assert all(not torch.equal(module.original_module.weight, w)
               for module, w in zip((inputs, outputs), expected))

    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    out = tmp_path / "merged"
    model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit",
                                 max_shard_size = "64KB", dtype = torch.float32)
    dense, info = AutoModelForCausalLM.from_pretrained(str(out), output_loading_info = True, local_files_only = True)
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
    assert (dense.get_input_embeddings().weight is dense.get_output_embeddings().weight) == tied
    for module, w in zip((dense.get_input_embeddings(), dense.get_output_embeddings()), expected):
        assert torch.equal(module.weight, w)
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_parameters"] == sum(p.numel() for p in dense.parameters())
    assert not any("modules_to_save" in k or "original_module" in k for k in index["weight_map"])


@pytest.mark.parametrize("side", ["embed_tokens", "lm_head"])
def test_dequant_export_keeps_one_independently_trained_table(tmp_path, monkeypatch, side):
    from transformers import AutoModelForCausalLM

    _base(tmp_path / "base", "Qwen2", tied = True)
    model, tokenizer = _qlora(tmp_path / "base", "nf4", modules_to_save = [side])
    inputs, outputs = model.get_input_embeddings(), model.get_output_embeddings()
    with torch.no_grad():
        (inputs if side == "embed_tokens" else outputs).weight[3].add_(1)
    assert model.config.tie_word_embeddings and not torch.equal(inputs.weight, outputs.weight)
    expected = [m.weight.detach().clone() for m in (inputs, outputs)]

    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    out = tmp_path / "merged"
    model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit",
                                 max_shard_size = "64KB", dtype = torch.float32)
    dense = AutoModelForCausalLM.from_pretrained(str(out), local_files_only = True)
    assert model.config.tie_word_embeddings and not dense.config.tie_word_embeddings
    assert torch.equal(dense.get_input_embeddings().weight, expected[0])
    assert torch.equal(dense.get_output_embeddings().weight, expected[1])
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_parameters"] == sum(p.numel() for p in dense.parameters())


@pytest.mark.parametrize("tied", [False, True])
def test_dequant_export_keeps_sparse_vocabulary_rows(tmp_path, monkeypatch, tied):
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.cpu import loader

    _base(tmp_path / "base", "Llama", tied = tied)
    indices = [257, 7, 256]
    model, tokenizer = _qlora(tmp_path / "base", "nf4", add_tokens = True, trainable_token_indices = indices)
    tables = [model.get_input_embeddings(), model.get_output_embeddings()]
    layers = [table.token_adapter for table in tables]
    rows = [layer.trainable_tokens_delta["default"] for layer in layers]
    assert (rows[0] is rows[1]) == tied
    with torch.no_grad():
        for i, param in enumerate(rows[:1] if tied else rows):
            param.copy_(torch.arange(3).view(-1, 1) + 1 + 4 * i)
    originals = [layer.base_layer.weight.detach().clone() for layer in layers]
    expected = [w.clone() for w in originals]
    for ref, values in zip(expected, rows):
        ref[indices] = values.detach().to(ref)

    monkeypatch.setattr(loader, "_WRITE_CAST_ELEMENTS", 8 * 128)
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    calls = []
    original_merge = type(layers[0]).get_merged_weights

    def record_merge(*args, **kwargs):
        calls.append(1)
        return original_merge(*args, **kwargs)

    monkeypatch.setattr(type(layers[0]), "get_merged_weights", record_merge)
    out = tmp_path / "merged"
    model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit",
                                 max_shard_size = "64KB", dtype = torch.float32)
    dense, info = AutoModelForCausalLM.from_pretrained(str(out), output_loading_info = True, local_files_only = True)
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
    assert not calls
    loaded = [dense.get_input_embeddings(), dense.get_output_embeddings()]
    assert (loaded[0].weight is loaded[1].weight) == tied
    for layer, original, ref, module in zip(layers, originals, expected, loaded):
        assert torch.equal(layer.base_layer.weight, original)
        assert torch.equal(module.weight, ref)
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_parameters"] == sum(p.numel() for p in dense.parameters())
    assert not any("token_adapter" in k or "trainable_tokens" in k for k in index["weight_map"])


def _dora_qlora(folder, arch, quant_type, targets = ("q_proj", "v_proj")):
    _base(folder, arch)
    model, tokenizer = _qlora(folder, quant_type, use_dora = True, target_modules = list(targets))
    layers = {name: layer for name, layer in model.get_base_model().named_modules()
              if getattr(layer, "use_dora", {}).get("default")}
    with torch.no_grad():
        for layer in layers.values():
            # Trained magnitudes differ from the initial row norms; an export that drops them must fail.
            mag = layer.lora_magnitude_vector["default"].weight
            mag.mul_(torch.linspace(0.75, 1.25, mag.numel()))
    return model, tokenizer, layers


@pytest.mark.parametrize("arch, quant_type", [("Llama", "nf4"), ("Qwen2", "fp4")])
def test_dequant_export_keeps_dora_magnitudes(tmp_path, monkeypatch, arch, quant_type):
    from transformers import AutoModelForCausalLM

    model, tokenizer, layers = _dora_qlora(tmp_path / "base", arch, quant_type)
    assert len(layers) == 2
    with torch.no_grad():
        ref = _reference(model)
        for name, layer in layers.items():
            mag = layer.lora_magnitude_vector["default"].weight.float()
            w = ref[name + ".weight"]
            w.mul_((mag / w.norm(dim = 1))[:, None])
            if layer.base_layer.bias is not None:
                layer.base_layer.bias.fill_(0.125)
                ref[name + ".bias"].fill_(0.125)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    out = tmp_path / "merged"
    model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit",
                                 max_shard_size = "64KB", dtype = torch.float32)
    tensors = _read(out)
    assert tensors.keys() == ref.keys()
    for key, expected in ref.items():
        torch.testing.assert_close(tensors[key], expected, rtol = 1e-6, atol = 1e-7, msg = key)
    dense, info = AutoModelForCausalLM.from_pretrained(str(out), output_loading_info = True, local_files_only = True)
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_parameters"] == sum(p.numel() for p in dense.parameters())
    assert not any("lora_" in k for k in index["weight_map"])
    after = model.state_dict()
    assert before.keys() == after.keys()
    for key, value in before.items():
        assert torch.equal(value.reshape(-1).view(torch.uint8), after[key].reshape(-1).view(torch.uint8)), key


@pytest.mark.parametrize("arch, quant_type, targets", [
    ("Llama", "nf4", ("q_proj", "v_proj")),
    ("Qwen2", "fp4", ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")),
])
def test_dequant_dora_export_matches_live_logits(tmp_path, monkeypatch, arch, quant_type, targets):
    from transformers import AutoModelForCausalLM

    model, tokenizer, layers = _dora_qlora(tmp_path / "base", arch, quant_type, targets)
    assert len(layers) == len(targets)
    model.eval()
    ids = torch.randint(3, 256, (2, 16), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        live = model(input_ids = ids).logits.float()
        for layer in layers.values():
            layer.lora_magnitude_vector["default"].weight.mul_(0.5)
        assert (model(input_ids = ids).logits.float() - live).abs().max() > 1e-2
        for layer in layers.values():
            layer.lora_magnitude_vector["default"].weight.mul_(2)
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    for name, kwargs, atol in (("fp32", dict(dtype = torch.float32), 1e-5), ("default", {}, 5e-2)):
        out = tmp_path / name
        model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit", **kwargs)
        dtypes = {t.dtype for t in _read(out).values()}
        assert dtypes == {torch.float32} if name == "fp32" else dtypes in ({torch.bfloat16}, {torch.float16})
        dense = AutoModelForCausalLM.from_pretrained(str(out), local_files_only = True)
        with torch.no_grad():
            got = dense.float().eval()(input_ids = ids).logits.float()
        torch.testing.assert_close(got, live, rtol = 0, atol = atol)


@pytest.mark.parametrize("add_tokens", [False, True])
def test_dequant_export_keeps_active_head_bias(tmp_path, monkeypatch, add_tokens):
    from transformers import AutoModelForCausalLM

    _base(tmp_path / "base", "Phi")
    kwargs = {} if add_tokens else {"modules_to_save": ["lm_head"]}
    model, tokenizer = _qlora(tmp_path / "base", "nf4", add_tokens = add_tokens, **kwargs)
    model.eval()
    wrapper = model.get_output_embeddings()
    active = wrapper.modules_to_save["default"]
    ids = torch.arange(4, 36).view(2, 16)
    if add_tokens:
        ids[:, -1] = 256
    with torch.no_grad():
        active.bias.add_(torch.linspace(-0.25, 0.25, active.bias.numel()))
        active.weight.mul_(0.75)
        assert not torch.equal(active.bias, wrapper.original_module.bias)
        expected = model(input_ids = ids).logits
    out = tmp_path / "merged"
    monkeypatch.delenv("UNSLOTH_QLORA_MERGE_BASE", raising = False)
    _assert_refused(model, tokenizer, out)
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    with model.disable_adapter():
        _assert_refused(model, tokenizer, out)
    model.save_pretrained_merged(str(out), tokenizer, dtype = torch.float32, max_shard_size = "64KB")
    state = _read(out)
    assert torch.equal(state["lm_head.bias"], active.bias)
    assert torch.equal(state["lm_head.weight"], active.weight)
    assert not any("modules_to_save" in name or "original_module" in name for name in state)
    dense = AutoModelForCausalLM.from_pretrained(out, local_files_only = True)
    with torch.no_grad():
        torch.testing.assert_close(dense(input_ids = ids).logits, expected, rtol = 1e-5, atol = 1e-5)


def _assert_refused(model, tokenizer, folder):
    with pytest.raises(NotImplementedError, match = "4-bit"):
        model.save_pretrained_merged(str(folder), tokenizer, save_method = "merged_16bit", dtype = torch.float32)
    assert not (folder / "model.safetensors").exists() and not (folder / "model.safetensors.index.json").exists()


@pytest.mark.parametrize("case", ["two_active", "disabled", "variant", "fan_in_fan_out"])
def test_dequant_export_refuses_unsupported_dora(tmp_path, monkeypatch, case):
    from peft import LoraConfig
    from peft.tuners.lora.variants import DoraLinearVariant

    model, tokenizer, layers = _dora_qlora(tmp_path / "base", "Llama", "nf4")
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    layer = next(iter(layers.values()))
    if case == "two_active":
        model.add_adapter("second", LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"],
                                               use_dora = True))
        model.base_model.set_adapter(["default", "second"])
        assert layer.active_adapters == ["default", "second"]
        _assert_refused(model, tokenizer, tmp_path / "out")
        return
    if case == "disabled":
        with model.disable_adapter():
            _assert_refused(model, tokenizer, tmp_path / "out")
        return
    if case == "variant":
        class OtherVariant(DoraLinearVariant):
            pass
        monkeypatch.setitem(layer.lora_variant, "default", OtherVariant())
    else:
        monkeypatch.setattr(layer, "fan_in_fan_out", True, raising = False)
    _assert_refused(model, tokenizer, tmp_path / "out")


@pytest.mark.parametrize("arch", ["Llama", "Qwen2"])
def test_dequant_export_keeps_active_reward_head(tmp_path, monkeypatch, arch):
    from transformers import AutoModelForSequenceClassification
    from unsloth_zoo.cpu.loader import FastCPUModel

    base, out = tmp_path / "base", tmp_path / "out"
    _base(base, arch, tied = arch == "Qwen2")
    monkeypatch.setenv("UNSLOTH_CPU_LOAD_IN_4BIT", "1")
    model, tokenizer = FastCPUModel.from_pretrained(
        str(base), num_labels = 1, max_seq_length = 64, load_in_4bit = True, dtype = torch.float32,
        local_files_only = True, use_gradient_checkpointing = False,
    )
    assert any(isinstance(p, bnb.nn.Params4bit) for p in model.parameters())
    model = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"], random_state = 3)
    model.eval()
    ids = torch.arange(4, 36).view(2, 16)
    with torch.no_grad():
        active = model.score.modules_to_save["default"].weight
        active.add_(0.125)
        expected = model(input_ids = ids).logits
    monkeypatch.delenv("UNSLOTH_QLORA_MERGE_BASE", raising = False)
    _assert_refused(model, tokenizer, out)
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    with model.disable_adapter():
        _assert_refused(model, tokenizer, out)
    model.save_pretrained_merged(str(out), tokenizer, dtype = torch.float32, max_shard_size = "100KB")
    state = _read(out)
    assert torch.equal(state["score.weight"], active)
    assert not any("modules_to_save" in key or "original_module" in key for key in state)
    dense = AutoModelForSequenceClassification.from_pretrained(out, local_files_only = True)
    with torch.no_grad():
        torch.testing.assert_close(dense(input_ids = ids).logits, expected, atol = 1e-5, rtol = 1e-5)


def test_dequant_export_composite_reward_head(tmp_path, monkeypatch):
    from transformers import RobertaConfig, RobertaForSequenceClassification, AutoModelForSequenceClassification
    from unsloth_zoo.cpu.loader import FastCPUModel

    base, out = tmp_path / "base", tmp_path / "out"
    _base(base, "Roberta", is_decoder = True)
    config = RobertaConfig.from_pretrained(base, is_decoder = False, num_labels = 1)
    RobertaForSequenceClassification(config).save_pretrained(base)
    monkeypatch.setenv("UNSLOTH_CPU_LOAD_IN_4BIT", "1")
    model, tokenizer = FastCPUModel.from_pretrained(
        str(base), num_labels = 1, max_seq_length = 64, load_in_4bit = True, dtype = torch.float32,
        local_files_only = True, use_gradient_checkpointing = False,
    )
    assert any(isinstance(p, bnb.nn.Params4bit) for p in model.parameters())
    model = FastCPUModel.get_peft_model(model, r = 4, target_modules = ["query", "value"], random_state = 3)
    model.eval()
    active = model.classifier.modules_to_save["default"]
    ids = torch.arange(4, 36).view(2, 16)
    with torch.no_grad():
        for p in active.parameters():
            p.add_(0.025)
        expected = model(input_ids = ids).logits
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    with model.disable_adapter():
        _assert_refused(model, tokenizer, out)
    active.register_buffer("unexpected", torch.ones(1))
    _assert_refused(model, tokenizer, out)
    del active.unexpected
    model.save_pretrained_merged(str(out), tokenizer, dtype = torch.float32, max_shard_size = "100KB")
    state = _read(out)
    assert not any("modules_to_save" in key or "original_module" in key for key in state)
    for key, value in active.state_dict().items():
        assert torch.equal(state["classifier." + key], value)
    dense = AutoModelForSequenceClassification.from_pretrained(out, local_files_only = True)
    with torch.no_grad():
        torch.testing.assert_close(dense(input_ids = ids).logits, expected, atol = 1e-5, rtol = 1e-5)


@pytest.mark.parametrize("arch, quant_type, names", [
    ("Phi", "nf4", ["input_layernorm", "final_layernorm"]),
    ("Starcoder2", "fp4", ["input_layernorm", "post_attention_layernorm", "model.norm"]),
])
def test_dequant_export_keeps_active_layernorm(tmp_path, monkeypatch, arch, quant_type, names):
    _check_saved_norms(tmp_path, monkeypatch, arch, quant_type, names, with_bias = True)


@pytest.mark.parametrize("arch, quant_type, norms", [
    ("Llama", "nf4", ["model.norm"]),
    ("Qwen2", "fp4", ["input_layernorm", "post_attention_layernorm"]),
])
def test_dequant_export_keeps_active_rmsnorm(tmp_path, monkeypatch, arch, quant_type, norms):
    _check_saved_norms(tmp_path, monkeypatch, arch, quant_type, norms, with_bias = False)


@pytest.mark.parametrize("arch,quant_type,projection", [
    ("Qwen2", "nf4", "k_proj"), ("Llama", "fp4", "gate_proj"),
])
def test_dequant_export_keeps_skipped_projection(tmp_path, monkeypatch, arch, quant_type, projection):
    from transformers import AutoModelForCausalLM

    _base(tmp_path / "base", arch)
    model, tokenizer = _qlora(tmp_path / "base", quant_type, skip = ["lm_head", projection],
                               modules_to_save = [projection])
    expected = {}
    with torch.no_grad():
        for path, wrapper in model.get_base_model().named_modules():
            if not path.endswith("." + projection):
                continue
            layer = wrapper.modules_to_save["default"]
            assert type(layer) is type(wrapper.original_module) is torch.nn.Linear
            for name, param in layer.named_parameters():
                param.add_(0.01)
                expected[path + "." + name] = param.clone()
    assert len(expected) == (2 if projection == "k_proj" else 1)
    out = tmp_path / "merged"
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    with model.disable_adapter():
        _assert_refused(model, tokenizer, out)
    model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit",
                                 max_shard_size = "64KB", dtype = torch.float32)
    dense = AutoModelForCausalLM.from_pretrained(str(out), local_files_only = True)
    for key, value in expected.items():
        assert torch.equal(dense.state_dict()[key], value)
    assert not any("modules_to_save" in key or "original_module" in key for key in _read(out))


def _check_saved_norms(tmp_path, monkeypatch, arch, quant_type, norms, with_bias):
    from transformers import AutoModelForCausalLM

    _base(tmp_path / "base", arch)
    model, tokenizer = _qlora(tmp_path / "base", quant_type, modules_to_save = norms)
    model.eval()
    ids = torch.arange(4, 36).view(2, 16)
    saved_norms = {}
    with torch.no_grad():
        for name, wrapper in model.get_base_model().named_modules():
            if type(wrapper).__name__ != "ModulesToSaveWrapper":
                continue
            norm = wrapper.modules_to_save["default"]
            active = norm.weight
            active.add_(torch.linspace(-0.25, 0.25, active.numel()))
            assert not torch.equal(active, wrapper.original_module.weight)
            saved_norms[name + ".weight"] = active.clone()
            if with_bias:
                assert type(norm) is torch.nn.LayerNorm
                norm.bias.add_(torch.linspace(-0.2, 0.2, norm.bias.numel()))
                assert not torch.equal(norm.bias, wrapper.original_module.bias)
                saved_norms[name + ".bias"] = norm.bias.clone()
        assert len(saved_norms) == len(norms) * (2 if with_bias else 1)
        expected = model(input_ids = ids).logits
    out = tmp_path / "merged"
    monkeypatch.delenv("UNSLOTH_QLORA_MERGE_BASE", raising = False)
    _assert_refused(model, tokenizer, out)
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    with model.disable_adapter():
        _assert_refused(model, tokenizer, out)
    model.save_pretrained_merged(str(out), tokenizer, save_method = "merged_16bit", dtype = torch.float32,
                                 max_shard_size = "64KB")
    state = _read(out)
    for key, value in saved_norms.items():
        assert torch.equal(state[key], value)
    assert not any("modules_to_save" in k or "original_module" in k for k in state)
    dense, info = AutoModelForCausalLM.from_pretrained(str(out), local_files_only = True, output_loading_info = True)
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
    with torch.no_grad():
        torch.testing.assert_close(dense.eval()(input_ids = ids).logits, expected, atol = 1e-5, rtol = 0)
        assert torch.equal(model(input_ids = ids).logits, expected)


def _expert_reference(model):
    """Independent dense experts: the whole bank dequantized by bitsandbytes plus PEFT's own get_delta_weight,
    renamed to checkpoint keys by transformers' own reverse conversion."""
    from peft.tuners.lora.layer import ParamWrapper

    hf = model.get_base_model()
    banks, wrapped = {}, {}
    for name, module in hf.named_modules():
        if type(module) is ParamWrapper:
            param = getattr(module.get_base_layer(), module.parameter_name)
            wrapped[id(param)] = module
    for name, param in hf.named_parameters():
        clean = name.replace(".base_layer", "")
        if not clean.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            continue
        if type(param).__name__ == "Params4bit":
            dense = bnb.functional.dequantize_4bit(param.data, param.quant_state).reshape(param._original_shape)
        else:
            dense = param.detach()
        dense = dense.float()
        if id(param) in wrapped:
            dense = dense + wrapped[id(param)].get_delta_weight("default").float()
        banks[clean] = dense
    if not banks:
        return {}  # transformers 4.x: per-expert Linear layers take the ordinary path
    from transformers.core_model_loading import revert_weight_conversion

    return revert_weight_conversion(hf, banks)


@pytest.mark.parametrize("arch, kwargs", [
    ("Qwen3Moe", dict(head_dim = 32, num_experts = 4, num_experts_per_tok = 2, moe_intermediate_size = 96)),
    ("Mixtral", dict(num_local_experts = 4, num_experts_per_tok = 2)),
])
@pytest.mark.parametrize("adapt_experts", [False, True])
def test_dequant_export_stacked_experts(tmp_path, monkeypatch, arch, kwargs, adapt_experts):
    from transformers import AutoModelForCausalLM

    folder, out = tmp_path / "base", tmp_path / "merged"
    _base(folder, arch, **kwargs)
    targets = ["q_proj", "v_proj"]
    if adapt_experts:
        targets.extend(["gate_proj", "up_proj", "down_proj"])
    model, tokenizer = _qlora(folder, "nf4", target_modules = targets)
    model.eval()
    moe_utils = sys.modules.get("unsloth_zoo.temporary_patches.moe_utils")
    if moe_utils is not None and hasattr(moe_utils, "_cpu_float32_experts"):
        # The live 4-bit expert forward otherwise runs W4A16 in a half dtype; compare in float32.
        monkeypatch.setattr(moe_utils, "_cpu_float32_experts", lambda: True)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.05, generator = torch.Generator().manual_seed(len(name)))
    ids = torch.arange(4, 36).view(2, 16)
    with torch.no_grad():
        expected = model(input_ids = ids).logits
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    model.save_pretrained_merged(str(out), tokenizer, dtype = torch.float32, max_shard_size = "64KB")
    seed, state = _read(folder), _read(out)
    assert state.keys() == seed.keys()
    experts = [k for k in state if ".experts." in k]
    assert len(experts) == 12
    reference = _expert_reference(model)
    from peft.tuners.lora.layer import ParamWrapper

    assert any(type(m) is ParamWrapper for m in model.modules()) == (adapt_experts and bool(reference))
    if reference:  # stacked banks (transformers 5): exact against the independent reference
        assert reference.keys() == set(experts)
        for key in experts:
            assert torch.equal(state[key], reference[key]), key
    dense, info = AutoModelForCausalLM.from_pretrained(str(out), local_files_only = True, output_loading_info = True)
    assert not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
    with torch.no_grad():
        torch.testing.assert_close(dense.eval()(input_ids = ids).logits, expected, atol = 1e-5, rtol = 1e-5)
        assert torch.equal(model(input_ids = ids).logits, expected)


@pytest.mark.parametrize("layout", ["disabled_adapter", "transposed_bank"])
def test_dequant_export_refuses_unsupported_expert_layouts(tmp_path, monkeypatch, layout):
    from peft.tuners.lora.layer import ParamWrapper
    from unsloth_zoo.cpu.loader import _stream_merged_save

    folder = tmp_path / "base"
    _base(folder, "Qwen3Moe", head_dim = 32, num_experts = 4, num_experts_per_tok = 2, moe_intermediate_size = 96)
    model, tokenizer = _qlora(folder, "nf4", target_modules = ["q_proj", "gate_proj", "up_proj", "down_proj"])
    layer = next((m for m in model.modules() if type(m) is ParamWrapper), None)
    if layer is None:
        pytest.skip(reason = "transformers 4.x keeps per-expert Linear layers, so there is no stacked bank to refuse")
    monkeypatch.setenv("UNSLOTH_QLORA_MERGE_BASE", "dequant")
    if layout == "disabled_adapter":
        layer.enable_adapters(False)
    else:
        # An (experts, in, out) bank: the per-expert slices would be transposed.
        monkeypatch.setattr(layer.get_base_layer(), "is_transposed", True, raising = False)
    assert not _stream_merged_save(model, str(tmp_path / "out"), "merged_float32")
    assert not (tmp_path / "out").exists()
    with pytest.raises(NotImplementedError, match = "merging LoRA into a 4-bit model"):
        model.save_pretrained_merged(str(tmp_path / "out"), tokenizer, dtype = torch.float32)


@pytest.mark.parametrize("stream", ["1", "0"], ids = ["streamed", "copied"])
@pytest.mark.parametrize("merged", [True, False], ids = ["merged", "no_adapter"])
@pytest.mark.parametrize("export", ["save", "push", "gguf"])
def test_an_unloaded_4bit_model_is_exported_dense(tmp_path, monkeypatch, stream, merged, export):
    # merge_and_unload() keeps the merged weights in 4 bits: the exports must not write those codes.
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.cpu import loader

    _base(tmp_path / "base", "Llama")
    model, tokenizer = _qlora(tmp_path / "base", "nf4")
    model = (model.merge_and_unload() if merged else model.unload()).eval()
    ids = torch.arange(4, 36).view(2, 16)
    with torch.no_grad():
        # Before the save, as a user checks the model first.
        expected = model(input_ids = ids).logits
    monkeypatch.setenv("UNSLOTH_CPU_STREAM_MERGE", stream)
    monkeypatch.delenv("UNSLOTH_QLORA_MERGE_BASE", raising = False)
    out, method = str(tmp_path / "out"), "merged_float32" if export == "gguf" else "merged_16bit"
    if export == "save":
        loader.save_pretrained_merged(model, out, tokenizer)
    elif export == "push":
        with loader._pushes_merged(model, method) as pushed:
            pushed.save_pretrained(out)
    else:
        loader._save_merged(model, out, method, grid = torch.bfloat16)
    state = _read(tmp_path / "out")
    assert set(state) == set(_read(tmp_path / "base"))
    assert all(tensor.is_floating_point() for tensor in state.values())
    config = json.loads((tmp_path / "out" / "config.json").read_text())
    assert "quantization_config" not in config
    dense = AutoModelForCausalLM.from_pretrained(out, local_files_only = True, dtype = torch.float32)
    with torch.no_grad():
        torch.testing.assert_close(dense(input_ids = ids).logits, expected, atol = 0.02, rtol = 0.02)
        # The live model is untouched and still 4-bit.
        assert torch.equal(model(input_ids = ids).logits, expected)
    assert any(type(p).__name__ == "Params4bit" for p in model.parameters())
