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

"""CPU merged save streamed from the live model: same checkpoint as merge_and_unload()."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from _stale_torchao import with_prelude
import torch


_TINY = "trl-internal-testing/tiny-Qwen3ForCausalLM"


def _tiny_model():
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(_TINY, dtype = torch.float32, attn_implementation = "sdpa")
    except Exception as error:  # offline without the tiny model cached
        pytest.skip(f"{_TINY} unavailable: {error}")


def _read_checkpoint(directory):
    import glob
    import json
    from safetensors.torch import load_file
    tensors = {}
    for path in sorted(glob.glob(os.path.join(directory, "*.safetensors"))):
        tensors.update(load_file(path))
    with open(os.path.join(directory, "config.json")) as f:
        config = json.load(f)
    config.pop("transformers_version", None)
    return tensors, config


def _lora_model(name, dtype, frozen_bf16 = False):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.cpu.ops import store_frozen_linears_in_bf16
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype = torch.bfloat16 if frozen_bf16 else dtype)
    except Exception as error:
        pytest.skip(f"{name} unavailable: {error}")
    if frozen_bf16:
        store_frozen_linears_in_bf16(model)
    torch.manual_seed(0)
    config = LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj", "up_proj", "down_proj"],
                        init_lora_weights = False)
    return get_peft_model(model, config)


@pytest.mark.parametrize("case", ["bf16", "fp32", "fp32_frozen_bf16", "full_ft_fp32", "sharded"])
@pytest.mark.parametrize("save_method", ["merged_16bit", "merged_float32"])
def test_streamed_merge_matches_the_copying_path(tmp_path, monkeypatch, case, save_method):
    from unsloth_zoo.cpu import loader
    if case == "full_ft_fp32":
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(_TINY, dtype = torch.float32)
    else:
        model = _lora_model(_TINY, torch.float32 if case.startswith("fp32") else torch.bfloat16,
                            frozen_bf16 = case == "fp32_frozen_bf16")
    shard = "1MB" if case == "sharded" else None
    before = {k: v.clone() for k, v in model.state_dict().items()}
    reference, streamed = tmp_path / "copy", tmp_path / "stream"
    merged, _ = loader._merged_copy(model, save_method)
    merged.save_pretrained(reference, **({"max_shard_size": shard} if shard else {}))
    del merged
    assert loader._stream_merged_save(model, str(streamed), save_method, shard) is True
    ref_tensors, ref_config = _read_checkpoint(reference)
    new_tensors, new_config = _read_checkpoint(streamed)
    assert set(ref_tensors) == set(new_tensors)
    for key, value in ref_tensors.items():
        assert new_tensors[key].dtype == value.dtype, key
        assert torch.equal(new_tensors[key], value), key
    assert new_config == ref_config
    if case == "sharded":
        assert os.path.exists(streamed / "model.safetensors.index.json")
    after = model.state_dict()
    assert set(after) == set(before) and all(torch.equal(after[k], before[k]) for k in before)


def test_streamed_merge_refuses_what_it_cannot_reproduce(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.cpu import loader
    model = AutoModelForCausalLM.from_pretrained(_TINY, dtype = torch.float32)
    lora = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj"], modules_to_save = ["lm_head"]))
    assert loader._stream_merged_save(lora, str(tmp_path / "x"), "merged_16bit") is False


def test_streamed_merge_tied_embeddings_match(tmp_path):
    """Tied lm_head / embed_tokens: one name on disk, as save_pretrained writes it."""
    import transformers
    from unsloth_zoo.cpu import loader
    config = transformers.LlamaConfig(hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                                      num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 256,
                                      tie_word_embeddings = True)
    torch.manual_seed(0)
    transformers.LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path / "base")
    model = _lora_model(str(tmp_path / "base"), torch.bfloat16)
    merged, _ = loader._merged_copy(model, "merged_16bit")
    merged.save_pretrained(tmp_path / "copy")
    assert loader._stream_merged_save(model, str(tmp_path / "stream"), "merged_16bit") is True
    ref, ref_config = _read_checkpoint(tmp_path / "copy")
    new, new_config = _read_checkpoint(tmp_path / "stream")
    assert set(ref) == set(new) and "lm_head.weight" not in new
    assert all(torch.equal(ref[k], new[k]) for k in ref) and ref_config == new_config


def _tiny_llama():
    import transformers
    config = transformers.LlamaConfig(hidden_size = 64, intermediate_size = 128, num_hidden_layers = 2,
                                      num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 256)
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(config)


def _assert_save_merged_matches_copy(model, tmp_path):
    from unsloth_zoo.cpu import loader
    merged, _ = loader._merged_copy(model, "merged_16bit")
    merged.save_pretrained(tmp_path / "copy")
    del merged
    loader._save_merged(model, str(tmp_path / "out"), "merged_16bit")
    ref, ref_config = _read_checkpoint(tmp_path / "copy")
    new, new_config = _read_checkpoint(tmp_path / "out")
    assert set(new) == set(ref)
    assert all(torch.equal(ref[k], new[k]) for k in ref) and ref_config == new_config


@pytest.mark.parametrize("adapter", ["trainable_token_indices", "ia3", "dora"])
def test_streamed_merge_falls_back_for_peft_it_cannot_merge(tmp_path, adapter):
    """Token adapters, IA3 and DoRA: the streamed writer would leave adapter tensors / unmerged or wrong weights."""
    from peft import IA3Config, LoraConfig, get_peft_model
    from unsloth_zoo.cpu import loader
    if adapter == "trainable_token_indices":
        config = LoraConfig(r = 4, target_modules = ["q_proj"], trainable_token_indices = [0, 1])
    elif adapter == "ia3":
        config = IA3Config(target_modules = ["k_proj", "v_proj", "down_proj"], feedforward_modules = ["down_proj"],
                           init_ia3_weights = False)
    else:
        config = LoraConfig(r = 4, target_modules = ["q_proj"], use_dora = True, init_lora_weights = False)
    torch.manual_seed(0)
    model = get_peft_model(_tiny_llama(), config)
    if adapter == "trainable_token_indices":
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "trainable_tokens_delta" in name:
                    parameter.add_(1.0)
    assert loader._stream_merge_source(model) is None
    assert loader._stream_merged_save(model, str(tmp_path / "x"), "merged_16bit") is False
    _assert_save_merged_matches_copy(model, tmp_path)


def test_streamed_merge_keeps_checkpoint_conversions(tmp_path):
    """transformers 5 saves Qwen3MoE experts back in the per-expert checkpoint layout; the merged save must too."""
    import transformers
    from peft import LoraConfig, get_peft_model
    if not hasattr(transformers, "Qwen3MoeConfig"):
        pytest.skip("no Qwen3MoE in this transformers")
    config = transformers.Qwen3MoeConfig(hidden_size = 64, intermediate_size = 128, moe_intermediate_size = 32,
                                         num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2,
                                         vocab_size = 256, num_experts = 4, num_experts_per_tok = 2, head_dim = 16)
    torch.manual_seed(0)
    model = get_peft_model(transformers.Qwen3MoeForCausalLM(config),
                           LoraConfig(r = 4, target_modules = ["q_proj"], init_lora_weights = False))
    _assert_save_merged_matches_copy(model, tmp_path)


def test_streamed_merge_still_streams_plain_lora():
    from unsloth_zoo.cpu import loader
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(_tiny_llama(), LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    assert loader._stream_merge_source(model) is not None


def test_streamed_merge_reexport_removes_obsolete_shards(tmp_path):
    """Re-export leaves only the new weights, like save_pretrained; unrelated files stay."""
    import json
    from unsloth_zoo.cpu import loader
    model = _lora_model(_TINY, torch.float32)
    out = tmp_path / "merged"
    out.mkdir()
    unrelated = ["adapter_model.safetensors", "tokenizer.json", "other_model.safetensors", "model-notes.txt",
                 "model-00001-of-00002.bin"]
    for name in unrelated:
        (out / name).write_text("keep")

    def weights():
        return sorted(f for f in os.listdir(out) if f not in unrelated and f.startswith("model"))

    def tensors():
        from safetensors.torch import load_file
        loaded = {}
        for name in weights():
            if name.endswith(".safetensors"):
                loaded.update(load_file(str(out / name)))
        return loaded

    def expected_shards():
        with open(out / "model.safetensors.index.json") as f:
            return sorted(set(json.load(f)["weight_map"].values()))

    assert loader._stream_merged_save(model, str(out), "merged_16bit", 1000) is True
    many = expected_shards()
    assert len(many) > 2 and weights() == sorted(many + ["model.safetensors.index.json"])
    assert loader._stream_merged_save(model, str(out), "merged_16bit", 4000) is True
    fewer = expected_shards()
    assert 1 < len(fewer) < len(many)
    assert weights() == sorted(fewer + ["model.safetensors.index.json"])  # no shard of the earlier export is left
    assert loader._stream_merged_save(model, str(out), "merged_16bit", None) is True
    assert weights() == ["model.safetensors"]  # single file: the stale index and shards are gone
    single = tensors()
    assert loader._stream_merged_save(model, str(out), "merged_16bit", 1000) is True
    assert weights() == sorted(expected_shards() + ["model.safetensors.index.json"])  # and the other way round
    sharded = tensors()
    assert set(sharded) == set(single) and all(torch.equal(sharded[k], single[k]) for k in single)
    assert all((out / name).read_text() == "keep" for name in unrelated)


def _file_hashes(directory):
    import hashlib
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in sorted(os.listdir(directory))}


def _lora_llama(dtype = torch.float32, vocab = 256, hidden = 64, mixed = False):
    import transformers
    from peft import LoraConfig, get_peft_model
    config = transformers.LlamaConfig(hidden_size = hidden, intermediate_size = 2 * hidden, num_hidden_layers = 2,
                                      num_attention_heads = 4, num_key_value_heads = 2, vocab_size = vocab)
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).to(dtype)
    if mixed:
        model.model.norm.float()  # bf16 and fp32 tensors in one file
    torch.manual_seed(1)
    return get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "v_proj", "down_proj"],
                                            init_lora_weights = False))


@pytest.mark.parametrize("case", ["single", "sharded", "mixed_dtype"])
@pytest.mark.parametrize("save_method", ["merged_16bit", "merged_float32"])
def test_streamed_merge_files_are_byte_identical(tmp_path, case, save_method):
    """Not only the tensors: every file (safetensors layout, shard grouping, index) matches save_pretrained's."""
    from unsloth_zoo.cpu import loader
    model = _lora_llama(torch.bfloat16 if case == "mixed_dtype" else torch.float32,
                        vocab = 4096 if case == "sharded" else 256, hidden = 128 if case == "sharded" else 64,
                        mixed = case == "mixed_dtype")
    kwargs = {"max_shard_size": 300000} if case == "sharded" else {}
    merged, _ = loader._merged_copy(model, save_method)
    merged.save_pretrained(tmp_path / "copy", **kwargs)
    del merged
    assert loader._stream_merged_save(model, str(tmp_path / "stream"), save_method, kwargs.get("max_shard_size"))
    expected = _file_hashes(tmp_path / "copy")
    if case == "sharded":
        assert "model.safetensors.index.json" in expected
    assert _file_hashes(tmp_path / "stream") == expected


def test_streamed_merge_default_shard_size_follows_save_pretrained(tmp_path):
    """No max_shard_size: shard as this transformers' save_pretrained would (5GB on 4.x, 50GB on 5.x)."""
    import transformers
    from unsloth_zoo.cpu import loader

    class SmallShards(transformers.LlamaForCausalLM):
        def save_pretrained(self, save_directory, max_shard_size = 300000, **kwargs):
            return super().save_pretrained(save_directory, max_shard_size = max_shard_size, **kwargs)

    import inspect
    default = inspect.signature(transformers.PreTrainedModel.save_pretrained).parameters["max_shard_size"].default
    assert loader._default_shard_size(_tiny_llama()) == default
    config = transformers.LlamaConfig(hidden_size = 128, intermediate_size = 256, num_hidden_layers = 2,
                                      num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 4096)
    torch.manual_seed(0)
    model = SmallShards(config)
    model.save_pretrained(tmp_path / "copy")
    assert loader._stream_merged_save(model, str(tmp_path / "stream"), "merged_float32") is True
    assert _file_hashes(tmp_path / "stream") == _file_hashes(tmp_path / "copy")


_SOURCE_DIR_SCRIPT = r"""
import sys, torch, transformers
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from unsloth_zoo.cpu import loader
src, ref, dtype = sys.argv[1], sys.argv[2], getattr(torch, sys.argv[3])
config = transformers.LlamaConfig(hidden_size = 256, intermediate_size = 512, num_hidden_layers = 2,
                                  num_attention_heads = 4, num_key_value_heads = 2, vocab_size = 2048)
torch.manual_seed(0)
transformers.LlamaForCausalLM(config).to(dtype).save_pretrained(src)
model = transformers.AutoModelForCausalLM.from_pretrained(src, dtype = dtype)  # weights memory-mapped from src
torch.manual_seed(1)
model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"], init_lora_weights = False))
loader.save_pretrained_merged(model, ref, save_method = "merged_16bit")
loader.save_pretrained_merged(model, src, save_method = "merged_16bit")
a, b = load_file(ref + "/model.safetensors"), load_file(src + "/model.safetensors")
assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a), "merged export differs"
print("OK")
"""


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_streamed_merge_into_the_directory_the_model_was_loaded_from(tmp_path, dtype):
    """In-place overwrite of mmapped weights destroyed the source (SIGBUS); write aside, move."""
    script = tmp_path / "run.py"
    script.write_text(with_prelude(_SOURCE_DIR_SCRIPT))
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    result = subprocess.run([sys.executable, str(script), str(tmp_path / "src"), str(tmp_path / "ref"), dtype],
                            capture_output = True, text = True, env = env, timeout = 600)
    assert result.returncode == 0 and "OK" in result.stdout, (result.returncode, result.stderr[-2000:])


def test_streamed_merge_interrupted_keeps_the_previous_export(tmp_path):
    """An export that fails part way leaves the previous export loadable and no partial or temporary file."""
    from unsloth_zoo.cpu import loader
    model = _lora_llama(vocab = 4096, hidden = 128)
    out = tmp_path / "out"
    loader.save_pretrained_merged(model, str(out), save_method = "merged_16bit", max_shard_size = 300000)
    before = _file_hashes(out)
    original, calls = loader._merged_weight, []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt("simulated")
        return original(*args, **kwargs)

    loader._merged_weight = failing
    try:
        with pytest.raises(KeyboardInterrupt):
            loader.save_pretrained_merged(model, str(out), save_method = "merged_16bit")
    finally:
        loader._merged_weight = original
    assert _file_hashes(out) == before


@pytest.mark.parametrize("packed", ["linear", "expert_param"])
def test_streamed_merge_falls_back_for_packed_gguf_blocks(packed):
    from unsloth_zoo.cpu import loader
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(_tiny_llama(), LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    assert loader._stream_merge_source(model) is not None
    mlp = model.get_base_model().model.layers[0].mlp
    if packed == "linear":
        mlp.down_proj.register_buffer("weight_packed", torch.zeros(4, dtype = torch.uint8))
    else:
        blocks = torch.nn.Parameter(torch.zeros(4, dtype = torch.uint8), requires_grad = False)
        blocks.packed_format = "gguf"
        mlp.register_parameter("experts_packed", blocks)
    assert loader._stream_merge_source(model) is None


@pytest.mark.parametrize("first, second", [(None, "1MB"), ("1MB", None)])
def test_copying_merge_drops_the_previous_layout(tmp_path, first, second):
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.cpu import loader
    model = get_peft_model(_tiny_model(), LoraConfig(r = 4, target_modules = ["q_proj"], modules_to_save = ["lm_head"]))
    assert loader._stream_merge_source(model) is None
    shard = lambda size: {"max_shard_size": size} if size else {}
    out, ref = tmp_path / "out", tmp_path / "ref"
    out.mkdir()
    (out / "notes.txt").write_text("kept")
    loader.save_pretrained_merged(model, str(out), save_method = "merged_16bit", **shard(first))
    with torch.no_grad():
        model.base_model.model.lm_head.modules_to_save["default"].weight.add_(1.0)
    loader.save_pretrained_merged(model, str(out), save_method = "merged_16bit", **shard(second))
    loader.save_pretrained_merged(model, str(ref), save_method = "merged_16bit", **shard(second))
    weights = lambda d: sorted(f for f in os.listdir(d) if f.startswith("model"))
    assert weights(out) == weights(ref), (weights(out), weights(ref))
    assert (out / "notes.txt").read_text() == "kept"
    tensors, _ = _read_checkpoint(out)
    expected, _ = _read_checkpoint(ref)
    assert set(tensors) == set(expected) and all(torch.equal(tensors[k], expected[k]) for k in expected)


def test_save_merged_refuses_unknown_method(tmp_path):
    from unsloth_zoo.cpu import loader
    with pytest.raises(ValueError, match = "merged_32bit"):
        loader._save_merged(_tiny_llama(), str(tmp_path / "x"), "merged_32bit")
    assert not (tmp_path / "x").exists()


@pytest.mark.parametrize("mode", ["auto", "nearest"])
@pytest.mark.parametrize("stream", [True, False])
def test_a_light_lora_survives_the_16bit_save(tmp_path, monkeypatch, stream, mode):
    """An update below half a bfloat16 step was rounded away (57% of it was left at 0.1% of the weight)."""
    from peft.tuners.lora import LoraLayer
    from safetensors.torch import load_file
    from unsloth_zoo.cpu import loader

    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", mode)
    if not stream:
        monkeypatch.setattr(loader, "_stream_merged_save", lambda *args, **kwargs: False)
    model = _lora_llama(vocab = 512, hidden = 256).to(torch.bfloat16)
    want = {}
    with torch.no_grad():
        for name, module in model.get_base_model().named_modules():
            if isinstance(module, LoraLayer):
                base, B, A = module.get_base_layer().weight.float(), module.lora_B["default"].weight, module.lora_A["default"].weight
                B.normal_()
                B *= 1e-3 * base.norm() / (B.float() @ A.float() * module.scaling["default"]).norm()
                want[f"{name}.weight"] = base, B.float() @ A.float() * module.scaling["default"]
    live = {k: v.clone() for k, v in model.state_dict().items()}
    files = []
    for folder in ("a", "b"):
        loader.save_pretrained_merged(model, str(tmp_path / folder), save_method = "merged_16bit")
        files.append(load_file(tmp_path / folder / "model.safetensors"))
    assert all(torch.equal(files[0][k], files[1][k]) for k in files[0])
    assert all(torch.equal(v, live[k]) for k, v in model.state_dict().items())
    assert want
    for name, tensor in files[0].items():
        assert tensor.dtype == torch.bfloat16
        if name in want:
            base, delta = want[name]
            share = float(((tensor.float() - base) * delta).sum() / delta.square().sum())
            assert share < 0.8 if mode == "nearest" else 0.9 < share < 1.1, (name, share)


def test_a_bf16_gguf_gets_the_rounded_merge(tmp_path):
    """`grid`: the converter's cast to bfloat16 leaves the merged weights alone, so they are written in it. A bias with a
    LoRA is not rounded and stays float32, as the converter keeps 1-D tensors."""
    from safetensors.torch import load_file
    from unsloth_zoo.cpu import loader

    model = _lora_llama(vocab = 512, hidden = 256).to(torch.bfloat16)
    loader._save_merged(model, str(tmp_path / "16bit"), "merged_16bit")
    loader._save_merged(model, str(tmp_path / "gguf"), "merged_float32", grid = torch.bfloat16)
    plain, staged = (load_file(tmp_path / d / "model.safetensors") for d in ("16bit", "gguf"))
    assert set(plain) == set(staged)
    for name, tensor in staged.items():
        assert tensor.dtype == torch.bfloat16 and torch.equal(tensor, plain[name]), name


@pytest.mark.parametrize("base", ["bf16", "bf16 values in float32", "float32"])
def test_16bit_staging_holds_the_values_of_a_float32_one(tmp_path, monkeypatch, base):
    """The copying path writes everything in float32: the values must be the same, whatever the file's dtype."""
    from safetensors.torch import load_file
    from unsloth_zoo.cpu import loader

    model = _lora_llama(torch.float32 if base == "float32" else torch.bfloat16, vocab = 512, hidden = 256)
    model = model.float() if base != "bf16" else model  # a CPU without bf16 holds a 16-bit checkpoint like this
    loader._save_merged(model, str(tmp_path / "small"), "merged_float32", grid = torch.bfloat16)
    stream = loader._stream_merged_save
    monkeypatch.setattr(loader, "_stream_merged_save", lambda *args, **kwargs: False)
    loader._save_merged(model, str(tmp_path / "copy"), "merged_float32", grid = torch.bfloat16)
    small, copy = (load_file(tmp_path / d / "model.safetensors") for d in ("small", "copy"))
    assert set(small) == set(copy) and all(t.dtype == torch.float32 for t in copy.values())
    assert all(torch.equal(small[name].float(), copy[name]) for name in copy)
    lora = [n for n in small if n.endswith(("q_proj.weight", "v_proj.weight", "down_proj.weight"))]
    assert lora and all(small[n].dtype == torch.bfloat16 for n in lora)
    # A float32 model's other tensors are not on the grid: a 1-D one would lose bits in the GGUF.
    others = [t.dtype for n, t in small.items() if n not in lora and not n.endswith("norm.weight")]  # norms are ones
    assert others and set(others) == {torch.float32 if base == "float32" else torch.bfloat16}
    monkeypatch.setattr(loader, "_stream_merged_save", stream)
    loader._save_merged(model, str(tmp_path / "f16"), "merged_float32")
    assert all(t.dtype == torch.float32 for t in load_file(tmp_path / "f16" / "model.safetensors").values())


def _light_lora(kind):
    import transformers
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    sizes = dict(hidden_size = 256, intermediate_size = 512, num_hidden_layers = 1, num_attention_heads = 4,
                 num_key_value_heads = 2, vocab_size = 512)
    options = dict(r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], init_lora_weights = False)
    if kind == "experts":
        model = transformers.Qwen3MoeForCausalLM(transformers.Qwen3MoeConfig(
            moe_intermediate_size = 128, num_experts = 4, num_experts_per_tok = 2, **sizes))
        names = sorted(".".join(n.split(".")[-3:]) for n, p in model.named_parameters() if ".experts." in n and p.ndim == 3)
        if len(names) < 2:
            pytest.skip("this transformers keeps one linear per expert")
        options["target_parameters"] = names
    else:
        model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
            tie_word_embeddings = kind == "tied", attention_bias = kind == "bias", **sizes))
        if kind == "tied":
            options["target_modules"] = ["embed_tokens", "lm_head"]
        options["lora_bias"] = kind == "bias"
    model = model.to(torch.bfloat16)
    base = {n: p.detach().float() for n, p in model.named_parameters()}
    model = get_peft_model(model, LoraConfig(**options))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name or "lora_embedding_B" in name:
                param *= 1e-3
    if kind == "merged":
        model.base_model.merge_adapter()
    return model, base


@pytest.mark.parametrize("grid", [None, torch.bfloat16])
@pytest.mark.parametrize("kind", ["plain", "bias", "tied", "merged", "experts"])
def test_the_copying_path_keeps_a_light_lora_and_the_live_model(kind, grid):
    import copy
    from peft.tuners.lora import LoraLayer
    from unsloth_zoo.cpu import loader

    model, base = _light_lora(kind)
    exact = dict(copy.deepcopy(model).float().merge_and_unload().named_parameters())
    live = {k: v.clone() for k, v in model.state_dict().items()}
    flags = [list(m.merged_adapters) for m in model.modules() if isinstance(m, LoraLayer)]
    merged, _ = loader._merged_copy(model, "merged_float32" if grid else "merged_16bit", grid)
    checked = 0
    for name, tensor in merged.named_parameters():
        assert tensor.dtype == (torch.float32 if grid else torch.bfloat16), name
        delta = exact[name] - base[name]
        if tensor.ndim < 2 or not delta.any():
            continue
        checked += 1
        assert torch.equal(tensor.float(), tensor.to(torch.bfloat16).float()), name
        share = float(((tensor.float() - base[name]) * delta).sum() / delta.square().sum())
        assert 0.9 < share < 1.1, (name, share)
    assert checked
    assert all(torch.equal(v, live[k]) for k, v in model.state_dict().items())
    assert flags == [list(m.merged_adapters) for m in model.modules() if isinstance(m, LoraLayer)]


def test_a_light_embedding_lora_survives_the_block_writer():
    import io
    from peft import LoraConfig, get_peft_model
    from unsloth_zoo.cpu import loader

    torch.manual_seed(0)
    model = _tiny_llama().to(torch.bfloat16)
    base = model.get_input_embeddings().weight.detach().float()
    model = get_peft_model(model, LoraConfig(r = 4, target_modules = ["embed_tokens"], init_lora_weights = False))
    layer = model.get_input_embeddings()
    with torch.no_grad():
        layer.lora_embedding_B["default"].mul_(4e-6)
        delta = layer.get_delta_weight("default").float()
    kept = {}
    for rounded in (torch.bfloat16, torch.float32):
        out = io.BytesIO()
        loader._EmbeddingLoraSource(layer, rounded, "embed.weight").write_blocks(out, base.shape, torch.bfloat16)
        saved = torch.frombuffer(bytearray(out.getvalue()), dtype = torch.bfloat16).view(base.shape).float()
        kept[rounded] = float(((saved - base) * delta).sum() / delta.square().sum())
    assert 0.9 < kept[torch.bfloat16] < 1.1 and kept[torch.float32] < 0.8, kept


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """transformers' upload, stopped before the Hub: the files of each push land in tmp_path / <n>."""
    import shutil
    from types import SimpleNamespace
    from transformers.utils import hub as hf_hub
    pushed = []

    def upload(self, folder, repo_id, *args, **kwargs):
        target = tmp_path / f"push{len(pushed)}"
        shutil.copytree(folder, target)
        pushed.append((target, repo_id, kwargs.get("revision")))
        return SimpleNamespace(pr_revision = None, repo_url = SimpleNamespace(repo_id = repo_id))
    created = []
    create = lambda repo_id, **kwargs: created.append(repo_id) or SimpleNamespace(repo_id = repo_id)
    monkeypatch.setattr(hf_hub.PushToHubMixin, "_upload_modified_files", upload)
    if hasattr(hf_hub, "create_repo"):
        monkeypatch.setattr(hf_hub, "create_repo", create)
    if hasattr(hf_hub, "hf_api"):
        monkeypatch.setattr(hf_hub, "hf_api", lambda *a, **k: SimpleNamespace(create_repo = create))
    monkeypatch.setattr(hf_hub, "create_and_tag_model_card", lambda *a, **k: SimpleNamespace(save = lambda path: None))
    monkeypatch.chdir(tmp_path)
    pushed.append(created)
    return pushed


@pytest.mark.parametrize("dtype", [None, "float32"])
@pytest.mark.parametrize("base", [torch.bfloat16, torch.float32])
def test_a_merged_push_uploads_the_same_files_without_copying_the_model(hub, monkeypatch, tmp_path, base, dtype):
    import copy
    from unsloth_zoo.cpu import loader
    model = _lora_llama(base)
    method = "merged_float32" if dtype else "merged_16bit"
    loader._merged_copy(model, method)[0].save_pretrained(tmp_path / "before")
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    copies, deepcopy = [], copy.deepcopy
    monkeypatch.setattr(copy, "deepcopy", lambda x, *a: (copies.append(x) if isinstance(x, torch.nn.Module) else None) or deepcopy(x, *a))
    loader.push_to_hub_merged(model, "user/repo", revision = "branch", **({"dtype": dtype} if dtype else {}))
    (folder, repo, revision), = hub[1:]
    assert not copies and (repo, revision) == ("user/repo", "branch")
    want = {f.name: f.read_bytes() for f in (tmp_path / "before").iterdir()}
    assert {f.name: f.read_bytes() for f in folder.iterdir()} == want
    assert "save_pretrained" not in vars(model.get_base_model())
    assert all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())


def test_a_push_through_the_folder_the_model_was_loaded_from(tmp_path):
    """transformers 4.x saves into ./<repo name> when it exists, even if the live model is mapped from its files."""
    from safetensors import safe_open
    from unsloth_zoo.cpu import loader, ops
    folder = tmp_path / "repo"
    model = _lora_llama(torch.bfloat16)
    base = model.get_base_model()
    base.config.save_pretrained(folder)
    file = folder / "model-00001-of-00002.safetensors"
    from safetensors.torch import save_file
    table = base.get_input_embeddings()
    table = getattr(table, "base_layer", table)
    save_file({"table": table.weight.detach().clone()}, file)
    with safe_open(file, "pt") as f:
        table.weight.data = f.get_tensor("table")
    ops._MAPPED_TABLES[table] = os.path.realpath(file)
    want = table.weight.detach().clone()
    file.chmod(0o600)
    with loader._pushes_merged(model, "merged_16bit") as pushed:
        pushed.save_pretrained(str(folder))
    assert table not in ops._MAPPED_TABLES and torch.equal(table.weight, want)
    assert sorted(f.name for f in folder.glob("*.safetensors*")) == ["model.safetensors"]
    assert os.name == "nt" or (folder / "model.safetensors").stat().st_mode & 0o777 == 0o600


def test_a_model_that_cannot_stream_is_pushed_from_a_copy(hub, monkeypatch, tmp_path):
    from unsloth_zoo.cpu import loader
    monkeypatch.setattr(loader, "_stream_merged_save", lambda *args, **kwargs: False)
    model = _lora_llama(torch.bfloat16)
    loader.save_pretrained_merged(model, str(tmp_path / "saved"))
    loader.push_to_hub_merged(model, "user/repo")
    assert (hub[1][0] / "model.safetensors").read_bytes() == (tmp_path / "saved" / "model.safetensors").read_bytes()


def test_a_refused_merge_leaves_no_repo_on_the_hub(hub, monkeypatch):
    from unsloth_zoo.cpu import loader

    def refuse(*args, **kwargs):
        raise NotImplementedError("4-bit")
    monkeypatch.setattr(loader, "_stream_merged_save", refuse)
    with pytest.raises(NotImplementedError):
        loader.push_to_hub_merged(_lora_llama(), "user/repo")
    assert hub == [[]]


@pytest.mark.parametrize("export", ["save", "push", "push of a model with its own save", "gguf"])
def test_every_merged_export_frees_the_rollout_packs_first(monkeypatch, tmp_path, export):
    """They stay after train(), so that a second train() need not pack again, but not beside an export."""
    from unsloth_zoo.cpu import dense_decode, fp16_decode, loader, onednn_decode
    model = _lora_llama(torch.bfloat16)
    base = model.get_base_model()
    layer = base.model.layers[0].mlp.down_proj.get_base_layer()
    kinds = dense_decode._KEPT, fp16_decode._PACKS, onednn_decode._PACKS
    for packs in kinds:
        packs[layer] = (None, torch.bfloat16, object())
    loader.save_pretrained_merged(model, str(tmp_path / "lora"), save_method = "lora")
    assert all(layer in packs for packs in kinds)

    class Stop(Exception):
        pass

    def merge(*args, **kwargs):
        raise Stop(*[layer in packs for packs in kinds])
    monkeypatch.setattr(loader, "_stream_merged_save", merge)
    monkeypatch.setattr(loader, "_merged_copy", merge)
    if export == "push of a model with its own save":
        base.save_pretrained = lambda *args, **kwargs: None
    run = {"save": lambda: loader.save_pretrained_merged(model, str(tmp_path / "x")),
           "gguf": lambda: loader.save_pretrained_gguf(model, str(tmp_path / "x"), quantization_method = "q4_k_m")}
    with pytest.raises(Stop) as stop:
        run.get(export, lambda: loader.push_to_hub_merged(model, "user/repo"))()
    assert stop.value.args == (False, False, False)
