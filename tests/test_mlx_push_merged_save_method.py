# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""model.push_to_hub_merged on Apple Silicon takes save_method as on CUDA. Real mlx, a stand-in Hub."""

import json
import shutil
import sys
import types

import pytest

from mlx_simulation import mlx_is_simulated

mx = pytest.importorskip("mlx.core")
if mlx_is_simulated():
    pytest.skip(reason = "Needs native MLX, not the torch shim", allow_module_level = True)
import huggingface_hub
from mlx.utils import tree_flatten, tree_unflatten

from unsloth_zoo.mlx import utils
from unsloth_zoo.mlx.loader import FastMLXModel

CONFIG = dict(
    model_type = "llama", architectures = ["LlamaForCausalLM"], hidden_size = 64, num_hidden_layers = 2, intermediate_size = 128,
    num_attention_heads = 4, num_key_value_heads = 2, rms_norm_eps = 1e-6, vocab_size = 128, tie_word_embeddings = False,
    max_position_embeddings = 128, torch_dtype = "bfloat16",
)


@pytest.fixture
def base(tmp_path):
    from mlx_lm.models import llama
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    mx.random.seed(3407)
    folder = tmp_path / "base"
    folder.mkdir()
    PreTrainedTokenizerFast(
        tokenizer_object = Tokenizer(models.WordLevel({f"t{i}": i for i in range(128)}, unk_token = "t0")), unk_token = "t0", eos_token = "t1",
    ).save_pretrained(folder)
    (folder / "config.json").write_text(json.dumps(CONFIG), encoding = "utf-8")
    weights = {k: v.astype(mx.bfloat16) for k, v in tree_flatten(llama.Model(llama.ModelArgs.from_dict(CONFIG)).parameters())}
    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    return folder


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Copies what the upload would send to tmp_path / "hub"."""
    sent = tmp_path / "hub"

    class Api:
        def __init__(self, token = None):
            self.token = token

        def create_repo(self, repo_id, **kwargs):
            return types.SimpleNamespace(repo_id = repo_id)

        def upload_large_folder(self, folder_path, allow_patterns = None, ignore_patterns = None, **kwargs):
            from huggingface_hub.utils import filter_repo_objects
            from pathlib import Path
            shutil.rmtree(sent, ignore_errors = True)
            names = [p.relative_to(folder_path).as_posix() for p in Path(folder_path).rglob("*") if p.is_file()]
            for name in filter_repo_objects(names, allow_patterns = allow_patterns, ignore_patterns = ignore_patterns):
                (sent / name).parent.mkdir(parents = True, exist_ok = True)
                shutil.copy(f"{folder_path}/{name}", sent / name)

        def upload_folder(self, commit_message = None, commit_description = None, create_pr = None, **kwargs):
            self.upload_large_folder(**kwargs)

        def list_repo_files(self, *args, **kwargs):
            return []

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr("unsloth_zoo.hub_card.prepare_mlx_card", lambda *args: False)
    monkeypatch.setattr("unsloth_zoo.mlx.push_files.remove_stale_remote_files", lambda *args, **kwargs: None)
    monkeypatch.chdir(tmp_path)
    return sent


def _model(base, load_in_4bit = True, lora = True):
    model, tokenizer = FastMLXModel.from_pretrained(str(base), max_seq_length = 64, load_in_4bit = load_in_4bit)
    if lora:
        model = FastMLXModel.get_peft_model(model, r = 4, lora_alpha = 8, target_modules = ["q_proj", "up_proj"], use_gradient_checkpointing = False)
        model.update(tree_unflatten(
            [(k, mx.random.normal(v.shape) * 0.1) for k, v in tree_flatten(model.trainable_parameters()) if k.endswith("lora_b")]))
    return model, tokenizer


def _logits(model):
    return mx.array(model(mx.array([[3, 17, 42, 9, 7, 21]]))).astype(mx.float32)


def _sent_16bit(hub, model):
    from transformers import AutoModelForCausalLM

    assert "quantization" not in json.loads((hub / "config.json").read_text())
    assert not (hub / "adapter_config.json").exists()
    _, info = AutoModelForCausalLM.from_pretrained(hub, output_loading_info = True)
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
    again, _ = _model(hub, load_in_4bit = False, lora = False)
    assert mx.abs(_logits(again) - _logits(model)).max().item() < 0.1


def _sent_4bit(hub, model):
    assert json.loads((hub / "config.json").read_text())["quantization"]["bits"] == 4
    assert any(name.endswith(".scales") for name in mx.load(str(hub / "model.safetensors")))


@pytest.mark.parametrize("args, kwargs, check", [
    ((), {}, _sent_16bit),
    ((None,), {}, _sent_16bit),
    ((), {"save_method": "merged_16bit", "max_shard_size": "5GB", "safe_serialization": True}, _sent_16bit),
    (("merged_16bit",), {}, _sent_16bit),
    ((), {"save_method": "merged_4bit"}, _sent_4bit),
    (("merged_4bit",), {}, _sent_4bit),
    (("merged_4bit_forced",), {}, _sent_4bit),
], ids = ["default", "none_by_position", "16bit", "16bit_by_position", "4bit", "4bit_by_position", "4bit_forced"])
def test_a_4bit_model_goes_up_in_the_format_asked_for(base, hub, args, kwargs, check):
    model, tokenizer = _model(base)
    if len(kwargs) > 1:
        with pytest.warns(UserWarning, match = "max_shard_size"):
            model.push_to_hub_merged("me/model", tokenizer, *args, **kwargs)
    else:
        model.push_to_hub_merged("me/model", tokenizer, *args, **kwargs)
    check(hub, model)


def test_a_16bit_model_can_go_up_in_4bit(base, hub):
    model, tokenizer = _model(base, load_in_4bit = False)
    model.push_to_hub_merged("me/model", tokenizer, "merged_4bit")
    _sent_4bit(hub, model)


@pytest.mark.parametrize("folder", [None, "mine"])
def test_only_the_adapter_goes_up_for_lora(base, hub, tmp_path, folder):
    model, tokenizer = _model(base)
    model.push_to_hub_merged("me/model", tokenizer, save_method = "lora", save_directory = folder)
    assert (hub / "adapters.safetensors").is_file() and (hub / "adapter_config.json").is_file()
    assert not list(hub.glob("model*.safetensors"))
    assert not (tmp_path / "me").exists() and (folder is None or (tmp_path / folder / "adapters.safetensors").is_file())


def test_the_adapter_goes_up_in_the_peft_format_when_asked(base, hub, recwarn):
    model, tokenizer = _model(base)
    model.push_to_hub_merged("me/model", tokenizer, save_method = "lora", adapter_format = "peft")
    assert (hub / "adapter_model.safetensors").is_file() and not (hub / "adapters.safetensors").exists()
    assert json.loads((hub / "adapter_config.json").read_text())["peft_type"] == "LORA"
    assert not [w for w in recwarn if "adapter_format" in str(w.message)]
    shutil.rmtree(hub)
    with pytest.raises(ValueError, match = "adapter_format"):
        model.push_to_hub_merged("me/model", tokenizer, adapter_format = "bogus")
    assert not hub.exists()
    with pytest.warns(UserWarning, match = "no effect"):
        model.push_to_hub_merged("me/model", tokenizer, adapter_format = "peft")
    _sent_16bit(hub, model)


def test_a_folder_by_position_still_works_and_is_used_again(base, hub, tmp_path):
    model, tokenizer = _model(base)
    model.push_to_hub_merged("me/model", tokenizer, "merged_model")
    assert (tmp_path / "merged_model" / "model.safetensors").is_file() and not (tmp_path / "me").exists()
    _sent_16bit(hub, model)
    before = (tmp_path / "merged_model" / "model.safetensors").stat().st_mtime_ns
    model.push_to_hub_merged("me/model", tokenizer, tmp_path / "merged_model")
    model.push_to_hub_merged("me/model", tokenizer, "merged_16bit", "merged_model")
    assert (tmp_path / "merged_model" / "model.safetensors").stat().st_mtime_ns == before
    # Another format than the folder holds is saved again.
    model.push_to_hub_merged("me/model", tokenizer, "merged_4bit", save_directory = "merged_model")
    _sent_4bit(hub, model)
    model.push_to_hub_merged("me/model", tokenizer, save_directory = "merged_model")
    _sent_4bit(hub, model)


def test_a_method_name_wins_over_a_folder_of_that_name_and_says_so(base, hub, tmp_path, capsys):
    model, tokenizer = _model(base)
    model.push_to_hub_merged("me/model", tokenizer, "merged_4bit")
    assert "taken as save_method" not in capsys.readouterr().out
    (tmp_path / "merged_4bit").mkdir()
    model.push_to_hub_merged("me/model", tokenizer, "merged_4bit")
    assert capsys.readouterr().out.count("'merged_4bit' is taken as save_method") == 1
    _sent_4bit(hub, model)
    assert not list((tmp_path / "merged_4bit").iterdir())
    # A path is always a folder.
    model.push_to_hub_merged("me/model", tokenizer, tmp_path / "merged_4bit")
    _sent_16bit(hub, model)
    assert (tmp_path / "merged_4bit" / "model.safetensors").is_file()


def test_what_a_mac_cannot_do_is_refused_before_the_merge(base, hub, tmp_path):
    model, tokenizer = _model(base)
    for args, kwargs in [(("fp8",), {}), ((), {"save_method": "mxfp4"}), ((), {"save_method": "merged"})]:
        with pytest.raises(ValueError, match = "Unknown save_method"):
            model.push_to_hub_merged("me/model", tokenizer, *args, **kwargs)
    with pytest.raises(TypeError, match = "positional"):
        model.push_to_hub_merged("me/model", tokenizer, "merged_16bit", "folder", "more")
    assert not hub.exists() and not (tmp_path / "me").exists()


def test_save_pretrained_merged_merges_and_save_pretrained_keeps_the_adapter(base, tmp_path, capsys):
    model, tokenizer = _model(base)
    model.save_pretrained_merged(str(tmp_path / "merged"), tokenizer)
    assert capsys.readouterr().out.count("For the adapter alone") == 1
    _sent_16bit(tmp_path / "merged", model)
    model.save_pretrained_merged(str(tmp_path / "four"), tokenizer, "merged_4bit")
    _sent_4bit(tmp_path / "four", model)
    model.save_pretrained(str(tmp_path / "lora"))
    assert "For the adapter alone" not in capsys.readouterr().out
    assert (tmp_path / "lora" / "adapters.safetensors").is_file() and not (tmp_path / "lora" / "model.safetensors").exists()


def test_the_size_is_said_and_a_full_disk_stops_before_writing(base, hub, tmp_path, monkeypatch, capsys):
    model, tokenizer = _model(base)
    before = _logits(model)
    real = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(utils.shutil, "disk_usage", lambda path: real._replace(free = 1000))
    monkeypatch.setattr(utils, "_mac_free_with_purgeable", lambda path: 0)
    with pytest.raises(RuntimeError, match = "Not enough disk space"):
        model.push_to_hub_merged("me/model", tokenizer)
    out = capsys.readouterr().out
    assert "Merging to 16 bit" in out and "GB of weights" in out
    assert not hub.exists() and not list((tmp_path / "me" / "model").glob("*.safetensors"))
    assert mx.array_equal(_logits(model), before)
    monkeypatch.setenv("UNSLOTH_DISK_PREFLIGHT", "0")
    model.push_to_hub_merged("me/model", tokenizer)
    _sent_16bit(hub, model)
    # The space of a file that is replaced counts.
    monkeypatch.delenv("UNSLOTH_DISK_PREFLIGHT")
    model.push_to_hub_merged("me/model", tokenizer)
    # So does what macOS can clear.
    with pytest.raises(RuntimeError, match = "Not enough disk space"):
        model.save_pretrained_merged(str(tmp_path / "other"), tokenizer)
    monkeypatch.setattr(utils, "_mac_free_with_purgeable", lambda path: 10 ** 9)
    model.save_pretrained_merged(str(tmp_path / "other"), tokenizer)


@pytest.mark.skipif(sys.platform != "darwin", reason = "asks macOS")
def test_macos_says_how_much_it_can_clear(tmp_path):
    assert utils._mac_free_with_purgeable(tmp_path) >= 0.9 * shutil.disk_usage(tmp_path).free
    assert utils._mac_free_with_purgeable(tmp_path / "missing") == 0


def test_a_moe_model_from_a_bitsandbytes_repo_gets_its_own_names_back(base, tmp_path, monkeypatch, capsys):
    """The packed shapes of such a repo say nothing: the names come from the 16-bit copy it is loaded through."""
    from mlx_lm.models import qwen3_moe
    from transformers import AutoModelForCausalLM

    from unsloth_zoo.mlx import loader

    config = {
        **CONFIG, "model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"], "head_dim": 16, "num_experts": 4, "num_experts_per_tok": 2,
        "decoder_sparse_step": 1, "mlp_only_layers": [], "moe_intermediate_size": 64, "rope_theta": 10000.0, "norm_topk_prob": True,
    }
    dense = {}
    for name, value in tree_flatten(qwen3_moe.Model(qwen3_moe.ModelArgs.from_dict(config)).parameters()):
        value = value.astype(mx.bfloat16)
        dense.update({name.replace("switch_mlp", f"experts.{e}"): value[e] for e in range(4)} if ".switch_mlp." in name else {name: value})
    copy = tmp_path / "copy"
    shutil.copytree(base, copy)
    (copy / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(copy / "model.safetensors"), dense)
    packed = {"quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": True}}
    (base / "config.json").write_text(json.dumps({**config, **packed}))
    mx.save_safetensors(str(base / "model.safetensors"), {name: mx.zeros((4, 1), mx.uint8) for name in dense})
    monkeypatch.setattr(loader, "_dequantize_bnb_to_tempdir", lambda *args, **kwargs: str(copy))
    model, tokenizer = _model(base)
    assert not copy.exists()
    assert "_unsloth_base_shapes" not in model.state  # thousands of names, walked in every compiled step
    model.save_pretrained_merged(str(tmp_path / "merged"), tokenizer)
    assert "keeps MLX's tensor names" not in capsys.readouterr().out
    assert set(mx.load(str(tmp_path / "merged" / "model.safetensors"))) == set(dense)
    _, info = AutoModelForCausalLM.from_pretrained(tmp_path / "merged", output_loading_info = True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
