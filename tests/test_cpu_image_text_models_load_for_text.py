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

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

IDS = torch.arange(5, 37).view(2, 16)
VISION = dict(hidden_size = 32, intermediate_size = 32, num_attention_heads = 4)


def _qwen3_vl(transformers):
    text = dict(vocab_size = 256, hidden_size = 64, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
                num_key_value_heads = 2, head_dim = 16, max_position_embeddings = 128,
                rope_scaling = {"rope_type": "default", "mrope_section": [4, 2, 2], "mrope_interleaved": True})
    vision = dict(depth = 1, hidden_size = 32, intermediate_size = 32, num_heads = 4, out_hidden_size = 64, patch_size = 8,
                  num_position_embeddings = 16, deepstack_visual_indexes = [0])
    config = transformers.Qwen3VLConfig(text_config = text, vision_config = vision, image_token_id = 250,
                                        video_token_id = 251, vision_start_token_id = 252, vision_end_token_id = 253)
    return transformers.Qwen3VLForConditionalGeneration, config


def _minimax_m3(transformers):
    text = dict(vocab_size = 256, hidden_size = 64, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2,
                head_dim = 16, intermediate_size = 32, dense_intermediate_size = 32, shared_intermediate_size = 32,
                num_local_experts = 4, num_experts_per_tok = 2, rotary_dim = 16, mlp_layer_types = ["sparse"] * 2,
                max_position_embeddings = 256, rope_parameters = {"rope_theta": 10000.0, "rope_type": "default"},
                bos_token_id = 0, eos_token_id = 1)
    config = transformers.MiniMaxM3VLConfig(
        text_config = text, vision_config = dict(VISION, num_hidden_layers = 1, image_size = 56), image_token_index = 250,
        video_token_index = 251, projector_hidden_size = 32, merged_hidden_size = 128, tie_word_embeddings = False)
    return transformers.MiniMaxM3SparseForConditionalGeneration, config


MODELS = {"qwen3_vl": _qwen3_vl, "minimax_m3": _minimax_m3}


def _save(name, path):
    import transformers
    from tokenizers import Tokenizer, models
    needed = {"qwen3_vl": "Qwen3VLConfig", "minimax_m3": "MiniMaxM3VLConfig"}[name]
    if not hasattr(transformers, needed):
        pytest.skip(reason = f"this transformers has no {name}")
    cls, config = MODELS[name](transformers)
    torch.manual_seed(0)
    model = cls._from_config(config, dtype = torch.float32)
    model.save_pretrained(path)
    vocab = models.WordLevel({f"t{i}": i for i in range(256)}, unk_token = "t0")
    transformers.PreTrainedTokenizerFast(tokenizer_object = Tokenizer(vocab), unk_token = "t0", pad_token = "t2",
                                         eos_token = "t1").save_pretrained(path)
    return model


def _load(path, **kwargs):
    from unsloth_zoo.cpu.loader import FastCPUModel
    kwargs = {"load_in_4bit": False, "dtype": torch.float32, **kwargs}
    return FastCPUModel.from_pretrained(str(path), max_seq_length = 64, **kwargs)[0]


def _lora(model, targets = None, **kwargs):
    from unsloth_zoo.cpu.loader import FastCPUModel
    return FastCPUModel.get_peft_model(model, r = 4, target_modules = targets, use_gradient_checkpointing = False, **kwargs)


def _in_tower(name):
    return any(part in name for part in ("visual", "vision", "audio", "projector"))


def _logits(model):
    with torch.no_grad():
        return model(input_ids = IDS).logits.float()


@pytest.mark.parametrize("targets", [None, "all-linear", ["q_proj", "v_proj"]], ids = str)
@pytest.mark.parametrize("name", MODELS)
def test_loads_and_trains_on_text(tmp_path, name, targets):
    saved = _save(name, tmp_path)
    model = _load(tmp_path)
    assert type(model) is type(saved)
    torch.testing.assert_close(_logits(model.eval()), _logits(saved.eval()), rtol = 1e-4, atol = 1e-4)

    model = _lora(model, targets).train()
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and not [n for n in trainable if _in_tower(n)]
    optimizer = torch.optim.SGD(trainable.values(), lr = 1.0)
    first = model(input_ids = IDS, labels = IDS).loss
    first.backward()
    assert not [n for n, p in trainable.items() if p.grad is None and ".experts." not in n]
    optimizer.step()
    assert model(input_ids = IDS, labels = IDS).loss < first


@pytest.mark.parametrize("name", MODELS)
def test_full_finetuning_trains_only_the_text_model(tmp_path, name):
    _save(name, tmp_path)
    model = _load(tmp_path, full_finetuning = True).train()
    model(input_ids = IDS, labels = IDS).loss.backward()
    for n, p in model.named_parameters():
        assert p.requires_grad != _in_tower(n), n
        assert p.grad is not None or _in_tower(n) or ".experts." in n, n


def test_adapter_reloads(tmp_path):
    _save("qwen3_vl", tmp_path / "base")
    model = _lora(_load(tmp_path / "base")).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_B." in name:
                p.normal_(std = 0.05)
    model.save_pretrained(tmp_path / "adapter")
    torch.testing.assert_close(_logits(_load(tmp_path / "adapter").eval()), _logits(model), rtol = 1e-4, atol = 1e-4)


def test_merged_save_is_still_a_vision_model(tmp_path):
    from transformers import AutoModelForImageTextToText, Qwen2VLImageProcessorFast
    saved = _save("qwen3_vl", tmp_path / "base")
    Qwen2VLImageProcessorFast().save_pretrained(tmp_path / "base")
    model = _lora(_load(tmp_path / "base")).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_B." in name:
                p.normal_(std = 0.05)
    model.save_pretrained_merged(str(tmp_path / "merged"), None, dtype = torch.float32)
    merged = AutoModelForImageTextToText.from_pretrained(tmp_path / "merged").float().eval()
    assert type(merged) is type(saved)
    # transformers 4.x also writes the saved dtype into the vision config.
    vision = [{k: v for k, v in m.config.vision_config.to_dict().items() if k != "dtype"} for m in (merged, saved)]
    assert vision[0] == vision[1]
    before, after = dict(saved.named_parameters()), dict(merged.named_parameters())
    assert before.keys() == after.keys()
    assert all(torch.equal(after[n], p) for n, p in before.items() if _in_tower(n))
    torch.testing.assert_close(_logits(merged), _logits(model), rtol = 1e-4, atol = 1e-4)
    name = "preprocessor_config.json"
    assert (tmp_path / "merged" / name).read_text() == (tmp_path / "base" / name).read_text()


def test_hub_push_uploads_the_processor_files(tmp_path, monkeypatch):
    import huggingface_hub
    from transformers import Qwen2VLImageProcessorFast
    from unsloth_zoo.cpu import loader
    saved = _save("qwen3_vl", tmp_path)
    Qwen2VLImageProcessorFast().save_pretrained(tmp_path)
    model = _load(tmp_path)
    uploads = []

    class Api:
        def __init__(self, token = None):
            pass

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, revision = None):
            uploads.append((path_in_repo, repo_id, revision))

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(type(saved), "push_to_hub", lambda self, repo_id, **kwargs: None)
    loader.push_to_hub_merged(model, "user/repo", revision = "branch")
    assert uploads == [("preprocessor_config.json", "user/repo", "branch")]


def test_vision_layers_on_request(tmp_path):
    _save("qwen3_vl", tmp_path)
    model = _lora(_load(tmp_path), "all-linear", finetune_vision_layers = True)
    assert [n for n, p in model.named_parameters() if p.requires_grad and _in_tower(n)]


@pytest.mark.parametrize("shared", [0, 1])
def test_gemma4_vision_layers_off_keeps_lora_out_of_the_towers(shared):
    # The towers wrap their Linears (`q_proj.linear`), and without shared KV layers the text config is a proxy.
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4Config"):
        pytest.skip(reason = "this transformers has no gemma4")
    text = dict(vocab_size = 256, hidden_size = 32, intermediate_size = 32, num_hidden_layers = 3, num_attention_heads = 2,
                num_key_value_heads = 1, head_dim = 16, global_head_dim = 16, num_kv_shared_layers = shared,
                layer_types = ["full_attention"] * 3, hidden_size_per_layer_input = 8, vocab_size_per_layer_input = 256)
    vision = dict(hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2, head_dim = 16,
                  num_key_value_heads = 2, use_clipped_linears = True)
    audio = dict(hidden_size = 32, num_hidden_layers = 1, num_attention_heads = 2, output_proj_dims = 32)
    config = transformers.Gemma4Config(text_config = text, vision_config = vision, audio_config = audio)

    def targets(**kwargs):
        model = transformers.Gemma4ForConditionalGeneration._from_config(config, dtype = torch.float32)
        return [n for n, m in _lora(model, **kwargs).named_modules() if len(getattr(m, "lora_A", ()))]

    off = targets(finetune_vision_layers = False)
    assert off and not [n for n in off if _in_tower(n)]
    on = targets(finetune_vision_layers = True)
    assert all(any(tower in n for n in on) for tower in ("vision_tower", "audio_tower"))
    assert targets() == on


_LINEAR4BIT = """
import sys, torch
from unsloth_zoo.cpu.loader import FastCPUModel
model = FastCPUModel.from_pretrained(sys.argv[1], max_seq_length = 64, load_in_4bit = True, dtype = None)[0]
print("LINEAR4BIT", *[n for n, m in model.named_modules() if type(m).__name__ == "Linear4bit"])
"""


@pytest.mark.parametrize("name", MODELS)
def test_4bit_keeps_the_tower_in_full_precision(tmp_path, name):
    pytest.importorskip("bitsandbytes")
    from unsloth_zoo.cpu.runtime import cpu_bnb_4bit_supported
    if not cpu_bnb_4bit_supported():
        pytest.skip(reason = "bitsandbytes 4-bit does not run on this CPU")
    _save(name, tmp_path)
    # A fresh process: other tests import the GPU patches, which change how skip names match.
    env = {**os.environ, "UNSLOTH_CPU_LOAD_IN_4BIT": "1",
           "PYTHONPATH": os.pathsep.join([str(Path(__file__).parents[1]), os.environ.get("PYTHONPATH", "")])}
    run = subprocess.run([sys.executable, "-c", _LINEAR4BIT, str(tmp_path)], env = env, capture_output = True, text = True)
    assert run.returncode == 0, run.stderr
    quantized = next(line for line in run.stdout.splitlines() if line.startswith("LINEAR4BIT")).split()[1:]
    assert quantized and not [n for n in quantized if _in_tower(n)]


def test_a_config_without_any_class_still_raises(tmp_path):
    from transformers import CLIPVisionConfig, CLIPVisionModel
    CLIPVisionModel(CLIPVisionConfig(**VISION, num_hidden_layers = 1, image_size = 16, patch_size = 8)).save_pretrained(tmp_path)
    with pytest.raises(Exception, match = "Unrecognized configuration class"):
        _load(tmp_path)
