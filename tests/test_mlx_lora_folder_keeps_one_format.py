# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A LoRA saved into a folder or Hub repo that holds a PEFT LoRA leaves one adapter there, the new one, and it loads."""

import json
import shutil
import types
from pathlib import Path

import pytest

from mlx_simulation import mlx_is_simulated

mx = pytest.importorskip("mlx.core")
if mlx_is_simulated():
    pytest.skip(reason = "Needs native MLX, not the torch shim", allow_module_level = True)
import huggingface_hub
from mlx.utils import tree_flatten, tree_unflatten

from unsloth_zoo.mlx.loader import FastMLXModel
from unsloth_zoo.mlx.peft_interop import detect_adapter_format

CONFIG = dict(
    model_type = "llama", architectures = ["LlamaForCausalLM"], hidden_size = 64, num_hidden_layers = 2, intermediate_size = 128,
    num_attention_heads = 4, num_key_value_heads = 2, rms_norm_eps = 1e-6, vocab_size = 128, tie_word_embeddings = False,
    max_position_embeddings = 128, torch_dtype = "float32",
)
TOKENS = [[3, 17, 42, 9, 7, 21]]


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
    weights = dict(tree_flatten(llama.Model(llama.ModelArgs.from_dict(CONFIG)).parameters()))
    mx.save_safetensors(str(folder / "model.safetensors"), weights, metadata = {"format": "pt"})
    return folder


def _load(folder):
    return FastMLXModel.from_pretrained(str(folder), max_seq_length = 64, load_in_4bit = False, dtype = "float32")


def _train(model):
    """Stands for a training: new LoRA weights."""
    model.update(tree_unflatten([
        (k, mx.random.normal(v.shape) * 0.1) for k, v in tree_flatten(model.trainable_parameters()) if "lora_" in k
    ]))


def _lora(base, **kwargs):
    model, tokenizer = _load(base)
    model = FastMLXModel.get_peft_model(model, **{**dict(
        r = 4, lora_alpha = 8, target_modules = ["q_proj", "up_proj"], use_gradient_checkpointing = False), **kwargs})
    _train(model)
    return model, tokenizer


def _logits(model):
    return mx.array(model(mx.array(TOKENS))).astype(mx.float32)


def _peft_logits(base, folder):
    peft, torch = pytest.importorskip("peft"), pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM

    model = peft.PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, dtype = torch.float32), folder)
    with torch.no_grad():
        return mx.array(model(torch.tensor(TOKENS)).logits.numpy())


def _same(a, b):
    return mx.abs(a - b).max().item() < 1e-3


@pytest.fixture
def old(base, tmp_path):
    """A folder with a PEFT LoRA, as CUDA writes it, and its logits."""
    model, _ = _lora(base)
    folder = tmp_path / "lora"
    model.save_lora_adapters(str(folder), adapter_format = "peft")
    assert detect_adapter_format(folder) == "peft" and _same(_peft_logits(base, folder), _logits(model))
    return folder, _logits(model)


def _trainer(model, tokenizer, output_dir, **kwargs):
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    args = MLXTrainingConfig(output_dir = str(output_dir), per_device_train_batch_size = 1, gradient_accumulation_steps = 1,
                             learning_rate = 0.05, logging_steps = 1, warmup_steps = 0, **{"max_steps": 2, **kwargs})
    return MLXTrainer(model = model, tokenizer = tokenizer, args = args,
                      train_dataset = [{"text": " ".join(f"t{i + j}" for j in range(2, 12))} for i in range(8)])


SAVES = {
    "save_pretrained": lambda model, tokenizer, folder: model.save_pretrained(str(folder)),
    "save_pretrained_merged": lambda model, tokenizer, folder: model.save_pretrained_merged(str(folder), tokenizer, save_method = "lora"),
    "save_lora_adapters": lambda model, tokenizer, folder: model.save_lora_adapters(str(folder)),
    "save_model": lambda model, tokenizer, folder: _trainer(model, tokenizer, folder).save_model(),
}


@pytest.mark.parametrize("save", SAVES)
def test_a_peft_folder_keeps_its_format(base, old, capsys, save):
    folder, before = old
    model, tokenizer = _load(folder)
    assert _same(_logits(model), before)
    _train(model)
    SAVES[save](model, tokenizer, folder)
    assert capsys.readouterr().out.count("in the PEFT format, because") == 1
    assert detect_adapter_format(folder) == "peft" and not list(folder.glob("*.tmp*"))
    assert not _same(_logits(model), before)
    assert _same(_logits(_load(folder)[0]), _logits(model)) and _same(_peft_logits(base, folder), _logits(model))


def _left_aside(folder, aside, before, base):
    assert detect_adapter_format(aside) == "peft" and _same(_peft_logits(base, aside), before)
    return detect_adapter_format(folder) == "mlx"


@pytest.mark.parametrize("save", SAVES)
def test_a_lora_that_peft_cannot_hold_is_still_saved(base, old, capsys, monkeypatch, save):
    import unsloth_zoo.mlx.peft_interop as interop

    def refuse(*args, **kwargs): raise ValueError("PEFT cannot hold this LoRA")
    monkeypatch.setattr(interop, "convert_mlx_dir_to_peft", refuse)
    folder, before = old
    model, tokenizer = _lora(base)
    SAVES[save](model, tokenizer, folder)
    out = capsys.readouterr().out
    assert "PEFT cannot hold this LoRA" in out and f"{folder / 'earlier_peft_adapter'}" in out
    assert _left_aside(folder, folder / "earlier_peft_adapter", before, base)
    assert _same(_logits(_load(folder)[0]), _logits(model))


def test_the_mlx_format_on_request_moves_the_peft_lora_aside(base, old):
    folder, before = old
    model, tokenizer = _lora(base)
    model.save_pretrained(str(folder), adapter_format = "mlx")
    assert _left_aside(folder, folder / "earlier_peft_adapter", before, base)
    _train(model)
    model.save_pretrained(str(folder))
    assert _same(_logits(_load(folder)[0]), _logits(model)) and not (folder / "earlier_peft_adapter_2").exists()


def test_a_folder_that_an_earlier_version_mixed_is_put_right(base, old, tmp_path):
    folder, _ = old
    model, _ = _lora(base)
    model.save_pretrained(str(tmp_path / "mlx"))
    for name in ("adapters.safetensors", "adapter_config.json"): shutil.copy(tmp_path / "mlx" / name, folder / name)
    with pytest.raises(ValueError, match = "contains both"):
        detect_adapter_format(folder)
    model.save_pretrained(str(folder))
    assert detect_adapter_format(folder) == "mlx" and _same(_logits(_load(folder)[0]), _logits(model))


def test_training_into_a_peft_folder_checkpoints_and_resumes(base, old):
    folder, before = old
    # The run on CUDA left a checkpoint for step 2, too.
    shutil.copytree(folder, folder.parent / "checkpoint-2")
    shutil.move(folder.parent / "checkpoint-2", folder / "checkpoint-2")
    model, tokenizer = _load(folder)
    _trainer(model, tokenizer, folder, save_steps = 2).train()
    assert detect_adapter_format(folder) == "peft" and not _same(_logits(model), before)
    assert _same(_logits(_load(folder)[0]), _logits(model)) and _same(_peft_logits(base, folder), _logits(model))
    step = folder / "checkpoint-2"
    assert _left_aside(step, step / "earlier_peft_adapter", before, base)
    assert _same(_logits(_load(step)[0]), _logits(model))

    again, tokenizer = _load(folder)
    trainer = _trainer(again, tokenizer, folder, max_steps = 4, save_steps = 2)
    trainer.train(resume_from_checkpoint = str(step))
    assert trainer.state.global_step == 4 and detect_adapter_format(folder / "checkpoint-4") == "mlx"
    assert _same(_logits(_load(folder)[0]), _logits(again)) and not _same(_logits(again), _logits(model))


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A Hub repo as the folder tmp_path / "hub": an upload copies the files that go up and deletes by delete_patterns."""
    repo = tmp_path / "hub"

    class Api:
        def __init__(self, token = None): pass

        def create_repo(self, repo_id, **kwargs): return types.SimpleNamespace(repo_id = repo_id)

        def list_repo_files(self, *args, **kwargs):
            if not repo.exists(): raise ValueError("404")
            return [path.name for path in repo.iterdir()]

        def upload_folder(self, folder_path, allow_patterns = None, delete_patterns = None, **kwargs):
            from huggingface_hub.utils import filter_repo_objects
            repo.mkdir(exist_ok = True)
            here = [path.name for path in repo.iterdir()]
            for name in filter_repo_objects(here, allow_patterns = delete_patterns) if delete_patterns else (): (repo / name).unlink()
            names = [path.name for path in Path(folder_path).iterdir() if path.is_file()]
            for name in filter_repo_objects(names, allow_patterns = allow_patterns): shutil.copy(Path(folder_path) / name, repo / name)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr("unsloth_zoo.hub_card.prepare_mlx_card", lambda *args: False)
    monkeypatch.chdir(tmp_path)
    return repo


PUSHES = {
    "push_to_hub": lambda model, tokenizer, **kwargs: model.push_to_hub("me/lora", **kwargs),
    "push_to_hub_merged": lambda model, tokenizer, **kwargs: model.push_to_hub_merged("me/lora", tokenizer, save_method = "lora", **kwargs),
    "save_pretrained": lambda model, tokenizer, **kwargs: model.save_pretrained("mine", push_to_hub = True, repo_id = "me/lora", **kwargs),
}


@pytest.mark.parametrize("push", PUSHES)
def test_a_hub_repo_holds_one_format(base, old, hub, push):
    model, tokenizer = _lora(base)
    PUSHES[push](model, tokenizer)
    assert detect_adapter_format(hub) == "mlx" and _same(_logits(_load(hub)[0]), _logits(model))
    shutil.rmtree(hub)
    shutil.rmtree("mine", ignore_errors = True)
    shutil.copytree(old[0], hub)
    _train(model)
    PUSHES[push](model, tokenizer)
    assert detect_adapter_format(hub) == "peft"
    assert _same(_logits(_load(hub)[0]), _logits(model)) and _same(_peft_logits(base, hub), _logits(model))
    _train(model)
    shutil.rmtree("mine", ignore_errors = True)
    PUSHES[push](model, tokenizer, adapter_format = "mlx")
    assert detect_adapter_format(hub) == "mlx" and _same(_logits(_load(hub)[0]), _logits(model))


def test_a_new_folder_is_saved_as_before(base, tmp_path, capsys):
    model, tokenizer = _lora(base)
    for name, save in SAVES.items():
        save(model, tokenizer, tmp_path / name)
        assert detect_adapter_format(tmp_path / name) == "mlx" and _same(_logits(_load(tmp_path / name)[0]), _logits(model))
    assert "PEFT" not in capsys.readouterr().out
