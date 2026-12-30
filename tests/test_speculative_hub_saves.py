# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import shutil
import types
from concurrent.futures import Future

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.glm4_moe")

import transformers.trainer as trainer_module
from datasets import Dataset
from transformers import Glm4MoeConfig, Glm4MoeForCausalLM, Trainer

from unsloth_zoo.speculative.capture import resolve_text_parts
from unsloth_zoo.speculative.dspark import UnslothDSparkTrainer
from unsloth_zoo.speculative.eagle3 import UnslothEagle3Trainer
from unsloth_zoo.speculative.mtp import build_mtp_head
from unsloth_zoo.speculative.stitch import load_saved_mtp_head
from unsloth_zoo.speculative.trainer import MTPDataCollator, MTPTrainingArguments, UnslothMTPTrainer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VOCAB = 97


def _target():
    torch.manual_seed(0)
    config = Glm4MoeConfig(
        vocab_size = VOCAB, hidden_size = 64, intermediate_size = 128, moe_intermediate_size = 32,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 16, num_hidden_layers = 2, n_routed_experts = 4,
        num_experts_per_tok = 2, n_shared_experts = 1, first_k_dense_replace = 1, num_nextn_predict_layers = 1,
        partial_rotary_factor = 0.5,
    )
    return Glm4MoeForCausalLM(config).to(DEVICE).eval()


def _hub(monkeypatch, tmp_path):
    """Keeps every upload as a folder; nothing goes to the Hub."""
    uploads = []

    def upload_folder(folder_path, ignore_patterns = (), path_in_repo = None, **kwargs):
        folder = tmp_path / f"hub-{len(uploads)}-{path_in_repo}"
        shutil.copytree(folder_path, folder, ignore = shutil.ignore_patterns(*ignore_patterns))
        uploads.append((path_in_repo, folder))
        done = Future()
        done.set_result(None)
        return done

    hub = types.SimpleNamespace(
        create_repo = lambda repo_id, **kwargs: types.SimpleNamespace(repo_id = repo_id), upload_folder = upload_folder,
    )
    # transformers 5 goes through hf_api(), 4 calls the two functions.
    if hasattr(trainer_module, "hf_api"):
        monkeypatch.setattr(trainer_module, "hf_api", lambda: hub)
    else:
        monkeypatch.setattr(trainer_module, "create_repo", hub.create_repo)
        monkeypatch.setattr(trainer_module, "upload_folder", upload_folder)
    return uploads


@pytest.mark.parametrize("hub_strategy", ["end", "every_save", "checkpoint", "all_checkpoints"])
def test_hub_saves_hold_the_trained_head(tmp_path, monkeypatch, hub_strategy):
    uploads = _hub(monkeypatch, tmp_path)
    target = _target()
    target.config._name_or_path = "user/base-model"
    gen = torch.Generator().manual_seed(1)
    rows = Dataset.from_list([{"input_ids": torch.randint(1, VOCAB, (12,), generator = gen).tolist()} for _ in range(8)])

    def trainer(steps):
        parts = resolve_text_parts(target)
        head = build_mtp_head(
            parts["config"], device = DEVICE, target_embed = parts["embed_tokens"].weight, target_lm_head = parts["lm_head"].weight,
        )
        args = MTPTrainingArguments(
            output_dir = str(tmp_path / "run"), per_device_train_batch_size = 2, max_steps = steps, learning_rate = 1e-2,
            report_to = "none", use_cpu = DEVICE == "cpu", mtp_num_steps = 2, save_strategy = "steps", save_steps = 1,
            push_to_hub = True, hub_model_id = "user/head", hub_strategy = hub_strategy,
        )
        return UnslothMTPTrainer(
            model = head, target_model = target, args = args, train_dataset = rows,
            data_collator = MTPDataCollator(pad_token_id = 0),
        )

    first = trainer(2)
    first.train()
    folders = {"checkpoint": ["last-checkpoint"] * 2, "all_checkpoints": ["checkpoint-1", "checkpoint-2"]}.get(hub_strategy)
    during = [] if hub_strategy == "end" else [None, None]
    if folders: during = [None, folders[0], None, folders[1]]
    assert [path for path, _ in uploads] == during
    first.push_to_hub()
    assert len(uploads) == len(during) + 1
    steps = [1, 1, 2, 2] if folders else [1, 2]
    for step, (path, upload) in zip([*steps[:len(during)], 2], uploads):
        saved = tmp_path / "run" / f"checkpoint-{step}"
        for name in ("mtp_head.safetensors", "mtp_head.json"):
            assert (upload / name).read_bytes() == (saved / name).read_bytes(), (step, path, name)
        assert (upload / "optimizer.pt").exists() == (path is not None)
    assert "user/base-model" in (uploads[-1][1] / "README.md").read_text(encoding = "utf-8")
    loaded, _ = load_saved_mtp_head(str(uploads[-1][1]))
    for name, value in first.model.state_dict().items():
        assert torch.equal(loaded[name], value.cpu()), name
    if folders:
        # Going on from the uploaded checkpoint gives the head of a run that was never stopped.
        whole, resumed = trainer(3), trainer(3)
        whole.train(resume_from_checkpoint = str(tmp_path / "run" / "checkpoint-2"))
        resumed.train(resume_from_checkpoint = str(uploads[3][1]))
        for name, value in whole.model.state_dict().items():
            assert torch.equal(resumed.model.state_dict()[name], value), name


@pytest.mark.parametrize("main_process, running, always, copied, passed", [
    (True, False, False, True, True), (True, True, False, False, False), (True, True, True, True, True),
    (False, False, False, False, True),
])
def test_hub_save_never_puts_a_new_head_beside_an_older_upload(
    tmp_path, monkeypatch, main_process, running, always, copied, passed
):
    (tmp_path / "run").mkdir()
    (tmp_path / "checkpoint").mkdir()
    (tmp_path / "checkpoint" / "mtp_head.safetensors").write_bytes(b"new")
    trainer, reached = UnslothMTPTrainer.__new__(UnslothMTPTrainer), []
    trainer.args = types.SimpleNamespace(hub_strategy = "every_save", hub_always_push = always, output_dir = str(tmp_path / "run"))
    trainer.is_world_process_zero = lambda: main_process
    if main_process:   # Trainer sets it on the main process only
        trainer.push_in_progress = types.SimpleNamespace(is_done = lambda: not running)
    monkeypatch.setattr(Trainer, "_push_from_checkpoint", lambda self, folder: reached.append(folder))
    trainer._push_from_checkpoint(str(tmp_path / "checkpoint"))
    assert (tmp_path / "run" / "mtp_head.safetensors").exists() == copied and bool(reached) == passed


@pytest.mark.parametrize("trainer_class", [UnslothMTPTrainer, UnslothEagle3Trainer, UnslothDSparkTrainer])
def test_only_the_saving_process_writes(tmp_path, trainer_class):
    trainer = trainer_class.__new__(trainer_class)
    trainer.args = types.SimpleNamespace(should_save = False, output_dir = str(tmp_path / "run"))
    trainer._save(str(tmp_path / "run"))
    assert not (tmp_path / "run").exists()
