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

"""On real MLX: the reward model, its TRL preprocessing and pairwise loss, and the reward trainer."""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from mlx_simulation import mlx_is_simulated  # noqa: E402

if mlx_is_simulated():
    pytest.skip("needs real MLX", allow_module_level = True)

import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models import gpt2, gpt_neox, qwen3  # noqa: E402

from unsloth_zoo.mlx import reward  # noqa: E402
from unsloth_zoo.mlx.loader import linear_to_lora_layers  # noqa: E402
from unsloth_zoo.mlx.utils import mlx_training_patches_active  # noqa: E402
from unsloth_zoo.mlx.reward import (  # noqa: E402
    MLXRewardConfig, MLXRewardModel, MLXRewardTrainer, _sequence_ends, load_reward_model, prepare_reward_dataset, report_scalars, reward_loss,
)
from unsloth_zoo.mlx.trainer import SUPPORTED_MLX_OPTIMIZERS  # noqa: E402

PAD, EOS, VOCAB = 0, 1, 64


def _decoder(seed = 0, lora = True):
    mx.random.seed(seed)
    model = qwen3.Model(qwen3.ModelArgs(model_type = "qwen3", hidden_size = 32, num_hidden_layers = 2, intermediate_size = 64,
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16, rms_norm_eps = 1e-6, vocab_size = VOCAB,
        max_position_embeddings = 128, rope_theta = 10000.0, tie_word_embeddings = True))
    mx.eval(model.parameters())
    if lora:
        model.freeze()
        linear_to_lora_layers(model, 2, {"rank": 4, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj", "mlp.up_proj"]})
    return model


def _Tokenizer(pad = True):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({"<pad>": PAD, "<eos>": EOS, **{f"t{i}": i for i in range(2, VOCAB)}}, unk_token = "t2"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object = backend, eos_token = "<eos>", **({"pad_token": "<pad>"} if pad else {}))


def _hf_last_token(ids, pad):
    return (torch.arange(ids.shape[-1]) * (torch.tensor(np.array(ids)) != pad).to(torch.int32)).argmax(-1).numpy()


def test_reward_reads_the_token_transformers_reads():
    # Row 1 ends with a pad-equal token and holds one inside; row 2 is padding alone.
    ids = mx.array([[5, 6, 7, PAD], [5, PAD, 7, PAD], [PAD, PAD, PAD, PAD], [9, 9, 9, 9]])
    assert _sequence_ends(ids, PAD).tolist() == _hf_last_token(ids, PAD).tolist()
    model = MLXRewardModel(_decoder(), pad_token_id = PAD)
    hidden = model.hidden_states(ids).astype(mx.float32)
    expected = hidden[mx.arange(4), mx.array(_hf_last_token(ids, PAD))] @ model.score.weight.T
    assert np.allclose(np.array(model(ids)), np.array(expected), atol = 1e-5)
    gpt = gpt2.Model(gpt2.ModelArgs("gpt2", n_ctx = 16, n_embd = VOCAB, n_head = 2, n_layer = 1, n_positions = 16, layer_norm_epsilon = 1e-5, vocab_size = VOCAB))
    assert MLXRewardModel(gpt, pad_token_id = PAD)(ids).shape == (4, 1), "GPT-2 names its width n_embd, here equal to its vocabulary"
    neox = gpt_neox.Model(gpt_neox.ModelArgs("gpt_neox", 16, 8, 2, 1, 1e-5, VOCAB, 10000.0, 1.0))
    linear_to_lora_layers(neox, 1, {"rank": 2, "scale": 1.0, "dropout": 0.5, "keys": ["mlp.dense_h_to_4h", "attention.query_key_value"]})
    [setattr(m, "lora_b", mx.ones_like(m.lora_b)) for _, m in neox.named_modules() if hasattr(m, "lora_b")]  # dropout now bites
    (frozen := next(m for _, m in neox.named_modules() if isinstance(m, nn.Dropout))).eval()
    with pytest.raises(ValueError, match = "hidden states"):  # its hidden-state path ends at the logits
        MLXRewardModel(neox)
    assert neox.training and not frozen.training, "each module's mode is restored"


@pytest.mark.parametrize("margin, center", [(None, None), ([0.5, -1.0, 2.0], 0.01)])
def test_pairwise_loss_is_trls(margin, center):
    chosen, rejected = [0.3, -1.2, 2.0], [0.1, 0.5, -0.7]
    c, r = torch.tensor(chosen), torch.tensor(rejected)
    expected = -torch.nn.functional.logsigmoid(c - r - (0 if margin is None else torch.tensor(margin))).mean()
    expected = expected + (0 if center is None else center * torch.mean((c + r) ** 2))
    got = reward_loss(mx.array(chosen), mx.array(rejected), None if margin is None else mx.array(margin), center)
    assert got.item() == pytest.approx(expected.item(), rel = 1e-6)


def test_dataset_accepts_every_trl_tokenized_column_layout_and_drops_long_pairs():
    rows = [{"chosen_ids": [2, 3], "rejected_ids": [4]}, {"chosen_input_ids": [2, 3, 5], "rejected_input_ids": [4], "margin": 0.5},
            {"input_ids_chosen": [2], "input_ids_rejected": [4, 4, 4, 4]},
            {"input_ids_chosen": [PAD, PAD, 2, 3], "attention_mask_chosen": [0, 0, 1, 1], "input_ids_rejected": [5, 4, PAD, PAD], "attention_mask_rejected": [1, 1, 0, 0]}]
    assert prepare_reward_dataset(rows, _Tokenizer(), max_length = 3) == [
        {"chosen_ids": [2, 3], "rejected_ids": [4]}, {"chosen_ids": [2, 3, 5], "rejected_ids": [4], "margin": 0.5}, {"chosen_ids": [2, 3], "rejected_ids": [5, 4]}]
    # An eos_token override reaches chat templates that render eos_token.
    tokenizer = _Tokenizer()
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}{{ eos_token }}"
    chat = [{"chosen": [{"role": "user", "content": "t5"}], "rejected": [{"role": "user", "content": "t6"}],
             "tools": "[]", "chat_template_kwargs": {"tools": None}}]
    assert prepare_reward_dataset(chat, tokenizer, eos_token = "t9") == [{"chosen_ids": [5, 9], "rejected_ids": [6, 9]}]
    parts = [{side: [{"role": "user", "content": [{"type": "text", "text": chat[0][side][0]["content"]}]}] for side in ("chosen", "rejected")}]
    assert prepare_reward_dataset(parts, tokenizer, eos_token = "t9") == [{"chosen_ids": [5, 9], "rejected_ids": [6, 9]}]
    chat[0]["chat_template_kwargs"] = {"truncation": True, "max_length": 1}
    assert prepare_reward_dataset(chat, tokenizer, max_length = 1) == [{"chosen_ids": [5], "rejected_ids": [6]}]
    # Some processors hold the chat template that their tokenizer lacks.
    template, tokenizer.chat_template, chat[0]["chat_template_kwargs"] = tokenizer.chat_template, None, {}
    processor = SimpleNamespace(tokenizer = tokenizer, chat_template = template)
    processor.apply_chat_template = lambda messages, **kwargs: tokenizer.apply_chat_template(messages, chat_template = template, **kwargs)
    assert prepare_reward_dataset(chat, processor, eos_token = "t9") == [{"chosen_ids": [5, 9], "rejected_ids": [6, 9]}]
    chat[0]["chat_template_kwargs"] = {"truncation": True, "max_length": 1}
    assert prepare_reward_dataset(chat, processor, eos_token = "t9") == [{"chosen_ids": [5], "rejected_ids": [6]}]
    bare = SimpleNamespace(apply_chat_template = lambda messages, **kwargs: [len(messages)], convert_tokens_to_ids = None, eos_token = None)
    assert prepare_reward_dataset(chat, bare) == [{"chosen_ids": [1], "rejected_ids": [1]}], "a tokenizer need not expose its template"



def test_media_cannot_be_discarded():
    ids = dict(chosen_ids = [5], rejected_ids = [6])
    assert prepare_reward_dataset([dict(ids, prompt = [2, 3])], _Tokenizer()) == [ids]
    assert prepare_reward_dataset([dict(ids, chosen_mm_token_type_ids = [0])], _Tokenizer()) == [ids]
    with pytest.raises(ValueError, match = "token_type_ids"):
        prepare_reward_dataset([dict(ids, rejected_mm_token_type_ids = [0, 2])], _Tokenizer())
    with pytest.raises(ValueError, match = "pretokenized"):
        prepare_reward_dataset([dict(ids, prompt = dict(role = "user", content = [dict(type = "image", image = 1)]))], _Tokenizer())
    for key in ("image", "videos", "audio"):
        with pytest.raises(ValueError, match = "pretokenized"):
            prepare_reward_dataset([dict(_pairs(1, 0)[0], **{key: [1]})], _Tokenizer())
    with pytest.raises(ValueError, match = "multimodal"):
        prepare_reward_dataset([dict(prompt = "t2", chosen = "t3", rejected = "t4", images = [1])], _Tokenizer())
    for key in ("position_ids", "sound_clips", "cached_image_features"):
        with pytest.raises(ValueError, match = key):
            reward._collated_pairs(lambda _: {key: [1]}, _pairs(1, 0))
    assert reward.has_media({"video": np.zeros((4, 3, 64, 64))})
    frames = np.zeros((4, 3, 64, 64))
    assert reward._columns({"video": list(frames)}, "video")[0].shape == frames.shape
    with pytest.raises(ValueError, match = "media"):
        reward._collated_pairs(lambda _: {"images": [1]}, _pairs(1, 0))
    clip = [{"content": [{"type": "audio", "input_audio": [1]}]}]
    reward._place(clip, "audio", [], "user")
    with pytest.raises(ValueError, match = "placeholder"):
        reward._place(clip, "audio", [2], "user")
    descriptor = dict(path = "clip.mp4", video_start = 120, video_end = 121, nframes = 8)
    messages = [dict(role = "user", content = "t2")]
    reward._place(messages, "video", [descriptor], "user")
    assert messages[0]["content"][0] == dict(descriptor, type = "video", video = "clip.mp4")
    with pytest.raises(ValueError, match = "ambiguous"):
        reward.has_media({"audio": [1], "audios": [2]})


class _MediaProcessor:
    image_token = "t60"
    chat_template = "old"

    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.tokenizer.chat_template = ("{% for m in messages %}{% if m.content is string %}{{ m.content }} {% else %}"
                                        "{% for p in m.content %}{{ 't60' if p.type == 'image' else p.text }} {% endfor %}{% endif %}{% endfor %}")

    def __call__(self, text, images, **kwargs):
        ids = self.tokenizer(text[0].replace("t60", "t62 t60 t60 t60 t60 t63"))["input_ids"]
        pixels = np.concatenate([np.full((16, 3 * 2 * 14 * 14), im.getpixel((0, 0))[0] / 255) for im in images])
        return dict(input_ids = np.array([ids]), pixel_values = pixels.astype("float32"), image_grid_thw = np.array([[1, 4, 4]] * len(images)))


def test_media_pairs_follow_both_sides_and_their_own_pixels(tmp_path):
    from PIL import Image
    from peft import LoraConfig
    from test_mlx_vlm_mixed_media_metal import _qwen25

    mx.random.seed(5)
    model, _ = _qwen25()
    red, blue = (Image.new("RGB", (56, 56), color) for color in ("red", "blue"))
    assert reward._columns({"video": [red, blue]}, "video") == [[red, blue]]
    clips = ["first.mp4", "second.mp4"]
    assert reward._columns({"video": clips}, "video") == clips
    rows = [dict(prompt = "t2", chosen = "t3", rejected = "t3", chosen_image = a, rejected_image = b)
            for a, b in ((red, blue), (blue, red))]
    template = tmp_path / "custom.jinja"
    template.write_text("t6 " + _MediaProcessor().tokenizer.chat_template)
    config = MLXRewardConfig(output_dir = str(tmp_path), pad_to_multiple_of = 16, chat_template_path = str(template))
    trainer = MLXRewardTrainer(model, args = config, processing_class = _MediaProcessor(), train_dataset = rows,
                               peft_config = LoraConfig(r = 4, target_modules = ["qkv", "q_proj", "merger.mlp.0", "embed_tokens"]))
    assert any("embed_tokens.weight" in key for key, _ in tree_flatten(model.trainable_parameters()))
    assert [key for key, _ in reward.utils.iter_mlx_lora_modules(model) if "merger" in key] == ["vision_tower.merger.mlp.0"]
    step = trainer._step()
    batch = step.collate(trainer.train_dataset)
    assert batch["input_ids"].shape == (4, 16)
    assert trainer.processing_class.chat_template == template.read_text()
    assert np.array_equal(trainer.predict(trainer.train_dataset).predictions, trainer.predict(rows).predictions), "prepared rows keep their media"
    for content in batch["media"]:
        assert content["input_ids"][0, 0].item() == 6
        assert content["attention_mask"].tolist() == [[1] * 9 + [0] * 7]
    prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "t2"}]}]
    pair = dict(prompt = prompt, chosen = "t3", rejected = "t4")
    with pytest.raises(ValueError, match = "missing image"):
        trainer._prepare([pair])
    filled = trainer._prepare([dict(pair, image = red, chat_template_kwargs = {"add_generation_prompt": False}), dict(pair, image = blue)])
    assert filled[0]["chosen_ids"].count(60) == 4 and "image" not in prompt[0]["content"][0]
    assert not mx.array_equal(*(row["pixel_values"] for row in step.collate(filled)["media"][:2])).item()
    prompt[0]["content"].insert(0, {"type": "image"})
    both = trainer._prepare([dict(pair, images = [red, blue])])
    pixels = step.collate(both)["media"][0]["pixel_values"]
    assert pixels[0, 0].item() == 1 and pixels[-1, 0].item() == 0
    conversation = [dict(role = "user", content = "t2"), dict(role = "assistant", content = "t3"),
                    dict(role = "user", content = [dict(type = "image")]), dict(role = "assistant", content = "t4")]
    implicit = trainer._prepare([dict(chosen = conversation, rejected = conversation, image = red,
                                      chosen_image = red, rejected_image = blue)])
    assert implicit[0]["chosen_ids"].count(60) == implicit[0]["rejected_ids"].count(60) == 8
    assert implicit[0]["chosen_ids"][:4] == implicit[0]["rejected_ids"][:4] == [6, 2, 3, 62]
    assert [row["pixel_values"][:, 0].tolist() for row in step.collate(implicit)["media"]] == [
        [1] * 32, [1] * 16 + [0] * 16]
    _, (chosen, rejected) = step._loss(trainer.model, batch)
    assert abs((chosen[0] - chosen[1]).item()) > 1e-6
    assert mx.allclose(chosen, rejected[::-1]).item()
    _, grads = step(batch)
    assert any("vision_tower" in name and mx.abs(value).max().item() for name, value in tree_flatten(grads))
    trainer.args.max_length = 3
    for given in (rows, trainer.train_dataset):
        with pytest.raises(ValueError, match = "max_length"):
            trainer.predict(given)
    trainer.processing_class.tokenizer.chat_template = "t2 t3"
    with pytest.raises(ValueError, match = "placeholder"):
        trainer._prepare(rows)


def test_tokens_after_a_media_prompt_see_its_last_tokens_images_and_continue_its_positions():
    from types import SimpleNamespace

    mask = mx.array([[[[1], [0]], [[1], [1]]]])  # two prompt tokens, two images
    batch = {"input_ids": mx.array([[2, 3]]), "cross_attention_mask": mask}
    grown = reward.with_tokens(batch, mx.array([[2, 3, 4, PAD]]), SimpleNamespace(model_type = "mllama"), 3)
    assert grown["cross_attention_mask"].tolist() == [[[[1], [0]], *[[[1], [1]]] * 3]] and batch["cross_attention_mask"] is mask
    positions = mx.array([[[0, 1, 2], [0, 0, 2]]])  # as Hunyuan-VL's processor gives them, one row per axis
    grown = reward.with_tokens({"input_ids": mx.array([[2, 3, 4]]), "position_ids": positions}, mx.array([[2, 3, 4, 5, PAD]]), SimpleNamespace(model_type = "hunyuan_vl"), 4)
    assert grown["position_ids"].tolist() == [[[0, 1, 2, 3, 4], [0, 0, 2, 3, 4]]]


def _pairs(count, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        prefix = rng.integers(2, VOCAB, rng.integers(2, 6)).tolist()
        rows.append({"chosen_ids": prefix + [7, EOS], "rejected_ids": prefix + rng.integers(2, VOCAB, 2).tolist() + [8, EOS]})
    return rows


def _trainer(tmp_path, **overrides):
    config = MLXRewardConfig(**{
        "output_dir": str(tmp_path), "max_steps": 8, "per_device_train_batch_size": 4, "gradient_accumulation_steps": 1,
        "learning_rate": 3e-3, "warmup_steps": 0, "logging_steps": 2, "eval_steps": 4, "save_steps": 4,
        "weight_decay": 0.0, "seed": 3, "max_length": 32, **overrides,
    })
    return MLXRewardTrainer(_decoder(), args = config, train_dataset = _pairs(24, 0), eval_dataset = _pairs(8, 1),
                            processing_class = _Tokenizer())


def test_trainer_logs_trl_metrics_saves_and_resumes_to_the_same_weights(tmp_path, monkeypatch):
    from transformers import TrainerCallback

    seen, active, forward = [], [], MLXRewardModel.hidden_states
    monkeypatch.setattr(MLXRewardModel, "hidden_states", lambda self, ids: active.append(mlx_training_patches_active()) or forward(self, ids))

    class Record(TrainerCallback):
        on_log = lambda self, args, state, control, logs = None, **kwargs: seen.append(dict(logs))

    from types import SimpleNamespace
    charted, points = {}, []
    writer = SimpleNamespace(add_scalar = lambda name, value, step: points.append((name, step)) or charted.setdefault(name, value), close = lambda: None)
    monkeypatch.setattr("unsloth_zoo.mlx.trainer.MLXTrainer._setup_report_to_callbacks", lambda reporters: setattr(reporters, "_report_to_handles", (None, writer)) or setattr(reporters, "_report_to_callbacks", (lambda *a: points.append(("callback", a[0])),) * 2))
    trainer = _trainer(tmp_path / "full")
    reseeded = _trainer(tmp_path / "reseeded", seed = 4)
    orders = [sum(run._epoch_batches(epoch), []) for run, epoch in ((trainer, 0), (trainer, 0), (trainer, 1), (reseeded, 0))]
    assert orders[0] == orders[1] and orders[0] not in (*orders[2:4], sorted(orders[0])) and sorted(orders[2]) == list(range(24)), "each epoch shuffles by the seed"
    trainer.callback_handler.add_callback(Record())
    before = {k: np.array(v) for k, v in tree_flatten(trainer.model.trainable_parameters())}
    trainer.train()
    after = dict(tree_flatten(trainer.model.trainable_parameters()))
    assert any(np.abs(np.array(after[k]) - v).max() > 0 for k, v in before.items() if k.endswith("lora_b"))
    assert np.abs(np.array(after["score.weight"]) - before["score.weight"]).max() > 0
    train_logs, eval_logs = ([log for log in seen if key in log] for key in ("learning_rate", "eval_loss"))
    assert len(train_logs) == 4 and {"accuracy", "margin", "mean_reward", "num_tokens"} <= set(train_logs[0])
    assert len(eval_logs) == 2 and {"eval_accuracy", "eval_margin"} <= set(eval_logs[-1])
    assert charted["train/accuracy"] == train_logs[0]["accuracy"] and charted["eval/margin"] == eval_logs[0]["eval_margin"], "report_to charts every scalar"
    assert report_scalars((None, writer), {"f1": np.float32(0.5), "t": torch.tensor(0.25)}, 99) is None and all(name != "callback" for name, _ in points), "not the base reporter"
    assert {("train/f1", 99), ("train/t", 99)} <= set(points) and points.count(("train/loss", 2)) == 1, "charted once, NumPy and torch scalars too"
    score = lambda key: np.array([trainer.model(mx.array([row[key]])).item() for row in _pairs(8, 1)])
    assert (score("chosen_ids") > score("rejected_ids")).mean() > 0.5
    assert (tmp_path / "full" / "checkpoint-4" / "trainable.safetensors").is_file() and True in active and not mlx_training_patches_active()

    resumed = _trainer(tmp_path / "full")
    resumed.train(resume_from_checkpoint = str(tmp_path / "full" / "checkpoint-4"))
    again = dict(tree_flatten(resumed.model.trainable_parameters()))
    assert all(np.allclose(np.array(again[name]), np.array(value), atol = 1e-6) for name, value in after.items())
    still = _trainer(tmp_path / "still", max_steps = 1, save_steps = 0)
    still.args.learning_rate, head = 0.0, np.array(still.model.score.weight)
    still.train()
    assert np.array_equal(np.array(still.model.score.weight), head), "the head trains at args.learning_rate as set before train()"


def test_evaluate_tokenizes_raw_rows_and_reads_rewards_before_the_metrics_hook(tmp_path, monkeypatch):
    monkeypatch.setattr("unsloth_zoo.mlx.reward._trl_softmaxes_predictions", lambda: False)
    decoder = _decoder()
    decoder._tokenizer = _Tokenizer()
    rows = [{"chosen": "t5 t7", "rejected": "t5 t8"}, {"prompt": "t3 ", "chosen": "t9", "rejected": "t4 t4"},
            {"chosen": "t6", "rejected": "t11 t12 t13"}, {"chosen": "t20 t21", "rejected": "t22"}]
    trainer = MLXRewardTrainer(decoder, args = MLXRewardConfig(output_dir = str(tmp_path), max_length = 32, per_device_eval_batch_size = 4),
        eval_dataset = {"held": rows}, compute_metrics = lambda p: {"picked": float(p.label_ids == () and (p.predictions[:4] > p.predictions[4:]).mean())},
        preprocess_logits_for_metrics = lambda logits, labels: logits[:, 0] if labels == () else None)
    metrics = trainer.evaluate(eval_dataset = rows, ignore_keys = ["past_key_values"])
    assert metrics["eval_accuracy"] == metrics["eval_picked"] and metrics["eval_num_tokens"] == 0
    held = trainer.evaluate()
    assert held["eval_held_picked"] == held["eval_accuracy"] == trainer.evaluate("held")["eval_accuracy"] == metrics["eval_accuracy"]
    trainer.compute_metrics = lambda prediction: {"accuracy": -1.0}
    # As TRL 1.x: built-ins log as eval_* whatever the prefix, replacing a same-named custom metric only there.
    split = trainer.evaluate()
    assert split["eval_held_accuracy"] == -1.0 and split["eval_accuracy"] == metrics["eval_accuracy"]
    other = trainer.evaluate(eval_dataset = rows, metric_key_prefix = "heldout")
    assert other["heldout_accuracy"] == -1.0 and other["eval_accuracy"] == metrics["eval_accuracy"]
    trainer._update_callback_best_metric = (best := []).append
    trainer.evaluate(eval_dataset = {"a": rows, "b": rows[:2]})
    assert len(best) == 1 and {"eval_a_loss", "eval_b_loss"} <= set(best[0])
    trainer.compute_metrics = lambda prediction: (  # a metrics hook that itself predicts
        setattr(trainer, "compute_metrics", None) or {"accuracy": -1.0, "inner": trainer.predict(rows[:2]).metrics["test_accuracy"]})
    assert trainer.evaluate(eval_dataset = rows)["eval_accuracy"] == metrics["eval_accuracy"]
    trainer.compute_metrics = trainer.preprocess_logits_for_metrics = None
    trainer.args.per_device_eval_batch_size = 3
    output = trainer.predict(rows)
    batches = [np.concatenate(np.split(b, 2), axis = 1) for b in (output.predictions[:6], output.predictions[6:])]
    for key, stat in (("accuracy", lambda b: (b[:, 0] > b[:, 1]).mean()), ("max_reward", np.max), ("min_reward", np.min)):
        assert output.metrics[f"test_{key}"] == pytest.approx(np.mean([stat(b) for b in batches]), rel = 1e-5), "TRL averages per batch"
    assert output.predictions.shape == (8, 1) and output.label_ids == (), "TRL 1.x: per batch chosen then rejected, no labels"
    monkeypatch.setattr("unsloth_zoo.mlx.reward._trl_softmaxes_predictions", lambda: True)
    assert np.allclose(trainer.predict(rows).predictions, torch.tensor(np.concatenate(batches)).softmax(dim = 1).numpy(), atol = 1e-6), "TRL 0.23: softmaxed (chosen, rejected) pairs"
    trainer.args.max_length = 1
    with pytest.raises(ValueError, match = "max_length=1"):
        trainer.evaluate(eval_dataset = rows)
    # As TRL: the eos_token override lands on the tokenizer before padding falls back to EOS.
    tokenizer = _Tokenizer(pad = False)
    no_pad = MLXRewardTrainer(_decoder(), args = MLXRewardConfig(output_dir = str(tmp_path), eos_token = "t9"),
                              processing_class = tokenizer)
    assert no_pad.pad_token_id == 9 and (tokenizer.eos_token, tokenizer.pad_token) == ("t9", "t9")


def test_head_saves_need_a_tokenizer_and_leave_the_model_as_it_was(tmp_path):
    with pytest.raises(ValueError, match = "tokenizer"):
        MLXRewardModel(_decoder(lora = False)).save_pretrained(tmp_path / "untokenized")
    assert not any((tmp_path / "untokenized").iterdir()), "refused before writing"
    offloaded = MLXRewardModel(_decoder(lora = False), pad_token_id = PAD)
    offloaded.model._unsloth_offload = {"embeddings": True}
    for save in (offloaded.save_pretrained, offloaded.save_pretrained_merged):
        with pytest.raises(ValueError, match = "inference only; saving full weights"):
            save(tmp_path / "offloaded", _Tokenizer())
    assert not any(tmp_path.glob("offloaded/*")), "nothing is written without the weights on disk"
    MLXRewardModel(_decoder(lora = False), num_labels = 2, pad_token_id = PAD).save_pretrained(tmp_path / "labels", _Tokenizer())
    assert load_reward_model(str(tmp_path / "labels"))[0].num_labels == 2, "a saved head reloads with its own label count"
    with pytest.raises(ValueError, match = "num_labels=2"):
        load_reward_model(str(tmp_path / "labels"), num_labels = 3)
    nn.quantize(quantized := _decoder(lora = False), group_size = 32)
    quantized.freeze()
    MLXRewardModel(quantized, pad_token_id = PAD).save_pretrained(tmp_path / "head", _Tokenizer())
    assert isinstance(quantized.layers[0].self_attn.q_proj, nn.QuantizedLinear) and quantized.training, "saving left the live model as it was"
    # A private save stays private, also when the new weights have another name.
    (head := tmp_path / "head" / "reward_head.safetensors").chmod(0o600)
    (tmp_path / "head" / "model.safetensors").chmod(0o640)
    MLXRewardModel(_decoder(), pad_token_id = PAD).save_pretrained(tmp_path / "head", _Tokenizer())
    assert head.stat().st_mode & 0o777 == 0o600 and (tmp_path / "head" / "adapters.safetensors").stat().st_mode & 0o777 == 0o600


def test_head_saves_and_refuses_a_model_of_another_width(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import loader

    model = MLXRewardModel(_decoder(), pad_token_id = PAD, seed = 1)
    model.save_head(tmp_path)
    calls = []
    monkeypatch.setattr(loader.FastMLXModel, "from_pretrained", lambda path, **kwargs: calls.append(kwargs) or (_decoder(2, False), None))
    fresh, _ = load_reward_model(tmp_path)
    (tmp_path / "adapter_config.json").write_text("{}")
    load_reward_model(tmp_path)
    assert calls == [{"dtype": "float32", "text_only": True, "load_in_4bit": False}, {"dtype": "float32", "text_only": True}], "reloads as saved"
    assert np.array_equal(np.array(fresh.score.weight), np.array(model.score.weight))
    other = MLXRewardModel(_decoder(), pad_token_id = PAD)
    other.score = nn.Linear(16, 1, bias = False)
    with pytest.raises(ValueError, match = "hidden_size"):
        other.load_head(tmp_path)


def _checkpoint(folder, family = qwen3):
    from dataclasses import asdict

    model = family.Model(family.ModelArgs(model_type = family.__name__.split(".")[-1], hidden_size = 64, num_hidden_layers = 1, intermediate_size = 128,
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 32, rms_norm_eps = 1e-6, vocab_size = VOCAB,
        max_position_embeddings = 128, rope_theta = 500.0, tie_word_embeddings = False))
    folder.mkdir()
    model.save_weights(str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps(asdict(model.args)))
    _Tokenizer().save_pretrained(folder)
    return str(folder)


def test_trainer_builds_the_model_from_trls_options(tmp_path, monkeypatch):
    from peft import LoraConfig, PromptTuningConfig
    from transformers import BitsAndBytesConfig

    from unsloth_zoo.mlx import loader

    base, rows = _checkpoint(tmp_path / "base"), _pairs(4, 0)
    args = MLXRewardConfig(output_dir = str(tmp_path / "o"), max_steps = 1, save_steps = 0, model_init_kwargs = {"torch_dtype": "float32", "device_map": "auto"})
    names = lambda trainer: {k for k, _ in tree_flatten(trainer.model.trainable_parameters())}
    full = MLXRewardTrainer(base, args = args, train_dataset = rows)
    assert names(full) == {k for k, _ in tree_flatten(full.model.parameters())}, "a name with no peft_config trains every weight"
    assert full.model.model.model.embed_tokens.weight.dtype == mx.float32 and full.model.model._unsloth_full_finetuning
    full.save_model(str(tmp_path / "full"))
    half = MLXRewardConfig(output_dir = "o", max_steps = 1, model_init_kwargs = {"torch_dtype": "float16"})
    resumed = MLXRewardTrainer(str(tmp_path / "full"), args = half, train_dataset = rows)
    assert {v.dtype for _, v in tree_flatten(resumed.model.parameters())} == {mx.float32}, "full fine-tuning keeps float32 weights, as from a language model"
    lora = LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"], task_type = "SEQ_CLS", modules_to_save = ["score", "classifier", "pre_classifier"])
    adapted = MLXRewardTrainer(base, args = args, train_dataset = rows, peft_config = lora, quantization_config = BitsAndBytesConfig(load_in_4bit = True))
    assert names(adapted) == {"score.weight"} | {k for k in names(adapted) if ".lora_" in k} and len(names(adapted)) == 3
    assert isinstance(adapted.model.model.model.layers[0].mlp.up_proj, nn.QuantizedLinear)
    adapted.train()
    adapted.save_model()
    again = MLXRewardTrainer(str(tmp_path / "o"), args = args, train_dataset = rows)
    assert np.allclose(*(np.array(m(mx.array([rows[0]["chosen_ids"]]))) for m in (again.model, adapted.model)), atol = 1e-5), "a saved reward model loads by name"
    built = MLXRewardTrainer("org/unused", args = args, train_dataset = rows, processing_class = _Tokenizer(), model_init = lambda trial: _decoder())
    assert isinstance(built.model, MLXRewardModel)
    draws = []
    for earlier in (1, 2):
        mx.random.seed(earlier)
        MLXRewardTrainer(None, args = args, train_dataset = rows, processing_class = _Tokenizer(), model_init = lambda: draws.append(mx.random.uniform().item()) or _decoder())
    assert draws[0] == draws[1], "model_init draws from the run's seed"
    with pytest.raises(ValueError, match = "through adapters"):
        MLXRewardTrainer(base, args = args, train_dataset = rows, quantization_config = BitsAndBytesConfig(load_in_8bit = True))
    with pytest.raises(ValueError, match = "either on the trainer"):
        MLXRewardTrainer(base, args = MLXRewardConfig(output_dir = "o", model_init_kwargs = {"quantization_config": {}}), train_dataset = rows, quantization_config = BitsAndBytesConfig(load_in_4bit = True), peft_config = lora)
    with pytest.raises(NotImplementedError, match = "layers_to_transform, bias"):
        MLXRewardTrainer(base, args = args, train_dataset = rows, peft_config = LoraConfig(r = 4, layers_to_transform = [0], bias = "all"))
    default = MLXRewardTrainer(base, args = args, train_dataset = rows, peft_config = LoraConfig(r = 4))
    assert {k.split(".")[-2] for k in names(default) if ".lora_" in k} == {"q_proj", "v_proj"}, "PEFT's own default targets"
    pattern = MLXRewardTrainer(base, args = args, train_dataset = rows, peft_config = LoraConfig(r = 4, target_modules = r".*\.(q|o)_proj"))
    assert {k.split(".")[-2] for k in names(pattern) if ".lora_" in k} == {"q_proj", "o_proj"}, "a target_modules regex, as PEFT"
    with pytest.raises(NotImplementedError, match = "picks only some"):
        MLXRewardTrainer(_decoder(lora = False), args = args, train_dataset = rows, processing_class = _Tokenizer(), peft_config = LoraConfig(r = 4, target_modules = r".*layers\.0\..*q_proj"))
    with pytest.raises(NotImplementedError, match = "PROMPT_TUNING"):
        MLXRewardTrainer(_decoder(lora = False), args = args, train_dataset = rows, processing_class = _Tokenizer(),
                         peft_config = PromptTuningConfig(task_type = "SEQ_CLS", num_virtual_tokens = 2))
    with pytest.raises(ValueError, match = "already has LoRA"):
        MLXRewardTrainer(_decoder(), args = args, train_dataset = rows, processing_class = _Tokenizer(), peft_config = lora)
    plain, attach = _decoder(lora = False), loader.FastMLXModel.get_peft_model
    trained = [k for k, _ in tree_flatten(plain.trainable_parameters())]

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt(attach(*args, **kwargs))

    with monkeypatch.context() as patch:
        patch.setattr(loader.FastMLXModel, "get_peft_model", interrupted)
        with pytest.raises(KeyboardInterrupt):
            reward._apply_peft_config(plain, lora)
    assert [k for k, _ in tree_flatten(plain.trainable_parameters())] == trained, "a failed attach leaves the model as it was"


def test_custom_collators_and_pad_multiples_train_as_native_batches(tmp_path):
    def left_pad(layout):
        def collate(features):
            sides = [[f["input_ids_chosen"] for f in features], [f["input_ids_rejected"] for f in features]]
            width = max(len(ids) for side in sides for ids in side)
            pad = lambda side: (np.array([[PAD] * (width - len(x)) + x for x in side]), np.array([[0] * (width - len(x)) + [1] * len(x) for x in side]))
            (chosen, chosen_mask), (rejected, rejected_mask) = map(pad, sides)
            if layout == "0.23":
                return {"input_ids_chosen": chosen, "attention_mask_chosen": chosen_mask, "input_ids_rejected": rejected,
                        "attention_mask_rejected": rejected_mask, "return_loss": True}
            return {"input_ids": np.concatenate([chosen, rejected]), "attention_mask": np.concatenate([chosen_mask, rejected_mask])}
        return collate

    def losses(name, collator = None, **overrides):
        trainer = _trainer(tmp_path / name, max_steps = 2, logging_steps = 1, save_steps = 0, eval_steps = 0, **overrides)
        trainer.data_collator = collator
        trainer.train()
        return [log["loss"] for log in trainer.state.log_history if "loss" in log]

    try:
        from trl.trainer.utils import RewardDataCollatorWithPadding as own
    except ImportError:  # newer TRL has none
        own = None

    native = losses("native")
    assert np.allclose(losses("multiple", pad_to_multiple_of = 16), native, atol = 1e-5)
    assert _trainer(tmp_path / "m", pad_to_multiple_of = 16)._step().collate(_pairs(2, 0))["input_ids"].shape[1] % 16 == 0
    width = lambda name, **k: _trainer(tmp_path / name, **k)._step().collate(_pairs(2, 0))["input_ids"].shape
    assert width("auto", pad_to_multiple_of = "auto") == width("plain"), "TRL's auto pads nothing here"
    for name, collator in (("0.23", left_pad("0.23")), ("1.x", left_pad("1.x")), *([("trl", own(_Tokenizer()))] if own else [])):
        assert np.allclose(losses(name, collator), native, atol = 1e-5), name
    weights = []
    MLXRewardTrainer(_decoder(), args = MLXRewardConfig(output_dir = str(tmp_path / "w"), max_steps = 1, save_steps = 0, remove_unused_columns = False), processing_class = _Tokenizer(),
                     train_dataset = [dict(row, weight = 2.0) for row in _pairs(4, 0)], data_collator = lambda fs: weights.extend(f["weight"] for f in fs) or left_pad("1.x")(fs)).train()
    assert weights == [2.0] * 4, "as TRL with remove_unused_columns=False, the collator sees the dataset's columns"
    constant = lambda features: {"input_ids": np.full((2 * len(features), 3), 5)}
    assert not np.allclose(losses("constant", constant), native, atol = 1e-3), "the collator's tokens are the ones scored"


def test_chat_template_path_sets_or_clones_the_template(tmp_path):
    (tmp_path / "t.jinja").write_text("{{ messages[0]['content'] }}")
    assert _trainer(tmp_path / "a", chat_template_path = str(tmp_path / "t.jinja")).processing_class.chat_template == "{{ messages[0]['content'] }}"
    source = _Tokenizer()
    source.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    source.eos_token, source.chat_template = "<|im_end|>", "{{ messages[1]['content'] }}"
    source.save_pretrained(tmp_path / "source")
    trainer = _trainer(tmp_path / "b", chat_template_path = str(tmp_path / "source"))
    tokenizer, embed = trainer.processing_class, np.array(trainer.model.model.model.embed_tokens.weight)
    assert (tokenizer.chat_template, tokenizer.eos_token, len(tokenizer.get_vocab()), embed.shape[0]) == (source.chat_template, "<|im_end|>", 128, 128)
    assert np.allclose(embed[VOCAB:], embed[:VOCAB].mean(axis = 0), atol = 1e-6), "new rows start at the mean row"
    from peft import LoraConfig

    half = _decoder(lora = False)
    half.set_dtype(mx.float16)
    half = reward._apply_peft_config(half, LoraConfig(r = 4, target_modules = ["q_proj"], modules_to_save = ["embed_tokens"]))
    reward._resize_token_embeddings(half, 128)
    embed = half.model.embed_tokens
    assert (embed.weight.shape[0], embed.weight.dtype, embed(mx.array([[3]])).dtype) == (128, mx.float32, mx.float16), \
        "the grown table still trains in float32 and feeds a float16 decoder"
    assert MLXRewardModel(half)._head_config()["dtype"] == "float16", "the model reloads in its own dtype"
    adapted = MLXRewardTrainer(_decoder(lora = False), args = MLXRewardConfig(output_dir = "o", chat_template_path = str(tmp_path / "source")),
                               train_dataset = _pairs(4, 0), processing_class = _Tokenizer(), peft_config = LoraConfig(r = 4, target_modules = ["q_proj"]))
    assert "model.model.embed_tokens.weight" in dict(tree_flatten(adapted.model.trainable_parameters())), "TRL trains the added rows"
    from transformers import AutoModelForSequenceClassification

    named = MLXRewardTrainer(_checkpoint(tmp_path / "base"), args = MLXRewardConfig(output_dir = str(tmp_path / "c"), chat_template_path = str(tmp_path / "source")),
                             train_dataset = _pairs(4, 0), peft_config = LoraConfig(r = 4, target_modules = ["q_proj"]))
    named.save_model()
    named.model.save_pretrained(tmp_path / "d")
    reloaded, tokenizer = load_reward_model(str(tmp_path / "c"))
    assert len(tokenizer.get_vocab()) == len(load_reward_model(str(tmp_path / "d"))[1].get_vocab()) == 128, "the adapters reload with their tokenizer"
    for name, model in (("x", named.model), ("y", reloaded)):
        model.save_pretrained_merged(tmp_path / name)
    assert all(AutoModelForSequenceClassification.from_pretrained(tmp_path / name).config.vocab_size == 128 for name in "xy")


def test_sequence_classifiers_round_trip_with_transformers_and_peft(tmp_path, monkeypatch):
    from mlx_lm.models import llama  # its ModelArgs, unlike qwen3's, does not read transformers 5's rope_parameters
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification

    base = _checkpoint(tmp_path / "base", llama)
    ids = np.array([[5, 9, 3, 7, EOS], [6, 2, EOS, PAD, PAD]])
    torch_scores = lambda model: model(torch.tensor(ids)).logits.detach().numpy()[:, 0]
    mlx_scores = lambda model: np.array(model(mx.array(ids)))[:, 0]

    torch.manual_seed(0)
    # The classifier pads with 9, not the tokenizer's pad: its own config decides which token scores.
    classifier = AutoModelForSequenceClassification.from_pretrained(base, num_labels = 1, pad_token_id = 9).eval()
    classifier.save_pretrained(tmp_path / "hf")
    _Tokenizer().save_pretrained(tmp_path / "hf")  # as TRL's save_model writes it
    loaded, _ = load_reward_model(str(tmp_path / "hf"), dtype = "float32")
    assert np.allclose(mlx_scores(loaded), torch_scores(classifier), atol = 1e-4), "a transformers classifier loads"
    by_name = MLXRewardTrainer(str(tmp_path / "hf"), args = MLXRewardConfig(output_dir = "o", model_init_kwargs = {"dtype": "float32"}), train_dataset = _pairs(4, 0))
    classifier.config.pad_token_id = by_name.processing_class.pad_token_id  # as TRL sets it from the tokenizer when training
    assert np.allclose(mlx_scores(by_name.model), torch_scores(classifier), atol = 1e-4)
    from unsloth_zoo.mlx import loader, reward

    downloads, download = [], loader._mlx_download
    with monkeypatch.context() as patch:
        patch.setattr(loader, "_mlx_download", lambda name, revision = None, allow_patterns = None: downloads.append((revision, allow_patterns, os.environ.get("HF_TOKEN"))) or download(name))
        hub = {"dtype": "float32", "revision": "v1", "token": "t"}
        tuned = MLXRewardTrainer(str(tmp_path / "hf"), args = MLXRewardConfig(output_dir = str(tmp_path / "tuned"), model_init_kwargs = hub, max_steps = 1, save_steps = 0),
                                 train_dataset = _pairs(4, 0), peft_config = LoraConfig(r = 4, target_modules = ["q_proj"]))
        tuned.train()
        tuned.save_model()
        tuned.model.eval()
        assert json.loads((tmp_path / "tuned" / "adapter_config.json").read_text())["base_model_revision"] == "v1", "adapters record the classifier's revision"
        reloaded = load_reward_model(str(tmp_path / "tuned"), dtype = "float32", token = "t")[0]
    assert [d for d in downloads if d[1] == reward._CLASSIFIER_FILES] == [("v1", reward._CLASSIFIER_FILES, "t")] * 2, "the pinned revision and token, at load and reload"
    assert np.allclose(mlx_scores(reloaded), mlx_scores(tuned.model), atol = 1e-4), "LoRA over a classifier reloads"

    adapted = get_peft_model(classifier, LoraConfig(r = 4, target_modules = ["q_proj"], task_type = "SEQ_CLS", modules_to_save = ["pre_classifier"]))  # as newer PEFT adds
    torch.nn.init.normal_(adapted.base_model.model.model.layers[0].self_attn.q_proj.lora_B["default"].weight)
    adapted.peft_config["default"].base_model_name_or_path = base
    adapted.save_pretrained(tmp_path / "peft")
    loaded, _ = load_reward_model(str(tmp_path / "peft"), dtype = "float32")
    assert np.allclose(mlx_scores(loaded), torch_scores(adapted.eval()), atol = 1e-4), "a PEFT SEQ_CLS adapter loads"
    adapted.peft_config["default"].base_model_name_or_path, adapted.peft_config["default"].revision = str(tmp_path / "hf"), "v1"
    adapted.save_pretrained(tmp_path / "peft2")
    classifier.config.pad_token_id, downloads = 9, []  # PEFT pools at the classifier's own pad_token_id
    with monkeypatch.context() as patch:
        patch.setattr(loader, "_mlx_download", lambda name, revision = None, allow_patterns = None: downloads.append(revision) or download(name))
        peft2 = load_reward_model(str(tmp_path / "peft2"), dtype = "float32")[0]
    assert "v1" in downloads and np.allclose(mlx_scores(peft2), torch_scores(adapted), atol = 1e-4), "over a pinned classifier too"

    trainer = _trainer(tmp_path / "trained", max_steps = 2, save_steps = 0, eval_steps = 0)
    trainer.train()
    model, before = trainer.model, mlx_scores(trainer.model)
    model.train()
    model.save_pretrained_merged(tmp_path / "export", _Tokenizer())
    assert model.training and model.model.training and any(".lora_a" in k for k, _ in tree_flatten(model.trainable_parameters())), "the live model keeps its adapters"
    files, replace, failed = lambda: {f.name: f.read_bytes() for f in (tmp_path / "export").iterdir()}, reward.os.replace, []
    kept = files()
    with monkeypatch.context() as patch:
        patch.setattr(reward.os, "replace", lambda a, b: (failed.append(b) or 1 / 0) if b == tmp_path / "export" / "model.safetensors" and not failed else replace(a, b))
        with pytest.raises(ZeroDivisionError):
            model.save_pretrained_merged(tmp_path / "export", _Tokenizer())
        patch.setitem(sys.modules, "torch", None)
        with pytest.raises(ImportError, match = "needs torch"):
            model.save_pretrained_merged(tmp_path / "export", _Tokenizer())
    with monkeypatch.context() as patch:
        patch.setattr(reward.os, "replace", lambda a, b: 1 / 0 if b == tmp_path / "export" / "model.safetensors" else replace(a, b))
        with pytest.raises(RuntimeError, match = "earlier save's files are in"):
            model.save_pretrained_merged(tmp_path / "export", _Tokenizer())
    for backup in (tmp_path / "export").glob(".unsloth-replaced-*"):
        [replace(item, tmp_path / "export" / item.name) for item in backup.iterdir()] and backup.rmdir()
    assert files() == kept and not list((tmp_path / "export").glob(".unsloth-*")), "a failed save keeps the earlier one, or its files when restoring fails"
    model.eval()
    assert np.array_equal(mlx_scores(model), before)
    unpadded = MLXRewardModel(model.model)
    unpadded.save_pretrained_merged(tmp_path / "unpadded", _Tokenizer())
    assert load_reward_model(str(tmp_path / "unpadded"), dtype = "float32")[0].pad_token_id is None, "a classifier without a pad reads the last token"
    exported = AutoModelForSequenceClassification.from_pretrained(tmp_path / "export", torch_dtype = torch.float32).eval()
    assert np.allclose(torch_scores(exported), before, atol = 1e-4), "the export loads in transformers"
    load_reward_model(str(tmp_path / "export"), dtype = "float32")[0].save_pretrained(tmp_path / "native", _Tokenizer())
    load_reward_model(str(tmp_path / "native"), dtype = "float32")[0].save_pretrained_merged(tmp_path / "native", _Tokenizer())
    assert np.allclose(mlx_scores(load_reward_model(str(tmp_path / "native"), dtype = "float32")[0]), before, atol = 1e-4), "exported over its own folder"
    model.save_pretrained(tmp_path / "export", _Tokenizer())
    assert not list((tmp_path / "export").glob("model*")) and not (tmp_path / "export" / "config.json").exists(), "the export's files go"
    model.save_pretrained_merged(tmp_path / "export", _Tokenizer())
    assert not list((tmp_path / "export").glob("*adapter*")) and not list((tmp_path / "export").glob("reward_head*"))
    loaded.score.weight = 2 * loaded.score.weight
    loaded.save_pretrained_merged(tmp_path / "peft", _Tokenizer())
    assert np.allclose(mlx_scores(load_reward_model(str(tmp_path / "peft"), dtype = "float32")[0]), mlx_scores(loaded), atol = 1e-4), "exported over its PEFT source"
    for save in (tuned.model.save_pretrained, tuned.model.save_pretrained_merged):
        save(tmp_path / "hf")
        assert np.allclose(mlx_scores(load_reward_model(str(tmp_path / "hf"), dtype = "float32")[0]), mlx_scores(tuned.model), atol = 1e-4), f"{save.__name__} over the classifier"


def test_classifiers_load_with_the_rope_settings_transformers_5_saves(tmp_path):
    from transformers import Phi3Config, Phi3ForSequenceClassification

    factors = {"rope_type": "longrope", "rope_theta": 500.0, "short_factor": [1.5] * 8, "long_factor": [1.5] * 8, "original_max_position_embeddings": 64}
    classifier = Phi3ForSequenceClassification(Phi3Config(vocab_size = VOCAB, hidden_size = 32, num_hidden_layers = 1, num_attention_heads = 2, num_key_value_heads = 1,
        intermediate_size = 64, max_position_embeddings = 128, original_max_position_embeddings = 64, rope_parameters = factors, pad_token_id = PAD, bos_token_id = 1, eos_token_id = 2, num_labels = 1)).eval()
    classifier.save_pretrained(tmp_path)
    _Tokenizer().save_pretrained(tmp_path)
    ids = [[2, 3, 4, 5], [6, 7, 8, 9]]
    loaded, _ = load_reward_model(str(tmp_path), dtype = "float32")
    assert np.allclose(np.array(loaded(mx.array(ids))), classifier(torch.tensor(ids)).logits.detach().numpy(), atol = 1e-5)


def test_merged_expert_models_load_in_transformers(tmp_path, monkeypatch):
    import transformers.utils
    from transformers import AutoModelForSequenceClassification, Qwen3MoeConfig, Qwen3MoeForCausalLM

    from unsloth_zoo.mlx.loader import FastMLXModel

    config = Qwen3MoeConfig(vocab_size = VOCAB, hidden_size = 32, num_hidden_layers = 1, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16,
        intermediate_size = 64, moe_intermediate_size = 32, num_experts = 4, num_experts_per_tok = 2, max_position_embeddings = 128)
    Qwen3MoeForCausalLM(config).save_pretrained(tmp_path / "base")
    _Tokenizer().save_pretrained(tmp_path / "base")
    model = MLXRewardModel(FastMLXModel.from_pretrained(str(tmp_path / "base"), dtype = "float32", load_in_4bit = False)[0], pad_token_id = PAD)
    model.eval()
    model.save_pretrained_merged(tmp_path / "export", _Tokenizer())
    exported = AutoModelForSequenceClassification.from_pretrained(tmp_path / "export", torch_dtype = torch.float32).eval()
    ids = [[2, 3, 4], [5, 6, 7]]
    assert np.allclose(np.array(model(mx.array(ids))), exported(torch.tensor(ids)).logits.detach().numpy(), atol = 1e-5)
    with monkeypatch.context() as patch:
        patch.setattr(transformers.utils, "is_accelerate_available", lambda: False)
        patch.setattr(transformers.integrations.accelerate, "is_accelerate_available", lambda: False)
        model.save_pretrained_merged(tmp_path / "export", _Tokenizer())
    del model.model.model.layers[0].mlp.gate["weight"]
    with pytest.raises(NotImplementedError, match = "transformers' layout"):
        model.save_pretrained_merged(tmp_path / "export", _Tokenizer())


class _Weights(nn.Module):
    def __init__(self, weight, **attributes):
        super().__init__()
        self.w = mx.array(weight)
        for name, value in attributes.items():
            setattr(self, name, value)


@pytest.mark.parametrize("name", SUPPORTED_MLX_OPTIMIZERS)
def test_every_mlx_optimizer_decays_as_torch_and_updates_float16(name):
    from unsloth_zoo.mlx.reward import build_optimizer

    weight, grad = np.array([[0.5, -1.0], [2.0, 0.25]], np.float32), np.array([[0.1, 0.0], [-0.3, 0.2]], np.float32)
    optimizer = build_optimizer(MLXRewardConfig(output_dir = "o", optim = name), 0.5)
    optimizer.learning_rate, params = 0.1, _Weights(weight)
    assert ("8bit" in name) == hasattr(optimizer, "is_quantizable"), "8-bit options keep packed moments"
    for _ in range(2):
        optimizer.update(params, {"w": mx.array(grad)})
    reference = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "sgd": torch.optim.SGD, "rmsprop": torch.optim.RMSprop, "adamax": torch.optim.Adamax, "adadelta": torch.optim.Adadelta, "adagrad": lambda *a, **k: torch.optim.Adagrad(*a, eps = 1e-10, **k)}
    if name in reference:
        expected = reference[name]([tensor := torch.tensor(weight, requires_grad = True)], lr = 0.1, weight_decay = 0.5)
        for _ in range(2):
            tensor.grad = torch.tensor(grad)
            expected.step()
        assert np.allclose(np.array(params.w), tensor.detach().numpy(), atol = 1e-5), name
    if name == "muon":
        plain, expected = optim.Muon(0.1, weight_decay = 0.0), mx.array(weight)
        for _ in range(2): expected = plain.apply_gradients({"w": mx.array(grad)}, {"w": expected * 0.95})["w"]  # noqa: E701
        assert np.allclose(np.array(params.w), np.array(expected), atol = 1e-5), "Muon decays decoupled, as MLX SFT"
        experts, moe = np.stack([weight, 3 * weight[::-1]]), build_optimizer(MLXRewardConfig(output_dir = "o", optim = name), 0.5)
        moe.learning_rate, stacked, alone = 0.1, _Weights(experts, num_experts = 2), [_Weights(expert) for expert in experts]
        moe.update(stacked, {"w": mx.array(np.stack([grad, -2 * grad]))})
        for model, gradient in zip(alone, (grad, -2 * grad)):
            single = build_optimizer(MLXRewardConfig(output_dir = "o", optim = name), 0.5)
            single.learning_rate = 0.1
            single.update(model, {"w": mx.array(gradient)})
        assert np.allclose(np.array(stacked.w), np.stack([np.array(model.w) for model in alone]), atol = 1e-5), "each expert is its own matrix"
    half = build_optimizer(MLXRewardConfig(output_dir = "o", optim = name), 0.5)
    half.learning_rate = 0.1
    half.update(model := _Weights(weight.astype(np.float16)), {"w": mx.zeros((2, 2), mx.float16)})
    assert model.w.dtype == mx.float16 and np.isfinite(np.array(model.w)).all(), "a zero float16 gradient stays finite"


def test_reward_trainer_builds_the_configured_optimizer_without_decaying_norms(tmp_path):
    trainer = _trainer(tmp_path, optim = "lion", weight_decay = 0.5, max_steps = 1, save_steps = 0, eval_steps = 0)
    trainer.train()
    trainer.model.model.model.norm.unfreeze()
    assert {decay: (type(optimizer), optimizer.weight_decay) for (_, decay), (_, optimizer) in trainer._optimizers().items()} == {True: (optim.Lion, 0.5), False: (optim.Lion, 0.0)}
