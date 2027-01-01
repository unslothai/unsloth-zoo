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

"""Reward models on MLX: a scalar head over a language model, trained on TRL RewardTrainer's pairwise objective."""

import contextlib
import inspect
import json
import numbers
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from . import utils
from .trainer import MLXTrainingConfig, _MLXStepTrainer

__all__ = [
    "MLXRewardConfig",
    "MLXRewardModel",
    "MLXRewardTrainer",
    "load_reward_model",
    "prepare_reward_dataset",
]

_SEQUENCE_CLASSIFICATION = "ForSequenceClassification"
_HEAD_WEIGHTS = "reward_head.safetensors"
_HEAD_CONFIG = "reward_head.json"
_CHAT_TEMPLATES = ("chat_template.jinja", "chat_template.json", "additional_chat_templates")
_SAVED_MODEL_FILES = {"config.json", "adapters.safetensors", "adapter_config.json", "adapter_model.safetensors", _HEAD_WEIGHTS, _HEAD_CONFIG}


def _hf_tokenizer(tokenizer):
    tokenizer = utils._get_processor_tokenizer(tokenizer)
    # mlx-lm's TokenizerWrapper holds the transformers tokenizer; a transformers fast tokenizer's _tokenizer is the Rust one.
    inner = getattr(tokenizer, "_tokenizer", None)
    return inner if hasattr(inner, "convert_tokens_to_ids") else tokenizer


def _stale_saved_files(folder, model, keep_source, tokenizer):
    """An earlier save's weights, adapters and head (and chat template, when a tokenizer is saved), which a new save
    replaces, as transformers clears stale shards; with `keep_source`, the folder the model was loaded from loses only
    its reward head, so adapters saved there keep their base."""
    source = getattr(model, "_src_path", None)
    own = keep_source and source is not None and Path(source).resolve() == folder.resolve()
    for item in folder.iterdir():
        name = item.name
        weights = name.startswith("model") and name.endswith(".safetensors") or name == "model.safetensors.index.json"
        replaced = (_HEAD_WEIGHTS, _HEAD_CONFIG) + (_CHAT_TEMPLATES if tokenizer else ())
        if (item.is_file() or name in _CHAT_TEMPLATES) and (name in replaced or (not own and (weights or name in _SAVED_MODEL_FILES))):
            yield item


class _NamingDestination:
    """stdout for a staged save: messages name the destination, not the scratch folder."""

    def __init__(self, stream, scratch, folder):
        self._stream, self._scratch, self._folder = stream, scratch, folder

    def write(self, text):
        return self._stream.write(text.replace(self._scratch, self._folder))

    def __getattr__(self, name):
        return getattr(self._stream, name)


@contextlib.contextmanager
def _replacing_saved_model(folder, model, keep_source=True):
    """A scratch folder inside `folder` (same filesystem, writable whenever `folder` is) to save into; once the save
    succeeds, its files replace the earlier save's, which come back if publishing fails."""
    import shutil
    import tempfile

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for partial in folder.glob(".unsloth-save-*"):  # a killed save's output (its backups hold earlier saves: kept)
        shutil.rmtree(partial, ignore_errors=True)
    scratch = Path(tempfile.mkdtemp(prefix=".unsloth-save-", dir=folder))
    backup = Path(tempfile.mkdtemp(prefix=".unsloth-replaced-", dir=folder))
    try:
        stdout = sys.stdout
        naming = contextlib.nullcontext() if stdout is None else contextlib.redirect_stdout(_NamingDestination(stdout, str(scratch), str(folder)))
        with naming:
            yield scratch
        aside, placed = [], []
        try:
            # A save that writes full weights needs none of the folder's own.
            keep = keep_source and not any(scratch.glob("model*.safetensors"))
            stale = list(_stale_saved_files(folder, model, keep, (scratch / "tokenizer_config.json").is_file()))
            # Weights may replace weights of other names, and must not become readable to more users.
            weights = [path for path in stale if path.suffix == ".safetensors"]
            for item in scratch.iterdir():
                earlier = [path for path in {folder / item.name, *(weights if item.suffix == ".safetensors" else ())} if path.exists()]
                if earlier:
                    utils._inherit_target_permissions(item, min(earlier, key=lambda path: path.stat().st_mode & 0o077))
            for item in [*stale, *(folder / i.name for i in scratch.iterdir())]:
                if item.exists() and item.name not in aside:
                    os.replace(item, backup / item.name)
                    aside.append(item.name)
            for item in scratch.iterdir():
                os.replace(item, folder / item.name)
                placed.append(item.name)
        except BaseException as error:
            try:
                for name in placed:
                    target = folder / name
                    shutil.rmtree(target) if target.is_dir() else target.unlink()
                for name in aside:
                    os.replace(backup / name, folder / name)
            except BaseException:
                kept, backup = backup, None
                raise RuntimeError(f"Unsloth MLX: saving to {folder} failed; the earlier save's files are in {kept}.") from error
            raise
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)


def _check_transformers_layout(folder, model_type):
    """Refuse an export whose tensors transformers' classifier would not load (names and shapes)."""
    try:
        import torch
    except ImportError as error:
        raise ImportError(
            "Unsloth MLX: save_pretrained_merged checks the export against transformers' classifier, which needs torch; "
            "install torch, or use save_pretrained, which load_reward_model reads."
        ) from error
    from transformers import AutoConfig, AutoModelForSequenceClassification, __version__ as transformers_version

    with torch.device("meta"):
        reference = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(folder))
    written = {}
    for shard in Path(folder).glob("model*.safetensors"):
        with open(shard, "rb") as file:
            header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
        written.update({name: tuple(entry["shape"]) for name, entry in header.items() if name != "__metadata__"})
    wrong = sorted(name for name, value in reference.named_parameters() if written.get(name) != tuple(value.shape))
    if wrong and int(transformers_version.split(".")[0]) >= 5:
        # It packs some tensors as it loads them, such as experts, so its loader decides.
        from transformers.utils import is_accelerate_available

        # Without accelerate, which Apple Silicon installs leave out, it has to read the weights.
        device = {"device_map": "meta"} if is_accelerate_available() else {}
        _, info = AutoModelForSequenceClassification.from_pretrained(
            folder, torch_dtype="auto", output_loading_info=True, ignore_mismatched_sizes=True,
            use_kernels=False, **device,  # kernels refuses the meta device
        )
        wrong = sorted([*info["missing_keys"], *(key if isinstance(key, str) else key[0] for key in info["mismatched_keys"])])
    if wrong:
        raise NotImplementedError(
            f"Unsloth MLX: a {model_type} export does not match transformers' layout ({', '.join(wrong[:3])}, ...)."
        )


def _save_language_model(model, folder, tokenizer=None):
    from .utils import collect_mlx_lora_adapter_tensors, save_lora_adapters, save_merged_model, save_trainable_adapters

    folder, tokenizer = str(folder), tokenizer or getattr(model, "_tokenizer", None)
    lora = collect_mlx_lora_adapter_tensors(model)
    unbound = utils._is_vlm_model(model) and not getattr(model, "_hf_repo", None)
    if not unbound and not lora and not getattr(model, "_unsloth_full_finetuning", False) and 0 < len(tree_flatten(model.trainable_parameters())) < len(tree_flatten(model.parameters())):
        save = getattr(model, "save_lora_adapters", None)
        save(folder) if save is not None else save_trainable_adapters(model, folder)
    elif not lora or unbound:
        from .generate import _restore_training_flags, _snapshot_training_flags
        from .loader import _refuse_offloaded

        _refuse_offloaded(model, "saving full weights", needs_vision=False)
        if tokenizer is None:
            raise ValueError("Unsloth MLX: saving full weights needs the model's tokenizer.")
        # Weights as they are: the bound save_pretrained writes 16-bit by dequantizing the live model.
        modes = _snapshot_training_flags([module for _, module in model.named_modules()])
        try:
            save_merged_model(model, tokenizer, folder)
        finally:
            _restore_training_flags(modes)
        _resave_tokenizer(folder, tokenizer)
        return
    else:
        save = getattr(model, "save_lora_adapters", None)
        save(folder) if save is not None else save_lora_adapters(model, folder)
    if utils._is_vlm_model(model) and tokenizer is not None:
        utils._save_vlm_processor_assets(tokenizer, folder)
        # Some audio and image processors read their settings from the model config.
        source = getattr(model, "_src_path", None)
        if source and (Path(source) / "config.json").is_file() and Path(source).resolve() != Path(folder).resolve():
            (Path(folder) / "config.json").write_bytes((Path(source) / "config.json").read_bytes())
    elif tokenizer is not None and hasattr(_hf_tokenizer(tokenizer), "save_pretrained"):
        _hf_tokenizer(tokenizer).save_pretrained(folder)


def _resave_tokenizer(folder, tokenizer):
    """save_merged_model copies the source folder's chat templates beside the tokenizer's; only the tokenizer's stay."""
    import shutil

    folder = Path(folder)
    for name in _CHAT_TEMPLATES:
        target = folder / name
        shutil.rmtree(target) if target.is_dir() else target.unlink(missing_ok=True)
    if hasattr(tokenizer, "image_processor"):
        utils._save_vlm_processor_assets(tokenizer, folder)
    elif hasattr(_hf_tokenizer(tokenizer), "save_pretrained"):
        _hf_tokenizer(tokenizer).save_pretrained(folder)


def _model_config(model):
    from .utils import _get_text_model

    for owner in (model, _get_text_model(model)):
        for name in ("config", "args"):
            value = getattr(owner, name, None)
            if value is not None:
                return value
    return None


def _config_value(config, name, default=None):
    from .utils import _config_get

    value = _config_get(config, name, None)
    if value is None:
        value = _config_get(_config_get(config, "text_config", None), name, None)
    return default if value is None else value


def _sequence_ends(input_ids, pad_token_id):
    positions = mx.arange(input_ids.shape[1], dtype=mx.int32)[None, :]
    if pad_token_id is None:
        return mx.full((input_ids.shape[0],), input_ids.shape[1] - 1, dtype=mx.int32)
    return mx.where(input_ids != pad_token_id, positions, 0).max(axis=1)


def _text_hidden_states(model, input_ids):
    from .utils import _forward_text_hidden_states, _get_text_model

    try:
        return _forward_text_hidden_states(model, input_ids)
    except ValueError:
        # GPTBigCode and NanoChat keep their stack, final norm included, under `transformer`.
        stack = getattr(_get_text_model(model), "transformer", None)
        if stack is None or "mask" in inspect.signature(stack.__call__).parameters:
            raise
        return stack(input_ids)


def prepare_backbone(model):
    if utils._is_vlm_model(model) and not getattr(model, "_is_vlm_model", False):
        from .loader import _fix_gemma4_vision_pooler_fp32, _fix_missing_no_grad

        _fix_missing_no_grad(model)
        if utils._config_get(model.config, "model_type") == "gemma4":
            _fix_gemma4_vision_pooler_fp32(model)
        model._is_vlm_model = True


def _filled(value):
    return value is not None and not (isinstance(value, (list, tuple)) and not value)


def _columns(row, kind, side=None):
    names = [kind, kind + "s"]
    if side:
        names = [name for key in names for name in (f"{side}_{key}", f"{key}_{side}")]
    found = [key for key in names if _filled(row.get(key))]
    if len(found) > 1:
        raise ValueError(f"Unsloth MLX: ambiguous {kind} columns, use one source per row.")
    if not found:
        return []
    value = row[found[0]]
    if not isinstance(value, (tuple, list)):
        return [value]
    if kind == "video":
        if getattr(value[0], "ndim", None) == 3:
            return [np.stack(value)]
        if hasattr(value[0], "getpixel"):
            return [list(value)]
    return list(value)


def check_model_inputs(row):
    fields = (*utils._AUDIO_FEATURE_PAYLOAD_KEYS, "pixel_values", "image_grid", "video_grid", "position_ids",
              "inputs_embeds", "token_type_ids", "image_features", "video_features", "image_embeds",
              "video_embeds", "audio_embeds", "images_seq_mask")
    extra = []
    for name, value in row.items():
        if not _filled(value) or not any(key in name for key in fields):
            continue
        # Gemma 4 returns these even on plain text. Zero denotes a text token.
        if "token_type_ids" in name and not np.asarray(value).any():
            continue
        extra.append(name)
    if extra:
        raise ValueError(f"Unsloth MLX: cannot align {extra} with the scored tokens. Pass raw media and the processor.")


def has_media(row):
    check_model_inputs(row)
    for side in (None, "prompt", "chosen", "rejected"):
        if any(_columns(row, kind, side) for kind in ("image", "video", "audio")):
            return True
        value = row.get(side)
        if (isinstance(value, list) and any(isinstance(m, dict) for m in value)) or (
            isinstance(value, dict) and "role" in value and "content" in value
        ):
            messages = utils._normalize_vlm_messages(value)
            if any(utils._vlm_vision_part_state(messages)) or any(utils._vlm_audio_part_state(messages)):
                return True
    return False


def _messages(value, role):
    if isinstance(value, str):
        return [{"role": role, "content": value}]
    return utils._normalize_vlm_messages(value)


def _place(messages, kind, values, role):
    slots = [(msg, i, part) for msg in messages if isinstance(msg["content"], list)
             for i, part in enumerate(msg["content"]) if part.get("type") == kind]
    keys = utils._AUDIO_PART_TYPES if kind == "audio" else (kind,)
    filled = [any(_filled(part.get(key)) for key in keys) for _, _, part in slots]
    if not values:
        if not all(filled):
            raise ValueError(f"Unsloth MLX: missing {kind} for a media placeholder.")
        return
    parts = [utils._video_element_dict(value) if kind == "video" else {kind: value} for value in values]
    if slots:
        slots = [slot for slot, taken in zip(slots, filled) if not taken]
        if len(slots) != len(values):
            raise ValueError(f"Unsloth MLX: {kind} columns need one empty placeholder per item or none.")
        for (msg, i, part), payload in zip(slots, parts):
            msg["content"][i] = {**part, **payload, "type": kind}
    else:
        target = next((msg for msg in reversed(messages) if msg["role"] == role), None)
        if target is None:
            raise ValueError(f"Unsloth MLX: no {role} message for the {kind} column.")
        content = target["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        target["content"] = [{**part, "type": kind} for part in parts] + content


def encode_media(row, processor, model, side=None, eos_token=None):
    if not utils._is_vlm_model(model):
        raise ValueError("Unsloth MLX: media rows need a multimodal model loaded with its towers and processor.")
    utils.refuse_released_vision(model, "scoring media")
    prompt = _messages(row["prompt"], "user") if row.get("prompt") is not None else []
    completion = _messages(row[side], "assistant") if side else []
    if not prompt and side:
        start = max((i + 1 for i, msg in enumerate(completion) if msg["role"] == "user"), default=0)
        prompt, completion = completion[:start], completion[start:]
    for kind in ("image", "video", "audio"):
        shared = _columns(row, kind) + _columns(row, kind, "prompt")
        if prompt or shared:
            _place(prompt or completion, kind, shared, "user" if prompt or isinstance(row.get(side), list) else "assistant")
        if side:
            _place(completion, kind, _columns(row, kind, side), "assistant")
    messages = prompt + completion
    images, videos, video_kwargs = utils._extract_vlm_media(
        {}, messages, None, size_factor=utils._vlm_size_factor(processor), clip_frames=utils._vlm_clip_frames(processor),
    )
    audio = utils._extract_vlm_audio({}, messages, processor)
    videos = [np.stack([np.asarray(frame.convert("RGB")) for frame in clip]).transpose(0, 3, 1, 2)
              if isinstance(clip, (tuple, list)) and clip and hasattr(clip[0], "getpixel") else clip for clip in videos]
    messages, audio = utils._split_audio_past_the_window(messages, audio, processor)
    tools = row.get("tools")
    options = {"tools": json.loads(tools) if isinstance(tools, str) else tools} if tools else {}
    if eos_token:
        options["eos_token"] = eos_token
    options.update(row.get("chat_template_kwargs") or {})
    for name in ("tokenize", "add_generation_prompt"):  # the renderer sets these
        options.pop(name, None)
    text = utils._render_vlm_messages(processor, messages, add_generation_prompt=side is None, **options)
    if audio:
        utils._assert_text_carries_no_audio_delimiters([text], [audio], processor)
    inputs = utils._right_pad_vlm_rows(utils._processor_vlm_inputs(
        processor, [text], [images], None, truncation=False, padding_side="right", all_audio=[audio],
        all_videos=[videos], all_video_kwargs=[video_kwargs],
    ), processor)
    utils._assert_audio_runs_intact(inputs, [len(audio)], processor, None, truncated=False, clips=[audio])
    if images and inputs.get("pixel_values") is None:
        raise ValueError("Unsloth MLX: the processor returned no pixels for the images.")
    batch = utils._to_mx_vlm_batch(inputs)
    batch.pop(utils._RAW_INPUT_IDS_FOR_LABELS, None)
    batch = utils._prepare_vlm_batch_for_compile(batch, model.config, phase="content")
    for kind, items in (("image", images), ("video", videos)):
        if not items:
            continue
        marker = getattr(processor, kind + "_token", None)
        token = utils._config_get(model.config, kind + "_token_id")
        if token is None:
            token = utils._config_get(model.config, kind + "_token_index")
        ids = batch["input_ids"][0].tolist()
        # Phi-3 Vision encodes each image as a run of negative IDs.
        count = sum(t == token or (kind == "image" and t < 0) for t in ids)
        if (isinstance(marker, str) and marker and marker in text and text.count(marker) < len(items)) or (
            isinstance(token, int) and count < len(items)
        ):
            raise ValueError(f"Unsloth MLX: the processor or chat template dropped a {kind} placeholder.")
    return batch


def with_tokens(batch, ids, config, length=None):
    # Expansion runs once, positions only after the response and padding are in place.
    batch = dict(batch or {})
    prior = batch.get("input_ids")
    if prior is not None:
        extra = ids.shape[1] - prior.shape[1]
        if extra < 0:
            raise ValueError("Unsloth MLX: truncated a media prompt.")
        for key in utils._VLM_RELOCATABLE_SIDECAR_KEYS:
            if key in batch and batch[key].shape == prior.shape:
                batch[key] = mx.pad(batch[key], ((0, 0), (0, extra)))
        if extra and "cross_attention_mask" in batch:
            # Later tokens see the images the prompt's last token sees, as in generation.
            seen = batch["cross_attention_mask"]
            batch["cross_attention_mask"] = mx.concatenate([seen, mx.repeat(seen[:, -1:], extra, axis=1)], axis=1)
        positions = batch.get("position_ids")
        if extra and isinstance(positions, mx.array) and positions.shape[-1] == prior.shape[1]:
            # The processor's own positions, which the appended text continues.
            steps = positions.max() + mx.arange(1, extra + 1, dtype=positions.dtype)
            batch["position_ids"] = mx.concatenate([positions, mx.broadcast_to(steps, (*positions.shape[:-1], extra))], axis=-1)
    batch["input_ids"] = ids
    batch["attention_mask"] = mx.ones_like(ids) if length is None else (mx.arange(ids.shape[1])[None] < length).astype(mx.int32)
    return utils._prepare_vlm_batch_for_compile(batch, config, phase="positions")


@contextlib.contextmanager
def audio_merge(model, batch):
    config = getattr(model, "config", None)
    patched = (utils._vlm_batch_carries_audio(batch) and utils.audio_merge_patch_needed(config)
               and utils.install_audio_merge_patch(model, int(utils._config_get(config, "audio_token_id"))))
    try:
        yield
    finally:
        if patched:
            utils.remove_audio_merge_patch(model)


class MLXRewardModel(nn.Module):
    """A language model with a linear score head on a token's final hidden state, as ...ForSequenceClassification."""

    def __init__(self, model, num_labels=1, pad_token_id=None, seed=3407):
        super().__init__()
        from .generate import _restore_training_flags, _snapshot_training_flags
        from .loader import _text_hidden_size

        if utils._is_vlm_model(model):
            prepare_backbone(model)
            utils.freeze_audio_modules(model)
        hidden_size = _text_hidden_size(model)
        if not hidden_size:
            # Read the width off a hidden state (GPT-2's is n_embd), unless that path ends at the logits (GPT-NeoX).
            probe, modes = mx.array([[0]]), _snapshot_training_flags([module for _, module in model.named_modules()])
            model.eval()
            try:
                hidden, logits = _text_hidden_states(model, probe), model(probe)
            finally:
                _restore_training_flags(modes)
            hidden_size = hidden.shape[-1]
            if hidden.shape == logits.shape and mx.allclose(hidden, logits).item():
                raise ValueError("Unsloth MLX: cannot read this model's hidden states for a reward head.")
        self.model = model
        self.num_labels = int(num_labels)
        self.pad_token_id = pad_token_id
        std = float(_config_value(_model_config(model), "initializer_range", 0.02))
        self.score = nn.Linear(hidden_size, self.num_labels, bias=False)
        self.score.weight = std * mx.random.normal((self.num_labels, hidden_size), key=mx.random.key(seed))

    @property
    def hidden_size(self):
        return self.score.weight.shape[1]

    def hidden_states(self, input_ids):
        if utils._is_vlm_model(self.model):
            batch = input_ids if isinstance(input_ids, dict) else with_tokens(None, input_ids, self.model.config)
            with audio_merge(self.model, batch):
                hidden = utils._vlm_hidden_states(self.model, batch)
            if hidden.shape[:2] != batch["input_ids"].shape:
                raise ValueError("Unsloth MLX: cannot locate reward tokens after internal media expansion.")
            return hidden
        if isinstance(input_ids, dict):
            raise ValueError("Unsloth MLX: a text reward model cannot score media.")
        return _text_hidden_states(self.model, input_ids)

    def __call__(self, input_ids, indices=None):
        """Scores [rows, num_labels] in float32 at `indices`, by default each row's last non-padding token."""
        ids = input_ids["input_ids"] if isinstance(input_ids, dict) else input_ids
        if indices is None and self.pad_token_id is None and ids.shape[0] > 1:
            raise ValueError("Unsloth MLX: cannot score a batch of more than one row without a pad_token_id, as "
                             "transformers; set the reward model's pad_token_id.")
        if indices is None:
            indices = _sequence_ends(ids, self.pad_token_id)
        hidden = self.hidden_states(input_ids)
        rows = hidden[mx.arange(hidden.shape[0]), indices]
        return self.score(rows.astype(mx.float32))

    def token_scores(self, input_ids):
        return self.score(self.hidden_states(input_ids).astype(mx.float32))

    def training_run(self):
        from .utils import decoder_training

        return decoder_training(self.model, getattr(self, "gradient_checkpointing", True))

    def _head_config(self):
        config = _model_config(self.model)
        # A float16 model trains its embeddings as float32 masters; it reloads in float16.
        masters = [m._unsloth_full_module_dtype for _, m in self.model.named_modules() if getattr(m, "_unsloth_full_module_dtype", None)]
        floating = (value.dtype for _, value in tree_flatten(self.model.parameters()) if mx.issubdtype(value.dtype, mx.floating))
        return {
            "dtype": str(next(iter(masters), None) or next(floating, mx.bfloat16)).rsplit(".", 1)[-1],
            "num_labels": self.num_labels,
            "hidden_size": self.hidden_size,
            "pad_token_id": self.pad_token_id,
            "pooling": "last_non_pad_token",
            "multimodal": utils._is_vlm_model(self.model),
            "model_type": _config_value(config, "model_type"),
        }

    def save_head(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(folder / _HEAD_WEIGHTS), {"score.weight": self.score.weight})
        (folder / _HEAD_CONFIG).write_text(json.dumps(self._head_config(), indent=2), encoding="utf-8")

    def load_head(self, folder):
        folder = Path(folder)
        config = json.loads((folder / _HEAD_CONFIG).read_text(encoding="utf-8"))
        mine = self._head_config()
        for key in ("num_labels", "hidden_size", "model_type"):
            if config.get(key) != mine[key]:
                raise ValueError(
                    f"Unsloth MLX: the reward head in {folder} has {key}={config.get(key)!r}, "
                    f"but this model's is {mine[key]!r}."
                )
        weight = mx.load(str(folder / _HEAD_WEIGHTS))["score.weight"]
        self.score.weight = weight.astype(mx.float32)
        self.pad_token_id = config.get("pad_token_id", self.pad_token_id)
        mx.eval(self.score.weight)

    def save_pretrained(self, folder, tokenizer=None):
        """The language model's LoRA adapters (its merged weights when it has none) and the head beside them."""
        with _replacing_saved_model(folder, self.model) as scratch:
            _save_language_model(self.model, scratch, tokenizer)
            self.save_head(scratch)

    def save_pretrained_merged(self, folder, tokenizer=None):
        """Merge adapters into a transformers sequence classifier or a native MLX multimodal reward folder."""
        from transformers.models.auto.modeling_auto import MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES

        from .utils import _get_model_config

        tokenizer = tokenizer or getattr(self.model, "_tokenizer", None)
        if tokenizer is None:
            raise ValueError("Unsloth MLX: exporting a reward model needs its tokenizer.")
        if utils._is_vlm_model(self.model):
            with _replacing_saved_model(folder, self.model, keep_source=False) as scratch:
                self._export(scratch, tokenizer, None)
                self.save_head(scratch)
            return
        model_type = _get_model_config(self.model).get("model_type")
        architecture = MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES.get(model_type)
        if architecture is None:
            raise NotImplementedError(f"Unsloth MLX: transformers has no sequence classifier for {model_type!r}.")
        with _replacing_saved_model(folder, self.model, keep_source=False) as scratch:
            self._export(scratch, tokenizer, architecture)
            _check_transformers_layout(scratch, model_type)

    def _export(self, folder, tokenizer, architecture):
        from .generate import _restore_training_flags, _snapshot_training_flags
        from .loader import _refuse_offloaded
        from .utils import save_merged_model

        _refuse_offloaded(self.model, "saving full weights", needs_vision=False)
        modes = _snapshot_training_flags([module for _, module in self.model.named_modules()])
        try:
            save_merged_model(self.model, tokenizer, folder, dequantize=True, base_names=architecture is not None)
            _resave_tokenizer(folder, tokenizer)
        finally:
            _restore_training_flags(modes)
        for name in _SAVED_MODEL_FILES - {"config.json"}:  # copied from the source folder, they would make it read as native
            (folder / name).unlink(missing_ok=True)
        if architecture is None:
            return
        # transformers reads model.safetensors before the index, so a single shard takes the head itself.
        shard = "model.safetensors" if (folder / "model.safetensors").is_file() else "model-score.safetensors"
        weights = dict(mx.load(str(folder / shard))) if shard == "model.safetensors" else {}
        weights["score.weight"] = self.score.weight.astype(next(iter(weights.values()), self.score.weight).dtype)
        mx.save_safetensors(str(folder / shard), weights, {"format": "pt"})
        index = folder / "model.safetensors.index.json"
        if index.is_file():
            data = json.loads(index.read_text(encoding="utf-8"))
            data["weight_map"]["score.weight"] = shard
            index.write_text(json.dumps(data, indent=2), encoding="utf-8")
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        config["architectures"] = [architecture]
        config["num_labels"], config["pad_token_id"] = self.num_labels, self.pad_token_id
        config["id2label"] = {str(index): f"LABEL_{index}" for index in range(self.num_labels)}
        config["label2id"] = {label: int(index) for index, label in config["id2label"].items()}
        (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    def save_checkpoint(self, folder):
        from .utils import save_trainable

        save_trainable(self, folder)
        (Path(folder) / _HEAD_CONFIG).write_text(json.dumps(self._head_config(), indent=2), encoding="utf-8")

    def load_checkpoint(self, folder):
        from .utils import load_trainable

        load_trainable(self, folder)


def _read_config(name, filename, revision=None, token=None):
    local = Path(os.fspath(name)) / filename
    if local.is_file():
        return json.loads(local.read_text(encoding="utf-8"))
    if Path(os.fspath(name)).is_dir():
        return None
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(os.fspath(name), filename, revision=revision, token=token)
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _holds_adapters_over_itself(name, folder):
    """`name` is `folder`, or another local folder with adapters saved over its own weights."""
    path = Path(os.fspath(name))
    if path.resolve() == Path(folder).resolve():
        return True
    config = _read_config(path, "adapter_config.json") if path.is_dir() else None
    return bool(config and config.get("base_model_name_or_path")) and Path(config["base_model_name_or_path"]).resolve() == path.resolve()


def _absolute_base(model):
    """Local base and source folders as absolute paths, resolved where they were loaded, so later saves name (and keep)
    the same folders."""
    for name in ("_hf_repo", "_src_path"):
        path = getattr(model, name, None)
        if path and Path(path).is_dir():
            setattr(model, name, str(Path(path).resolve()))
    return model


def _is_classifier(name, revision=None, token=None):
    config = _read_config(name, "config.json", revision, token) or {}
    return any(a.endswith(_SEQUENCE_CLASSIFICATION) for a in config.get("architectures") or ())


def _hf_reward_kind(name, revision=None, token=None):
    """'peft' for a PEFT SEQ_CLS adapter, 'transformers' for a ``*ForSequenceClassification`` checkpoint, else None;
    reads only the configs, from the folder or the Hub."""
    adapter = _read_config(name, "adapter_config.json", revision, token)
    if adapter is not None:
        return "peft" if str(adapter.get("task_type") or "").upper() == "SEQ_CLS" else None
    return "transformers" if _is_classifier(name, revision, token) else None


# PEFT adds these to every SEQ_CLS adapter's modules_to_save, whether or not the model has them.
_PEFT_HEADS = ("score", "classifier", "pre_classifier")
# mlx-lm's download patterns leave out adapter weights.
_CLASSIFIER_FILES = ["*.json", "*.safetensors", "*.py", "*.txt", "*.jinja", "*.tiktoken", "tokenizer.model"]


def _download(name, revision=None, token=None):
    from .loader import _mlx_download, _temporary_hf_token_env

    with _temporary_hf_token_env(token):
        return Path(_mlx_download(os.fspath(name), revision=revision, allow_patterns=_CLASSIFIER_FILES))


def _causal_copy(source, kind, scratch, token=None):
    """Write into `scratch` a classifier ("transformers"), a PEFT SEQ_CLS adapter ("peft") or MLX adapters ("adapter")
    as a causal model: links to its files, the score head taken out of the weights, and an adapter's base, when that
    is itself a classifier, as its own causal copy. Returns the head, the source's config and that base."""
    from .loader import _adapter_base_revision

    scratch.mkdir(parents=True, exist_ok=True)
    head, base = None, None
    weights = "model*.safetensors" if kind == "transformers" else "adapter_model.safetensors"
    for item in source.iterdir():
        if (item.name in ("config.json", "adapter_config.json") or not (item.is_file() or item.name in _CHAT_TEMPLATES)
                or (kind == "transformers" and item.name in _SAVED_MODEL_FILES)):
            continue
        tensors = mx.load(str(item)) if item.match(weights) else {}
        score = next((key for key in tensors if key.endswith("score.weight")), None)
        if score is None:
            (scratch / item.name).symlink_to(item.resolve())
            continue
        head = tensors.pop(score)
        mx.save_safetensors(str(scratch / item.name), tensors, {"format": "pt"})
    if head is None and kind != "adapter":
        raise ValueError(f"Unsloth MLX: {source} has no score.weight for a reward head.")
    config_name = "config.json" if kind == "transformers" else "adapter_config.json"
    config = json.loads((source / config_name).read_text(encoding="utf-8"))
    rewritten = dict(config)
    if kind == "transformers":
        rewritten["architectures"] = [a.replace(_SEQUENCE_CLASSIFICATION, "ForCausalLM") for a in config["architectures"]]
        # A classifier ships no output head; tying it to the embeddings lets the causal model load without one.
        rewritten["tie_word_embeddings"] = True
    else:
        if kind == "peft":
            rewritten["task_type"] = "CAUSAL_LM"
            rewritten["modules_to_save"] = [m for m in config.get("modules_to_save") or () if m not in _PEFT_HEADS] or None
        name, revision = config.get("base_model_name_or_path"), _adapter_base_revision(config) or config.get("revision")
        if name and _is_classifier(name, revision, token):
            base = (name, revision, _download(name, revision, token))
            _causal_copy(base[2], "transformers", scratch / "base")
        elif name and _holds_adapters_over_itself(name, source):
            # Adapters saved into their base's folder: the base is that folder's other files.
            base = (name, revision, Path(os.fspath(name)))
            (scratch / "base").mkdir()
            for item in base[2].iterdir():
                if (item.is_file() or item.name in _CHAT_TEMPLATES) and (item.name == "config.json" or item.name not in _SAVED_MODEL_FILES):
                    (scratch / "base" / item.name).symlink_to(item.resolve())
        if base is not None:
            rewritten["base_model_name_or_path"] = str(scratch / "base")
            for key in ("base_model_revision", "base_model_commit_hash", "revision"):
                rewritten.pop(key, None)
        elif (source / "config.json").is_file():
            (scratch / "config.json").symlink_to((source / "config.json").resolve())
    (scratch / config_name).write_text(json.dumps(rewritten), encoding="utf-8")
    return head, config, base


def _load_causal_copy(source, kind, kwargs, name=None, revision=None):
    """Load `source` through `_causal_copy`, recording where it (or its classifier base) came from, so adapters saved
    over it name that base and revision."""
    import tempfile

    from .loader import FastMLXModel

    with tempfile.TemporaryDirectory() as scratch:
        head, config, base = _causal_copy(source, kind, Path(scratch), kwargs.get("token"))
        model, tokenizer = FastMLXModel.from_pretrained(scratch, **kwargs)
        mx.eval(model.parameters())
    if kind == "transformers":
        base = (name, revision, source)
    if base is not None:
        model._hf_repo, model._unsloth_base_revision, model._src_path = os.fspath(base[0]), base[1], str(base[2])
        model._unsloth_base_commit_hash = None
    return _absolute_base(model), tokenizer, head, config


def _load_sequence_classifier(name, kind, num_labels, kwargs):
    """A transformers sequence classifier, or a PEFT SEQ_CLS adapter, as a causal model plus its score head."""
    revision = kwargs.pop("revision", None)
    source = _download(name, revision, kwargs.get("token"))
    kwargs.setdefault("load_in_4bit", False)
    kwargs.setdefault("text_only", True)
    model, tokenizer, head, config = _load_causal_copy(source, kind, kwargs, name, revision)
    if kind == "peft":
        from .utils import _get_model_config

        config = _get_model_config(model)
        tokenizer = _saved_tokenizer(model, source, tokenizer, kwargs.get("trust_remote_code", False))
    pad = config.get("pad_token_id")
    reward_model = MLXRewardModel(model, num_labels=int(head.shape[0]), pad_token_id=pad)
    reward_model.score.weight = head.astype(mx.float32)
    if kind == "peft" and pad is None:  # adapters do not record the pad they trained with: TRL's is the tokenizer's
        reward_model.pad_token_id = _hf_tokenizer(tokenizer).pad_token_id
    reward_model.eval()
    return reward_model, tokenizer


def load_reward_model(path, num_labels=None, **kwargs):
    """A reward model: one `MLXRewardModel.save_pretrained` wrote (its base with adapters, or its weights, and the
    head), a transformers ``*ForSequenceClassification`` checkpoint, or a PEFT SEQ_CLS adapter, by path or Hub name."""
    from .loader import FastMLXModel, _adapter_base_revision

    folder, hub = Path(path), None
    if not folder.is_dir() and _read_config(path, _HEAD_CONFIG, kwargs.get("revision"), kwargs.get("token")) is not None:
        hub = (os.fspath(path), kwargs.pop("revision", None))
        folder = path = _download(*hub, kwargs.get("token"))
    if not (folder / _HEAD_CONFIG).is_file():
        kind = _hf_reward_kind(path, kwargs.get("revision"), kwargs.get("token"))
        if kind is None:
            raise FileNotFoundError(
                f"Unsloth MLX: {path} holds no reward head ({_HEAD_CONFIG}), sequence classifier or SEQ_CLS adapter."
            )
        return _load_sequence_classifier(path, kind, num_labels, kwargs)
    saved = json.loads((folder / _HEAD_CONFIG).read_text(encoding="utf-8"))
    kwargs.setdefault("dtype", saved.get("dtype"))
    kwargs.setdefault("text_only", not saved.get("multimodal", False))
    if saved.get("multimodal") and kwargs["text_only"]:
        raise ValueError("Unsloth MLX: this reward head was saved with media towers. Load it without text_only=True.")
    adapter = folder / "adapter_config.json"
    config = json.loads(adapter.read_text(encoding="utf-8")) if adapter.is_file() else {}
    if not adapter.is_file():
        kwargs.setdefault("load_in_4bit", False)
    base = config.get("base_model_name_or_path")
    if base and (_holds_adapters_over_itself(base, folder) or _is_classifier(base, _adapter_base_revision(config), kwargs.get("token"))):
        model, tokenizer, _, _ = _load_causal_copy(folder, "adapter", kwargs)
    else:
        model, tokenizer = FastMLXModel.from_pretrained(str(path), **kwargs)
        _absolute_base(model)
    if hub is not None and not adapter.is_file():  # full weights: adapters trained on them name the repo, not the cache
        model._hf_repo, model._unsloth_base_revision = hub
    if adapter.is_file():
        tokenizer = _saved_tokenizer(model, folder, tokenizer, kwargs.get("trust_remote_code", False))
    reward_model = MLXRewardModel(model, num_labels=num_labels or saved.get("num_labels", 1))
    reward_model.load_head(folder)
    reward_model.eval()
    return reward_model, tokenizer


def _saved_tokenizer(model, folder, tokenizer, trust_remote_code=False):
    """The tokenizer saved with adapters, which may hold a chat template's added tokens; the base's embedding tables
    grow to the trained rows as they did in training."""
    if not (folder / "tokenizer_config.json").is_file():
        return tokenizer
    from mlx_lm.utils import load_tokenizer

    from .loader import _complete_mlx_vlm_processor_runtime, _mlx_tokenizer_loading_scope

    with _mlx_tokenizer_loading_scope(trust_remote_code):
        restored = load_tokenizer(folder, {"trust_remote_code": trust_remote_code},
                                  eos_token_ids=getattr(tokenizer, "eos_token_ids", None))
    if utils._is_vlm_model(model):
        hf = _hf_tokenizer(restored)
        if hasattr(tokenizer, "tokenizer"):
            if (folder / "processor_config.json").is_file() or (folder / "preprocessor_config.json").is_file():
                with _mlx_tokenizer_loading_scope(trust_remote_code):
                    assets = type(tokenizer).from_pretrained(str(folder), trust_remote_code=trust_remote_code)
                for old, new in ((tokenizer, assets), (_hf_tokenizer(tokenizer), _hf_tokenizer(assets))):
                    for name, value in vars(old).items():
                        if name.startswith("_unsloth_"):
                            setattr(new, name, value)
                tokenizer = assets
            else:
                tokenizer.tokenizer = hf
            if hasattr(tokenizer, "chat_template") and not tokenizer.chat_template:
                tokenizer.chat_template = hf.chat_template
        else:
            # Legacy processors are tokenizers with a bound image preprocessor.
            for name in ("image_processor", utils._LEGACY_IMAGE_SPEC, "_unsloth_model_type"):
                if hasattr(tokenizer, name):
                    setattr(hf, name, getattr(tokenizer, name))
            tokenizer = hf
        model._processor = model._tokenizer = _complete_mlx_vlm_processor_runtime(tokenizer, folder)
    else:
        model._tokenizer = restored
    size = len(_hf_tokenizer(model._tokenizer).get_vocab())
    if size > _config_value(_model_config(model), "vocab_size", size):
        _grow_embeddings(model, size)
        _set_vocab_size(model, size)
    return model._tokenizer


def _load_named_model(name, args, quantization_config=None, peft_config=None):
    """TRL's `model` given by name or path: a saved reward model as saved, else a language model loaded as TRL loads
    it (full precision for full fine-tuning, `quantization_config` for adapters)."""
    from .loader import FastMLXModel

    kwargs = dict(getattr(args, "model_init_kwargs", None) or {})
    if quantization_config is not None:
        if "quantization_config" in kwargs:
            raise ValueError("Unsloth MLX: set quantization_config either on the trainer or in model_init_kwargs.")
        kwargs["quantization_config"] = quantization_config
    if kwargs.get("quantization_config") is not None and peft_config is None:
        raise ValueError("Unsloth MLX: a quantized model trains through adapters; pass peft_config as well.")
    dtype = kwargs.pop("torch_dtype", None) or kwargs.pop("dtype", None)
    if dtype is not None and not isinstance(dtype, (str, mx.Dtype)):
        dtype = str(dtype).rsplit(".", 1)[-1]
    if dtype not in (None, "auto"):
        kwargs["dtype"] = dtype
    kwargs.setdefault("trust_remote_code", bool(getattr(args, "trust_remote_code", False)))
    source = (name, kwargs.get("revision"), kwargs.get("token"))
    if _is_reward_folder(*source):
        if peft_config is None and _read_config(name, "adapter_config.json", *source[1:]) is None:
            kwargs = {"full_finetuning": True, **kwargs}
        return load_reward_model(name, **kwargs)
    kwargs = {"load_in_4bit": False, "full_finetuning": peft_config is None, **kwargs}
    model, tokenizer = FastMLXModel.from_pretrained(os.fspath(name), **kwargs)
    return _absolute_base(model), tokenizer


def _is_reward_folder(name, revision=None, token=None):
    return _read_config(name, _HEAD_CONFIG, revision, token) is not None or _hf_reward_kind(name, revision, token) is not None


def _pattern_targets(model, pattern):
    """PEFT matches a string target_modules as a regex over full module names; MLX LoRA targets leaf names, so the
    pattern must pick every linear of each leaf name it picks. A pattern matching nothing stays a bare name."""
    import re

    from .utils import _get_text_model

    # Over the text model's linears (experts too), named from the full model as PEFT names them: LoRA here trains
    # the text model, so a vision tower's projections of the same name are not missed targets.
    text = next(name for name, module in model.named_modules() if module is _get_text_model(model))
    linears = [name for name, module in model.named_modules()
               if type(module).__name__.endswith("Linear") and (not text or name.startswith(text + "."))]
    picked = {name for name in linears if re.fullmatch(pattern, name)}
    leaves = {name.rsplit(".", 1)[-1] for name in picked}
    if not picked:
        return pattern
    if any(name.rsplit(".", 1)[-1] in leaves and name not in picked for name in linears):
        raise NotImplementedError(
            f"Unsloth MLX: target_modules={pattern!r} picks only some {sorted(leaves)} layers; MLX LoRA targets "
            "every layer of a name."
        )
    return sorted(leaves)


_LORA_OPTIONS = {
    "r", "lora_alpha", "lora_dropout", "target_modules", "use_rslora", "use_dora", "init_lora_weights", "modules_to_save",
    "bias", "task_type", "peft_type", "auto_mapping", "peft_version", "base_model_name_or_path", "revision",
    "fan_in_fan_out", "runtime_config", "megatron_core", "qalora_group_size",
}


def _media_targets(model, target):
    import re

    from .loader import _lora_name_matches_target, _mlx_language_layers, _resolve_projector_group, _resolve_vision_group

    owner, _, path, tower = _resolve_vision_group(model)
    projectors = _resolve_projector_group(model, owner, tower, path)
    # Properties such as Phi-3's vision_model can alias a differently named registered subtree.
    registered = {id(module): name for name, module in model.named_modules()}
    path = registered.get(id(tower), path)
    projector = {registered.get(id(module), name): name for _, _, name, module in projectors}
    language = utils._get_text_model(model)
    text = registered.get(id(language))
    local = {id(module): key for layer in _mlx_language_layers(language) for key, module in layer.named_modules()}
    groups, wrapped = {}, {}
    for name, module in model.named_modules():
        if not type(module).__name__.endswith("Linear"):
            continue
        if name.endswith(".linear") and name[:-7] in groups:
            wrapped[name[:-7]] = name
            continue
        if any(name == root or name.startswith(root + ".") for root in projector):
            groups[name] = "train_projector"
        elif path and name.startswith(path + "."):
            groups[name] = "train_vision"
        elif id(module) in local or (text and name.startswith(text + ".")) or name == "lm_head":
            groups[name] = "finetune_language_layers"
    explicit = {target} if isinstance(target, str) else set(target)
    if "all-linear" in explicit:
        selected = {name for name in groups if "lm_head" in explicit or name.split(".")[-1] != "lm_head"}
    elif isinstance(target, str):
        selected = {name for name in groups if re.fullmatch(target, name)}
    else:
        selected = {name for name in groups if any(name == key or name.endswith("." + key) for key in target)}
        selected.update(name for name, group in groups.items()
                        if group == "finetune_language_layers" and _lora_name_matches_target(name, explicit))
    if not selected and "embed_tokens" not in explicit:
        raise ValueError(f"Unsloth MLX: {target!r} matches no language, vision or projector linear layers.")
    active = {groups[name] for name in selected}
    flags = {key: key in active for key in ("train_vision", "train_projector", "finetune_language_layers")}
    if flags["train_projector"]:
        flags["_projector_paths"] = {
            alias + wrapped.get(name, name)[len(root):] for root, alias in projector.items()
            for name in selected if name == root or name.startswith(root + ".")
        }
    # Layer-local paths avoid a language q_proj alias matching every fused vision qkv.
    targets = explicit & {"embed_tokens", "lm_head"}
    for name, module in model.named_modules():
        if name in selected:
            if groups[name] == "train_vision":
                targets.add(wrapped.get(name, name).removeprefix(path + "."))
            elif groups[name] == "finetune_language_layers":
                if id(module) in local or name.split(".")[-1] == "lm_head":
                    targets.add(local.get(id(module), "lm_head"))
                else:
                    flags.setdefault("_extra_language_paths", set()).add(wrapped.get(name, name).removeprefix(text + "."))
    if flags.get("_extra_language_paths") and not targets - {"embed_tokens", "lm_head"}:
        flags["finetune_language_layers"] = False
    return sorted(targets or selected), flags, {wrapped.get(name, name) for name in selected}


def _apply_peft_config(model, peft_config, train_embeddings=False):
    """PEFT's LoraConfig as the same LoRA (or DoRA) through `FastMLXModel.get_peft_model`."""
    from .loader import FastMLXModel
    from .utils import iter_mlx_lora_modules

    kind = getattr(peft_config, "peft_type", "LORA")
    kind = str(getattr(kind, "value", kind)).upper()
    if kind != "LORA":
        raise NotImplementedError(f"Unsloth MLX: peft_config must be a LoraConfig; MLX trains LoRA and DoRA, not {kind}.")
    if next(iter(iter_mlx_lora_modules(model)), None) is not None:
        raise ValueError("Unsloth MLX: the model already has LoRA adapters; pass it without peft_config, as TRL requires.")
    defaults = type(peft_config)() if is_dataclass(peft_config) else None
    unsupported = [
        option.name for option in (fields(defaults) if defaults else ()) if option.name not in _LORA_OPTIONS
        and getattr(peft_config, option.name) != getattr(defaults, option.name)
        and (getattr(peft_config, option.name) or getattr(defaults, option.name))
    ] + (["bias"] if getattr(peft_config, "bias", "none") not in (None, "none") else [])
    if unsupported:
        raise NotImplementedError(f"Unsloth MLX: LoraConfig {', '.join(unsupported)} are not supported on MLX.")
    if getattr(model, "_unsloth_full_finetuning", False):
        raise ValueError("Unsloth MLX: the model was loaded with full_finetuning=True, which trains no LoRA; load it "
                         "without full_finetuning to use peft_config.")
    target = getattr(peft_config, "target_modules", None)
    if target is None:
        from peft.utils.constants import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING as defaults

        from .utils import _get_model_config

        config = _get_model_config(model)
        model_type = config.get("model_type")
        target = defaults.get(model_type) or defaults.get((config.get("text_config") or {}).get("model_type"))
        if target is None:
            raise ValueError(f"Unsloth MLX: LoraConfig needs target_modules for {model_type}, as PEFT does.")
    flags, selected = {}, None
    if utils._is_vlm_model(model):
        prepare_backbone(model)
        target, flags, selected = _media_targets(model, target)
    elif isinstance(target, str) and target != "all-linear":
        target = _pattern_targets(model, target)
    # A SEQ_CLS task saves the score head with the adapters; the reward head trains and saves on its own here.
    keep = [name for name in getattr(peft_config, "modules_to_save", None) or () if name not in _PEFT_HEADS]
    if train_embeddings and "embed_tokens" not in keep:
        # TRL trains a cloned template's new token rows; MLX trains the embedding they live in.
        keep.append("embed_tokens")
    leaves, trainable = model.leaf_modules(), [name for name, _ in tree_flatten(model.trainable_parameters())]
    try:
        adapted = FastMLXModel.get_peft_model(
            model, r=peft_config.r, lora_alpha=peft_config.lora_alpha, lora_dropout=peft_config.lora_dropout,
            target_modules=sorted(target) if isinstance(target, (set, frozenset)) else target,
            use_rslora=bool(getattr(peft_config, "use_rslora", False)), use_dora=bool(getattr(peft_config, "use_dora", False)),
            init_lora_weights=getattr(peft_config, "init_lora_weights", True), modules_to_save=keep or None,
            use_gradient_checkpointing=False, **flags,
        )
        if selected is not None and {name for name, _ in iter_mlx_lora_modules(adapted)} != selected:
            raise NotImplementedError("Unsloth MLX: these PEFT targets cannot be represented by MLX's layer groups.")
        return adapted
    except BaseException:
        # Put back the model as it came: every module the attempt replaced, and what was trainable.
        model.update_modules(leaves)
        model.freeze()
        modules = dict(model.named_modules())
        for name in trainable:
            owner, _, key = name.rpartition(".")
            modules[owner].unfreeze(recurse=False, keys=[key])
        raise


def _resize_token_embeddings(model, size):
    """Grow the text model's input embeddings (and an untied output head) to `size` rows, new rows at the mean row."""
    if not _grow_embeddings(model, size):
        raise NotImplementedError("Unsloth MLX: cannot find this model's token embeddings to add the template's tokens.")
    _set_vocab_size(model, size)


def _grow_embeddings(model, size):
    from .loader import _cast_embedding_output
    from .utils import _get_text_model

    text, config = _get_text_model(model), _model_config(model)
    # Only token-indexed tables: learned position tables (GPT-2's wpe) keep their rows.
    indexed = {_config_value(config, "vocab_size"), _config_value(config, "vocab_size_per_layer_input")}
    grown = []
    for name, module in text.named_modules():
        if not isinstance(module, (nn.Embedding, nn.QuantizedEmbedding, nn.Linear, nn.QuantizedLinear)):
            continue
        rows, leaf = module.weight.shape[0], name.rsplit(".", 1)[-1]
        # The output head sits on the text model itself: lm_head, InternLM2's output, GPT-NeoX's embed_out.
        is_head = isinstance(module, (nn.Linear, nn.QuantizedLinear)) and "." not in name
        if rows >= size or rows not in indexed or leaf in ("wpe", "embed_positions", "position_embeddings") or not (
            is_head or isinstance(module, (nn.Embedding, nn.QuantizedEmbedding))
        ):
            continue
        weight = module.weight
        if isinstance(module, (nn.QuantizedEmbedding, nn.QuantizedLinear)):
            weight = mx.dequantize(weight, module.scales, module.get("biases"), module.group_size, module.bits,
                                   mode=getattr(module, "mode", "affine"))
        fill = mx.broadcast_to(weight.astype(mx.float32).mean(axis=0, keepdims=True), (size - rows, weight.shape[1]))
        weight = mx.concatenate([weight, fill.astype(weight.dtype)])
        if is_head:
            bias = module.get("bias")
            replacement = nn.Linear(weight.shape[1], size, bias=bias is not None)
            if bias is not None:  # Phi's head has one
                replacement.bias = mx.concatenate([bias, mx.broadcast_to(bias.mean(keepdims=True), (size - rows,)).astype(bias.dtype)])
        else:
            replacement = nn.Embedding(size, weight.shape[1])
        replacement.weight = weight
        if getattr(module, "_unsloth_full_module_dtype", None):
            _cast_embedding_output(replacement, module._unsloth_full_module_dtype)
        if "weight" not in module.trainable_parameters():
            replacement.freeze()  # a grown table trains only if the one it replaces did
        grown.append((name, replacement))
    if grown:
        text.update_modules(tree_unflatten(grown))
    return grown


def _set_vocab_size(model, size):
    from .utils import _get_text_model

    for owner in (_get_text_model(model), model):
        for config in (getattr(owner, name, None) for name in ("args", "config", "_config")):
            for holder in (config, config.get("text_config") if isinstance(config, dict) else None):
                # Gemma's per-layer input table grows with the token embeddings (every table smaller than `size` does).
                for key in ("vocab_size", "vocab_size_per_layer_input"):
                    value = holder.get(key) if isinstance(holder, dict) else getattr(holder, key, None)
                    if value is None or (key != "vocab_size" and value >= size):
                        continue
                    holder.__setitem__(key, size) if isinstance(holder, dict) else setattr(holder, key, size)


def _apply_chat_template_path(model, tokenizer, path):
    """TRL's chat_template_path: a .jinja/.j2 file sets the template; a tokenizer name or folder clones its template,
    adds its added tokens and EOS, and grows the embeddings to a multiple of 64. Returns the added token ids."""
    hf = _hf_tokenizer(tokenizer)
    if os.path.isfile(path) and str(path).endswith((".jinja", ".j2")):
        hf.chat_template = Path(path).read_text(encoding="utf-8")
        return []
    from transformers import AddedToken, AutoTokenizer

    source = AutoTokenizer.from_pretrained(path)
    hf.chat_template = source.get_chat_template()
    added = [token for token in source.added_tokens_decoder.values() if token.content not in hf.get_vocab()]
    hf.add_tokens(added)
    hf.eos_token = source.eos_token
    size = -(-len(hf.get_vocab()) // 64) * 64
    if size > _config_value(_model_config(model), "vocab_size", 0):
        _resize_token_embeddings(model, size)
        index = 0
        while len(hf.get_vocab()) < size:
            hf.add_tokens(AddedToken(f"<extra_id_{index}>"))
            index += 1
    return [hf.convert_tokens_to_ids(token.content) for token in added]


@dataclass(init=False)
class MLXRewardConfig(MLXTrainingConfig):
    """TRL RewardConfig's fields; ``max_length`` drops pairs either side of which is longer, as TRL filters them."""

    disable_dropout: bool = field(default=True, kw_only=True)
    per_device_eval_batch_size: int | None = field(default=8, kw_only=True)
    max_length: int | None = field(default=1024, kw_only=True)
    eos_token: str | None = field(default=None, kw_only=True)
    pad_token: str | None = field(default=None, kw_only=True)
    center_rewards_coefficient: float | None = field(default=None, kw_only=True)
    dataset_num_proc: int | None = field(default=None, kw_only=True)
    model_init_kwargs: dict | None = field(default=None, kw_only=True)
    remove_unused_columns: bool = field(default=True, kw_only=True)
    trust_remote_code: bool = field(default=False, kw_only=True)
    chat_template_path: str | None = field(default=None, kw_only=True)
    pad_to_multiple_of: int | str | None = field(default=None, kw_only=True)
    # Unified memory has no separate host memory to offload activations to; accepted for TRL's configs.
    activation_offloading: bool = field(default=False, kw_only=True)


# Pre-tokenized columns across TRL releases: >=0.29, 0.24-0.28, <=0.23.
_TOKENIZED_COLUMNS = (
    ("chosen_ids", "rejected_ids"),
    ("chosen_input_ids", "rejected_input_ids"),
    ("input_ids_chosen", "input_ids_rejected"),
)


def _is_messages(value):
    return isinstance(value, list) and (not value or isinstance(value[0], dict))


def _encode(tokenizer, value, row, eos_token=None):
    hf = _hf_tokenizer(tokenizer)
    if _is_messages(value):
        tools = row.get("tools")
        tools = json.loads(tools) if isinstance(tools, str) else tools
        kwargs = {"tools": tools, **({"eos_token": eos_token} if eos_token else {}), **(row.get("chat_template_kwargs") or {})}
        if not getattr(hf, "chat_template", None) and utils._has_chat_template(tokenizer):  # some processors keep the template to themselves
            text = utils._render_vlm_messages(tokenizer, value, **kwargs)
            limits = {name: kwargs[name] for name in ("truncation", "max_length") if name in kwargs}
            return list(hf(text=text, add_special_tokens=False, **limits)["input_ids"])
        # Text templates expect strings where a message holds a list of text parts.
        value = [utils._normalize_mlx_messages([m])[0] if isinstance(m.get("content"), list) else m for m in value]
        ids = hf.apply_chat_template(value, tokenize=True, **kwargs)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    return list(hf(text=value)["input_ids"])


class _PreparedRow(dict):
    """A row `prepare_reward_dataset` returned, which it passes through when given again."""


def prepare_reward_dataset(dataset, tokenizer, *, max_length=1024, eos_token=None, keep_columns=False, model=None):
    """TRL RewardTrainer's preprocessing: rows of ``chosen_ids``, ``rejected_ids`` and ``margin`` when given, and the
    dataset's other columns under ``columns`` when `keep_columns`."""
    eos = eos_token or _hf_tokenizer(tokenizer).eos_token
    rows = []
    for row in dataset:
        if isinstance(row, _PreparedRow):
            if max_length is None or max(len(row["chosen_ids"]), len(row["rejected_ids"])) <= max_length:
                rows.append(row)
            continue
        row = dict(row)
        columns = next(((c, r) for c, r in _TOKENIZED_COLUMNS if c in row and r in row), None)
        media = has_media(row)
        if media and columns is not None:
            raise ValueError("Unsloth MLX: pass raw chosen and rejected messages with media, not pretokenized IDs.")
        if media:
            chosen, rejected = (encode_media(row, tokenizer, model, side, eos_token)["input_ids"][0].tolist()
                                for side in ("chosen", "rejected"))
        elif columns is not None:
            masks = (row.get("attention_mask_chosen"), row.get("attention_mask_rejected"))
            chosen, rejected = (
                [int(token) for token, keep in zip(row[name], [1] * len(row[name]) if mask is None else mask, strict=True) if keep]
                for name, mask in zip(columns, masks)
            )
        else:
            if "chosen" not in row or "rejected" not in row:
                raise ValueError(
                    "Unsloth MLX RewardTrainer: each row needs chosen and rejected (with an optional prompt), "
                    "or tokenized chosen_ids and rejected_ids."
                )
            pair = [row["chosen"], row["rejected"]]
            if not _is_messages(pair[0]):
                # TRL appends EOS to text completions, so the reward reads the end of the answer.
                pair = [text if text.endswith(eos) else text + eos for text in pair]
            if "prompt" in row and row["prompt"] is not None:
                pair = [row["prompt"] + part for part in pair]
            chosen, rejected = (_encode(tokenizer, part, row, eos_token) for part in pair)
        if max_length is not None and max(len(chosen), len(rejected)) > max_length:
            continue
        item = _PreparedRow(chosen_ids=chosen, rejected_ids=rejected)
        if media:
            item["media"] = row
        if row.get("margin") is not None:
            item["margin"] = float(row["margin"])
        if keep_columns:
            item["columns"] = {name: value for name, value in row.items() if name not in item}
        rows.append(item)
    if not rows:
        raise ValueError(
            f"Unsloth MLX RewardTrainer: no pair fits max_length={max_length}; raise it or shorten the rows."
        )
    return rows


def _pair_rewards(rewards):
    half = rewards.shape[0] // 2
    return rewards[:half, 0], rewards[half:, 0]


def reward_loss(chosen, rejected, margin=None, center_rewards_coefficient=None):
    """-logsigmoid(chosen - rejected - margin), plus TRL's centering term."""
    difference = chosen - rejected
    if margin is not None:
        difference = difference - margin
    loss = -nn.log_sigmoid(difference).mean()
    if center_rewards_coefficient is not None:
        loss = loss + center_rewards_coefficient * ((chosen + rejected) ** 2).mean()
    return loss


def _host(value):
    if not hasattr(value, "detach"):
        return value
    value = value.detach().cpu()
    return value.float() if value.is_floating_point() else value  # NumPy has no bfloat16


_COLLATED_FIELDS = {"input_ids_chosen", "input_ids_rejected", "attention_mask_chosen", "attention_mask_rejected",
                    "input_ids", "attention_mask", "margin"}


def _collated_pairs(collator, items):
    """Run a custom collator on TRL's tokenized rows (every release's column names) and read back each pair's tokens
    and margin; its attention mask marks the tokens, so either padding side works."""
    features = []
    for item in items:
        chosen, rejected = item["chosen_ids"], item["rejected_ids"]
        feature = {**item.get("columns", {}), "chosen_ids": chosen, "rejected_ids": rejected, "chosen_input_ids": chosen,
                   "rejected_input_ids": rejected, "input_ids_chosen": chosen, "input_ids_rejected": rejected,
                   "attention_mask_chosen": [1] * len(chosen), "attention_mask_rejected": [1] * len(rejected)}
        if item.get("margin") is not None:
            feature["margin"] = item["margin"]
        features.append(feature)
    result = collator(features)
    if has_media(result):
        raise ValueError("Unsloth MLX: custom collators cannot supply media alongside tokenized reward pairs.")
    batch = {key: np.asarray(_host(value)) for key, value in result.items() if key in _COLLATED_FIELDS
             and value is not None and not isinstance(value, bool)}
    if "input_ids_chosen" in batch:
        ids = [batch["input_ids_chosen"], batch["input_ids_rejected"]]
        masks = [batch.get("attention_mask_chosen"), batch.get("attention_mask_rejected")]
    else:
        half = batch["input_ids"].shape[0] // 2
        mask = batch.get("attention_mask")
        ids = [batch["input_ids"][:half], batch["input_ids"][half:]]
        masks = [None, None] if mask is None else [mask[:half], mask[half:]]
    rows = []
    for index in range(len(items)):
        pair = [
            [int(token) for token, keep in zip(side[index], np.ones_like(side[index]) if mask is None else mask[index]) if keep]
            for side, mask in zip(ids, masks)
        ]
        row = {"chosen_ids": pair[0], "rejected_ids": pair[1]}
        if "margin" in batch:
            margin = batch["margin"].reshape(-1)
            row["margin"] = float(margin[index if margin.size > 1 else 0])
        rows.append(row)
    return rows


def build_optimizer(args, weight_decay):
    """The MLX optimizer for `args.optim`, as MLX SFT builds it: decoupled decay for AdamW, Adafactor, Muon and Lion,
    torch's coupled L2 for the rest; float16 leaves update in float32."""
    import mlx.optimizers as optim

    from .optimizers_quantized import QuantizedMomentAdam, QuantizedMomentAdamW
    from .trainer import _BiasCorrectedAdamax, _hf_optim_args, _PerExpertMuon, _normalize_mlx_optimizer_name, _resolve_adam_epsilon

    name, decay = _normalize_mlx_optimizer_name(args.optim), float(weight_decay or 0.0)
    beta1, beta2 = getattr(args, "adam_beta1", None), getattr(args, "adam_beta2", None)
    betas = {} if beta1 is None and beta2 is None else {"betas": (
        float(0.9 if beta1 is None else beta1), float((0.99 if name == "lion" else 0.999) if beta2 is None else beta2))}
    eps = {} if getattr(args, "adam_epsilon", None) is None else {"eps": _resolve_adam_epsilon(args.adam_epsilon)}
    native_decay = {
        "adamw": lambda: optim.AdamW(0.0, weight_decay=decay, bias_correction=True, **betas, **eps),
        "adamw_8bit": lambda: QuantizedMomentAdamW(0.0, weight_decay=decay, bias_correction=True, **betas, **eps),
        "adafactor": lambda: optim.Adafactor(0.0, relative_step=False, scale_parameter=False, weight_decay=decay),
        "muon": lambda: _PerExpertMuon(0.0, weight_decay=0.0),
        "lion": lambda: optim.Lion(0.0, weight_decay=decay, **betas),
        "sgd": lambda: optim.SGD(0.0, weight_decay=decay),
    }
    l2_decay = {
        "adam": lambda: optim.Adam(0.0, bias_correction=True, **betas, **eps),
        "adam_8bit": lambda: QuantizedMomentAdam(0.0, bias_correction=True, **betas, **eps),
        "adamax": lambda: _BiasCorrectedAdamax(0.0, **betas, **eps),
        "rmsprop": lambda: optim.RMSprop(0.0, **_hf_optim_args(args, ("alpha", "eps"), {"momentum": 0.0, "centered": False})),
        "adagrad": lambda: optim.Adagrad(0.0, eps=_hf_optim_args(args, ("eps",), {"lr_decay": 0.0}).get("eps", 1e-10)),
        "adadelta": lambda: optim.AdaDelta(0.0),
    }
    optimizer = (native_decay.get(name) or l2_decay[name])()
    apply = optimizer.apply_single
    l2 = decay if name in l2_decay else 0.0
    if name == "muon":
        # It knows stacked experts by identity, so it gets the parameter itself. Its own decay would enter the momentum.
        optimizer.apply_single = lambda gradient, parameter, state: (
            apply(gradient, parameter, state).astype(mx.float32)
            - optimizer.learning_rate.astype(mx.float32) * decay * parameter.astype(mx.float32)).astype(parameter.dtype)
        return optimizer
    # eps (1e-8) underflows to zero in float16, so a zero gradient would divide zero by zero.
    wide = lambda value: value.astype(mx.float32) if value.dtype == mx.float16 else value
    optimizer.apply_single = lambda gradient, parameter, state: apply(
        wide(gradient) + l2 * wide(parameter), wide(parameter), state).astype(parameter.dtype)
    return optimizer


def report_scalars(handles, logs, step):
    """Every numeric log to W&B and TensorBoard under transformers' names (train/, eval/, test/)."""
    wandb_run, tb_writer = handles or (None, None)
    scalars = {
        (f"{name[:4]}/{name[5:]}" if name.startswith(("eval_", "test_")) else f"train/{name}"): value
        for name, value in ((name, _scalar(value)) for name, value in logs.items()) if value is not None
    }
    if wandb_run is not None:
        with contextlib.suppress(Exception):
            wandb_run.log(scalars, step=step)
    if tb_writer is not None:
        with contextlib.suppress(Exception):
            for name, value in scalars.items():
                tb_writer.add_scalar(name, value, step)


def _scalar(value):
    if not isinstance(value, numbers.Real) and hasattr(value, "item"):
        with contextlib.suppress(Exception):
            value = value.item()
    return float(value) if isinstance(value, numbers.Real) else None


def _trl_softmaxes_predictions():
    """TRL before 0.24 hands compute_metrics and predict the softmax over each (chosen, rejected) pair."""
    from importlib.metadata import version

    from packaging.version import Version

    try:
        return Version(version("trl")) < Version("0.24")
    except Exception:
        return False


class _RewardStep:

    def __init__(self, model, pad_token_id, center_rewards_coefficient, metrics=None, rewards=None, collator=None,
                 pad_to_multiple_of=None, processor=None, eos=None):
        self.model = model
        self.processor, self.eos = processor, eos
        self.pad_token_id = pad_token_id
        self.center = center_rewards_coefficient
        self.metrics = metrics
        self.rewards = rewards
        self.collator = collator
        self.multiple = None if pad_to_multiple_of == "auto" else pad_to_multiple_of  # TRL's "auto" pads on CUDA and Neuron only
        self._value_and_grad = nn.value_and_grad(model, self._loss)

    def collate(self, items):
        media = any("media" in item for item in items)
        if self.collator is not None:
            if media:
                raise ValueError("Unsloth MLX: media pairs require the built-in reward collator.")
            items = _collated_pairs(self.collator, items)
        sequences = [item["chosen_ids"] for item in items] + [item["rejected_ids"] for item in items]
        width = max(map(len, sequences))
        if self.multiple:
            width = -(-width // self.multiple) * self.multiple
        pad = 0 if self.pad_token_id is None else self.pad_token_id
        ids = mx.array([sequence + [pad] * (width - len(sequence)) for sequence in sequences], dtype=mx.int32)
        margins = [item.get("margin") for item in items]
        if any(value is not None for value in margins) and None in margins:
            raise ValueError("Unsloth MLX RewardTrainer: margin must be given for every pair or for none.")
        margin = None if margins[0] is None else mx.array(margins, dtype=mx.float32)
        batch = {"input_ids": ids, "margin": margin, "tokens": sum(map(len, sequences))}
        if media:
            inputs = []
            for side in ("chosen", "rejected"):
                for item in items:
                    sequence = item[side + "_ids"]
                    content = None
                    if "media" in item:
                        content = encode_media(item["media"], self.processor, self.model.model, side, self.eos)
                        if content["input_ids"][0].tolist() != sequence:
                            raise ValueError("Unsloth MLX: the processor changed a reward row after length filtering.")
                    index = len(inputs)
                    inputs.append(with_tokens(content, ids[index:index + 1], self.model.model.config, len(sequence)))
            batch["media"] = inputs
        return batch

    def _loss(self, model, batch):
        scores = mx.concatenate([model(row) for row in batch["media"]]) if "media" in batch else model(batch["input_ids"])
        chosen, rejected = _pair_rewards(scores)
        return reward_loss(chosen, rejected, batch["margin"], self.center), (chosen, rejected)

    def __call__(self, batch):
        (loss, (chosen, rejected)), grads = self._value_and_grad(self.model, batch)
        if self.metrics is not None:
            self._record(self.metrics, chosen, rejected, batch)
        return loss, grads

    @staticmethod
    def _record(metrics, chosen, rejected, batch):
        rewards = mx.concatenate([chosen, rejected])
        metrics["min_reward"].append(rewards.min().item())
        metrics["mean_reward"].append(rewards.mean().item())
        metrics["max_reward"].append(rewards.max().item())
        metrics["accuracy"].append((chosen > rejected).astype(mx.float32).mean().item())
        metrics["margin"].append((chosen - rejected).mean().item())
        metrics["num_tokens"].append(batch["tokens"])

    def losses(self, batch, outputs=False):
        loss, (chosen, rejected) = self._loss(self.model, batch)
        count = chosen.shape[0]
        pairs = mx.stack([chosen, rejected], axis=1)
        if self.rewards is not None:
            self.rewards.append(np.array(pairs.astype(mx.float32)))
        if not outputs:
            return loss * count, count
        if _trl_softmaxes_predictions():
            return loss * count, count, mx.softmax(pairs, axis=1), mx.zeros((count,), mx.int32)
        return loss * count, count, mx.concatenate([chosen, rejected])[:, None], None


class MLXRewardTrainer(_MLXStepTrainer):
    """TRL's RewardTrainer on MLX: pairs of chosen and rejected completions train a scalar head, and the model's
    LoRA adapters or weights, on ``-logsigmoid(r_chosen - r_rejected - margin)``.

    `model` is a language model, which gets a fresh head, an `MLXRewardModel`, or a name or path loaded as TRL loads
    it (`model_init` builds one, as in TRL 0.23); `peft_config` adds LoRA. Logs and evaluation report TRL's
    accuracy, margin and min/mean/max reward; `compute_metrics` and `predict` get the installed TRL's layout (softmaxed
    pairs with label 0 before 0.24, then per batch [chosen; rejected] with label_ids ()). `save_model` writes the adapters (or merged weights) and the head, which `load_reward_model` reads back.
    """

    def __init__(
        self,
        model,
        args=None,
        train_dataset=None,
        eval_dataset=None,
        processing_class=None,
        callbacks=None,
        compute_metrics=None,
        preprocess_logits_for_metrics=None,
        data_collator=None,
        model_init=None,
        peft_config=None,
        quantization_config=None,
    ):
        args = args if args is not None else MLXRewardConfig()
        if model_init is not None:
            # As transformers: model_init builds the model even when one is passed, from the run's seed.
            mx.random.seed(args.seed)
            model = model_init(*[None][: len(inspect.signature(model_init).parameters)])
        if model is None:
            raise ValueError("Unsloth MLX RewardTrainer: pass a model (or model_init).")
        if isinstance(model, (str, os.PathLike)):
            model, tokenizer = _load_named_model(model, args, quantization_config, peft_config)
            processing_class = processing_class if processing_class is not None else tokenizer
        for owner in (model, getattr(model, "model", None)):
            if processing_class is None:
                processing_class = getattr(owner, "_tokenizer", None)
        if processing_class is None:
            raise ValueError("Unsloth MLX RewardTrainer: pass the tokenizer as processing_class.")
        hf = _hf_tokenizer(processing_class)
        eos_token = getattr(args, "eos_token", None)
        if eos_token is not None and eos_token not in hf.get_vocab():
            raise ValueError(f"Unsloth MLX RewardTrainer: eos_token {eos_token!r} is not in the tokenizer's vocabulary.")
        if eos_token is not None:
            hf.eos_token = eos_token
        backbone = _absolute_base(model.model if isinstance(model, MLXRewardModel) else model)
        added = []
        if getattr(args, "chat_template_path", None) is not None:
            added = _apply_chat_template_path(backbone, processing_class, args.chat_template_path)
            eos_token, backbone._tokenizer = hf.eos_token, processing_class
            if utils._is_vlm_model(backbone):
                processing_class.chat_template = hf.chat_template
        self._reward_eos = eos_token
        if utils._is_vlm_model(backbone):
            backbone._tokenizer = processing_class
        if peft_config is not None:
            backbone = _apply_peft_config(backbone, peft_config, train_embeddings=bool(added))
            if isinstance(model, MLXRewardModel):
                model.model = backbone
            else:
                model = backbone
        pad_token = getattr(args, "pad_token", None) or hf.pad_token or eos_token or hf.eos_token
        if pad_token not in hf.get_vocab():
            raise ValueError(f"Unsloth MLX RewardTrainer: pad token {pad_token!r} is not in the tokenizer's vocabulary.")
        hf.pad_token = pad_token
        pad_token_id = hf.convert_tokens_to_ids(pad_token)
        if not isinstance(model, MLXRewardModel):
            model = MLXRewardModel(model, pad_token_id=pad_token_id, seed=args.seed)
        else:
            model.pad_token_id = pad_token_id
        if model.num_labels != 1:
            raise ValueError(
                f"Unsloth MLX RewardTrainer: the reward model has num_labels={model.num_labels}; a reward is one scalar."
            )
        self.args = args
        prepare = lambda rows: rows if rows is None else prepare_reward_dataset(
            rows, processing_class, max_length=self.args.max_length, eos_token=eos_token, model=backbone,
            # As TRL: with remove_unused_columns=False the collator also sees the dataset's own columns.
            keep_columns=data_collator is not None and not args.remove_unused_columns,
        )
        self._prepare = lambda rows: (
            {name: prepare(split) for name, split in rows.items()} if isinstance(rows, dict) else prepare(rows)
        )
        super().__init__(
            model,
            args=args,
            train_dataset=self._prepare(train_dataset),
            eval_dataset=self._prepare(eval_dataset),
            pad_token_id=pad_token_id,
            callbacks=callbacks,
            processing_class=processing_class,
            compute_metrics=compute_metrics,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        )
        self.processing_class = processing_class
        self.data_collator = data_collator
        self._train_metrics = defaultdict(list)
        self._eval_rewards = None

    def _new_optimizer(self, weight_decay):
        return build_optimizer(self.args, weight_decay)

    def _step(self, compiled=False):
        return _RewardStep(
            self.model, self.pad_token_id, getattr(self.args, "center_rewards_coefficient", None),
            metrics=self._train_metrics, rewards=self._eval_rewards, collator=self.data_collator,
            pad_to_multiple_of=getattr(self.args, "pad_to_multiple_of", None),
            processor=self.processing_class, eos=self._reward_eos,
        )

    def _log(self, logs):
        if "learning_rate" in logs and self._train_metrics:
            tokens = self._train_metrics.pop("num_tokens", [])
            logs = {**logs, **{name: sum(values) / len(values) for name, values in self._train_metrics.items()}}
            self._num_tokens = getattr(self, "_num_tokens", 0) + sum(tokens)
            logs["num_tokens"] = self._num_tokens
            self._train_metrics.clear()
        super()._log(logs)

    def _report(self, logs):
        # The shared reporter charts only the loss and learning rate.
        report_scalars(self._report_handles, logs, self.state.global_step)

    def _evaluation(self, items, prefix, keep=False, builtin_prefix=None):
        # Read the rewards themselves: preprocess_logits_for_metrics reshapes only what compute_metrics sees.
        outer, self._eval_rewards = self._eval_rewards, []
        try:
            metrics, predictions, labels = super()._evaluation(items, prefix, keep)
            batches = [rewards.astype("float64") for rewards in self._eval_rewards]
        finally:
            self._eval_rewards = outer
        mean = lambda value: float(np.mean([value(rewards) for rewards in batches]))
        values = {
            "accuracy": mean(lambda rewards: (rewards[:, 0] > rewards[:, 1]).mean()),
            "margin": mean(lambda rewards: (rewards[:, 0] - rewards[:, 1]).mean()),
            "min_reward": mean(np.min),
            "mean_reward": mean(np.mean),
            "max_reward": mean(np.max),
            "num_tokens": getattr(self, "_num_tokens", 0) + sum(self._train_metrics.get("num_tokens", [])),
        }
        builtin = {f"{builtin_prefix or prefix}_{name}": value for name, value in values.items()}
        return {**metrics, **builtin}, predictions, labels

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        if eval_dataset is None or isinstance(eval_dataset, str):
            items = self.eval_dataset if eval_dataset is None else self.eval_dataset[eval_dataset]
        else:
            items = self._prepare(eval_dataset)
        metrics = {}
        for name, rows in (items if isinstance(items, dict) else {None: items}).items():
            prefix = metric_key_prefix if name is None else f"{metric_key_prefix}_{name}"
            # As TRL 1.x logs them: built-ins as eval_* whatever the prefix, over same-named compute_metrics keys.
            split_metrics = {**self._evaluation(rows, prefix, builtin_prefix="eval")[0], "epoch": self.state.epoch}
            self._log(split_metrics)
            self._event("on_evaluate", metrics=split_metrics)
            metrics.update(split_metrics)
        self._update_callback_best_metric(metrics)
        return metrics

    def predict(self, test_dataset, ignore_keys=None, metric_key_prefix="test"):
        return super().predict(self._prepare(test_dataset), metric_key_prefix)

    def train(self, resume_from_checkpoint=None):
        from .preference import PreferenceRunContext

        context = PreferenceRunContext(self.model, enabled=bool(getattr(self.args, "disable_dropout", True)))
        self._num_tokens = 0
        self.model.gradient_checkpointing = bool(getattr(self.args, "gradient_checkpointing", True))
        try:
            return super().train(resume_from_checkpoint)
        finally:
            context.restore()

    def save_model(self, output_dir=None):
        self.model.save_pretrained(output_dir or self.args.output_dir, tokenizer=self.processing_class)
