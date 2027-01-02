# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "MTPTrainingArguments",
    "UnslothMTPTrainer",
    "MTPDataCollator",
    "mtp_step_losses",
]

import os
import shutil
from dataclasses import dataclass, field

import torch
from transformers import Trainer, TrainingArguments

from .capture import effective_lm_head_weight, resolve_text_parts, run_frozen_target
from . import losses
from .losses import chunked_lm_loss, fastmtp_step_weights


@dataclass
class MTPTrainingArguments(TrainingArguments):
    mtp_num_steps: int = field(default = 3, metadata = {"help": "Recursive draft depth trained per anchor."})
    mtp_step_beta: float = field(default = 0.6, metadata = {"help": "FastMTP step-weight decay."})
    mtp_loss_type: str = field(default = "ce", metadata = {"help": "ce | kl_div | tv | lk_hybrid"})
    mtp_label_source: str = field(default = "data", metadata = {"help": "ce labels: data tokens or teacher argmax."})
    mtp_chunk_size: int = field(default = 1024, metadata = {"help": "Max rows per vocab-projection chunk (also capped by a 256 MB logits budget)."})
    remove_unused_columns: bool = False


class MTPDataCollator:
    """Right-pads `input_ids` (+ optional `labels`) and builds the attention mask."""

    def __init__(self, pad_token_id, max_length = None):
        self.pad_token_id = int(pad_token_id)
        self.max_length = max_length

    def __call__(self, features):
        rows = []
        for f in features:
            ids = list(f["input_ids"])
            labels = list(f["labels"]) if f.get("labels") is not None else list(ids)
            if f.get("attention_mask") is not None:
                # Pre-padded rows: keep only the real tokens, then re-pad on the right.
                keep = [i for i, m in enumerate(f["attention_mask"]) if m]
                ids, labels = [ids[i] for i in keep], [labels[i] for i in keep]
            if self.max_length is not None:
                ids, labels = ids[:self.max_length], labels[:self.max_length]
            rows.append((ids, labels))
        width = max(len(ids) for ids, _ in rows)
        input_ids = torch.full((len(rows), width), self.pad_token_id, dtype = torch.long)
        labels = torch.full((len(rows), width), -100, dtype = torch.long)
        attention_mask = torch.zeros((len(rows), width), dtype = torch.long)
        for i, (ids, lab) in enumerate(rows):
            input_ids[i, :len(ids)] = torch.tensor(ids, dtype = torch.long)
            labels[i, :len(lab)] = torch.tensor(lab, dtype = torch.long)
            attention_mask[i, :len(ids)] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def _shift_window(tensor, start, length, fill):
    """`tensor[:, start:start + length]`, padded with `fill` past the end."""
    out = torch.full((tensor.shape[0], length) + tuple(tensor.shape[2:]), fill, dtype = tensor.dtype, device = tensor.device)
    available = max(0, min(length, tensor.shape[1] - start))
    if available > 0:
        out[:, :available] = tensor[:, start:start + available]
    return out


def _teacher_chunk_rows(w, args):
    return max(1, min(args.mtp_chunk_size, losses.LOGITS_BUDGET_BYTES // (w.shape[0] * w.element_size())))


def mtp_step_losses(head, parts, final_hidden, input_ids, attention_mask, data_labels, args, normalizer = None,
                    head_hidden = None, teacher_chunks = None):
    """normalizer counts supervised tokens in the whole accumulated batch, not the microbatch."""
    steps = head(
        final_hidden if head_hidden is None else head_hidden,
        input_ids,
        parts["embed_tokens"],
        attention_mask = attention_mask,
        num_steps = args.mtp_num_steps,
    )
    weights = fastmtp_step_weights(args.mtp_step_beta, len(steps))
    # The effective head: an unmerged LoRA on the target's lm_head is part of the teacher (and the draft).
    target_lm_head_weight = effective_lm_head_weight(parts["lm_head"])
    supervised = data_labels != -100
    teacher_ids_all = None
    if args.mtp_label_source == "teacher":
        # One [rows, V] projection shared by all depths; same logits budget as chunked_lm_loss.
        w = target_lm_head_weight
        rows = _teacher_chunk_rows(w, args)
        with torch.no_grad():
            chunks = final_hidden.reshape(-1, final_hidden.shape[-1]).split(rows)
            live = None
            if teacher_chunks is not None and teacher_chunks[0] == rows and final_hidden.shape[:2] == data_labels.shape:
                live = teacher_chunks[1]
            # Skip only whole chunks so every used argmax sees the same GEMM shape and row order.
            teacher_ids_all = torch.cat([
                (chunk.to(device = w.device, dtype = w.dtype) @ w.T).argmax(-1)
                if live is None or live[i] else torch.zeros(chunk.shape[0], dtype = torch.long, device = w.device)
                for i, chunk in enumerate(chunks)
            ]).view(final_hidden.shape[:2])
            # Rows past the end are zero hidden states (all-zero logits, argmax 0); their labels are -100.
    total = final_hidden.new_zeros((), dtype = torch.float32)
    stats = []
    for k, (step, weight) in enumerate(zip(steps, weights)):
        hidden, labels = step["hidden"], step["labels"]
        # Heads that ship their own lm_head copy draft with it (llama.cpp does); the teacher stays the target's.
        lm_head_weight = step.get("lm_head_weight")
        if lm_head_weight is None:
            lm_head_weight = target_lm_head_weight
        length = labels.shape[1]
        keep = _shift_window(supervised, k + 1, length, False)
        labels = torch.where(keep, labels, torch.full_like(labels, -100))
        teacher_hidden = None
        if args.mtp_loss_type != "ce":
            teacher_hidden = _shift_window(final_hidden, k, length, 0).reshape(-1, final_hidden.shape[-1])
        if teacher_ids_all is not None:
            teacher_ids = _shift_window(teacher_ids_all, k, length, 0).to(labels.device).view_as(labels)
            labels = torch.where(labels != -100, teacher_ids, labels)
        loss_sum, n_tokens, n_correct = chunked_lm_loss(
            hidden.reshape(-1, hidden.shape[-1]),
            lm_head_weight,
            labels.reshape(-1),
            loss_type = args.mtp_loss_type,
            teacher_hidden = teacher_hidden,
            teacher_lm_head_weight = None if lm_head_weight is target_lm_head_weight else target_lm_head_weight,
            chunk_size = args.mtp_chunk_size,
        )
        n = max(int(n_tokens), 1)
        total = total + weight * loss_sum / (n if normalizer is None else normalizer)
        stats.append((float(loss_sum.detach()) / n, int(n_tokens), int(n_correct)))
    return total, stats


def token_average_scale(trainer, num_items_in_batch):
    """Scale if ranks count tokens (DDP's mean cancels it); compute_loss overrides must match."""
    args = trainer.args
    if num_items_in_batch is None or not getattr(args, "average_tokens_across_devices", False):
        return 1
    return trainer.accelerator.num_processes if args.n_gpu <= 1 else args.n_gpu


class _MTPRowLabels:
    """Expose the first draft step's targets before Trainer counts the accumulation window."""

    def __init__(self, collate):
        self.collate = collate

    def __call__(self, features):
        batch = self.collate(features)
        labels = batch.get("labels")
        if labels is None:
            labels = batch["input_ids"]
        # Chain p starts from (h[p-1], x[p]) with p >= 1. The first prediction is x[2].
        labels = labels.clone()
        labels[:, :2] = -100
        mask = batch.get("attention_mask")
        if mask is not None:
            valid = mask.bool()
            labels[:, 1:].masked_fill_(~(valid[:, :-1] & valid[:, 1:]), -100)
        return {**batch, "labels": labels}


class UnslothMTPTrainer(Trainer):
    """Trains a draft MTP head against a frozen target, one target pass per batch; model is the only trainable module, target_model stays frozen."""

    def __init__(self, model = None, args = None, target_model = None, **kwargs):
        if target_model is None:
            raise ValueError("Unsloth: UnslothMTPTrainer needs `target_model`, the frozen model the head drafts for.")
        if args is None:
            args = MTPTrainingArguments(output_dir = "mtp_outputs")
        if not isinstance(args, MTPTrainingArguments):
            raise TypeError("Unsloth: UnslothMTPTrainer needs MTPTrainingArguments.")
        if args.mtp_loss_type not in ("ce", "kl_div", "tv", "lk_hybrid"):
            raise ValueError(f"Unsloth: unknown mtp_loss_type {args.mtp_loss_type!r}.")
        if args.mtp_label_source not in ("data", "teacher"):
            raise ValueError(f"Unsloth: unknown mtp_label_source {args.mtp_label_source!r}.")
        self.target_model = target_model
        self.target_parts = resolve_text_parts(target_model)
        effective_lm_head_weight(self.target_parts["lm_head"])  # unsupported adapted heads fail here, not mid-run
        for p in target_model.parameters():
            p.requires_grad_(False)
        target_model.eval()
        if kwargs.get("data_collator") is None:
            tokenizer = kwargs.get("processing_class") or kwargs.get("tokenizer")
            tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
            pad = getattr(tokenizer, "pad_token_id", None)
            if pad is None:
                pad = getattr(tokenizer, "eos_token_id", 0) or 0
            kwargs["data_collator"] = MTPDataCollator(pad)
        kwargs["data_collator"] = _MTPRowLabels(kwargs["data_collator"])
        super().__init__(model = model, args = args, **kwargs)
        # compute_loss normalizes by num_items_in_batch itself, so the Trainer must not also divide by GA.
        self.model_accepts_loss_kwargs = True
        # Set after init (unsloth's Trainer.__init__ wrapper clears it): without it GA averages microbatch means.
        self.model._unsloth_num_items_labels = "shifted"
        self._mtp_log = []

    def compute_loss(self, model, inputs, return_outputs = False, num_items_in_batch = None):
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        data_labels = inputs.get("labels", input_ids)
        teacher_chunks = None
        left_pad = (attention_mask[:, 0] == 0).any() if attention_mask is not None else False
        if (self.args.mtp_label_source == "teacher" and attention_mask is not None
                and data_labels.shape == input_ids.shape and data_labels.device == attention_mask.device):
            w = getattr(self.target_parts["lm_head"], "weight", None)
            if type(w) in (torch.Tensor, torch.nn.Parameter) and data_labels.numel() > (rows := _teacher_chunk_rows(w, self.args)):
                # At every depth, teacher position j can be used only for supervised label j+1.
                needed = _shift_window(data_labels != -100, 1, input_ids.shape[1], False).flatten()
                live = torch.nn.functional.pad(needed, (0, -needed.numel() % rows)).view(-1, rows).any(1)
                left_pad, *flags = torch.cat([left_pad.view(1), live]).tolist()
                teacher_chunks = (rows, flags)
        if left_pad:
            raise ValueError("Unsloth: UnslothMTPTrainer needs right-padded batches (left padding misaligns MTP positions).")
        head_module = getattr(model, "module", model)
        pre_norm = getattr(head_module, "h_source", "final") == "last_layer"
        captured = run_frozen_target(
            self.target_model, input_ids, attention_mask = attention_mask, layer_ids = [-1] if pre_norm else (),
        )
        param = next(model.parameters())
        final_hidden = captured["final"].to(device = param.device, dtype = param.dtype)
        head_hidden = captured[-1].to(device = param.device, dtype = param.dtype) if pre_norm else None
        normalizer = None
        if num_items_in_batch is not None:
            normalizer = torch.as_tensor(num_items_in_batch, device = param.device, dtype = torch.float32).clamp(min = 1)
        loss, stats = mtp_step_losses(
            model, self.target_parts, final_hidden, input_ids, attention_mask, data_labels, self.args,
            normalizer = normalizer, head_hidden = head_hidden, teacher_chunks = teacher_chunks,
        )
        if model.training:
            self._mtp_log.append(stats)
        loss = loss * token_average_scale(self, num_items_in_batch)
        return (loss, None) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys = None):
        # The head has no forward(), so the stock prediction_step cannot call model(**inputs).
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            loss = self.compute_loss(model, inputs)
        return (loss.detach(), None, None)

    def _load_from_checkpoint(self, resume_from_checkpoint, model = None):
        from .stitch import load_saved_mtp_head
        loaded = load_saved_mtp_head(resume_from_checkpoint)
        if loaded is None:
            return super()._load_from_checkpoint(resume_from_checkpoint, model)
        (model or self.model).load_state_dict(loaded[0], strict = True)

    def _load_best_model(self):
        from .stitch import load_saved_mtp_head
        loaded = load_saved_mtp_head(self.state.best_model_checkpoint)
        if loaded is None:
            return super()._load_best_model()
        self.model.load_state_dict(loaded[0], strict = True)

    def log(self, logs, *args, **kwargs):
        if self._mtp_log:
            depth = max(len(s) for s in self._mtp_log)
            for k in range(depth):
                rows = [s[k] for s in self._mtp_log if len(s) > k]
                n = sum(r[1] for r in rows)
                if n:
                    logs[f"mtp_loss_{k}"] = round(sum(r[0] * r[1] for r in rows) / n, 4)
                    logs[f"mtp_top1_{k}"] = round(sum(r[2] for r in rows) / n, 4)
            self._mtp_log = []
        return super().log(logs, *args, **kwargs)

    def _save(self, output_dir = None, state_dict = None):
        from .stitch import save_mtp_head
        # transformers >= 5.23 calls _save on every process.
        if not self.args.should_save: return
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok = True)
        head = self.model
        state_dict = state_dict if state_dict is not None else head.state_dict()
        save_mtp_head(output_dir, state_dict, getattr(head, "_unsloth_mtp_info", {}))
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

    def _push_from_checkpoint(self, checkpoint_folder):
        # Trainer copies a fixed list of files from the checkpoint to the upload; the head is not on it.
        # Only the main process has push_in_progress.
        if self.is_world_process_zero() and self.args.hub_strategy != "end":
            running = self.push_in_progress is not None and not self.push_in_progress.is_done()
            if running and not self.args.hub_always_push:
                # Trainer asks again: an upload that ends in between would go out with the previous head.
                return
            from .stitch import MTP_HEAD_INFO_NAME, MTP_HEAD_WEIGHTS_NAME
            for name in (MTP_HEAD_WEIGHTS_NAME, MTP_HEAD_INFO_NAME):
                saved = os.path.join(checkpoint_folder, name)
                if os.path.isfile(saved):
                    shutil.copy(saved, os.path.join(self.args.output_dir, name))
        return super()._push_from_checkpoint(checkpoint_folder)
