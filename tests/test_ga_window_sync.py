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

"""A length-less dataloader ending mid gradient accumulation window: every window steps, nothing leaks into the next
epoch. Drives the `_fast_inner_training_loop` that `unsloth_compile_transformers` execs (transformers <= 5.2)."""

import json
import os
import subprocess
import sys

import pytest

LOOP_457 = """
for _ in range(total_updates):
    for i, inputs in enumerate(batch_samples):
        step += 1
        do_sync_step = (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == steps_in_epoch
        self.accelerator.gradient_state._set_sync_gradients(do_sync_step)
"""
LOOP_5271 = """
for i, inputs in enumerate(batch_samples):
    step += 1
    do_sync_step = (step + 1) % self.args.gradient_accumulation_steps == 0 or (step + 1) == steps_in_epoch
    if i == len(batch_samples) - 1:
        do_sync_step = True
"""


def test_source_gets_last_batch_sync():
    from unsloth_zoo.compiler import sync_short_accumulation_windows

    fixed = sync_short_accumulation_windows(LOOP_457)
    assert fixed.count("or (step + 1) == steps_in_epoch or i == len(batch_samples) - 1") == 1
    compile(fixed, "<loop>", "exec")


def test_fixed_upstream_ambiguous_and_kill_switch_leave_source(monkeypatch):
    from unsloth_zoo.compiler import sync_short_accumulation_windows

    assert sync_short_accumulation_windows(LOOP_5271) is LOOP_5271
    assert sync_short_accumulation_windows("no window loop here") == "no window loop here"
    twice = LOOP_457 + LOOP_457
    assert sync_short_accumulation_windows(twice) is twice
    monkeypatch.setenv("UNSLOTH_GA_WINDOW_SYNC", "0")
    assert sync_short_accumulation_windows(LOOP_457) is LOOP_457


_CHILD = r'''
import contextlib, io, json, os, tempfile
import torch
from torch import nn
from torch.utils.data import IterableDataset
os.environ["UNSLOTH_COMPILE_LOCATION"] = "unsloth_compiled_cache"
from unsloth_zoo.compiler import unsloth_compile_transformers
with contextlib.redirect_stdout(io.StringIO()):
    unsloth_compile_transformers(
        model_type = "llama", fast_lora_forwards = False,
        import_from_cache = False, disable = False, supports_sdpa = [None],
    )
import transformers
from transformers import Trainer, TrainerCallback, TrainingArguments


class Batches(IterableDataset):
    def __iter__(self):
        for value in range(1, 11):
            yield {"x": torch.tensor([float(value)]), "labels": torch.tensor([0.0])}


class OneParam(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(1))

    def forward(self, x, labels = None):
        return {"loss": (self.a * x).sum()}


grads = []


class Grads(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, model = None, **kwargs):
        grads.append(round(model.a.grad.item(), 4))


with tempfile.TemporaryDirectory() as output_dir:
    args = TrainingArguments(
        output_dir = output_dir, per_device_train_batch_size = 1, gradient_accumulation_steps = 4,
        max_steps = 6, learning_rate = 0.0, max_grad_norm = 0.0, report_to = "none", save_strategy = "no",
        use_cpu = True, disable_tqdm = True, average_tokens_across_devices = False,
    )
    Trainer(model = OneParam(), args = args, train_dataset = Batches(), callbacks = [Grads()]).train()
loop = Trainer._inner_training_loop
print("@@@" + json.dumps({
    "version": transformers.__version__,
    "loop": loop.__name__,
    "has_run_epoch": hasattr(Trainer, "_run_epoch"),
    "grads": grads,
}))
'''


def _train(tmp_path, **env_extra):
    env = dict(os.environ)
    env.update(UNSLOTH_ALLOW_CPU = "1", UNSLOTH_ZOO_DISABLE_GPU_INIT = "1", CUDA_VISIBLE_DEVICES = "", **env_extra)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.pathsep.join([repo_root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env.pop("UNSLOTH_COMPILE_DISABLE", None)
    result = subprocess.run(
        [sys.executable, "-c", _CHILD], cwd = str(tmp_path), env = env,
        capture_output = True, text = True, timeout = 1800,
    )
    line = next((row for row in result.stdout.splitlines() if row.startswith("@@@")), None)
    assert line is not None, result.stdout[-3000:] + result.stderr[-3000:]
    payload = json.loads(line[3:])
    assert payload["loop"] == "_fast_inner_training_loop", payload
    # transformers 5.0 to 5.2 divide every micro-batch loss by gradient_accumulation_steps once more (upstream, with or
    # without Unsloth): read the gradients in units of the first window, which is always full and never leaked into.
    first = payload["grads"][0]
    payload["grads"] = [round(g * 2.5 / first, 4) for g in payload["grads"]]
    return payload


def test_compiled_training_loop_steps_every_window(tmp_path):
    pytest.importorskip("transformers.models.llama.modeling_llama")
    payload = _train(tmp_path)
    # 10 batches per epoch in windows of 4, 4, 2; each micro-batch loss is divided by its window's batch count.
    # Unfixed, the last window's 9.5 is never stepped and leaks into the next epoch's first window: 12.0.
    # On transformers 5.3+ the window loop lives in _run_epoch (patched by Unsloth at import, not here).
    if payload["has_run_epoch"]:
        pytest.skip(reason = f"transformers {payload['version']} keeps the window loop in _run_epoch (Unsloth patches it at import)")
    assert payload["grads"] == [2.5, 6.5, 9.5] * 2, payload


def test_kill_switch_restores_upstream_loop(tmp_path):
    pytest.importorskip("transformers.models.llama.modeling_llama")
    payload = _train(tmp_path, UNSLOTH_GA_WINDOW_SYNC = "0")
    if payload["has_run_epoch"]:
        pytest.skip(reason = f"transformers {payload['version']} keeps the window loop in _run_epoch (Unsloth patches it at import)")
    # Upstream behaviour: each epoch's last two batches (9.5) ride into the next epoch's first window.
    assert payload["grads"] == [2.5, 6.5, 12.0, 6.5, 12.0, 6.5], payload
