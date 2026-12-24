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
"""Windows: the pages of a checkpoint file that is still mapped leave the process after a CPU load, so the RAM checks that
follow (gradient checkpointing, unpacked weights) count them as free."""

import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason = "working sets are a Windows thing")


def test_mapped_checkpoint_leaves_the_working_set(tmp_path):
    psutil = pytest.importorskip("psutil")
    from safetensors import safe_open
    from safetensors.torch import save_file
    from unsloth_zoo.cpu.runtime import release_checkpoint_pages
    path, size = str(tmp_path / "model.safetensors"), 256 << 20
    want = torch.arange(size // 4, dtype = torch.int32)
    save_file({"table": want.view(1024, -1), "small": torch.ones(8)}, path)
    model = torch.nn.Module()
    with safe_open(path, framework = "pt") as handle:
        model.table = torch.nn.Parameter(handle.get_tensor("table"), requires_grad = False)
        model.small = torch.nn.Parameter(handle.get_tensor("small"), requires_grad = False)
    model.own = torch.nn.Parameter(torch.full((1 << 20,), 3.0), requires_grad = False)  # not a mapping
    assert torch.equal(model.table.flatten(), want)  # every page was read
    process = psutil.Process()
    before = process.memory_info().rss
    released = release_checkpoint_pages(model)
    after = process.memory_info().rss
    assert released >= size and before - after > 0.9 * size, (released, before, after)
    assert torch.equal(model.table.flatten(), want) and bool((model.own == 3).all())
    with torch.no_grad():  # pages written since the load keep their values
        model.table[5] = 7
    release_checkpoint_pages(model)
    assert bool((model.table[5] == 7).all()) and torch.equal(model.table[6], want.view(1024, -1)[6])


def test_the_checkpointing_decision_counts_the_mapped_file_as_free(tmp_path, monkeypatch):
    """The automatic gradient checkpointing choice releases the mapping right before it reads the free RAM."""
    import transformers
    from unsloth_zoo.cpu import runtime, trainer
    order = []
    monkeypatch.setattr(runtime, "release_checkpoint_pages", lambda model: order.append("release"))
    monkeypatch.setattr(trainer, "available_ram", lambda: order.append("read"))
    config = transformers.LlamaConfig(vocab_size = 64, hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1,
                                      num_attention_heads = 2, num_key_value_heads = 2, max_position_embeddings = 64)
    model = transformers.LlamaForCausalLM(config)
    args = transformers.TrainingArguments(output_dir = str(tmp_path), use_cpu = True, per_device_train_batch_size = 1,
                                          gradient_checkpointing = True)
    model.max_seq_length, model._unsloth_cpu_gradient_checkpointing = 32, "unsloth"
    trainer._auto_cpu_gradient_checkpointing(model, args)
    assert order == ["release", "read"]
