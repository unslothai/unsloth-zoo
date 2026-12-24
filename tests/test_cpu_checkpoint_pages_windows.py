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
