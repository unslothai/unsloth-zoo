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

"""A CPU 4-bit load reads the whole safetensors file through its mmap to quantize it; the pages no
tensor uses afterwards must leave the process RSS, without changing what the mapping reads."""

import os
import sys

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "reads /proc/self/smaps")


def _resident_bytes(path):
    """Resident bytes of every mapping of ``path`` in this process."""
    path, total, inside = os.path.realpath(path), 0, False
    with open("/proc/self/smaps") as smaps:
        for line in smaps:
            fields = line.split()
            if "-" in fields[0] and not fields[0].endswith(":"):
                inside = len(fields) >= 6 and fields[5] == path
            elif inside and fields[0] == "Rss:":
                total += int(fields[1]) * 1024
    return total


def test_a_4bit_load_keeps_only_the_live_checkpoint_pages_resident(tmp_path, monkeypatch):
    import torch
    import transformers
    from unsloth_zoo.cpu import loader
    from unsloth_zoo.cpu.runtime import cpu_bnb_4bit_supported
    if not cpu_bnb_4bit_supported():
        pytest.skip(reason = "bitsandbytes 4-bit does not run on this CPU")
    config = transformers.Qwen3Config(
        vocab_size = 256, hidden_size = 256, intermediate_size = 1024, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64, max_position_embeddings = 64,
        tie_word_embeddings = True,
    )
    torch.manual_seed(0)
    transformers.Qwen3ForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    monkeypatch.setenv("UNSLOTH_CPU_LOAD_IN_4BIT", "1")
    monkeypatch.setattr(loader, "_print", lambda *a, **k: None)
    tokenizer = type("Tokenizer", (), {"pad_token": "<pad>", "eos_token": "<pad>", "pad_token_id": 0})()
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)

    model, _ = loader.FastCPUModel.from_pretrained(str(tmp_path), load_in_4bit = True, dtype = torch.bfloat16)
    import bitsandbytes as bnb
    assert sum(isinstance(m, bnb.nn.Linear4bit) for m in model.modules()) == 14
    weights = tmp_path / "model.safetensors"
    size = weights.stat().st_size
    # What still points into the file: the tied embedding and the norms, about a tenth of it.
    live = sum(p.nbytes for p in model.parameters() if p.dtype == torch.bfloat16)
    resident = _resident_bytes(weights)
    assert live < size // 4
    assert resident <= live + 16 * 4096, (resident, live, size)

    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    loss = model(input_ids = ids, labels = ids).loss
    assert torch.isfinite(loss)


def test_released_pages_read_back_the_file_and_written_pages_survive(tmp_path):
    import mmap
    import warnings
    import torch
    from unsloth_zoo.cpu.runtime import release_checkpoint_pages
    page = os.sysconf("SC_PAGE_SIZE")
    n = 64 * page
    data = bytes(i % 251 for i in range(n))
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    with open(path, "r+b") as handle:
        # Private and writable, as torch maps safetensors files; each tensor owns a slice of the mapping.
        mapped = mmap.mmap(handle.fileno(), n, flags = mmap.MAP_PRIVATE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        view = lambda start, end: torch.frombuffer(mapped, dtype = torch.uint8, count = end - start, offset = start)
        module = torch.nn.Module()
        module.register_buffer("head", view(0, 8 * page))
        module.register_buffer("tail", view(56 * page, n))
        mapped[40 * page] = 7  # a copy-on-write page in the range no tensor uses
        assert sum(mapped[i] for i in range(0, n, page)) > 0  # every page resident
    assert _resident_bytes(path) == n

    assert release_checkpoint_pages(module) > 0
    # The live slices and the written page stay resident, the rest leaves RSS.
    assert _resident_bytes(path) <= 17 * page
    expected = bytearray(data)
    expected[40 * page] = 7
    assert mapped[:] == bytes(expected)
    assert bytes(module.tail.numpy()) == data[56 * page:]


def test_swapped_out_copy_on_write_pages_are_never_released():
    import array
    import io
    from unsloth_zoo.cpu import runtime
    page = 4096
    present, swapped, file = runtime._PAGE_PRESENT, runtime._PAGE_SWAPPED, runtime._PAGE_FILE
    # absent, page cache, resident private copy, swapped-out private copy, absent
    entries = array.array("Q", [0, present | file, present, swapped, 0])
    runs = list(runtime._file_page_runs(io.BytesIO(entries.tobytes()), 0, 5 * page, page))
    assert runs == [(0, 2 * page), (4 * page, 5 * page)]
