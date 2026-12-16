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

import pytest
import torch

from test_cpu_gguf_load_trainable import _StubTokenizer, _write_tiny_llama_gguf, needs_gguf_config


def _load(monkeypatch, tmp_path, resolver, **kwargs):
    gguf = pytest.importorskip("gguf")
    import transformers
    from unsloth_zoo.cpu.loader import FastCPUModel

    if not (tmp_path / "tiny.gguf").exists():
        _write_tiny_llama_gguf(tmp_path / "tiny.gguf", gguf)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer())
    reads = []
    original = gguf.GGUFReader.__init__

    def counting(self, *args, **kw):
        reads.append(1)
        return original(self, *args, **kw)

    monkeypatch.setattr(gguf.GGUFReader, "__init__", counting)
    model, _ = FastCPUModel.from_pretrained(str(tmp_path), gguf_file = "tiny.gguf", dtype = torch.float32,
                                            load_in_4bit = False, rope_scaling_resolver = resolver, **kwargs)
    monkeypatch.setattr(gguf.GGUFReader, "__init__", original)
    return model, len(reads)


@needs_gguf_config
def test_rope_decision_does_not_reparse_the_gguf(monkeypatch, tmp_path):
    plain, plain_reads = _load(monkeypatch, tmp_path, None, max_seq_length = 32)
    kept, kept_reads = _load(monkeypatch, tmp_path, lambda c, r, m: {}, max_seq_length = 32)
    assert kept_reads == plain_reads, (kept_reads, plain_reads)
    assert kept.config.max_position_embeddings == plain.config.max_position_embeddings == 64
    state = plain.state_dict()
    for name, value in kept.state_dict().items():
        assert torch.equal(value, state[name]), name


@needs_gguf_config
def test_rope_overrides_on_a_gguf_reach_the_model_without_a_reparse(monkeypatch, tmp_path):
    _, plain_reads = _load(monkeypatch, tmp_path, None, max_seq_length = 128)
    widened, reads = _load(monkeypatch, tmp_path, lambda c, r, m: {"max_position_embeddings": m}, max_seq_length = 128)
    assert reads == plain_reads, (reads, plain_reads)
    assert widened.config.max_position_embeddings == 128
    ids = torch.randint(0, 32, (1, 8))
    assert torch.isfinite(widened(input_ids = ids, labels = ids).loss)


@needs_gguf_config
def test_caller_rope_scaling_survives_the_reused_gguf_config(monkeypatch, tmp_path):
    scaled = {"rope_type": "linear", "factor": 2.0}
    _, plain_reads = _load(monkeypatch, tmp_path, None, max_seq_length = 32)
    model, reads = _load(monkeypatch, tmp_path, lambda c, r, m: {}, max_seq_length = 32, rope_scaling = dict(scaled))
    assert reads == plain_reads, (reads, plain_reads)
    assert model.model.rotary_emb.rope_type == "linear"
    rope = getattr(model.config, "rope_parameters", None) or model.config.rope_scaling
    assert rope["factor"] == 2.0
