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

"""offload_layers = "auto" reserves room for gated delta rule linear attention; models without it keep their reserve."""

from types import SimpleNamespace

import unsloth_zoo.block_swap as bs

GIB = 2**30


def _qwen4_like(**over):
    cfg = dict(
        hidden_size = 2048,
        vocab_size = 248320,
        num_attention_heads = 16,
        head_dim = 256,
        layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
        linear_num_value_heads = 32,
        linear_key_head_dim = 128,
        linear_value_head_dim = 128,
    )
    cfg.update(over)
    return SimpleNamespace(**cfg)


def _dense():
    return SimpleNamespace(hidden_size = 4096, vocab_size = 151936, num_attention_heads = 32, head_dim = 128)


def _moe_full_attention():
    return SimpleNamespace(
        hidden_size = 2816,
        vocab_size = 262144,
        num_attention_heads = 16,
        head_dim = 256,
        num_experts = 128,
        layer_types = ["sliding_attention"] * 5 + ["full_attention"],
    )


def _reserve(config, seq_len = 512, batch = 2, **kw):
    return bs.estimate_training_reserve_bytes(config, seq_len, batch, flash_attention = False, **kw)


def test_linear_attention_layers_reserve_the_kernel_memory(monkeypatch):
    monkeypatch.setattr(bs, "_fla_available", lambda: True)
    with_linear = _reserve(_qwen4_like())
    without = _reserve(_qwen4_like(layer_types = ["full_attention"] * 40))
    assert with_linear - without >= GIB


def test_the_chunked_states_grow_with_tokens(monkeypatch):
    cfg = _qwen4_like()
    # fla keeps bf16 states plus its own kernel memory; the torch fallback fp32 states only.
    for fla, elem in ((True, 2), (False, 4)):
        monkeypatch.setattr(bs, "_fla_available", lambda fla = fla: fla)
        short = bs.linear_attention_reserve_bytes(cfg, 128)
        long = bs.linear_attention_reserve_bytes(cfg, 128 * 1024)
        assert long - short == (2048 - 2) * 32 * 128 * 128 * elem * 2
        assert short == (GIB if fla else 0) + 2 * 32 * 128 * 128 * elem * 2


def test_models_without_linear_attention_keep_their_reserve(monkeypatch):
    configs = [_dense(), _moe_full_attention(), _qwen4_like(linear_num_value_heads = 0)]
    for cfg in configs:
        assert bs.linear_attention_reserve_bytes(cfg, 4096) == 0
    monkeypatch.setattr(bs, "_fla_available", lambda: True)
    new = [_reserve(cfg, extra_bytes = 123 << 20) for cfg in configs]
    monkeypatch.setattr(bs, "_linear_attention_bytes", lambda text, seq_len, batch_size: (0, 0))
    old = [_reserve(cfg, extra_bytes = 123 << 20) for cfg in configs]
    assert new == old


def test_chunks_are_per_sequence_and_kernel_memory_skips_fragmentation(monkeypatch):
    monkeypatch.setattr(bs, "_fla_available", lambda: True)
    cfg = _qwen4_like()
    state = 32 * 128 * 128 * 2 * 2
    assert bs.linear_attention_reserve_bytes(cfg, 65, 4) == GIB + 4 * 2 * state
    full = _reserve(_qwen4_like(layer_types = ["full_attention"] * 40), seq_len = 64, batch = 1, fragmentation = 1 / 16)
    lin = _reserve(cfg, seq_len = 64, batch = 1, fragmentation = 1 / 16)
    assert abs(lin - full - GIB - state * 17 / 16) <= 1
