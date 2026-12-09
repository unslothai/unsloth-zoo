"""offload_layers = "auto" keeps room for gated delta rule linear attention: the fla kernels' own card memory and one
layer's chunked states. Dense models and MoE models without linear attention get the reserve they always had."""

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
    # gemma-4-26B-A4B-like: sliding + full attention layers, experts, no linear attention.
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


def test_linear_attention_layers_reserve_the_kernel_memory():
    with_linear = _reserve(_qwen4_like())
    without = _reserve(_qwen4_like(layer_types = ["full_attention"] * 40))
    assert with_linear - without >= GIB


def test_the_chunked_states_grow_with_tokens():
    cfg = _qwen4_like()
    short = bs.linear_attention_reserve_bytes(cfg, 128)
    long = bs.linear_attention_reserve_bytes(cfg, 128 * 1024)
    # 2048 chunks x 32 heads x 128 x 128 x fp32, forward and backward.
    assert long - short == (2048 - 2) * 32 * 128 * 128 * 4 * 2


def test_models_without_linear_attention_keep_their_reserve(monkeypatch):
    configs = [_dense(), _moe_full_attention(), _qwen4_like(linear_num_value_heads = 0)]
    for cfg in configs:
        assert bs.linear_attention_reserve_bytes(cfg, 4096) == 0
    new = [_reserve(cfg, extra_bytes = 123 << 20) for cfg in configs]
    # The reserve before linear attention was counted: the same formula with the new term taken out.
    monkeypatch.setattr(bs, "linear_attention_reserve_bytes", lambda text, tokens: 0)
    old = [_reserve(cfg, extra_bytes = 123 << 20) for cfg in configs]
    assert new == old
