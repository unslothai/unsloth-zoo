"""With mask_truncated_completions the MLX GRPO dapo normalizer counts only the tokens the loss keeps, as TRL does
(num_items_in_batch = loss_mask.sum() after the truncated rows are zeroed)."""
import types

import numpy as np
import pytest
from mlx_simulation import mlx_is_simulated

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(mlx_is_simulated(), reason="needs real mlx")


def test_grpo_dapo_normalizer_skips_masked_truncated_tokens(monkeypatch):
    from unsloth_zoo.mlx import generate as generate_module
    from unsloth_zoo.mlx import grpo
    from unsloth_zoo.mlx.grpo import (
        GRPOObjective,
        GRPOSampling,
        create_grpo_batch_plan,
        make_grpo_loss_fn,
    )

    class Tokenizer:
        eos_token_id, pad_token_id = 2, 0

        def encode(self, text, add_special_tokens=False):
            return [3 + ord(c) % 20 for c in text]

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(97 + int(t)) for t in ids)

    class Model:
        def __call__(self, ids):
            return ids.astype(mx.float32)[..., None] * mx.arange(24).astype(mx.float32) * 0.01

    # Even rows stop after 1 to 3 tokens; odd rows run to max_tokens=5 and are truncated.
    def fake_generate_batch(model, tokenizer, requests, *, defaults=None):
        return [types.SimpleNamespace(token_ids=[5] * (r.max_tokens if row % 2 else 1 + row % 3),
                                      finish_reason="length" if row % 2 else "stop")
                for row, r in enumerate(requests)]

    monkeypatch.setattr(generate_module, "generate_batch", fake_generate_batch)
    monkeypatch.setattr(generate_module, "text_engine_model", lambda model: None)
    monkeypatch.setattr(grpo, "_rollout_rows", lambda model, rows, tokens: rows)
    plan = create_grpo_batch_plan(
        [{"prompt": "ab"}, {"prompt": "cde"}], Tokenizer(), num_generations=4, batch_size=4, steps_per_generation=2,
        num_iterations=1, grad_accum=2, sampling=GRPOSampling(max_tokens=5), max_seq_length=32,
        mask_truncated_completions=True, shuffle=False, num_batches=2,
    )
    plan.bind(Model(), [lambda completion_ids, **_: [float(len(ids)) for ids in completion_ids]],
              trainer_state=types.SimpleNamespace(num_input_tokens_seen=0))
    micro = [plan.materialize(index) for index in range(2)]
    kept_tokens = sum(float(((m[1][:, 1] - m[1][:, 0]) * m[4]).sum()) for m in micro)
    assert kept_tokens == 2 + 4 + 3 + 2  # the stopped rows, EOS included; the truncated rows train nothing
    assert micro[0][2].tolist() == [2.0, kept_tokens]
    # On-policy dapo: per-token loss -A, so the window loss is -sum(A * kept length) / kept tokens.
    loss_fn = make_grpo_loss_fn(GRPOObjective(loss_type="dapo", beta=0.0))
    window = sum(float(loss_fn(Model(), *m)[0]) for m in micro) / 2  # the trainer averages its micro-steps
    expected = -sum(float((np.array(m[3]) * np.array(m[1][:, 1] - m[1][:, 0]) * np.array(m[4])).sum())
                    for m in micro) / kept_tokens
    assert window == pytest.approx(expected, rel=1e-6)
