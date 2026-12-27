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

from types import SimpleNamespace

import pytest
from mlx_simulation import mlx_is_simulated

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(mlx_is_simulated(), reason="needs real mlx")


def test_grpo_resamples_only_unsolved_targets(monkeypatch):
    from PIL import Image
    from unsloth_zoo.mlx import generate, grpo

    monkeypatch.setenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "1")
    monkeypatch.setenv("UNSLOTH_GRPO_NPR_PASS_RATE", "0.9")
    monkeypatch.setattr(generate, "generate_batch", lambda model, tokenizer, requests, **kw: [
        SimpleNamespace(token_ids=[3], finish_reason="stop") for _ in requests])
    red = Image.new("P", (2, 2))
    red.putpalette([255, 0, 0])
    blue = red.copy()
    blue.putpalette([0, 0, 255])
    zeros = mx.zeros((1024,), dtype=mx.bfloat16)
    rows = [{"prompt": "q", "target": target, "chart": chart}
            for target, chart in [(zeros, red), (zeros.at[512].add(1), red), (zeros, blue)]]
    tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=0, encode=lambda *a, **kw: [3], decode=lambda *a, **kw: "a")
    plan = grpo.create_grpo_batch_plan(
        rows, tokenizer, num_generations=2, batch_size=2, steps_per_generation=1, num_iterations=1,
        grad_accum=1, sampling=grpo.GRPOSampling(max_tokens=2), max_seq_length=32, shuffle=False, num_epochs=2)

    def reward(target, chart, **kw):
        return [float(not t[512].item() and c.convert("RGB").getpixel((0, 0))[0] > 0) for t, c in zip(target, chart)]

    plan.bind(lambda ids: mx.zeros((*ids.shape, 8)), [reward], trainer_state=SimpleNamespace(num_input_tokens_seen=0))
    for index in range(len(plan)):
        plan[index]
    assert list(plan.schedule) == [(0,), (1,), (2,), (1,), (2,), (1,)]
