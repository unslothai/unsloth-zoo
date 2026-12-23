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

"""Zero-advantage skip steps must share one compiled loss graph; a mid-run recompile costs 15-25 s."""

import ast
import builtins
import inspect
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

import unsloth_zoo.rl_replacements as rr
import unsloth_zoo.temporary_patches.utils as tp_utils

ROWS, COLS = 8, 6


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GRPO_SKIP_ZERO_ADVANTAGE", raising = False)
    monkeypatch.delenv("UNSLOTH_GRPO_SEQ_PACKING", raising = False)
    monkeypatch.delenv("UNSLOTH_GRPO_SEQ_PACKING_VERIFY", raising = False)


def _skip_block():
    src = inspect.getsource(rr.grpo_accumulated_loss)
    start = src.rindex("\n", 0, src.index("# Skip zero-advantage rows")) + 1
    end = src.rindex("\n", 0, src.index("unwrapped_model = trainer.accelerator.unwrap_model")) + 1
    return textwrap.dedent(src[start:end])


def _trainer():
    return SimpleNamespace(
        beta = 0.0, use_vllm = True, num_generations = ROWS, _metrics = {"train": {}},
        _unsloth_zero_advantage_policy_ok = True, is_deepspeed_enabled = False, is_fsdp_enabled = False,
        args = SimpleNamespace(unsloth_grpo_mini_batch = None, unsloth_logit_chunk_multiplier = None),
    )


def _skip(advantages, loss_type, seed, splits = None):
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(2, COLS + 1, (ROWS,), generator = g)
    mask = (torch.arange(COLS)[None] < lengths[:, None]).to(torch.float32)
    old = -torch.rand(ROWS, COLS, generator = g)
    trainer = _trainer()
    trainer.args.unsloth_grpo_mini_batch = splits
    ns = {
        "os": rr.os, "torch": torch, "trainer": trainer, "_training": True,
        "pixel_values": None, "token_type_ids": None, "mm_token_type_ids": None,
        "_sampler_kl_coef": 0.0, "_need_entropy": False, "_rollout_logps_as_old": False,
        "_rollout_metrics_all_rows": False, "_collective_forwards": False, "_rs_retained": False,
        "kwargs": dict(loss_type = loss_type), "advantages": advantages.clone(), "total_rows": ROWS,
        "input_ids": torch.randint(1, 50, (ROWS, COLS + 3), generator = g),
        "attention_mask": torch.ones(ROWS, COLS + 3, dtype = torch.long),
        "completion_input_ids": torch.randint(1, 50, (ROWS, COLS), generator = g),
        "completion_mask": mask, "kept_completion_rows": None,
        "old_logps": old, "ref_logps": None, "sampling_per_token_logps": None,
        "left_pad_tokens_per_prompt": torch.zeros(ROWS, dtype = torch.long), "pad_eos_rows": None,
        # With old_logps from a pass that did not mark its prompt layout, grpo_accumulated_loss sets this to None.
        "prompt_real_mask": None, "_sampling_support": None,
        "autotune_batch_and_chunks": rr.autotune_batch_and_chunks,
        "logits_to_keep": COLS, "seq_len": COLS + 3, "hidden_dim": 8, "vocab_dim": 50, "dtype_bytes": 32, "B": splits or 1, "multiplier": 1,
    }
    block = _skip_block()
    missing = sorted(_free_names(block) - set(ns) - set(dir(builtins)))
    # The block is cut out of grpo_accumulated_loss, so a local it starts reading has to be added
    # above; say which, instead of a NameError from inside the exec.
    assert not missing, f"the skip block now reads locals this test does not set: {missing}"
    exec(block, ns)
    return ns


def _free_names(source):
    """Names the block reads before (or without) assigning them itself."""
    tree = ast.parse(source)
    assigned = {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    assigned |= {
        alias.asname or alias.name.split(".")[0]
        for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assigned |= {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}
    assigned |= {
        node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    loaded = {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    return loaded - assigned


def _loss(ns, loss_type):
    kw = dict(
        loss_type = loss_type, importance_sampling_level = "token", epsilon_low = 0.2, epsilon_high = 0.28,
        max_completion_length = COLS, current_gradient_accumulation_steps = 1, num_processes = 1,
        steps_per_generation = 1, num_items_in_batch = ns["completion_mask"].sum(), use_vllm = False,
        vllm_importance_sampling_correction = False,
    )
    kw.update(ns["kwargs"])
    new = (ns["old_logps"] + 0.01).requires_grad_(True)
    loss = rr.UnslothEfficientGRPO.apply(
        new, ns["old_logps"].detach(), None, None, None, ns["completion_input_ids"], ns["completion_mask"],
        ns["advantages"], 0.0, None, 1, kw, None,
    )[0]
    (grad,) = torch.autograd.grad(loss, new)
    return loss.detach(), grad


def _advantages(kind, seed):
    adv = torch.randn(ROWS, generator = torch.Generator().manual_seed(100 + seed))
    if kind == "zero":
        return torch.zeros(ROWS)
    if kind == "partial":
        adv[[1, 4, 5]] = 0.0
    return adv


@pytest.mark.parametrize("loss_type", ["grpo", "dapo"])
def test_zero_then_nonzero_steps_share_one_loss_graph(monkeypatch, loss_type):
    def eager_compile(fullgraph = False, **kw):
        kw.pop("options", None)
        return lambda f: torch.compile(f, fullgraph = fullgraph, backend = "eager", **kw)
    monkeypatch.setattr(tp_utils, "torch_compile_with_fallback", eager_compile)

    compiles = []
    def on_start(args = None):
        compiles.append(getattr(args, "compile_id", None))
    from torch._dynamo.callback import callback_handler
    torch._dynamo.reset()
    callback_handler.register_start_callback(on_start)
    try:
        for step, kind in enumerate(["zero", "zero", "nonzero", "zero", "partial", "nonzero"]):
            _loss(_skip(_advantages(kind, step), loss_type, step), loss_type)
    finally:
        callback_handler.remove_start_callback(on_start)
    assert len(compiles) == 1, f"loss compiled {len(compiles)} times: {compiles}"


@pytest.mark.parametrize("loss_type", ["grpo", "bnpo", "dr_grpo", "dapo"])
def test_normaliser_kwargs_on_a_step_that_drops_nothing_match_their_absence(loss_type):
    ns = _skip(_advantages("nonzero", 3), loss_type, 3)
    assert "full_batch_rows" in ns["kwargs"] and ns["_row_keep"] is None
    with_counts = _loss(ns, loss_type)
    for k in ("full_batch_rows", "full_batch_tokens"):
        ns["kwargs"].pop(k)
    without = _loss(ns, loss_type)
    torch.testing.assert_close(with_counts[0], without[0], rtol = 1e-6, atol = 0)
    torch.testing.assert_close(with_counts[1], without[1], rtol = 1e-6, atol = 0)


def test_keep_at_least_two_rows():
    assert rr.grpo_zero_advantage_keep(torch.zeros(4), 4).tolist() == [0, 1]
    # Partners are the first zero rows, which can split a group.
    assert rr.grpo_zero_advantage_keep(torch.tensor([0.0, 0.0, 1.5, 0.0]), 4).tolist() == [0, 2]
    assert rr.grpo_zero_advantage_keep(torch.zeros(6), 6, group_size = 3).tolist() == [0, 1]
    assert rr.grpo_zero_advantage_keep(torch.zeros(2), 2) is None
    assert rr.grpo_zero_advantage_keep(torch.zeros(1), 1) is None


@pytest.mark.parametrize("splits", range(1, ROWS + 1))
def test_an_all_zero_step_keeps_the_rows_per_forward_with_a_set_mini_batch(splits):
    # unsloth_grpo_mini_batch is a split count; the kept two rows must not run as one-row forwards.
    ns = _skip(_advantages("zero", 0), "grpo", 0, splits = splits)
    assert ns["total_rows"] == 2
    ordinary = -(-ROWS // splits)
    assert -(-ns["total_rows"] // ns["B"]) == min(ordinary, 2)


def test_sliced_logps_offset_does_not_recompile_the_loss(monkeypatch):
    # An offset equal to ROWS is duck-sized with the row count; the later offsets must not recompile the loss.
    def eager_compile(fullgraph = False, **kw):
        kw.pop("options", None)
        return lambda f: torch.compile(f, fullgraph = fullgraph, backend = "eager", **kw)
    monkeypatch.setattr(tp_utils, "torch_compile_with_fallback", eager_compile)
    compiles = []
    from torch._dynamo.callback import callback_handler
    on_start = lambda args = None: compiles.append(getattr(args, "compile_id", None))
    torch._dynamo.reset()
    callback_handler.register_start_callback(on_start)
    try:
        for step, lead in enumerate([ROWS, ROWS + 3, ROWS + 5]):
            ns = _skip(_advantages("nonzero", step), "dapo", step)
            wide = torch.zeros(ROWS, lead + COLS)
            wide[:, lead:] = ns["old_logps"]
            ns["old_logps"] = wide[:, lead:]
            assert ns["old_logps"].storage_offset() == lead
            _loss(ns, "dapo")
    finally:
        callback_handler.remove_start_callback(on_start)
    assert len(compiles) == 1, f"loss compiled {len(compiles)} times: {compiles}"
