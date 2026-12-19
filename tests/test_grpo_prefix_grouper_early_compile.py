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

"""Early PrefixGrouper compile in grpo_accumulated_loss, on CPU with CUDA-like ids and stub layout builder and model."""

import contextlib
import inspect
import sys
import textwrap
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

import unsloth_zoo.rl_replacements as rr

PAD_ID, G, P, R, KEEP = 0, 4, 6, 3, 3


class _CudaLike(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _block_source():
    src = inspect.getsource(rr.grpo_accumulated_loss)
    start = src.rindex("\n", 0, src.index("        _pg_result = None\n")) + 1
    end = src.rindex("\n", 0, src.index("# ---- Sequence packing (default-on")) + 1
    return textwrap.dedent(src[start:end])


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace()
        self.pg_calls = []

    def forward(self, input_ids = None, prefix_seg_info = None, **kwargs):
        if prefix_seg_info is not None:
            self.pg_calls.append((prefix_seg_info, torch.is_grad_enabled(), tuple(input_ids.shape)))
        return SimpleNamespace(logits = torch.zeros(1, input_ids.shape[-1], 2))


def _builder(calls, real_masks = None):
    def build(input_ids, logits_to_keep, pad_id, num_generations, left_pad, *, apply_tokr_gate = True,
              max_segment_cap = None, **kwargs):
        calls.append(apply_tokr_gate)
        if real_masks is not None:
            real_masks.append(kwargs.get("real_mask"))
        if apply_tokr_gate:
            return None
        T = P + int((input_ids[:, -logits_to_keep:] != pad_id).sum())
        return SimpleNamespace(
            flat_ids = torch.ones(1, T, dtype = torch.long), position_ids = torch.arange(T)[None],
            prefix_seg_info = "SEG", signature = ("pg", False, False),
        )
    return build


def _ids():
    rows = torch.cat([torch.arange(1, P + 1).repeat(G, 1), torch.full((G, R), 7)], dim = 1)
    return rows.as_subclass(_CudaLike)


def _run(model, build_calls, min_saved = 0, **overrides):
    fake = types.ModuleType("unsloth.utils.prefix_grouper")
    fake.min_saved = lambda: min_saved
    ids = _ids()
    ns = {
        "os": rr.os, "torch": torch,
        "_pg_engage": True,
        "_pg_real_mask": None,
        "_pg_funcs": (_builder(build_calls), lambda model = None: True, lambda: True, lambda: 0.7, 5.0),
        "trainer": SimpleNamespace(num_generations = G, processing_class = SimpleNamespace(pad_token_id = PAD_ID)),
        "unwrapped_model": model,
        "pixel_values": None, "token_type_ids": None, "mm_token_type_ids": None,
        "input_ids": ids, "logits_to_keep": KEEP, "max_left_pad": 0, "batch_size": G,
        "left_pad_tokens_per_prompt": torch.zeros(G, dtype = torch.long),
        "_pg_warm_src": (ids, torch.zeros(G, dtype = torch.long), G * ids.shape[1], None),
        "autocaster": contextlib.nullcontext(), "UNSLOTH_ENABLE_LOGGING": False,
    }
    ns.update(overrides)
    saved = {k: sys.modules.get(k) for k in ("unsloth", "unsloth.utils", "unsloth.utils.prefix_grouper")}
    sys.modules.setdefault("unsloth", types.ModuleType("unsloth"))
    sys.modules.setdefault("unsloth.utils", types.ModuleType("unsloth.utils"))
    sys.modules["unsloth.utils.prefix_grouper"] = fake
    try:
        exec(_block_source(), ns)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return ns


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GRPO_PREFIX_GROUPER_WARMUP", raising = False)


def test_first_not_worth_it_batch_runs_one_no_grad_prefix_grouper_forward():
    model, calls = _Model(), []
    ns = _run(model, calls)
    assert ns["_pg_layout"] is None, "this batch still takes the packed path"
    assert model.pg_calls == [("SEG", False, (1, P + G * R))]
    assert calls == [True, False]
    _run(model, calls)
    assert len(model.pg_calls) == 1
    assert calls == [True, False, True]


def test_early_forward_runs_even_when_this_batch_saves_too_little(monkeypatch):
    # Short early prompts never meet min_saved; a later long-prompt batch would then compile PG mid-run.
    model, calls = _Model(), []
    _run(model, calls, min_saved = 10 ** 9)
    assert model.pg_calls == [("SEG", False, (1, P + G * R))]
    _run(model, calls)
    assert len(model.pg_calls) == 1
    model, calls = _Model(), []
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER_WARMUP", "0")
    _run(model, calls)
    assert model.pg_calls == [] and calls == [True]


def _grad_forward_source():
    src = inspect.getsource(rr.grpo_accumulated_loss)
    start = src.rindex("\n", 0, src.index("        def _pg_grad_forward(")) + 1
    end = src.rindex("\n", 0, src.index("        if _pg_layout is not None:\n            # A verify-phase")) + 1
    return textwrap.dedent(src[start:end])


def _engaged_builder(calls):
    def build(input_ids, logits_to_keep, pad_id, num_generations, left_pad, *, apply_tokr_gate = True,
              max_segment_cap = None):
        calls.append(apply_tokr_gate)
        T = P + int((input_ids[:, -logits_to_keep:] != pad_id).sum())
        return SimpleNamespace(
            flat_ids = torch.ones(1, T, dtype = torch.long), position_ids = torch.arange(T)[None],
            prefix_seg_info = "SEG", signature = ("pg", False, False),
            extract_logps = lambda *a: torch.zeros(G, KEEP),
        )
    return build


def test_warmed_only_once_a_prefix_grouper_forward_ran():
    model, calls = _Model(), []
    funcs = (_engaged_builder(calls), lambda model = None: True, lambda: True, lambda: 0.7, 5.0)
    ns = _run(model, calls, _pg_funcs = funcs)
    # An engaged layout alone may never run (no packed reference to verify against): not warmed yet.
    assert ns["_pg_layout"] is not None and model.pg_calls == []
    assert not getattr(model, "_unsloth_prefix_grouper_warmed", False)
    ns.update(
        total_rows = G, multiplier = 1, lm_head = torch.zeros(5, 3), _refresh_lm_head = lambda: None,
        device_synchronize = lambda: None, chunked_selective_log_softmax = None,
        logit_scale_multiply = None, logit_scale_divide = None, logit_softcapping = None, temperature = 1.0,
    )
    exec(_grad_forward_source(), ns)
    ns["_pg_grad_forward"]()
    assert model._unsloth_prefix_grouper_warmed is True
    # A later batch that does not engage PG must not pay a redundant early forward.
    _run(model, calls)
    assert len(model.pg_calls) == 1 and model.pg_calls[0][1] is True


def _stance_seen_by_the_early_forward(claim):
    import torch._dynamo.eval_frame as eval_frame
    from unsloth_zoo.temporary_patches.utils import UNSLOTH_EAGER_STANCE_OWNED, unsloth_claim_eager_stance

    model, calls, seen = _Model(), [], []

    def forward(input_ids = None, prefix_seg_info = None, **kwargs):
        seen.append(eval_frame._stance.stance)
        return SimpleNamespace(logits = torch.zeros(1, input_ids.shape[-1], 2))
    model.forward = forward
    previous = eval_frame._stance
    torch.compiler.set_stance("eager_on_recompile")
    if claim:
        unsloth_claim_eager_stance(eval_frame._stance, previous)
    try:
        _run(model, calls, unwrapped_model = model)
        return seen, eval_frame._stance.stance
    finally:
        UNSLOTH_EAGER_STANCE_OWNED.clear()
        torch.compiler.set_stance("default")


@pytest.mark.skipif(not hasattr(torch.compiler, "set_stance"), reason = "torch < 2.6 has no Dynamo stance")
def test_early_forward_compiles_after_an_inference_forward_left_the_eager_stance():
    # Under eager_on_recompile Dynamo compiles nothing new, so the kernels' compile check would pass eagerly.
    assert _stance_seen_by_the_early_forward(claim = True) == (["default"], "default")


@pytest.mark.skipif(not hasattr(torch.compiler, "set_stance"), reason = "torch < 2.6 has no Dynamo stance")
def test_early_forward_leaves_a_user_stance_alone():
    assert _stance_seen_by_the_early_forward(claim = False) == (["eager_on_recompile"], "eager_on_recompile")


def test_early_forward_keeps_the_rng_stream():
    model, calls = _Model(), []
    torch.manual_seed(0)
    want = torch.rand(3)
    torch.manual_seed(0)

    def forward(input_ids = None, prefix_seg_info = None, **kwargs):
        torch.rand(5)
        return SimpleNamespace(logits = torch.zeros(1, input_ids.shape[-1], 2))
    model.forward = forward
    _run(model, calls, unwrapped_model = model)
    torch.testing.assert_close(torch.rand(3), want)


def test_early_forward_layout_keeps_real_pad_id_tokens():
    model, calls, masks = _Model(), [], []
    ids = _ids()
    real = torch.ones(ids.shape, dtype = torch.bool)
    _run(model, calls, _pg_funcs = (_builder(calls, masks), lambda model = None: True, lambda: True, lambda: 0.7, 5.0),
         _pg_warm_src = (ids, torch.zeros(G, dtype = torch.long), G * ids.shape[1], real))
    assert len(masks) == 2 and masks[0] is None
    assert masks[1] is real
    assert len(model.pg_calls) == 1
