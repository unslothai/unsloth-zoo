# SPDX-License-Identifier: AGPL-3.0-or-later
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import collections
import math
import types

import pytest
import torch

import unsloth_zoo.rl_replacements as rr

EPS_LOW, EPS_HIGH = 0.2, 0.28
LOSS_TYPES = ("grpo", "bnpo", "dr_grpo", "dapo")
IS_MODES = (None, "token_truncate", "token_mask", "sequence_truncate", "sequence_mask")


def _assert_loss_close(head, base):
    # atol 1e-6 because a near-zero float32 loss residue changes its last bits when rows are dropped.
    torch.testing.assert_close(head, base, rtol = 1e-6, atol = 1e-6)


@pytest.fixture(autouse = True)
def _log_prob_route(monkeypatch):
    import unsloth_zoo.fused_losses.fused_grpo as _fused_grpo
    monkeypatch.setattr(_fused_grpo, "GRPO_FWD_GRAD", False)
    monkeypatch.delenv("UNSLOTH_GRPO_SKIP_ZERO_ADVANTAGE", raising = False)


_IS_LOG_RATIO_BOUND = 20.0


def _trl_loss(new, old, sampling, adv, mask, loss_type, level, is_mode, ga = 1, max_len = 16, num_items = None,
              clip_min = None, clip_max = 3.0, beta = 0.0, ref = None, spg = 4):
    """TRL 1.18 _compute_loss plus the IS ratio from _generate_and_score_completions, in float64."""
    old = new.detach() if old is None else old
    a = adv.unsqueeze(1)
    log_ratio = new - old
    if level == "token":
        log_w = log_ratio
    else:
        log_w = ((log_ratio * mask).sum(-1) / mask.sum(-1).clamp(min = 1.0)).unsqueeze(-1)
    coef_1 = torch.exp(log_w)
    coef_2 = torch.clamp(coef_1, 1 - EPS_LOW, 1 + EPS_HIGH)
    per_token = -torch.min(coef_1 * a, coef_2 * a)
    if is_mode is not None:
        diff = torch.nan_to_num((old - sampling) * mask, nan = 0.0)
        if is_mode.startswith("sequence"):
            diff = diff.sum(-1, keepdim = True)
        # grpo_compute_loss clamps the IS log ratio to +-20 like verl (#2818); TRL does not.
        ratio = torch.exp(torch.clamp(diff, min = -_IS_LOG_RATIO_BOUND, max = _IS_LOG_RATIO_BOUND))
        if is_mode.endswith("truncate"):
            ratio = torch.clamp(ratio, min = clip_min, max = clip_max)
        else:
            lo = clip_min if clip_min is not None else -math.inf
            hi = clip_max if clip_max is not None else math.inf
            ratio = ratio.masked_fill((ratio < lo) | (ratio > hi), 0.0)
        per_token = per_token * ratio
    if beta != 0.0:
        kl = torch.exp(ref - new) - (ref - new) - 1
        per_token = per_token + beta * kl
    if loss_type == "grpo":
        loss = ((per_token * mask).sum(-1) / mask.sum(-1).clamp(min = 1.0)).mean()
    elif loss_type == "bnpo":
        loss = (per_token * mask).sum() / mask.sum().clamp(min = 1.0)
    elif loss_type == "dr_grpo":
        loss = (per_token * mask).sum() / (per_token.size(0) * max_len)
    else:
        # num_items_in_batch spans the generation batch: rescaled to one accumulation window.
        return (per_token * mask).sum() / (max(float(num_items), 1.0) * ga / spg)
    return loss / ga


def _zoo_kwargs(loss_type, level, is_mode, ga = 1, max_len = 16, num_items = None, **extra):
    kw = dict(
        loss_type = loss_type, importance_sampling_level = level, epsilon_low = EPS_LOW, epsilon_high = EPS_HIGH,
        max_completion_length = max_len, current_gradient_accumulation_steps = ga, num_processes = 1,
        steps_per_generation = 4,
        num_items_in_batch = num_items, use_vllm = is_mode is not None,
        vllm_importance_sampling_correction = is_mode is not None,
        vllm_importance_sampling_mode = is_mode or "token_truncate",
        vllm_importance_sampling_clip_min = None, vllm_importance_sampling_clip_max = 3.0,
    )
    kw.update(extra)
    return kw


def _batch(rows = 8, cols = 9, seed = 0, d = 0.3, zero_rows = (1, 2, 5), dtype = torch.float64):
    g = torch.Generator().manual_seed(seed)
    lengths = torch.randint(0, cols + 1, (rows,), generator = g)
    lengths[0] = cols
    lengths[3] = 0
    lengths[4] = 1
    mask = (torch.arange(cols)[None] < lengths[:, None]).to(dtype)
    new = -torch.rand(rows, cols, generator = g, dtype = dtype) * 3
    old = new + d * torch.randn(rows, cols, generator = g, dtype = dtype)
    sampling = new + 0.2 * torch.randn(rows, cols, generator = g, dtype = dtype)
    adv = torch.randn(rows, generator = g, dtype = dtype)
    adv[list(zero_rows)] = 0.0
    ids = torch.randint(0, 50, (rows, cols), generator = g)
    return new, old, sampling, adv, mask, ids


def _zoo_loss(new, old, sampling, adv, mask, ids, kw):
    return rr.grpo_compute_loss(None, new, old, sampling, ids, mask, 0.0, adv, **kw)[0]


@pytest.mark.parametrize("loss_type", LOSS_TYPES)
@pytest.mark.parametrize("level", ["token", "sequence"])
@pytest.mark.parametrize("is_mode", IS_MODES)
@pytest.mark.parametrize("d", [0.0, 1e-8, -1e-8, 1e-4, -1e-4, 1.0, -1.0, 20.0, -20.0, 88.0, -88.0])
def test_scored_rows_match_the_whole_batch(loss_type, level, is_mode, d):
    new, old, sampling, adv, mask, ids = _batch(d = 0.0)
    old = new.detach() - d if d != 0.0 else old.detach()   # log ratio new - old = d
    num_items = mask.sum()
    ga = 3
    leaf = new.clone().requires_grad_(True)
    want = _trl_loss(leaf, old, sampling, adv, mask, loss_type, level, is_mode, ga = ga, num_items = num_items)
    (want_grad,) = torch.autograd.grad(want, leaf)

    keep = rr.grpo_zero_advantage_keep(adv, adv.shape[0])
    assert keep is not None and keep.tolist() == [0, 3, 4, 6, 7]
    leaf_k = new[keep].clone().requires_grad_(True)
    kw = _zoo_kwargs(
        loss_type, level, is_mode, ga = ga, num_items = num_items,
        full_batch_rows = torch.tensor(float(adv.shape[0]), dtype = torch.float64),
        full_batch_tokens = mask.sum(),
    )
    got = _zoo_loss(leaf_k, old[keep], sampling[keep], adv[keep], mask[keep], ids[keep], kw)
    (got_grad,) = torch.autograd.grad(got, leaf_k)

    if not torch.isfinite(want):
        pytest.fail(f"oracle not finite: {want}")
    torch.testing.assert_close(got, want, rtol = 1e-12, atol = 1e-15)
    full_grad = torch.zeros_like(want_grad)
    full_grad[keep] = got_grad
    torch.testing.assert_close(full_grad, want_grad, rtol = 1e-12, atol = 1e-15)
    dropped = torch.ones(adv.shape[0], dtype = torch.bool)
    dropped[keep] = False
    assert torch.count_nonzero(want_grad[dropped]) == 0


@pytest.mark.parametrize("loss_type", LOSS_TYPES)
def test_default_normaliser_is_unchanged_without_the_counts(loss_type):
    new, old, sampling, adv, mask, ids = _batch()
    kw = _zoo_kwargs(loss_type, "token", None, num_items = mask.sum())
    got = _zoo_loss(new, old, sampling, adv, mask, ids, kw)
    want = _trl_loss(new, old, sampling, adv, mask, loss_type, "token", None, num_items = mask.sum())
    torch.testing.assert_close(got, want, rtol = 1e-12, atol = 0.0)


@pytest.mark.parametrize("loss_type", LOSS_TYPES)
def test_float32_error_does_not_grow(loss_type):
    new, old, sampling, adv, mask, ids = _batch(rows = 16, cols = 33, zero_rows = range(0, 16, 2))
    want = _trl_loss(new, old, sampling, adv, mask, loss_type, "token", "token_truncate", num_items = mask.sum())
    f = lambda x: x.to(torch.float32)
    full = _zoo_loss(f(new), f(old), f(sampling), f(adv), f(mask), ids,
                     _zoo_kwargs(loss_type, "token", "token_truncate", num_items = f(mask).sum()))
    keep = rr.grpo_zero_advantage_keep(adv, adv.shape[0])
    kept = _zoo_loss(f(new)[keep], f(old)[keep], f(sampling)[keep], f(adv)[keep], f(mask)[keep], ids[keep],
                     _zoo_kwargs(loss_type, "token", "token_truncate", num_items = f(mask).sum(),
                                 full_batch_rows = torch.tensor(16.0), full_batch_tokens = f(mask).sum()))
    err_full = (full.double() - want).abs().item()
    err_kept = (kept.double() - want).abs().item()
    assert err_kept <= max(2 * err_full, 4 * torch.finfo(torch.float32).eps * want.abs().item() + 1e-12)


def test_gradcheck_float64_with_full_counts():
    new, old, sampling, adv, mask, ids = _batch(rows = 6, cols = 5, zero_rows = (1, 2))
    keep = rr.grpo_zero_advantage_keep(adv, 6)
    for loss_type in LOSS_TYPES:
        kw = _zoo_kwargs(loss_type, "token", "sequence_mask", num_items = mask.sum(),
                         full_batch_rows = torch.tensor(6.0, dtype = torch.float64), full_batch_tokens = mask.sum())

        def f(x):
            return _zoo_loss(x, old[keep], sampling[keep], adv[keep], mask[keep], ids[keep], kw)
        assert torch.autograd.gradcheck(f, (new[keep].clone().requires_grad_(True),))


def test_keep_rows_helper():
    adv = torch.tensor([0.0, 1.0, 0.0, -2.0, 0.0, 0.0])
    assert rr.grpo_zero_advantage_keep(adv, 6).tolist() == [1, 3]
    assert rr.grpo_zero_advantage_keep(adv, 6, group_size = 2).tolist() == [0, 1, 2, 3]
    assert rr.grpo_zero_advantage_keep(torch.zeros(4), 4).tolist() == [0, 1]
    assert rr.grpo_zero_advantage_keep(torch.ones(3), 3) is None
    assert rr.grpo_zero_advantage_keep(torch.tensor([float("nan"), 0.0, 0.0]), 3).tolist() == [0, 1]
    assert rr.grpo_zero_advantage_keep(torch.tensor([1e-30, 0.0, 0.0]), 3).tolist() == [0, 1]
    assert rr.grpo_zero_advantage_keep(torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]]), 3).tolist() == [0, 1]
    # Two rows: a second row is always kept, so nothing is dropped.
    assert rr.grpo_zero_advantage_keep(torch.tensor([1e-30, 0.0]), 2) is None
    assert rr.grpo_zero_advantage_keep(torch.zeros(3), 4) is None
    assert rr.grpo_zero_advantage_keep(None, 4) is None


@pytest.mark.parametrize("is_mode", IS_MODES[1:])
@pytest.mark.parametrize("level", ["token", "sequence"])
def test_old_from_new_matches_trl_aligned_pi_old(is_mode, level):
    """pi_old = pi_theta: IS weight is exp(pi_theta - pi_vllm), PPO ratio is 1."""
    new, _, sampling, adv, mask, ids = _batch()
    leaf = new.clone().requires_grad_(True)
    want = _trl_loss(leaf, new.detach(), sampling, adv, mask, "dapo", level, is_mode, num_items = mask.sum())
    (want_grad,) = torch.autograd.grad(want, leaf)
    leaf2 = new.clone().requires_grad_(True)
    old = rr.grpo_old_logps_from_new(leaf2).to(torch.float64)
    assert not old.requires_grad
    got = _zoo_loss(leaf2, old, sampling, adv, mask, ids, _zoo_kwargs("dapo", level, is_mode, num_items = mask.sum()))
    (got_grad,) = torch.autograd.grad(got, leaf2)
    torch.testing.assert_close(got, want, rtol = 1e-12, atol = 1e-15)
    torch.testing.assert_close(got_grad, want_grad, rtol = 1e-12, atol = 1e-15)


def test_old_from_new_is_closer_to_the_oracle_than_a_second_forward():
    new, _, sampling, adv, mask, ids = _batch(rows = 16, cols = 33, zero_rows = ())
    want = _trl_loss(new, new, sampling, adv, mask, "dapo", "token", "token_truncate", num_items = mask.sum())
    f = lambda x: x.to(torch.float32)
    kw = _zoo_kwargs("dapo", "token", "token_truncate", num_items = f(mask).sum())
    second_forward = f(new).to(torch.bfloat16).to(torch.float32)
    base = _zoo_loss(f(new), second_forward, f(sampling), f(adv), f(mask), ids, kw)
    head = _zoo_loss(f(new), rr.grpo_old_logps_from_new(f(new)), f(sampling), f(adv), f(mask), ids, kw)
    assert abs(head.double() - want).item() <= abs(base.double() - want).item()
    assert abs(head.double() - want).item() < 1e-5 * max(1.0, abs(want.item()))


V, H = 16, 6
_APPLY = rr.UnslothEfficientGRPO.apply
# Left-padded prompts (pad 0), right-padded completions; 6 rows = 3 groups of 2.
_IDS = torch.tensor([
    [0, 0, 1, 2, 3, 4, 5, 6],
    [0, 0, 1, 2, 7, 8, 9, 0],
    [1, 2, 6, 7, 3, 4, 6, 9],
    [1, 2, 6, 7, 5, 0, 0, 0],
    [0, 3, 2, 3, 5, 9, 8, 7],
    [0, 3, 2, 3, 11, 12, 0, 0],
])
_COMPLETION = 4


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(V, H)
        self.mix = torch.nn.Linear(H, H)
        self.head = torch.nn.Linear(H, V, bias = False)
        self.device = torch.device("cpu")

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids = None, attention_mask = None, logits_to_keep = None, **kwargs):
        hidden = torch.tanh(self.mix(self.emb(input_ids)))
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        return types.SimpleNamespace(logits = hidden)


def _trainer(model, beta = 0.0, entropy_coef = 0.0, use_vllm = True, correction = True, is_mode = "token_truncate"):
    return types.SimpleNamespace(
        args = types.SimpleNamespace(
            unsloth_grpo_mini_batch = 2, unsloth_logit_chunk_multiplier = 1, off_policy_mask_threshold = None,
            vllm_importance_sampling_mode = is_mode, vllm_importance_sampling_cap = 3.0,
            vllm_importance_sampling_clip_min = None, vllm_importance_sampling_clip_max = 3.0,
            sapo_temperature_pos = 1.0, sapo_temperature_neg = 1.05,
        ),
        processing_class = types.SimpleNamespace(pad_token_id = 0),
        model = model,
        accelerator = types.SimpleNamespace(
            unwrap_model = lambda m, keep_fp32_wrapper = False: m, scaler = None, gather = lambda t: t,
        ),
        control = types.SimpleNamespace(should_evaluate = False),
        _metrics = {"train": collections.defaultdict(list), "eval": collections.defaultdict(list)},
        use_vllm = use_vllm,
        vllm_importance_sampling_correction = correction,
        _autocast_dtype = None,
        beta = beta,
        num_generations = 2,
        entropy_coef = entropy_coef,
    )


def _sampling():
    g = torch.Generator().manual_seed(1)
    return -torch.rand(_IDS.shape[0], _COMPLETION, generator = g) * 2


def _score_old(model):
    with torch.no_grad():
        trainer = _trainer(model, use_vllm = False, correction = False)
        seen = {}

        def spy(new, *args):
            seen["new"] = new.detach().clone()
            return _APPLY(new, *args)
        rr.UnslothEfficientGRPO.apply = spy
        try:
            rr.grpo_accumulated_loss(trainer, _IDS, (_IDS != 0).long(), _COMPLETION, (_IDS[:, -_COMPLETION:] != 0).long(),
                                     torch.ones(_IDS.shape[0]), None, None, loss_type = "dapo",
                                     num_items_in_batch = torch.tensor(1.0))
        finally:
            rr.UnslothEfficientGRPO.apply = _APPLY
    return seen["new"]


def _run(monkeypatch, adv, loss_type = "dapo", skip = True, old = None, old_from_new = False, beta = 0.0, ref = None,
         entropy_coef = 0.0, use_vllm = True, correction = True, is_mode = "token_truncate", prefix_grouper = "0",
         model_fn = None, trainer_attrs = None):
    monkeypatch.setenv("UNSLOTH_GRPO_SEQ_PACKING", "0")
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER", prefix_grouper)
    monkeypatch.setenv("UNSLOTH_RETURN_HIDDEN_STATES", "0")
    monkeypatch.setenv("UNSLOTH_GRPO_SKIP_ZERO_ADVANTAGE", "1" if skip else "0")
    model = (model_fn or _Model)()
    model.train(True)
    trainer = _trainer(model, beta = beta, entropy_coef = entropy_coef, use_vllm = use_vllm, correction = correction,
                       is_mode = is_mode)
    for key, value in (trainer_attrs or {}).items():
        setattr(trainer, key, value)
    calls = []

    def spy(new, *args):
        calls.append(new.shape[0])
        return _APPLY(new, *args)
    monkeypatch.setattr(rr.UnslothEfficientGRPO, "apply", spy)
    mask = (_IDS[:, -_COMPLETION:] != 0).long()
    kwargs = dict(loss_type = loss_type, sampling_per_token_logps = _sampling(), max_completion_length = 8,
                  num_items_in_batch = mask.sum().float(), current_gradient_accumulation_steps = 2,
                  epsilon_low = EPS_LOW, epsilon_high = EPS_HIGH)
    if old_from_new:
        kwargs["old_logps_from_new"] = True
    out = rr.grpo_accumulated_loss(trainer, _IDS, (_IDS != 0).long(), _COMPLETION, mask, adv, old, ref, **kwargs)
    out[0].backward()
    grads = {n: None if p.grad is None else p.grad.detach().clone() for n, p in model.named_parameters()}
    return out, grads, calls, trainer


_ADV = torch.tensor([0.0, 0.0, 1.5, -1.5, 0.0, 0.0])   # groups 0 and 2 have zero variance


@pytest.mark.parametrize("loss_type", LOSS_TYPES)
@pytest.mark.parametrize("is_mode", ["token_truncate", "sequence_mask"])
def test_accumulated_loss_skips_rows_with_identical_loss_and_grads(monkeypatch, loss_type, is_mode):
    old = _score_old(_Model())
    base, base_grads, base_calls, _ = _run(monkeypatch, _ADV, loss_type, skip = False, old = old, is_mode = is_mode)
    head, head_grads, head_calls, trainer = _run(monkeypatch, _ADV, loss_type, skip = True, old = old, is_mode = is_mode)
    assert base_calls == [6] and head_calls == [2]
    assert trainer._unsloth_zero_advantage_rows_skipped == 4
    assert trainer._metrics["train"]["unsloth/zero_advantage_rows_skipped"] == [pytest.approx(4 / 6)]
    _assert_loss_close(head[0], base[0])
    for name in base_grads:
        torch.testing.assert_close(head_grads[name], base_grads[name], rtol = 1e-5, atol = 1e-9)
    assert any(g.abs().sum() > 0 for g in head_grads.values())
    torch.testing.assert_close(head[1], base[1])
    torch.testing.assert_close(head[6], base[6])
    torch.testing.assert_close(head[5], base[5], rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(head[3], base[3], rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(head[4], base[4], rtol = 1e-5, atol = 1e-6)


@pytest.mark.parametrize("fit, kept, forwards", [(1, 3, [1, 1, 1]), (2, 2, [2]), (2, 3, [2, 1]), (3, 3, [3]), (3, 5, [3, 2])])
def test_an_automatic_split_gives_kept_rows_the_rows_per_forward_of_the_full_batch(monkeypatch, fit, kept, forwards):
    # A nearly full card: `fit` rows of the full batch fit in one forward, but only one row of a smaller batch.
    monkeypatch.setattr(rr, "autotune_batch_and_chunks", lambda rows, *a: (fit if rows == 6 else 1, 4))
    adv = torch.tensor([1.5, -1.5, 0.7, -0.3, 0.9, 0.0])
    adv[kept:] = 0.0
    args = _trainer(None).args
    args.unsloth_grpo_mini_batch = args.unsloth_logit_chunk_multiplier = None
    rows = []

    class Counting(_Model):
        def forward(self, input_ids = None, **kwargs):
            rows.append(input_ids.shape[0])
            return super().forward(input_ids = input_ids, **kwargs)
    old = _score_old(_Model())
    head, head_grads, _, _ = _run(monkeypatch, adv, old = old, model_fn = Counting, trainer_attrs = dict(args = args))
    assert rows == forwards
    base, base_grads, _, _ = _run(monkeypatch, adv, old = old, skip = False)
    _assert_loss_close(head[0], base[0])
    for name in base_grads:
        torch.testing.assert_close(head_grads[name], base_grads[name], rtol = 1e-5, atol = 1e-9)


def test_accumulated_loss_keeps_whole_groups_for_the_prefix_grouper(monkeypatch):
    adv = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])   # row 0 is zero inside a non-degenerate group
    _, _, calls, _ = _run(monkeypatch, adv, use_vllm = False, correction = False, prefix_grouper = "1")
    assert calls == [2]
    # One scored row keeps a zero-advantage partner.
    _, _, calls, _ = _run(monkeypatch, adv, use_vllm = False, correction = False, prefix_grouper = "0")
    assert calls == [2]


def test_all_rows_zero_still_runs_two_rows(monkeypatch):
    out, grads, calls, _ = _run(monkeypatch, torch.zeros(6), old = _score_old(_Model()))
    assert calls == [2]
    assert float(out[0]) == 0.0 and all(float(g.abs().sum()) == 0.0 for g in grads.values())


@pytest.mark.parametrize("case", ["beta", "entropy", "kill_switch", "reinforce"])
def test_no_skip_outside_the_exact_cases(monkeypatch, case):
    ref = None
    kw = {}
    if case == "beta":
        ref = _score_old(_Model()) - 0.1
        kw = dict(beta = 0.04, ref = ref)
    elif case == "entropy":
        kw = dict(entropy_coef = 0.01)
    elif case == "kill_switch":
        kw = dict(skip = False)
    elif case in ("luspo", "reinforce"):
        kw = dict(loss_type = case)
    _, _, calls, trainer = _run(monkeypatch, _ADV, old = _score_old(_Model()), **kw)
    assert calls == [6]
    assert not hasattr(trainer, "_unsloth_zero_advantage_rows_skipped")


@pytest.mark.parametrize("is_mode", ["token_truncate", "token_mask", "sequence_truncate", "sequence_mask"])
def test_accumulated_loss_old_from_new_equals_the_scored_pi_old(monkeypatch, is_mode):
    adv = torch.tensor([0.5, -0.5, 1.5, -1.5, 0.2, -0.2])
    old = _score_old(_Model())
    base, base_grads, _, _ = _run(monkeypatch, adv, old = old, is_mode = is_mode, skip = False)
    head, head_grads, _, _ = _run(monkeypatch, adv, old = None, old_from_new = True, is_mode = is_mode, skip = False)
    _assert_loss_close(head[0], base[0])
    for name in base_grads:
        torch.testing.assert_close(head_grads[name], base_grads[name], rtol = 1e-5, atol = 1e-9)
    torch.testing.assert_close(head[3], base[3], rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(head[4], base[4], rtol = 1e-5, atol = 1e-6)


def test_old_from_new_with_skipped_rows_marks_their_is_metrics_unscored(monkeypatch):
    old = _score_old(_Model())
    base, base_grads, _, _ = _run(monkeypatch, _ADV, old = old, skip = False)
    head, head_grads, calls, _ = _run(monkeypatch, _ADV, old = None, old_from_new = True, skip = True)
    assert calls == [2]
    _assert_loss_close(head[0], base[0])
    for name in base_grads:
        torch.testing.assert_close(head_grads[name], base_grads[name], rtol = 1e-5, atol = 1e-9)
    kept = torch.tensor([2, 3])
    dropped = torch.tensor([0, 1, 4, 5])
    assert torch.isnan(head[3][dropped]).all() and torch.isnan(head[4][dropped]).all()
    torch.testing.assert_close(head[3][kept], base[3][kept], rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(head[4][kept], base[4][kept], rtol = 1e-5, atol = 1e-6)


def test_old_from_new_without_the_flag_keeps_the_none_path(monkeypatch):
    adv = torch.tensor([0.5, -0.5, 1.5, -1.5, 0.2, -0.2])
    a, ga, _, _ = _run(monkeypatch, adv, old = None, use_vllm = False, correction = False, skip = False)
    b, gb, _, _ = _run(monkeypatch, adv, old = None, old_from_new = True, use_vllm = False, correction = False, skip = False)
    torch.testing.assert_close(a[0], b[0])
    for name in ga:
        torch.testing.assert_close(ga[name], gb[name])



def test_stochastic_policy_detector():
    plain = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.0))
    assert not rr.grpo_policy_is_stochastic(plain)
    assert rr.grpo_policy_is_stochastic(torch.nn.Sequential(torch.nn.Dropout(0.1)))
    assert rr.grpo_policy_is_stochastic(torch.nn.Sequential(torch.nn.Dropout1d(0.1)))
    loha = torch.nn.Linear(2, 2)
    loha.rank_dropout = {"default": 0.0}
    loha.module_dropout = {"default": 0.0}
    assert not rr.grpo_policy_is_stochastic(torch.nn.Sequential(loha))
    loha.module_dropout = {"default": 0.05}
    assert rr.grpo_policy_is_stochastic(torch.nn.Sequential(loha))
    moe = torch.nn.Linear(2, 2)
    moe.jitter_noise = 0.01
    assert rr.grpo_policy_is_stochastic(torch.nn.Sequential(moe))
    for config, expected in [
        (types.SimpleNamespace(attention_dropout = 0.0, classifier_dropout = 0.1), False),
        (types.SimpleNamespace(attention_dropout = 0.1), True),
        (types.SimpleNamespace(resid_pdrop = 0.1), True),
        (types.SimpleNamespace(router_jitter_noise = 0.1), True),
        (types.SimpleNamespace(router_jitter_noise = 0.0, hidden_dropout = 0), False),
        (types.SimpleNamespace(text_config = types.SimpleNamespace(attention_dropout = 0.2)), True),
        (types.SimpleNamespace(use_dropout = True), False),
        (types.SimpleNamespace(attn_config = {"attn_pdrop": 0.1}), True),
    ]:
        model = torch.nn.Sequential(torch.nn.Linear(2, 2))
        model.config = config
        assert rr.grpo_policy_is_stochastic(model) is expected, config


def test_expert_detector():
    dense = torch.nn.Sequential(torch.nn.Linear(2, 2))
    dense.config = types.SimpleNamespace(hidden_size = 2)
    assert not rr.grpo_policy_has_experts(dense)
    for name in ("num_experts", "num_local_experts", "n_routed_experts"):
        moe = torch.nn.Sequential(torch.nn.Linear(2, 2))
        moe.config = types.SimpleNamespace(**{name: 8})
        assert rr.grpo_policy_has_experts(moe)
    moe = torch.nn.Sequential(torch.nn.Linear(2, 2))
    moe.config = types.SimpleNamespace(text_config = types.SimpleNamespace(num_experts = 4))
    assert rr.grpo_policy_has_experts(moe)


@pytest.mark.parametrize("case", ["dropout", "experts", "deepspeed", "fsdp"])
def test_no_skip_for_random_expert_or_sharded_policies(monkeypatch, case):
    old = _score_old(_Model())
    orig_trainer = _trainer

    def patched_trainer(model, **kw):
        trainer = orig_trainer(model, **kw)
        if case == "dropout":
            model.drop = torch.nn.Dropout(0.1)
        elif case == "experts":
            model.config = types.SimpleNamespace(num_local_experts = 8)
        elif case == "deepspeed":
            trainer.is_deepspeed_enabled = True
        elif case == "fsdp":
            trainer.is_fsdp_enabled = True
        return trainer
    monkeypatch.setitem(globals(), "_trainer", patched_trainer)
    _, _, calls, trainer = _run(monkeypatch, _ADV, old = old)
    assert calls == [6]
    assert not hasattr(trainer, "_unsloth_zero_advantage_rows_skipped")


SKIP_NEW_LOSS_TYPES = ("cispo", "sapo", "vespo")
CISPO_EPS_HIGH = 1.2


@torch.no_grad()
def _trl_gamma_weights(advantages, log_ratio_per_token, mask, importance_sampling_ratio,
                       k_pos = 2.0, lambda_pos = 3.0, k_neg = 3.0, lambda_neg = 2.0):
    """TRL 1.0-1.17 GRPOTrainer.get_gamma_weights, verbatim (1.18 also masks the log IS ratios)."""
    lower_clamp = math.log(1e-8)
    log_ratio_clamped = torch.clamp(log_ratio_per_token, -20.0, 20.0)
    seq_log_ratio = torch.sum(log_ratio_clamped * mask, dim = -1, keepdim = True)
    if importance_sampling_ratio is not None:
        log_is_ratio = torch.clamp(torch.log(importance_sampling_ratio), lower_clamp, 20.0)
        seq_log_ratio += torch.sum(log_is_ratio, dim = -1, keepdim = True)
    log_w_seq = torch.clamp(seq_log_ratio, lower_clamp, 20.0)
    w_seq = torch.exp(log_w_seq)
    is_nonneg_adv = advantages >= 0
    k_seq = torch.where(is_nonneg_adv, k_pos, k_neg)
    lambda_seq = torch.where(is_nonneg_adv, lambda_pos, lambda_neg).clamp(min = 1e-4)
    log_phi = lambda_seq + k_seq * log_w_seq - lambda_seq * w_seq
    return torch.exp(log_phi).nan_to_num(nan = 0.0, posinf = 0.0, neginf = 0.0)


def _trl_is_ratio(old, sampling, mask, is_mode, clip_min = None, clip_max = 3.0):
    diff = torch.nan_to_num((old - sampling) * mask, nan = 0.0)
    ratio = torch.exp(torch.clamp(diff, min = -_IS_LOG_RATIO_BOUND, max = _IS_LOG_RATIO_BOUND))
    if is_mode.endswith("truncate"):
        return torch.clamp(ratio, min = clip_min, max = clip_max)
    lo = clip_min if clip_min is not None else -math.inf
    hi = clip_max if clip_max is not None else math.inf
    return ratio.masked_fill((ratio < lo) | (ratio > hi), 0.0)


def _trl_loss_new(new, old, sampling, adv, mask, loss_type, is_mode, ga = 1, num_items = None, spg = 4):
    a = adv.unsqueeze(1)
    log_ratio = new - old
    coef_1 = torch.exp(log_ratio)
    ratio = _trl_is_ratio(old, sampling, mask, is_mode) if is_mode is not None else None
    if loss_type == "cispo":
        per_token = -torch.clamp(coef_1, max = CISPO_EPS_HIGH).detach() * a * new
    elif loss_type == "sapo":
        t = torch.where(a > 0, 1.0, 1.05)
        per_token = -torch.sigmoid(t * (coef_1 - 1)) * 4 / t * a
    else:
        # TRL >= 1.18 masks ratio <= 0; a dropped token's IS factor is neutral for this gamma.
        vm = mask if ratio is None else mask * (ratio > 0)
        isr = None if ratio is None else torch.where(ratio > 0, ratio, 1.0)
        phi = _trl_gamma_weights(a, log_ratio, vm, isr)
        per_token = -phi * a * new * vm
    if ratio is not None and loss_type != "vespo":
        per_token = per_token * ratio
    if loss_type == "sapo":
        return ((per_token * mask).sum(-1) / mask.sum(-1).clamp(min = 1.0)).mean() / ga
    return (per_token * mask).sum() / (max(float(num_items), 1.0) * ga / spg)


def _zoo_kwargs_new(loss_type, is_mode, ga, num_items, **extra):
    kw = _zoo_kwargs(loss_type, "token", is_mode, ga = ga, num_items = num_items, **extra)
    if loss_type == "cispo":
        kw["epsilon_high"] = CISPO_EPS_HIGH
    if loss_type == "vespo":
        kw["get_gamma_weights"] = _trl_gamma_weights
    return kw


@pytest.mark.parametrize("loss_type", SKIP_NEW_LOSS_TYPES)
@pytest.mark.parametrize("is_mode", [None, "token_truncate", "token_mask"])
@pytest.mark.parametrize("d", [0.0, 1e-8, -1e-8, 1e-4, -1e-4, 1.0, -1.0, 20.0, -20.0, 88.0, -88.0])
def test_new_loss_types_scored_rows_match_the_whole_batch(loss_type, is_mode, d):
    new, old, sampling, adv, mask, ids = _batch(d = 0.0)
    old = new.detach() - d if d != 0.0 else old.detach()
    num_items = mask.sum()
    ga = 3
    leaf = new.clone().requires_grad_(True)
    want = _trl_loss_new(leaf, old, sampling, adv, mask, loss_type, is_mode, ga = ga, num_items = num_items)
    (want_grad,) = torch.autograd.grad(want, leaf)
    assert torch.isfinite(want)

    leaf_f = new.clone().requires_grad_(True)
    full = _zoo_loss(leaf_f, old, sampling, adv, mask, ids, _zoo_kwargs_new(loss_type, is_mode, ga, num_items))
    (full_grad_zoo,) = torch.autograd.grad(full, leaf_f)
    torch.testing.assert_close(full, want, rtol = 1e-12, atol = 1e-15)
    torch.testing.assert_close(full_grad_zoo, want_grad, rtol = 1e-12, atol = 1e-15)

    keep = rr.grpo_zero_advantage_keep(adv, adv.shape[0])
    assert keep is not None and keep.tolist() == [0, 3, 4, 6, 7]
    leaf_k = new[keep].clone().requires_grad_(True)
    kw = _zoo_kwargs_new(
        loss_type, is_mode, ga, num_items,
        full_batch_rows = torch.tensor(float(adv.shape[0]), dtype = torch.float64), full_batch_tokens = mask.sum(),
    )
    got = _zoo_loss(leaf_k, old[keep], sampling[keep], adv[keep], mask[keep], ids[keep], kw)
    (got_grad,) = torch.autograd.grad(got, leaf_k)
    torch.testing.assert_close(got, want, rtol = 1e-12, atol = 1e-15)
    full_grad = torch.zeros_like(want_grad)
    full_grad[keep] = got_grad
    torch.testing.assert_close(full_grad, want_grad, rtol = 1e-12, atol = 1e-15)
    dropped = torch.ones(adv.shape[0], dtype = torch.bool)
    dropped[keep] = False
    assert torch.count_nonzero(want_grad[dropped]) == 0


@pytest.mark.parametrize("loss_type", SKIP_NEW_LOSS_TYPES)
@pytest.mark.parametrize("is_mode", ["token_truncate", "token_mask"])
def test_accumulated_loss_skips_new_loss_types_with_identical_loss_and_grads(monkeypatch, loss_type, is_mode):
    old = _score_old(_Model())
    attrs = dict(get_gamma_weights = _trl_gamma_weights) if loss_type == "vespo" else None
    base, base_grads, base_calls, _ = _run(monkeypatch, _ADV, loss_type, skip = False, old = old, is_mode = is_mode,
                                           trainer_attrs = attrs)
    head, head_grads, head_calls, trainer = _run(monkeypatch, _ADV, loss_type, skip = True, old = old,
                                                 is_mode = is_mode, trainer_attrs = attrs)
    assert base_calls == [6] and head_calls == [2]
    assert trainer._unsloth_zero_advantage_rows_skipped == 4
    _assert_loss_close(head[0], base[0])
    for name in base_grads:
        torch.testing.assert_close(head_grads[name], base_grads[name], rtol = 1e-5, atol = 1e-9)
    assert any(g.abs().sum() > 0 for g in head_grads.values())
    for i in (1, 3, 4, 5, 6):
        torch.testing.assert_close(head[i], base[i], rtol = 1e-5, atol = 1e-6)


E_EXPERTS = 4
# Expert 3 is reached only by tokens 8, 11, 12, which occur only in dropped rows 1, 4, 5.
_EXPERT_OF = torch.tensor([3 if t in (8, 11, 12) else t % 3 for t in range(V)])


class _StackedExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(E_EXPERTS, H, H) * 0.3)

    def forward(self, h, expert):
        out = torch.zeros_like(h)
        for e in expert.unique().tolist():
            idx = (expert == e).nonzero().squeeze(1)
            out = out.index_add(0, idx, h[idx] @ self.weight[e])
        return out


class _ListExperts(torch.nn.ModuleList):
    def __init__(self):
        super().__init__([torch.nn.Linear(H, H, bias = False) for _ in range(E_EXPERTS)])

    def forward(self, h, expert):
        out = torch.zeros_like(h)
        for e in expert.unique().tolist():
            idx = (expert == e).nonzero().squeeze(1)
            out = out.index_add(0, idx, self[e](h[idx]))
        return out


class _MoEModel(torch.nn.Module):
    layout = "stacked"

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(V, H)
        self.gate = torch.nn.Linear(H, E_EXPERTS, bias = False)
        torch.manual_seed(1)
        self.experts = _StackedExperts() if self.layout == "stacked" else _ListExperts()
        self.head = torch.nn.Linear(H, V, bias = False)
        self.device = torch.device("cpu")
        self.config = types.SimpleNamespace(num_experts = E_EXPERTS, num_experts_per_tok = 1)

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids = None, attention_mask = None, logits_to_keep = None, **kwargs):
        h = self.emb(input_ids)
        flat = h.reshape(-1, H)
        expert = _EXPERT_OF[input_ids.reshape(-1)]
        weight = torch.softmax(self.gate(flat), dim = -1).gather(1, expert[:, None])
        hidden = torch.tanh(h + (weight * self.experts(flat, expert)).view_as(h))
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        return types.SimpleNamespace(logits = hidden)


class _ListMoEModel(_MoEModel):
    layout = "list"


def _adamw_after(model):
    opt = torch.optim.AdamW(model.parameters(), lr = 1e-2, weight_decay = 0.1)
    opt.step()
    return {n: p.detach().clone() for n, p in model.named_parameters()}, opt


@pytest.mark.parametrize("loss_type", ("grpo", "dapo", "cispo", "sapo"))
def test_stacked_experts_skip_with_identical_grads_and_adamw_step(monkeypatch, loss_type):
    old = _score_old(_MoEModel())
    base, base_grads, base_calls, base_trainer = _run(monkeypatch, _ADV, loss_type, skip = False, old = old,
                                                      model_fn = _MoEModel)
    head, head_grads, head_calls, head_trainer = _run(monkeypatch, _ADV, loss_type, skip = True, old = old,
                                                      model_fn = _MoEModel)
    assert base_calls == [6] and head_calls == [2]
    assert head_trainer._unsloth_zero_advantage_rows_skipped == 4
    _assert_loss_close(head[0], base[0])
    for name in base_grads:
        assert base_grads[name] is not None and head_grads[name] is not None, name
        torch.testing.assert_close(head_grads[name], base_grads[name], rtol = 1e-5, atol = 1e-9)
    w = "experts.weight"
    assert float(base_grads[w][3].abs().sum()) == 0.0 and float(head_grads[w][3].abs().sum()) == 0.0
    assert any(float(base_grads[w][e].abs().sum()) > 0 for e in range(3))

    base_params, base_opt = _adamw_after(base_trainer.model)
    head_params, head_opt = _adamw_after(head_trainer.model)
    for (name, p_base), p_head in zip(base_trainer.model.named_parameters(), head_trainer.model.parameters()):
        torch.testing.assert_close(head_params[name], base_params[name], rtol = 1e-5, atol = 1e-9)
        s_base, s_head = base_opt.state[p_base], head_opt.state[p_head]
        assert torch.equal(s_head["step"], s_base["step"]), name
        torch.testing.assert_close(s_head["exp_avg"], s_base["exp_avg"], rtol = 1e-5, atol = 1e-12)
        torch.testing.assert_close(s_head["exp_avg_sq"], s_base["exp_avg_sq"], rtol = 1e-5, atol = 1e-15)
    assert torch.equal(head_params[w][3], base_params[w][3])


def test_per_expert_modules_stay_refused(monkeypatch):
    old = _score_old(_ListMoEModel())
    base, base_grads, base_calls, base_trainer = _run(monkeypatch, _ADV, "dapo", skip = False, old = old,
                                                      model_fn = _ListMoEModel)
    _, _, calls, trainer = _run(monkeypatch, _ADV, "dapo", skip = True, old = old, model_fn = _ListMoEModel)
    assert base_calls == [6] and calls == [6]
    assert not hasattr(trainer, "_unsloth_zero_advantage_rows_skipped")

    monkeypatch.setattr(rr, "grpo_policy_rows_change_experts", lambda model, trainer = None: False)
    _, forced_grads, forced_calls, forced_trainer = _run(monkeypatch, _ADV, "dapo", skip = True, old = old,
                                                         model_fn = _ListMoEModel)
    assert forced_calls == [2]
    assert base_grads["experts.3.weight"] is not None and float(base_grads["experts.3.weight"].abs().sum()) == 0.0
    assert forced_grads["experts.3.weight"] is None
    base_params, _ = _adamw_after(base_trainer.model)
    forced_params, _ = _adamw_after(forced_trainer.model)
    # AdamW weight-decays a zero grad but skips a None one.
    assert not torch.equal(forced_params["experts.3.weight"], base_params["experts.3.weight"])


def test_rows_change_experts_detector():
    dense = torch.nn.Sequential(torch.nn.Linear(2, 2))
    assert not rr.grpo_policy_rows_change_experts(dense)
    assert not rr.grpo_policy_rows_change_experts(_MoEModel())
    assert rr.grpo_policy_rows_change_experts(_ListMoEModel())
    frozen = _ListMoEModel()
    frozen.experts.requires_grad_(False)
    assert rr.grpo_policy_rows_change_experts(frozen)
    unknown = torch.nn.Sequential(torch.nn.Linear(2, 2))
    unknown.config = types.SimpleNamespace(num_local_experts = 8)
    assert rr.grpo_policy_rows_change_experts(unknown)
    shared = torch.nn.Module()
    shared.shared_expert = torch.nn.Linear(2, 2)
    shared.config = types.SimpleNamespace(num_experts = 8)
    assert rr.grpo_policy_rows_change_experts(shared)
    switch = _MoEModel()
    switch.experts = torch.nn.ModuleDict({f"expert_{i}": torch.nn.Linear(2, 2) for i in range(4)})
    assert rr.grpo_policy_rows_change_experts(switch)
    gpt_oss = _MoEModel()
    gpt_oss.experts.gate_up_projs = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(4)])
    assert rr.grpo_policy_rows_change_experts(gpt_oss)
    peft_like = _MoEModel()
    peft_like.experts.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 8), "other": torch.nn.Linear(2, 8)})
    assert not rr.grpo_policy_rows_change_experts(peft_like)
    for config in (
        types.SimpleNamespace(num_experts = 4, output_router_logits = True),
        types.SimpleNamespace(num_experts = 4, expert_capacity = 64),
        types.SimpleNamespace(num_experts = 4, text_config = None, capacity_factor = 1.25),
    ):
        model = _MoEModel()
        model.config = config
        assert rr.grpo_policy_rows_change_experts(model), config
    assert rr.grpo_policy_rows_change_experts(_MoEModel(), types.SimpleNamespace(aux_loss_enabled = True))
    assert not rr.grpo_policy_rows_change_experts(_MoEModel(), types.SimpleNamespace(aux_loss_enabled = False))


@pytest.mark.parametrize("case", ["aux_loss", "output_router_logits"])
def test_stacked_experts_refused_with_the_router_aux_loss(monkeypatch, case):
    orig_trainer = _trainer

    def patched_trainer(model, **kw):
        trainer = orig_trainer(model, **kw)
        if case == "aux_loss":
            trainer.aux_loss_enabled = True
        else:
            model.config.output_router_logits = True
        return trainer
    monkeypatch.setitem(globals(), "_trainer", patched_trainer)
    _, _, calls, trainer = _run(monkeypatch, _ADV, old = _score_old(_MoEModel()), model_fn = _MoEModel)
    assert calls == [6]
    assert not hasattr(trainer, "_unsloth_zero_advantage_rows_skipped")


# TRL shuffles the generation batch, so PrefixGrouper groups scattered rows by content.
_SHUFFLE = [0, 2, 4, 1, 3, 5]


@pytest.mark.parametrize("loss_type", LOSS_TYPES)
def test_prefix_grouper_skips_scattered_zero_advantage_rows(monkeypatch, loss_type):
    global _IDS
    ids = _IDS
    monkeypatch.setattr(rr, "_grpo_prefix_grouper_gate", lambda: (1.3, 1024), raising = False)
    try:
        _IDS = ids[_SHUFFLE]
        adv = _ADV[_SHUFFLE]   # No aligned block of 3 is all zero.
        attrs = dict(num_generations = 3)
        kw = dict(loss_type = loss_type, use_vllm = False, correction = False, prefix_grouper = "1", trainer_attrs = attrs)
        old = _score_old(_Model())
        base, base_grads, base_calls, _ = _run(monkeypatch, adv, skip = False, old = old, **kw)
        head, head_grads, head_calls, trainer = _run(monkeypatch, adv, skip = True, old = old, **kw)
    finally:
        _IDS = ids
    assert base_calls == [6] and head_calls == [2]
    assert trainer._unsloth_zero_advantage_rows_skipped == 4
    _assert_loss_close(head[0], base[0])
    for name in base_grads:
        torch.testing.assert_close(head_grads[name], base_grads[name], rtol = 1e-5, atol = 1e-9)
    assert any(g.abs().sum() > 0 for g in head_grads.values())


def _groups(spec):
    gid, P, R = [], [], []
    for g, (p, r, n) in enumerate(spec):
        gid += [g] * n
        P += [p] * n
        R += [r] * n
    return torch.tensor(gid), torch.tensor(P), torch.tensor(R)


def test_prefix_grouper_keep_never_grows_the_forward(monkeypatch):
    monkeypatch.setattr(rr, "_grpo_prefix_grouper_gate", lambda: (1.3, 1024), raising = False)
    keep = rr.grpo_zero_advantage_keep
    groups = _groups([(10, 10, 3), (10, 10, 3)])
    assert keep(torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, -1.0]), 6, prompt_groups = groups).tolist() == [1, 5]
    # Dropping 2 rows of the 500-token prompt would turn PrefixGrouper off (1020 > 760 tokens).
    groups = _groups([(500, 10, 4), (200, 10, 2)])
    assert keep(torch.tensor([1.0, -1.0, 0.0, 0.0, 0.0, 0.0]), 6, prompt_groups = groups).tolist() == [0, 1, 2, 3]
    groups = _groups([(1000, 10, 4)])
    assert keep(torch.tensor([1.0, -1.0, 0.0, 0.0]), 4, prompt_groups = groups) is None
    assert keep(torch.ones(4), 4, prompt_groups = groups) is None
    groups = _groups([(1000, 10, 4), (1000, 10, 2)])
    assert keep(torch.tensor([1.0, -1.0, 0.0, 0.0, 0.0, 0.0]), 6, prompt_groups = groups).tolist() == [0, 1]


def test_prompt_groups_match_by_content():
    ids = _IDS[_SHUFFLE]
    real = ids != 0
    packed = rr.left_pack_padding(ids, 0)
    gid, P, R = rr.grpo_prompt_groups(packed, packed != 0, _COMPLETION, (~real[:, :-_COMPLETION]).sum(1))
    assert gid[0] == gid[3] and gid[1] == gid[4] and gid[2] == gid[5]
    assert len(set(gid.tolist())) == 3
    assert (P + R).tolist() == real.sum(1).tolist()


def test_prefix_grouper_keep_costs_the_two_row_floor(monkeypatch):
    monkeypatch.setattr(rr, "_grpo_prefix_grouper_gate", lambda: (1.3, 1024), raising = False)
    keep = rr.grpo_zero_advantage_keep
    # Shared forward is 600 + 40 tokens; two packed rows are 1220 > 640.
    groups = _groups([(600, 10, 4)])
    assert keep(torch.zeros(4), 4, prompt_groups = groups) is None
    assert keep(torch.tensor([0.0, 1.0, 0.0, 0.0]), 4, prompt_groups = groups) is None
    groups = _groups([(10, 10, 2), (2000, 10, 3)])
    out = keep(torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]), 5, prompt_groups = groups)
    assert out is not None and out.tolist() == [2, 3]


def test_prefix_grouper_ungroupable_layout_still_skips(monkeypatch):
    monkeypatch.setattr(rr, "grpo_prompt_groups", lambda *args, **kwargs: None)
    old = _score_old(_Model())
    kw = dict(use_vllm = False, correction = False, prefix_grouper = "1")
    base, base_grads, base_calls, _ = _run(monkeypatch, _ADV, skip = False, old = old, **kw)
    head, head_grads, head_calls, trainer = _run(monkeypatch, _ADV, skip = True, old = old, **kw)
    assert base_calls == [6] and head_calls == [2]
    assert trainer._unsloth_zero_advantage_rows_skipped == 4
    _assert_loss_close(head[0], base[0])
    for name in base_grads:
        torch.testing.assert_close(head_grads[name], base_grads[name], rtol = 1e-5, atol = 1e-9)


@pytest.mark.parametrize("excluded", ["softcap", "mamba", "one_generation"])
def test_prefix_grouper_excluded_model_skips_without_groups(monkeypatch, excluded):
    seen = []
    monkeypatch.setattr(rr, "grpo_prompt_groups", lambda *args, **kwargs: seen.append(1))
    cfg = {
        "softcap": dict(attn_logit_softcapping = 50.0),
        "mamba": dict(mamba_d_state = 16),
        "one_generation": {},
    }[excluded]

    def model_fn():
        model = _Model()
        model.config = types.SimpleNamespace(**cfg)
        return model
    attrs = dict(num_generations = 1) if excluded == "one_generation" else None
    _, _, calls, trainer = _run(monkeypatch, _ADV, use_vllm = False, correction = False, prefix_grouper = "1",
                                model_fn = model_fn, trainer_attrs = attrs)
    assert seen == [] and calls == [2]
    assert trainer._unsloth_zero_advantage_rows_skipped == 4
    _run(monkeypatch, _ADV, use_vllm = False, correction = False, prefix_grouper = "1")
    assert seen == [1]


@pytest.mark.parametrize("case", ["plain", "output_router_logits", "moe_jitter_eps", "attn_pdrop"])
def test_dbrx_nested_configs_refuse_the_skip(monkeypatch, case):
    # DBRX keeps experts and router jitter in config.ffn_config, attention dropout in attn_config.
    from transformers import DbrxConfig

    class _DbrxModel(_MoEModel):
        def __init__(self):
            super().__init__()
            self.config = DbrxConfig(
                ffn_config = dict(moe_num_experts = E_EXPERTS, moe_top_k = 1,
                                  moe_jitter_eps = 0.01 if case == "moe_jitter_eps" else None),
                attn_config = dict(attn_pdrop = 0.1 if case == "attn_pdrop" else 0.0),
                output_router_logits = case == "output_router_logits",
            )
    _, _, calls, trainer = _run(monkeypatch, _ADV, old = _score_old(_DbrxModel()), model_fn = _DbrxModel)
    assert calls == ([2] if case == "plain" else [6])
    assert hasattr(trainer, "_unsloth_zero_advantage_rows_skipped") is (case == "plain")
    assert rr.grpo_policy_has_experts(_DbrxModel())


def test_dict_ffn_config_counts_as_experts():
    # Remote-code DBRX keeps ffn_config as a plain dict.
    model = torch.nn.Linear(2, 2)
    model.config = types.SimpleNamespace(ffn_config = {"moe_num_experts": 4})
    assert rr.grpo_policy_has_experts(model)
    model.config = types.SimpleNamespace(ffn_config = {"moe_jitter_eps": 0.01})
    assert not rr.grpo_policy_has_experts(model)
    assert rr.grpo_policy_is_stochastic(model)


def _equal_rewards(monkeypatch, on, **kw):
    """The rows each forward with gradients had, beside what _run returns."""
    monkeypatch.setenv("UNSLOTH_GRPO_EQUAL_REWARDS_NO_BACKWARD", "1" if on else "0")
    make, sizes = kw.pop("model_fn", _Model), []

    def model_fn():
        model = make()
        model.head.bias = torch.nn.Parameter(torch.ones(V))
        model.unused = torch.nn.Linear(2, 2)
        model.register_forward_pre_hook(
            lambda m, a, k: sizes.append(tuple(k["input_ids"].shape)) if torch.is_grad_enabled() else None, with_kwargs = True,
        )
        return model
    out, grads, _, trainer = _run(monkeypatch, torch.zeros(6), model_fn = model_fn, **kw)
    return out, grads, sizes, trainer


@pytest.mark.parametrize("model_fn", [_Model, _MoEModel])
@pytest.mark.parametrize("case", ["old", "old from new", "no vllm", "prefix grouper"])
@pytest.mark.parametrize("loss_type", ["grpo", "bnpo", "dapo"])
def test_equal_rewards_change_nothing_but_the_backward(monkeypatch, model_fn, case, loss_type):
    kw = dict(loss_type = loss_type, model_fn = model_fn, trainer_attrs = {"state": types.SimpleNamespace(global_step = 3, _unsloth_grpo_first_step = 0)})
    if case == "old":
        kw["old"] = _score_old(model_fn())
    elif case == "old from new":
        kw["old_from_new"] = True
    else:
        kw.update(use_vllm = False, correction = False, prefix_grouper = str(int(case == "prefix grouper")))
    base, base_grads, base_sizes, base_trainer = _equal_rewards(monkeypatch, False, **kw)
    head, head_grads, head_sizes, head_trainer = _equal_rewards(monkeypatch, True, **kw)
    assert base_sizes and max(math.prod(x) for x in base_sizes) > 6 and head_sizes == [(2, 3)]
    for a, b in zip(base, head):
        assert (a is None) == (b is None) and (a is None or torch.equal(torch.nan_to_num(a.detach(), 7.0), torch.nan_to_num(b.detach(), 7.0)))
    assert float(head[0]) == 0.0 and base_trainer._metrics == head_trainer._metrics
    assert base_grads.keys() == head_grads.keys() and head_grads["unused.weight"] is None
    for name, grad in base_grads.items():
        assert (grad is None) == (head_grads[name] is None), name
        assert grad is None or torch.equal(grad, head_grads[name]) and not grad.any(), name
    old, new = _adamw_after(base_trainer.model)[0], _adamw_after(head_trainer.model)[0]
    assert all(torch.equal(old[k], new[k]) for k in old)
    assert torch.is_grad_enabled()


@pytest.mark.parametrize("case", ["first steps", "first steps after a resume", "one answer differs", "no gradients"])
def test_the_full_backward_stays_otherwise(monkeypatch, case):
    first = {"first steps": 7, "first steps after a resume": 9}.get(case, 6)
    trainer = types.SimpleNamespace(state = types.SimpleNamespace(global_step = 9, _unsloth_grpo_first_step = first))
    adv = torch.tensor([0.0, 1e-8 if case == "one answer differs" else 0.0])
    with torch.set_grad_enabled(case != "no gradients"):
        assert not rr.grpo_no_signal(trainer, adv)


def test_gradients_come_back_on_when_the_scoring_fails(monkeypatch):
    class Fails(_Model):
        def forward(self, *args, **kwargs):
            raise ValueError("no")
    with pytest.raises(ValueError):
        _equal_rewards(monkeypatch, True, model_fn = Fails, trainer_attrs = {"state": types.SimpleNamespace(global_step = 3, _unsloth_grpo_first_step = 0)})
    assert torch.is_grad_enabled()


def test_a_run_counts_its_own_steps(monkeypatch):
    state = types.SimpleNamespace(global_step = 500)
    sizes = []
    for state.global_step in range(500, 504):
        out = _equal_rewards(monkeypatch, True, use_vllm = False, correction = False, trainer_attrs = {"state": state})
        sizes.append(out[2])
    assert sizes[:3] == [sizes[0]] * 3 and sizes[0] != [(2, 3)] and sizes[3] == [(2, 3)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tied", [False, True])
def test_the_head_gets_zeros_without_a_float32_copy(dtype, tied):
    """AdamW still decays the head, hooks fire, and an earlier micro-batch keeps its gradient."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(64, 8, dtype = dtype)

        def forward(self, input_ids, attention_mask = None):
            return types.SimpleNamespace(logits = self.embed(input_ids))

    class Copies(TorchDispatchMode):
        seen = []

        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            out = func(*args, **(kwargs or {}))
            if torch.is_tensor(out) and out.dtype == torch.float32 and out.numel() == 64 * 8:
                self.seen.append(str(func))
            return out

    Copies.seen = []
    net = Net()
    head = net.embed.weight if tied else torch.nn.Parameter(torch.randn(64, 8, dtype = dtype))
    bias = torch.nn.Parameter(torch.randn(64, dtype = dtype))
    fired = []
    for p in (head, bias):
        p.register_post_accumulate_grad_hook(lambda p: fired.append(p))
    ids = torch.tensor([[1, 2, 3, 4]])
    with Copies():
        loss = rr.grpo_zero_gradient_loss(net, head, bias, ids)
        loss.backward()
    assert loss.dtype == torch.float32 and loss.item() == 0.0 and len(fired) == 2
    assert dtype == torch.float32 or not Copies.seen
    for p in (head, bias, net.embed.weight):
        assert p.grad.shape == p.shape and p.grad.dtype == dtype and not p.grad.any()
    before = head.detach().clone()
    torch.optim.AdamW([head], lr = 0.1, weight_decay = 0.5, eps = 1e-4).step()   # 1e-8 is 0 in fp16: 0 / 0
    assert torch.equal(head, before * 0.95) and not torch.equal(head, before)
    head.grad.fill_(3.0)
    rr.grpo_zero_gradient_loss(net, head, bias, ids).backward()
    assert head.grad.eq(3.0).all()
