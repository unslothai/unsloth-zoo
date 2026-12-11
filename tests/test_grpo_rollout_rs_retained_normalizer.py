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

"""UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained: token-mean losses divide by the tokens rollout_rs keeps
(per row for grpo / sapo, per micro-batch for bnpo, over the generation batch and every process for
cispo / dapo / vespo). The default keeps every completion token in the normaliser, unchanged."""
import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import unsloth_zoo.rl_replacements as rr

EPS_LOW, EPS_HIGH = 0.2, 0.28
RS = ("token_k3", "0.01")


def _kwargs(loss_type, mask, retained, num_items = None, ga = 1, spg = 1, procs = 1):
    kw = dict(
        loss_type = loss_type, epsilon_low = EPS_LOW, epsilon_high = EPS_HIGH, max_completion_length = mask.shape[1],
        num_items_in_batch = mask.sum() if num_items is None else num_items,
        current_gradient_accumulation_steps = ga, steps_per_generation = spg, num_processes = procs,
        importance_sampling_level = "token", use_vllm = True, vllm_importance_sampling_correction = True,
        vllm_importance_sampling_mode = "token_truncate", vllm_importance_sampling_clip_min = None,
        vllm_importance_sampling_clip_max = 3.0, use_bias_correction_kl = False,
        rollout_rs = rr.grpo_parse_rollout_rs(*RS),
    )
    if retained is not None:
        kw["rollout_rs_retained"] = retained
    return kw


def _loss(new, old, sampling, mask, adv, loss_type, retained, **kw):
    out = rr.grpo_compute_loss(None, new, old, sampling, torch.zeros_like(mask), mask, 0.0, adv,
                               **_kwargs(loss_type, mask, retained, **kw))
    return out[0]


def _per_token(new, old, sampling, mask, adv):
    """fp64 per-token policy term with rejected tokens zeroed (token_k3 rejection, truncated IS at 3)."""
    m = mask.double()
    lr = torch.nan_to_num((old - sampling) * m, nan = 0.0).clamp(-20, 20)
    keep = ((lr.expm1() - lr) * m <= float(RS[1])).double() * m
    ratio = torch.where(keep > 0, lr, torch.zeros_like(lr)).exp().clamp(max = 3.0)
    coef = torch.where(m > 0, new - old, torch.zeros_like(new)).exp()
    a = adv.unsqueeze(1)
    pol = -torch.min(coef * a, coef.clamp(1 - EPS_LOW, 1 + EPS_HIGH) * a) * ratio
    return torch.where(keep > 0, pol, torch.zeros_like(pol)), keep


def _data(seed, rows = 4, cols = 7, scale = 0.2):
    g = torch.Generator().manual_seed(seed)
    new = -torch.rand(rows, cols, generator = g, dtype = torch.float64) * 3
    old = new + torch.randn(rows, cols, generator = g, dtype = torch.float64) * 0.05
    sampling = old + torch.randn(rows, cols, generator = g, dtype = torch.float64) * scale
    mask = (torch.rand(rows, cols, generator = g) > 0.15).long()
    adv = torch.randn(rows, generator = g, dtype = torch.float64)
    return new.requires_grad_(True), old, sampling, mask, adv


def test_scan_probe_two_of_five_retained():
    # Unit contributions (coef 1, advantage -1), 2 of 5 tokens kept: 0.4 by default, 1.0 retained.
    new = torch.zeros(1, 5, dtype = torch.float64, requires_grad = True)
    old = torch.zeros(1, 5, dtype = torch.float64)
    sampling = torch.tensor([[0.0, 0.0, -2.0, -2.0, -2.0]], dtype = torch.float64)
    mask = torch.ones(1, 5, dtype = torch.long)
    adv = -torch.ones(1, dtype = torch.float64)
    for loss_type in ("grpo", "bnpo", "dapo"):
        base = _loss(new, old, sampling, mask, adv, loss_type, None)
        torch.testing.assert_close(base, torch.tensor(0.4, dtype = torch.float64), rtol = 0, atol = 1e-15)
        kw = dict(num_items = torch.tensor(2.0, dtype = torch.float64)) if loss_type == "dapo" else {}
        ret = _loss(new, old, sampling, mask, adv, loss_type, True, **kw)
        torch.testing.assert_close(ret, torch.tensor(1.0, dtype = torch.float64), rtol = 0, atol = 1e-15)


@pytest.mark.parametrize("loss_type", ["grpo", "sapo", "bnpo", "dr_grpo"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_retained_matches_fp64_oracle(loss_type, seed):
    new, old, sampling, mask, adv = _data(seed)
    if loss_type == "sapo":
        # sapo has its own token term; check the normaliser through the original loss instead.
        base_rows = []
        for r in range(new.shape[0]):
            sl = slice(r, r + 1)
            base_rows.append(_loss(new[sl], old[sl], sampling[sl], mask[sl], adv[sl], "sapo", None))
        _, keep = _per_token(new.detach(), old, sampling, mask, adv)
        n, k = mask.double().sum(-1), keep.sum(-1)
        want = torch.stack([b * n[i].clamp(min = 1) / k[i].clamp(min = 1) for i, b in enumerate(base_rows)]).mean()
        got = _loss(new, old, sampling, mask, adv, "sapo", True)
        torch.testing.assert_close(got, want, rtol = 1e-12, atol = 1e-15)
        return
    pt, keep = _per_token(new, old, sampling, mask, adv)
    assert 0 < int(keep.sum()) < int(mask.sum()), "the threshold should reject some tokens"
    if loss_type == "grpo":
        want = (pt.sum(-1) / keep.sum(-1).clamp(min = 1)).mean()
    elif loss_type == "bnpo":
        want = pt.sum() / keep.sum().clamp(min = 1)
    else:
        # dr_grpo's normaliser is a constant: retained changes nothing.
        want = pt.sum() / (pt.shape[0] * pt.shape[1])
    got = _loss(new, old, sampling, mask, adv, loss_type, True)
    torch.testing.assert_close(got, want, rtol = 1e-12, atol = 1e-15)
    got.backward()
    g = new.grad.clone()
    new.grad = None
    want.backward()
    torch.testing.assert_close(g, new.grad, rtol = 1e-10, atol = 1e-14)


@pytest.mark.parametrize("loss_type", ["grpo", "sapo", "bnpo", "dapo", "cispo", "dr_grpo"])
def test_default_is_bitwise_unchanged(loss_type):
    new, old, sampling, mask, adv = _data(5)
    a = _loss(new, old, sampling, mask, adv, loss_type, None)
    (ga,) = torch.autograd.grad(a, new)
    b = _loss(new, old, sampling, mask, adv, loss_type, False)
    (gb,) = torch.autograd.grad(b, new)
    assert torch.equal(a, b) and torch.equal(ga, gb)


@pytest.mark.parametrize("loss_type", ["grpo", "sapo", "bnpo", "dapo", "cispo"])
def test_all_rejected_is_zero_not_nan(loss_type):
    new, old, sampling, mask, adv = _data(3)
    sampling = old - 5.0  # k3(5) >> 0.01: every token rejected
    kw = dict(num_items = torch.tensor(0.0, dtype = torch.float64)) if loss_type in ("dapo", "cispo") else {}
    loss = _loss(new, old, sampling, mask, adv, loss_type, True, **kw)
    loss.backward()
    assert loss.item() == 0.0 and torch.isfinite(new.grad).all() and not new.grad.any()


def _buffers(seed, scale):
    new, old, sampling, mask, adv = _data(seed, scale = 0.0 if scale is None else scale)
    if scale is None:
        sampling = old - 5.0  # k3(5) >> 0.01: every token rejected
    return dict(new = new.detach(), old_per_token_logps = old, sampling_per_token_logps = sampling,
                completion_mask = mask, advantages = adv)


class _Trainer:
    def __init__(self, buffers):
        self._buffered_inputs = buffers


# Rank r, micro-batch m: different rollout gaps give different acceptance rates; None rejects every token.
SCALES = {"mixed": ((0.1, 0.3), (0.15, 0.6)), "none_kept": ((None, None), (None, None))}


def _worker(rank, world, port, case, loss_type, out):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank = rank, world_size = world)
    try:
        bufs = [_buffers(10 * rank + m, SCALES[case][rank][m]) for m in range(2)]
        parsed = rr.grpo_parse_rollout_rs(*RS)
        items = rr.grpo_rollout_rs_retained_items(_Trainer(bufs), parsed)
        assert rr.grpo_rollout_rs_retained_items(_Trainer(bufs), parsed) is items  # cached: one all-reduce
        losses, grads = [], []
        for b in bufs:
            new = b["new"].clone().requires_grad_(True)
            # Two micro-batches per optimizer step, generated together (steps_per_generation = 2).
            loss = rr.grpo_compute_loss(
                None, new, b["old_per_token_logps"], b["sampling_per_token_logps"],
                torch.zeros_like(b["completion_mask"]), b["completion_mask"], 0.0, b["advantages"],
                **dict(_kwargs(loss_type, b["completion_mask"], True, num_items = items, ga = 2, spg = 2, procs = world)),
            )[0]
            loss.backward()
            losses.append(loss.detach())
            grads.append(new.grad)
        payload = torch.cat([torch.stack(losses), torch.stack(grads).flatten(), items.reshape(1).double()])
        gathered = [torch.zeros_like(payload) for _ in range(world)]
        dist.all_gather(gathered, payload)
        if rank == 0:
            torch.save(torch.stack(gathered), out)
    finally:
        dist.destroy_process_group()


def _free_port():
    from _rendezvous_port import free_port

    return free_port()


@pytest.mark.skipif(not dist.is_available() or sys.platform == "win32", reason = "needs torch.distributed gloo")
@pytest.mark.parametrize("case", ["mixed", "none_kept"])
@pytest.mark.parametrize("loss_type", ["dapo", "grpo"])
def test_two_ranks_two_micro_batches_match_unsplit_retained_mean(tmp_path, case, loss_type):
    world, out = 2, str(tmp_path / "gathered.pt")
    mp.spawn(_worker, args = (world, _free_port(), case, loss_type, out), nprocs = world, join = True)
    gathered = torch.load(out)
    bufs = [[_buffers(10 * r + m, SCALES[case][r][m]) for m in range(2)] for r in range(world)]
    flat = [b for rank in bufs for b in rank]
    news = [b["new"].clone().requires_grad_(True) for b in flat]
    terms = [_per_token(n, b["old_per_token_logps"], b["sampling_per_token_logps"], b["completion_mask"], b["advantages"])
             for n, b in zip(news, flat)]
    kept = sum(k.sum() for _, k in terms)
    if case == "mixed":
        rates = [float(k.sum() / b["completion_mask"].sum()) for (_, k), b in zip(terms, flat)]
        assert 0 < min(rates) < max(rates) < 1 and len(set(round(r, 6) for r in rates)) == 4, rates
    else:
        assert kept.item() == 0
    if loss_type == "grpo":
        # Unsplit: mean over every completion of its retained-token mean.
        want = torch.cat([pt.sum(-1) / k.sum(-1).clamp(min = 1) for pt, k in terms]).mean()
    else:
        want = sum(pt.sum() for pt, _ in terms) / kept.clamp(min = 1)
    want.backward()
    n_rows, n_cols = flat[0]["completion_mask"].shape
    for r in range(world):
        row = gathered[r]
        assert torch.isfinite(row).all()
        if loss_type != "grpo":
            assert row[-1].item() == kept.item()  # the all-reduced retained count
        grads = row[2:2 + 2 * n_rows * n_cols].reshape(2, n_rows, n_cols)
        for m in range(2):
            # DDP averages each parameter gradient over the processes: d(objective) / d(new) = grad / world.
            torch.testing.assert_close(grads[m] / world, news[2 * r + m].grad, rtol = 1e-10, atol = 1e-14)
    # Summed accumulated losses, averaged over processes, give the unsplit objective.
    total = gathered[:, :2].sum() / world
    torch.testing.assert_close(total, want.detach(), rtol = 1e-12, atol = 1e-15)
    if case == "none_kept":
        assert total.item() == 0.0 and not gathered[:, 2:-1].any()


def test_retained_items_cached_per_generation_batch_and_needs_old_logps():
    parsed = rr.grpo_parse_rollout_rs(*RS)
    bufs = [_buffers(0, 0.2), _buffers(1, 0.4)]
    want = sum(_per_token(b["new"], b["old_per_token_logps"], b["sampling_per_token_logps"],
                          b["completion_mask"], b["advantages"])[1].sum() for b in bufs)
    got = rr.grpo_rollout_rs_retained_items(_Trainer(bufs), parsed)
    assert got.item() == want.item()
    # A new generation batch is new dicts: counted again.
    bufs2 = [_buffers(2, 0.9)]
    assert rr.grpo_rollout_rs_retained_items(_Trainer(bufs2), parsed).item() != got.item()
    missing = [dict(_buffers(3, 0.2), old_per_token_logps = None)]
    with pytest.raises(ValueError, match = "UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY=0"):
        rr.grpo_rollout_rs_retained_items(_Trainer(missing), parsed)


def _packed_batch(seed, pads = (2, 0, 1, 2), lengths = (7, 5, 6, 3), P = 0):
    """A left-padded prompt / right-padded completion batch, pi_old on Unsloth's left-packed window
    (ltk + max pad columns, row b's completion from column max_pad - pad_b), rollout logps per completion."""
    g = torch.Generator().manual_seed(seed)
    rows, ltk, plen, max_pad = len(pads), max(lengths), 4, max(pads)
    pads, lengths = torch.tensor(pads), torch.tensor(lengths)
    prompt_mask = (torch.arange(plen).unsqueeze(0) >= pads.unsqueeze(1)).long()
    prompt_ids = torch.randint(3, 50, (rows, plen), generator = g) * prompt_mask + P * (1 - prompt_mask)
    mask = (torch.arange(ltk).unsqueeze(0) < lengths.unsqueeze(1)).long()
    completion_ids = torch.randint(3, 50, (rows, ltk), generator = g) * mask + P * (1 - mask)
    old = -torch.rand(rows, ltk, generator = g, dtype = torch.float64) * 3
    sampling = old + torch.randn(rows, ltk, generator = g, dtype = torch.float64) * 0.3
    wide = torch.full((rows, ltk + max_pad), -7.0, dtype = old.dtype)
    for r in range(rows):
        wide[r, max_pad - pads[r]: max_pad - pads[r] + ltk] = old[r]
    return dict(prompt_ids = prompt_ids, prompt_mask = prompt_mask, completion_ids = completion_ids, completion_mask = mask,
                old_per_token_logps = wide, sampling_per_token_logps = sampling * mask), old


def _oracle_kept(old, b):
    m = b["completion_mask"].double()
    lr = (old - b["sampling_per_token_logps"]) * m
    return int((((lr.expm1() - lr) * m <= float(RS[1])) & (m > 0)).sum())


def test_retained_items_line_up_left_packed_old_logps():
    # pi_old on the left-packed window, rollout logps in the completion layout.
    parsed = rr.grpo_parse_rollout_rs(*RS)
    b, old = _packed_batch(4)
    want = _oracle_kept(old, b)
    assert 0 < want < int(b["completion_mask"].sum())
    trainer = lambda bufs: _PadEosTrainer(bufs, 0, 1)  # noqa: E731
    assert rr.grpo_rollout_rs_retained_items(trainer([dict(b)]), parsed).item() == want
    with pytest.raises(ValueError, match = "line up"):
        rr.grpo_rollout_rs_retained_items(_Trainer([dict(b, prompt_mask = None)]), parsed)
    # Micro-batch slices keep the generation batch's window width (offset 2) without its max-padded rows.
    slices = [[0, 3], [1, 2]]
    sliced = [{k: v[s] for k, v in b.items()} for s in slices]
    assert int(sliced[1]["prompt_mask"].eq(0).sum(1).max()) < 2
    assert rr.grpo_rollout_rs_retained_items(trainer(sliced), parsed).item() == want
    # A window narrower than a row's padding cannot be lined up.
    with pytest.raises(ValueError, match = "line up"):
        rr.grpo_rollout_rs_retained_items(trainer([dict(b, old_per_token_logps = b["old_per_token_logps"][:, 1:])]), parsed)


@pytest.mark.parametrize("from_mask", [False, True])
def test_retained_count_follows_the_loss_prompt_padding_rule(from_mask):
    # pad == eos with a real pad-id turn end inside a prompt: the loss counts prompt padding by id unless the
    # buffered logps use the real-token layout; the count lines pi_old up the same way the loss does.
    P = 0
    b, _ = _packed_batch(5, P = P)
    b["prompt_ids"][1, 2] = P  # real turn end: prompt_mask keeps it
    trainer = _PadEosTrainer([b], P, P)
    if from_mask:
        trainer._unsloth_grpo_logps_prompt_from_mask = True
    loss_mask, sampling, _ = rr._grpo_rollout_rs_loss_window(trainer, b, b["old_per_token_logps"], b["completion_mask"].shape[1])
    input_ids = torch.cat([b["prompt_ids"], b["completion_ids"]], dim = 1)
    attn = torch.cat([b["prompt_mask"], b["completion_mask"]], dim = 1)
    real = rr.grpo_prompt_real_mask(input_ids, attn, b["completion_mask"].shape[1], P, eos_token_ids = {P})
    ltk = b["completion_mask"].shape[1]
    pads = (~real[:, :-ltk]).sum(1) if from_mask else rr.calculate_pad_tokens_in_prompt(input_ids, ltk, P)
    max_pad = b["old_per_token_logps"].shape[1] - ltk
    if from_mask:
        order = torch.argsort(real, dim = 1, descending = True, stable = True)
        packed, real = input_ids.gather(1, order), real.gather(1, order)
        want = rr.create_completion_attention_mask(packed[:, -(ltk + max_pad):], pads, max_pad, P, real_mask = real[:, -(ltk + max_pad):])
    else:
        packed = rr.left_pack_padding(input_ids, P)
        want = rr.create_completion_attention_mask(packed[:, -(ltk + max_pad):], pads, max_pad, P)
    want = want.long()
    assert int(pads[1]) == (0 if from_mask else 1)
    assert torch.equal(loss_mask.bool(), want.bool())
    assert torch.equal(sampling, rr.align_logprobs_with_mask(b["sampling_per_token_logps"], want))
    # The count is the loss's keep on that window: rejection on pi_old lined up as the loss lines it up.
    rs = rr.grpo_parse_rollout_rs(*RS)
    keep = rr.grpo_rollout_rs_keep(b["old_per_token_logps"] - sampling, want, rs) & want.bool()
    assert 0 < int(keep.sum()) < int(want.sum())
    assert rr.grpo_rollout_rs_retained_items(trainer, rs).item() == int(keep.sum())


def test_normalize_env_parse():
    assert rr.grpo_parse_rollout_rs_normalize("") == "original"
    assert rr.grpo_parse_rollout_rs_normalize(" Retained ") == "retained"
    with pytest.raises(ValueError):
        rr.grpo_parse_rollout_rs_normalize("kept")


@pytest.mark.parametrize("retained", [False, True])
def test_compiles_fullgraph(retained):
    torch._dynamo.reset()
    new, old, sampling, mask, adv = _data(6)
    new, old, sampling, adv = (t.float() for t in (new.detach(), old, sampling, adv))
    kw = _kwargs("bnpo", mask, retained)
    eager = rr.grpo_compute_loss(None, new, old, sampling, torch.zeros_like(mask), mask, 0.0, adv, **kw)[0]
    fn = torch.compile(rr.grpo_compute_loss, fullgraph = True, dynamic = True)
    compiled = fn(None, new, old, sampling, torch.zeros_like(mask), mask, 0.0, adv, **kw)[0]
    torch.testing.assert_close(compiled, eager, rtol = 1e-5, atol = 1e-6)


def _route():
    sys.path.insert(0, os.path.dirname(__file__))
    try:
        import test_grpo_fused_route as route
    finally:
        sys.path.pop(0)
    return route


@pytest.mark.parametrize("loss_type", ["dapo", "bnpo", "grpo"])
def test_env_opt_in_through_grpo_accumulated_loss(monkeypatch, loss_type):
    # Unsloth's layout: pi_old on the left-packed window, vLLM logps in the completion layout.
    route = _route()
    ids, ltk = route.INPUT_IDS, route.LTK
    old_w, _, sampling_w, adv = route._side_inputs(seed = 7)
    mask = (ids[:, -ltk:] != 0).long()
    pads = (ids[:, :-ltk] == 0).sum(dim = 1)
    cols = (old_w.shape[1] - ltk - pads).unsqueeze(1) + torch.arange(ltk).unsqueeze(0)
    sampling = sampling_w.gather(1, cols)
    old_c = old_w.gather(1, cols)
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS", "token_k3")
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD", "0.01")
    lr = (old_c - sampling) * mask
    kept = int((((lr.expm1() - lr) <= 0.01) & (mask > 0)).sum())
    total = int(mask.sum())
    assert 0 < kept < total
    out = {}
    for normalize in ("original", "retained"):
        monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE", normalize)
        buffered = [dict(old_per_token_logps = old_w, sampling_per_token_logps = sampling, completion_mask = mask,
                         prompt_mask = (ids[:, :-ltk] != 0).long(), prompt_ids = ids[:, :-ltk], completion_ids = ids[:, -ltk:])]
        out[normalize] = route._run(False, monkeypatch, loss_type = loss_type, old = old_w, sampling = sampling, adv = adv,
                                    use_vllm = True, is_correction = True, _buffered_inputs = buffered,
                                    completion_mask = mask, mini_batch = ids.shape[0])
        if normalize == "retained" and loss_type == "dapo":
            assert buffered[0][rr._ROLLOUT_RS_RETAINED_KEY].item() == kept
    (lo, go, _), (lr_, gr, _) = out["original"], out["retained"]
    if loss_type == "grpo":
        assert not torch.equal(lo[0], lr_[0])
        return
    # One micro-batch of the whole generation batch: only the normaliser moves, total -> kept tokens.
    scale = total / kept
    torch.testing.assert_close(lr_[0], lo[0] * scale, rtol = 1e-5, atol = 1e-7)
    for name in go:
        torch.testing.assert_close(gr[name], go[name] * scale, rtol = 1e-4, atol = 1e-7, msg = name)


@pytest.mark.parametrize("loss_type", ["dapo", "bnpo", "grpo"])
def test_retained_is_inert_without_vllm_is_correction(monkeypatch, loss_type):
    # rollout_rs rejects only alongside the vLLM IS correction; with it off nothing is rejected, so
    # the retained normaliser must equal the original one (no kept-token count, no all-reduce).
    torch._dynamo.reset()  # earlier tests can exhaust the recompile limit, leaving one arm eager
    route = _route()
    ids, ltk = route.INPUT_IDS, route.LTK
    old_w, _, sampling_w, adv = route._side_inputs(seed = 7)
    mask = (ids[:, -ltk:] != 0).long()
    pads = (ids[:, :-ltk] == 0).sum(dim = 1)
    cols = (old_w.shape[1] - ltk - pads).unsqueeze(1) + torch.arange(ltk).unsqueeze(0)
    sampling = sampling_w.gather(1, cols)
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS", "token_k3")
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD", "0.01")
    out = {}
    for normalize in ("original", "retained"):
        monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE", normalize)
        buffered = [dict(old_per_token_logps = old_w, sampling_per_token_logps = sampling, completion_mask = mask,
                         prompt_mask = (ids[:, :-ltk] != 0).long())]
        out[normalize] = route._run(False, monkeypatch, loss_type = loss_type, old = old_w, sampling = sampling, adv = adv,
                                    use_vllm = True, is_correction = False, _buffered_inputs = buffered,
                                    completion_mask = mask, mini_batch = ids.shape[0])
        assert rr._ROLLOUT_RS_RETAINED_KEY not in buffered[0]
    (lo, go, _), (lr_, gr, _) = out["original"], out["retained"]
    torch.testing.assert_close(lr_[0], lo[0], rtol = 1e-6, atol = 1e-8)
    for name in go:
        torch.testing.assert_close(gr[name], go[name], rtol = 1e-6, atol = 1e-8, msg = name)


class _Tok:
    def __init__(self, pad, eos):
        self.pad_token_id, self.eos_token_id = pad, eos


class _PadEosTrainer(_Trainer):
    def __init__(self, buffers, pad, eos, cover = False):
        super().__init__(buffers)
        self.processing_class = _Tok(pad, eos)
        if cover:
            self._unsloth_grpo_logps_cover_eos = True


@pytest.mark.parametrize("cover", [False, True])
def test_retained_count_uses_the_loss_mask_when_pad_is_eos(cover):
    # pad == eos: the loss's id rule drops the pad-id EOS unless old / ref logps cover it; the count follows.
    P = 0
    parsed = rr.grpo_parse_rollout_rs("token_k3", "1e9")  # keep every token: the count is the mask size
    prompt_ids = torch.tensor([[P, 3, 4], [7, 8, 9]])
    prompt_mask = (torch.arange(3).unsqueeze(0) >= torch.tensor([[1], [0]])).long()
    ids = torch.tensor([[5, 6, P, P], [5, 6, 7, 8]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    b = dict(prompt_ids = prompt_ids, prompt_mask = prompt_mask, completion_ids = ids, completion_mask = mask,
             old_per_token_logps = torch.zeros(2, 5, dtype = torch.float64),  # Unsloth's packed window: ltk + 1
             sampling_per_token_logps = torch.zeros(2, 4, dtype = torch.float64))
    got = rr.grpo_rollout_rs_retained_items(_PadEosTrainer([b], P, P, cover), parsed).item()
    # The loss's own mask over the left-packed window, as grpo_accumulated_loss builds it.
    full = rr.left_pack_padding(torch.cat([prompt_ids, ids], dim = 1), P)
    pads = (prompt_mask == 0).sum(dim = 1)
    trainer = _PadEosTrainer([], P, P, cover)
    eos_rows = rr.grpo_pad_is_eos_rows(trainer, ids, completion_mask = mask) if cover else None
    loss_mask = rr.create_completion_attention_mask(full[:, -(4 + int(pads.max())):], pads, int(pads.max()), P, eos_rows = eos_rows)
    assert got == loss_mask.sum().item() == (7 if cover else 6)
    # pad != eos: the TRL mask is the loss's mask, unchanged.
    b2 = {k: v for k, v in b.items() if k != rr._ROLLOUT_RS_RETAINED_KEY}
    b2["completion_ids"] = torch.tensor([[5, 6, 1, P], [5, 6, 7, 8]])
    assert rr.grpo_rollout_rs_retained_items(_PadEosTrainer([b2], P, 1, cover), parsed).item() == mask.sum().item()


@pytest.mark.parametrize("key", ["pixel_values", "pixel_values_videos"])
def test_retained_count_keeps_trl_mask_on_vision_rows(key):
    # Image or video rows take the loss's vision path, which scores TRL's completion_mask as is: the
    # pad == eos EOS stays counted even without the text scorer's EOS-coverage marker.
    P = 0
    ids = torch.tensor([[5, 6, P], [5, 6, 7]])
    mask = torch.ones(2, 3, dtype = torch.long)
    logps = torch.zeros(2, 3, dtype = torch.float64)
    b = {"prompt_ids": torch.tensor([[3, 4], [7, 8]]), "prompt_mask": torch.ones(2, 2, dtype = torch.long),
         "completion_ids": ids, "completion_mask": mask, "old_per_token_logps": logps,
         "sampling_per_token_logps": logps, key: torch.zeros(4, 3)}
    parsed = rr.grpo_parse_rollout_rs("token_k3", "1e9")
    assert rr.grpo_rollout_rs_retained_items(_PadEosTrainer([b], P, P), parsed).item() == 6
    text = {k: v for k, v in b.items() if k not in (key, rr._ROLLOUT_RS_RETAINED_KEY)}
    assert rr.grpo_rollout_rs_retained_items(_PadEosTrainer([text], P, P), parsed).item() == 5


def _route_inputs(seed = 7):
    route = _route()
    ids, ltk = route.INPUT_IDS, route.LTK
    old_w, _, sampling_w, adv = route._side_inputs(seed = seed)
    mask = (ids[:, -ltk:] != 0).long()
    pads = (ids[:, :-ltk] == 0).sum(dim = 1)
    cols = (old_w.shape[1] - ltk - pads).unsqueeze(1) + torch.arange(ltk).unsqueeze(0)
    return route, ids, ltk, old_w, sampling_w.gather(1, cols), adv, mask


def _route_buffer(ids, ltk, old_w, sampling, mask):
    return dict(old_per_token_logps = old_w, sampling_per_token_logps = sampling, completion_mask = mask,
                prompt_mask = (ids[:, :-ltk] != 0).long(), prompt_ids = ids[:, :-ltk], completion_ids = ids[:, -ltk:])


@pytest.mark.parametrize("loss_type", ["dapo", "cispo"])
def test_retained_loss_scores_exactly_the_counted_tokens(monkeypatch, loss_type):
    # Stands in for a float32 threshold flip between count and loss: the loss must score the counted tokens.
    torch._dynamo.reset()
    route, ids, ltk, old_w, sampling, adv, mask = _route_inputs()
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS", "token_k3")
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD", "0.01")
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE", "retained")
    real_keep = rr.grpo_rollout_rs_keep
    counted = {}

    def flipped_keep(log_ratio, m, rs):
        keep = real_keep(log_ratio, m, rs).clone()
        keep[0] = ~keep[0]
        counted["keep"] = keep & m.to(torch.bool)
        return keep

    monkeypatch.setattr(rr, "grpo_rollout_rs_keep", flipped_keep)
    buffered = [_route_buffer(ids, ltk, old_w, sampling, mask)]
    out, grads, _ = route._run(False, monkeypatch, loss_type = loss_type, old = old_w, sampling = sampling, adv = adv,
                               use_vllm = True, is_correction = True, _buffered_inputs = buffered,
                               completion_mask = mask, mini_batch = ids.shape[0])
    keep = counted["keep"]
    n = int(keep.sum())
    assert buffered[0][rr._ROLLOUT_RS_RETAINED_KEY].item() == n
    loss_mask = out[6].to(torch.bool)
    assert torch.equal(keep & loss_mask, keep)
    is_ratio = out[4].detach().reshape(loss_mask.shape)
    scored = (is_ratio > 0) & loss_mask
    assert torch.equal(scored, keep), (int(scored.sum()), n)
    assert torch.isfinite(out[0]) and all(torch.isfinite(g).all() for g in grads.values())
    if loss_type == "dapo":
        coef = out[5].detach().double().reshape(loss_mask.shape)
        aligned = rr.align_logprobs_with_mask(sampling.double(), loss_mask.long())
        w = torch.exp(old_w.double() - aligned).clamp(max = 3.0)
        a = adv.double().unsqueeze(1)
        pol = -torch.min(coef * a, coef.clamp(0.8, 1.28) * a) * w
        want = torch.where(keep, pol, torch.zeros_like(pol)).sum() / n  # no steps_per_generation: no window rescale
        torch.testing.assert_close(out[0].detach().double(), want, rtol = 1e-5, atol = 1e-7)


def test_retained_count_reads_the_host_once_per_generation_batch():
    _, ids, ltk, old_w, sampling, _, mask = _route_inputs()
    bufs = [_route_buffer(ids, ltk, old_w.clone(), sampling, mask) for _ in range(4)]
    trainer = _PadEosTrainer(bufs, 0, 99)
    parsed = rr.grpo_parse_rollout_rs(*RS)
    with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CPU]) as prof:
        total = rr.grpo_rollout_rs_retained_items(trainer, parsed)
    reads = sum(e.count for e in prof.key_averages() if e.key == "aten::_local_scalar_dense")
    assert reads == 1, reads
    one = rr.grpo_rollout_rs_retained_items(_PadEosTrainer([_route_buffer(ids, ltk, old_w.clone(), sampling, mask)], 0, 99), parsed)
    assert total.item() == 4 * one.item() > 0
    for b in bufs:
        assert b["old_per_token_logps"]._unsloth_rollout_rs_keep.sum().item() == one.item()


def test_retained_completion_layout_old_logps_count_the_loss_window_without_host_read():
    # pi_old with no pad columns: the text loss crops the left-packed rows to the last ltk columns, so the
    # count is the keep on that window, not on TRL's completion mask.
    b, old = _packed_batch(4)
    b = dict(b, old_per_token_logps = old)
    ltk = old.shape[1]
    parsed = rr.grpo_parse_rollout_rs("token_k3", "1e9")
    with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CPU]) as prof:
        got = rr.grpo_rollout_rs_retained_items(_PadEosTrainer([b], 0, 1), parsed)
    assert sum(e.count for e in prof.key_averages() if e.key == "aten::_local_scalar_dense") == 0
    packed = rr.left_pack_padding(torch.cat([b["prompt_ids"], b["completion_ids"]], dim = 1), 0)
    pads = (b["prompt_mask"] == 0).sum(dim = 1)
    want = rr.create_completion_attention_mask(packed[:, -ltk:], pads, 0, 0).sum().item()
    assert got.item() == want < b["completion_mask"].sum().item()


def _layout_case(layout):
    """Buffered micro-batch and loss inputs for one old-logprob / mask layout of the route fixture."""
    route, ids, ltk, old_w, sampling, adv, mask = _route_inputs()
    pads = (ids[:, :-ltk] == 0).sum(dim = 1, keepdim = True)
    width = old_w.shape[1]
    extra, loss_kwargs = {}, {}
    old = old_w if "packed" in layout else old_w[:, -ltk:].clone()
    if "pad_eos" in layout:
        # Rows 0 and 2 end on an EOS that shares the pad id: TRL keeps it, the scorers cover it.
        mask = mask.clone()
        for r in range(mask.shape[0]):
            n = int(mask[r].sum())
            if n < ltk:
                mask[r, n] = 1
        extra = dict(eos_token_id = 0, _unsloth_grpo_logps_cover_eos = True)
    if "tool" in layout:
        raw = torch.ones_like(mask)
        raw[:, 1] = 0
        tool = raw
        if "aligned" in layout:
            cols = torch.arange(width).unsqueeze(0) - ((width - ltk) - pads)
            tool = raw.gather(1, cols.clamp(0, ltk - 1)) * ((cols >= 0) & (cols < ltk))
        loss_kwargs["tool_mask"] = tool
    buf = _route_buffer(ids, ltk, old.clone(), sampling, mask)
    if "tool_mask" in loss_kwargs:
        buf["tool_mask"] = loss_kwargs["tool_mask"]
    # On the route's device already: the loss must get the buffered pi_old object itself, keep mask attached.
    buf = {k: v.to(route.DEVICE) for k, v in buf.items()}
    loss_kwargs = {k: v.to(route.DEVICE) for k, v in loss_kwargs.items()}
    return route, ids, buf, old, sampling, adv, mask, extra, loss_kwargs


LAYOUTS = ["packed", "completion_width", "packed_tool_raw", "packed_tool_aligned", "completion_width_tool_raw",
           "packed_pad_eos", "completion_width_pad_eos"]


@pytest.mark.parametrize("threshold", ["1e9", "0.01"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_retained_count_equals_the_scored_set_fp64(monkeypatch, layout, threshold):
    # Every layout: the compiled loss scores exactly the counted tokens, and its value is the fp64 dapo
    # objective over them divided by their count.
    torch._dynamo.reset()
    route, ids, buf, old, sampling, adv, mask, extra, loss_kwargs = _layout_case(layout)
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS", "token_k3")
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD", threshold)
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE", "retained")
    buffered = [buf]
    out, grads, _ = route._run(False, monkeypatch, loss_type = "dapo", old = buf["old_per_token_logps"], sampling = sampling,
                               adv = adv, use_vllm = True, is_correction = True, _buffered_inputs = buffered,
                               completion_mask = mask, mini_batch = ids.shape[0], loss_kwargs = loss_kwargs, **extra)
    n = int(buffered[0][rr._ROLLOUT_RS_RETAINED_KEY].item())
    loss_mask = out[6].cpu().to(torch.bool)
    keep = buf["old_per_token_logps"]._unsloth_rollout_rs_keep.cpu()
    scored = (out[4].detach().cpu().reshape(loss_mask.shape) > 0) & loss_mask
    assert int(scored.sum()) == n == int(keep.sum()) > 0, (int(scored.sum()), n)
    assert torch.equal(scored, keep)
    if threshold == "1e9":
        assert n == int(loss_mask.sum())
    coef = out[5].detach().cpu().double().reshape(loss_mask.shape)
    aligned = rr.align_logprobs_with_mask(sampling.double(), loss_mask.long())
    w = torch.exp(old.double() - aligned).clamp(max = 3.0)
    a = adv.double().unsqueeze(1)
    pol = -torch.min(coef * a, coef.clamp(0.8, 1.28) * a) * w
    want = torch.where(scored, pol, torch.zeros_like(pol)).sum() / n
    torch.testing.assert_close(out[0].detach().cpu().double(), want, rtol = 1e-5, atol = 1e-7)
    assert all(torch.isfinite(g).all() for g in grads.values())


@pytest.mark.parametrize("packed", [True, False], ids = ["packed", "completion_width"])
def test_retained_count_pad_is_eos_reads_the_host_at_most_once(packed):
    # pad == eos with no kept pad-id token: the real-token mask is the id rule, so no per-buffer read for it.
    bufs = []
    for seed in range(4):
        b, completion_old = _packed_batch(seed)
        if not packed:
            b["old_per_token_logps"] = completion_old
        bufs.append(b)
    trainer = _PadEosTrainer(bufs, 0, 0, cover = True)
    trainer._unsloth_grpo_logps_prompt_from_mask = True
    with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CPU]) as prof:
        rr.grpo_rollout_rs_retained_items(trainer, rr.grpo_parse_rollout_rs(*RS))
    reads = sum(e.count for e in prof.key_averages() if e.key == "aten::_local_scalar_dense")
    assert reads == (1 if packed else 0), reads


@pytest.mark.parametrize("loss_type", ["bnpo", "grpo"])
def test_retained_entropy_bonus_averages_the_kept_tokens(monkeypatch, loss_type):
    torch._dynamo.reset()
    route, ids, ltk, old_w, sampling, adv, mask = _route_inputs()
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS", "token_k3")
    monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD", "0.01")
    seen = {}
    real = rr.UnslothGRPOEntropyBonus

    class Capture:
        @staticmethod
        def apply(entropies, weights, *args):
            seen["w"] = weights.detach().clone()
            return real.apply(entropies, weights, *args)

    monkeypatch.setattr(rr, "UnslothGRPOEntropyBonus", Capture)
    coef = 0.05
    for normalize in ("original", "retained"):
        monkeypatch.setenv("UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE", normalize)
        out, _, _ = route._run(False, monkeypatch, loss_type = loss_type, old = old_w, sampling = sampling, adv = adv,
                               use_vllm = True, is_correction = True, entropy_coef = coef,
                               _buffered_inputs = [_route_buffer(ids, ltk, old_w, sampling, mask)],
                               completion_mask = mask, mini_batch = ids.shape[0])
        w = seen.pop("w")
        kept, total = int((w != 0).sum()), int(out[6].sum())
        assert 0 < kept < total
        # Weights are -coef / normaliser / 2 accumulation steps on every kept token.
        want = kept if normalize == "retained" else total
        torch.testing.assert_close(w.sum().double(), torch.tensor(-coef * kept / want / 2, dtype = torch.float64),
                                   rtol = 1e-6, atol = 1e-9)
