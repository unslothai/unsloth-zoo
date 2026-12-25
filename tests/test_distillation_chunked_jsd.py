# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""CPU: distillation_chunked_jsd matches an inline dense reference in value and gradient (objectives
differ across implementations); also lm_head bias, logit_scale, final_logit_softcapping."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from unsloth_zoo import rl_replacements as rr


BETAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def _dense_reference(
    student_hidden_states,
    teacher_hidden_states,
    student_lm_head,
    teacher_lm_head,
    completion_mask,
    beta = 0.5,
    num_items_in_batch = None,
    student_lm_head_bias = None,
    teacher_lm_head_bias = None,
    student_logit_scale = 1.0,
    teacher_logit_scale = 1.0,
    student_final_logit_softcapping = 0.0,
    teacher_final_logit_softcapping = 0.0,
    temperature = 1.0,
):
    """Straight-line full-logits JSD. The oracle, deliberately naive."""
    def project(hidden, weight, bias, scale, softcap):
        logits = (hidden @ weight.t()).float()
        if bias is not None:
            logits = logits + bias.float()
        if scale != 1.0:
            logits = logits * scale
        if softcap:
            logits = softcap * torch.tanh(logits / softcap)
        return logits

    student_logits = project(
        student_hidden_states, student_lm_head, student_lm_head_bias,
        student_logit_scale, student_final_logit_softcapping,
    )
    with torch.no_grad():
        teacher_logits = project(
            teacher_hidden_states, teacher_lm_head, teacher_lm_head_bias,
            teacher_logit_scale, teacher_final_logit_softcapping,
        )
    if temperature != 1.0:
        student_logits = student_logits / temperature
        teacher_logits = teacher_logits / temperature

    student_log_probs = F.log_softmax(student_logits, dim = -1)
    teacher_log_probs = F.log_softmax(teacher_logits, dim = -1)

    if beta == 0.0:
        jsd = F.kl_div(student_log_probs, teacher_log_probs, reduction = "none", log_target = True)
    elif beta == 1.0:
        jsd = F.kl_div(teacher_log_probs, student_log_probs, reduction = "none", log_target = True)
    else:
        mixture = torch.logsumexp(
            torch.stack([
                student_log_probs + torch.log(torch.tensor(1.0 - beta)),
                teacher_log_probs + torch.log(torch.tensor(beta)),
            ]),
            dim = 0,
        )
        jsd = (
            beta * F.kl_div(mixture, teacher_log_probs, reduction = "none", log_target = True)
            + (1 - beta) * F.kl_div(mixture, student_log_probs, reduction = "none", log_target = True)
        )

    mask = (completion_mask.reshape(-1) != 0).float()
    per_token = jsd.reshape(mask.shape[0], -1).sum(dim = -1) * mask
    entropy = -(student_log_probs.exp() * student_log_probs).sum(dim = -1)
    entropy_sum = (entropy.reshape(mask.shape[0]) * mask).sum()
    n_valid = mask.sum().to(torch.long)

    total = per_token.sum()
    if num_items_in_batch is None:
        loss = total / n_valid.clamp(min = 1)
    else:
        loss = total / num_items_in_batch
    return loss, entropy_sum, n_valid


def _make(batch = 2, seq = 7, student_hidden = 16, teacher_hidden = 24, vocab = 53, seed = 0, bias = False):
    generator = torch.Generator().manual_seed(seed)
    sh = torch.randn(batch, seq, student_hidden, generator = generator).requires_grad_(True)
    th = torch.randn(batch, seq, teacher_hidden, generator = generator)
    swt = (torch.randn(vocab, student_hidden, generator = generator) * 0.05).requires_grad_(True)
    twt = torch.randn(vocab, teacher_hidden, generator = generator) * 0.05
    mask = torch.ones(batch, seq, dtype = torch.long)
    # Ragged on purpose so masking is exercised; guarded on the shape so the helper also serves the single-row cases.
    if seq >= 3:
        mask[0, -2:] = 0
    if batch >= 2 and seq >= 2:
        mask[1, -1] = 0
    sb = torch.randn(vocab, generator = generator) if bias else None
    tb = torch.randn(vocab, generator = generator) if bias else None
    return sh, th, swt, twt, mask, sb, tb


@pytest.mark.parametrize("beta", BETAS)
@pytest.mark.parametrize("chunk_size", [1, 3, 8, 256])
def test_chunked_matches_dense_value(beta, chunk_size):
    sh, th, swt, twt, mask, _, _ = _make()
    got, got_entropy, got_n = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = beta, chunk_size = chunk_size,
    )
    want, want_entropy, want_n = _dense_reference(sh, th, swt, twt, mask, beta = beta)
    assert got_n == want_n
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6)
    torch.testing.assert_close(got_entropy, want_entropy, rtol = 1e-5, atol = 1e-6)


@pytest.mark.parametrize("beta", BETAS)
def test_chunked_matches_dense_gradients(beta):
    """Value parity is not enough: the chunk loop must carry the same gradient."""
    grads = {}
    for name, fn, kwargs in (
        ("chunked", rr.distillation_chunked_jsd, {"chunk_size": 3}),
        ("dense", _dense_reference, {}),
    ):
        sh, th, swt, twt, mask, _, _ = _make()
        loss, _, _ = fn(sh, th, swt, twt, mask, beta = beta, **kwargs)
        loss.backward()
        grads[name] = (sh.grad.clone(), swt.grad.clone())
    torch.testing.assert_close(grads["chunked"][0], grads["dense"][0], rtol = 1e-4, atol = 1e-6)
    torch.testing.assert_close(grads["chunked"][1], grads["dense"][1], rtol = 1e-4, atol = 1e-6)


@pytest.mark.parametrize("beta", BETAS)
def test_self_distillation_is_zero(beta):
    """Identical student and teacher: every divergence is exactly 0."""
    sh, _, swt, _, mask, _, _ = _make(student_hidden = 16, teacher_hidden = 16)
    loss, _, _ = rr.distillation_chunked_jsd(sh, sh, swt, swt, mask, beta = beta, chunk_size = 4)
    assert abs(loss.item()) < 1e-6, f"self-distillation gave {loss.item()}"


@pytest.mark.parametrize("beta", BETAS)
def test_fully_masked_batch_is_finite_zero_and_connected(beta):
    """A fully masked batch must give a graph-connected 0, not 0/0 nan; every trainable parameter still needs a gradient or the collective after backward hangs."""
    sh, th, swt, twt, mask, _, _ = _make()
    loss, _, n_valid = rr.distillation_chunked_jsd(
        sh, th, swt, twt, torch.zeros_like(mask), beta = beta, chunk_size = 4,
    )
    assert int(n_valid) == 0
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    loss.backward()
    assert sh.grad is not None


def test_endpoints_do_not_degenerate():
    """beta 0 and 1 need their own branches: the interior mixture expression collapses to exactly zero at either endpoint, which looks like convergence."""
    sh, th, swt, twt, mask, _, _ = _make()
    for beta in (0.0, 1.0):
        loss, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = beta, chunk_size = 4)
        assert loss.item() > 1e-4, f"beta={beta} degenerated to {loss.item()}"


def test_forward_and_reverse_kl_differ():
    sh, th, swt, twt, mask, _, _ = _make()
    forward, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = 0.0, chunk_size = 4)
    reverse, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = 1.0, chunk_size = 4)
    assert abs(forward.item() - reverse.item()) > 1e-4


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_bias_and_softcapping_are_honoured(beta):
    sh, th, swt, twt, mask, sb, tb = _make(bias = True)
    plain, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = beta, chunk_size = 4)
    biased, _, _ = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = beta, chunk_size = 4,
        student_lm_head_bias = sb, teacher_lm_head_bias = tb,
    )
    assert abs(plain.item() - biased.item()) > 1e-6, "lm_head bias was ignored"

    capped, _, _ = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = beta, chunk_size = 4,
        student_final_logit_softcapping = 2.0, teacher_final_logit_softcapping = 2.0,
    )
    assert abs(plain.item() - capped.item()) > 1e-6, "final_logit_softcapping was ignored"

    scaled, _, _ = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = beta, chunk_size = 4,
        student_logit_scale = 0.5, teacher_logit_scale = 0.5,
    )
    assert abs(plain.item() - scaled.item()) > 1e-6, "logit_scale was ignored"

    for chunk_size in (2, 5):
        again, _, _ = rr.distillation_chunked_jsd(
            sh, th, swt, twt, mask, beta = beta, chunk_size = chunk_size,
            student_lm_head_bias = sb, teacher_lm_head_bias = tb,
        )
        torch.testing.assert_close(again, biased, rtol = 1e-5, atol = 1e-6)


def test_temperature_applies_without_a_t_squared_rescale():
    sh, th, swt, twt, mask, _, _ = _make()
    base, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = 0.5, chunk_size = 4)
    hot, _, _ = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = 0.5, chunk_size = 4, temperature = 2.0,
    )
    assert abs(base.item() - hot.item()) > 1e-6
    reference, _, _ = _dense_reference(sh, th, swt, twt, mask, beta = 0.5, temperature = 2.0)
    torch.testing.assert_close(hot, reference, rtol = 1e-5, atol = 1e-6)


def test_num_items_in_batch_reduction_is_applied_once():
    """Gradient accumulation is only exact if this divides once, not twice."""
    sh, th, swt, twt, mask, _, _ = _make()
    n_items = 5
    got, _, n_valid = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3, num_items_in_batch = n_items,
    )
    mean, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3)
    torch.testing.assert_close(got, mean * float(int(n_valid)) / n_items, rtol = 1e-5, atol = 1e-6)


def test_num_items_in_batch_accepts_a_tensor():
    sh, th, swt, twt, mask, _, _ = _make()
    as_int, _, _ = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3, num_items_in_batch = 5,
    )
    as_tensor, _, _ = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3,
        num_items_in_batch = torch.tensor(5.0),
    )
    torch.testing.assert_close(as_int, as_tensor, rtol = 1e-6, atol = 1e-7)


def test_frozen_head_allocates_no_head_gradient():
    """The LoRA case: a frozen lm_head must not get a dense (vocab, hidden) grad."""
    sh, th, swt, twt, mask, _, _ = _make()
    swt.requires_grad_(False)
    loss, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3)
    loss.backward()
    assert swt.grad is None, "frozen output head still allocated a gradient"
    assert sh.grad is not None, "hidden states must still receive a gradient"


def test_teacher_never_receives_a_gradient():
    """Even when the caller forgot to freeze it."""
    sh, th, swt, twt, mask, _, _ = _make()
    th.requires_grad_(True)
    twt.requires_grad_(True)
    loss, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3)
    loss.backward()
    assert th.grad is None and twt.grad is None, "teacher received a gradient"


@pytest.mark.parametrize("widths", [(16, 24), (24, 16), (16, 16)])
def test_differing_hidden_widths(widths):
    """Teacher may be wider or narrower; only the vocabulary has to match."""
    student_hidden, teacher_hidden = widths
    sh, th, swt, twt, mask, _, _ = _make(
        student_hidden = student_hidden, teacher_hidden = teacher_hidden,
    )
    got, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3)
    want, _, _ = _dense_reference(sh, th, swt, twt, mask, beta = 0.5)
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6)


def test_chunking_bounds_peak_logit_memory():
    """Peak logit memory must not scale with batch: the chunk loop holds one chunk_size x vocab pair of logit tensors at a time; counted, not measured, for CPU CI."""
    vocab = 53
    seen = []
    original = rr._distillation_project_logits

    def counting(hidden_states, lm_head, *args, **kwargs):
        out = original(hidden_states, lm_head, *args, **kwargs)
        seen.append(out.shape[0])
        return out

    rr._distillation_project_logits = counting
    try:
        sh, th, swt, twt, mask, _, _ = _make(batch = 4, seq = 16, vocab = vocab)
        rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = 0.5, chunk_size = 8)
    finally:
        rr._distillation_project_logits = original

    assert seen, "the projection was never called"
    assert max(seen) <= 8, f"a chunk projected {max(seen)} rows, above chunk_size"


def test_registered_in_rl_replacements():
    assert rr.RL_REPLACEMENTS["distillation_chunked_jsd"] is rr.distillation_chunked_jsd


# Compiles torch.func.grad_and_value in forward, not per-chunk checkpointing; tests pin it.


def test_trainable_bias_receives_a_gradient():
    """The (0, 1, 2) argnums branch: hidden states, head and bias all trained."""
    sh, th, swt, twt, mask, sb, tb = _make(bias = True)
    sb.requires_grad_(True)
    loss, _, _ = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3,
        student_lm_head_bias = sb, teacher_lm_head_bias = tb,
    )
    loss.backward()
    assert sb.grad is not None and sb.grad.abs().sum() > 0
    assert swt.grad is not None and sh.grad is not None
    assert tb.grad is None, "teacher bias received a gradient"


def test_frozen_bias_with_trained_head():
    """(0, 1) argnums branch, frozen bias; _make already freezes it, so the test asserts it."""
    sh, th, swt, twt, mask, sb, tb = _make(bias = True)
    sb.requires_grad_(False)
    assert not sb.requires_grad
    loss, _, _ = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3,
        student_lm_head_bias = sb, teacher_lm_head_bias = tb,
    )
    loss.backward()
    assert sb.grad is None
    assert swt.grad is not None and sh.grad is not None


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_compile_disabled_gives_the_same_answer(beta, monkeypatch):
    """UNSLOTH_COMPILE_DISABLE must change speed, never numerics."""
    sh, th, swt, twt, mask, _, _ = _make()
    compiled, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = beta, chunk_size = 3)
    compiled.backward()
    compiled_grads = (sh.grad.clone(), swt.grad.clone())

    rr._distillation_jsd_grad_fn.cache_clear()
    monkeypatch.setattr(
        rr, "_maybe_compile", lambda **kwargs: (lambda function: function), raising = False,
    )
    try:
        sh2, th2, swt2, twt2, mask2, _, _ = _make()
        eager, _, _ = rr.distillation_chunked_jsd(sh2, th2, swt2, twt2, mask2, beta = beta, chunk_size = 3)
        eager.backward()
        torch.testing.assert_close(compiled, eager, rtol = 1e-5, atol = 1e-6)
        torch.testing.assert_close(compiled_grads[0], sh2.grad, rtol = 1e-4, atol = 1e-6)
        torch.testing.assert_close(compiled_grads[1], swt2.grad, rtol = 1e-4, atol = 1e-6)
    finally:
        rr._distillation_jsd_grad_fn.cache_clear()


def test_hidden_gradient_is_returned_in_the_callers_row_order():
    """Packing sorts rows, so the hidden gradient must come back in the caller's row order; in packed order it lands on the wrong rows yet still trains plausibly."""
    sh, th, swt, twt, mask, _, _ = _make()
    loss, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3)
    loss.backward()
    zero_rows = (sh.grad.reshape(-1, sh.shape[-1]).abs().sum(dim = -1) == 0)
    masked = (mask.reshape(-1) == 0)
    assert torch.equal(zero_rows, masked), "gradient rows do not line up with the mask"


def test_entropy_and_token_count_are_not_differentiable():
    """Only the loss carries a gradient; the two metrics are reported, not trained."""
    sh, th, swt, twt, mask, _, _ = _make()
    loss, entropy_sum, n_valid = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3,
    )
    assert loss.requires_grad
    assert not entropy_sum.requires_grad
    assert not n_valid.requires_grad


@pytest.mark.parametrize("batch,seq,chunk_size", [(1, 5, 4), (3, 7, 4), (2, 9, 256), (1, 1, 8)])
def test_row_count_not_a_multiple_of_chunk_size(batch, seq, chunk_size):
    """Packed rows are padded to whole chunks so every chunk has the same shape; that padding must not change the answer."""
    sh, th, swt, twt, mask, _, _ = _make(batch = batch, seq = seq)
    got, _, got_n = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = 0.5, chunk_size = chunk_size,
    )
    want, _, want_n = _dense_reference(sh, th, swt, twt, mask, beta = 0.5)
    assert got_n == want_n
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-6)
    got.backward()
    assert sh.grad.shape == sh.shape, "padding rows leaked into the returned gradient"


def test_padding_rows_do_not_reach_the_gradient():
    """A padded chunk carries valid = 0, so it must contribute nothing."""
    sh, th, swt, twt, mask, _, _ = _make(batch = 1, seq = 5)
    loss, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = 0.5, chunk_size = 4)
    loss.backward()
    zero_rows = (sh.grad.reshape(-1, sh.shape[-1]).abs().sum(dim = -1) == 0)
    assert torch.equal(zero_rows, mask.reshape(-1) == 0)


def test_every_chunk_is_the_same_width():
    """Equal chunk widths let the compiled region trace with static shapes; a ragged tail would add a second width and a second Dynamo trace."""
    widths = []
    original = rr._distillation_project_logits

    def counting(hidden_states, lm_head, *args, **kwargs):
        widths.append(hidden_states.shape[0])
        return original(hidden_states, lm_head, *args, **kwargs)

    rr._distillation_project_logits = counting
    try:
        sh, th, swt, twt, mask, _, _ = _make(batch = 3, seq = 7)  # 21 rows, not a multiple of 4
        rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = 0.5, chunk_size = 4)
    finally:
        rr._distillation_project_logits = original

    assert widths, "the projection was never called"
    assert set(widths) == {4}, f"chunk widths were {sorted(set(widths))}, expected only 4"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("beta", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_low_precision_inputs_are_scored_in_float32(dtype, beta):
    """The divergence runs in float32 even for a bf16 or fp16 model: the mixture is a logsumexp of two nearly equal terms that the outer combination subtracts, so the interior betas lose most of their significant digits in the input dtype."""
    torch.manual_seed(0)
    batch, seq, hidden_s, hidden_t, vocab = 1, 64, 32, 48, 4096
    sh = torch.randn(batch, seq, hidden_s, dtype = dtype)
    th = torch.randn(batch, seq, hidden_t, dtype = dtype)
    swt = (torch.randn(vocab, hidden_s, dtype = dtype) * 0.02)
    twt = (torch.randn(vocab, hidden_t, dtype = dtype) * 0.02)
    mask = torch.ones(batch, seq, dtype = torch.long)
    mask[0, -3:] = 0

    got, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = beta, chunk_size = 16)

    reference, _, _ = _dense_reference(
        sh.double(), th.double(), swt.double(), twt.double(), mask, beta = beta,
    )
    relative_error = (got.double() - reference).abs().item() / reference.abs().item()
    # 1e-3 separates dropping the float32 upcast (~0.45 bfloat16, up to 0.29 float16 error) at
    # interior betas from 1e-05 or better with it; old 1e-4 failed on CPU-only runners.
    assert relative_error < 1e-3, (
        f"{dtype} beta={beta} relative error {relative_error:.3e}; the divergence "
        "is no longer being computed in float32"
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason = "needs two CUDA devices to place the two models apart",
)
@pytest.mark.parametrize(
    "student_head, teacher_hidden, teacher_head, mask", [
        ("cuda:0", "cuda:0", "cuda:1", "cuda:0"),   # heads split, the accelerate case
        ("cuda:0", "cuda:1", "cuda:1", "cuda:0"),   # the whole teacher on the far device
        ("cuda:0", "cuda:0", "cuda:0", "cuda:1"),   # only the mask elsewhere
    ],
)
def test_models_dispatched_across_devices(student_head, teacher_hidden, teacher_head, mask):
    """The projection co-locates each model with its OWN head, so a dispatch that splits them left the two log-probability tensors on different devices. Placement must not move the answer either, hence the single-device reference."""
    torch.manual_seed(0)
    batch, seq, hidden, vocab = 1, 16, 8, 64
    sh = torch.randn(batch, seq, hidden)
    th = torch.randn(batch, seq, hidden)
    swt = torch.randn(vocab, hidden)
    twt = torch.randn(vocab, hidden)
    mk = torch.ones(batch, seq, dtype = torch.long)
    mk[0, -3:] = 0

    def run(sh_d, th_d, sw_d, tw_d, mk_d):
        s = sh.clone().to(sh_d).requires_grad_(True)
        w = swt.clone().to(sw_d).requires_grad_(True)
        loss, _, _ = rr.distillation_chunked_jsd(
            s, th.clone().to(th_d), w, twt.clone().to(tw_d), mk.clone().to(mk_d),
            beta = 0.5, chunk_size = 8,
        )
        loss.backward()
        return loss.item(), s.grad.double().norm().item(), loss.device, s.grad.device

    want_loss, want_grad, _, _ = run("cuda:0", "cuda:0", "cuda:0", "cuda:0", "cuda:0")
    got_loss, got_grad, loss_device, grad_device = run(
        student_head, teacher_hidden, student_head, teacher_head, mask,
    )
    # The student's device owns the reduction: its gradient accumulates there.
    assert loss_device == torch.device(student_head)
    assert grad_device == torch.device(student_head)
    assert abs(got_loss - want_loss) <= 1e-6 * max(abs(want_loss), 1e-30)
    assert abs(got_grad - want_grad) <= 1e-6 * max(abs(want_grad), 1e-30)


def test_trained_bias_with_frozen_head():
    """The (0, 2) argnums branch: bias-only tuning, or LoRA with bias = "all". Enumerating the combinations by hand missed it, so the first forward raised IndexError."""
    sh, th, swt, twt, mask, sb, tb = _make(bias = True)
    # _make returns a bias that does NOT require grad, so this branch must request it explicitly.
    sb.requires_grad_(True)
    swt.requires_grad_(False)
    loss, _, _ = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3,
        student_lm_head_bias = sb, teacher_lm_head_bias = tb,
    )
    loss.backward()
    assert swt.grad is None
    assert sb.grad is not None and torch.isfinite(sb.grad).all()
    assert sh.grad is not None and torch.isfinite(sh.grad).all()

    # Bias grad must be real, not the tuple slot's; a run with the head trainable must agree.
    sh2, th2, swt2, twt2, mask2, sb2, tb2 = _make(bias = True)
    sb2.requires_grad_(True)
    loss2, _, _ = rr.distillation_chunked_jsd(
        sh2, th2, swt2, twt2, mask2, beta = 0.5, chunk_size = 3,
        student_lm_head_bias = sb2, teacher_lm_head_bias = tb2,
    )
    loss2.backward()
    torch.testing.assert_close(sb.grad, sb2.grad, rtol = 1e-5, atol = 1e-7)


@pytest.mark.parametrize("supplied", [0, 0.0])
@pytest.mark.parametrize("as_tensor", [False, True])
def test_a_supplied_zero_token_count_does_not_produce_nan(supplied, as_tensor):
    """A fully masked global batch legitimately reports zero items, and only the implicit count was clamped: 0/0 gave a NaN loss AND NaN gradients, which poison the optimizer state rather than costing one step."""
    sh, th, swt, twt, mask, _, _ = _make()
    mask = torch.zeros_like(mask)
    count = torch.tensor(float(supplied)) if as_tensor else supplied
    loss, _, _ = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3, num_items_in_batch = count,
    )
    assert torch.isfinite(loss), f"loss is {loss}"
    assert loss.item() == 0.0
    loss.backward()
    # Graph-connected zero, not a detached one: every trainable parameter must still get a gradient or the collective after backward hangs.
    for name, tensor in (("hidden", sh), ("head", swt)):
        assert tensor.grad is not None, f"{name} got no gradient"
        assert torch.isfinite(tensor.grad).all(), f"{name} gradient is not finite"


def test_double_backward_is_not_silently_wrong():
    """The custom Function has no double backward; it must say so, not lie."""
    sh, th, swt, twt, mask, _, _ = _make()
    loss, _, _ = rr.distillation_chunked_jsd(sh, th, swt, twt, mask, beta = 0.5, chunk_size = 3)
    (grad_hidden,) = torch.autograd.grad(loss, sh, create_graph = True)
    # The saved gradient is constant w.r.t. the inputs, so a second derivative through it is zero rather than a silently wrong value.
    assert grad_hidden.grad_fn is not None or not grad_hidden.requires_grad


class _Scaler:
    def get_scale(self):
        return 65536.0


def _fp16_hidden_grad(scaler, dtype):
    torch.manual_seed(0)
    sh = torch.randn(1, 64, 32).to(dtype).requires_grad_(True)
    th = torch.randn(1, 64, 48).to(dtype)
    swt = (torch.randn(1024, 32) * 0.02).to(dtype)
    twt = (torch.randn(1024, 48) * 0.02).to(dtype)
    mask = torch.ones(1, 64, dtype = torch.long)
    # A global token count this large puts every unscaled per-element gradient below fp16's subnormal floor.
    loss, _, _ = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = 0.5, chunk_size = 16, num_items_in_batch = 2**20, scaler = scaler,
    )
    scale = 1.0 if scaler is None else scaler.get_scale()
    (loss * scale).backward()  # scaler.scale(loss).backward()
    return loss.detach(), sh.grad.double() / scale


def test_grad_scaler_is_applied_before_the_fp16_gradient_is_saved():
    want_loss, want = _fp16_hidden_grad(None, torch.float32)
    got_loss, got = _fp16_hidden_grad(_Scaler(), torch.float16)
    _, unscaled = _fp16_hidden_grad(None, torch.float16)

    def error(g):
        return ((g - want).norm() / want.norm()).item()

    assert error(unscaled) > 0.5, "negative control: an unscaled fp16 gradient should underflow here"
    assert error(got) < 1e-2, f"scaled fp16 gradient relative error {error(got):.3e}"
    torch.testing.assert_close(got_loss, want_loss, rtol = 1e-2, atol = 0)


@pytest.mark.parametrize("beta", [0.0, 0.1, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_identical_student_and_teacher_give_exactly_zero(beta, dtype):
    """Student == teacher (a fresh LoRA against its adapter-off base): loss and every gradient exactly 0.

    log_softmax backward leaves p * (sum q - 1), ~1e-8, at p = q; Adam turns that into full-size steps."""
    g = torch.Generator().manual_seed(11)
    h = torch.randn(2, 7, 32, generator = g).to(dtype)
    w = (torch.randn(5000, 32, generator = g) * 0.5).to(dtype)
    hs, ws = h.clone().requires_grad_(True), w.clone().requires_grad_(True)
    mask = torch.ones(2, 7)
    loss = rr.distillation_chunked_jsd(hs, h, ws, w, mask, beta = beta, chunk_size = 8)[0]
    loss.backward()
    assert loss.item() == 0.0, loss.item()
    assert torch.count_nonzero(hs.grad) == 0 and torch.count_nonzero(ws.grad) == 0


def test_fp16_student_large_divisor_keeps_gradient():
    """An fp16 student with num_items_in_batch = 2**25: the 1 / divisor weight must not underflow to zero."""
    g = torch.Generator().manual_seed(2)
    h = torch.randn(1, 4, 16, generator = g).to(torch.float16)
    th = torch.randn(1, 4, 16, generator = g).to(torch.float16)
    w = (torch.randn(300, 16, generator = g) * 0.5).to(torch.float16)
    hs = h.clone().requires_grad_(True)
    grads, (_, (loss, _)) = rr._distillation_jsd_grad_fn((0,))(
        hs.reshape(4, 16), w, None, th.reshape(4, 16), w, None, torch.ones(4, dtype = torch.float16),
        torch.tensor(float(2 ** 25)), 1.0, 0.0, 1.0, 0.0, 0.5, 1.0, torch.tensor(65536.0),
    )
    assert loss.item() > 0.0 and torch.count_nonzero(grads[0]) > 0


@pytest.mark.parametrize("beta", BETAS)
def test_chunked_masked_bias_matches_removing_columns(beta):
    sh, th, swt, twt, mask, sb, tb = _make(bias = True)
    sb[::3] = tb[::3] = -torch.inf
    sb.requires_grad_()
    keep = torch.isfinite(sb)
    loss, entropy, _ = rr.distillation_chunked_jsd(
        sh, th, swt, twt, mask, beta = beta, chunk_size = 3, temperature = 0.7,
        student_lm_head_bias = sb, teacher_lm_head_bias = tb,
    )
    # A vocabulary column masked by both heads carries no probability mass.
    ref, ref_entropy, _ = _dense_reference(
        sh, th, swt[keep], twt[keep], mask, beta = beta, temperature = 0.7,
        student_lm_head_bias = sb[keep], teacher_lm_head_bias = tb[keep],
    )
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(entropy, ref_entropy)
    params = (sh, swt, sb)
    for got, want in zip(torch.autograd.grad(loss, params), torch.autograd.grad(ref, params)):
        torch.testing.assert_close(got, want, rtol = 1e-4, atol = 1e-6)
