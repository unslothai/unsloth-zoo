# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", reason="needs real MLX")
nn = pytest.importorskip("mlx.nn", reason="needs real MLX")
optim = pytest.importorskip("mlx.optimizers", reason="needs real MLX")

# Torch shim installs process-wide during collection, so imports can succeed; numerics need real MLX.
from mlx_simulation import mlx_is_simulated  # noqa: E402

if mlx_is_simulated():
    pytest.skip("needs real MLX, the torch shim is installed", allow_module_level = True)

from unsloth_zoo.mlx.distill import (
    DEFAULT_CHUNK_SIZE,
    generalized_jsd_loss,
)


VOCAB, BATCH, SEQ, HIDDEN = 512, 4, 24, 64
STEPS = 8


def _fixture():
    mx.random.seed(0)
    teacher_logits = mx.random.normal((BATCH, SEQ, VOCAB)) * 2.0
    labels = mx.concatenate(
        [mx.full((BATCH, SEQ // 2), -100), mx.zeros((BATCH, SEQ - SEQ // 2))], axis=1,
    ).astype(mx.int32)
    ids = mx.random.randint(0, VOCAB, (BATCH, SEQ))
    return teacher_logits, labels, ids


class _Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Embedding(VOCAB, HIDDEN)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)

    def __call__(self, ids):
        return self.lm_head(self.model(ids))


def _scored_sizes(monkeypatch):
    from unsloth_zoo.mlx import distill
    sizes, row_scores = [], distill.row_scores
    monkeypatch.setattr(distill, "row_scores", lambda rows, *rest: sizes.append(rows.shape) or row_scores(rows, *rest))
    return sizes


def _new_student():
    mx.random.seed(0)
    student = _Student()
    mx.eval(student.parameters())
    return student


def _masked_divergence(student_logits, teacher_logits, labels, direction):
    student_lp = nn.log_softmax(student_logits, axis=-1)
    teacher_lp = nn.log_softmax(teacher_logits, axis=-1)
    if direction == "forward":       # KL(teacher || student)
        per = mx.exp(teacher_lp) * (teacher_lp - student_lp)
    else:                            # KL(student || teacher)
        per = mx.exp(student_lp) * (student_lp - teacher_lp)
    per = per.sum(axis=-1)
    mask = (labels != -100)
    return float((per * mask).sum() / mx.maximum(mask.sum(), 1))


def _train(student, teacher_logits, ids, labels, beta, steps=STEPS, chunk_size=DEFAULT_CHUNK_SIZE):
    grad_fn = nn.value_and_grad(
        student,
        lambda m, i, t, l: generalized_jsd_loss(m(i), t, l, beta=beta, chunk_size=chunk_size),
    )
    opt = optim.Adam(learning_rate=5e-3)
    losses = []
    for _ in range(steps):
        loss, grads = grad_fn(student, ids, teacher_logits, labels)
        opt.update(student, grads)
        mx.eval(student.parameters(), opt.state)
        losses.append(float(loss))
    return losses


@pytest.mark.parametrize("beta,direction", [(0.0, "forward"), (0.5, "forward"), (1.0, "reverse")])
def test_student_moves_toward_teacher(beta, direction):
    """Check divergence too: reverse KL can lower loss while forward KL rises."""
    teacher_logits, labels, ids = _fixture()
    student = _new_student()
    before = _masked_divergence(student(ids), teacher_logits, labels, direction)

    losses = _train(student, teacher_logits, ids, labels, beta)

    after = _masked_divergence(student(ids), teacher_logits, labels, direction)
    assert all(losses[i] > losses[i + 1] for i in range(len(losses) - 1)), (
        f"beta={beta} loss not strictly decreasing: {losses}"
    )
    assert after < before, (
        f"beta={beta}: loss fell but {direction} KL to teacher rose "
        f"({before:.5f} -> {after:.5f})"
    )


def test_chunked_matches_unchunked_numerically():
    teacher_logits, labels, ids = _fixture()
    student = _new_student()
    logits = student(ids)

    naive = generalized_jsd_loss(logits, teacher_logits, labels, beta=0.5, chunk_size=0)
    for chunk in (1, 4, 8, SEQ - 1, SEQ, SEQ + 5):
        chunked = generalized_jsd_loss(logits, teacher_logits, labels, beta=0.5, chunk_size=chunk)
        assert abs(float(naive) - float(chunked)) < 1e-5, (
            f"chunk_size={chunk} disagreed with the unchunked loss: "
            f"{float(chunked):.8f} vs {float(naive):.8f}"
        )


def test_chunked_and_unchunked_train_identically():
    teacher_logits, labels, ids = _fixture()
    naive = _train(_new_student(), teacher_logits, ids, labels, 0.5, chunk_size=0)
    chunked = _train(_new_student(), teacher_logits, ids, labels, 0.5, chunk_size=8)
    worst = max(abs(a - b) for a, b in zip(naive, chunked))
    assert worst < 1e-5, f"chunked training diverged from naive by {worst:.3e}"


def test_labels_mask_is_honoured():
    teacher_logits, labels, ids = _fixture()
    student = _new_student()
    logits = student(ids)

    all_masked = mx.full((BATCH, SEQ), -100).astype(mx.int32)
    masked_loss = generalized_jsd_loss(logits, teacher_logits, all_masked, beta=0.5)
    assert float(masked_loss) == 0.0
    assert bool(mx.isfinite(masked_loss).item()), "denominator guard missing: 0/0"

    unmasked = generalized_jsd_loss(logits, teacher_logits, None, beta=0.5)
    half = generalized_jsd_loss(logits, teacher_logits, labels, beta=0.5)
    assert abs(float(half) - float(unmasked)) > 1e-6, (
        "masking half the positions changed nothing; the mask is being ignored"
    )


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_half_precision_logits_are_reduced_in_float32(beta):
    teacher_logits, labels, _ = _fixture()
    student_logits = teacher_logits + 0.05 * mx.random.normal(teacher_logits.shape, key=mx.random.key(1))
    s16, t16 = student_logits.astype(mx.bfloat16), teacher_logits.astype(mx.bfloat16)
    reference = generalized_jsd_loss(s16.astype(mx.float32), t16.astype(mx.float32), labels, beta=beta)
    got = generalized_jsd_loss(s16, t16, labels, beta=beta)
    assert got.dtype == mx.float32
    assert abs(float(got) - float(reference)) <= 1e-3 * abs(float(reference))


def test_identical_distributions_give_zero_loss():
    teacher_logits, labels, _ = _fixture()
    for beta in (0.0, 0.5, 1.0):
        loss = generalized_jsd_loss(teacher_logits, teacher_logits, labels, beta=beta)
        assert abs(float(loss)) < 1e-5, f"beta={beta}: self-distillation loss {float(loss)}"


def test_candidate_k_covering_vocabulary_gives_exact_full_loss_and_gradient():
    teacher, labels, ids = _fixture()
    student = _new_student()(ids)

    def run(k):
        return mx.value_and_grad(lambda s: generalized_jsd_loss(s, teacher, labels, candidate_k=k))(student)

    loss, grad = run(None)
    for k in (VOCAB, VOCAB + 1):
        value, gradient = run(k)
        assert value.item() == loss.item() and mx.array_equal(gradient, grad).item()
    with pytest.raises(ValueError, match="logit widths differ"):
        generalized_jsd_loss(student[..., :-1], teacher, labels, candidate_k=3)


def test_temperature_is_wired():
    teacher_logits, labels, ids = _fixture()
    logits = _new_student()(ids)
    at_one = float(generalized_jsd_loss(logits, teacher_logits, labels, beta=0.5, temperature=1.0))
    at_two = float(generalized_jsd_loss(logits, teacher_logits, labels, beta=0.5, temperature=2.0))
    assert at_one != at_two
    assert at_two < at_one, "softening both distributions should reduce the divergence"


def test_beta_endpoints_are_asymmetric():
    teacher_logits, labels, ids = _fixture()
    logits = _new_student()(ids)
    forward = float(generalized_jsd_loss(logits, teacher_logits, labels, beta=0.0))
    reverse = float(generalized_jsd_loss(logits, teacher_logits, labels, beta=1.0))
    assert abs(forward - reverse) > 1e-4


def test_loss_survives_mx_compile():
    teacher_logits, labels, ids = _fixture()

    def run(compiled):
        student = _new_student()
        opt = optim.Adam(learning_rate=5e-3)
        grad_fn = nn.value_and_grad(
            student, lambda m, i, t, l: generalized_jsd_loss(m(i), t, l, beta=0.5),
        )
        state = [student.state, opt.state, mx.random.state]

        def step(i, t, l):
            loss, grads = grad_fn(student, i, t, l)
            opt.update(student, grads)
            return loss

        if compiled:
            step = mx.compile(step, inputs=state, outputs=state)
        out = []
        for _ in range(STEPS):
            loss = step(ids, teacher_logits, labels)
            mx.eval(state)
            out.append(float(loss))
        return out

    plain, compiled = run(False), run(True)
    worst = max(abs(a - b) for a, b in zip(plain, compiled))
    # Not bit-exact, because Metal fuses the compiled graph differently.
    assert worst <= 1e-6 * max(abs(v) for v in plain), f"mx.compile changed the trajectory by {worst:.3e}"


@pytest.mark.parametrize("with_labels", [False, True])
def test_trains_the_same_positions_as_cross_entropy(with_labels):
    from types import SimpleNamespace
    from unsloth_zoo.mlx.distill import build_gkd_loss_fn
    from unsloth_zoo.mlx.utils import make_baseline_loss_fn

    _, _, ids = _fixture()
    lengths = mx.array([[0, SEQ], [2, SEQ - 5], [4, SEQ // 2], [0, SEQ - 1]])
    labels = mx.concatenate([mx.full((BATCH, 3), -100), ids[:, 3:]], axis=1) if with_labels else None
    student, teacher = _new_student(), _new_student()
    args = SimpleNamespace(gkd_chunk_size=5, max_seq_length=SEQ)
    gkd = build_gkd_loss_fn(teacher, args, VOCAB, BATCH, 0, 1 << 40)
    _, gkd_ntoks = gkd(student, ids, lengths, labels)
    _, ce_ntoks = make_baseline_loss_fn()(student, ids, lengths, labels)
    assert int(gkd_ntoks) == int(ce_ntoks)


@pytest.mark.parametrize("beta", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("temperature", [1.0, 2.0])
@pytest.mark.parametrize("chunk", [0, 5])
def test_analytic_gradient_matches_autodiff(beta, temperature, chunk):
    """The loss carries a hand-written VJP; check it against autodiff of the math."""
    from unsloth_zoo.mlx.distill import _jsd_per_position

    teacher_logits, labels, _ = _fixture()
    student_logits = mx.random.normal(teacher_logits.shape, key=mx.random.key(3)) * 2.0
    mask = (labels != -100).astype(mx.float32)

    def reference(s):
        per = _jsd_per_position(s, teacher_logits, beta, temperature)
        return (per * mask).sum() / mx.maximum(mask.sum(), 1)

    def ours(s):
        return generalized_jsd_loss(s, teacher_logits, labels, beta=beta,
                                    temperature=temperature, chunk_size=chunk)

    ref_value, ref_grad = mx.value_and_grad(reference)(student_logits)
    value, grad = mx.value_and_grad(ours)(student_logits)
    assert abs(float(value) - float(ref_value)) <= 1e-5 * max(1.0, abs(float(ref_value)))
    assert float(mx.abs(grad - ref_grad).max()) <= 1e-6


def _teacher_server(answers, temperature, top_k):
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def _send(self, payload):
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"data": [{"id": "teacher"}]})

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert (request["max_tokens"], request["temperature"], request["prompt_logprobs"]) == (1, temperature, top_k)
            choices = [{"prompt_logprobs": [None] + [
                {str(t): {"logprob": row[t], "rank": i + 1} for i, t in enumerate(sorted(range(len(row)), key=lambda t: -row[t])[:top_k] + [seq[p]])}
                for p, row in enumerate(answers[tuple(seq)], start=1)]} for seq in request["prompt"]]
            self._send({"choices": choices})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.parametrize("beta, top_k, tail", [(0.0, VOCAB, False), (0.0, VOCAB, True), (0.0, 7, True), (0.5, 1, True), (1.0, 1, True)])
def test_server_distillation_matches_trls_sparse_divergence(monkeypatch, beta, top_k, tail):
    from types import SimpleNamespace
    from unsloth_zoo.mlx import distill
    from unsloth_zoo.mlx.trainer import MLXServerDistillationTrainer
    student, teacher = _new_student(), _new_student()
    teacher.update(nn.utils.tree_map(lambda p: p * 1.5, teacher.parameters()))
    ids = np.array(_fixture()[2])
    for p in range(1, SEQ, 2):  # every other token is the teacher's top-1, where TRL counts it once
        ids[:, p] = np.array(mx.argmax(teacher(mx.array(ids[:, :p]))[:, -1], -1))
    ids = mx.array(ids)
    lengths, labels = mx.array([[0, SEQ], [0, SEQ - 6], [0, SEQ], [0, 9]]), mx.where(mx.arange(SEQ) >= mx.array([[5], [3], [7], [4]]), ids, -100)
    answers = {tuple(ids[r, :n].tolist()): nn.log_softmax(teacher(ids[r:r + 1, :n - 1])[0] / 2.0, -1).tolist()
               for r, n in enumerate(lengths[:, 1].tolist())}
    server = _teacher_server(answers, 2.0, top_k if beta == 0 else 1)
    try:
        client, spec = distill.TeacherServer(f"http://127.0.0.1:{server.server_port}"), distill.gkd_spec(SimpleNamespace(gkd_beta=beta, gkd_temperature=2.0))
        fn = distill.build_server_distillation_loss_fn(client, spec, top_k, tail)
        short = SimpleNamespace(sequence_logprobs=lambda *a: [tuple(x[:-1] for x in r) for r in client.sequence_logprobs(*a)])
        with pytest.raises(ValueError, match="number of completion logprobs"):
            distill.build_server_distillation_loss_fn(short, spec, top_k, tail)(student, ids, lengths, labels)
        loss, count = fn(student, ids, lengths, labels)
        weigh = __import__("unsloth_zoo.mlx.trainer", fromlist=["_"])._micro_batch_weighted  # each micro-batch's mean once
        assert weigh(fn, loss, count, None, None)[1].item() == 1 and weigh(lambda: 0, loss, count, None, None)[1] is count
        grads = nn.value_and_grad(student, lambda m: fn(m, ids, lengths, labels)[0])(student)[1]
        assert all(mx.isfinite(g).all().item() for _, g in nn.utils.tree_flatten(grads))
        sizes = _scored_sizes(monkeypatch)
        trainer = SimpleNamespace(args=SimpleNamespace(loss_top_k=top_k, loss_add_tail=tail))
        chunked = MLXServerDistillationTrainer._build_distillation_loss(trainer, client, spec._replace(chunk_size=4), student_model=student)
        split = nn.value_and_grad(student, lambda m: chunked(m, ids, lengths, labels)[0])(student)
        assert split[0].item() == pytest.approx(loss.item(), rel=1e-5, abs=1e-8) and max(sizes) == (4, HIDDEN)
        assert all(mx.allclose(a, b, atol=1e-6).item() for (_, a), (_, b) in zip(*map(nn.utils.tree_flatten, (grads, split[1]))))
        score, told = distill._support_scores(beta, 2.0, tail), mx.log(mx.array([[0.5, 0.3]] * 2))
        padded, left_out = (score(student(ids[:1, :2])[0], mx.array([[1, id]] * 2), told, mx.array([[True, on]] * 2)) for id, on in ((VOCAB, True), (2, False)))
        assert mx.array_equal(padded, left_out)  # a wider teacher's padded row
    finally:
        server.shutdown()
        server.server_close()
    # Reference: TRL's support (teacher top-k; or teacher top-1 and the sampled token, once each), tail or renormalized.
    inputs, mask = ids[:, :-1], (mx.arange(1, SEQ) < lengths[:, 1:]) & (labels[:, 1:] != -100)
    s, t = nn.log_softmax(student(inputs) / 2.0, -1), nn.log_softmax(teacher(inputs) / 2.0, -1)
    support = mx.argsort(-t, -1)[..., :top_k] if beta == 0 else mx.concatenate([mx.argmax(t, -1, keepdims=True), ids[:, 1:, None]], -1)[..., int(beta == 1):]
    keep = mx.concatenate([mx.ones(support.shape[:-1] + (1,), dtype=mx.bool_), support[..., 1:] != support[..., :1]], -1)
    finish = (lambda x: mx.concatenate([x, mx.log(1 - mx.minimum(mx.exp(mx.logsumexp(x, -1, keepdims=True)), 1 - 1e-7))], -1)) \
        if tail else (lambda x: x - mx.logsumexp(x, -1, keepdims=True))
    s_k, t_k = (finish(mx.where(keep, mx.take_along_axis(x, support, -1), -mx.inf)) for x in (s, t))
    ps, pt = mx.exp(s_k), mx.exp(t_k)
    m = mx.log((1 - beta) * ps + beta * pt)
    terms = pt * (t_k - s_k) if beta == 0 else ps * (s_k - t_k) if beta == 1 else beta * pt * (t_k - m) + (1 - beta) * ps * (s_k - m)  # noqa: E501
    want = (mx.where(mask, mx.nan_to_num(terms).sum(-1), 0).sum() / mask.sum()).item()
    assert int(count) == int(mask.sum()) and float(loss) == pytest.approx(want, rel=2e-4, abs=1e-6)
    if top_k == VOCAB and beta == 0:  # the full support is the forward KL itself
        assert float(loss) == pytest.approx(float(generalized_jsd_loss(
            student(inputs), teacher(inputs), mx.where(mask, 0, -100), beta=0.0, temperature=2.0)), rel=1e-3)


def test_async_distillation_routes_rows_and_bounds_sub_batches(monkeypatch, capsys):
    from types import SimpleNamespace
    from unsloth_zoo.mlx import distill
    from unsloth_zoo.mlx.grpo import GRPOSampling, hf_logits_filter
    from unsloth_zoo.mlx.trainer import MLXAsyncDistillationTrainer, _micro_batch_weighted, _mlx_batch_input_token_count, _sub_batches_scored

    student, ids = _new_student(), _fixture()[2]
    lengths, labels = mx.array([[1, SEQ], [1, 14], [1, SEQ - 3], [1, 9]]), mx.where(mx.arange(SEQ) >= 5, ids, -100)
    owner, seen = [0, 1, 1, 0], {0: [], 1: []}

    class Teacher:  # top-3 by its own scores plus the realized token, as vLLM reports
        def __init__(self, index):
            self.index, self.scores = index, mx.random.normal((SEQ, VOCAB), key=mx.random.key(index)).tolist()

        def ranked_logprobs(self, sequence, start, top_k, temperature, stop=None):
            seen[self.index].append(len(sequence))
            ranked = lambda p: sorted(range(VOCAB), key=lambda t: -self.scores[p][t])[:top_k]
            return [[(t, -0.1 * (i + 1)) for i, t in enumerate(dict.fromkeys(ranked(p) + [sequence[p]]))]
                    for p in range(start, len(sequence))]

    def run(budget, staged_labels=labels, **log):
        args = SimpleNamespace(**{"beta": 0.5, "teacher_top_k": 3, "teacher_temperature": 1.0, "token_budget": budget,
                                  "max_concurrent_rollouts": 2, "log_completions": False, **log})
        staged = mx.array([[*row[:n - 1], owner[r], *row[n:]] for r, (row, n) in enumerate(zip(ids.tolist(), lengths[:, 1].tolist()))])
        sample = distill.make_async_distillation_sampler(lambda b, v: ((ids, lengths, labels), True),
                                                         [Teacher(0), Teacher(1)], SimpleNamespace(decode=lambda t: str(len(t))), args)
        return sample((staged, lengths, staged_labels), 0)[0]

    trainer = SimpleNamespace(_unsloth_ga_token_mean=True, args=SimpleNamespace(beta=0.5, teacher_temperature=1.0, add_tail_bucket=True))
    fn = MLXAsyncDistillationTrainer._build_distillation_loss(trainer, "ab", SimpleNamespace(chunk_size=4), student_model=student)
    sizes = _scored_sizes(monkeypatch)
    score = lambda part: nn.value_and_grad(student, lambda m: fn(m, *part)[0])(student)[1]
    whole, split = run(None), run(2 * SEQ)  # two rows of SEQ fit; four do not
    assert sorted(seen[1]) == sorted([14, SEQ - 3] * 2) and sorted(seen[0]) == sorted([SEQ, 9] * 2)
    run(SEQ - 1, log_completions=True, log_completions_steps=2)  # row 0 is dropped yet counted, as TRL's worker counts
    assert capsys.readouterr().out.splitlines() == ["'5' | '9'", "'5' | '4'"]  # rollouts 2 and 4: rows 1 and 3
    with monkeypatch.context() as patch:
        ranked = Teacher.ranked_logprobs
        patch.setattr(Teacher, "ranked_logprobs", lambda self, *a: ranked(self, *a)[:None if not self.index else -1])
        with pytest.raises(ValueError, match="number of completion logprobs"):
            run(None)
    assert isinstance(split, distill.SubBatches) and not isinstance(whole, distill.SubBatches)
    assert [part[0].size <= 2 * SEQ for part in split] == [True, True]  # each padded sub-batch within token_budget
    for r, p in ((r, p) for r, end in enumerate(lengths[:, 1].tolist()) for p in range(5, end)):  # its top-1, then the token
        got, said = zip(*(np.array(x[r, p - 1]).tolist() for x in whole[3][:3])), dict(Teacher(owner[r]).ranked_logprobs(ids[r].tolist(), p, 3, 1.0)[0])
        assert {token: pytest.approx(logp) for token, logp, on in got if on} == {t: said[t] for t in (next(iter(said)), ids[r, p].item())}
    loss, count, stats = fn(student, *whole)
    scores, logs, xlogx = whole[3], nn.log_softmax(student(ids[:, :-1]), -1), lambda p: (p * mx.log(mx.maximum(p, 1e-30))).sum(-1)
    s, t = (mx.where(scores.valid, mx.exp(x), 0) for x in (mx.take_along_axis(logs, scores.ids, -1), scores.logps))
    s, t = (mx.concatenate([p, mx.maximum(1 - p.sum(-1, keepdims=True), 0)], -1) for p in (s, t))  # each with its tail
    want = (scores.mask * (xlogx(s) / 2 + xlogx(t) / 2 - xlogx((s + t) / 2))).sum() / count
    assert loss.item() == pytest.approx(want.item(), rel=1e-4) and max(sizes) == (4, HIDDEN)
    joined = _sub_batches_scored(lambda part: (fn(student, *part), score(part)), split)
    assert int(joined[1]) == int(count) and float(joined[0]) == pytest.approx(float(loss), rel=1e-5) and mx.allclose(joined[2], stats, rtol=1e-4).item()
    assert all(mx.allclose(a, b, atol=1e-6).item() for (_, a), (_, b) in zip(*map(nn.utils.tree_flatten, (joined[3], score(whole)))))
    assert _mlx_batch_input_token_count(split) == sum(_mlx_batch_input_token_count(part) for part in split) > 0
    probs = mx.log(mx.array([[0.6, 0.26, 0.14]]))  # vLLM's min-p first keeps one token where HF's order keeps two
    assert [mx.isinf(hf_logits_filter(GRPOSampling(top_p=0.65, min_p=0.3, min_p_first=f), probs)).sum().item() for f in (False, True)] == [1, 2]
    half = lambda n: ((mx.array(1.0), mx.array(n)), {"w": mx.full((1,), 2.0, dtype=mx.float16)})
    assert _sub_batches_scored(half, [40000, 40000])[3]["w"].item() == 2  # fp16 gradients weighted by tokens stay finite
    assert _micro_batch_weighted(fn, loss, count, stats, None)[1] is count and not fn._unsloth_micro_batch_mean  # CUDA Unsloth's
    with pytest.raises(RuntimeError, match="staged teacher token"):
        run(None, labels.at[1, 13].add(-100 - labels[1, 13]))  # row 1's staged token cut off
    loss, count, stats = fn(student, *run(5))  # every row over the budget: dropped, and nothing trains
    assert MLXAsyncDistillationTrainer._trains_empty_batches
    assert (loss.item(), count.item(), stats[4].item()) == (0, 0, 4) and _mlx_batch_input_token_count(run(5), "non_padding") == 0
    report = fn._unsloth_preference_report(fn._unsloth_micro_batch_stats(None, sum(fn(student, *part)[2] for part in run(20))).tolist())  # drops 2
    assert report["batch/dropped_oversize_count"] == 2 and report["teacher/a/token_frac"] + report["teacher/b/token_frac"] == pytest.approx(1)
    absent = fn._unsloth_preference_report(fn._unsloth_micro_batch_stats(None, mx.array([1.0, 2, 3, 4, 0, 4, 1, 3, 0, 0, 0])).tolist())
    assert "teacher/b/jsd" not in absent and (absent["teacher/b/token_frac"], absent["jsd"]) == (0, 0.25)
    impossible = distill.AsyncTeacherScores(mx.array([[[1, 2]]]), mx.array([[[-0.1, -mx.inf]]]), mx.array([[[True, True]]]),
                                            mx.array([[True]]), mx.array([0]), 0.0, 1.0)
    one = distill.build_async_distillation_loss_fn(0.0, 1.0, True, ["a"], ga_token_mean=False)
    full, halved = (float(one(student, ids[:1, :2], lengths[:1], None, impossible._replace(completion=n))[0]) for n in (1.0, 2.0))
    assert np.isfinite(full) and halved == pytest.approx(full / 2) and one._unsloth_micro_batch_mean  # an unscored token counts
    stop = __import__("threading").Event()
    with pytest.raises(ZeroDivisionError):
        distill._concurrently([lambda: 1 / 0], 1, stop)
    assert stop.is_set()  # the other requests' retries end
    stop.clear()
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):  # as when a notebook cell is stopped
        patch.setattr("threading.Thread.join", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        distill._concurrently([lambda: stop.wait(9)], 1, stop)
    assert stop.is_set()
