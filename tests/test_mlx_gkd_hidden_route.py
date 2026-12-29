# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import types

import pytest

mx = pytest.importorskip("mlx.core", reason="needs real MLX")
nn = pytest.importorskip("mlx.nn", reason="needs real MLX")
qwen2 = pytest.importorskip("mlx_lm.models.qwen2", reason="needs mlx-lm")

from mlx_simulation import mlx_is_simulated  # noqa: E402

if mlx_is_simulated():
    pytest.skip(reason = "needs real MLX, the torch shim is installed", allow_module_level = True)

from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402
from mlx_lm.tuner.utils import linear_to_lora_layers  # noqa: E402

from unsloth_zoo.mlx import distill  # noqa: E402


def _model(vocab, tied, seed, hidden = 64):
    mx.random.seed(seed)
    model = qwen2.Model(qwen2.ModelArgs(
        model_type = "qwen2", hidden_size = hidden, num_hidden_layers = 2, intermediate_size = hidden * 2,
        num_attention_heads = 4, num_key_value_heads = 2, rms_norm_eps = 1e-6, vocab_size = vocab,
        tie_word_embeddings = tied,
    ))
    mx.eval(model.parameters())
    return model


def _loss_fn(monkeypatch, route, student, teacher, beta, chunk, temperature, seq, policy = None, **options):
    monkeypatch.setenv(distill.HIDDEN_HEAD_ENV, "1" if route else "0")
    args = types.SimpleNamespace(
        gkd_beta = beta, gkd_temperature = temperature, gkd_chunk_size = chunk,
        max_seq_length = seq, gkd_skip_memory_preflight = True, **options,
    )
    teacher_kwargs = {"teacher_policy": policy} if policy is not None else {}
    vocab = (teacher if teacher is not None else student).args.vocab_size
    fn = distill.build_gkd_loss_fn(
        teacher, args, vocab_size = vocab, batch_size = 1, resident_bytes = 0, system_bytes = 1 << 50,
        student_model = student, **teacher_kwargs,
    )
    assert fn._unsloth_gkd_hidden_route is route
    return fn


def _step(fn, student, batch, lengths):
    value_and_grad = nn.value_and_grad(student, lambda m, b, n: fn(m, b, n)[0])
    mx.eval(student.parameters())
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    loss, grads = value_and_grad(student, batch, lengths)
    ntoks = fn(student, batch, lengths)[1]
    mx.eval(loss, grads, ntoks)
    return loss.item(), ntoks.item(), dict(tree_flatten(grads)), mx.get_peak_memory()


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("frozen_head", [False, True])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("chunk, temperature", [(8, 1.0), (0, 1.0), (16, 2.0)])
def test_hidden_route_matches_logits_route(monkeypatch, tied, frozen_head, beta, chunk, temperature):
    student, teacher = _model(256, tied, 0), _model(256, tied, 1)
    teacher.freeze()
    if frozen_head:
        # A tied head is the embedding, so freezing the embedding freezes both.
        student.model.embed_tokens.freeze()
        if not tied:
            student.lm_head.freeze()
    mx.random.seed(3)
    batch = mx.random.randint(0, 256, (3, 40))
    lengths = mx.array([[5, 40], [12, 27], [1, 9]])
    base = _step(_loss_fn(monkeypatch, False, student, teacher, beta, chunk, temperature, 40), student, batch, lengths)
    head = _step(_loss_fn(monkeypatch, True, student, teacher, beta, chunk, temperature, 40), student, batch, lengths)
    assert head[1] == base[1]
    assert head[0] == pytest.approx(base[0], rel = 1e-5, abs = 1e-7)
    assert set(head[2]) == set(base[2])
    assert (not frozen_head) == any("embed_tokens" in k or "lm_head" in k for k in head[2])
    for name, grad in base[2].items():
        scale = float(mx.abs(grad).max().item()) + 1e-12
        assert float(mx.abs(head[2][name] - grad).max().item()) / scale < 1e-4, name


@pytest.mark.parametrize("route", [False, True])
def test_float16_student_gets_the_float32_gradient(monkeypatch, route):
    # Per-logit gradients are below float16's smallest step here; don't round them before loss scaling.
    grads = []
    for dtype in (mx.float32, mx.float16):
        student, teacher = _model(4096, False, 0), _model(4096, False, 1)
        student.set_dtype(dtype)
        teacher.set_dtype(dtype)
        teacher.freeze()
        fn = _loss_fn(monkeypatch, route, student, teacher, 0.5, 128, 4.0, 257)
        mx.random.seed(3)
        batch, lengths = mx.random.randint(0, 4096, (2, 257)), mx.array([[1, 256]] * 2)
        grads.append(nn.value_and_grad(student, lambda m: fn(m, batch, lengths)[0] * 65536)(student)[1])
    want, got = (dict(tree_flatten(g)) for g in grads)
    for name, grad in want.items():
        assert mx.linalg.norm(got[name] - grad).item() < 0.02 * mx.linalg.norm(grad).item(), name


def _labels(lengths, width):
    return mx.where((mx.arange(1, width) >= lengths[:, :1]) & (mx.arange(1, width) < lengths[:, 1:]), 0, -100)


@pytest.mark.parametrize("route", [True, False])
def test_base_teacher_is_the_adapter_off_student(monkeypatch, route):
    student = _model(64, True, 0)
    with pytest.raises(ValueError, match="no adapters"):
        distill.adapter_off_teacher(student)
    student.freeze()
    linear_to_lora_layers(student, 2, {"rank": 4, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj"]})
    policy = distill.adapter_off_teacher(student)
    batch, lengths = mx.random.randint(1, 64, (2, 12)), mx.array([[4, 12], [6, 10]])
    loss, _, grads, _ = _step(_loss_fn(monkeypatch, route, student, None, 0.0, 4, 1.0, 12, policy), student, batch, lengths)
    assert loss == 0.0 and all(mx.all(g == 0).item() for g in grads.values())
    student.update(tree_unflatten([(k, 0.05 * mx.random.normal(g.shape)) for k, g in grads.items() if k.endswith("lora_b")]))
    base = _model(64, True, 0)(batch[:, :-1])
    expected = distill.generalized_jsd_loss(student(batch[:, :-1]), base, _labels(lengths, 12), chunk_size = 0).item()
    loss = _step(_loss_fn(monkeypatch, route, student, None, 0.5, 4, 1.0, 12, policy), student, batch, lengths)[0]
    assert loss > 1e-4 and loss == pytest.approx(expected, abs = 1e-5)


@pytest.mark.parametrize("route", [True, False])
def test_base_teacher_disables_dropout_only_for_teacher(monkeypatch, route):
    student = _model(64, True, 0)
    student.freeze()
    linear_to_lora_layers(student, 2, {"rank": 4, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj"]})
    block = student.model.layers[0]
    block.mlp = nn.Sequential(block.mlp, nn.Dropout(0.5))
    batch, lengths = mx.random.randint(1, 64, (2, 12)), mx.array([[4, 12], [6, 10]])
    fn = _loss_fn(monkeypatch, route, student, None, 0.0, 4, 1.0, 12, distill.adapter_off_teacher(student))
    base = student.eval()(batch[:, :-1])
    student.train()
    student.model.norm.eval()
    mx.random.seed(11)
    expected = distill.generalized_jsd_loss(student(batch[:, :-1]), base, _labels(lengths, 12), beta = 0.0).item()
    mx.random.seed(11)
    assert expected > 0 and fn(student, batch, lengths)[0].item() == pytest.approx(expected, abs = 1e-5)
    assert student.training and not student.model.norm.training


def test_candidate_k_is_the_jsd_over_the_teachers_top_k(monkeypatch):
    student, teacher = _model(256, False, 0), _model(256, False, 1)
    batch, lengths = mx.random.randint(0, 256, (3, 40)), mx.array([[5, 40], [12, 27], [1, 9]])
    logits = teacher(batch[:, :-1])
    top = lambda x: mx.take_along_axis(x, mx.argsort(-logits, axis = -1)[..., :k], axis = -1)  # noqa: E731
    oracle = lambda m: distill.generalized_jsd_loss(top(m(batch[:, :-1])), top(logits), _labels(lengths, 40))  # noqa: E731
    for route, k in ((True, 7), (False, 7), (True, 300)):
        want, want_grads = nn.value_and_grad(student, oracle)(student)
        fn = _loss_fn(monkeypatch, route, student, teacher, 0.5, 8, 1.0, 40, gkd_candidate_k = k)
        loss, _, grads, _ = _step(fn, student, batch, lengths)
        assert loss == pytest.approx(want.item(), rel = 1e-5) and all(
            mx.abs(g - grads[k]).max().item() <= 1e-4 * mx.abs(g).max().item() + 1e-9 for k, g in tree_flatten(want_grads))


def test_hidden_route_lowers_the_peak(monkeypatch):
    student, teacher = _model(32000, True, 0), _model(32000, True, 1)
    teacher.freeze()
    mx.random.seed(3)
    batch = mx.random.randint(0, 32000, (2, 513))
    lengths = mx.array([[128, 512], [128, 512]])
    # The memory limit makes eval free finished chunks, so the peak is the live set.
    previous = mx.set_memory_limit(64 << 20)
    try:
        base = _step(_loss_fn(monkeypatch, False, student, teacher, 0.5, 128, 1.0, 513), student, batch, lengths)
        head = _step(_loss_fn(monkeypatch, True, student, teacher, 0.5, 128, 1.0, 513), student, batch, lengths)
    finally:
        mx.set_memory_limit(previous)
    assert head[0] == pytest.approx(base[0], rel = 1e-5)
    assert head[3] < 0.8 * base[3], (head[3], base[3])


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(64, 16)
        self.head = nn.Linear(16, 64)

    def __call__(self, ids):
        return self.head(self.emb(ids))


def test_unknown_layout_keeps_the_logits_route(monkeypatch):
    toy, teacher = _Toy(), _model(64, True, 1, hidden = 16)
    fn = _loss_fn(monkeypatch, False, toy, teacher, 0.5, 8, 1.0, 16)
    batch = mx.random.randint(0, 64, (2, 16))
    loss, ntoks = fn(toy, batch, mx.array([[1, 16], [3, 10]]))
    assert mx.isfinite(loss).item() and ntoks.item() == 15 + 7
    monkeypatch.setenv(distill.HIDDEN_HEAD_ENV, "1")
    assert distill._gkd_head_spec(toy) is None


def test_without_student_model_keeps_the_logits_route(monkeypatch):
    monkeypatch.setenv(distill.HIDDEN_HEAD_ENV, "1")
    teacher = _model(64, True, 1, hidden = 16)
    args = types.SimpleNamespace(gkd_beta = 0.5, gkd_temperature = 1.0, gkd_chunk_size = 8, max_seq_length = 16,
                                 gkd_skip_memory_preflight = True)
    fn = distill.build_gkd_loss_fn(teacher, args, vocab_size = 1, batch_size = 1, resident_bytes = 0,
                                   system_bytes = 1 << 50)
    assert fn._unsloth_gkd_hidden_route is False


def _variant(kind, seed):
    if kind == "softcap":
        from mlx_lm.models import gemma2 as m
        args = dict(model_type = "gemma2", head_dim = 16, final_logit_softcapping = 3.0, attn_logit_softcapping = 50.0,
                    query_pre_attn_scalar = 16, rms_norm_eps = 1e-6)
    elif kind == "logit_scale":
        from mlx_lm.models import cohere as m
        args = dict(model_type = "cohere", layer_norm_eps = 1e-5, logit_scale = 0.0625)
    else:
        m, args = qwen2, dict(model_type = "qwen2", rms_norm_eps = 1e-6, tie_word_embeddings = kind == "quantized_tied")
    mx.random.seed(seed)
    model = m.Model(m.ModelArgs(
        hidden_size = 64, num_hidden_layers = 2, intermediate_size = 128, num_attention_heads = 4,
        num_key_value_heads = 2, vocab_size = 256, **args,
    ))
    mx.eval(model.parameters())
    if kind.startswith("quantized"):
        nn.quantize(model, group_size = 32, bits = 4 + 4 * seed)
    return model


@pytest.mark.parametrize("kind", ["softcap", "logit_scale", "quantized_untied", "quantized_tied"])
def test_hidden_route_head_transforms(monkeypatch, kind):
    student, teacher = _variant(kind, 0), _variant(kind, 1)
    teacher.freeze()
    if kind.startswith("quantized"):
        from mlx_lm.tuner.utils import linear_to_lora_layers

        student.freeze()
        linear_to_lora_layers(student, 2, {"rank": 4, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj"]})
    mx.random.seed(3)
    batch = mx.random.randint(0, 256, (3, 40))
    lengths = mx.array([[5, 40], [12, 27], [1, 9]])
    base = _step(_loss_fn(monkeypatch, False, student, teacher, 0.5, 8, 2.0, 40), student, batch, lengths)
    head = _step(_loss_fn(monkeypatch, True, student, teacher, 0.5, 8, 2.0, 40), student, batch, lengths)
    assert head[0] == pytest.approx(base[0], rel = 1e-5, abs = 1e-7)
    assert set(head[2]) == set(base[2])
    for name, grad in base[2].items():
        scale = float(mx.abs(grad).max().item()) + 1e-12
        assert float(mx.abs(head[2][name] - grad).max().item()) / scale < 1e-4, name


@pytest.mark.parametrize("route", [True, False])
def test_reported_entropy_is_the_tempered_students(monkeypatch, route):
    monkeypatch.setenv(distill.HIDDEN_HEAD_ENV, "1" if route else "0")
    student, teacher = _model(256, False, 0), _model(256, False, 1)
    batch, lengths = mx.random.randint(0, 256, (3, 40)), mx.array([[5, 40], [12, 27], [1, 9]])
    spec = distill.gkd_spec(types.SimpleNamespace(
        gkd_beta = 0.5, gkd_temperature = 2.0, gkd_chunk_size = 8, max_seq_length = 40, gkd_skip_memory_preflight = True,
    ))._replace(report_entropy = True)
    fn = distill.build_gkd_loss_fn(teacher, spec, 256, 1, 0, 1 << 50, student_model = student)
    _, ntoks, stats = fn(student, batch, lengths)
    log_p = nn.log_softmax(student(batch[:, :-1]).astype(mx.float32) / 2.0, axis = -1)
    want = ((-(mx.exp(log_p) * log_p).sum(-1)) * (_labels(lengths, 40) != -100)).sum()
    assert fn._unsloth_preference_metrics == ("entropy",) and stats[1].item() == ntoks.item()
    assert stats[0].item() == pytest.approx(want.item(), rel = 1e-5)
    candidate = distill.build_gkd_loss_fn(teacher, spec._replace(candidate_k = 16), 256, 1, 0, 1 << 50, student_model = student)
    assert candidate(student, batch, lengths)[2][0].item() == pytest.approx(want.item(), rel = 1e-5)  # still full-vocab
    # TRL logs the mean of micro-batch means: one token at 0.1 and nine at 0.9 log 0.5, not 0.82
    from unsloth_zoo.mlx.trainer import _micro_batch_weighted  # the training loop's per-micro-batch reduction
    reduced = [_micro_batch_weighted(fn, None, None, mx.array(s), None)[2] for s in ([0.1, 1.0], [8.1, 9.0], [0.0, 0.0])]
    assert sum(reduced).tolist() == pytest.approx([1.0, 2.0])


def test_grpo_distillation_scoring_from_hidden_states_matches_logits(monkeypatch):
    from unsloth_zoo.mlx import grpo
    model, cases = _model(256, False, 3), ((None, False), ((0, 9), False), ((0, 9), True))
    batch = mx.random.randint(0, 256, (2, 21), key = mx.random.key(1)).at[:, 6].multiply(0).at[:, 15].multiply(0)
    monkeypatch.setattr(distill, "DEFAULT_CHUNK_SIZE", 8)
    monkeypatch.setenv(distill.HIDDEN_HEAD_ENV, "0")
    want = [grpo.grpo_terminal_logps(model, batch, 0.7, *case) for case in cases]
    monkeypatch.setenv(distill.HIDDEN_HEAD_ENV, "1")
    monkeypatch.setattr(grpo, "_preference_logits", lambda *_: pytest.fail("built the full logits"))
    widths, project = [], distill._project
    monkeypatch.setattr(distill, "_project", lambda rows, *args: widths.append(rows.shape[1]) or project(rows, *args))
    assert all(mx.allclose(grpo.grpo_terminal_logps(model, batch, 0.7, *case), logits, atol = 1e-4).item() for case, logits in zip(cases, want))  # noqa: E501
    assert widths == [8, 8, 4] * len(cases)
