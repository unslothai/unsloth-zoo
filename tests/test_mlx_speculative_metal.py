# SPDX-License-Identifier: AGPL-3.0-only

import contextlib
import copy
import functools
import gc
import importlib
import itertools
import json
import os
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

try:
    import mlx.core as mx
except Exception:
    pytest.skip("requires mlx", allow_module_level = True)
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason = "Requires Metal")

MODEL = "mlx-community/Qwen3.5-0.8B-bf16"
QUANTIZED = "mlx-community/Qwen3.5-0.8B-4bit"
MTP_MODEL = "Qwen/Qwen3.5-0.8B"
GEMMA, GEMMA_ASSISTANT = "mlx-community/gemma-4-e4b-it-bf16", "mlx-community/gemma-4-E4B-it-assistant-bf16"
QWEN4_TEXT = dict(model_type = "qwen4_exp_text", hidden_size = 512, num_hidden_layers = 4, num_attention_heads = 4, num_key_value_heads = 2,
                  head_dim = 128, linear_num_key_heads = 2, linear_num_value_heads = 6, linear_key_head_dim = 128, linear_value_head_dim = 128,
                  linear_conv_kernel_dim = 4, num_experts = 64, num_experts_per_tok = 10, moe_intermediate_size = 640,
                  shared_expert_intermediate_size = 640, hc_lowrank = 320, rms_norm_eps = 1e-6, vocab_size = 1024, max_position_embeddings = 4096,
                  ple_layer_ids = [2], ngram_vocab_size_base = 4096, split_ngram_parts = 4, eos_token_id = 1)
CODE = (
    "def merge_sort(values):\n    if len(values) <= 1:\n        return values\n    middle = len(values) // 2\n"
    "    left = merge_sort(values[:middle])\n    right = merge_sort(values[middle:])\n    return merge(left, right)\n"
)
PROMPTS = [f"Copy this code exactly, then add a docstring to it:\n{CODE}", "Explain what a hash map is in two sentences."]
PAST_WINDOW = "Summarize these notes in one paragraph:\n" + "The planets orbit the sun in order: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune. " * 30


def _load(repo, *extra):
    from mlx_vlm import load
    from unsloth_zoo.mlx.loader import _ensure_exact_verify_sums_promoted, _ensure_verify_qk_norm_matches_decode
    _ensure_exact_verify_sums_promoted()
    _ensure_verify_qk_norm_matches_decode()
    model, processor = load(repo)
    model._processor, tok = processor, processor.tokenizer
    ids = [
        tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt = True, tokenize = False), add_special_tokens = False)
        for p in [*PROMPTS, *extra]
    ]
    return model, ids


# Every mlx-vlm 0.7.8 kernel source that copies MLX's qmv input sum.
EXACT_VERIFY_SUMS = [("mlx_vlm.models.quantized_verifier", "_AFFINE_MOE_HC_HEADER"),
                     ("mlx_vlm.models.quantized_verifier", "_target_verify_qlinear_header"),
                     ("mlx_vlm.models.fast_ops", "_AFFINE5_SWITCH_HEADER"), ("mlx_vlm.models.fast_ops", "_AFFINE4_SWITCH_HEADER"),
                     ("mlx_vlm.models.glm_moe_dsa.speculative_verifier", "_quantized_head_header")]


def _verify_sources(monkeypatch):
    import importlib
    from unsloth_zoo.mlx import loader
    monkeypatch.setattr(loader, "_exact_verify_sums_promoted", False)
    modules = {module: importlib.import_module(module) for module, _ in EXACT_VERIFY_SUMS}
    before = {(module, name): getattr(modules[module], name) for module, name in EXACT_VERIFY_SUMS}
    for (module, name), source in before.items():
        monkeypatch.setattr(modules[module], name, source)
    return modules, before


def _assert_promoted(modules, before):
    for (module, name), source in before.items():
        after = getattr(modules[module], name)
        text = after if isinstance(after, str) else after(4, 64)
        assert "sum += x[i] + x[i + 1]" not in text and "sum += float(x[i]) + float(x[i + 1])" in text, name


# First in the file: the model fixtures promote the sums for the rest of the session.
def test_exact_verify_kernels_sum_their_input_as_the_installed_mlx_decode_does(monkeypatch):
    from unsloth_zoo.mlx import loader
    modules, before = _verify_sources(monkeypatch)
    built = modules["mlx_vlm.models.quantized_verifier"]._target_verify_qmv_kernel
    built(4, 64, mx.bfloat16, 2, 64, 64)
    loader._ensure_exact_verify_sums_promoted()
    assert built.cache_info().currsize == 0
    _assert_promoted(modules, before)


def test_a_fast_mlx_model_load_promotes_the_verify_sums(monkeypatch):
    from unsloth_zoo.mlx import loader
    from unsloth_zoo.mlx.loader import FastMLXModel
    modules, before = _verify_sources(monkeypatch)
    repointed, repoint = [], loader._ensure_verify_qk_norm_matches_decode
    monkeypatch.setattr(loader, "_ensure_verify_qk_norm_matches_decode", lambda: repointed.append(1) or repoint())
    FastMLXModel.from_pretrained(QUANTIZED)
    _assert_promoted(modules, before)
    assert repointed


@pytest.fixture(autouse = True)
def _pins_stay_in_their_test(monkeypatch):
    """Models here outlive a test, and a drafter built for one pins its Fast Verify decision."""
    from unsloth_zoo.mlx import inference
    pin, pinned = inference.pin_fast_verify, []
    monkeypatch.setattr(inference, "pin_fast_verify", lambda model, *args: pinned.append(model) or pin(model, *args))
    yield
    for model in pinned:
        state = inference._fast_verify_state(model)
        with inference.repack.conversion_lock:
            inference.repack.restore_model(model)
            state.pop("_unsloth_repack_done", None)
        state.pop(inference._FAST_VERIFY_PIN, None)
        state.pop(inference._FAST_VERIFY_RETIRED, None)
        state.pop(inference._FAST_VERIFY_CALLER, None)


@pytest.fixture(scope = "module")
def qwen():
    return _load(MODEL)


@pytest.fixture(scope = "module")
def qwen_mtp():
    return _load(MTP_MODEL)


@pytest.fixture(scope = "module")
def qwen_4bit():
    from mlx_vlm.models.cache import make_prompt_cache
    model, ids = _load(QUANTIZED)
    cache = make_prompt_cache(model.language_model)
    mx.eval(model.language_model(mx.array([ids[0][:24]]), cache = cache).logits)
    return model, ids, cache


@pytest.fixture(scope = "module")
def qwen4():
    """Quantized like the 4-bit releases; expert and hyper-connection widths pick the kernels."""
    return _qwen4_model()


def _qwen4_model(**text):
    import mlx.nn as nn
    from mlx.utils import tree_map
    from mlx_vlm.models import qwen4_exp
    from unsloth_zoo.mlx.loader import _ensure_exact_verify_sums_promoted
    _ensure_exact_verify_sums_promoted()
    vision = dict(depth = 1, hidden_size = 64, num_heads = 2, intermediate_size = 128, out_hidden_size = 512)
    model = qwen4_exp.Model(qwen4_exp.ModelConfig.from_dict(dict(model_type = "qwen4_exp", text_config = {**QWEN4_TEXT, **text}, vision_config = vision)))
    # Constructors zero gates and residual scales, which would cut the paths under test.
    model.update(tree_map(lambda a: mx.random.normal(a.shape, key = mx.random.key(a.size)) * 0.05
                          if mx.issubdtype(a.dtype, mx.floating) and not mx.any(a).item() else a, model.parameters()))
    model.set_dtype(mx.bfloat16)
    gates = {"group_size": 64, "bits": 8, "mode": "affine"}
    nn.quantize(model.language_model, group_size = 32, bits = 4, class_predicate = lambda path, module: hasattr(module, "to_quantized") and (
        gates if path.endswith(("mlp.gate", "shared_expert_gate")) else True))
    model.eval()
    mx.eval(model.parameters())
    assert model.language_model._supports_batch_invariant_decode()
    ids = [[(7 * i + 3) % 1000 + 2 for i in range(29)] * 2, [(11 * i + 5) % 1000 + 2 for i in range(23)]]
    return model, ids


@pytest.fixture(scope = "module")
def gemma():
    from unsloth_zoo.mlx.speculative import companion_drafter
    # The bf16 per-layer embedding table is one 5.6 GB buffer, past the Metal cap of 8 GB machines.
    limit = (getattr(mx, "device_info", None) or mx.metal.device_info)().get("max_buffer_length", 1 << 62)
    if limit < 6 << 30:
        pytest.skip(f"{GEMMA} needs a 5.6 GB Metal buffer; this device allows {limit} bytes")
    model, ids = _load(GEMMA, PAST_WINDOW)
    return model, ids, companion_drafter(GEMMA_ASSISTANT, model)


def _drafter(model, **kwargs):
    from mlx_vlm.utils import get_model_path
    from unsloth_zoo.mlx.speculative import native_mtp_drafter
    drafter = native_mtp_drafter(get_model_path(MTP_MODEL), model, **kwargs)
    drafter.dropped, push = {}, drafter.push
    def counting(row, tokens, hidden):
        drafter.dropped[id(row)] = drafter.dropped.get(id(row), 0) + max(0, len(row.tokens) + len(tokens) - drafter.max_lag)
        push(row, tokens, hidden)
    drafter.push = counting
    return drafter


def _probe_matches_a_started_row(model, drafter, prompt, held):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx.speculative import _capture, _features, probe_drafter
    hidden = _features(drafter, (lm := getattr(model, "language_model", model))(mx.array([prompt]), cache = make_prompt_cache(lm), **_capture(drafter)))
    shapes = lambda entries: [(type(entry), getattr(entry, "max_size", None), tuple(a.shape), a.dtype) for entry in entries for a in entry.state if a is not None]
    started = drafter.start(prompt, hidden, 0)
    drafter.catch_up(started[1], [started[0]])
    return shapes(probe_drafter(model, drafter, len(prompt))) == shapes(held(started)) != []


def _prefill(lm, prompt, sampling, processors = (), drafter = None):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx.speculative import _RowSampler, _capture, _features
    cache = make_prompt_cache(lm)
    out = lm(mx.array([prompt]), cache = cache, **_capture(drafter))
    logits = out.logits[:, -1]
    for processor in processors:
        logits = processor(mx.array(prompt), logits)
    return cache, int(_RowSampler(sampling)(logits - mx.logsumexp(logits, -1, keepdims = True), 0).item()), _features(drafter, out)


def _solo(model, prompt, n, sampling, processors = ()):
    from unsloth_zoo.mlx.speculative import _RowSampler
    lm = model.language_model
    cache, token, _ = _prefill(lm, prompt, sampling, processors)
    sample, out = _RowSampler(sampling), [token]
    for position in range(1, n):
        logits = lm(mx.array([[token]]), cache = cache).logits[:, -1]
        for processor in processors:
            logits = processor(mx.array(list(prompt) + out), logits)
        token = int(sample(logits - mx.logsumexp(logits, -1, keepdims = True), position).item())
        out.append(token)
    return out


def _presence():
    def penalty(tokens, logits):
        start, ids = penalty.__dict__.setdefault("start", tokens.shape[0]), mx.arange(logits.shape[-1])
        return logits - 3 * (ids[:, None] == tokens[start:]).any(-1) + 2 * ((ids + tokens[-1]) % 2 == 0)
    penalty.history_only = True
    return penalty


def _parity():
    def favour(tokens, logits):
        start = favour.__dict__.setdefault("start", tokens.shape[0])
        if favour.committed:
            favour.ahead = max(favour.ahead, tokens.shape[0] - start - len(favour.committed[-1]))
        return logits + 4 * (mx.arange(logits.shape[-1]) % 2 == sum(tokens[start:].tolist()) % 2)
    favour.committed, favour.ahead = [], 0
    favour.settle = lambda tokens: favour.committed.append(tokens[favour.start :].tolist())
    return favour


def _head_in_step(engine):
    offset = mx.array(engine.draft_cache[0].offset).reshape(-1).tolist()
    for i, row in enumerate(engine._rows):
        prefix = getattr(row.draft, "prefix", None)
        pending = len(prefix.tokens) if prefix is not None else 0
        assert offset[i] == row.draft.position - engine.drafter.dropped.get(id(row.draft), 0) - pending
        assert row.draft.position + len(row.draft.tokens) == len(row.tokens) - 1


def _run(model, prompts, n, controller, sampling, processors = None, patch = None, drafter = None):
    from unsloth_zoo.mlx.speculative import EngineRow, SpeculativeEngine
    engine = SpeculativeEngine(model, controller, drafter)
    if patch:
        patch(engine)
    out = {}
    for uid, prompt in enumerate(prompts):
        extra = (processors or {}).get(uid, ())
        cache, first, hidden = _prefill(model.language_model, prompt, sampling, extra, drafter)
        engine.add(EngineRow(cache = cache, pending = first, prompt = prompt, sampling = sampling, max_tokens = n, processors = extra, hidden = hidden, uid = uid))
        out[uid] = [first]
    drafted = {}
    while engine.rows:
        for step in engine.step():
            out[step.uid].extend(step.tokens)
            drafted[step.uid] = (step.draft_n, step.draft_n_accepted)
        if engine.draft_cache:
            _head_in_step(engine)
    return [out[uid] for uid in range(len(prompts))], drafted, engine


def _script(*cycle):
    from unsloth_zoo.mlx.speculative import DraftController, RoundPlan, RowPlan

    class Script(DraftController):
        def plan(self, rows):
            kind, n = cycle[self.steps_planned % len(cycle)]
            self.steps_planned += 1
            if kind == "plain":
                return RoundPlan("plain", n)
            available = lambda kind, s: s.copy_available if kind == "copy" else n * s.can_draft
            return RoundPlan("round", rows = tuple(RowPlan(k, min(available(k, s), n, max(0, s.remaining - 1))) if available(k, s) else RowPlan() for k, s in zip(kind.split("/") * len(rows), rows)))
    controller = Script(max_depth = 4, max_copy = 16)
    controller.steps_planned = 0
    return controller


def _rounds_only():
    return _script(("copy", 4))


@pytest.mark.parametrize("seed", [None, 1234])
def test_single_row_matches_solo_decoding_across_rounds_and_windows(qwen, seed):
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx.speculative import DraftController, _RowSampler
    (model, ids), seen = qwen, []
    sampling = SamplingParams() if seed is None else SamplingParams(temperature = 0.8, top_p = 0.6, seed = seed)
    (out,), drafted, _ = _run(model, ids[:1], 160, DraftController(max_depth = 0, max_copy = 16), sampling)
    assert drafted[0][0] > 0
    assert out == _solo(model, ids[0], 160, sampling)
    (cut,), _, engine = _run(model, ids[:1], 40, DraftController(max_depth = 0), sampling, patch = lambda e: setattr(e, "step", lambda step = e.step, calls = __import__("itertools").count(1): step(lambda: next(calls) % 3 == 0)))
    assert cut == out[:40] and engine.controller.plain_cost[1].count >= 10
    _run(model, ids[:1], 24, DraftController(max_depth = 0, can_copy = False), sampling, patch = lambda e: setattr(e, "step", lambda step = e.step: (seen.append((len(o.tokens), e._rows[0].emitted)) or o for o in step())))
    assert seen == [(1, emitted) for emitted in range(2, 25)]
    if seed is not None:
        # Uniform logits: a key that ignored the position would draw one token everywhere.
        assert len({_RowSampler(sampling)(mx.zeros((1, 4096)), position).item() for position in range(8)}) > 1


def test_ragged_rounds_match_each_row_decoded_alone(qwen):
    from unsloth_zoo.mlx.generate import SamplingParams
    model, ids = qwen
    ban = lambda history, logits: logits + mx.where(mx.arange(logits.shape[-1]) == 13, -1e9, 0)
    out, drafted, _ = _run(model, [ids[0], ids[1], ids[0], ids[0]], 128, _rounds_only(), SamplingParams(), processors = {2: [ban], 3: [_presence()]})
    assert drafted[0][0] > 0 and drafted[2][0] == 0 and drafted[3][1] > 0
    assert out == [_solo(model, ids[0], 128, SamplingParams()), _solo(model, ids[1], 128, SamplingParams()), *(_solo(model, ids[0], 128, SamplingParams(), [fn]) for fn in (ban, _presence()))]
    (window := _script(("plain", 16))).interrupts_plain, seen = lambda rows: False, []
    short = lambda e: setattr(e, "add", lambda row, add = e.add: add(__import__("dataclasses").replace(row, max_tokens = 3) if row.uid else row)) or setattr(e, "step", lambda step = e.step: seen.append(len(e._rows)) or step())
    out, _, _ = _run(model, ids[:2], 12, window, SamplingParams(), patch = short)
    assert seen == [2, 1] and out == [_solo(model, ids[0], 12, SamplingParams()), _solo(model, ids[1], 3, SamplingParams())]


def test_quantized_rows_roll_back_row_by_row_and_match_each_decoded_alone(qwen, monkeypatch):
    from mlx_vlm.models.cache import BatchQuantizedKVCache
    from unsloth_zoo.mlx import speculative
    from unsloth_zoo.mlx.generate import SamplingParams
    model, ids = qwen
    prefill = _prefill
    def quantized(lm, *a, **k):
        cache, first, hidden = prefill(lm, *a, **k)
        return [entry.to_quantized(group_size = 64, bits = 8) if hasattr(entry, "to_quantized") else entry for entry in cache], first, hidden
    monkeypatch.setitem(globals(), "_prefill", quantized)
    join, joined = speculative._join, []
    monkeypatch.setattr(speculative, "_join", lambda *a: (merged := join(*a), joined.extend(map(type, merged)))[0])
    prepare, ragged = BatchQuantizedKVCache.prepare, []
    monkeypatch.setattr(BatchQuantizedKVCache, "prepare", lambda cache, **k: (ragged.append(max(k.get("right_padding", (0,)))), prepare(cache, **k))[1])
    prompts = [*ids, ids[0][3:]]
    rows, drafted, _ = _run(model, prompts, 64, _script(("copy", 8), ("plain", 2)), SamplingParams())
    assert rows == [_solo(model, prompt, 64, SamplingParams()) for prompt in prompts]
    assert BatchQuantizedKVCache in joined and max(ragged) > 0 and any(accepted > 0 for _, accepted in drafted.values())


def _quantized_prefill(monkeypatch):
    prefill = _prefill
    def quantized(lm, *a, **k):
        cache, first, hidden = prefill(lm, *a, **k)
        return [entry.to_quantized(group_size = 64, bits = 8) if hasattr(entry, "to_quantized") else entry for entry in cache], first, hidden
    monkeypatch.setitem(globals(), "_prefill", quantized)


def test_a_quantized_row_leaves_with_its_own_cache(qwen, monkeypatch):
    from unsloth_zoo.mlx import speculative
    from unsloth_zoo.mlx.generate import SamplingParams, _row_cache
    model, ids = qwen
    _quantized_prefill(monkeypatch)
    alone = [_prefill(model.language_model, prompt, SamplingParams())[0] for prompt in ids]
    assert speculative._packed_kv(alone[0]) and not speculative._packed_kv([SimpleNamespace(keys = mx.zeros((1, 1, 1, 1)))])
    assert all(row is entry for row, entry in zip(_row_cache(alone[0], 0), alone[0]) if hasattr(entry, "keys"))
    merged = speculative._join(speculative._join(None, alone[0], 0), alone[1], 1)
    assert all(row.offset == entry.offset for row, entry in zip(_row_cache(merged, 1), alone[1]) if hasattr(entry, "keys"))


def test_a_quantized_row_copies_without_a_drafter_that_reads_target_keys(qwen, monkeypatch):
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx.speculative import AssistantDrafter
    class Assistant(AssistantDrafter):
        def __init__(self):
            pass
        def start(self, *a):
            raise AssertionError("a packed row was given a draft")
    model, ids = qwen
    prompt, expected = ids[0], _solo(model, ids[0], 32, SamplingParams())
    _quantized_prefill(monkeypatch)
    rows, drafted, _ = _run(model, [prompt], 32, _script(("copy", 8), ("plain", 2)), SamplingParams(), drafter = Assistant())
    assert rows == [expected] and drafted


def test_a_quantized_row_is_refused_where_mlx_vlm_cannot_merge_it(monkeypatch):
    from mlx_vlm.models.cache import QuantizedKVCache
    from unsloth_zoo.mlx import generate
    monkeypatch.delattr(QuantizedKVCache, "prefix_cache_merge")
    state = SimpleNamespace(open = lambda prompt: ([QuantizedKVCache()], None))
    with pytest.raises(generate.BatchRowRefused, match = "cannot batch"):
        generate._SpeculativeBatchSession._resume(None, state, [1], None, None, {})


def test_a_row_whose_cache_differs_from_the_batch_is_refused_and_the_batch_continues(qwen, monkeypatch):
    from dataclasses import replace
    from unsloth_zoo.mlx import generate
    from unsloth_zoo.mlx.speculative import SpeculativeDraft
    model, request = qwen[0], generate.GenerationRequest(prompt = "Name three colours.", max_tokens = 6)
    monkeypatch.setattr(model, "_is_vlm_model", True, raising = False)
    admit = SpeculativeDraft.admit
    def quantized(self, *a, **k):
        row, logprob = admit(self, *a, **k)
        return replace(row, cache = [entry.to_quantized(group_size = 64, bits = 8) if hasattr(entry, "to_quantized") else entry for entry in row.cache]), logprob
    with generate.BatchStream(model, None, speculative = SpeculativeDraft(_rounds_only())) as stream:
        row = stream.add(request)
        with monkeypatch.context() as patch:
            patch.setattr(SpeculativeDraft, "admit", quantized)
            pytest.raises(generate.BatchRowRefused, stream.add, request)
        session = stream._session
        assert session.usable and len(session.engine.rows) + (session._held is not None) == 1
        assert any(event.index == row and event.result is not None for _ in range(12) for event in stream.iter_step())


def test_a_batch_row_settles_on_the_history_its_processor_is_shown():
    from unsloth_zoo.mlx.generate import _sequential_history
    settled = []
    processor = lambda tokens, logits: logits
    processor.settle = lambda tokens: settled.append(tokens.tolist())
    shown = _sequential_history(processor)
    shown(mx.array([1, 2, 3]), mx.zeros((1, 4)))
    shown.settle(mx.array([1, 2, 3, 4]))
    assert settled == [[3, 4]] and not shown.history_only


def test_a_processor_that_settles_speculates_and_is_told_each_committed_history(qwen, monkeypatch):
    from unsloth_zoo.mlx import speculative
    from unsloth_zoo.mlx.generate import SamplingParams
    model, ids = qwen
    take, lengths = speculative._Row.take, []
    monkeypatch.setattr(speculative._Row, "take", lambda row, *a: (taken := take(row, *a)) and lengths.append(len(row.tokens) - len(ids[0])) or taken)
    step, plain_ahead = speculative.SpeculativeEngine._step, []
    monkeypatch.setattr(speculative.SpeculativeEngine, "_step", lambda engine, inputs, ahead = 0: plain_ahead.append(ahead) or step(engine, inputs, ahead))
    (out,), drafted, _ = _run(model, ids[:1], 96, _script(("copy", 8), ("plain", 4)), SamplingParams(), processors = {0: [favour := _parity()]})
    assert out == _solo(model, ids[0], 96, SamplingParams(), [_parity()])
    assert plain_ahead and not any(plain_ahead)
    assert drafted[0][1] > 0 and favour.ahead > 1
    committed = favour.committed
    assert committed[0] == out[:1] and committed[-1] == out and [len(c) for c in committed] == [1, *lengths]
    assert all(len(a) < len(b) and b[: len(a)] == a for a, b in zip(committed, committed[1:]))


def test_verify_that_replaces_caches_is_refused_and_decoding_continues(qwen):
    from unsloth_zoo.mlx.generate import SamplingParams
    model, ids = qwen

    def patch(engine):
        verify = engine._verify
        def replacing(inputs):
            engine.cache[-1] = type(engine.cache[-1])()
            return verify(inputs)
        engine._verify = replacing
    (out,), _, engine = _run(model, ids[:1], 48, _rounds_only(), SamplingParams(), patch = patch)
    assert "replaced its cache objects" in engine.round_refusal
    assert out == _solo(model, ids[0], 48, SamplingParams())


def _clone(cache):
    import copy
    from mlx.utils import tree_map
    copies = [copy.copy(entry) for entry in cache]
    for entry in copies:
        entry.__dict__.update(tree_map(lambda leaf: mx.array(leaf) if isinstance(leaf, mx.array) else leaf, vars(entry)))
    return copies


def _state(out, cache):
    from mlx.utils import tree_flatten
    found = tree_flatten((out.logits, out.hidden_states))
    for i, entry in enumerate(cache):
        found += [(f"{i}.{key}", leaf) for key, leaf in tree_flatten(entry.state)]
        found += [(f"{i}.{name}", getattr(entry, name, None)) for name in ("meta_state", "lengths", "left_padding")]
    return found


def _same(a, b):
    return [key for key, _ in a] == [key for key, _ in b] and all(
        (x.dtype == y.dtype and x.shape == y.shape and mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item())
        if isinstance(x, mx.array) else x == y for (_, x), (_, y) in zip(a, b))


def _captured(lm):
    return dict(capture_layer_ids = [0, len(lm.layers) // 2], return_hidden = True, rope_deltas = mx.array([[3]]))


def _verified(lm, cache, block, keep):
    run = _clone(cache)
    out = lm(block, cache = run, speculative_verify = True, **_captured(lm))
    out.gdn_states.commit(keep) if keep else out.gdn_states.abort()
    return _state(out, run)


def _serving(monkeypatch):
    from unsloth_zoo.mlx import inference
    served, admitted = [], inference._verify_admitted
    monkeypatch.setattr(inference, "_verify_admitted", lambda key, native, fused: admitted(key, native, lambda: served.append(key) or fused()))
    inference._VERIFY_VERDICTS.clear()
    return served


def test_verify_admission_serves_a_key_only_after_its_first_block_matched_bit_for_bit(monkeypatch):
    from unsloth_zoo.mlx import inference
    monkeypatch.setattr(inference, "_VERIFY_VERDICTS", {})
    admit, (a, b) = inference._verify_admitted, (mx.ones((1, 2), dtype = mx.float16) for _ in range(2))
    zero, minus = mx.array([0.0], dtype = mx.float16), mx.array([-0.0], dtype = mx.float16)
    assert admit("one", lambda: a, lambda: b) is a and admit("one", lambda: a, lambda: b) is b
    assert admit("pair", lambda: (a, zero), lambda: (b, zero))[0] is a and admit("pair", lambda: (a, zero), lambda: (b, zero))[0] is b
    # The second output differs in its sign bit only.
    assert all(admit("signed", lambda: (a, zero), lambda: (b, minus))[0] is a for _ in range(2))
    assert admit("refused", lambda: a, lambda: None) is a and admit("one", lambda: a, lambda: None) is a
    assert inference._VERIFY_VERDICTS == {"one": True, "pair": True, "signed": False}


def test_wide_verify_blocks_are_cut_into_balanced_slices_within_the_fused_bound(monkeypatch):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference
    monkeypatch.setattr(inference, "_VERIFY_VERDICTS", {})
    monkeypatch.setattr(inference._VERIFY_STATE, "serving", True, raising = False)
    linears, widths = (nn.QuantizedLinear(64, 8, bias = False),) * 2, []

    def cut(width, eligible = True):
        x = mx.arange(2 * width * 4).reshape(2, width, 4).astype(mx.float16)
        widths.clear()
        for _ in range(2):
            out = inference._verify_sliced(lambda rows: widths.append(rows.shape[1]) or (rows, rows * 2), linears, x, lambda linear, rows: eligible)
        assert mx.array_equal(out[0], x).item() and mx.array_equal(out[1], x * 2).item()
        return list(widths)
    assert cut(17) == [17, 6, 6, 5, 6, 6, 5] and cut(9) == [9, 5, 4, 5, 4] and cut(16) == [16, 8, 8, 8, 8]
    assert cut(8) == [8, 8] and cut(17, eligible = False) == [17, 17]


@pytest.mark.parametrize("width", [9, 17])
def test_wide_verify_blocks_in_slices_match_the_native_verifier(qwen_4bit, monkeypatch, width):
    from unsloth_zoo.mlx import inference
    monkeypatch.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "0")  # slices serve the layouts `matmul.qmv_rows` does not cover
    (model, ids, cache), served = qwen_4bit, _serving(monkeypatch)
    lm, block = model.language_model, mx.array([ids[0][24 : 24 + width]])
    first = -(-width // -(-width // 8))
    native = {keep: _verified(lm, cache, block, keep) for keep in (0, 1, first, first + 1, width)}
    with inference.exact_speculative_verify(model):
        assert _same(native[0], _verified(lm, cache, block, 0))
        verdicts = [verdict for key, verdict in inference._VERIFY_VERDICTS.items() if key[0] == (1, width)]
        assert verdicts and all(verdicts) and not served.clear()
        assert all(_same(expected, _verified(lm, cache, block, keep)) for keep, expected in native.items())
    assert len(served) >= len(native) * len(verdicts)


def test_a_sliced_verify_block_matches_one_token_decode_steps(qwen_4bit, monkeypatch):
    from unsloth_zoo.mlx import inference
    monkeypatch.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "0")
    (model, ids, cache), served = qwen_4bit, _serving(monkeypatch)
    lm, block = model.language_model, mx.array([ids[0][24:39]])
    steps, snapshots, decoded = _clone(cache), {0: cache}, []
    for t in range(block.shape[1]):
        decoded.append(lm(block[:, t : t + 1], cache = steps, **_captured(lm)))
        if t + 1 in (1, 8, 15):
            snapshots[t + 1] = _clone(steps)
    stepped = SimpleNamespace(logits = mx.concatenate([out.logits for out in decoded], axis = 1), hidden_states = [mx.concatenate(parts, axis = 1) for parts in zip(*(out.hidden_states for out in decoded))])
    with inference.exact_speculative_verify(model):
        _verified(lm, cache, block, 0)
        assert not served.clear() and all(_same(_state(stepped, entries), _verified(lm, cache, block, keep)) for keep, entries in snapshots.items())
    assert served


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_a_verify_block_runs_its_rows_together_and_matches_one_token_decode_steps(monkeypatch, bits):
    import mlx.nn as nn
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference, matmul, nax
    model, ids = _load(MODEL)
    lm = model.language_model
    nn.quantize(lm, group_size = 64, bits = bits)
    cache = make_prompt_cache(lm)
    mx.eval(lm(mx.array([ids[0][:24]]), cache = cache).logits)
    block, calls = mx.array([ids[0][24:35]]), []
    kernel = matmul.qmv_rows
    kind = lambda inputs = None, staged = False: "prepared" if inputs is not None else "staged" if staged else "inline"
    monkeypatch.setattr(matmul, "qmv_rows", lambda x, *args: calls.append((*x.shape, kind(*args[5:]))) or kernel(x, *args))
    matmul.compile_qmv_rows.cache_clear()
    monkeypatch.setattr(inference, "_QMV_ROWS_LAYOUTS", {})
    steps, snapshots, decoded = _clone(cache), {0: cache}, []
    for t in range(block.shape[1]):
        decoded.append(lm(block[:, t : t + 1], cache = steps, **_captured(lm)))
        if t + 1 in (1, 6, 11):
            snapshots[t + 1] = _clone(steps)
    stepped = SimpleNamespace(logits = mx.concatenate([out.logits for out in decoded], axis = 1), hidden_states = [mx.concatenate(parts, axis = 1) for parts in zip(*(out.hidden_states for out in decoded))])
    projections = [p for _, p in lm.named_modules() if isinstance(p, nn.QuantizedLinear)]
    model.generate, model._unsloth_speculates = lambda *args, **kwargs: None, True  # marked as building a drafter does
    inference.warm_inference(model)
    with inference.exact_speculative_verify(model):
        step = 512 if bits in (4, 5) else 256
        assert {M for M, K, _ in calls if K == step} == set(range(1, 17))
        supported, support = [], matmul.qmv_rows_supported
        monkeypatch.setattr(matmul, "qmv_rows_supported", lambda *args: supported.append(args) or support(*args))
        calls.clear()
        assert all(_same(_state(stepped, entries), _verified(lm, cache, block, keep)) for keep, entries in snapshots.items())
        staged = bits == 5 and not inference._verify_nax_gpu()
        assert {(M, launched) for M, K, launched in calls} == ({(11, "staged")} if staged else {(5, "inline"), (6, "inline")})
        _verified(lm, cache, block[:, :5], 0)
        assert (5, lm.args.hidden_size, "staged" if staged else "inline") in calls and not supported
        probe, recorded = nax.kernel_probe_passed, matmul.qmv_rows  # replaced scales settle again, natively if these fail
        fresh = lambda: [setattr(p, "scales", mx.array(p.scales)) for p in projections]
        for failed in ((nax, "kernel_probe_passed", lambda key, *args: not key.startswith(matmul.QMV_ROWS_PROBE_KEY) and probe(key, *args)),
                       (matmul, "qmv_rows", lambda x, *args: recorded(x, *args) + (kind(*args[5:]) == "staged"))):
            with monkeypatch.context() as patch:
                patch.setattr(inference, "_QMV_ROWS_LAYOUTS", {})
                patch.setattr(*failed)
                fresh()
                inference._warm_qmv_rows(model)
                calls.clear()
                _verified(lm, cache, block, 0)
                assert not calls and all(vars(p)["_unsloth_qmv_rows"][2] is None for p in projections)
        fresh()  # without a warm-up the first block settles them, unless the kill switch is set
        count, checked = len(calls), len(supported)
        monkeypatch.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "0")
        inference.warm_inference(model)
        _verified(lm, cache, block, 0)
        assert len(calls) == count and len(supported) == checked
        monkeypatch.delenv("UNSLOTH_MLX_VERIFY_QMV_ROWS")
        _verified(lm, cache, block, 0)
        assert len(calls) > count



@pytest.mark.parametrize("mode,group_size,bits", [("mxfp4", 32, 4), ("nvfp4", 16, 4), ("mxfp8", 32, 8)])
@pytest.mark.parametrize("tensor", [False, True])
def test_fp_verify_rows_match_native_and_keep_groups(monkeypatch, mode, group_size, bits, tensor):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, matmul, nax

    k = 4096 if group_size == 16 else 8192
    mx.random.seed(12)
    monkeypatch.setattr(nax, "nax_available", lambda: tensor)
    code_bytes = 4 << 20
    projections = tuple(nn.QuantizedLinear(k, n, bias = i == 1, group_size = group_size, bits = bits, mode = mode).eval()
                        for i, n in enumerate((code_bytes // (k * bits // 8) - 16, 16)))
    for p in projections:
        p.set_dtype(mx.bfloat16)
    a, b = projections
    a.scales = mx.full(a.scales.shape, 0x60 if group_size == 16 else 132, mx.uint8)
    b.weight, b.scales = (mx.contiguous(param.T).T for param in (b.weight, b.scales))
    b.bias = mx.linspace(-1, 1, b.bias.size).astype(mx.bfloat16)
    normal = mx.random.normal((1, 6, k), key = mx.random.key(45)).astype(mx.bfloat16)
    # Finite BF16 normals at the FP32 product underflow boundary.
    tiny = mx.random.randint(0x80, 0x140, (1, 2, k), mx.uint16, key = mx.random.key(30)).view(mx.bfloat16)
    hidden = mx.concatenate([normal, tiny], axis = 1)
    launch = matmul._fp_qmv_rows_launch
    seen = []

    def tracked(*args):
        fn = launch(*args)
        def run(*, inputs):
            seen.append((fn.keywords["grid"], inputs))
            return fn(inputs = inputs)
        return run
    monkeypatch.setattr(matmul, "_fp_qmv_rows_launch", tracked)
    monkeypatch.setattr(inference._VERIFY_STATE, "serving", True, raising = False)
    fallback = object()
    project = lambda ps, x: inference._verify_projection_rows(lambda: fallback, ps, x)
    interleaved = mx.stack([hidden, -hidden], axis = -1).reshape(1, 8, -1)
    for width in range(2, 9):
        x = interleaved[:, :width, ::2] if width == 7 else hidden[:, :width]
        if width == 8:
            x = mx.stack([hidden[:, :4], -hidden[:, :4], hidden[:, 4:]]).reshape(3, 4, k)[::2]
        seen.clear()
        got = project(projections, x)
        assert len(seen) == (2 if tensor else 1)
        assert [grid[2] for grid, _ in seen] == ([1, 1] if tensor else [2 if width >= 7 else 1])
        payload = [a for _, inputs in seen for a in inputs[1:]]
        assert all(a is b for a, b in zip(payload, (a for p in projections for a in (p.weight, p.scales)), strict = True))
        for p, y in zip(projections, got, strict = True):
            expected = mx.concatenate([p(row[None]) for row in x.reshape(-1, k)], axis = 0).reshape(y.shape)
            assert mx.array_equal(y.view(mx.uint16), expected.view(mx.uint16)).item()
    seen.clear()
    assert project((a,), hidden[:, :7]) is fallback and not seen
    assert project(projections, hidden.astype(mx.float16)) is fallback and not seen
    with mx.stream(mx.cpu):
        assert project(projections, hidden) is fallback and not seen
    with monkeypatch.context() as patch:
        patch.setattr(inference._VERIFY_STATE, "plain_decode", True, raising = False)
        assert project(projections, hidden) is fallback and not seen
    if not tensor:
        mode2, bits2 = ("mxfp8", 8) if bits == 4 else ("mxfp4", 4)
        other = nn.QuantizedLinear(k, 16, bias = False, group_size = 32, bits = bits2, mode = mode2).eval()
        assert project((*projections, other), hidden) is fallback and not seen
    b.train()
    assert project((a, b, a), hidden) is fallback and not seen
    b.eval()
    scales = b.scales
    b.scales = scales[:, :-1]
    assert project(projections, hidden) is fallback and not seen
    b.scales, a.weight = scales, mx.zeros_like(a.weight)
    assert mx.all(project(projections, hidden)[0] == 0).item()
    monkeypatch.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "0")
    assert project(projections, hidden) is fallback


@pytest.mark.parametrize("helper", ["dequantize_scale", "dequantize_fp8_scale"])
def test_nvfp4_verify_rows_do_not_contract(monkeypatch, helper):
    from unsloth_zoo.mlx import inference, matmul

    inline = inference._inline

    def with_helper(path, *args):
        text = inline(path, *args)
        if path.endswith("/fp_quantized.h"):
            return text.replace("dequantize_fp8_scale", helper).replace("dequantize_scale", helper)
        return text

    monkeypatch.setattr(inference, "_inline", with_helper)
    k, n = 1024, 16
    x = mx.array([1, 2**-23] + [0] * 510 + [-1, -2**-23] + [0] * 510, dtype = mx.bfloat16)
    x = x + (mx.arange(8, dtype = mx.bfloat16)[:, None] * (mx.arange(k) == 16))[None]
    w = mx.full((n, k // 8), 0x22222222, mx.uint32)
    scales = mx.full((n, k // 16), 0x39, mx.uint8)
    y, = matmul.fp_qmv_rows(x, ((w, scales),), 16, 4, inference._fp_qmv_header.__wrapped__(), tiled = True)
    ref = mx.concatenate([mx.quantized_matmul(row[None], w, scales, transpose = True, group_size = 16, bits = 4,
                                              mode = "nvfp4") for row in x[0]])[None]
    assert mx.all(ref[:, 0] == 0).item() and mx.all(ref[:, 1:] != 0).item()
    assert mx.array_equal(y.view(mx.uint16), ref.view(mx.uint16)).item()


def test_each_verify_rows_kernel_has_its_own_probe_building_only_that_kernel(monkeypatch):
    import itertools
    from unsloth_zoo.mlx import matmul
    probed = []
    monkeypatch.setattr(matmul, "_probe_qmv_rows", lambda *kernel: probed.append(kernel))
    kernels = list(itertools.product((mx.bfloat16, mx.float16), (32, 64, 128), (2, 3, 4, 5, 6, 8)))
    keys = set()
    for kernel in kernels:
        key, function = matmul.qmv_rows_probe(*kernel)
        keys.add(key)
        getattr(matmul, function)()
        assert key.startswith(matmul.QMV_ROWS_PROBE_KEY + ":") and probed[-1] == kernel
    assert len(keys) == len(kernels) == len(probed)
    for name in ("probe_qmv_rows_bfloat16_64_7", "probe_qmv_rows_float32_64_4", "probe_qmv_rows_float16_48_4"):
        with pytest.raises(AttributeError):
            getattr(matmul, name)


def test_verify_rows_serve_only_projections_whose_one_row_call_is_stock(monkeypatch):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, matmul
    monkeypatch.setattr(inference, "_QMV_ROWS_LAYOUTS", {})
    assert [matmul.qmv_rows_plan(n, 2, True)[1] for n in (11, 12)] == ["inline", "staged"]
    assert matmul.qmv_rows_plan(8, 4, False) == (8, "inline")
    supported, support = [], matmul.qmv_rows_supported
    monkeypatch.setattr(matmul, "qmv_rows_supported", lambda *args: supported.append(args) or support(*args))
    linear = nn.Linear(512, 64, bias = False)
    linear.set_dtype(mx.bfloat16)
    p = nn.QuantizedLinear.from_linear(linear, group_size = 64, bits = 4)
    assert inference._qmv_rows_kernel(p) == (mx.bfloat16, 64, 4) and len(supported) == 1
    # A wrapper zoo installs during generation, stock on one row, keeps the load-time verdict.
    stock_call = lambda self, x: nn.QuantizedLinear.__call__(self, x)
    monkeypatch.setattr(inference, "_ONE_ROW_STOCK_CALLS", {stock_call})
    p.__class__ = type("Wrapped", (nn.QuantizedLinear,), {"__call__": stock_call})
    assert inference._qmv_rows_kernel(p) == (mx.bfloat16, 64, 4) and len(supported) == 1
    p.__class__ = type("Scaled", (nn.QuantizedLinear,), {"__call__": lambda self, x: nn.QuantizedLinear.__call__(self, x) * 2})
    assert inference._qmv_rows_kernel(p) is None
    p.__class__ = nn.QuantizedLinear
    assert inference._qmv_rows_kernel(p) == (mx.bfloat16, 64, 4)
    # Nor is the stock call bypassed once rebound, until the MLX body is back.
    linear_call = nn.QuantizedLinear.__call__
    monkeypatch.setattr(nn.QuantizedLinear, "__call__", lambda self, x: linear_call(self, x) * 2)
    assert inference._qmv_rows_kernel(p) is None
    monkeypatch.setattr(nn.QuantizedLinear, "__call__", linear_call)
    assert inference._qmv_rows_kernel(p) == (mx.bfloat16, 64, 4)


@pytest.mark.parametrize("mixed", [False, True])
def test_row_invariant_lane_projections_are_opt_in_run_decode_and_verify_and_restore(qwen_4bit, monkeypatch, mixed):
    import copy
    import mlx.nn as nn
    from mlx_vlm.models.qwen3_5 import language, speculative_verifier
    from unsloth_zoo.mlx import attention, inference, matmul
    from unsloth_zoo.mlx.generate import SamplingParams, generation_mode
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    (model, ids, cache), rows, kernel = qwen_4bit, [], matmul.lane_qmm
    invariant = lambda: any(type(m).__name__.startswith("_Invariant") for _, m in model.named_modules())
    held = lambda name: [m for _, m in model.named_modules() if name in vars(m)]
    quantized = lambda: [m for _, m in model.named_modules() if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding))]
    verifier, native = language._EXACT_SPECULATIVE_VERIFIER, speculative_verifier.Qwen3_5BatchInvariantForward
    unscoped, block = copy.copy(model.language_model), mx.array([ids[0][24:36]])
    monkeypatch.setattr(matmul, "lane_qmm", lambda *args, **kwargs: rows.append((len(args[0]), args[1].shape[0])) or kernel(*args, **kwargs))
    if mixed:   # Projections as wide as `in_proj_z` stay native, so the GDN input group mixes lane and native.
        z = next(m.weight.shape[0] for name, m in model.language_model.named_modules() if name.endswith("in_proj_z"))
        supported = matmul.lane_qmm_supported
        monkeypatch.setattr(matmul, "lane_qmm_supported", lambda N, *args: N != z and supported(N, *args))
    monkeypatch.setattr(inference, "_LANE_LOW_ROWS", 0)
    monkeypatch.delenv("UNSLOTH_MLX_FAST_VERIFY", raising = False)
    with generation_mode(model):
        assert "_unsloth_lane_verify_native" not in vars(type(verifier)) and not inference.fast_verify_enabled(model)
    with monkeypatch.context() as patch:
        [patch.setenv(*switch) for switch in (("UNSLOTH_MLX_FAST_VERIFY", "1"), ("UNSLOTH_MLX_LANE_QMM", "0"))]
        with generation_mode(model, call = ("batch", "speculative")):
            assert "_unsloth_lane_verify_native" not in vars(type(verifier)) and not inference.fast_verify_enabled(model)
            assert not invariant()
            assert len(held("_unsloth_singleton_scopes")) == len(quantized())
    with monkeypatch.context() as patch:
        patch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
        patch.setattr(inference.nax, "kernel_probe_passed", lambda *args: False)
        with generation_mode(model, call = ("batch", "speculative")):
            assert not held("_unsloth_lane_qmm") and len(held("_unsloth_singleton_scopes")) == len(quantized())
    with inference.row_invariant_lane_projections(model):
        assert type(verifier)._unsloth_lane_verify_native is native
        with inference.exact_speculative_verify(model):
            assert type(verifier)._unsloth_lane_verify_native._unsloth_verify_native is native
        assert type(verifier)._unsloth_lane_verify_native is native
    assert type(verifier) is native
    with inference.row_invariant_attention(model):
        assert invariant() == attention.invariant_attention_available()
    with monkeypatch.context() as patch:
        patch.setattr(native, "_linear", lambda self, *args: None)
        with inference.row_invariant_attention(model):
            assert not invariant()
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    assert inference.fast_verify_enabled(model) and not inference.fast_verify_enabled(object())
    with generation_mode(model, call = ("batch", "speculative")):
        # A batch decodes row by row: on the kernel, or one row at a time where a projection stays native.
        assert held("_unsloth_lane_qmm") and bool(held("_unsloth_singleton_scopes")) == mixed
        assert all(("_unsloth_lane_qmm" in vars(m)) != ("_unsloth_singleton_scopes" in vars(m)) for m in quantized())
        # Layered over the exact scope's verifier, which keeps serving what lane does not cover.
        with inference.exact_speculative_verify(model):
            pass
        with monkeypatch.context() as patch:
            patch.setattr(native, "_linear", lambda self, *args: None)
            with inference.row_invariant_lane_projections(model):
                pass
        assert type(verifier)._unsloth_lane_verify_native._unsloth_verify_native is native
        head = model.language_model.model.layers[0].mlp.down_proj   # an untied head's stand-in: its fused head is declined
        assert native.can_quantized_head(verifier, head) and not verifier.can_quantized_head(head)
        x = mx.ones((1, 1, head.weight.shape[1] * 32 // head.bits), mx.bfloat16)
        assert verifier.quantized_argmax(head, x) is None and verifier.quantized_linear(head, x) is None
        _verified(unscoped, cache, block, 0)
        # Outside the scope, only one-row calls of the shared modules take the kernel.
        assert rows and all(m == 1 for m, _ in rows)
        rows.clear()
        speculative, drafted, _ = _run(model, [ids[0], ids[1]], 96, _rounds_only(), SamplingParams())
        assert speculative == [_solo(model, prompt, 96, SamplingParams()) for prompt in ids[:2]]
    assert drafted[0][1] > 0 and {1, 2} <= {m for m, _ in rows}
    # Projections back to hidden size verify alone, input groups together: both take the kernel.
    assert model.language_model.args.hidden_size in {n for _, n in rows} and len({n for _, n in rows}) > 1
    assert type(verifier) is native
    assert not any(k.startswith("_unsloth_lane") for _, m in model.named_modules() for k in m.__dict__)
    assert not any(type(m).__name__.startswith("_Lane") for _, m in model.named_modules())


def test_lane_projections_serve_a_family_with_no_exact_verifier(qwen_4bit, monkeypatch):
    import mlx.nn as nn
    from mlx_vlm.models.qwen3_5 import language, speculative_verifier
    from unsloth_zoo.mlx import inference, matmul
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    (model, ids, cache), rows, kernel = qwen_4bit, [], matmul.lane_qmm
    verifier, native = language._EXACT_SPECULATIVE_VERIFIER, speculative_verifier.Qwen3_5BatchInvariantForward
    monkeypatch.setattr(inference, "SPECULATIVE_FAMILIES", {})
    monkeypatch.setattr(inference, "LANE_FAMILIES", {"qwen3_5": language.__name__})
    monkeypatch.setattr(inference, "_LANE_LOW_ROWS", 0)
    monkeypatch.setattr(matmul, "lane_qmm", lambda *args, **kwargs: rows.append(args[1].shape[0]) or kernel(*args, **kwargs))
    head = model.language_model.model.layers[0].mlp.down_proj
    x = mx.ones((1, 2, head.weight.shape[1] * 32 // head.bits), mx.bfloat16)
    expected = head(x)
    assert inference.fast_verify_covers(model) and inference.fast_verify_available(model)
    with inference.row_invariant_lane_projections(model):
        assert type(verifier) is native and "_unsloth_lane_bindings" not in vars(verifier)
        assert head.__dict__.get("_unsloth_lane_qmm") and type(head).__name__.startswith("_Lane")
        y = head(x)
    assert rows == [head.weight.shape[0]] and mx.allclose(y, expected, atol = 1e-2).item()
    assert type(head) is nn.QuantizedLinear and type(verifier) is native
    assert not any(k.startswith("_unsloth_lane") for _, m in model.named_modules() for k in m.__dict__)
    monkeypatch.setattr(inference, "LANE_FAMILIES", {})
    assert not inference.fast_verify_covers(model)


@pytest.fixture(scope = "module")
def inkling2():
    """Looped Inkling 2: only a loop passes speculative_verify to its expert layers."""
    import mlx.nn as nn
    from mlx.utils import tree_map
    language = pytest.importorskip("mlx_vlm.models.inkling2.language", reason = "mlx-vlm < 0.8.1 has no Inkling 2")
    from mlx_vlm.models.inkling2.config import TextConfig
    lm = language.LanguageModel(TextConfig.from_dict(dict(
        hidden_size = 256, num_hidden_layers = 6, vocab_size = 512, unpadded_vocab_size = 512, num_attention_heads = 4,
        num_key_value_heads = 2, head_dim = 64, swa_num_attention_heads = 4, swa_num_key_value_heads = 2, swa_head_dim = 64,
        sliding_window_size = 16, intermediate_size = 128, n_routed_experts = 8, num_experts_per_tok = 2,
        n_layers_per_attn_res_block = 2, d_rel = 16, rel_extent = 64, log_scaling_n_floor = None,
        loop_config = dict(core_start = 2, core_end = 4, num_passes = 2, gate_rank = 8))))
    lm.update(tree_map(lambda a: mx.random.normal(a.shape, key = mx.random.key(a.size)) * 0.05
                       if mx.issubdtype(a.dtype, mx.floating) and not mx.any(a).item() else a, lm.parameters()))
    lm.set_dtype(mx.bfloat16)
    # As Inkling-2-Mini-oQ4e: NVFP4 experts (grouped kernel takes no other 4-bit mode), else 8-bit affine.
    nn.quantize(lm, class_predicate = lambda path, module: hasattr(module, "to_quantized") and module.weight.shape[-1] % 64 == 0 and (
        dict(group_size = 16, bits = 4, mode = "nvfp4") if "switch_mlp" in path else dict(group_size = 64, bits = 8, mode = "affine")))
    lm.eval()
    mx.eval(lm.parameters())
    return SimpleNamespace(language_model = lm), [[(7 * i + 3) % 40 + 2 for i in range(48)]]


def test_inkling2_verifies_on_its_grouped_expert_kernel_and_commits_like_verify_forward(inkling2, monkeypatch):
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.models.inkling2 import grouped_experts
    from unsloth_zoo.mlx.speculative import SpeculativeEngine
    (model, ids), lm, hits = inkling2, inkling2[0].language_model, []
    grouped = grouped_experts.grouped_expert_projections
    monkeypatch.setattr(grouped_experts, "grouped_expert_projections", lambda *a: hits.append(grouped(*a) is not None) or grouped(*a))
    prompt = mx.array([ids[0]])
    for length, accepted in [(2, 1), (5, 2), (8, 0), (8, 7), (9, 4)]:
        engines, offsets = [], []
        for marked in (True, False):
            engine = SpeculativeEngine(model, _rounds_only())
            assert engine._marked_rows == 8
            engine._marked_rows *= marked
            engine.cache = make_prompt_cache(lm)
            mx.eval(lm(prompt, cache = engine.cache).logits)
            engines.append(engine)
        hits.clear()
        block = mx.array([[(13 * i + 1) % 500 + 2 for i in range(length)]])
        (marked, _, opened), (chunked, _, transaction) = (engine._verify(block) for engine in engines)
        assert any(hits) == (length <= 8), (length, hits)
        assert mx.abs(marked - chunked).max().item() < 0.25, (length, mx.abs(marked - chunked).max().item())
        nexts = []
        for engine, state in zip(engines, (opened, transaction)):
            lm.rollback_speculative_cache(engine.cache, state, accepted, length)
            offsets.append(engine.cache[0][0].offset)
            nexts.append(lm(mx.array([[9]]), cache = engine.cache).logits)
        assert offsets == [prompt.shape[1] + accepted + 1] * 2
        assert mx.abs(nexts[0] - nexts[1]).max().item() < 0.25


@pytest.mark.parametrize("low", [0, 4])
def test_row_invariant_lane_projections_verify_rows_equal_one_token_decoding(qwen_4bit, monkeypatch, low):
    from unsloth_zoo.mlx import inference, matmul
    from unsloth_zoo.mlx.generate import generation_mode
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    (model, ids, cache), heads, kernel = qwen_4bit, [], matmul.lane_qmm
    lm = model.language_model
    monkeypatch.setattr(matmul, "lane_qmm", lambda *args, **kwargs: (args[1].shape[0] == lm.args.vocab_size and heads.append(len(args[0]))) or kernel(*args, **kwargs))
    rows, qmv_rows = [], matmul.qmv_rows
    monkeypatch.setattr(matmul, "qmv_rows", lambda x, *args, **kwargs: rows.append(len(x)) or qmv_rows(x, *args, **kwargs))
    monkeypatch.setattr(inference, "_LANE_LOW_ROWS", low)
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    with generation_mode(model, call = ("batch", "speculative")):
        for width in (1, 3, 4, 5, 12):   # the tied head read once per block, not once per row
            block, run, step, heads[:], rows[:] = mx.array([ids[0][24:24 + width]]), _clone(cache), _clone(cache), [], []
            out = lm(block, cache = run, speculative_verify = True, capture_layer_ids = [])
            out.gdn_states.abort()
            assert heads == ([width] if width > low else []) and bool(rows) == (1 < width <= low), width
            if not low or width <= low:
                decoded = mx.concatenate([lm(block[:, i:i + 1], cache = step).logits for i in range(width)], axis = 1)
                assert mx.array_equal(out.logits.view(mx.uint16), decoded.view(mx.uint16)).item(), width


@pytest.mark.parametrize("opt_in", ["1", "0"])
def test_verify_rows_equal_one_token_decoding_where_decode_attention_changes_kernel(qwen_4bit, opt_in, monkeypatch):
    from mlx_vlm.models.cache import ArraysCache, BatchKVCache, KVCache, RotatingKVCache, make_prompt_cache
    from unsloth_zoo.mlx import attention, inference, matmul
    from unsloth_zoo.mlx.generate import generation_mode
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    (model, _, _), tokens = qwen_4bit, (qwen_4bit[1][0] * 80)[:4100]
    lm = model.language_model
    batched = lambda: [ArraysCache(size = 2) if layer.is_linear else BatchKVCache([0]) for layer in lm.model.layers]
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", opt_in)
    monkeypatch.setattr(inference, "_LANE_LOW_ROWS", 0)
    invariant, kernel, widths = opt_in == "1" and attention.invariant_attention_available(), attention.invariant_attention, []
    monkeypatch.setattr(attention, "invariant_attention", lambda q, *a: widths.append(q.shape[2]) or kernel(q, *a))
    with generation_mode(model, call = ("batch", "speculative")):
        # Rows straddle MLX's decode attention kernel changes; a batch cache's blocks carry a mask array.
        for prefix, make in [(1018, make_prompt_cache)] + [(prefix, make) for prefix in (1022, 4090)
                                                           for make in (make_prompt_cache, lambda lm: batched())]:
            cache = make(lm)
            mx.eval(lm(mx.array([tokens[:prefix]]), cache = cache).logits)
            for width in (2, 5, 8):
                block, run, step = mx.array([tokens[prefix:prefix + width]]), _clone(cache), _clone(cache)
                out = lm(block, cache = run, speculative_verify = True, capture_layer_ids = [])
                out.gdn_states.abort()
                decoded = mx.concatenate([lm(block[:, i:i + 1], cache = step).logits for i in range(width)], axis = 1)
                assert mx.array_equal(out.logits.view(mx.uint16), decoded.view(mx.uint16)).item(), (prefix, width)
        layers = sum(not layer.is_linear for layer in lm.model.layers)
        assert sorted(widths) == (sorted(([1] * 75 + [2, 5, 8] * 5) * layers) if invariant else []), widths[:9]
        if invariant:
            caches, lengths = [make_prompt_cache(lm) for _ in range(2)], (1018, 1030)
            for cache, n in zip(caches, lengths):
                mx.eval(lm(mx.array([tokens[:n]]), cache = cache).logits)
            alone = mx.concatenate([lm(mx.array([[tokens[n]]]), cache = _clone(c)).logits for c, n in zip(caches, lengths)])
            both = lm(mx.array([[tokens[n]] for n in lengths]), cache = [type(a).merge([a, b]) for a, b in zip(*caches)]).logits
            assert mx.array_equal(both.view(mx.uint16), alone.view(mx.uint16)).item()
        # A pair with a sliding window's 2-D mask keeps mlx-vlm's two-row call, which applies it.
        exact, routed = inference._exact_attention, []
        monkeypatch.setattr(inference, "_exact_attention", lambda q, *a, **kw: routed.append(q.shape[2]) or exact(q, *a, **kw))
        for window in (None, 64):
            routed[:] = []
            cache = [ArraysCache(size = 2) if layer.is_linear else RotatingKVCache(window) if window else KVCache()
                     for layer in lm.model.layers]
            mx.eval(lm(mx.array([tokens[:80]]), cache = cache).logits)
            lm(mx.array([tokens[80:82]]), cache = cache, speculative_verify = True, capture_layer_ids = []).gdn_states.abort()
            assert routed == ([] if window or invariant else [2] * layers), window
    assert not any(type(m).__name__.startswith("_Invariant") or "_unsloth_invariant_attention" in m.__dict__
                   for _, m in model.named_modules())


@pytest.mark.parametrize("heads, dim", [((24, 4), 256), ((16, 2), 256), ((16, 4), 256), ((16, 2), 128), ((8, 4), 128)])
def test_a_verify_block_row_has_its_one_row_sdpa_bits_where_the_vector_kernel_changes(heads, dim, monkeypatch):
    from unsloth_zoo.mlx import inference
    scale, fused = dim ** -0.5, mx.fast.scaled_dot_product_attention
    k, v = (mx.random.normal((1, heads[1], 16400, dim), key = mx.random.key(i)).astype(mx.bfloat16) for i in range(2))
    monkeypatch.setattr(inference._VERIFY_STATE, "serving", True, raising = False)
    monkeypatch.setattr(inference, "_gpu_class", lambda: "unmodelled")
    [monkeypatch.setattr(inference, f, __import__("functools").lru_cache(getattr(inference, f).__wrapped__)) for f in ("_causal_chunks", "_causal_rows_blocks")]
    monkeypatch.setattr(inference, "_VERIFY_VERDICTS", {})
    one_row = lambda q, last: mx.concatenate([fused(q[:, :, i:i + 1], k[:, :, : last - q.shape[2] + i + 1], v[:, :, : last - q.shape[2] + i + 1], scale = scale) for i in range(q.shape[2])], axis = 2)
    # Blocks end around 1024, 4096, 8192 and 16384 keys, where some GPU's vector SDPA launch changes.
    lasts = (1021, 1023, 1024, 1025, 1030, 2000, 4094, 4097, 5000, 8190, 8193, 8200, 16383, 16386)
    for last in lasts[::-1] + lasts:
        for width in (2, 3, 5, 8):
            q = mx.random.normal((1, heads[0], width, dim), key = mx.random.key(last + width)).astype(mx.bfloat16)
            out = inference._native_causal_attention(q, k[:, :, :last], v[:, :, :last], scale, None, None, lambda: one_row(q, last))
            assert mx.array_equal(out.view(mx.uint16), one_row(q, last).view(mx.uint16)).item(), (last, width)
    # An unmodelled chunk-boundary change; wider blocks run as chunks, unchecked in Fast Verify's lane scope.
    monkeypatch.setattr(inference, "_VERIFY_VERDICTS", {})
    monkeypatch.setattr(inference, "_exact_attention_kernels", lambda: None)
    for last, width in ((last, width) for last in (8195, 8196, 8197) * 2 for width in (8, 24)):
        q = mx.random.normal((1, heads[0], width, dim), key = mx.random.key(last)).astype(mx.bfloat16)
        out = inference._native_causal_attention(q, k[:, :, :last], v[:, :, :last], scale, None, None, lambda: one_row(q, last))
        assert mx.array_equal(out.view(mx.uint16), one_row(q, last).view(mx.uint16)).item(), (last, width)
    monkeypatch.setattr(inference._VERIFY_STATE, "lane", True, raising = False)
    out = inference._native_causal_attention(q, k[:, :, :last], v[:, :, :last], scale, None, None, None)
    assert mx.allclose(out.astype(mx.float32), one_row(q, last).astype(mx.float32), atol = 1e-2).item()


# Preorder, row 0 the anchor: a depth-5 main path with branches at depths 1 to 3.
TREE_PARENTS = [-1, 0, 1, 2, 3, 4, 2, 1, 0, 8]
# Best-first take order: every prefix is a tree, and a child may come long after its parent.
TAKEN_PARENTS = [-1, 0, 1, 0, 2, 3, 1, 4, 6, 5]


def _tree_block(parents):
    from unsloth_zoo.mlx.inference import TreeBlock
    paths, fork, back, slots = [], [-1] * len(parents), [-1] * len(parents), {}
    for row, parent in enumerate(parents):
        paths.append((paths[parent] if parent >= 0 else []) + [row])
        if row in parents[row + 2:]:
            fork[row] = slots[row] = len(slots)
        if parent >= 0 and parent != row - 1:
            back[row] = slots[parent]
    width = max(map(len, paths))
    return TreeBlock(mx.array([len(path) - 1 for path in paths], mx.int32),
                     mx.array([path + [0] * (width - len(path)) for path in paths], mx.int32),
                     mx.array(fork, mx.int32), mx.array(back, mx.int32)), paths


def _tree_mode(model, monkeypatch, held = True):
    from unsloth_zoo.mlx import attention, inference, matmul
    from unsloth_zoo.mlx.generate import generation_mode
    if not (matmul.lane_qmm_available() and (attention.invariant_attention_available() or not held)):
        pytest.skip("tree verify needs the row-invariant kernels")
    if not held:
        monkeypatch.setattr(attention, "invariant_attention_available", lambda: False)
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    monkeypatch.setattr(inference, "_LANE_LOW_ROWS", 0)
    return generation_mode(model, call = ("batch", "speculative"))


def _tree_verified(lm, cache, tokens, block, size = None, **kwargs):
    from unsloth_zoo.mlx import inference
    with inference.tree_verify(block, size):
        out = lm(mx.array([tokens]), cache = cache, speculative_verify = True, capture_layer_ids = [0], **kwargs)
        assert out.hidden_states[0].shape[1] == out.logits.shape[1]
    mx.eval(out.logits)
    return out.logits[0], out.gdn_states


def _stepped(lm, cache, tokens, **kwargs):
    return [lm(mx.array([[token]]), cache = cache, **kwargs).logits[0, -1] for token in tokens]


def _bits(x, y):
    return x.shape == y.shape and mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item()


def _chain_verified(lm, cache, tokens):
    out = lm(mx.array([tokens]), cache = _clone(cache), speculative_verify = True, capture_layer_ids = [])
    mx.eval(out.logits)
    out.gdn_states.abort()
    return out.logits[0]


def _warm_tree_widths(lm, cache, tokens):
    # A width's fused block runs once its first chain block matched the stock ops.
    for width in {3, 4, 6, 8, 10, 16} | {len(tokens)}:
        _chain_verified(lm, cache, (tokens * 4)[:width])


def _path_row(x, y, exact):
    return _bits(x, y) if exact else mx.argmax(x).item() == mx.argmax(y).item()


@pytest.mark.parametrize("prefix, delta, held", [(24, 0, True), (24, 5, True), (500, 0, True), (1020, 0, True),
                                                 (24, 0, False), (24, 5, False)])
def test_tree_verify_rows_equal_their_paths_one_token_decoding(qwen_4bit, monkeypatch, prefix, delta, held):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    positions = Mock(wraps = inference._tree_position_ids)
    monkeypatch.setattr(inference, "_tree_position_ids", positions)
    model, ids, cache = qwen_4bit
    lm, tokens = model.language_model, ids[1][:len(TREE_PARENTS)]
    rope = dict(rope_deltas = mx.array([[delta]]))
    for name in ("_rope_deltas", "_position_ids"):   # the model keeps a passed rope delta for later prompts
        monkeypatch.setattr(lm, name, getattr(lm, name, None))
    with _tree_mode(model, monkeypatch, held):
        assert held == any(inference._invariant_attention_held(m) for _, m in lm.named_modules()) and lm._unsloth_tree_verify
        if prefix != 24:   # rows on both sides of a key split
            cache = make_prompt_cache(lm)
            mx.eval(lm(mx.array([(ids[0] * 64)[:prefix]]), cache = cache).logits)
            mx.eval([entry.state for entry in cache])
        _warm_tree_widths(lm, cache, tokens)
        block, paths = _tree_block(TREE_PARENTS)
        logits, transaction = _tree_verified(lm, _clone(cache), tokens, block, **rope)
        transaction.abort()
        with inference.tree_verify(block):
            depth, offset, source = positions.call_args.args
            first = positions(depth, offset, source)
            assert positions(depth, offset, source) is first
            assert _bits(positions(depth, offset, first + 9), first[..., :1] + 9 + depth)
            assert inference._tree_mask(block, 30).tolist() == [[True] * 20 + [j in path for j in range(10)] for path in paths]
        for row, path in enumerate(paths):
            decoded = _stepped(lm, _clone(cache), [tokens[i] for i in path], **rope)[-1]
            assert _path_row(logits[row], decoded, held or path == list(range(len(path)))), row
        # The first layer verifies every row before the size is asked; the rest verify the first rows.
        block, paths = _tree_block(TAKEN_PARENTS)
        run, built = _clone(cache), []
        size = lambda: built.append([bool(entry._speculation["records"]) for entry in run[:2]]) or 6
        logits, transaction = _tree_verified(lm, run, tokens, block, size, **rope)
        transaction.abort()
        assert built == [[True, False]] and logits.shape[0] == 6
        for row, path in enumerate(paths[:6]):
            decoded = _stepped(lm, _clone(cache), [tokens[i] for i in path], **rope)[-1]
            assert _path_row(logits[row], decoded, held or path == list(range(len(path)))), row


def test_a_tree_verify_raises_where_a_layer_takes_its_chain_path(qwen_4bit, monkeypatch):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward as forward
    from unsloth_zoo.mlx import inference
    model, ids, cache = qwen_4bit
    lm, tokens, (block, _) = model.language_model, ids[1][:len(TREE_PARENTS)], _tree_block(TREE_PARENTS)
    verify = lambda run: lm(mx.array([tokens]), cache = run, speculative_verify = True, capture_layer_ids = [])
    position_ids, nested = inference._tree_position_ids, []

    def nest(*args):
        if not nested:
            nested.append(run := _clone(cache))
            verify(run).gdn_states.abort()
        return position_ids(*args)
    monkeypatch.setattr(inference, "_tree_position_ids", nest)
    with _tree_mode(model, monkeypatch, held = False):
        _warm_tree_widths(lm, cache, tokens)
        # Pins keep trees off; a failing fallback after a passing one must leave the caches as they were.
        for name, enabled in (("_attention", False), ("_layer", False), ("_gated_delta", True)):
            native, run = getattr(forward, name), _clone(cache)
            with monkeypatch.context() as patch, inference.tree_verify(block):
                verify(run).gdn_states.abort()
                before = [mx.contiguous(entry.state[-1]) for entry in run]
                patch.setattr(forward, name, functools.wraps(native)(lambda *args: native(*args)))
                with inference.row_invariant_tree_verify(model):
                    assert lm._unsloth_tree_verify == 1 + enabled, name
                if name != "_layer":
                    with pytest.raises(RuntimeError, match = "as a chain"):
                        verify(run)
                    assert all(map(_bits, before, [entry.state[-1] for entry in run])), name


# The last three size a tree in taking order to `sized` rows: a path past the row before it, a prefix, every row.
@pytest.mark.parametrize("path, sized", [([0, 1, 2, 3, 4, 5], 0), ([0, 1, 7], 0), ([0, 8, 9], 0), ([0, 1, 2, 6], 0), ([0], 0),
                                        ([0, 3, 5], 6), ([0, 1], 6), ([0, 1, 2], 3)])
def test_a_committed_tree_path_continues_as_its_decode_folded_or_replayed(qwen_4bit, monkeypatch, path, sized):
    from unsloth_zoo.mlx import inference
    model, ids, cache = qwen_4bit
    lm, first, second = model.language_model, ids[1][:len(TREE_PARENTS)], ids[1][len(TREE_PARENTS):2 * len(TREE_PARENTS)]
    with _tree_mode(model, monkeypatch):
        _warm_tree_widths(lm, cache, first)
        block, paths = _tree_block(TAKEN_PARENTS if sized else TREE_PARENTS)
        size, last = (lambda: sized) if sized else None, paths[sized - 1 if sized else 6]
        decoded = _clone(cache)
        _stepped(lm, decoded, [first[i] for i in path])
        folded, kept = _clone(cache), _clone(cache)
        for run in (folded, kept):
            _, transaction = _tree_verified(lm, run, first, block, size)
            inference.tree_commit(transaction, run, path)
        # The next tree folds the retained path in reading its rows in place: each row is that path's continuation.
        logits, transaction = _tree_verified(lm, folded, second, block, size)
        for row, rows in enumerate(paths[:logits.shape[0]]):
            assert _bits(logits[row], _stepped(lm, _clone(decoded), [second[i] for i in rows])[-1]), row
        inference.tree_commit(transaction, folded, last)
        continued = [second[i] for i in last] + second[:1]
        assert _bits(_stepped(lm, folded, second[:1])[0], _stepped(lm, _clone(decoded), continued)[-1])
        # A chain block, and a one-token step, read the same state.
        logits = _chain_verified(lm, kept, second[:4])
        for row, token in enumerate(_stepped(lm, _clone(decoded), second[:4])):
            assert _bits(logits[row], token), row
        assert _bits(_stepped(lm, kept, second[:1])[0], _stepped(lm, decoded, second[:1])[0])
    # The rows above came from reading the retained rows in place, not the replay falling back.
    verdicts = [verdict for key, verdict in inference._VERIFY_GDN_FOLDS.items() if key[-1] is True]
    assert verdicts and all(verdicts)


def test_a_tree_path_off_the_block_prefix_commits_without_copying_a_key_buffer(qwen_4bit, monkeypatch):
    import numpy as np
    from unsloth_zoo.mlx import inference
    model, ids, cache = qwen_4bit
    lm, tokens = model.language_model, ids[1][:len(TREE_PARENTS)]
    address = lambda array: np.array(array.view(mx.uint8), copy = False).__array_interface__["data"][0]
    with _tree_mode(model, monkeypatch):
        _warm_tree_widths(lm, cache, tokens)
        run = _clone(cache)
        _, transaction = _tree_verified(lm, run, tokens, _tree_block(TREE_PARENTS)[0])
        attended = [entry for entry in run if getattr(entry, "keys", None) is not None]
        mx.synchronize()
        buffers = [address(array) for entry in attended for array in (entry.keys, entry.values)]
        inference.tree_commit(transaction, run, [0, 8, 9])
        assert buffers and buffers == [address(array) for entry in attended for array in (entry.keys, entry.values)]


def _flat_selector(vocabulary):
    weight = type("Codebook", (), {"weight": mx.zeros((vocabulary, 32), mx.bfloat16)})
    return SimpleNamespace(hidden_projection = lambda x: x, predecessor_codebook = weight, successor_codebook = weight)


def test_draft_tree_frontier_tracks_ties_and_entries_past_one_simd_group():
    from unsloth_zoo.mlx import inference
    candidates = mx.array([7, 4, 1, *range(10, 23)], mx.uint32)
    hidden = mx.zeros((1, 15, 32), mx.bfloat16)
    calibration = mx.array([[0.0], [1.25]])
    for scores, winner in (([0, 0, 0], None), ([17, 0, 0], 7), ([0, 0, 17], 1), ([17] + [0] * 15, 7)):
        ids = mx.broadcast_to(candidates[:len(scores)], (1, 15, len(scores)))
        unary = mx.broadcast_to(mx.array(scores, mx.bfloat16), ids.shape)
        tree = inference.draft_tree(_flat_selector(64), hidden, mx.array([9], mx.int32), ids, unary, 16, True,
                                    calibration, attention_only = True)
        assert tree.parent.tolist() == [-1] + [i if winner else i // 3 for i in range(15)]
        assert tree.tokens.tolist() == [9] + ([winner] * 15 if winner else [7, 4, 1] * 5)
        if winner:
            # At both normalizations the two small terms survive only if added before the winner.
            assert (tree.logq[1].item() == 0) == (winner == 7)
            assert (tree.score[1].item() == 0) == (winner == 7)


def test_the_tree_builder_grows_best_first_and_lays_rows_out_in_preorder():
    import math
    from unsloth_zoo.mlx import inference
    if mx.default_device() != mx.gpu:
        pytest.skip("metal")
    L, K = 15, 16
    unary = (mx.random.normal((1, L, K), key = mx.random.key(3)) * 2.5).astype(mx.bfloat16)
    ids = (mx.arange(L * K).reshape(1, L, K) % 64).astype(mx.uint32)
    tree = inference.draft_tree(_flat_selector(64), mx.zeros((1, L, 32), mx.bfloat16), mx.array([7], mx.int32), ids, unary, 16)
    tokens, depth, parent = tree.tokens.tolist(), tree.block.depth.tolist(), tree.parent.tolist()
    path, fork, back = tree.block.path.tolist(), tree.block.fork.tolist(), tree.block.back.tolist()
    assert all(not any(row[d + 1:]) for row, d in zip(path, depth))
    assert tokens[0] == 7 and parent[0] == -1 and depth[0] == 0
    lq = (unary[0].astype(mx.float32) - mx.logsumexp(unary[0].astype(mx.float32), axis = -1, keepdims = True)).tolist()
    score = [0.0] * 16
    for row in range(1, 16):
        up = parent[row]
        assert 0 <= up < row and depth[row] == depth[up] + 1
        # Preorder: a row follows its parent's subtree so far, its path is its parent's and itself.
        assert path[row][:depth[row]] == path[up][:depth[up] + 1] and path[row][depth[row]] == row
        j = ids[0, depth[row] - 1].tolist().index(tokens[row])
        score[row] = score[up] + lq[depth[row] - 1][j]
        assert (back[row] >= 0) == (up != row - 1)
        if up != row - 1:
            assert back[row] == fork[up]
    # The taken set is the top 15 of all nodes reachable: no untaken child outranks a taken node.
    worst = min(score[1:])
    for row in range(16):
        d = depth[row]
        if d < L:
            siblings = [r for r in range(16) if parent[r] == row]
            taken = {tokens[r] for r in siblings}
            assert len(taken) == len(siblings) and all(score[x] >= score[y] for x, y in zip(siblings, siblings[1:]))
            for j, token in enumerate(ids[0, d].tolist()):
                if token not in taken:
                    assert score[row] + lq[d][j] <= worst + 1e-4
    assert sorted(tree.rank.tolist()) == list(range(16))
    assert mx.allclose(tree.score, mx.array(score), atol = 1e-3).item()
    assert mx.allclose(tree.logq, mx.array([0.0] + [score[row] - score[parent[row]] for row in range(1, 16)]), atol = 1e-3).item()
    # In taking order the same nodes go out, so a narrower tree is the first rows.
    rank = tree.rank.tolist()
    order = sorted(range(16), key = rank.__getitem__)
    taken = inference.draft_tree(_flat_selector(64), mx.zeros((1, L, 32), mx.bfloat16), mx.array([7], mx.int32), ids, unary, 8,
                                 True)
    parents, block = taken.parent.tolist(), taken.block
    assert taken.rank.tolist() == list(range(8)) and taken.tokens.tolist() == [tokens[row] for row in order[:8]]
    assert parents[1:] == [rank[parent[row]] for row in order[1:8]] and block.depth.tolist() == [depth[row] for row in order[:8]]
    assert mx.array_equal(taken.first(5).tokens, taken.tokens[:5]).item() and taken.first(5).block.path.shape[0] == 5
    slots, path, fork, back = [slot for slot in block.fork.tolist() if slot >= 0], *(x.tolist() for x in block[1:])
    assert all(not any(row[d + 1:]) for row, d in zip(path, block.depth.tolist()))
    assert sorted(slots) == list(range(len(slots))) and all((fork[row] >= 0) == (row in parents[row + 2:]) for row in range(8))
    for row in range(1, 8):
        up, d = parents[row], block.depth[row].item()
        assert path[row][:d + 1] == path[up][:d] + [row] and back[row] == (fork[up] if up != row - 1 else -1)
    # Calibrated, a node gains log sigmoid(alpha + beta * logit q) by its depth, capped per parent so siblings sum to at most 1.
    alpha, beta, nodes, frontier = [-1.5, 1.0, 2.0], [1.2, 1.5, 2.0], [(7, -1, 0, 0.0, 0.0)], []
    pred, succ, hidden = mx.zeros((64, 32), mx.bfloat16), mx.zeros((64, 32), mx.bfloat16), mx.zeros((1, L, 32), mx.bfloat16)
    pred[:, 0] = mx.array([(i % 4) - 1.5 for i in range(64)], mx.bfloat16)
    succ[:, 0] = mx.array([((i // 4) % 4) - 1.5 for i in range(64)], mx.bfloat16)
    hidden[:, :, 0] = 1.0
    selector = SimpleNamespace(hidden_projection = lambda x: x, predecessor_codebook = SimpleNamespace(weight = pred),
                               successor_codebook = SimpleNamespace(weight = succ))
    u_f, p_f, s_f, id_l = unary[0].astype(mx.float32).tolist(), pred[:, 0].astype(mx.float32).tolist(), succ[:, 0].astype(mx.float32).tolist(), ids[0].tolist()
    gain = lambda d, logq: -math.log1p(math.exp(-(alpha[min(d, 2)] + beta[min(d, 2)] * math.log(math.exp(logq) / -math.expm1(logq)))))
    while len(nodes) < 10:
        tok, _, d, total, _ = nodes[-1]
        sc = [u_f[d][j] + p_f[tok] * s_f[id_l[d][j]] for j in range(K)]
        top = max(sc)
        lse = top + math.log(sum(math.exp(x - top) for x in sc))
        lqs = [x - lse for x in sc]
        gains = [gain(d, max(min(x, -1e-6), -13.8155)) for x in lqs]
        norm = math.log(max(1.0, sum(math.exp(g) for g in gains)))
        frontier += [(total + gains[j] - norm, id_l[d][j], len(nodes) - 1, d + 1, lqs[j]) for j in range(K)]
        frontier.remove(best := max(frontier))
        nodes.append((best[1], best[2], best[3], best[0], best[4]))
    fitted = inference.draft_tree(selector, hidden, mx.array([7], mx.int32), ids, unary, 10,
                                  True, mx.array([alpha, beta], mx.float32))
    grown = [fitted.tokens, fitted.parent, fitted.block.depth, fitted.score, fitted.logq]
    assert all(mx.allclose(got, mx.array(want), atol = 1e-3).item() for got, want in zip(grown, zip(*nodes)))
    assert fitted.tokens.tolist()[:8] != taken.tokens.tolist() and max(fitted.block.depth.tolist()) > 3
    # The walk stays on its branch: a later row with the next token elsewhere is not it.
    other = inference.DraftTree(mx.array([9, 5, 6, 7, 7]), mx.array([-1, 0, 0, 2, 1]), None, None)
    path, walked = inference.draft_tree_accept(other, mx.array([6, 0, 7, 7, 0]))
    assert path.tolist()[:3] == [0, 2, 3] and walked.tolist() == [2, 3]


def _crafted_tree(drafter, anchor, tokens, rows, context, cache):
    """A best-first tree with the row-after-parent child wrong at the first depth, then right, on `tokens`."""
    from unsloth_zoo.mlx import inference
    selector, K, length = _flat_selector(1 << 18), drafter.model.candidate_selector.top_k, 7
    right = mx.array((tokens + [0] * length)[:length], mx.uint32)[:, None]
    ids = mx.concatenate([right + 1, right, right + 2 + mx.arange(K - 2, dtype = mx.uint32)[None]], axis = 1)[None]
    unary = mx.array([[[2.0, 1.9] + [-30.0] * (K - 2)] + [[9.5, 10.0] + [-30.0] * (K - 2)] * (length - 1)], mx.bfloat16)
    drafter._drafted(anchor, context, cache, length + 1)
    pending = (anchor if isinstance(anchor, mx.array) else mx.array([anchor])).reshape(-1).astype(mx.int32)
    return inference.draft_tree(selector, mx.zeros((1, length, 32), mx.bfloat16), pending, ids, unary, rows, drafter.sized_trees)


def _tree_drafter(model):
    from unsloth_zoo.mlx import speculative as S
    drafter = S._built(S.ContextDrafter, _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2"), model.language_model)
    # A block after one drafted ahead has an empty context, which MLX's norm on this unfused tiny stack cannot evaluate.
    norm, drafter.predraft_rows = drafter.model.hidden_norm, 0   # the crafted lattice needs the reply's position
    drafter.model.hidden_norm = lambda x: norm(x) if x.size else x
    return drafter


def _one_width(rows):
    from unsloth_zoo.mlx import speculative as S
    budget = S.SizedTreeBudget({rows: 1.0})
    budget.yields_to_controller = lambda *_: False
    return budget


def _tree_engine(model, monkeypatch, rows = 6, cycle = (("draft", 4), ("plain", 3), ("draft", 4), ("copy", 4))):
    """A scored engine whose trees hold the target's continuation on a later branch, and the paths it commits."""
    from unsloth_zoo.mlx import inference, speculative as S
    drafter = _tree_drafter(model)
    engine = S.SpeculativeEngine(model, _script(*cycle), drafter, logprobs = True)
    engine.controller.max_depth = drafter.trained_depth   # a controller capped below it keeps its chain
    reference, commits, commit = [], [], inference.tree_commit
    drafter._tree = lambda anchor, context, cache, width, scan = None, **_: _crafted_tree(
        drafter, anchor, reference[engine._rows[0].emitted:], width, context, cache)
    monkeypatch.setattr(inference, "tree_commit", lambda transaction, cache, path: commits.append(path) or commit(transaction, cache, path))
    drafter.tree_budget = _one_width(rows)
    return engine, reference, commits


def _scored_reply(model, ids, engine, n, join = (0, 0), sampling = None, processors = ()):
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx.speculative import EngineRow
    tokens, scores, steps, sampling = {}, {}, 0, sampling or SamplingParams()

    def add(uid, max_tokens):
        shown = processors if uid == 0 else ()
        cache, first, hidden = _prefill(model.language_model, ids[uid], sampling, shown, engine.drafter)
        engine.add(EngineRow(cache = cache, pending = first, prompt = ids[uid], max_tokens = max_tokens, hidden = hidden, uid = uid,
                             sampling = sampling, processors = shown))
        tokens[uid], scores[uid] = [first], []
    add(0, n)
    while 0 in engine.rows:
        steps += 1
        if steps == join[0]:
            add(1, 4 * n)
        if steps == join[1] and 1 in engine.rows:
            engine.remove(1)
        for step in engine.step():
            tokens[step.uid] += step.tokens
            scores[step.uid] += step.logprobs or []
    return tokens[0], scores[0]


def test_int8_prefill_keeps_engine_admission_and_one_token_steps_stock(monkeypatch):
    import mlx.nn as nn
    from mlx_vlm.models import qwen3_5_moe as family
    from unsloth_zoo.mlx import inference, nax, speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams, generation_mode
    if not nax.nax_available():
        pytest.skip("int8 prefill needs NAX")
    args = family.TextConfig.from_dict(dict(model_type = "qwen3_5_moe_text", hidden_size = 1024, vocab_size = 256, intermediate_size = 1024,
                       num_experts = 8, num_experts_per_tok = 2, shared_expert_intermediate_size = 1024, moe_intermediate_size = 1024,
                       num_hidden_layers = 2, full_attention_interval = 2, linear_conv_kernel_dim = 4, rms_norm_eps = 1e-6,
                       num_attention_heads = 8, num_key_value_heads = 2, head_dim = 128, max_position_embeddings = 4096,
                       linear_num_key_heads = 8, linear_num_value_heads = 16, linear_key_head_dim = 64, linear_value_head_dim = 64))
    mx.random.seed(0)
    lm = family.LanguageModel(args, family.ModelConfig(args, family.VisionConfig(), "qwen3_5_moe"))
    lm.set_dtype(mx.bfloat16)
    nn.quantize(lm, bits = 4, group_size = 64)
    launches, kernel = [], nax._int8_qmm
    monkeypatch.setattr(nax, "_int8_qmm", lambda *a, **kw: launches.append(a[0].shape[0]) or kernel(*a, **kw))
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
    sampling = SamplingParams()
    prompts = [[(7 * row + i) % 200 + 20 for i in range(6 + row % 5)] for row in range(40)]

    def run(int8, verify = 0):
        rows = [_prefill(lm.eval(), prompt, sampling) for prompt in prompts]
        replies = {}
        with generation_mode(lm, int8_prefill = int8, call = ("batch", "speculative")):
            engine = S.SpeculativeEngine(lm, _script(("plain", 4)))
            for uid, ((cache, first, _), prompt) in enumerate(zip(rows, prompts)):
                engine.add(S.EngineRow(cache = cache, pending = first, prompt = prompt, max_tokens = 6, uid = uid, sampling = sampling))
                replies[uid] = [first]
            if verify:
                engine._exact = False
                del launches[:]
                mx.eval(engine._verify(mx.array([[row.pending] * verify for row in engine._rows]))[0])
                return len(launches)
            while engine.rows:
                for step in engine.step():
                    replies[step.uid] += step.tokens
        return type(engine.lm), engine._exact, replies

    assert run(True) == run(False) and not launches
    assert run(True, verify = 1) == 0


def test_resident_warmup_restores_both_tree_budgets_and_fits(qwen_4bit, monkeypatch):
    from unsloth_zoo.mlx import speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams

    model, ids, _ = qwen_4bit
    with _tree_mode(model, monkeypatch):
        _warm_tree_widths(model.language_model, _prefill(model.language_model, ids[0], SamplingParams())[0], ids[1][:6])
        engine, _, commits = _tree_engine(model, monkeypatch, cycle = (("draft", 4),))
        drafter = engine.drafter
        drafter.sized_trees = True
        drafter.tree_budget = saved = S._tree_budgets(S.SizedTreeBudget, {6: 1.0})
        monkeypatch.setattr(S.SizedTreeBudget, "yields_to_controller", lambda *_: False)
        original = [drafter.budget_for(sampled) for sampled in (False, True)]
        drafter.tree_budget = warm = copy.deepcopy(saved)
        for temperature in (0.0, 0.0, 0.7):
            commits.clear()
            params = SamplingParams(temperature = temperature, seed = 5)
            active = warm.sampled if temperature else warm
            before = active._rounds
            _scored_reply(model, ids, engine, 16, sampling = params)
            assert commits and active._rounds == active.calibration._rounds == before + len(commits)
        drafter.tree_budget = saved
        for sampled, budget in enumerate(original):
            assert drafter.budget_for(sampled) is budget and budget._rounds == budget.calibration._rounds == 0
            assert not any(budget.samples.values()) and not any(budget.calibration._seen)


def test_a_lone_greedy_row_verifies_draft_trees_and_keeps_its_tokens_and_scores(qwen_4bit, monkeypatch):
    from unsloth_zoo.mlx import speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams
    model, ids, _ = qwen_4bit
    with _tree_mode(model, monkeypatch):
        _warm_tree_widths(model.language_model, _prefill(model.language_model, ids[0], SamplingParams())[0], ids[1][:6])
        expected = _solo(model, ids[0], 72, SamplingParams(), [_presence()])   # history-only: each node sees its own path
        chain, _, _ = _tree_engine(model, monkeypatch)
        chain.drafter.tree_budget = None
        engine, reference, commits = _tree_engine(model, monkeypatch)
        reference += expected
        drafts, draft = [], engine.drafter.draft
        engine.drafter.draft = lambda cache, rows, *args: drafts.append([row.tree_rows for row in rows if row]) or draft(cache, rows, *args)
        replies = [_scored_reply(model, ids, run, 72, join = (6, 12), processors = [_presence()]) for run in (chain, engine)]
    # With a second row in, a row stops drafting trees ahead.
    assert any(len(rows) == 2 for rows in drafts) and not any(sum(rows) for rows in drafts if len(rows) == 2)
    assert replies[0][0] == expected == replies[1][0] and mx.allclose(mx.array(replies[0][1]), mx.array(replies[1][1])).item()
    assert len(commits) >= 4 and any(len(path) >= 3 and path != list(range(len(path))) for path in commits)
    # A sampled row verifies draft trees too, keeping its seeded tokens and scores, and sizes them apart from greedy ones.
    for shown in ([_presence()], []):
        with _tree_mode(model, monkeypatch):
            sample_params = SamplingParams(temperature = 0.5, top_p = 0.95, top_k = 20, seed = 3)
            sampled_expected = _solo(model, ids[0], 32, sample_params, shown)
            sampled, reference, commits = _tree_engine(model, monkeypatch)
            reference += sampled_expected
            sampled.drafter.tree_budget = greedy = S._tree_budgets(S.SizedTreeBudget, {6: 1.0})
            greedy.sampled.yields_to_controller = lambda *_: False
            sampled_chain, _, _ = _tree_engine(model, monkeypatch)
            sampled_chain.drafter.tree_budget = None
            sampled_replies = [_scored_reply(model, ids, run, 32, sampling = sample_params, processors = shown)
                               for run in (sampled_chain, sampled)]
        assert commits and sampled_replies[0][0] == sampled_expected == sampled_replies[1][0]
        assert mx.allclose(mx.array(sampled_replies[0][1]), mx.array(sampled_replies[1][1])).item()
        assert greedy.sampled.calibration._rounds == len(commits) and not greedy.calibration._rounds
    with _tree_mode(model, monkeypatch):   # so does one with a processor that is not history-only
        mixed, _, commits = _tree_engine(model, monkeypatch)
        _scored_reply(model, ids, mixed, 16, processors = [_presence(), _parity()])
    assert not commits
    with _tree_mode(model, monkeypatch):   # and its first round, sized at admission
        first = lambda *shown: S._initial_tree_rows(model, S.DraftController(max_depth = engine.drafter.trained_depth), engine.drafter,
                                                    S.EngineRow(*_prefill(model.language_model, ids[0], SamplingParams())[:2], ids[0], processors = shown))
        assert first(_presence()) > 0 == first(_presence(), _parity())


def test_dspark_drafts_trees_over_its_markov_lattice_and_keeps_its_replies(qwen_4bit, monkeypatch):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams
    model, ids, _ = qwen_4bit
    with _tree_mode(model, monkeypatch):
        drafter = S._built(S.ContextDrafter, _tiny_companion(model, "RadixArk/Qwen3.8-27B-DSpark"), model.language_model)
        dspark, block = drafter.model, drafter.trained_depth + 1
        assert isinstance(drafter._draft, inference._MarkovTreeDrafter) and drafter.tree_widths == (block,)
        context = drafter.features(model.language_model(mx.array([ids[0][:24]]), **drafter.capture))
        anchor, stash, logits = ids[0][24], [], dspark._logits
        monkeypatch.setattr(dspark, "_logits", lambda h: stash.append(logits(h)) or stash[-1])
        for quantized in (False, True):
            mx.random.seed(0)
            markov = type(dspark.markov_head)(dspark.config.vocab_size, 64)
            markov.markov_w1.weight = markov.markov_w1.weight * 64
            markov.set_dtype(mx.bfloat16)   # as checkpoints ship it
            if quantized:
                markov.markov_w1, markov.markov_w2 = nn.QuantizedEmbedding.from_embedding(markov.markov_w1, 64, 4), nn.QuantizedLinear.from_linear(markov.markov_w2, 64, 4)
            dspark.markov_head, dspark.confidence_head = markov, None
            stash.clear()
            chain = dspark.draft_block(anchor, context, dspark.make_cache(), block, lambda x: mx.argmax(x, axis = -1))
            tree = drafter._draft.tree(anchor, context, dspark.make_cache(), block, 16)
            tokens, parents, depths, logq = (a.tolist() for a in (tree.tokens, tree.parent, tree.block.depth, tree.logq))
            first = next((i for i in range(1, 16) if parents[i] != i - 1), 16)
            assert tokens[0] == anchor and first > 2 and tokens[1:first] == chain[0, : first - 1].tolist()
            assert set(tokens[1:]) <= set(tree.seed_tokens.tolist())   # vocabulary ids, not the lattice's slots
            pairs = [(a, b) for a in range(1, 16) for b in range(a + 1, 16) if parents[a] == parents[b]]
            assert any(depths[a] > 1 for a, _ in pairs)
            for a, b in pairs:
                up = parents[a]
                step = markov.apply_step_logits(stash[0][:, depths[a] - 1], mx.array([tokens[up]]))[0].astype(mx.float32)
                # Under the chain's token, exactly DSpark's own step; elsewhere within float32 against its rounding.
                native = depths[up] == 0 or tokens[up] == chain[0, depths[up] - 1].item()
                assert abs((logq[a] - logq[b]) - (step[tokens[a]] - step[tokens[b]]).item()) < (1e-3 if native else 0.05)
        _warm_tree_widths(model.language_model, _prefill(model.language_model, ids[0], SamplingParams())[0], ids[1][:6])
        drafter.predraft_rows, rounds = 0, []
        engine = S.SpeculativeEngine(model, _script(("draft", 4), ("plain", 2)), drafter)
        engine.controller.max_depth = drafter.trained_depth
        drafter.tree_budget = _one_width(block)
        tree_round = engine._tree_round
        monkeypatch.setattr(engine, "_tree_round", lambda *args: rounds.append(1) or tree_round(*args))
        assert _scored_reply(model, ids, engine, 48)[0] == _solo(model, ids[0], 48, SamplingParams()) and rounds
        # Ties go to the lower token as argmax breaks them: an exact tie, and two sums only bf16 rounds level.
        vocab = mx.arange(dspark.config.vocab_size)
        for (base3, base7), (lift3, lift7) in (((1.0, 0.0), (0.0, 1.0)), ((0.0, 3 * 2.0 ** -22), (-16.0, -16.0))):
            markov = type(dspark.markov_head)(dspark.config.vocab_size, 64)
            markov.markov_w1.weight = mx.zeros_like(markov.markov_w1.weight).at[:, 0].add(1.0)
            markov.markov_w2.weight = mx.zeros_like(markov.markov_w2.weight).at[3, 0].add(lift3).at[7, 0].add(lift7)
            markov.set_dtype(mx.bfloat16)
            dspark.markov_head = markov
            base = mx.where(vocab == 3, base3, mx.where(vocab == 7, base7, -30.0)).astype(mx.bfloat16)
            monkeypatch.setattr(dspark, "_logits", lambda h, base = base: base * mx.ones(logits(h).shape, mx.bfloat16))
            chain = dspark.draft_block(anchor, context, dspark.make_cache(), block, lambda x: mx.argmax(x, axis = -1))
            tree = drafter._draft.tree(anchor, context, dspark.make_cache(), block, 16)
            tokens, parents = tree.tokens.tolist(), tree.parent.tolist()
            first = next((i for i in range(1, 16) if parents[i] != i - 1), 16)
            assert set(chain[0].tolist()) == {3} and first > 2 and tokens[1:first] == chain[0, : first - 1].tolist(), (base7, tokens)
    sparse = S._built(S.ContextDrafter, _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2"), model.language_model)
    assert not isinstance(sparse._draft, inference._MarkovTreeDrafter)


def test_an_inkling2_dspark_round_evaluates_only_the_drafts_it_reads(inkling2, tmp_path, monkeypatch):
    from mlx.utils import tree_map
    from unsloth_zoo.mlx import speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams
    dspark = pytest.importorskip("mlx_vlm.speculative.drafters.inkling2_dspark.dspark", reason = "this mlx-vlm has no Inkling 2 DSpark")
    (model, ids), lm = inkling2, inkling2[0].language_model
    mtp = dict(hidden_size = 256, intermediate_size = 128, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2,
               head_dim = 64, markov_rank = 16, max_position_embeddings = 4096, sliding_window_size = 16, rope_theta = 10000.0,
               rms_norm_eps = 1e-6, target_layer_ids = [1, 3, len(lm.model.layer_indices)], local_layer_ids = [0], block_size = 8,
               markov_head_type = "rnn_hidden")
    tiny = dspark.Model(dspark.ModelConfig.from_dict(dict(text_config = {**lm.config.to_dict(), "mtp_config": mtp})))
    tiny.update(tree_map(lambda a: mx.random.normal(a.shape, key = mx.random.key(a.size)) * 0.5, tiny.parameters()))
    tiny.set_dtype(mx.bfloat16)
    drafter, dot = S._built(S.ContextDrafter, tiny, lm), tmp_path / "step.dot"
    assert drafter._stepwise and drafter.trained_depth == 7
    def lazy(a):
        mx.export_to_dot(str(dot), a)
        return "ArgReduce" in dot.read_text(encoding = "utf-8")

    native, drafted, seen = S.ContextDrafter.draft, [], dict(extended = 0, unread = 0)

    def draft(self, cache, rows, depth, target):
        row = rows[0]
        read, steps = row.requested_depth, row.prefetched_steps if row.prefetched is not None else None
        out = native(self, cache, rows, depth, target)
        drafted.append(out.tolist())
        if steps is not None:
            seen["extended"] += depth > read
            seen["unread"] += len(steps) - max(read, depth)
            assert not any(map(lazy, steps[:depth])) and all(map(lazy, steps[max(read, depth):]))
        return out
    monkeypatch.setattr(S.ContextDrafter, "draft", draft)

    def script():
        return _script(("draft", 2), ("draft", 5), ("draft", 3), ("draft", 3))

    reply = _run(model, ids[:1], 40, script(), SamplingParams(), drafter = drafter)[0]
    assert seen["extended"] and seen["unread"]
    stepwise, drafted[:] = list(drafted), []
    drafter._stepwise = False
    whole_reply = _run(model, ids[:1], 40, script(), SamplingParams(), drafter = drafter)[0]
    assert drafted == stepwise and whole_reply == reply

    hidden = _prefill(lm, ids[0], SamplingParams(), drafter = drafter)[2]
    drafter._stepwise, own = True, drafter._draft
    drafter._draft = lambda *args, **kwargs: (own(*args, **kwargs) + 1) % lm.config.vocab_size
    for before_init in (False, True):
        wrapper = drafter
        if before_init:
            tiny.draft_block = drafter._draft
            wrapper = S.ContextDrafter(tiny, lm)
        row, _ = wrapper.start(ids[0], hidden, 7)
        row.requested_depth = 2
        wrapper.prefetch([row])
        whole = row.prefetched[:, :3].tolist()
        assert native(wrapper, [], [row], 3, None).tolist() == whole


def test_tree_and_chain_rounds_commit_on_the_engines_stream(qwen_4bit, monkeypatch):
    from unsloth_zoo.mlx import inference
    from unsloth_zoo.mlx.generate import SamplingParams
    model, ids, _ = qwen_4bit
    with _tree_mode(model, monkeypatch):
        _warm_tree_widths(model.language_model, _prefill(model.language_model, ids[0], SamplingParams())[0], ids[1][:6])
        expected = _solo(model, ids[0], 40, SamplingParams())
        engine, reference, commits = _tree_engine(model, monkeypatch)
        reference += expected
        rounds, streams, run, verify, tree_commit = [], [], engine._round, engine._verify, inference.tree_commit
        with mx.stream(engine._stream):
            ours = mx.default_stream(mx.default_device())   # the thread's stream behind the engine's thread-local one
        on_stream = lambda: streams.append((rounds[-1], mx.default_stream(mx.default_device()) == ours))
        monkeypatch.setattr(inference, "tree_commit", lambda *args: on_stream() or tree_commit(*args))

        def verified(*args):
            logits, hidden, transaction = verify(*args)
            commit = transaction.commit
            transaction.commit = lambda *lengths: on_stream() or commit(*lengths)
            return logits, hidden, transaction
        engine._verify = verified
        engine._round = lambda plan, states: rounds.append(bool(plan.tree)) or run(plan, states)
        reply, _ = _scored_reply(model, ids, engine, 40)
    # Tree rounds with a forked path, and chain rounds, committed; every commit was built on the stream the next verify runs on.
    assert reply == expected and any(path != list(range(len(path))) for path in commits)
    assert {tree for tree, _ in streams} == {True, False} and all(same for _, same in streams)


def test_a_quantized_row_keeps_its_chain_rounds(qwen_4bit, monkeypatch):
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx.speculative import EngineRow, RoundPlan, RowPlan
    model, ids, _ = qwen_4bit
    plan, widths = RoundPlan("round", 4, rows = (RowPlan("draft", 4),)), []
    monkeypatch.setitem(model.language_model.__dict__, "_unsloth_tree_verify", 1)
    for _ in range(2):
        engine, _, _ = _tree_engine(model, monkeypatch)
        engine.controller.max_depth = engine.drafter.trained_depth
        cache, first, hidden = _prefill(model.language_model, ids[0], SamplingParams(), (), engine.drafter)
        engine.add(EngineRow(cache = cache, pending = first, prompt = ids[0], max_tokens = 8, hidden = hidden, uid = 0, sampling = SamplingParams()))
        widths.append(engine._tree_plan(plan, engine._states()).tree)
        _quantized_prefill(monkeypatch)
    assert widths[0] and not widths[1]


@pytest.mark.parametrize("processors", [(), "presence"])
def test_a_tree_round_verifies_the_width_its_budget_sizes_from_its_lattice_and_keeps_the_tokens(qwen_4bit, monkeypatch, processors):
    import math
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx import speculative as S
    model, ids, _ = qwen_4bit
    with _tree_mode(model, monkeypatch):
        _warm_tree_widths(model.language_model, _prefill(model.language_model, ids[0], SamplingParams())[0], ids[1][:6])
        processors = [_presence()] if processors else []   # a sized tree runs in taking order, parents still first
        expected = _solo(model, ids[0], 72, SamplingParams(), processors)
        engine, reference, commits = _tree_engine(model, monkeypatch)
        reference += expected
        budget = S.SizedTreeBudget({3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0})
        seen, chosen, widths, size, verify, rows = [], [], iter((3, 6, 4, 5) * 40), budget.size, engine._verify, []

        def sized(nodes):
            size(nodes)
            seen.append(nodes)
            chosen.append(next(widths))
            return chosen[-1]
        budget.size = sized
        observed, observe, ticks = [], budget.observe, itertools.count()
        monkeypatch.setattr(S, "time", SimpleNamespace(perf_counter = lambda: 0.01 * next(ticks) + 0.2 * len(observed)))
        def priced(width, ranks, seconds, first_use):
            assert seconds == pytest.approx(0.01)
            observed.append((width, ranks))
            observe(width, ranks, seconds, first_use)
        budget.observe = priced
        replies, reply_round = [], budget.reply_round
        budget.reply_round = lambda reply: replies.append(reply) or reply_round(reply)
        engine._verify = lambda inputs: [out := verify(inputs), rows.append((inputs.shape[1], out[0].shape[1]))][0]
        drafted, record = [], engine.controller.record_round
        engine.controller.record_round = lambda plan, *args, **kwargs: drafted.append(plan.rows[0].length) or record(plan, *args, **kwargs)
        budget.yields_to_controller = lambda *args: False   # the script's stats stop short of the raised depth
        engine.drafter.tree_budget, engine.drafter.sized_trees, fits = budget, True, []
        budget.calibration = SimpleNamespace(observe = lambda *args: fits.append(args))
        reply, _ = _scored_reply(model, ids, engine, 72, processors = processors)
    assert reply == expected and len(commits) >= 4 and {3, 4, 5, 6} <= set(chosen)
    assert len(replies) == len(observed) and all(reply is replies[0] for reply in replies)
    # Each lattice offers the drafted width's nodes, best first, as probabilities, and each verify carries the width chosen from it.
    assert all(len(nodes) == 5 and all(a[0] >= b[0] for a, b in zip(nodes, nodes[1:])) for nodes in seen)
    assert all(0 < probability <= 1 for nodes in seen for probability, _ in nodes)
    verifies = iter(rows)
    drafted = iter(drafted)
    assert all((6, width) in verifies for width in chosen) and all(width - 1 in drafted for width in chosen[:len(observed)])
    # The budget hears each width and the nodes its round walked.
    assert [width for width, _ in observed] == chosen[:len(observed)] and [len(ranks) for _, ranks in observed] == [len(path) - 1 for path in commits]
    # The calibration hears each round's verified rows, as depths, parents and the selector's log q, and the rows walked.
    assert [len(depths) for depths, *_ in fits] == chosen[:len(fits)] and [path for *_, path in fits] == commits
    assert all(depths[row] == depths[parents[row]] + 1 for depths, parents, _, _ in fits for row in range(1, len(depths)))
    assert all(math.isclose(([1.0] + [p for p, _ in nodes])[parents[row]] * math.exp(logq[row]), nodes[row - 1][0], rel_tol = 1e-3)
               for nodes, (_, parents, logq, _) in zip(seen, fits) for row in range(1, len(logq)))
    # A path holds one node of each depth, which ranks into the lattice's order show and rows of the tree would not.
    assert all(sorted(nodes[rank - 1][1] for rank in ranks) == list(range(1, len(ranks) + 1)) for nodes, (_, ranks) in zip(seen, observed))


@pytest.mark.parametrize("n, cut", [(3, True), (4, False), (6, True)])   # a round takes at most 3 tokens
def test_sized_trees_verify_a_replys_last_tokens_and_stop_at_its_limit(qwen_4bit, monkeypatch, n, cut):
    from unsloth_zoo.mlx import inference, speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams
    model, ids, _ = qwen_4bit
    with _tree_mode(model, monkeypatch):
        _warm_tree_widths(model.language_model, _prefill(model.language_model, ids[0], SamplingParams())[0], ids[1][:6])
        expected = _solo(model, ids[0], 24, SamplingParams())
        engine, reference, commits = _tree_engine(model, monkeypatch, cycle = (("draft", 4),))
        reference += expected   # the trees hold tokens past the reply's limit
        budget, offered, agreed, priced, fits, planned, rows = S.SizedTreeBudget({6: 1.0}), [], [], [], [], [], []
        size, observe, accept, record = budget.size, budget.observe, inference.draft_tree_accept, engine.controller.record_round
        budget.size = lambda nodes: rows.append(engine._rows[0]) or offered.append(nodes) or size(nodes)
        budget.observe = lambda width, ranks, *args: priced.append(len(ranks)) or observe(width, ranks, *args)
        budget.yields_to_controller = lambda *args: False

        def accepted(*args):
            path, walked = accept(*args)
            agreed.append(path.tolist()[: walked.tolist()[0] + 1])
            return path, walked
        monkeypatch.setattr(inference, "draft_tree_accept", accepted)
        verify, verified = engine._verify, []

        def verifying(*args):
            logits, *rest = verify(*args)
            verified.append(logits[0])
            return logits, *rest
        engine._verify = verifying
        engine.controller.record_round = lambda plan, states, counts, **kwargs: planned.append((plan.rows[0].length, counts[0])) or record(plan, states, counts, **kwargs)
        engine.drafter.tree_budget, engine.drafter.sized_trees = budget, True
        budget.calibration = SimpleNamespace(observe = lambda *args: fits.append(args[-1]))
        reply, scores = _scored_reply(model, ids, engine, n)
    assert reply == expected[:n]
    left, scored = n - 1, []
    for logits, nodes, path, walked, (depth, _) in zip(verified, offered, commits, agreed, planned, strict = True):
        # Nodes the reply has no room for are worth nothing, and no path commits them.
        assert all((probability > 0) == (at < left) for probability, at in nodes)
        assert path == walked[:left] and depth == min(5, left - 1)
        logprobs = logits - mx.logsumexp(logits, axis = -1, keepdims = True)
        scored += [logprobs[row, token].item() for row, token in zip(path, reply[n - left :])]
        left -= len(path)
    assert left == 0 and (commits != agreed) == cut and scores == scored
    assert rows[0].draft_n_accepted == sum(len(path) - 1 for path in commits)
    # The budget and the calibration hear the whole walk: a cut one rejected nothing.
    assert fits == agreed and priced == [len(path) - 1 for path in agreed] == [count for _, count in planned]


@pytest.mark.parametrize("context_rows, contexts", [(None, [1]), (12, [1, 12]), (8192, [1, 4096])])
def test_load_warms_pending_and_empty_sliding_history(context_rows, contexts, monkeypatch):
    from mlx_vlm.models import cache
    from unsloth_zoo.mlx import generate, inference, speculative as S

    monkeypatch.setattr(inference, "_verify_nax_gpu", lambda: True)
    monkeypatch.setattr(inference, "fast_verify_enabled", lambda model: True)
    monkeypatch.setattr(inference, "lane_tile_rows", lambda model: 0)
    monkeypatch.setattr(generate, "generation_mode", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(cache, "make_prompt_cache", lambda model: [])
    seen, starts, row = [], [], SimpleNamespace(features = [])
    block = lambda r, n: seen.append((n, bool(r.features))) or r.features.clear() or mx.array(n)
    start = lambda prompt, hidden, pending: starts.append(hidden.shape[1]) or (row, [])
    drafter = SimpleNamespace(context_rows = context_rows, start = start, _block = block, capture = {},
                              max_depth = 3, trained_depth = 3, extended_depth = 3, sized_trees = False)
    lm = Mock(return_value = SimpleNamespace(logits = mx.zeros((1, 1, 8)), hidden_states = [mx.zeros((1, 3, 8))]))
    lm._unsloth_warm_drafter = lambda: drafter
    monkeypatch.setattr(S, "SpeculativeEngine", lambda *args: Mock(_exact = True, lm = lm, controller = args[1],
                                                                  _stream = mx.default_stream(mx.gpu), _round = lambda *a: None))
    S.warm_speculative_rounds(SimpleNamespace(language_model = lm))
    assert starts == contexts and seen[:3] == [(n, False) for n in range(1, 4)]
    assert seen[3:] == ([(n, pending) for n in range(1, 4) for pending in (True, False)] if context_rows else [])


@pytest.mark.parametrize("limit, offered", [(0, [8]), (float("inf"), [8, 16])])
def test_load_warms_the_tree_widths_of_a_target_whose_rows_match_their_paths(qwen_4bit, monkeypatch, limit, offered):
    from unsloth_zoo.mlx import inference, speculative as S
    model, _, _ = qwen_4bit
    gdn_qkv = [layer.linear_attn.in_proj_qkv for layer in model.language_model.layers if getattr(layer, "is_linear", False)]
    assert gdn_qkv
    for qkv in gdn_qkv:
        vars(qkv).pop("_fused_decode_linears", None)
    monkeypatch.setitem(vars(model.language_model), "_unsloth_warm_drafter", None)
    _tree_mode(model, monkeypatch)
    drafter = _tree_drafter(model)
    monkeypatch.setattr(S, "_WIDE_ROUND_LIMIT", limit)
    monkeypatch.setattr(S, "_round_trip", lambda: 1.0)
    drafter.tree_widths, drafts, draft = (8,), [], drafter.draft
    drafter.draft = lambda *args: drafts.append(draft(*args)) or drafts[-1]
    fresh_depths, block = [], drafter._block
    drafter._block = lambda row, depth: fresh_depths.append(depth) or block(row, depth)
    drafter._tree = lambda anchor, context, cache, width, scan = None, **_: _crafted_tree(drafter, anchor, list(range(1, 8)), width, context, cache)
    widths, orig_verify = [], S.SpeculativeEngine._verify
    monkeypatch.setattr(S.SpeculativeEngine, "_verify", lambda self, tokens: widths.append(int(tokens.shape[1])) or orig_verify(self, tokens))
    with monkeypatch.context() as patch:
        real = inference._tree_attention
        patch.setattr(inference, "_tree_attention", lambda *args: real(*args) * 1.0078125)
        S.warm_speculative_rounds(model)
    assert drafter.tree_budget is None
    widths.clear()
    S.warm_speculative_rounds(model)
    assert fresh_depths[:7] == list(range(1, 8))
    assert drafter.extended_depth == offered[-1] - 1
    assert 1 not in widths and set(range(2, drafter.extended_depth + 2)) <= set(widths)
    assert not any("_fused_decode_linears" in vars(qkv) for qkv in gdn_qkv)
    budget = drafter.tree_budget
    # A chain round after a block drafted ahead as a tree, as these are, still proposes.
    assert budget and drafts and all(mx.any(block != 0).item() for block in drafts)
    assert list(budget.prior_work) == offered and budget.compare_chain and budget._reply_widths is None and budget.prior_work[8] > 0 and budget._plain_prior > 0
    fit = budget.calibration
    assert fit.parameters.shape == (2, offered[-1] - 1) and fit._rounds == 0 and not any(fit._seen)
    drafter.tree_budget, drafter.sized_trees, drafter.tree_widths, drafter.wide_rows = None, True, (4, 8), 0
    warmed, observe = [], S.SizedTreeBudget.observe
    monkeypatch.setattr(S.SizedTreeBudget, "observe", lambda self, rows, *args: warmed.append((self.pinned, rows)) or observe(self, rows, *args))
    monkeypatch.setattr(model, "_unsloth_speculates", True, raising = False)
    inference._warm_verify_gdn(model)
    S.warm_speculative_rounds(model)
    sized = drafter.tree_budget
    assert warmed == [(4, 4), (8, 8)] and not any(sized.samples.values())
    assert sized._prices is not None
    with _tree_mode(model, monkeypatch):
        controller = _script(("draft", 7))
        S.DraftController.__init__(controller, max_depth = drafter.trained_depth)
        engine = S.SpeculativeEngine(model, controller, drafter)
        work = inference.first_use_work()
        _scored_reply(model, [list(range(1, 65))], engine, 36)
        assert inference.first_use_work() == work
    assert sum(sized.samples.values()) > 0
    def refused(self, nodes):
        raise RuntimeError("refused")
    monkeypatch.setattr(S.SizedTreeBudget, "size", refused)
    S.warm_speculative_rounds(model)
    assert drafter.tree_budget is None


def test_the_verify_scope_serves_only_its_own_models_and_restores_the_verifier(qwen_4bit, monkeypatch):
    import copy
    import mlx.nn as nn
    from mlx_vlm.models.qwen3_5 import language, speculative_verifier
    from mlx_vlm.speculative.ops import linear as linear_ops
    from unsloth_zoo.mlx import inference
    (model, ids, cache), verdicts = qwen_4bit, inference._VERIFY_VERDICTS
    monkeypatch.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "0")
    lm, verifier, native = model.language_model, language._EXACT_SPECULATIVE_VERIFIER, speculative_verifier.Qwen3_5BatchInvariantForward
    unscoped, block = copy.copy(lm), mx.array([ids[0][24:36]])
    quantized = [module for _, module in lm.named_modules() if isinstance(module, nn.QuantizedLinear)]
    verdicts.clear()
    with inference.exact_speculative_verify(model):
        with pytest.raises(ZeroDivisionError), inference.exact_speculative_verify(model):
            assert type(verifier) is not native and (lm._unsloth_verify_scopes, verifier._unsloth_verify_scopes) == (2, 2)
            1 / 0
        assert type(verifier) is not native and lm._unsloth_verify_scopes == 1
        layer, pending = lm.model.layers[0], [block[:, :11]]
        norm = layer.input_layernorm

        def nested(x):
            if pending:
                _verified(unscoped, cache, pending.pop(), 0)
            return norm(x)
        with monkeypatch.context() as patch:
            # An unscoped model's verify call made inside a served one stays native, and the served one goes on.
            patch.setitem(layer, "input_layernorm", nested)   # pytest >= 9.2 setattr undo drops an mlx Module child
            assert _verified(lm, cache, block, 0) and {"causal chunks" if key[0] == "causal chunks" else key[0][1] for key in verdicts} == {12, "causal chunks"} and not verdicts.clear()
        # Native: an unscoped model, a block inside mlx-vlm's fused bound, training, thawed projections, a drifted binding.
        _verified(unscoped, cache, block, 0)
        _verified(lm, cache, block[:, :8], 0)
        assert lm.train() and _verified(lm, cache, block, 0) and lm.eval()
        assert [module.unfreeze() for module in quantized] and _verified(lm, cache, block, 0) and [module.freeze() for module in quantized]
        with monkeypatch.context() as patch:
            patch.setattr(linear_ops, "_target_verify_quantized_linear", lambda linear, x: None)
            _verified(lm, cache, block, 0)
        assert {key[0] for key in verdicts} == {"causal chunks"} and not verdicts.clear() and _verified(lm, cache, block, 0) and verdicts
    assert type(verifier) is native and not any("_unsloth_verify_scopes" in vars(owner) for owner in (verifier, lm))
    with monkeypatch.context() as patch:
        patch.setattr(model, "_unsloth_mlx_distributed_parallel_mode", True, raising = False)
        with inference.exact_speculative_verify(model):
            assert type(verifier) is native
    for name in ("_linears", "_layer", "_feed_forward"):
        with monkeypatch.context() as patch:
            patch.setattr(native, name, lambda self, *args: None)
            with inference.exact_speculative_verify(model):
                assert type(verifier) is native
    # A drifted attention body leaves only the attention route native.
    with monkeypatch.context() as patch:
        patch.setattr(native, "_attention", lambda self, *args: None)
        with inference.exact_speculative_verify(model):
            assert type(verifier) is not native and "_attention" not in vars(type(verifier))


def _verify_call(lm, cache, block):
    run = _clone(cache)
    return run, lm(block, cache = run, speculative_verify = True, **_captured(lm))


@pytest.mark.parametrize("width", [2, 5])
def test_a_taped_verify_block_commits_what_stock_commits_for_every_row(qwen_4bit, monkeypatch, width):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    from unsloth_zoo.mlx.speculative import _join
    model, ids, _ = qwen_4bit
    lm, cache, fresh = model.language_model, None, make_prompt_cache(model.language_model)
    for row, prompt in enumerate([ids[0][:24], ids[0][:17], ids[0][:31]]):
        entries = make_prompt_cache(lm)
        mx.eval(lm(mx.array([prompt]), cache = entries).logits)
        cache = _join(cache, entries, row)
    block = mx.array([ids[0][start : start + width] for start in (24, 30, 36)])
    keeps = [[1, width, 1 + width // 2], [width] * 3, [1] * 3, [0, width, 1], [0] * 3]
    native = [_verified(lm, cache, block, keep) for keep in keeps]
    # A row with no recurrent state yet.
    native_fresh = [_verified(lm, fresh, block[:1], keep) for keep in ([0], [1])]
    monkeypatch.setattr(inference, "_TAPE_VERDICTS", {})
    monkeypatch.setattr(inference, "_VERIFY_GDN_VERDICTS", {})
    fused, block_fn = [], inference._verify_gdn_block
    monkeypatch.setattr(inference, "_verify_gdn_block", lambda *args, **variant: fused.append(args) or block_fn(*args, **variant))
    with inference.exact_speculative_verify(model):
        _verified(lm, cache, block, 0)
        _verified(lm, fresh, block[:1], 0)
        checked = len(fused)
        run, out = _verify_call(lm, cache, block)
        assert len(out.gdn_states._unsloth_tapes) == sum(layer.is_linear for layer in lm.model.layers) == len(fused) - checked
        # A refused commit keeps the tapes, and the retained lengths may come from any iterable.
        with pytest.raises(ValueError):
            out.gdn_states.commit(width + 1)
        out.gdn_states.commit(iter(keeps[0]))
        assert _same(native[0], _state(out, run))
        run, out = _verify_call(lm, cache, block[:, :1])
        assert "_unsloth_tapes" not in vars(out.gdn_states)
        out.gdn_states.abort()
        assert all(_same(expected, _verified(lm, cache, block, keep)) for keep, expected in zip(keeps, native))
        _, out = _verify_call(lm, fresh, block[:1])
        assert len(out.gdn_states._unsloth_tapes) == sum(layer.is_linear for layer in lm.model.layers)
        out.gdn_states.abort()
        assert all(_same(expected, _verified(lm, fresh, block[:1], keep)) for keep, expected in zip(([0], [1]), native_fresh))
        assert _same(native[2], _verified(lm, cache, block, 1))
        run, out = _verify_call(lm, cache, block)
        out.gdn_states.commit(mx.array(keeps[0]))
        assert _same(native[0], _state(out, run))
        assert set(inference._TAPE_VERDICTS.values()) == {True}
        assert len(inference._VERIFY_GDN_VERDICTS) == 2 and all(inference._VERIFY_GDN_VERDICTS.values())
        # A replay that does not reproduce stock keeps that key on stock, fused or not.
        inference._TAPE_VERDICTS.clear()
        replay_matches = inference._replay_matches
        monkeypatch.setattr(inference, "_replay_matches", lambda *args: False)
        work = inference.first_use_work()
        _verified(lm, cache, block, 0)
        run, out = _verify_call(lm, cache, block)
        assert "_unsloth_tapes" not in vars(out.gdn_states) and list(inference._TAPE_VERDICTS.values()) == [False]
        assert inference.first_use_work() > work
        out.gdn_states.commit(keeps[0])
        assert _same(native[0], _state(out, run))
        # A fused block that differs from the verifier's ops keeps that key on them.
        inference._TAPE_VERDICTS.clear()
        inference._VERIFY_GDN_VERDICTS.clear()
        monkeypatch.setattr(inference, "_replay_matches", replay_matches)
        monkeypatch.setattr(inference, "_verify_gdn_block", lambda *args, **variant: (lambda y, *rest: (y + 1, *rest))(*block_fn(*args, **variant)))
        assert all(_same(native[0], _verified(lm, cache, block, keeps[0])) for _ in range(2))
        assert set(inference._VERIFY_GDN_VERDICTS.values()) == {False}


@pytest.mark.parametrize("field", ["", "_training", "_unsloth_verify_scopes", "speculative_verify_logits", "_speculative_verify", "_bindings_intact"])
def test_qwen4_prefix_keeps_other_states_and_leaves_replay_lazy(qwen4, monkeypatch, field):
    from unittest.mock import Mock
    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx import inference, speculative
    lm, arrays = qwen4[0].language_model, [mx.ones((2,)) for _ in range(5)]
    cache = [SimpleNamespace(state = arrays[:2], _unsloth_pending = (arrays[1],)),
             SimpleNamespace(state = arrays[2:4], _unsloth_pending = (arrays[2],)), SimpleNamespace(state = arrays[4])]
    if field != "_unsloth_verify_scopes": monkeypatch.setattr(lm, "_unsloth_verify_scopes", 1, raising = False)
    native = getattr(lm, field, None)
    value = (lambda *args, **kw: native(*args, **kw)) if callable(native) else (lambda _: False) if field == "_bindings_intact" else field == "_training"
    if field and field != "_unsloth_verify_scopes":
        monkeypatch.setattr(inference if field == "_bindings_intact" else lm, field, value)
    monkeypatch.setattr(mx, "async_eval", submitted := Mock(side_effect = [RuntimeError("prefix roots"), None]))
    engine = object.__new__(speculative.SpeculativeEngine)
    engine._exact, engine._invariant, engine._mrope, engine.lm, engine._cache, engine._rows = False, True, False, lm, cache, []
    with pytest.raises(RuntimeError, match = "prefix roots"):
        engine._verify(mx.array([[2, 3, 4]]))
    seen, expected = [array for _, array in tree_flatten(submitted.call_args_list[0].args)], arrays if field else []
    assert len(seen) == len(expected) and all(a is b for a, b in zip(seen, expected))
    assert field or not [array for call in submitted.call_args_list[1:] for _, array in tree_flatten(call.args)]


@pytest.mark.parametrize("width", [3, 5, 16])
def test_a_fused_block_after_a_partly_retained_one_folds_its_replay_and_matches_unfolded(qwen_4bit, monkeypatch, width):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    from unsloth_zoo.mlx.speculative import _join
    model, ids, _ = qwen_4bit
    lm, cache = model.language_model, None
    for row, prompt in enumerate([ids[0][:24], ids[0][:17], ids[0][:31]]):
        entries = make_prompt_cache(lm)
        mx.eval(lm(mx.array([prompt]), cache = entries).logits)
        cache = _join(cache, entries, row)
    blocks = [mx.array([ids[0][start : start + width] for start in (24 + s, 30 + s, 36 + s)]) for s in (0, 7, 14)]
    keeps = [[1, width - 1, 1 + width // 2], [0, width, 2], [2, 1, width - 1]]
    layers = sum(layer.is_linear for layer in lm.model.layers)
    for name in ("_TAPE_VERDICTS", "_VERIFY_GDN_VERDICTS", "_VERIFY_GDN_FOLDS"):
        monkeypatch.setattr(inference, name, {})
    fused, folded, block_fn, fold_fn = [], [], inference._verify_gdn_block, inference._verify_gdn_folded_block
    monkeypatch.setattr(inference, "_verify_gdn_block", lambda *args, **variant: fused.append(args) or block_fn(*args, **variant))
    monkeypatch.setattr(inference, "_verify_gdn_folded_block", lambda *args, **kw: folded.append(args) or fold_fn(*args, **kw))

    def round_after(run, block, keep, poison = False):
        """`block` on `run`, committed at `keep`, against the same block on a copy that cannot fold."""
        expected = _verified(lm, run, block, keep)
        for entry in run:
            if poison and "_unsloth_pending" in vars(entry):  # a fold reads only the replay's inputs
                state, replay, rows = entry._unsloth_pending
                entry[1] = state + float("nan")
                entry._unsloth_pending = (entry[1], replay, rows)
        calls = len(fused), len(folded)
        out = lm(block, cache = run, speculative_verify = True, **_captured(lm))
        out.gdn_states.commit(keep)
        assert _same(expected, _state(out, run))
        return len(fused) - calls[0], len(folded) - calls[1]

    with inference.exact_speculative_verify(model):
        _verified(lm, cache, blocks[0], 0)
        run, out = _verify_call(lm, cache, blocks[0])
        out.gdn_states.commit(keeps[0])
        assert sum("_unsloth_pending" in vars(entry) for entry in run) == layers
        retained = [entry._unsloth_pending[2] for entry in run if "_unsloth_pending" in vars(entry)]
        assert len({id(rows) for rows in retained}) == 1 and retained[0].dtype == mx.uint32
        # A key's first fold is checked against replaying first; every later one folds alone, over any retained rows.
        assert round_after(run, blocks[1], keeps[1]) == (1, layers)
        assert list(inference._VERIFY_GDN_FOLDS.values()) == [True]
        assert round_after(run, blocks[2], keeps[2], poison = True) == (0, layers)
        assert round_after(run, blocks[0], keeps[0], poison = True) == (0, layers)
        # A state replaced since the commit does not fold, and its record goes with the next block.
        mx.eval(lm(blocks[1][:, :1], cache = run).logits)
        assert round_after(run, blocks[1], keeps[1]) == (layers, 0)
        assert round_after(run, blocks[2], keeps[0], poison = True) == (0, layers)
        # A fold that differs from the replay keeps that key on the replay for good.
        inference._VERIFY_GDN_FOLDS.clear()
        monkeypatch.setattr(inference, "_verify_gdn_folded_block",
                            lambda *args, **kw: folded.append(args) or (lambda y, *rest: (y + 1, *rest))(*fold_fn(*args, **kw)))
        assert round_after(run, blocks[0], keeps[1]) == (layers, 1)
        assert list(inference._VERIFY_GDN_FOLDS.values()) == [False]
        assert round_after(run, blocks[1], keeps[2]) == (layers, 0)


def _recurrence(rows, steps, heads = 4, width = 128):
    q, k, v = (mx.random.normal((rows, steps, heads, width), key = mx.random.key(seed)).astype(mx.bfloat16) for seed in range(3))
    a, b = (mx.random.normal((rows, steps, heads), key = mx.random.key(seed)).astype(mx.bfloat16) for seed in (3, 4))
    return q, k, v, a, b, mx.zeros((heads,)), mx.ones((heads,))


def test_load_warms_the_configured_unsplit_verify_batch(qwen4, monkeypatch):
    from unsloth_zoo.mlx import inference as I
    model = qwen4[0].freeze()
    monkeypatch.setattr(model, "generate", Mock(), raising = False)
    monkeypatch.setattr(I, "_VERIFY_VERDICTS", {})
    I.warm_inference(model, verify_batch_size = 3, verify_max_width = 5)
    assert {(3, 3), (3, 5)} <= {key[0] for key in I._VERIFY_VERDICTS}


def test_warm_inference_builds_the_pipeline_a_verify_block_launches(qwen_4bit, qwen4, monkeypatch):
    from unsloth_zoo.mlx import inference
    model, ids, cache = qwen_4bit
    launched, outputs, evaluated, block_fn, evaluate = [], [], [], inference._verify_gdn_block, mx.eval

    def recorded(*args, **variant):
        # Launch template args: input dtypes, taps, heads, head widths, q/k norm and gate.
        launched.append((*(x.dtype for x in args if isinstance(x, mx.array)), args[1].shape[1], args[6].shape[2],
                         args[-1], args[6].shape[3], args[-2].shape[3], variant.get("l2"), variant.get("sigmoid")))
        outputs.append(block_fn(*args, **variant))
        return outputs[-1]
    monkeypatch.setattr(inference, "_verify_gdn_block", recorded)
    monkeypatch.setattr(inference, "_native_causal_attention", lambda *args: None)
    monkeypatch.setattr(inference, "_VERIFY_GDN_VERDICTS", {})
    monkeypatch.setattr(inference, "_TAPE_VERDICTS", {})
    monkeypatch.setattr(inference, "_VERIFY_GDN_FOLDS", {})
    monkeypatch.setattr(model, "generate", lambda *args, **kwargs: None, raising = False)
    monkeypatch.setattr(model, "_unsloth_speculates", False, raising = False)
    with monkeypatch.context() as patch:
        # A launch builds its pipeline only once evaluated.
        patch.setattr(mx, "eval", lambda *arrays: evaluated.extend(arrays) or evaluate(*arrays))
        inference.warm_inference(model)
    assert outputs and all(any(out is x for x in evaluated) for out in outputs)
    warmed = set(launched)
    assert not inference._VERIFY_GDN_VERDICTS
    # For a model a drafter was built for, each block width's checks run there too, so no block pays them.
    monkeypatch.setattr(model, "_unsloth_speculates", True, raising = False)
    inference.warm_inference(model)
    with inference.exact_speculative_verify(model):
        widths = range(2, inference._VERIFY_GDN_MAX_ROWS + 1)
        assert sorted(key[0] for key in inference._VERIFY_GDN_VERDICTS) == list(widths)
        assert all(inference._VERIFY_GDN_VERDICTS.values()) and set(launched) == warmed
        assert sorted((key[0], key[-2]) for key in inference._VERIFY_GDN_FOLDS) == [(a, b) for a in widths for b in widths]
        assert not any(key[-1] for key in inference._VERIFY_GDN_FOLDS)
        assert all(inference._VERIFY_GDN_FOLDS.values())
        for width in (2, 3, 8):
            launched.clear()
            work = inference.first_use_work()
            _verified(model.language_model, cache, mx.array([ids[0][24 : 24 + width]]), 0)
            assert inference.first_use_work() == work and set(launched) == warmed
        run, out = _verify_call(model.language_model, cache, mx.array([ids[0][24:29]]))
        out.gdn_states.commit(2)
        work = inference.first_use_work()
        model.language_model(mx.array([ids[0][26:34]]), cache = run, speculative_verify = True).gdn_states.abort()
        assert inference.first_use_work() == work
    assert len(warmed) == 1
    # A build the runtime rejects leaves warm-up to the native ops: one attempt per shape, no verdicts.
    builds, errors = [], [RuntimeError("[metal::Device] Unable to build metal library from source")]

    def rejected(*args, **variant):
        builds.append(args)
        raise errors[-1]
    with monkeypatch.context() as patch:
        patch.setattr(inference, "_verify_gdn_block", rejected)
        patch.setattr(inference, "_VERIFY_GDN_VERDICTS", {})
        inference.warm_inference(model)
        assert len(builds) == 1 and not inference._VERIFY_GDN_VERDICTS
        # A block evaluated inside a function transformation or under memory pressure is checked on a later call; a rejected build is not retried.
        block = lambda: _verified(model.language_model, cache, mx.array([ids[0][24 : 27]]), 0)
        with inference.exact_speculative_verify(model):
            for later in (ValueError("[eval] Attempting to eval an array during function transformations"),
                          RuntimeError("[malloc] Unable to allocate 1048576 bytes.")):
                errors.append(later)
                tried = len(builds)
                block()
                assert len(builds) > tried + 1 and not inference._VERIFY_GDN_VERDICTS  # each layer tried
                errors.pop()
            tried = len(builds)
            block()
            block()
        assert len(builds) == tried + 1 and list(inference._VERIFY_GDN_VERDICTS.values()) == [False]
    # A CPU load verifies on the native ops, so it builds nothing.
    launched.clear()
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        inference.warm_inference(model)
    finally:
        mx.set_default_device(device)
    assert not launched
    # qwen4_exp builds its L2 q/k norm and sigmoid gate variant only for a drafter.
    monkeypatch.setattr(qwen4[0], "generate", lambda *args, **kwargs: None, raising = False)
    monkeypatch.setattr(qwen4[0], "_unsloth_speculates", False, raising = False)
    inference.warm_inference(qwen4[0])
    assert not launched
    monkeypatch.setattr(qwen4[0], "_unsloth_speculates", True, raising = False)
    inference.warm_inference(qwen4[0])
    assert {entry[-2:] for entry in launched} == {(True, True)}
    settled = {key[0]: verdict for key, verdict in inference._VERIFY_GDN_VERDICTS.items() if key[-2]}
    assert sorted(settled) == list(range(2, inference._VERIFY_GDN_MAX_ROWS + 1)) and all(settled.values())


def test_the_fused_verify_block_takes_gpu_blocks_only(qwen_4bit):
    from unsloth_zoo.mlx.inference import _verify_gdn_fits
    model, _, _ = qwen_4bit
    lm = model.language_model
    layer = next(layer.linear_attn for layer in lm.model.layers if layer.is_linear)
    cache = type("Window", (), {"history_capacity": 2, "__getitem__": lambda self, index: None})()
    inputs = mx.zeros((1, 2, lm.args.hidden_size), mx.bfloat16)
    assert _verify_gdn_fits(layer, inputs, None, cache)
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert not _verify_gdn_fits(layer, inputs, None, cache)
    finally:
        mx.set_default_device(device)


@pytest.mark.parametrize("length", [2, 9])
@pytest.mark.parametrize("gate", [None, "sigmoid", "silu"])  # Qwen3.5's, or qwen4_exp's L2 q/k norm with either gate
def test_the_fused_verify_block_matches_the_verifiers_ops_with_grouped_value_heads(length, gate):
    import mlx.nn as nn
    from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update_with_states
    from mlx_vlm.models.qwen3_5.language import Qwen3_5RMSNormGated
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpBatchInvariantForward, Qwen4ExpRMSNormGated
    from unsloth_zoo.mlx.inference import _verify_gdn_block
    rows, Hk, Hv, D, K = 2, 2, 6, 128, 4
    C = (2 * Hk + Hv) * D
    rand = lambda seed, *shape: mx.random.normal(shape, key = mx.random.key(seed)).astype(mx.bfloat16)
    forward = Qwen3_5BatchInvariantForward if gate is None else Qwen4ExpBatchInvariantForward
    norm = Qwen3_5RMSNormGated(D, eps = 1e-6) if gate is None else Qwen4ExpRMSNormGated(D, eps = 1e-6, activation = gate)
    conv = nn.Conv1d(C, C, K, groups = C, bias = False)
    conv.weight, norm.weight = rand(0, C, K, 1), 1 + 0.1 * rand(1, D)
    conv_input, a, b, z = rand(2, rows, K - 1 + length, C), rand(3, rows, length, Hv), rand(4, rows, length, Hv), rand(5, rows, length, Hv, D)
    A_log, dt_bias = mx.log(mx.arange(1, Hv + 1, dtype = mx.float32)), 1 + 0.1 * rand(6, Hv)
    state = 0.05 * mx.random.normal((rows, Hv, D, D), key = mx.random.key(7))
    q, k, v = [x.reshape(rows, length, h, D) for x, h in zip(mx.split(nn.silu(conv(conv_input)), [Hk * D, 2 * Hk * D], -1), (Hk, Hk, Hv))]
    q, k = forward._normalize_gated_delta_qk(None, q, k)
    out, final, _ = gated_delta_update_with_states(q, k, v, a, b, A_log, dt_bias, state, state_steps = 0)
    got = _verify_gdn_block(conv_input, conv.weight.reshape(C, K), a, b, A_log, dt_bias, z, norm.weight, 1e-6, 1e-6, state, Hk,
                            l2 = gate is not None, sigmoid = gate == "sigmoid")
    assert all(x.dtype == y.dtype and x.shape == y.shape and mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item()
               for x, y in zip(got, (norm(out, z), final, q, k, v)))


def test_pathsum_admission_requires_both_variant_probes(monkeypatch):
    import mlx.nn as nn
    from unsloth_zoo.mlx import attention, inference as I
    args = SimpleNamespace(linear_num_key_heads = 16, linear_num_value_heads = 48,
                           num_attention_heads = 24, num_key_value_heads = 4, head_dim = 256)
    language = SimpleNamespace(model = nn.Module(), args = args)
    gdn = (I._PATHSUM_PROBE_KEY, I.__name__, "probe_gdn_pathsum", attention.invariant_attention_available)
    half = (attention.INVARIANT_HALF_PROBE_KEY, attention.__name__, "probe_invariant_half_attention")
    monkeypatch.setattr(I.nax, "kernel_probe_passed", lambda *probe: probe in passed)
    monkeypatch.setattr(I.nax, "nax_available", lambda: True)
    for passed in (set(), {gdn}, {half}, {gdn, half}):
        assert I._pathsum_verify_supported(language) == (len(passed) == 2)
    for keys, values, heads, kv, dim, supported in (
        (12, 36, 16, 2, 256, True), (16, 32, 24, 4, 256, True), (16, 8, 24, 4, 256, False),
        (16, 48, 24, 5, 256, False), (16, 48, 24, 4, 128, False), (2**18, 2**19, 24, 4, 256, False), (16, 48, 24, 4, 256, True)):
        args.linear_num_key_heads, args.linear_num_value_heads = keys, values
        args.num_attention_heads, args.num_key_value_heads, args.head_dim = heads, kv, dim
        assert I._pathsum_verify_supported(language) == supported
    monkeypatch.setattr(I.nax, "nax_available", lambda: False)
    passed, affine = {gdn}, nn.QuantizedLinear(64, 64, bits = 4)
    for extra in ([], [nn.Linear(64, 64)], [nn.QuantizedLinear(64, 64, bits = 8)], [nn.QuantizedLinear(64, 64, mode = "mxfp4")]):
        language.model.layers = [affine, *extra]
        assert I._pathsum_verify_supported(language) == (not extra or getattr(extra[0], "mode", None) == "affine")


def test_tree_pathsum_probe_rejects_a_kernel_off_float32(monkeypatch):
    from unsloth_zoo.mlx import inference as I
    I._probe_tree_pathsum_fp32()
    step = "w[i] = (w[i] - static_cast<float>(ks[p * Dk + lane * 4 + i]) * coefficient[j]) * decay[p];"
    assert I._VERIFY_GDN_PATHSUM_SOURCE.count(step) == 1
    # One skipped decay step: chain and tree rows err alike, so only the float32 reference tells.
    monkeypatch.setattr(I, "_VERIFY_GDN_PATHSUM_SOURCE", I._VERIFY_GDN_PATHSUM_SOURCE.replace(step, step.replace("* decay[p]", "* (j == d ? 1.0f : decay[p])")))
    I._verify_gdn_tree_kernel.cache_clear()
    try:
        with pytest.raises(AssertionError):
            I._probe_tree_pathsum_fp32()
    finally:
        I._verify_gdn_tree_kernel.cache_clear()

def test_pathsum_tree_matches_query_per_group(monkeypatch):
    from functools import partial
    from unsloth_zoo.mlx import inference as I
    build, source = I._verify_gdn_tree_kernel.__wrapped__, I._VERIFY_GDN_PATHSUM_SOURCE
    scan = source[:source.index("    constexpr uint TILE =")] + """for (uint t = 0; t < L; ++t) for (uint dv = sg; dv < Dv; dv += TY) {
        float out = 0.0f;
        for (int i = 0; i < 4; ++i) out += state_in[(n * Dv + dv) * Dk + lane * 4 + i] * queries[t * Dk + lane * 4 + i];
        out = simd_sum(out);
        if (lane == 0) ys[t * Dv + dv] = static_cast<T>(out + corrections[t * Dv + dv]);
    } threadgroup_barrier(mem_flags::mem_threadgroup);"""
    with monkeypatch.context() as patch:
        patch.setattr(I, "_VERIFY_GDN_PATHSUM_SOURCE", scan + source[source.index("    for (uint t = sg; t < L; t += TY)"):])
        reference = build(False, True)
    def compare(actual, fold, **launch):
        got = actual(**launch)
        if fold:
            launch["inputs"] = [*launch["inputs"][:12], got[-1], *launch["inputs"][13:16]]
            launch["output_shapes"], launch["output_dtypes"] = launch["output_shapes"][:-1], launch["output_dtypes"][:-1]
        assert all(_bits(x, y) for x, y in zip(got[:-1] if fold else got, reference(**launch), strict = True))
        return got
    monkeypatch.setattr(I, "_verify_gdn_tree_kernel", lambda fold = False, pathsum = False, split = False: partial(compare, build(fold, True), fold) if pathsum else build(fold))
    I.probe_gdn_pathsum()


@pytest.fixture
def pathsum_engine(monkeypatch):
    import mlx.nn as nn
    from mlx_vlm.models import qwen3_5, qwen3_5_moe
    from unsloth_zoo.mlx import inference as I, nax, speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx.loader import _ensure_exact_verify_sums_promoted, _ensure_verify_qk_norm_matches_decode
    _ensure_exact_verify_sums_promoted()
    _ensure_verify_qk_norm_matches_decode()
    moe = nax.nax_available()
    family = qwen3_5_moe if moe else qwen3_5
    name = family.__name__.split(".")[-1]
    args = family.TextConfig.from_dict(dict(model_type = name + "_text", hidden_size = 128, vocab_size = 256, intermediate_size = 256,
                       num_experts = 8, num_experts_per_tok = 2, shared_expert_intermediate_size = 256, moe_intermediate_size = 256,
                       num_hidden_layers = 3, full_attention_interval = 2, linear_conv_kernel_dim = 4, rms_norm_eps = 1e-6,
                       num_attention_heads = 16 if moe else 24, num_key_value_heads = 2 if moe else 4, head_dim = 256, max_position_embeddings = 4096,
                       linear_num_key_heads = 16, linear_num_value_heads = 32 if moe else 48, linear_key_head_dim = 128, linear_value_head_dim = 128))
    lm = family.LanguageModel(args, family.ModelConfig(args, family.VisionConfig(), name))
    lm.set_dtype(mx.bfloat16)
    nn.quantize(lm, bits = 4, group_size = 64)
    if not I._pathsum_verify_supported(lm):
        pytest.skip("path-sum verify is unavailable for this model and GPU")
    with _tree_mode(lm.eval(), monkeypatch):
        assert lm._unsloth_pathsum_verify
        engine = S.SpeculativeEngine(lm, S.DraftController(max_depth = 7))
        prompt = list(range(96))
        cache, _, _ = _prefill(lm, prompt, SamplingParams(temperature = 0, seed = 0))
        engine.add(S.EngineRow(cache, 0, prompt, max_tokens = 9))
        yield engine


@pytest.mark.parametrize("held", [True, False])
def test_off_the_invariant_hold_warm_up_checks_each_tree_width(monkeypatch, held):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference as I, speculative as S
    lm = nn.Module()
    lm.__dict__.update(_unsloth_tree_verify = 1, **(dict(_unsloth_invariant_attention = 1, _unsloth_invariant_bindings = []) if held else {}))
    drafter = object.__new__(S.ContextDrafter)
    drafter.tree_widths, drafter.sized_trees, drafter.trained_depth = (3, 8, 16), False, 7
    checked, transitions = [], Mock()
    monkeypatch.setattr(I, "tree_verify_matches", lambda engine, width = 4: checked.append(width) or width != 16)
    monkeypatch.setattr(S, "_warm_tree_transitions", transitions)
    monkeypatch.setattr(I, "_LANE_LOW_ROWS", 4)
    warm = Mock(lm = lm, _rows = [Mock()], _stream = mx.default_stream(mx.gpu), _plain = lambda *_: [])
    S._warm_trees(warm, drafter, lambda _: 1.0)
    assert checked == ([4] if held else [3, 8, 16])
    transitions.assert_called_once_with(warm, (3, 8, 16) if held else (3, 8), False)


@pytest.mark.parametrize("sized,cutoff", [(False, 4), (True, 4), (True, 8)])
def test_pathsum_tree_budget_keeps_the_widths_that_match(pathsum_engine, monkeypatch, sized, cutoff):
    from unsloth_zoo.mlx import inference as I, speculative as S
    drafter = object.__new__(S.ContextDrafter)
    drafter.tree_widths, drafter.sized_trees, drafter.trained_depth = (8, 16), sized, 7
    drafter.predraft_rows, drafter.max_lag, drafter.capture = 0, 512, {"capture_layer_ids": [0]}
    def build(anchor, context, cache, width, scan, **_):
        parents = [-1, *([0] * 15 if width == 16 else range(7))]
        rows, scores = mx.arange(width), mx.full((width,), -float(width))
        return I.DraftTree(rows, mx.array(parents), _tree_block(parents)[0], rows, scores, scores)
    drafter._tree = Mock(side_effect = build)
    drafter.tree_budget = S.SizedTreeBudget({8: 1, 16: 1}, compare_chain = not sized)
    pathsum_engine.drafter, row = drafter, pathsum_engine._rows[0]
    row.draft = draft = S.ContextRow([])
    draft.tree_rows, draft.features = drafter.tree_budget.choose(), [mx.ones((3, 8))]
    drafter.prefetch([draft])
    plan = S.RoundPlan("round", rows = (S.RowPlan("draft", 7),))
    scheduled = lambda: pathsum_engine._tree_plan(plan, pathsum_engine._states())
    with monkeypatch.context() as patch:
        patch.setattr(row, "max_tokens", 32)
        assert scheduled().tree == 16 and drafter.tree(copy.copy(draft), 16) is draft.prefetched_tree
    checked = []
    monkeypatch.setattr(I, "tree_verify_matches", lambda engine, width = 4: checked.append(width) or width != 16)
    transitions = Mock()
    monkeypatch.setattr(S, "_warm_tree_transitions", transitions)
    monkeypatch.setattr(I, "_LANE_LOW_ROWS", cutoff)
    warm = Mock(lm = pathsum_engine.lm, _rows = [row], _stream = pathsum_engine._stream, _plain = lambda *_: [])
    S._warm_trees(warm, drafter, lambda _: 1.0)
    transitions.assert_called_once_with(warm, (8,), sized)
    assert checked == ([4, 8, 16] if cutoff == 4 else [4, 16])
    assert {call.args[0].tree for call in warm._round.call_args_list} == {8}
    assert list(drafter.tree_budget.prior_work) == [8] and drafter.tree_budget.compare_chain == (not sized)
    rows = list(range(8))
    _chain_verified(pathsum_engine.lm, pathsum_engine.cache, rows)
    def verified(inputs):
        assert inputs.tolist() == [rows]
        assert I._VERIFY_STATE.tree.depth.tolist() == rows
        return S.SpeculativeEngine._verify(pathsum_engine, inputs)
    pathsum_engine._verify, row.draw = verified, lambda *_: (mx.arange(1, 9), None)
    observe = drafter.tree_budget.calibration.observe = Mock(wraps = drafter.tree_budget.calibration.observe)
    monkeypatch.setattr(I, "tree_commit", commit := Mock(wraps = I.tree_commit))
    assert draft.prefetched_tree.tokens.size == 16 and (admitted := scheduled()).tree == 8
    pathsum_engine._round(admitted, pathsum_engine._states())
    observe.assert_called_once_with(rows, list(range(-1, 7)), [-8.0] * 8, rows)
    assert commit.call_args.args[2] == rows
    assert [call.args[1].shape[1] for call in drafter._tree.call_args_list] == [3, 0]


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_pathsum_attention_rounds_history_weights_at_split_boundaries(monkeypatch, dtype):
    from unsloth_zoo.mlx import attention, inference as I
    if not I.nax.nax_available():
        pytest.skip("FP16 history weights need tensor units")
    first, tail, reduce = attention._invariant_kernels(True)
    launch = Mock(side_effect = first)
    monkeypatch.setattr(attention, "_invariant_kernels", lambda half: (launch, tail, reduce) if half else pytest.fail("stock history weights"))
    monkeypatch.setattr(I._VERIFY_STATE, "pathsum", True, raising = False)
    q = mx.broadcast_to(mx.array([-16.0, -1.0], dtype)[None, :, None, None], (1, 2, 8, 256))
    keys = mx.broadcast_to(((mx.arange(280) % 2)[:, None] * (mx.arange(256) == 0)).astype(dtype), (1, 1, 280, 256))
    mx.eval(I._verify_invariant_attention(I._LANE_LOW_ROWS + 1)(q, keys, 1024 * keys, 1.0))
    partials, _ = first(**launch.call_args.kwargs)
    rounded = (mx.exp(q[0, :, 0, 0].astype(mx.float32)) * 32768).astype(mx.float16).astype(mx.float32) / 32768
    assert mx.allclose(partials.reshape(2, 8, 2, 256)[:, :, 0, 0], rounded[:, None] * 1024 * 128, rtol = 1e-5, atol = 0).item()


@pytest.mark.parametrize("keep, accepted", [(4, 2), (5, 4), (8, 7)])
def test_pathsum_sized_tree_commits_each_layers_verified_rows(pathsum_engine, monkeypatch, keep, accepted):
    from unsloth_zoo.mlx import inference as I
    lm, cache, tokens = pathsum_engine.lm, pathsum_engine.cache, list(range(8))
    monkeypatch.setattr(I, "_LANE_LOW_ROWS", 4)
    _chain_verified(lm, cache, tokens[:keep])
    assert I.tree_verify_matches(pathsum_engine, len(tokens))
    tree, paths = _tree_block(list(range(-1, 7)) if keep == 8 else [-1, 0, 0, 0, 3, 0, 5, 6])
    branch, reference, chain = _clone(cache), _clone(cache), paths[accepted]
    logits, tx = _tree_verified(lm, branch, tokens, tree, lambda: keep)
    tapes = tx._unsloth_tapes
    assert [(t.replay.args[0].shape[1], t.has_final) for t in tapes] == [(8, False), (keep, keep <= 4)]
    causal, chain_tx = _tree_verified(lm, reference, chain + [7] * (8 - len(chain)), _tree_block(list(range(-1, 7)))[0], lambda: keep)
    assert _bits(logits[chain], causal[:len(chain)])
    I.tree_commit(tx, branch, chain)
    for tape, expected in zip(tapes, chain_tx._unsloth_tapes, strict = True):
        args = expected.replay.args
        retained = [x[:, :len(chain)] for x in args[:5]]
        assert all(_bits(x[:, chain], y) for x, y in zip(tape.replay.args[:5], retained))
        assert _bits(tape.cache[tape.index], expected.replay.func(*retained, *args[5:], **expected.replay.keywords)[1])
        assert keep == 8 or tape.cache._unsloth_pending_path[-1].tolist() == chain
    chain_tx.abort()


def test_replay_admission_refuses_a_replay_one_bit_off_or_misreading_retained_lengths():
    from functools import partial
    from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update_with_states
    from unsloth_zoo.mlx.inference import _replay_matches
    rows, steps = 3, 4
    q, k, v, a, b, A_log, dt_bias = _recurrence(rows, steps)
    initial = mx.random.normal((rows, *v.shape[2:], k.shape[3]), key = mx.random.key(5))
    stock = gated_delta_update_with_states(q, k, v, a, b, A_log, dt_bias, initial, state_steps = steps - 1)
    replay = partial(gated_delta_update_with_states, q, k, v, a, b, A_log, dt_bias, initial, state_steps = 0)
    bits = stock[2].view(mx.uint32)
    nudged = mx.where(mx.arange(bits.size).reshape(bits.shape) == 7, bits + 1, bits).view(mx.float32)
    assert _replay_matches(stock, replay, None, initial)
    assert not _replay_matches((*stock[:2], nudged), replay, None, initial)
    assert not _replay_matches(stock, lambda mask: replay(mask = None), None, initial)
    # Rows all retaining the first row's length, or retaining one step where they retained none.
    assert not _replay_matches(stock, lambda mask: replay(mask = None if mask is None else mx.broadcast_to(mask[:1], mask.shape)), None, initial)
    assert not _replay_matches(stock, lambda mask: replay(mask = None if mask is None else mask | (mx.arange(steps) == 0)), None, initial)


def test_a_block_on_an_entry_state_of_another_batch_commits_what_stock_commits(monkeypatch):
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen3_5 import gated_delta
    from mlx_vlm.speculative.cache_state import start_speculative_cache
    from unsloth_zoo.mlx import inference
    route = inference._taped_update(gated_delta.gated_delta_update, gated_delta.gated_delta_update_with_states)
    inputs = _recurrence(3, 4)

    def committed(tapes):
        entry = ArraysCache(2)
        entry[1] = mx.full((1, *inputs[2].shape[2:], inputs[1].shape[3]), 10.0)
        transaction = start_speculative_cache([entry], 4)
        monkeypatch.setattr(inference._VERIFY_STATE, "tapes", tapes, raising = False)
        route(*inputs, cache = entry)
        if tapes:
            transaction.__class__ = inference._taped_transaction_class(type(transaction))
            transaction._unsloth_tapes = tapes
        transaction.commit([0, 1, 4])
        return entry[1]
    monkeypatch.setattr(inference, "_TAPE_VERDICTS", {})
    stock, tapes = committed(None), []
    committed([])
    assert mx.array_equal(stock[0], mx.full(stock.shape[1:], 10.0)).item()
    assert mx.array_equal(stock.view(mx.uint8), committed(tapes).view(mx.uint8)).item() and not tapes
    assert not inference._TAPE_VERDICTS


def _submissions(monkeypatch):
    submitted, submit = [], mx.async_eval
    monkeypatch.setattr(mx, "async_eval", lambda *arrays: (submit(*arrays), submitted.append(arrays))[0])
    return submitted


def test_a_served_verify_call_submits_each_layer_as_it_is_built(qwen_4bit, monkeypatch):
    import copy
    from unsloth_zoo.mlx import inference
    model, ids, cache = qwen_4bit
    lm, block = model.language_model, mx.array([ids[0][24:29]])
    unscoped, native = copy.copy(lm), {keep: _verified(lm, cache, block, keep) for keep in (0, 3)}
    submitted = _submissions(monkeypatch)
    with inference.exact_speculative_verify(model):
        assert _verified(unscoped, cache, block, 0) and not submitted
        assert all(_same(expected, _verified(lm, cache, block, keep)) for keep, expected in native.items())
        assert len(submitted) == 2 * len(lm.model.layers) and not submitted.clear()
        out = lm(block, cache = _clone(cache), speculative_verify = True, **_captured(lm))
        assert [index for index, (layer,) in enumerate(submitted) if any(layer is hidden for hidden in out.hidden_states)] == _captured(lm)["capture_layer_ids"]
        # A function transformation cannot evaluate, so nothing is submitted.
        assert mx.compile(lambda x: lm(x, cache = _clone(cache), speculative_verify = True).logits)(block).shape[1] == 5
    assert len(submitted) == len(lm.model.layers)


def test_engine_tokens_and_scores_are_unchanged_by_the_verify_scope_over_wide_ragged_rounds(qwen_4bit, monkeypatch):
    from unsloth_zoo.mlx import inference
    from unsloth_zoo.mlx.generate import SamplingParams
    (model, ids, _), _ = qwen_4bit, _serving(monkeypatch)
    ban = lambda history, logits: logits + mx.where(mx.arange(logits.shape[-1]) == 13, -1e9, 0)

    def run():
        scores, first_use, verified = [], [], []
        def scored(engine):
            engine.logprobs, step, record, verify = True, engine.step, engine.controller.record_round, engine._verify
            engine.step = lambda *args: (scores.append(out.logprobs) or out for out in step(*args))
            engine.controller.record_round = lambda *args, **kwargs: first_use.append(kwargs["first_use"]) or record(*args, **kwargs)
            engine._verify = lambda inputs: (work := inference.first_use_work(), out := verify(inputs), verified.append(inference.first_use_work() != work))[1]
        out, drafted, _ = _run(model, [ids[0], ids[1], ids[0]], 96, _script(("copy", 16)), SamplingParams(), processors = {2: [ban]}, patch = scored)
        return out, scores, drafted, (first_use, verified)
    closed, scores, drafted, _ = run()
    inference._VERIFY_VERDICTS.clear()
    # Reset projections earlier tests settled, so the first blocks run their first-use checks.
    monkeypatch.setattr(inference, "_QMV_ROWS_LAYOUTS", {})
    for _, module in model.named_modules():
        vars(module).pop("_unsloth_qmv_rows", None)
    with inference.exact_speculative_verify(model):
        opened = run()
    assert opened[:2] == (closed, scores) and any(scores) and drafted[0][1] > 8 and len({accepted for _, accepted in drafted.values()}) > 1
    # Rounds that ran a first-use check are flagged so the controller leaves them out of its costs.
    assert opened[3][0] == opened[3][1] and any(opened[3][0]) and not all(opened[3][0])


def _decoded(lm, prompt, steps, block):
    from mlx_vlm.models.cache import make_prompt_cache
    cache = make_prompt_cache(lm)
    lm(mx.array([prompt]), cache = cache)
    outs = [lm(mx.array([[token]]), cache = cache, return_hidden = True) for token in steps]
    hidden, _, transaction, logits = lm.speculative_verify_logits(mx.array([block]), run := _clone(cache), lambda logits: logits)
    transaction.commit([len(block)])
    stepped = SimpleNamespace(logits = mx.concatenate([out.logits for out in outs], 1), hidden_states = [mx.concatenate([out.hidden_states[-1] for out in outs], 1)])
    return _state(stepped, cache) + _state(SimpleNamespace(logits = logits, hidden_states = [hidden]), run)


def test_only_a_speculative_qwen4_batch_verifies_narrow_projections_row_by_row(qwen4, monkeypatch):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    operands = tuple(mx.zeros((1, 1, n), dtype) for n, dtype in ((4, mx.uint32), (1, mx.bfloat16), (1, mx.bfloat16)))
    assert all(a.shape[0] == 8 for a in inference._verify_row_weight_views(operands, 8, mx.bfloat16))
    assert inference._verify_row_weight_views(operands, 8, mx.float32) is operands
    (model, ids), rows, kernel = qwen4, [], inference._verify_rows_alone
    lm = model.language_model
    monkeypatch.setattr(inference, "_verify_rows_alone", lambda *a: rows.append(a) or kernel(*a))
    caches = [make_prompt_cache(lm) for _ in ids[:2]]
    for cache, prompt in zip(caches, ids):
        mx.eval(lm(mx.array([prompt[:8]]), cache = cache).logits)
    merged = lambda: [type(a).merge([a, b]) for a, b in zip(*caches)]
    for call in ((), ("speculative",)):
        with inference.inference_scopes(model, call):
            mx.eval(lm(mx.array([[prompt[8]] for prompt in ids[:2]]), cache = merged()).logits)
        assert not rows
    with inference.inference_scopes(model, ("speculative",)):
        lm.speculative_verify_logits(mx.array([prompt[8:11] for prompt in ids[:2]]), merged(), lambda logits: logits)[2].abort()
    assert rows


def test_qwen4_decode_steps_and_verify_blocks_run_the_routed_experts_bit_for_bit(qwen4, monkeypatch):
    from mlx_vlm.models.qwen4_exp import language
    from unsloth_zoo.mlx import inference
    (model, ids), served = qwen4, _serving(monkeypatch)
    lm, native = model.language_model, type(language._QWEN4_BATCH_INVARIANT_FORWARD)
    args = (lm, ids[0][:20], ids[0][20:26], ids[0][26:31])
    expected = _decoded(*args)
    with inference.inference_scopes(model, ()):
        assert type(language._QWEN4_BATCH_INVARIANT_FORWARD) is not native
    with inference.inference_scopes(model, ("speculative",)):
        assert _same(expected, _decoded(*args))
        assert all(layer.mlp._unsloth_moe_routed.verify_plans.get(5) is None for layer in lm.layers)
    assert type(language._QWEN4_BATCH_INVARIANT_FORWARD) is native and "_unsloth_verify_scopes" not in vars(lm)
    admitted = [key for key, verdict in inference._VERIFY_VERDICTS.items() if verdict]
    assert {key[0] for key in admitted} == {(1, 1), "rows alone", "causal chunks"}
    assert any(key[0] == "rows alone" and key[2][0] == 1 for key in admitted)
    assert all(served.count(key) == (6 if key[0] == (1, 1) else 1) * len(lm.layers) for key in admitted if key[0] in ((1, 1), (1, 5)))
    projections = [p for _, p in lm.named_modules() if type(p).__name__ == "QuantizedLinear"]
    for p in projections:
        p.__dict__.pop("_unsloth_qmv_rows", None)
    held = []
    monkeypatch.setattr(model, "generate", lambda *args, **kwargs: held.append("_unsloth_speculative_call" in vars(lm)), raising = False)
    inference.warm_inference(model)
    assert held == [False] and not any(vars(p).get("_unsloth_qmv_rows") for p in projections)
    monkeypatch.setattr(model, "_unsloth_speculates", True, raising = False)
    inference.warm_inference(model)
    assert held == [False, True]
    tags = [vars(p).get("_unsloth_qmv_rows") for p in projections]
    assert projections and all(tags) and any(tag[2] for tag in tags)


def test_batched_qwen4_decode_rows_run_the_plain_moe_bit_for_bit(monkeypatch):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    if inference._plain_moe_kernels(True) is None:
        pytest.skip("verify-width plain MoE kernels need the pinned MLX on a supported Apple GPU")
    model, ids = _qwen4_model(num_experts = 128, num_experts_per_tok = 8)
    monkeypatch.setattr(inference, "_PLAIN_MOE_VERDICTS", {})
    lm = model.language_model
    caches = [make_prompt_cache(lm) for _ in ids]
    for cache, prompt in zip(caches, ids):
        mx.eval(lm(mx.array([prompt[:8]]), cache = cache).logits)
    with inference.inference_scopes(model, ()):
        alone = [lm(mx.array([[prompt[8]]]), cache = _clone(cache)).logits for cache, prompt in zip(caches, ids)]
        batched = lm(mx.array([[prompt[8]] for prompt in ids]), cache = [type(a).merge([a, b]) for a, b in zip(*caches)]).logits
        plans = [layer.mlp._unsloth_moe_routed.batch_plans.get(2) for layer in lm.layers]
        assert all(plan is not None and plan.verdict is True for plan in plans)
    assert mx.array_equal(mx.concatenate(alone).view(mx.uint16), batched.view(mx.uint16))


@pytest.mark.parametrize("width, seqs, tree, trim, simd, scopes, training, outer, mode, raised", [(4, 1, 0, 0, 1, 1, 0, 0, 2, 1), (5, 1, 0, 0, 1, 1, 0, 0, 0, 0), (2, 2, 0, 0, 1, 1, 0, 0, 2, 1), (3, 2, 0, 0, 1, 1, 0, 0, 0, 0), (2, 1, 2, 0, 1, 1, 0, 0, 0, 0), (3, 1, 0, 1, 1, 1, 0, 0, 0, 1), (4, 1, 0, 0, 0, 1, 0, 0, 0, 1),
                                                                                                     (4, 1, 0, 0, 1, 0, 0, 0, 0, 0), (4, 1, 0, 0, 1, 2, 0, 0, 0, 1), (4, 1, 0, 0, 1, 3, 0, 0, 0, 0), (4, 1, 0, 0, 1, 1, 1, 0, 0, 0), (4, 1, 0, 0, 1, 1, 0, 1000, 0, 1), (4, 1, 0, 0, 1, 1, 0, 0, 1, 1)])
def test_narrow_fast_verify_rounds_take_larger_command_buffers(width, seqs, tree, trim, simd, scopes, training, outer, mode, raised):
    # Fast Verify runs only with the lane scope installed at step time; mode 0 swaps cache, 1 and 2 raise.
    I, S, seen = importlib.import_module("unsloth_zoo.mlx.inference"), importlib.import_module("unsloth_zoo.mlx.speculative"), []
    limits, plan = lambda: tuple(map(S._mlx_buffer_setting, ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER"))), S.RoundPlan("round", rows = (S.RowPlan("draft", 7),), trim = True) if trim else S.RoundPlan("round", rows = (S.RowPlan("copy", width - 1),) * seqs, tree = tree)
    controller, drafter = type("C", (S.DraftController,), {"plan": lambda self, *a: plan, "trim": lambda self, *a: S.RoundPlan("round", rows = (S.RowPlan("draft", width - 1),))})(max_depth = 7), SimpleNamespace(catch_up = lambda *a: None, draft = lambda *a: mx.zeros((1, 7), mx.int32), settle = lambda *a: None, fast_verify = scopes in (0, 3))
    with patch.object(I, "fast_verify_requested", lambda m: True), patch.object(I, "fast_verify_covers", lambda m: True): engine = S.SpeculativeEngine(SimpleNamespace(training = training, _unsloth_lane_verify_scopes = int(scopes in (1, 3))), controller, drafter); engine.lm._unsloth_lane_verify_scopes = int(scopes in (1, 2))
    engine.__dict__.update(_cache = [None], _batch_rounds = True, _rows = [SimpleNamespace(uid = i, finished = False, pending = 1, tokens = [1], draft = SimpleNamespace(prefetched = 1), proposer = SimpleNamespace(propose = lambda t, n: [2] * n), emitted = 0, draft_n = 0, draft_n_accepted = 0, logprobs = lambda *a: None, draw = lambda *a: (mx.full((8,), 2), None), take = lambda *a: []) for i in range(seqs)],
                           _states = lambda **k: [], _extend = lambda p, s: p, _tree_plan = lambda p, s: p, _tree_round = lambda p, s: None, _plain = lambda *a: iter(()), _verify = lambda inputs: seen.append((inputs.size, limits())) or (1 / 0 if mode == 1 else mode == 0 and engine._cache.__setitem__(0, object())) or
                           (mx.zeros(inputs.shape + (1,)), None, SimpleNamespace(abort = lambda: mode or seen.append(limits()), validate = lambda p: None, commit = lambda p: seen.append(limits()) or 1 / 0)))
    with patch.object(I, "_simd_matrix_gpu", lambda: simd), mx.config.scoped_update(MLX_MAX_OPS_PER_BUFFER = outer, MLX_MAX_MB_PER_BUFFER = outer) if outer else contextlib.nullcontext(): before = (limits(), pytest.raises(ZeroDivisionError, list, engine.step()) if mode else list(engine.step()), limits())
    assert before[0] == before[2] and engine._round_budget is None and seen == [(width * seqs, limit := tuple(max(x, 400) for x in before[0]) if raised else before[0]), limit][: 0 if tree else 2 - (mode == 1)]


def test_fast_verify_round_limits_cover_one_invariant_reply(monkeypatch):
    from unsloth_zoo.mlx import inference, speculative as s

    names = ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER")
    def limits():
        return tuple(map(s._mlx_buffer_setting, names))

    engine = object.__new__(s.SpeculativeEngine)
    engine.lm = SimpleNamespace()
    engine._tree_round = lambda *_: limits()
    for fast, nax, invariant, n in ((1, 1, 1, 1), (0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, 2)):
        monkeypatch.setattr(inference, "_verify_nax_gpu", lambda: nax)
        monkeypatch.setattr(inference, "_fast_verify_held", lambda lm: fast)
        engine._invariant, engine._rows = invariant, [None] * n
        with mx.config.scoped_update(MLX_MAX_OPS_PER_BUFFER = 50, MLX_MAX_MB_PER_BUFFER = 256):
            with contextlib.ExitStack() as engine._round_budget:
                observed = engine._round(s.RoundPlan("round", tree = 8), [])
                assert observed == ((512, 4096) if fast and invariant and n == 1 else (50, 256))
            assert limits() == (50, 256)


@pytest.mark.parametrize("simd_matrix", [True, False])
def test_fast_verify_lanes_leave_verify_widths_to_the_plain_moe_plan_on_simd_matrix_gpus(simd_matrix, monkeypatch):
    from unsloth_zoo.mlx import inference, matmul
    if inference._plain_moe_kernels(True) is None or not matmul.lane_qmm_available():
        pytest.skip("needs the verify-width plain MoE kernels and the lane kernel")
    model, _ = _qwen4_model(num_experts = 128, num_experts_per_tok = 8)
    monkeypatch.setattr(inference, "_simd_matrix_gpu", lambda: simd_matrix)
    monkeypatch.setattr(inference, "_PLAIN_MOE_VERDICTS", {})
    block = model.language_model.layers[0].mlp
    pair, bindings = (block.shared_expert.gate_proj, block.shared_expert.up_proj), inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
    target = importlib.import_module("mlx_vlm.models.qwen4_exp.language")._QWEN4_BATCH_INVARIANT_FORWARD
    runs, grouped, plain_run, live = [], [], inference._PlainMoE.run, type("Live", (), {})()

    def lanes(x, repacked):   # a live repacked projection anywhere skips the grouped lanes' early exit
        inference.repack._live.update({id(live): live} if repacked else {})
        try:
            return len(inference._lane_projections(pair, x, bindings))
        finally:
            inference.repack._live.pop(id(live), None)
    monkeypatch.setattr(inference._PlainMoE, "run", lambda self, x: runs.append(x.shape[1]) or grouped.extend(
        lanes(x, repacked) for repacked in (False, True)) or plain_run(self, x))
    with inference.inference_scopes(model, ()):
        experts, native = block._unsloth_moe_routed, type(target)._unsloth_verify_native._feed_forward
        decode = mx.random.normal((3, 1, 512), key = mx.random.key(0)).astype(mx.bfloat16)
        batch = lambda: experts.batch(block, decode, lambda: native(target, block, decode))
        assert batch() is not None   # a batched decode plan built before Fast Verify swaps the projection classes
        with inference.row_invariant_lane_projections(model):
            for name in ("serving", "lane"):   # as the verifier's entry sets them for a Fast Verify block
                monkeypatch.setattr(inference._VERIFY_STATE, name, True, raising = False)
            warm = mx.random.normal((1, 6, 512), key = mx.random.key(1)).astype(mx.bfloat16)
            mx.eval(*(p(warm) for p in pair))
            assert len(inference._lane_projections(pair, warm, bindings)) == 2
            served = []
            for rows in (3, 6, 8, 9):
                x = warm if rows == 6 else mx.random.normal((1, rows, 512), key = mx.random.key(rows)).astype(mx.bfloat16)
                out, plan = experts.verify(block, x, lambda: native(target, block, x), target), experts.verify_plans.get(rows)
                # A bitwise verdict: the native reference also ran the projections on stock kernels.
                served.append(out is not None and plan is not None and plan.verdict is True)
                assert vars(block.shared_expert.down_proj).get("_unsloth_lane_qmm") and not inference._lane_low(block.gate, 6)
            assert served == [True, simd_matrix, simd_matrix, False]
            assert batch() is not None
            for name in ("serving", "lane"):
                monkeypatch.setattr(inference._VERIFY_STATE, name, False)
        runs.clear()
        assert batch() is not None and runs == [3]
        experts.plan_sets.clear()   # as in a process whose low-row cutoff is 2 from the start
        with monkeypatch.context() as patch:
            patch.setattr(inference, "_LANE_LOW_ROWS", 2)
            with inference.row_invariant_lane_projections(model):
                x = mx.random.normal((1, 6, 512), key = mx.random.key(6)).astype(mx.bfloat16)
                experts.verify(block, x, lambda: native(target, block, x))
                assert (experts.verify_plans.get(6) is not None) == simd_matrix
                assert batch() is None
        assert batch() is not None and runs == [3, *[6] * simd_matrix, 3]
    assert grouped == [0] * 2 * (5 + 3 * simd_matrix)


@pytest.mark.parametrize("first_raises, low_rows", [(False, None), (True, None), (False, 1)])
def test_warm_inference_settles_each_verify_width_moe_check_for_a_drafted_target(first_raises, low_rows, monkeypatch):
    from unsloth_zoo.mlx import inference
    if inference._plain_moe_kernels(True) is None:
        pytest.skip("verify-width plain MoE kernels need the pinned MLX on a supported Apple GPU")
    model, _ = _qwen4_model(num_experts = 128, num_experts_per_tok = 8)   # routes the plain MoE kernels take
    monkeypatch.setattr(inference, "_PLAIN_MOE_VERDICTS", {})
    if low_rows is not None:   # Fast Verify lanes hold every verify width but verify gives the plan up to 8 rows
        monkeypatch.setattr(inference, "_LANE_LOW_ROWS", low_rows)
        monkeypatch.setattr(inference, "_simd_matrix_gpu", lambda: True)
        monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    # The cached verifier class pins its _VERIFY_VERDICTS, which earlier tests rebind.
    inference._exact_verify_class.cache_clear()
    monkeypatch.setattr(model, "generate", lambda *args, **kwargs: None, raising = False)
    monkeypatch.setattr(inference, "_warm_sparse_prefill", lambda model, **scopes: None)
    if first_raises:
        run, raised = inference._PlainMoE.run, []

        def raises_once(self, x):
            if not raised:
                raised.append(x.shape[1])
                raise RuntimeError("transient")
            return run(self, x)
        monkeypatch.setattr(inference._PlainMoE, "run", raises_once)
    for speculates, settled in ((False, {}), (True, dict.fromkeys(range(2, inference._VERIFY_FUSED_ROWS + 1), True))):
        monkeypatch.setattr(model, "_unsloth_speculates", speculates, raising = False)
        inference.warm_inference(model)
        assert {key[0][1]: verdict for key, verdict in inference._PLAIN_MOE_VERDICTS.items()} == settled


def test_a_qwen4_verify_block_taped_and_fused_commits_what_stock_commits(qwen4, monkeypatch):
    from mlx_vlm.models.cache import ArraysCache, make_prompt_cache
    from unsloth_zoo.mlx import inference
    (model, ids), width = qwen4, 5
    lm, cache = model.language_model, make_prompt_cache(model.language_model)
    lm(mx.array([ids[0][:24]]), cache = cache)
    block, linear = mx.array([ids[0][24 : 24 + width]]), sum(layer.is_linear for layer in lm.layers)

    def verify():
        run = _clone(cache)
        hidden, _, transaction, logits = lm.speculative_verify_logits(block, run, lambda logits: logits)
        return run, transaction, SimpleNamespace(logits = logits, hidden_states = [hidden])

    def verified(keep):
        run, transaction, out = verify()
        transaction.commit([keep]) if keep else transaction.abort()
        return _state(out, run)
    keeps = [2, 1, width - 1, width, 0]
    native = [verified(keep) for keep in keeps]
    monkeypatch.setattr(inference, "_TAPE_VERDICTS", {})
    monkeypatch.setattr(inference, "_VERIFY_GDN_VERDICTS", {})
    fused, block_fn = [], inference._verify_gdn_block
    monkeypatch.setattr(inference, "_verify_gdn_block", lambda *args, **variant: fused.append(variant) or block_fn(*args, **variant))
    with inference.exact_batch_invariant_decode(model):
        assert all(_same(expected, verified(keep)) for keep, expected in zip(keeps, native))
        assert set(inference._TAPE_VERDICTS.values()) == {True} and len(inference._VERIFY_GDN_VERDICTS) == 1 and all(inference._VERIFY_GDN_VERDICTS.values())
        checked = len(fused)
        run, transaction, out = verify()
        taped = [entry for entry in run if "_unsloth_tapes" in vars(entry)]
        assert len(taped) == linear == len(fused) - checked and all(v["l2"] and v["sigmoid"] and v.get("tree") is None and not v.get("pathsum") for v in fused)
        transaction.commit([keeps[0]])
        assert _same(native[0], _state(out, run)) and all(type(entry) is ArraysCache and "_unsloth_tapes" not in vars(entry) for entry in taped)
        run, transaction, _ = verify()
        taped = [entry for entry in run if "_unsloth_tapes" in vars(entry)]
        entry, held = taped[0], taped[0][1]
        entry.start_speculation(width)
        entry.commit_speculation([2])
        assert entry[1] is held and type(entry) is ArraysCache
        transaction.abort()
        assert not any("_unsloth_tapes" in vars(entry) or type(entry) is not ArraysCache for entry in taped)
        for name in ("update_recurrent", "commit_speculation", "abort_speculation"):
            with monkeypatch.context() as patch:
                patch.setattr(ArraysCache, name, (lambda method: lambda self, *args, **kwargs: method(self, *args, **kwargs))(getattr(ArraysCache, name)))
                run, transaction, _ = verify()
                assert not any("_unsloth_tapes" in vars(entry) for entry in run), name
                transaction.abort()
        fits, fit = [], inference._verify_gdn_fits
        monkeypatch.setattr(inference, "_verify_gdn_fits", lambda *args: fits.append(args) or fit(*args))
        lm(mx.array([[ids[0][24]]]), cache = _clone(cache))
        assert not fits and verify() and len(fits) == linear
        next_block = mx.array([ids[0][26:31]])
        warm, predecessor, _ = verify()
        predecessor.commit([2])
        next_logits = lm.speculative_verify_logits(next_block, warm, lambda x: x)[3]
        folds, fold = [], inference._verify_gdn_folded_block
        monkeypatch.setattr(inference, "_verify_gdn_folded_block", lambda *args, **kwargs: folds.append(args) or fold(*args, **kwargs))
        for keep, expected in zip(keeps, native):
            copied = _clone(cache)
            deferred = {}
            retained = mx.array([keep], mx.uint32)
            with inference._defer_gdn_replay(deferred, retained):
                hidden, _, tx, logits = inference._verify_with_lazy_replay(lm, block, copied, lambda x: x)
                assert tx._unsloth_tapes and not any("_unsloth_tapes" in vars(entry) for entry in copied)
                if keep:
                    assert tx._unsloth_commit_single(keep)
                else:
                    tx.abort()
            if keep == 2:
                taken, submit = [], inference._HELD_MX.async_eval

                def counted(*arrays):
                    queued = inference._VERIFY_STATE.prefix_states
                    before = len(queued)
                    submit(*arrays)
                    taken.append(before - len(queued))
                monkeypatch.setattr(inference._HELD_MX, "async_eval", counted)
                with inference._defer_gdn_replay(deferred):
                    _, _, next_tx, folded = inference._verify_with_lazy_replay(lm, next_block, copied, lambda x: x)
                    monkeypatch.setattr(inference._HELD_MX, "async_eval", submit)
                    assert taken == [1] * len(lm.layers) and inference._VERIFY_STATE.prefix_states is None
                    assert len(folds) == linear
                    assert _bits(folded, next_logits)
                    next_tx.abort()
            if 0 < keep < width:
                assert deferred and all(tape[3] is retained for tape in deferred.values())
            inference._materialize_all_deferred(deferred)
            assert not deferred and not tx.active
            assert _same(expected, _state(SimpleNamespace(logits = logits, hidden_states = [hidden]), copied))


def test_qwen4_decode_steps_run_gated_delta_on_the_fused_block_bit_for_bit(qwen4, monkeypatch, caplog):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    (model, ids), linear = qwen4, sum(layer.is_linear for layer in qwen4[0].language_model.layers)
    lm, cache = model.language_model, make_prompt_cache(model.language_model)
    lm(mx.array([ids[0][:24]]), cache = cache)
    for entry in (entry for entry in cache if type(entry).__name__ == "ArraysCache"):
        entry.left_padding = mx.array([0])  # a batch's padding bookkeeping, which each step must advance

    def decoded():
        run = _clone(cache)
        logits = [lm(mx.array([[token]]), cache = run).logits for token in ids[0][24:28]]
        return _state(SimpleNamespace(logits = logits, hidden_states = None), run)
    native, step_fn, steps = decoded(), inference._decode_step, []
    monkeypatch.setattr(inference, "_DECODE_GDN_VERDICTS", {})
    monkeypatch.setattr(inference, "_decode_step", lambda *args, **variant: steps.append((args[0].shape, variant)) or step_fn(*args, **variant))
    with inference.exact_batch_invariant_decode(model):
        assert _same(native, decoded())
    assert list(inference._DECODE_GDN_VERDICTS.values()) == [True] and len(steps) == 4 * linear
    assert steps[0] == ((1, 3, steps[0][0][2]), {"l2": True, "sigmoid": True})
    bcache, n = make_prompt_cache(model.language_model), min(len(ids[0]), len(ids[1])) - 2
    lm(mx.array([ids[0][:n], ids[1][:n]]), cache = bcache)
    bstep = lambda: (lambda r: _state(SimpleNamespace(logits = [lm(mx.array([[ids[0][n]], [ids[1][n]]]), cache = r).logits], hidden_states = None), r))(_clone(bcache))
    bnative = bstep()
    with inference.exact_batch_invariant_decode(model):
        assert _same(bnative, bstep()) and steps[-1][0][0] == 2
    first_lin = next(layer.linear_attn for layer in lm.layers if layer.is_linear)
    monkeypatch.setattr(inference, "_DECODE_GDN_VERDICTS", {})
    monkeypatch.setattr(inference, "_decode_step", lambda *args, **variant: (lambda w, y, s: (w, y + 1, s))(*step_fn(*args, **variant)))
    with monkeypatch.context() as zero_out:
        zero_out.setattr(first_lin, "out_proj", lambda x: mx.zeros((*x.shape[:-1], lm.args.hidden_size), x.dtype))
        with caplog.at_level("WARNING"), inference.exact_batch_invariant_decode(model):
            lm(mx.array([[ids[0][24]]]), cache = _clone(cache))
    assert list(inference._DECODE_GDN_VERDICTS.values()) == [False] and "fused gated-delta decode step differs" in caplog.text
    with inference.exact_batch_invariant_decode(model):
        assert _same(native, decoded())


def test_exact_verify_class_cache_tracks_late_imports_and_contract_patches(qwen4, monkeypatch):
    import sys
    from mlx_vlm.models.cache import ArraysCache, make_prompt_cache
    from mlx_vlm.models.qwen3_5 import speculative_verifier as q35_verifier
    from mlx_vlm.models.qwen4_exp import language as q4_lang
    from unsloth_zoo.mlx import inference
    model, ids = qwen4
    lm = model.language_model
    cache = make_prompt_cache(lm)
    lm(mx.array([ids[0][:24]]), cache = cache)

    saved_cs = sys.modules.get("mlx_vlm.speculative.cache_state")
    saved_gd = sys.modules.get("mlx_vlm.models.qwen3_5.gated_delta")
    with monkeypatch.context() as patch:
        patch.delitem(sys.modules, "mlx_vlm.speculative.cache_state", raising = False)
        patch.delattr(sys.modules["mlx_vlm.speculative"], "cache_state", raising = False)
        with inference.exact_batch_invariant_decode(model):
            cls_no_cs = type(q4_lang._QWEN4_BATCH_INVARIANT_FORWARD)
            assert "mlx_vlm.speculative.cache_state" not in sys.modules
        patch.delitem(sys.modules, "mlx_vlm.models.qwen3_5.gated_delta", raising = False)
        patch.delattr(sys.modules["mlx_vlm.models.qwen3_5"], "gated_delta", raising = False)
        with inference.exact_batch_invariant_decode(model):
            cls_missing = type(q4_lang._QWEN4_BATCH_INVARIANT_FORWARD)
            assert "_gated_delta" not in vars(cls_missing)
    assert sys.modules.get("mlx_vlm.speculative.cache_state") is saved_cs
    assert sys.modules.get("mlx_vlm.models.qwen3_5.gated_delta") is saved_gd
    with inference.exact_batch_invariant_decode(model):
        assert type(q4_lang._QWEN4_BATCH_INVARIANT_FORWARD) not in (cls_no_cs, cls_missing)

    with monkeypatch.context() as patch:
        patch.setattr(q35_verifier, "gated_delta_update", lambda *a, **kw: None)
        with inference.exact_batch_invariant_decode(model):
            cls_alias = type(q4_lang._QWEN4_BATCH_INVARIANT_FORWARD)
            assert "_gated_delta" not in vars(cls_alias)
    with inference.exact_batch_invariant_decode(model):
        cls_restored = type(q4_lang._QWEN4_BATCH_INVARIANT_FORWARD)
        assert cls_restored is not cls_alias and "_gated_delta" in vars(cls_restored)

    orig_norm = q35_verifier.Qwen3_5BatchInvariantForward.__dict__["_normalize_gated_delta_qk"]
    raw_fn = orig_norm.__func__
    alt_norm = staticmethod(type(raw_fn)(raw_fn.__code__, raw_fn.__globals__, raw_fn.__name__, raw_fn.__defaults__, raw_fn.__closure__))
    with monkeypatch.context() as patch:
        patch.setattr(q35_verifier.Qwen3_5BatchInvariantForward, "_normalize_gated_delta_qk", alt_norm)
        with inference.exact_batch_invariant_decode(model):
            cls_before = type(q4_lang._QWEN4_BATCH_INVARIANT_FORWARD)
    monkeypatch.setattr(inference, "_DECODE_GDN_VERDICTS", {})
    monkeypatch.setattr(inference, "_VERIFY_GDN_VERDICTS", {})
    monkeypatch.setattr(inference, "_TAPE_VERDICTS", {})
    with inference.exact_batch_invariant_decode(model):
        cls_after = type(q4_lang._QWEN4_BATCH_INVARIANT_FORWARD)
        assert cls_after is not cls_before and "_gated_delta" in vars(cls_after)
        run = _clone(cache)
        lm(mx.array([[ids[0][24]]]), cache = run)
        assert list(inference._DECODE_GDN_VERDICTS.values()) == [True]
        _, _, tx, _ = lm.speculative_verify_logits(mx.array([ids[0][25:29]]), run, lambda lg: lg)
        tx.abort()
        assert len(inference._VERIFY_GDN_VERDICTS) == 1 and all(inference._VERIFY_GDN_VERDICTS.values())
    info = inference._exact_verify_class.cache_info()
    for _ in range(2):  # each QSA scope entry installs a new selection route
        with inference.fused_qsa_attention(model), inference.exact_batch_invariant_decode(model):
            assert inference._exact_route_native(q4_lang.Qwen4ExpQSAIndexer.select_from_projected) is not None
    after = inference._exact_verify_class.cache_info()
    assert after.misses == info.misses and after.hits >= info.hits + 2

    mask = q4_lang._create_qwen3_5_attention_mask

    class Adapter:  # equal stand-ins still have to reach the held copy
        __eq__, __hash__ = lambda self, other: True, lambda self: 0
        __call__ = lambda self, *args: mask(*args)
    with monkeypatch.context() as patch:
        for _ in range(2):
            patch.setattr(q4_lang, "_create_qwen3_5_attention_mask", Adapter())
            with inference.exact_batch_invariant_decode(model):
                held = vars(type(q4_lang._QWEN4_BATCH_INVARIANT_FORWARD))["_model"]
                assert held.__globals__["_create_qwen3_5_attention_mask"] is q4_lang._create_qwen3_5_attention_mask
    with inference.exact_batch_invariant_decode(model):
        plain = type(q4_lang._QWEN4_BATCH_INVARIANT_FORWARD)
    with monkeypatch.context() as patch:
        patch.setattr(q35_verifier, "hasattr", hasattr, raising = False)  # a global the taped gated delta reads
        with inference.exact_batch_invariant_decode(model):
            assert type(q4_lang._QWEN4_BATCH_INVARIANT_FORWARD) is not plain

    with monkeypatch.context() as patch:
        patch.setattr(ArraysCache, "record_speculative_window", lambda *args: None)
        with inference.exact_batch_invariant_decode(model):
            patched = type(q4_lang._QWEN4_BATCH_INVARIANT_FORWARD)
    with inference.exact_batch_invariant_decode(model):
        assert type(q4_lang._QWEN4_BATCH_INVARIANT_FORWARD) is not patched


def test_qwen4_attention_fuses_qkv_and_prep_qk_bit_for_bit(monkeypatch, caplog):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    model, ids = _qwen4_model(head_dim = 256)
    lm = model.language_model
    full_attn = sum(not layer.is_linear for layer in lm.layers)
    cache = make_prompt_cache(lm)
    lm(mx.array([ids[0][:24]]), cache = cache)

    def decoded():
        run = _clone(cache)
        logits = [lm(mx.array([[token]]), cache = run).logits for token in ids[0][24:28]]
        return _state(SimpleNamespace(logits = logits, hidden_states = None), run)

    native, qkv_fn, qk_kernel = decoded(), inference._fused_decode_linears, inference._prep_qk_kernel()
    qkv_calls, qk_calls = [], []
    monkeypatch.setattr(inference, "_PREP_QK_VERDICTS", {})
    monkeypatch.setattr(inference, "_FUSED_LINEARS_VERDICTS", {})
    monkeypatch.setattr(inference, "_fused_decode_linears", lambda linears, x, *a, **kw: (
        out := qkv_fn(linears, x, *a, **kw), out is not None and qkv_calls.append(len(linears)))[0])
    monkeypatch.setattr(inference, "_prep_qk_kernel", lambda: (lambda **kw: (qk_calls.append(kw["output_shapes"]), qk_kernel(**kw))[1]))
    with inference.dense_prefill_linear(model), inference.exact_batch_invariant_decode(model):
        assert _same(native, decoded())
    assert list(inference._PREP_QK_VERDICTS.values()) == [True]
    assert {k[0] for k in inference._FUSED_LINEARS_VERDICTS} == {2, 3} and all(inference._FUSED_LINEARS_VERDICTS.values())
    assert qkv_calls.count(3) == 4 * full_attn and len(qk_calls) == 4 * full_attn
    wrapped_keys = set(inference._FUSED_LINEARS_VERDICTS)
    warm, warm_qk = dict(inference._FUSED_LINEARS_VERDICTS), dict(inference._PREP_QK_VERDICTS)
    with inference.exact_batch_invariant_decode(model):
        assert _same(native, decoded())
    assert len(inference._FUSED_LINEARS_VERDICTS) == 4 and set(inference._FUSED_LINEARS_VERDICTS) > wrapped_keys
    attn = next(layer.self_attn for layer in lm.layers if not layer.is_linear)
    import sys, mlx.nn as nn
    language, warm_keys = sys.modules[type(attn.q_norm).__module__], set(inference._FUSED_LINEARS_VERDICTS)
    with monkeypatch.context() as patch:  # a native rebound after a warm verdict is checked again
        patch.setattr(language, "_qwen4_rms_norm", lambda *a, f = language._qwen4_rms_norm: f(*a))
        patch.setattr(nn.QuantizedLinear, "__call__", lambda self, x, f = nn.QuantizedLinear.__call__: f(self, x))
        with inference.exact_batch_invariant_decode(model):
            assert _same(native, decoded())
    assert len(inference._PREP_QK_VERDICTS) == 2 and all(inference._PREP_QK_VERDICTS.values())
    assert {k[0] for k in set(inference._FUSED_LINEARS_VERDICTS) - warm_keys} == {2, 3} and all(inference._FUSED_LINEARS_VERDICTS.values())
    bindings = inference._resolved_bindings(inference._PREP_QK_CONTRACT)
    x3d = mx.random.normal((2, 3, lm.args.hidden_size), key = mx.random.key(9)).astype(mx.bfloat16)
    pos3 = mx.array([[[10, 11, 12], [20, 21, 22]], [[30, 31, 32], [40, 41, 42]], [[50, 51, 52], [60, 61, 62]]], mx.int32)
    q_p, k_p, v_p = attn.q_proj(x3d), attn.k_proj(x3d), attn.v_proj(x3d)
    c_ref, c_fus = make_prompt_cache(lm)[-1], make_prompt_cache(lm)[-1]
    ref_out = attn._prepare_projected_qkv(q_p, k_p, v_p, c_ref, pos3, None, None)[:4]
    fus_out = inference._prepare_qkv_fused(attn, q_p, k_p, v_p, c_fus, pos3, bindings)
    assert fus_out is not None and inference._PREP_QK_VERDICTS
    c_fus2 = make_prompt_cache(lm)[-1]
    fus_out2 = inference._prepare_qkv_fused(attn, q_p, k_p, v_p, c_fus2, pos3, bindings)
    assert all(mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item() for a, b in zip(ref_out, fus_out2))

    def verified(width):
        run = _clone(cache)
        hidden, _, transaction, logits = lm.speculative_verify_logits(mx.array([ids[0][24 : 24 + width]]), run, lambda lg: lg)
        transaction.abort()
        return _state(SimpleNamespace(logits = logits, hidden_states = [hidden]), run)
    with inference.exact_batch_invariant_decode(model):
        qk_calls.clear()
        verified(5)
        assert not qk_calls
    from unsloth_zoo.mlx import matmul
    if matmul.lane_qmm_available():
        with inference.exact_batch_invariant_decode(model), inference.row_invariant_lane_projections(model):
            for width in (3, 5):
                with monkeypatch.context() as patch:
                    patch.setattr(inference, "_PREP_QK_VERIFY_MIN_ROWS", 99)
                    stock = verified(width)
                qk_calls.clear()
                assert _same(stock, verified(width)) and _same(stock, verified(width))
                assert qk_calls == [[(1, h, width, attn.head_dim) for h in (attn.num_attention_heads, attn.num_key_value_heads)]] * 2 * full_attn
    qkv_calls.clear()
    qk_calls.clear()
    monkeypatch.setenv("UNSLOTH_MLX_FUSED_QWEN4_ATTN", "0")
    with inference.dense_prefill_linear(model), inference.exact_batch_invariant_decode(model):
        assert _same(native, decoded())
    assert not qkv_calls and not qk_calls
    monkeypatch.delenv("UNSLOTH_MLX_FUSED_QWEN4_ATTN")
    monkeypatch.setattr(inference, "_PREP_QK_VERDICTS", {})
    monkeypatch.setattr(inference, "_prep_qk_kernel", lambda: (lambda **kw: (lambda q, k: (q + 1, k))(*qk_kernel(**kw))))
    with caplog.at_level("WARNING"), inference.exact_batch_invariant_decode(model):
        assert _same(native, decoded())
    assert list(inference._PREP_QK_VERDICTS.values()) == [False] and "fused Qwen4 QK prep kernel differs" in caplog.text
    orig_qmm, fused_h = mx.quantized_matmul, sum(p.weight.shape[0] for p in (attn.q_proj, attn.k_proj, attn.v_proj))
    for mode in ("mismatch", "error"):
        monkeypatch.setattr(inference, "_FUSED_LINEARS_VERDICTS", {})
        with monkeypatch.context() as patch:
            patch.setattr(mx, "quantized_matmul", lambda x, w, *a, **kw: (
                (_ for _ in ()).throw(RuntimeError("boom")) if mode == "error" else orig_qmm(x, w, *a, **kw) + 1
            ) if w.shape[0] == fused_h else orig_qmm(x, w, *a, **kw))
            with caplog.at_level("WARNING"), inference.exact_batch_invariant_decode(model):
                assert _same(native, decoded())
        assert [v for k, v in inference._FUSED_LINEARS_VERDICTS.items() if k[0] == 3] == [False]
    monkeypatch.setattr(inference, "_FUSED_LINEARS_VERDICTS", warm)
    for proj in (layer.self_attn.q_proj for layer in lm.layers if not layer.is_linear):
        vars(proj).pop("_unsloth_fused_decode_linears", None)
    eval_ = mx.eval
    with monkeypatch.context() as patch:  # a warm layer whose fused weights fail only once evaluated
        patch.setattr(mx, "eval", lambda *a: (_ for _ in ()).throw(RuntimeError("[metal::malloc] boom"))
                      if any(getattr(x, "dtype", None) == mx.uint32 and x.shape[0] == fused_h for x in a) else eval_(*a))
        with inference.exact_batch_invariant_decode(model):
            assert _same(native, decoded())
    assert False in [v for k, v in inference._FUSED_LINEARS_VERDICTS.items() if k[0] == 3]
    qk_calls.clear()
    monkeypatch.setattr(inference, "_PREP_QK_VERDICTS", dict(warm_qk))  # overrides must not reuse a warm verdict
    stock_prep = type(attn)._prepare_projected_qkv
    overridden = type("Overridden", (type(attn),), {"_prepare_projected_qkv": lambda self, *a, **kw: stock_prep(self, *a, **kw)})
    for layer in (layer for layer in lm.layers if not layer.is_linear):
        monkeypatch.setattr(layer.self_attn, "__class__", overridden)
    with inference.exact_batch_invariant_decode(model):
        assert _same(native, decoded())
    assert inference._PREP_QK_VERDICTS == warm_qk
    monkeypatch.setattr(attn, "__class__", type(attn).__mro__[1])
    monkeypatch.setattr(attn.rotary_emb, "__class__", type("Shifted", (type(attn.rotary_emb),), {}))
    with inference.exact_batch_invariant_decode(model):
        assert _same(native, decoded())
    assert inference._PREP_QK_VERDICTS == warm_qk
    monkeypatch.setattr(attn.rotary_emb, "__class__", type(attn.rotary_emb).__mro__[1])
    monkeypatch.setattr(attn.rotary_emb, "apply_rotary", lambda *a, f = attn.rotary_emb.apply_rotary, **kw: f(*a, **kw))
    with inference.exact_batch_invariant_decode(model):
        assert _same(native, decoded())
    assert inference._PREP_QK_VERDICTS == warm_qk
    monkeypatch.delattr(attn.rotary_emb, "apply_rotary")
    monkeypatch.setattr(type(attn.rotary_emb), "apply_rotary", lambda self, *a, f = type(attn.rotary_emb).apply_rotary, **kw: f(self, *a, **kw))
    with inference.exact_batch_invariant_decode(model):
        assert _same(native, decoded())
    assert inference._PREP_QK_VERDICTS == warm_qk


@pytest.mark.parametrize("parts", [4, 128, 129])  # releases split in 128; past nine shards they are packed into nine runs
def test_resident_ple_lookup_reads_the_stock_rows_on_the_gpu_bit_for_bit(qwen4, monkeypatch, parts):
    import numpy as np
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.models.qwen4_exp import language
    from unsloth_zoo.mlx import inference
    from unsloth_zoo.mlx.generate import generation_mode
    model, ids = qwen4 if parts == 4 else _qwen4_model(split_ngram_parts = parts)
    ngram = next(module for _, module in model.language_model.named_modules() if isinstance(module, language.Qwen4ExpNGramEmbedding))
    table, starts, sizes, lm = ngram.ngram_embedding, np.asarray(ngram.ngram_heads_offsets), np.asarray(ngram.ngram_heads_vocab_sizes), model.language_model
    spans = np.diff(np.searchsorted(table.shard_offsets, np.stack([starts, starts + sizes - 1]), side = "right"), axis = 0)[0] + 1
    assert spans.max() == {4: 2, 128: 9, 129: 10}[parts]
    per = -(-parts // inference._PLE_WINDOW)
    # A later head's ids straddle a run edge; the second row past it dequantizes to -0.0.
    head, edge = next((h, e) for e in table.shard_offsets[per:-1:per] for h in range(1, len(starts)) if starts[h] < e < starts[h] + sizes[h])
    shard = table.shards[table.shard_offsets.index(edge)]
    for name in ("scales", "biases"):
        monkeypatch.setitem(shard, name, mx.where(mx.arange(shard[name].shape[0])[:, None] == 1, -0.0, shard[name]))
    rows = starts + np.random.default_rng(0).integers(0, sizes, (2, 3, len(starts)))
    rows[0, :, head] = edge - 1, edge, edge + 1
    rows[1, :2, spans.argmax()] = starts[spans.argmax()], starts[spans.argmax()] + sizes[spans.argmax()] - 1
    def forward(width):
        lm(mx.array([ids[0][:20]]), cache = (cache := make_prompt_cache(lm)))
        return lm(mx.array([ids[0][20 : 20 + width]]), cache = cache).logits
    native, lookups = [table(mx.array(rows)), *map(forward, (1, 5, 16))], Mock(wraps = inference._ple_lookup)
    monkeypatch.setattr(inference, "_ple_lookup", lookups)
    monkeypatch.setattr(inference, "_ple_bound_rows", bound := Mock(wraps = inference._ple_bound_rows))
    with inference.singleton_quantized_decode(model), inference.resident_ple_lookup(model):
        assert vars(shard).get("_unsloth_singleton_scopes") and all(map(_bits, native, [table(mx.array(rows)), *map(forward, (1, 5, 16))])) and lookups.call_count == 7
        runs = [table.shards[first : first + per] for first in range(0, parts, per)]
        assert len(runs) <= inference._PLE_WINDOW and all(inference._ple_packed([s[name] for s in run]) for run in runs for name in inference._PLE_FIELDS)
        with monkeypatch.context() as patch:
            patch.setattr(inference._VERIFY_STATE, "lane", True, raising = False)
            patch.setattr(inference, "_PLE_LOOKUP_VERDICTS", {})
            patch.setattr(inference, "_ple_lookup_kernel", kernels := Mock(wraps = inference._ple_lookup_kernel))
            assert _bits(table(mx.array(rows[:1])), native[0][:1]) and _bits(table(mx.array(rows[:1])), native[0][:1])
            assert [call.args[1] for call in kernels.call_args_list] == [True, True] and list(inference._PLE_LOOKUP_VERDICTS.values()) == [True]
            inference._PLE_LOOKUP_VERDICTS.update({key: False for key in inference._PLE_LOOKUP_VERDICTS})
            assert _bits(table(mx.array(rows[:1])), native[0][:1]) and lookups.call_count == 8
        for owner, name, value in ((shard, "weight", shard["weight"] + 0), (language.ShardedEmbedding, "__call__", functools.wraps(stock := language.ShardedEmbedding.__call__)(lambda *args: stock(*args)))):
            with monkeypatch.context() as patch:
                patch.setattr(owner, name, value)
                assert _bits(table(mx.array(rows)), native[0]) and lookups.call_count == 8
    built = bound.call_count
    for call in (("batch",), ("batch", "speculative")):
        with generation_mode(model, call = call):
            assert _bits(table(mx.array(rows)), native[0])
    assert bound.call_count == built and built > 0
    with monkeypatch.context() as patch:
        for i, (owner, key, value) in enumerate(((table, "shards", [copy.copy(other) if other is shard else other for other in table.shards]),
                                                 (table.shards[0], "weight", table.shards[0]["weight"] + 0), (ngram, "ngram_heads_offsets", ngram.ngram_heads_offsets + 0))):
            patch.setitem(owner, key, value)
            with inference.resident_ple_lookup(model):
                assert _bits(table(mx.array(rows)), native[0]) and lookups.call_count == (11 + i) and bound.call_count == (2 + i) * built
    with pytest.raises(KeyError), inference.resident_ple_lookup(model):
        with inference.resident_ple_lookup(model):
            pass
        assert _bits(table(mx.array(rows)), native[0]) and lookups.call_count == 14
        raise KeyError
    assert type(table) is language.ShardedEmbedding


@pytest.mark.parametrize("fault", [None, "history", "indices", "launch", pytest.param("failed_buffer", marks = pytest.mark.xfail(raises = RuntimeError, strict = True))])
def test_ple_verify_hash_and_strided_lookup_match_causal_history(qwen4, monkeypatch, fault):
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpNGramEmbedding
    from unsloth_zoo.mlx import inference

    model, ids = qwen4
    ngram = next(m for _, m in model.named_modules() if type(m) is Qwen4ExpNGramEmbedding)
    raw = inference._ple_hash_rows

    def hash_with_fault(module, block, prefix):
        if block.shape[1] != 5:
            return raw(module, block, prefix)
        if fault in ("launch", "failed_buffer"):
            raise RuntimeError("invalid launch" if fault == "launch" else inference._FAILED_BUFFER)
        history, indices = raw(module, block, prefix)
        if fault == "history":
            return history + (mx.arange(history.shape[-1]) == history.shape[-1] - 1), indices
        return history, indices[:, ::-1]

    hash_rows = Mock(side_effect = hash_with_fault)
    lookup = Mock(wraps = inference._ple_lookup_kernel)
    monkeypatch.setattr(inference, "_ple_hash_rows", hash_rows)
    monkeypatch.setattr(inference, "_ple_lookup_kernel", lookup)
    monkeypatch.setattr(inference, "_PLE_HASH_VERDICTS", {})
    monkeypatch.setattr(inference, "_PLE_LOOKUP_VERDICTS", {})
    monkeypatch.setattr(inference._VERIFY_STATE, "serving", True, raising = False)
    known = mx.full((1, ngram.context_len), 19, mx.int64)
    cases = ((4, None, False), (8, known, False)) if fault is None else ((4, None, False), (5, None, False), (5, None, True))
    for width, prefix, reverse in cases:
        block = mx.array([ids[0][:width]])
        native, fused = ArraysCache(4), ArraysCache(4)
        native[3] = fused[3] = prefix
        if fault is None:
            block[0, 1] = ngram.eos_token_id
            for cache in (native, fused):
                cache.start_speculation(width)
        block = block[:, ::-1] if reverse else block
        expected = ngram(block, native)
        with inference.resident_ple_lookup(model):
            with inference.resident_ple_lookup(model):
                assert _bits(ngram(input_ids = block, cache = fused), expected)
            assert _bits(fused[3], native[3])
        if fault is None:
            for cache in (native, fused):
                cache.commit_speculation([1])
            assert _bits(fused[3], native[3])
        assert type(ngram) is Qwen4ExpNGramEmbedding
    assert [call.args[1].shape[1] for call in hash_rows.call_args_list] == ([4, 8] if fault is None else [4, 5])
    assert list(inference._PLE_HASH_VERDICTS.values()) == ([True, True] if fault is None else [True, False])
    if fault is not None:
        return
    assert [call.args[1:] for call in lookup.call_args_list] == [(), ()]
    table = ngram.ngram_embedding
    rows = (ngram.ngram_heads_offsets + mx.arange(5)[:, None])[None]
    stock = table(rows)
    inference._PLE_LOOKUP_VERDICTS.clear()
    with inference.resident_ple_lookup(model):
        assert _bits(table(rows[:, :1]), stock[:, :1])
        assert _bits(table(rows), stock)
        assert _bits(table(rows[:, ::-1]), stock[:, ::-1])
        assert _bits(table(rows[:, -1:]), stock[:, -1:])
    assert lookup.call_count == 6 and list(inference._PLE_LOOKUP_VERDICTS.values()) == [True]


def test_ple_runs_leave_the_shards_alone_when_packing_fails(monkeypatch):
    from mlx_vlm.models.qwen4_exp import language
    from unsloth_zoo.mlx import inference
    model, _ = _qwen4_model(split_ngram_parts = 129)
    ngram = next(module for _, module in model.language_model.named_modules() if isinstance(module, language.Qwen4ExpNGramEmbedding))
    shards = ngram.ngram_embedding.shards
    before = [[shard[name] for name in inference._PLE_FIELDS] for shard in shards]
    monkeypatch.setattr(mx, "eval", Mock(side_effect = RuntimeError("out of memory")))
    with pytest.raises(RuntimeError):
        inference._ple_runs(shards)
    assert all(shard[name] is array for shard, arrays in zip(shards, before) for name, array in zip(inference._PLE_FIELDS, arrays))


def test_disk_ple_read_ahead_reads_the_next_chunks_rows(qwen4, monkeypatch):
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpNGramEmbedding
    from unsloth_zoo.mlx import inference, offload

    model, ids = qwen4
    ngram = next(m for _, m in model.named_modules() if type(m) is Qwen4ExpNGramEmbedding)
    table, ctx, eos = ngram.ngram_embedding, ngram.context_len, ngram.eos_token_id
    prompt = ids[0][:50]
    prompt[9] = prompt[38] = eos
    prompt[47] += 1
    monkeypatch.setattr(offload, "DiskEmbedding", type(table))
    monkeypatch.setattr(table, "_cache", object(), raising = False)
    monkeypatch.setattr(table, "prepare", prefetch := Mock(side_effect = lambda ids: ids), raising = False)
    monkeypatch.setattr(table, "prepared", prepared := Mock(return_value = None), raising = False)
    monkeypatch.setattr(inference, "_PLE_AHEAD_TOKENS", 4)

    def stock_rows(start, end):
        probe = inference._PLEHashProbe(ngram, mx.array([([eos] * ctx + prompt)[start:start + ctx]], mx.int64))
        Qwen4ExpNGramEmbedding.__call__(probe, mx.array([prompt[start:end]]), probe)
        return probe.indices.tolist()

    calls, chained, ours, xors, shift = ((0, 20), (20, 40), (29, 49), (0, 3)), ArraysCache(4), ArraysCache(4), [], Qwen4ExpNGramEmbedding._shift_right_ignore_eos
    expected = [ngram(mx.array([prompt[a:b]]), chained if b in (20, 40) else ArraysCache(4)) for a, b in calls] + [ngram(floats := mx.array([prompt[:20]], mx.bfloat16), ArraysCache(4))]
    monkeypatch.setattr(mx, "bitwise_xor", lambda *args, xor = mx.bitwise_xor, **kw: xors.append(1) or xor(*args, **kw))
    monkeypatch.setattr(inference, "_PLE_HASH_VERDICTS", {})
    monkeypatch.setattr(inference, "_PLE_WINDOW_VERDICTS", {})
    with inference.disk_ple_read_ahead(model):
        inference.note_prefill_prompt(model, prompt)
        for (start, end), want in zip(calls, expected):
            assert _bits(ngram(mx.array([prompt[start:end]]), ours if end in (20, 40) else ArraysCache(4)), want)
            inference._ple_ahead_pool().submit(lambda: None).result()
        assert type(ngram) is not Qwen4ExpNGramEmbedding and mx.array_equal(ours[3], chained[3]).item()
        assert _bits(ngram(floats, ArraysCache(4)), expected[-1])
        monkeypatch.setattr(Qwen4ExpNGramEmbedding, "_shift_right_ignore_eos", lambda *args: shift(*args))
        assert _bits(ngram(mx.array([prompt[:20]]), ArraysCache(4)), expected[0]) and not monkeypatch.setattr(Qwen4ExpNGramEmbedding, "_shift_right_ignore_eos", shift)
        inference._ple_ahead_pool().submit(lambda: None).result()
    assert type(ngram) is Qwen4ExpNGramEmbedding and inference._PLE_AHEAD_PROMPTS not in vars(model)
    # Only bulk calls take host-hashed ids; decode-sized and float ids hash as stock.
    assert len(xors) == 4 * (ngram.ngram_size - 1) * ngram.ngram_size // 2 and list(inference._PLE_HASH_VERDICTS.values()) == [True]
    assert inference._PLE_WINDOW_VERDICTS == {ArraysCache.update_window: True}
    assert [call.args[0].tolist() for call in prefetch.call_args_list] == [stock_rows(20, 40), stock_rows(40, 50), stock_rows(49, 50), stock_rows(20, 40)]
    assert [call.args[0].tolist() for call in prepared.call_args_list] == [stock_rows(20, 40), stock_rows(40, 50)]
    stock, ours = ArraysCache(4), ArraysCache(4)
    want = [ngram(mx.array([prompt[a:b]]), stock) for a, b in ((29, 49), (49, 50), (0, 1))]
    prefetch.reset_mock(), prepared.reset_mock(), xors.clear()
    with inference.disk_ple_read_ahead(model):
        inference.note_prefill_prompt(model, prompt)
        assert _bits(ngram(mx.array([prompt[29:49]]), ours), want[0])
        inference._ple_ahead_pool().submit(lambda: None).result()
        assert _bits(ngram(mx.array([prompt[49:50]]), ours), want[1]) and not xors
        assert _bits(ngram(mx.array([prompt[:1]]), ours), want[2])
        assert xors and [call.args[0].tolist() for call in prepared.call_args_list] == [stock_rows(49, 50)] and prefetch.call_count == 1
    monkeypatch.setattr(inference, "_ple_host_ids", lambda *args, host_ids = inference._ple_host_ids: host_ids(*args) + 1)
    monkeypatch.setattr(inference, "_PLE_HASH_VERDICTS", {})
    with inference.disk_ple_read_ahead(model):
        assert all(_bits(ngram(mx.array([prompt[:20]]), ArraysCache(4)), expected[0]) for _ in range(2))
    assert list(inference._PLE_HASH_VERDICTS.values()) == [False]


def test_resident_ple_lookup_accepts_the_training_wrapper_in_eval(qwen4, monkeypatch):
    from mlx_vlm.models.qwen4_exp import language
    from unsloth_zoo.mlx import compile as mc, inference, utils

    model, _ = qwen4
    ngram = next(module for _, module in model.named_modules() if isinstance(module, language.Qwen4ExpNGramEmbedding))
    table = ngram.ngram_embedding
    rows = mx.stack((ngram.ngram_heads_offsets, ngram.ngram_heads_offsets + ngram.ngram_heads_vocab_sizes - 1))
    expected = table(rows)
    monkeypatch.setattr(language.ShardedEmbedding, "__call__", language.ShardedEmbedding.__call__)
    monkeypatch.setattr(mc, "_PATCHED_ARCHES", mc._PATCHED_ARCHES.copy())
    monkeypatch.setattr(mc, "_PATCH_BINDINGS", mc._PATCH_BINDINGS.copy())
    mc._install_qwen4_exp_compile_patches()
    monkeypatch.setattr(inference, "_ple_lookup", gpu := Mock(wraps = inference._ple_lookup))
    monkeypatch.setattr(mc, "_device_sharded_gather", train := Mock(wraps = mc._device_sharded_gather))
    with inference.resident_ple_lookup(model):
        assert _bits(table(rows), expected) and gpu.call_count == 1
        active = utils._MLX_TRAINING_ACTIVE_DEPTH.set(1)
        try:
            assert _bits(table(rows), expected) and train.call_count == 1 and gpu.call_count == 1
        finally:
            utils._MLX_TRAINING_ACTIVE_DEPTH.reset(active)
        with patch.object(language.ShardedEmbedding.__call__, "_unsloth_native", lambda *_: expected):
            assert _bits(table(rows), expected) and gpu.call_count == 1


@pytest.mark.parametrize("layout", ["strided", "dtypes", "tiny", "rows"])  # fail at binding, compiling (one-row shards bind constant scales), comparing
def test_resident_ple_lookup_serves_the_stock_rows_of_a_layout_it_cannot_read(qwen4, monkeypatch, layout):
    from unsloth_zoo.mlx import inference
    model = _qwen4_model(heads_per_ngram = 2, ngram_vocab_size_base = 2, make_ngram_vocab_size_divisible_by = 1, split_ngram_parts = 17)[0] if layout == "tiny" else qwen4[0]
    ngram = next(module for _, module in model.language_model.named_modules() if type(module).__name__ == "Qwen4ExpNGramEmbedding")
    for shard, name, cast in [(shard, *patch) for shard in ngram.ngram_embedding.shards for patch in {"strided": [("weight", None)], "dtypes": [("scales", mx.float16), ("biases", mx.float32)]}.get(layout, [])]:
        monkeypatch.setitem(shard, name, shard[name].astype(cast) if cast else mx.concatenate([shard[name]] * 2, axis = 1)[:, : shard[name].shape[1]])
    native, gpu = ngram.ngram_embedding(rows := (ngram.ngram_heads_offsets + ngram.ngram_heads_vocab_sizes - 1)[None]), inference._ple_lookup
    monkeypatch.setattr(inference, "_ple_lookup", lookups := Mock(wraps = (lambda *args: gpu(*args) + 1) if layout == "rows" else gpu))
    monkeypatch.setattr(inference, "_PLE_LOOKUP_VERDICTS", {})
    with inference.resident_ple_lookup(model):
        assert _bits(ngram.ngram_embedding(rows), native) and _bits(ngram.ngram_embedding(rows), native)
    assert lookups.call_count == (layout != "strided")


def test_staged_submit_window_requires_the_validated_metal_runtime_and_async_eval(monkeypatch):
    from unsloth_zoo.mlx import inference
    window = inference._staged_submit_window.__wrapped__
    monkeypatch.setattr(inference.nax, "_gpu_generation", lambda: pytest.fail("submission is independent of GPU generation"))
    for version, metal, submit, enabled in [
        ("0.32.5", True, mx.async_eval, True),
        ("0.33.0", True, mx.async_eval, True),
        ("0.32.6", True, mx.async_eval, False),
        ("0.32.5", False, mx.async_eval, False),
        ("0.32.5", True, None, False),
        ("0.32.5", True, object(), False),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(mx, "__version__", version)
            patch.setattr(mx.metal, "is_available", lambda: metal)
            patch.setattr(mx, "async_eval", submit)
            assert window() == (inference._STAGED_SUBMIT_ROOTS if enabled else 0)
    bound = inference._STAGED_FORWARD_ROWS
    assert [inference._staged_forward_rows(mx.zeros((1, n), mx.int32)) for n in (bound, bound + 1)] == [bound, 0]


@pytest.mark.parametrize("experts", [False, True])  # experts on disk read their routes on the host mid-forward
@pytest.mark.parametrize("verify, after", [(0, 0), (0, 40), (3, 0), (3, 40), (5, 40)])
def test_qwen4_decode_steps_read_disk_ple_rows_after_the_forward_bit_for_bit(qwen4, tmp_path, monkeypatch, experts, verify, after):
    from mlx.utils import tree_flatten
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference, offload
    monkeypatch.setattr(inference, "_staged_submit_window", lambda: after)
    model, ids = qwen4
    lm, sites = model.language_model, list(offload.ple_sites(model))
    glus = list(offload.expert_sites(model)) if experts else []
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {f"{path}.{name}": value for path, module in sites + glus
                                                              for name, value in tree_flatten(module.parameters())})
    staged, early, pending, stage, decodes = [], [], set(), offload.DiskEmbedding._staged, []

    def tracked_stage(self, x):
        out = stage(self, x)
        if out is None:
            return None
        held, (rows, fill) = offload.STAGED_FILLS.held, out
        staged.append(x)
        decodes.append(offload.STAGED_FILLS.decode)
        pending.add(id(fill))

        def read():
            assert not after or len(held) <= (1 if x.shape[1] > 1 else after)
            fill()
            pending.remove(id(fill))
            if held and hasattr(read, "ready"): early.append(read.ready)
        read.abandon = fill.abandon
        return rows, read
    monkeypatch.setattr(offload.DiskEmbedding, "_staged", tracked_stage)
    submits, submit, spins = [], mx.async_eval, []

    def is_ids(arrays):
        return len(arrays) == 1 and isinstance(arrays[0], mx.array) and arrays[0].dtype == mx.int64 and arrays[0].ndim == 1

    def submitted(*arrays):
        if len(arrays) == 1 and any(arrays[0] is slot[2] for slot in getattr(offload._AWAKE, "ring", ())):
            spins.append(arrays)
        elif not is_ids(arrays):
            assert not pending, "layer submitted before its staged rows were read"
        submits.append(arrays)
        return submit(*arrays)
    monkeypatch.setattr(mx, "async_eval", submitted)
    try:
        assert offload.offload_ple(model, str(tmp_path), 1.0)["tables"] == len(sites) == 1
        if experts:
            assert offload.offload_experts(model, str(tmp_path), 1.0)["layers"] == len(glus) > 1
        cache = make_prompt_cache(lm)
        lm(mx.array([ids[0][:24]]), cache = cache)

        def decoded():
            if verify:
                return _decoded(lm, ids[0][:24], ids[0][24:30], ids[0][30:30 + verify])
            run = _clone(cache)
            logits = [lm(mx.array([[token]]), cache = run).logits for token in ids[0][24:30]]
            return _state(SimpleNamespace(logits = logits, hidden_states = None), run)
        native = decoded()
        offload.STAGED_FILLS.decode = outer = object()
        with inference.exact_batch_invariant_decode(model), (inference.speculative_call(model) if verify else contextlib.nullcontext()):
            monkeypatch.setattr(inference, "_STAGED_ROWS_OFF", [True])
            assert _same(native, decoded())
            submits.clear()
            assert _same(native, decoded())
            unstaged, submits[:] = list(submits), []
            staged.clear(); early.clear()
            monkeypatch.setattr(inference, "_STAGED_ROWS_OFF", [])
            assert _same(native, decoded())
            assert (experts or bool(early) == bool(staged)) and all(any(len(a) == 1 and a[0] is r for a in submits) for r in early)
            roots = [arrays for arrays in submits if not (is_ids(arrays) or any(arrays is s for s in spins) or any(len(arrays) == 1 and arrays[0] is r for r in early))]
            ids_submitted = [arrays[0] for arrays in submits if is_ids(arrays)]
            assert len(staged) >= 4 and not pending
            assert any(x.shape[1] == verify for x in staged) == (0 < verify and bool(after))
            assert _same(tree_flatten(ids_submitted), tree_flatten([x.astype(mx.int64).reshape(-1) for x in staged]))
            assert _same(tree_flatten(roots), tree_flatten(unstaged))
            assert decodes and all(d is True for d in decodes)
        assert offload.STAGED_FILLS.decode is outer and not inference._STAGED_ROWS_OFF
        # A check settling while rows wait unread may have evaluated them unfilled.
        offload.STAGED_FILLS.fills = [lambda: None]
        inference._settled(True)
        assert inference._STAGED_ROWS_OFF
    finally:
        offload.STAGED_FILLS.fills = offload.STAGED_FILLS.decode = None
        for path, module in sites + glus:
            offload._replace_module(model, path, module)


def test_a_speculative_calls_decode_steps_run_as_plain_decode_steps(qwen4, monkeypatch):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    (model, ids), seen = qwen4, []
    lm, rows = model.language_model, inference._staged_forward_rows
    monkeypatch.setattr(inference, "_staged_forward_rows", lambda inputs: seen.append(inference._VERIFY_STATE.plain_decode) or rows(inputs))
    prompts = [make_prompt_cache(lm) for _ in ids]
    for cache, prompt in zip(prompts, ids):
        mx.eval(lm(mx.array([prompt[:20]]), cache = cache).logits)
    cache = lambda: [type(a).merge([a, b]) for a, b in zip(*prompts)]
    step, block = mx.array([prompt[20:21] for prompt in ids]), mx.array([prompt[20:23] for prompt in ids])
    with inference.inference_scopes(model, ()):
        native = lm(step, cache = cache()).logits
    with inference.inference_scopes(model, ("speculative",)):
        seen.clear()
        out = lm(step, cache = cache()).logits
        assert seen == [True] and mx.array_equal(out.view(mx.uint16), native.view(mx.uint16)).item()
        seen.clear()
        mx.eval(lm._batch_invariant_decode(block, cache = cache()).logits)
        assert seen == [False]
        for verified in (block, step):
            seen.clear()
            lm.speculative_verify_logits(verified, cache(), lambda logits: logits)[2].abort()
            assert seen and not any(seen), verified.shape


@pytest.mark.parametrize("target, exact", [("qwen_4bit", True), ("qwen4", True), ("inkling2", False)])
def test_a_speculative_calls_batched_steps_split_products_only_where_verify_rows_are_exact(target, exact, request, monkeypatch):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    monkeypatch.delenv("UNSLOTH_MLX_FAST_VERIFY", raising = False)
    model, ids = request.getfixturevalue(target)[:2]
    model, multiply, rows = getattr(model, "language_model", model), mx.quantized_matmul, []
    prompts, model._rope_deltas = [make_prompt_cache(model) for _ in range(3)], None   # an earlier test's batch can leave its own
    for i, cache in enumerate(prompts):
        mx.eval(model(mx.array([ids[0][i : 20 + i]]), cache = cache).logits)
    tokens, batch = mx.array([[5], [9], [14]]), lambda: [type(entries[0]).merge(list(entries)) for entries in zip(*prompts)]
    monkeypatch.setattr(mx, "quantized_matmul", lambda x, *args, **kwargs: (x.shape[:2] == (3, 1) and rows.append(3)) or multiply(x, *args, **kwargs))
    with inference.inference_scopes(model, ("batch",)):
        plain = model(tokens, cache = batch()).logits
    whole = bool(rows)   # Qwen4's products run on kernels of its own
    rows.clear()
    with inference.inference_scopes(model, ("batch", "speculative")):
        logits = model(tokens, cache = batch()).logits
        assert bool(rows) == (whole and not exact)
        assert any("_unsloth_singleton_scopes" in vars(module) for module in model.modules()) == exact
        alone = [model(tokens[i : i + 1], cache = cache).logits for i, cache in enumerate(prompts)]
    assert _bits(logits, mx.concatenate(alone) if exact else plain)


@pytest.mark.parametrize("flag, prompt, batch", [("0", 40, False), ("0", 1200, False), ("1", 1200, False), ("low", 1200, False),
                                                 ("0", 2100, False), ("0", 2100, True), ("mid", 2100, False)])
def test_a_qwen4_verify_block_attends_and_projects_as_its_decode_steps(qwen4, flag, prompt, batch, monkeypatch):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference, matmul
    if flag != "0" and not matmul.lane_qmm_available():
        pytest.skip("the row-invariant mode needs the lane kernel")
    low, mid, flag = flag == "low", flag == "mid", "1" if flag in ("low", "mid") else flag
    monkeypatch.setattr(inference, "_LANE_LOW_ROWS", 6 if low else 4 if mid else 0)
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", flag)
    (model, _), served, lanes, lane_qmm = qwen4, _serving(monkeypatch), [], matmul.lane_qmm
    # "mid" makes lanes round apart from the exact routes, as at the real model's widths.
    lane = (lambda *args, **kwargs: lane_qmm(*args, **kwargs) * (1 + 2 ** -7)) if mid else lane_qmm
    monkeypatch.setattr(matmul, "lane_qmm", lambda *args, **kwargs: lanes.append(args[0].shape[0]) or lane(*args, **kwargs))
    lm, tokens = model.language_model, [(7 * i + 3) % 1000 + 2 for i in range(prompt + 6)]
    from mlx_vlm.models.qwen4_exp import qsa_kernel
    sparse, kernel = [], qsa_kernel._qsa_sparse_attention_kernel
    monkeypatch.setattr(qsa_kernel, "_qsa_sparse_attention_kernel", lambda *args: (lambda launch: lambda **kw: sparse.append(
        dict(kw["template"])["Q_LEN"]) or launch(**kw))(kernel(*args)))

    def prefilled():
        cache = make_prompt_cache(lm)
        mx.eval(lm(mx.array([tokens[:prompt]]), cache = cache).logits)
        return [type(entry).merge([entry]) for entry in cache] if batch else cache
    with inference.inference_scopes(model, ("speculative",)):
        cache = prefilled()
        steps = mx.concatenate([lm(mx.array([[token]]), cache = cache).logits for token in tokens[prompt:]], axis = 1)
        for _ in range(2):
            cache = prefilled()
            lanes.clear(), sparse.clear()
            *_, transaction, logits = lm.speculative_verify_logits(mx.array([tokens[prompt:]]), cache, lambda x: x)
            transaction.abort()
            if mid:
                assert mx.allclose(logits.astype(mx.float32), steps.astype(mx.float32), atol = 5e-2).item()
            else:
                assert _same([("logits", steps)], [("logits", logits)])
    # A causal dense-regime mask takes the exact attention route; opt-in mode's rows take the lanes.
    assert prompt > 2048 or any("causal" in str(part) for key in served for part in key)
    # A batch cache keeps mlx-vlm's pairs.
    assert any(key[0] == "qsa_block" and verdict for key, verdict in inference._VERIFY_VERDICTS.items()) == (prompt > 2048 and not batch)
    assert not mid or inference._VERIFY_VERDICTS.get(("qsa_block", (1, 6), mx.bfloat16, True))
    assert set(sparse) == (set() if prompt < 2048 else {2} if batch else {6})
    assert (max(lanes, default = 0) == 6) == (flag == "1" and not low)


def test_a_qwen4_mask_is_causal_only_while_no_row_passes_the_indexer_top_k(qwen4):
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache, QSAKVCache
    from unsloth_zoo.mlx import inference
    attention = next(layer.self_attn for layer in qwen4[0].language_model.layers if not layer.is_linear)
    ratio, cache = attention.indexer.compress_ratio, QSAKVCache()
    budget = attention.indexer.block_topk * ratio
    for offset, rows, causal in ((budget - 5, 5, True), (budget + ratio - 6, 5, True), (budget + ratio - 5, 5, False), (0, 1, True)):
        cache.offset = offset
        assert inference._qwen4_causal_mask(attention, cache, rows) is causal, (offset, rows)
    padded = BatchQSAKVCache([0])
    padded.offset = 0
    assert not inference._qwen4_causal_mask(attention, padded, 2)


# Branch rows' parents, grandparents and conv taps are not their neighbours in these trees.
QWEN4_TREES = {3: [-1, 0, 0], 4: [-1, 0, 1, 0], 5: [-1, 0, 1, 1, 0], 6: [-1, 0, 1, 2, 0, 4], 7: [-1, 0, 1, 0, 3, 4, 5],
               8: [-1, 0, 1, 0, 3, 4, 5, 6]}


def _qwen4_verified(lm, cache, tokens, block = None):
    from unsloth_zoo.mlx import inference
    with inference.tree_verify(block) if block is not None else contextlib.nullcontext():
        _, _, transaction, logits = inference._verify_with_lazy_replay(lm, mx.array([tokens]), cache, lambda x: x)
    mx.eval(logits)
    return logits[0], transaction


def _qwen4_trees_settled(model, prompt, width):
    from unsloth_zoo.mlx import inference, speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams
    engine = S.SpeculativeEngine(model, _rounds_only())
    engine.add(S.EngineRow(cache = _prefill(model.language_model, prompt, SamplingParams())[0], pending = 2, prompt = prompt))
    # As load does, a same-width chain verify first settles the gated delta block tree rows take.
    assert inference.tree_verify_matches(engine, width)


def _dense_tree_route(monkeypatch):
    # Probe before _tree_mode disables the kernel; clear the cache so later tests don't inherit it.
    from unsloth_zoo.mlx import inference
    inference._invariant_trees_ready.cache_clear()
    ready = inference._verify_nax_available() and inference._invariant_trees_ready()
    inference._invariant_trees_ready.cache_clear()
    monkeypatch.setattr(inference, "_invariant_trees_ready", lambda: ready)
    return "invariant_attention" if ready else "tree_attention"


def _qwen4_held_alike(run, chain, atol):
    # Pooled index blocks may be a prefix of the chain's: the indexer pools the rest on its next read.
    from mlx.utils import tree_flatten
    pooled = [(x.index_block_keys, y.index_block_keys) for x, y in zip(run, chain) if getattr(y, "index_block_keys", None) is not None]
    held = lambda cache: [leaf for entry in cache for _, leaf in tree_flatten(entry.state)
                          if leaf is not getattr(entry, "index_block_keys", None)]
    return all((x.shape == y.shape and (mx.allclose(x, y, atol = atol).item() if mx.issubdtype(x.dtype, mx.floating) else
                                        mx.array_equal(x, y).item())) if isinstance(x, mx.array) else x == y
               for x, y in [*zip(held(run), held(chain), strict = True),
                            *((x, y[:, :, : x.shape[2]]) for x, y in pooled if x is not None)])


@pytest.mark.parametrize("prompt, delta", [(30, 0), (2054, 0), (2055, 5)])
def test_qwen4_tree_rows_verify_and_commit_as_their_paths_chains(qwen4, monkeypatch, prompt, delta):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference, speculative as S
    (model, ids), lm, stream = qwen4, qwen4[0].language_model, qwen4[1][0] * 64
    monkeypatch.setattr(inference, "_VERIFY_GDN_VERDICTS", {})
    monkeypatch.setattr(lm, "_position_ids", None, raising = False)
    sparse = Mock(wraps = inference._qsa_tree_attention)
    monkeypatch.setattr(inference, "_qsa_tree_attention", sparse)
    split = Mock(wraps = inference.attention.split_attention)
    monkeypatch.setattr(inference.attention, "split_attention", split)
    route = _dense_tree_route(monkeypatch)
    dense = Mock(wraps = getattr(inference.attention, route))
    monkeypatch.setattr(inference.attention, route, dense)
    cache = make_prompt_cache(lm)
    lm(mx.array([stream[:prompt]]), cache = cache)
    monkeypatch.setattr(lm, "_rope_deltas", mx.array([[delta]]))
    if delta:
        monkeypatch.setattr(lm, "_position_ids", mx.zeros((3, 1, 1), mx.int32))
    built, kernel = [], inference._verify_gdn_tree_kernel
    spy = lambda fold, pathsum = False, split = False: built.append(pathsum) or kernel(fold, pathsum, split = split)
    with _tree_mode(model, monkeypatch, held = False):
        engine = S.SpeculativeEngine(model, _rounds_only())
        engine.add(S.EngineRow(cache = _clone(cache), pending = stream[prompt], prompt = stream[:prompt], rope_delta = delta))
        monkeypatch.setattr(inference, "_PLE_HASH_VERDICTS", {})
        # Fast Verify's admission compares only trees; without its lanes, straight chains are the reference.
        with monkeypatch.context() as patch:
            verify = engine._verify
            patch.setattr(engine, "_verify", lambda inputs: (lambda out: out if getattr(inference._VERIFY_STATE, "tree", None) is not None
                                                             else (-out[0], *out[1:]))(verify(inputs)))
            assert not inference._tree_rows_exact(lm) and inference.tree_verify_matches(engine, 8)
            patch.setattr(lm, "_unsloth_lane_verify_scopes", 0)
            patch.setattr(inference, "_verify_gdn_tree_kernel", spy)
            served = dense.call_count
            assert not inference.tree_verify_matches(engine, 8) and built and not any(built) and dense.call_count == served
        gathered, original = [], inference._GDNConvWindow.gather
        def gather(window, order):
            gathered.append((result := original(window, order), order))
            return result
        monkeypatch.setattr(inference._GDNConvWindow, "gather", gather)
        for width, parents in QWEN4_TREES.items():
            assert inference.tree_verify_matches(engine, width), width
            (block, paths), tokens = _tree_block(parents), [*ids[1][:width]]
            tokens[1] = 1   # An end of sequence on the spine: a branch row's neighbour, not in its history.
            built.clear()
            called, split_called, dense_called = sparse.call_count, split.call_count, dense.call_count
            with monkeypatch.context() as patch:
                patch.setattr(inference, "_verify_gdn_tree_kernel", spy)
                logits, transaction = _qwen4_verified(lm, _clone(cache), tokens, block)
            assert built and all(built) and (sparse.call_count > called) == (split.call_count > split_called) == (prompt > 2048), width
            assert all(call.kwargs["gate"] is not None for call in split.call_args_list[split_called:]), width
            assert (dense.call_count > dense_called) == (prompt < 2048), width
            transaction.abort()
            assert inference._PLE_HASH_VERDICTS[next(key for key in inference._PLE_HASH_VERDICTS if key[0] == (width, 1))], width
            kept = paths[-1]
            siblings, transaction = _qwen4_verified(lm, _clone(cache), [t if i in kept else t + 1 for i, t in enumerate(tokens)], block)
            transaction.abort()
            assert _bits(siblings[mx.array(kept)], logits[mx.array(kept)]), width
            chained = _tree_block([-1, *range(width - 1)])[0]
            with monkeypatch.context() as patch:
                patch.setattr(inference, "_tree_pathsum_ready", lambda: False)
                patch.setattr(inference, "_tree_attention_admitted", lambda *args: False)
                patch.setattr(inference, "_invariant_trees_ready", lambda: False)
                served = dense.call_count
                scanned, transaction = _qwen4_verified(lm, _clone(cache), tokens, chained)
                transaction.abort()
                assert dense.call_count == served, width
            alike = _bits if prompt < 2048 else lambda x, y: mx.allclose(x, y, atol = 0.01).item()
            assert alike(scanned, _qwen4_verified(lm, _clone(cache), tokens)[0]), width
            for row, path in enumerate(paths):
                # A path's row matches a chain tree bit for bit at the same block row, else to attention-chunk rounding.
                chain, transaction = _qwen4_verified(lm, _clone(cache), [tokens[i] for i in path] + ids[0][: width - len(path)], chained)
                transaction.abort()
                same = _bits if row == len(path) - 1 else lambda x, y: mx.allclose(x, y, atol = 0.01).item()
                assert same(logits[row], chain[len(path) - 1]), (width, row)
            for path in (kept, kept[:2]):
                run, chain = _clone(cache), _clone(cache)
                inference.tree_commit(_qwen4_verified(lm, run, tokens, block)[1], run, path)
                assert len({id(next(o for x, o in gathered if x is c[0])) for c, layer in zip(run, lm.model.layers) if layer.is_linear}) == 1
                _qwen4_verified(lm, chain, [tokens[i] for i in path] + ids[0][: width - len(path)], chained)[1].commit([len(path)])
                assert _qwen4_held_alike(run, chain, 0.02), (width, path)
                assert all(mx.all(entry.index_position_ids[..., prompt:] == prompt + delta + mx.arange(len(path))).item()
                           for entry in run if getattr(entry, "index_position_ids", None) is not None), (width, path)
                after = stream[prompt + 1 : prompt + 5]
                assert mx.allclose(_qwen4_verified(lm, run, after)[0], _qwen4_verified(lm, chain, after)[0], atol = 0.05).item()
            run = _clone(cache)
            inference.tree_commit(_qwen4_verified(lm, run, tokens, block)[1], run, [0])
            assert len({id(next(o for x, o in gathered if x is c[0])) for c, layer in zip(run, lm.model.layers) if layer.is_linear}) == 1
            fresh = _clone(run)
            for entry in fresh:
                if getattr(entry, "index_block_keys", None) is not None:
                    entry.index_block_keys = None
            assert _bits(_qwen4_verified(lm, run, tokens, block)[0], _qwen4_verified(lm, fresh, tokens, block)[0]), width
            assert prompt < 2048 or all(entry.index_block_keys.shape[2] == (prompt + 1) // 4 for entry in run
                                        if getattr(entry, "index_keys", None) is not None), width
        monkeypatch.setattr(inference, "_promote_qwen4_tapes", lambda transaction: None)
        with pytest.raises(RuntimeError, match = "replay tapes"):
            _qwen4_verified(lm, _clone(cache), tokens, block)


@pytest.mark.parametrize("delta", [0, 5])
def test_qwen4_sparse_tree_rounds_commit_index_rows_without_copying_the_history(qwen4, monkeypatch, delta):
    from mlx.utils import tree_flatten
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference, speculative as S
    (model, ids), lm, stream, prompt = qwen4, qwen4[0].language_model, qwen4[1][0] * 160, 4403
    monkeypatch.setattr(lm, "_position_ids", None, raising = False)
    cache = make_prompt_cache(lm)
    lm(mx.array([stream[:prompt]]), cache = cache)
    monkeypatch.setattr(lm, "_rope_deltas", mx.array([[delta]]))
    if delta:
        monkeypatch.setattr(lm, "_position_ids", mx.zeros((3, 1, 1), mx.int32))
    language, kept, folded = importlib.import_module(inference._QSA_LANGUAGE), None, False
    monkeypatch.setattr(inference, "_QSA_HISTORY_FOLD", 6 if delta else 1024)
    with _tree_mode(model, monkeypatch, held = False):
        engine = S.SpeculativeEngine(model, _rounds_only())
        engine.add(S.EngineRow(cache = _clone(cache), pending = stream[prompt], prompt = stream[:prompt], rope_delta = delta))
        assert inference.tree_verify_matches(engine, 6)
        run = _clone(cache)
        qsa = [entry for entry in run if getattr(entry, "index_keys", None) is not None]
        (tree, _), (chain, _), at, tokens = _tree_block(QWEN4_TREES[6]), _tree_block([-1, *range(5)]), prompt, ids[1][:6]
        submitted, submit = [], mx.async_eval
        monkeypatch.setattr(mx, "async_eval", lambda *args: submitted.extend(tree_flatten(args)) or submit(*args))
        for block, path in ((tree, []), (tree, [0]), (tree, [0, 4, 5]), (None, [*range(5)]), (tree, [0, 1, 2]), (chain, [*range(6)])):
            if block is None:
                for token in stream[at : at + len(path)]:
                    lm(mx.array([[token]]), cache = run)
                at, kept = at + len(path), None
                continue
            if kept is None:
                expected = [(entry.index_keys, entry.index_position_ids) for entry in qsa]
            fresh = _clone(run)
            for entry in fresh:
                if getattr(entry, "index_keys", None) is not None:
                    entry.index_block_keys = None
            appended = [Mock(wraps = entry.update_indexer) for entry in qsa]
            published = [array for entry in qsa if kept for array in (entry.index_keys, entry.index_position_ids)]
            submitted.clear()
            with monkeypatch.context() as patch:
                for entry, append in zip(qsa, appended):
                    patch.setattr(entry, "update_indexer", append)
                logits, transaction = _qwen4_verified(lm, run, tokens, block)
                rows = inference.tree_index_rows(run)
                assert _bits(logits, _qwen4_verified(lm, fresh, tokens, block)[0]), path
                transaction.abort() if not path else inference.tree_commit(transaction, run, path)
            assert not any(append.called for append in appended), path
            assert not {id(array) for array in published} & {id(array) for _, array in submitted}, path
            taken = mx.array(path, mx.int32)
            expected = [(mx.concatenate([keys, mx.take(rows[2 * i], taken, axis = 1)], axis = 1),
                         language._append_indexer_positions(positions, mx.take(rows[2 * i + 1], taken, axis = -1)))
                        for i, (keys, positions) in enumerate(expected)]
            at += len(path)
            histories = [vars(entry)["_unsloth_index_history"] for entry in qsa]
            folded |= any(history.tail is None for history in histories)
            held = [(None if delta else history.base[0], vars(entry)["_unsloth_blocks32"]) for entry, history in zip(qsa, histories)]
            assert kept is None or all(x is y for pair in zip(held, kept) for x, y in zip(*pair)), path
            kept = held
            for entry, (keys, positions) in zip(qsa, expected):
                history = vars(entry)["_unsloth_index_history"]
                assert history.open is None and (history.tail is None or all(
                    array is not entry.index_keys for array in S._committed_eval_state(entry))), path
                assert entry.offset == at and _bits(entry.index_keys, keys) and _bits(entry.index_position_ids, positions), path
                blocks = entry.index_block_keys
                assert _bits(vars(entry)["_unsloth_blocks32"].buffer[:, :, : blocks.shape[2]], blocks.astype(mx.float32)), path
    assert folded == bool(delta)


def test_a_qwen4_draft_tree_preps_its_queries_and_keys_in_one_kernel(qwen4, monkeypatch):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference, speculative as S
    (model, ids), lm, width = qwen4, qwen4[0].language_model, 5
    monkeypatch.setattr(inference, "_VERIFY_GDN_VERDICTS", {})
    monkeypatch.setattr(inference, "_PREP_QK_VERDICTS", {})
    cache, kernel, rows = make_prompt_cache(lm), inference._prep_qk_kernel(), []
    lm(mx.array([ids[0][:30]]), cache = cache)
    monkeypatch.setattr(inference, "_prep_qk_kernel", lambda: lambda **kw: rows.append(kw["output_shapes"][0][2]) or kernel(**kw))
    with _tree_mode(model, monkeypatch, held = False):
        engine = S.SpeculativeEngine(model, _rounds_only())
        engine.add(S.EngineRow(cache = _clone(cache), pending = ids[0][30], prompt = ids[0][:30]))
        assert inference.tree_verify_matches(engine, width)
        (block, _), tokens = _tree_block(QWEN4_TREES[width]), ids[1][:width]
        with monkeypatch.context() as patch:
            patch.setattr(inference, "_PREP_QK_VERIFY_MIN_ROWS", 99)
            stock, transaction = _qwen4_verified(lm, _clone(cache), tokens, block)
        transaction.abort()
        rows.clear()
        for _ in range(2):   # the first use checks the kernel against mlx-vlm's prep, the second serves it
            logits, transaction = _qwen4_verified(lm, _clone(cache), tokens, block)
            transaction.abort()
            assert _bits(logits, stock)
    assert rows == [width] * 2 * sum(not layer.is_linear for layer in lm.layers)


def test_a_qwen4_draft_trees_ple_norms_take_one_kernel_each_bit_for_bit(monkeypatch):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference, speculative as S
    model, ids = _qwen4_model(hidden_size = 2048)   # the released width, where the norm kernel's reduction applies
    lm, width = model.language_model, 5
    monkeypatch.setattr(inference, "_VERIFY_GDN_VERDICTS", {})
    monkeypatch.setattr(inference, "_QWEN4_PREFILL_VERDICTS", {})
    ple = [layer.ple for layer in lm.layers if "ple" in layer]
    weights, kernel, normed = {id(getattr(m, n).weight) for m in ple for n in ("norm_key", "norm_query", "norm_conv")}, inference._qwen4_hc_norm, []
    monkeypatch.setattr(inference, "_qwen4_hc_norm", lambda x, w, *a: normed.append(id(w) in weights) or kernel(x, w, *a))
    cache = make_prompt_cache(lm)
    lm(mx.array([ids[0][:30]]), cache = cache)
    with _tree_mode(model, monkeypatch, held = False):
        engine = S.SpeculativeEngine(model, _rounds_only())
        engine.add(S.EngineRow(cache = _clone(cache), pending = ids[0][30], prompt = ids[0][:30]))
        assert inference.tree_verify_matches(engine, width)
        (block, _), tokens = _tree_block(QWEN4_TREES[width]), ids[1][:width]
        with monkeypatch.context() as patch:
            patch.setattr(inference, "_qwen4_group_norm_fits", lambda norm: False)
            stock, transaction = _qwen4_verified(lm, _clone(cache), tokens, block)
        transaction.abort()
        normed.clear()
        for _ in range(2):   # the first use checks each norm against mlx-vlm's, the second serves it
            logits, transaction = _qwen4_verified(lm, _clone(cache), tokens, block)
            transaction.abort()
            assert _bits(logits, stock)
    assert normed.count(True) == 2 * 3 * len(ple) > 0
    assert [v for k, v in inference._QWEN4_PREFILL_VERDICTS.items() if k[0] == "group norm"] == [True]


def test_qwen4_prefill_prepares_queries_and_keys_in_one_kernel_bit_for_bit(monkeypatch):
    from unsloth_zoo.mlx import inference
    model, ids = _qwen4_model(head_dim = 256)
    lm, kernel, calls = model.language_model, inference._prep_qk_kernel(), []
    monkeypatch.setattr(inference, "_PREP_QK_VERDICTS", {})
    monkeypatch.setattr(inference, "_prep_qk_kernel", lambda: lambda **kw: calls.append((kw["output_shapes"][0][2], kw["template"])) or kernel(**kw))
    stock = [(prefilled := functools.partial(_prefilled, lm, ids[0] * 3, 40, 73, 77))(image = image) for image in (False, True)]
    with inference.fused_qwen4_prefill(model):
        assert all(_same(want, prefilled(image = image)) for image, want in enumerate(stock)) and not _same(*stock)
    layers = sum(not layer.is_linear for layer in lm.layers)
    text, image = calls[0][1], calls[-1][1]
    assert calls == [(rows, kind) for kind in (text, image) for rows in (40, 33) for _ in range(layers)]   # one pipeline each for every length
    assert text[-1] == ("POS3", False) and image[-1] == ("POS3", True) and list(inference._PREP_QK_VERDICTS.values()) == [True] * 2
    assert not any("_prepare_projected_qkv" in vars(type(layer.self_attn)) for layer in lm.layers if not layer.is_linear)


def test_qwen4_prefill_reads_each_gate_weight_once_for_several_rows_bit_for_bit(monkeypatch):
    from unsloth_zoo.mlx import inference, matmul
    model, ids = _qwen4_model(linear_num_value_heads = 8)
    lm, bulk, widths = model.language_model, matmul.bulk_qmv, []
    monkeypatch.setattr(inference, "_QWEN4_PREFILL_VERDICTS", {})
    monkeypatch.setattr(matmul, "bulk_qmv", lambda x, w, *a: widths.append(w.shape[0]) or bulk(x, w, *a))
    stock = (prefilled := functools.partial(_prefilled, lm, ids[0], 40, 58))()
    with inference.fused_moe_router(model), inference.fused_qwen4_prefill(model):
        assert _same(stock, prefilled())
    linear = sum(layer.is_linear for layer in lm.layers)
    assert widths.count(8) == 2 * linear and widths.count(1) == len(lm.layers)   # not the 18-row chunk
    assert all(v for k, v in inference._QWEN4_PREFILL_VERDICTS.items() if k[0] == "row projection")
    # mlx-vlm projects a batch of single tokens with another kernel, which the prefill's checks say nothing about.
    x, layer = mx.random.normal((40, 1, 2048), key = mx.random.key(3)).astype(mx.bfloat16), lm.layers[0]
    stock = (single := lambda: [*(read := layer.attn_hyper_connection(x)), layer.linear_attn(read[0]), layer.mlp(read[0])])()
    with inference.fused_moe_router(model), inference.fused_qwen4_prefill(model):
        assert all(map(_bits, single(), stock)) and widths.count(1) == len(lm.layers)


def test_warm_inference_settles_the_checks_of_a_qwen4_prompt_past_one_chunk(monkeypatch):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    from unsloth_zoo.mlx.generate import generation_mode
    model, ids = _qwen4_model(head_dim = 256)
    names = ("_QWEN4_PREFILL_VERDICTS", "_GATED_DELTA_VERDICTS", "_PREP_QK_VERDICTS")
    [monkeypatch.setattr(inference, name, {}) for name in names]

    def served(*prompt):
        cache = make_prompt_cache(model.language_model)
        with generation_mode(model, call = ("batch",)):
            [mx.eval(model.language_model(chunk, cache = cache).logits) for chunk in prompt]

    chunks, call = [], type(model.language_model).__call__
    monkeypatch.setattr(type(model.language_model), "__call__", lambda self, x, *args, **kwargs: chunks.append(x.shape[1]) or call(self, x, *args, **kwargs))
    monkeypatch.setattr(model, "generate", lambda ids, **kwargs: served(ids[:, :-1]), raising = False)   # the last token goes alone
    inference.warm_inference(model)
    assert model.language_model._position_ids.shape[-1] == chunks[0]
    warmed = {name: dict(getattr(inference, name)) for name in names}
    assert all(warmed.values()) and all(v is True for done in warmed.values() for v in done.values())
    assert chunks[1:] == ([2048, 299, 21, 11, 1] if inference._verify_nax_gpu() else [2048, 299, 1])
    served(*(mx.array([(ids[0] * 40)[:rows]]) for rows in (2048, 301, 22)))
    assert {name: getattr(inference, name) for name in names} == warmed


def _prefilled(lm, tokens, *ends, image = False):
    from mlx_vlm.models.cache import make_prompt_cache
    cache = make_prompt_cache(lm)
    where = lambda a, b: dict(position_ids = mx.stack([mx.arange(a, b) // n for n in (1, 3, 5)])[:, None]) if image else {}   # axes apart, as an image's
    logits = [lm(mx.array([tokens[a:b]]), cache = cache, **where(a, b)).logits for a, b in zip((0, *ends), ends)]
    return _state(SimpleNamespace(logits = logits, hidden_states = None), cache)


@pytest.mark.parametrize("custom", [False, True])
def test_qwen4_prefill_ple_norms_take_one_kernel_each_bit_for_bit(monkeypatch, custom):
    from unsloth_zoo.mlx import inference
    model, ids = _qwen4_model(hidden_size = 2048)
    lm = model.language_model
    monkeypatch.setattr(inference, "_QWEN4_PREFILL_VERDICTS", {})
    ple = [layer.ple for layer in lm.layers if "ple" in layer]
    for layer in ple * custom:
        layer.__class__ = type("CustomPLE", (type(layer),), {})   # may call super(), which the norm proxy cannot serve
    weights, kernel, normed = {id(getattr(m, n).weight) for m in ple for n in ("norm_key", "norm_query", "norm_conv")}, inference._qwen4_hc_norm, []
    monkeypatch.setattr(inference, "_qwen4_hc_norm", lambda x, w, *a: normed.append(id(w) in weights) or kernel(x, w, *a))
    with inference.fused_qwen4_prefill(model):
        with monkeypatch.context() as patch:
            patch.setattr(inference, "_qwen4_group_norm_fits", lambda norm: False)
            stock = (prefilled := functools.partial(_prefilled, lm, ids[0] * 2, 40, 80))()
        assert not any(normed) and _same(stock, prefilled())
    assert ple and normed.count(True) == (0 if custom else 2 * 3 * len(ple))


@pytest.mark.parametrize("platform", ["darwin", "linux"])  # without the row cache no prefill read-ahead wraps the n-gram class
def test_a_qwen4_trees_offloaded_ple_ids_hash_in_one_launch_bit_for_bit(tmp_path, monkeypatch, platform):
    from mlx.utils import tree_flatten
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference, offload
    model, ids = _qwen4_model()
    lm = model.language_model
    sites = list(offload.ple_sites(model))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {f"{path}.{name}": value for path, module in sites
                                                              for name, value in tree_flatten(module.parameters())})
    with monkeypatch.context() as patch:
        patch.setattr(offload.sys, "platform", platform)
        assert offload.offload_ple(model, str(tmp_path), 1.0)["tables"] == len(sites) == 1
    cache = make_prompt_cache(lm)
    lm(mx.array([ids[0][:30]]), cache = cache)
    hashed, rows = [], inference._ple_hash_rows
    monkeypatch.setattr(inference, "_PLE_HASH_VERDICTS", {})
    monkeypatch.setattr(inference, "_ple_hash_rows", lambda module, ids, prefix: hashed.append(ids.shape) or rows(module, ids, prefix))
    (block, _), tokens = _tree_block(QWEN4_TREES[5]), ids[1][:5]
    with monkeypatch.context() as patch:
        patch.setattr(inference, "_ple_hash_shape", lambda ngram: False)
        with _tree_mode(model, monkeypatch, held = False):
            _qwen4_trees_settled(model, ids[1], 5)
            stock, transaction = _qwen4_verified(lm, _clone(cache), tokens, block)
            transaction.abort()
    assert not hashed
    native = __import__("mlx_vlm.models.qwen4_exp.language", fromlist = ["_"]).Qwen4ExpNGramEmbedding
    monkeypatch.delitem(inference.sys.modules, inference._PLE_LANGUAGE, raising = False)
    served, tree_hashed = [], inference._tree_ple_hashed
    monkeypatch.setattr(inference, "_tree_ple_hashed", lambda *a: served.append(tree_hashed(*a)) or served[-1])
    # Outer scopes: on darwin, read-ahead has wrapped the n-gram module before the tree's scopes enter.
    with inference.disk_ple_read_ahead(model), inference.resident_ple_lookup(model):
        with _tree_mode(model, monkeypatch, held = False):
            ngram = next(m for m in lm.modules() if isinstance(m, native))
            assert (type(ngram) is inference._ple_ahead_class(native)) == (platform == "darwin")
            for _ in range(2):   # the first use checks the hash against mlx-vlm's, the second serves it
                logits, transaction = _qwen4_verified(lm, _clone(cache), tokens, block)
                transaction.abort()
                assert _bits(logits, stock)
            assert hashed == [(5, 1)] * 2 and len(served) == 2 and all(rows is not None for rows in served)
            monkeypatch.setattr(inference._VERIFY_STATE, "serving", True, raising = False)
            (wide, _), inputs = _tree_block(QWEN4_TREES[8]), mx.array([ids[1][:8]])
            ple, run = lm.model.layers[1].ple, _clone(cache)
            tree = lambda: inference._TreePLE(ple, wide.first(5))
            assert inference._submit_tree_ple(lm.model, inputs, run[:1], wide) is None
            assert inference._submit_tree_ple(lm.model, inputs, run, wide) is None
            inference._TreePLE(ple, wide)._ngram(ngram, inputs, _clone(cache)[1])
            assert inference._submit_tree_ple(lm.model, inputs, make_prompt_cache(lm), wide) is None
            with monkeypatch.context() as patch:
                patch.setattr(ngram.ngram_embedding, "_stageable", False)
                assert inference._submit_tree_ple(lm.model, inputs, run, wide) is None
            expected = tree()._ngram(ngram, inputs[:, :5], reference := _clone(cache)[1])
            ahead = inference._submit_tree_ple(lm.model, inputs, run, wide)
            assert ahead is not None
            monkeypatch.setattr(inference._VERIFY_STATE, "tree_ple", ahead, raising = False)
            monkeypatch.setattr(offload.STAGED_FILLS, "fills", [], raising = False)
            submitted, stage = [], offload._staged_ids
            monkeypatch.setattr(offload, "_staged_ids", lambda x: submitted.append(x) or stage(x))
            narrowed, count = tree(), len(hashed)
            assert "ple_embedding" not in vars(narrowed)
            actual = narrowed._ngram(ngram, inputs[:, :5], run[1])
            offload.STAGED_FILLS.fills.pop()()
            assert not submitted and len(hashed) == count and _bits(actual, expected)
            assert _bits(run[1][3], reference[3])
            assert _bits(narrowed._paths, tree()._window(narrowed._paths.shape[1]))
            monkeypatch.delitem(inference._PLE_HASH_VERDICTS, inference._ple_hash_key(ngram, (5, 1), mx.int64))
            run[1][3] = ahead.context
            tree()._ngram(ngram, inputs[:, :5], run[1])
            offload.STAGED_FILLS.fills.pop()()
            assert len(hashed) == count + 1
        assert "_unsloth_ple_hash" in vars(ngram)
    assert not any("_unsloth_ple_hash" in vars(m) or "_unsloth_ple_hash_scopes" in vars(m) for m in lm.modules())


@pytest.mark.parametrize("held, prompt", [(True, 30), (False, 30), (False, 2054)])
def test_a_sized_qwen4_tree_narrowed_inside_its_verify_verifies_as_the_narrower_tree(qwen4, monkeypatch, held, prompt):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    (model, ids), lm = qwen4, qwen4[0].language_model
    cache = make_prompt_cache(lm)
    lm(mx.array([(ids[0] * 64)[:prompt]]), cache = cache)
    _dense_tree_route(monkeypatch)
    with _tree_mode(model, monkeypatch, held = held):
        for width in (3, 5, 8):
            _qwen4_trees_settled(model, ids[1], width)
        (block, _), tokens, asked = _tree_block(QWEN4_TREES[8]), ids[1][:8], []
        for rows, path in ((5, [0, 3, 4]), (3, [0, 1, 2])):
            run, chain = _clone(cache), _clone(cache)
            with inference.tree_verify(block, lambda: asked.append(rows) or rows), inference.layer_taps(lm, [0, 1]) as taps:
                _, _, transaction, logits = inference._verify_with_lazy_replay(lm, mx.array([tokens]), run, lambda x: x)
            with inference.layer_taps(lm, [0, 1]) as direct:
                # The narrower tree as drafted that wide: no path columns past its rows.
                narrow, narrowed = _qwen4_verified(lm, chain, tokens[:rows], block.first(rows)._replace(path = block.path[:rows, :rows]))
            assert asked[-1] == rows and _bits(logits[0], narrow), rows
            assert all(_bits(tap, kept) for tap, kept in zip(taps, direct, strict = True)), rows
            inference.tree_commit(transaction, run, path)
            inference.tree_commit(narrowed, chain, path)
            assert _qwen4_held_alike(run, chain, 0.0), rows


def test_sized_tree_warmup_prices_and_settles_without_device_queries(monkeypatch):
    from contextlib import nullcontext
    from mlx_vlm.models import cache
    from unsloth_zoo.mlx import generate, inference as I, speculative as S

    output = SimpleNamespace(logits=mx.zeros((1, 1, 2)), hidden_states=[None])
    lm = Mock(return_value=output, _unsloth_tree_verify=True)
    drafter = SimpleNamespace(max_depth=7, trained_depth=7, extended_depth=7,
                              tree_widths=(3, 4, 5, 8), sized_trees=True, fast_verify=False, attention_tree=False)
    lm._unsloth_warm_drafter = lambda: drafter
    engine = Mock(lm=lm, _exact=False, _invariant=True, _rows=[Mock()], _stream=mx.default_stream(mx.gpu))
    monkeypatch.setattr(S, "SpeculativeEngine", lambda *_, **__: engine)
    monkeypatch.setattr(S, "_warm_tree_transitions", lambda *_: None)
    monkeypatch.setattr(I, "_tree_rows_exact", lambda _: False)
    monkeypatch.setattr(I, "tree_verify_matches", lambda *_: True)
    monkeypatch.setattr(I, "fast_verify_enabled", lambda _: True)
    forbid = Mock(side_effect=AssertionError("sized tree policy queried the device"))
    monkeypatch.setattr(I, "_verify_nax_gpu", forbid)
    monkeypatch.setattr(I, "lane_tile_rows", forbid)
    monkeypatch.setattr(I.nax, "_gpu_generation", forbid)
    monkeypatch.setattr(I.nax, "_nax_gpu", forbid)
    monkeypatch.setattr(I.nax, "nax_available", forbid)
    monkeypatch.setattr(mx, "device_info", forbid)
    monkeypatch.setattr(generate, "generation_mode", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(cache, "make_prompt_cache", lambda _: [])

    S.warm_speculative_rounds(SimpleNamespace(language_model=lm))
    budget = drafter.tree_budget
    expected = {3: 1.0, 4: 1.06, 5: 1.12, 8: 1.30}
    assert budget.prior_work == pytest.approx(expected)
    assert budget._prices == pytest.approx(expected)
    for priced in (1, 2):
        budget.reply_round(object())
        budget.observe(4, (), 0.025)
        assert budget.samples[4] == priced - 1
        budget.observe(4, (), 0.020)
        assert budget.samples[4] == priced
    forbid.assert_not_called()


def test_load_warms_a_qwen4_drafters_sized_tree_widths(qwen4, monkeypatch):
    from unsloth_zoo.mlx import attention, inference, speculative as S
    model = qwen4[0]
    monkeypatch.setattr(inference, "_VERIFY_GDN_VERDICTS", {})
    monkeypatch.setitem(vars(model.language_model), "_unsloth_warm_drafter", None)
    _tree_mode(model, monkeypatch, held = False)
    drafter = _tree_drafter(model)
    drafter._tree = lambda anchor, context, cache, width, scan = None, **_: _crafted_tree(drafter, anchor, list(range(2, 9)), width, context, cache)
    served, target, selects, warm_select = [], S.SpeculativeEngine._greedy_tree_target, [], inference.warm_tree_select
    monkeypatch.setattr(inference, "warm_tree_select", lambda *args: selects.append(attention._TREE_WARMUP.get()) or warm_select(*args))
    monkeypatch.setattr(S.SpeculativeEngine, "_greedy_tree_target", lambda self, row, logits: served.append(row.greedy and row.normalizes) or target(self, row, logits))
    for predrafts in (True, False):
        if not predrafts:
            drafter, drafter._tree = monkeypatch.setattr(inference, "predraft_attention", lambda model: 0) or _tree_drafter(model), drafter._tree
        S.warm_speculative_rounds(model)
        budget = drafter.tree_budget
        assert drafter.sized_trees and isinstance(budget, S.SizedTreeBudget) and list(budget.prior_work) == list(range(3, 9)), predrafts
        assert (budget._plain_prior is not None) == drafter.fast_verify and not budget.compare_chain and budget._reply_widths is not None
    assert served and all(served) and selects and None not in selects

    def fail_plain(*args):
        raise RuntimeError("plain timing failed")

    monkeypatch.setattr(S.SpeculativeEngine, "_plain", fail_plain)
    S.warm_speculative_rounds(model)
    assert isinstance(drafter.tree_budget, S.SizedTreeBudget) and drafter.tree_budget._plain_prior is None


def test_load_builds_the_ranked_head_that_sampled_replies_use(monkeypatch):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference as I, matmul, nax, speculative as S
    if not nax.nax_available():
        pytest.skip("the ranked head needs tensor units")
    model, _ = _qwen4_model()
    head = nn.QuantizedLinear(512, 1024, bias = False, group_size = 64, bits = 8)
    head.set_dtype(mx.bfloat16)
    model.language_model.lm_head = head.eval()
    _tree_mode(model, monkeypatch)
    monkeypatch.delenv("UNSLOTH_MLX_VERIFY_HEAD_SHORTLIST", raising = False)
    drafter = _tree_drafter(model)
    drafter._tree = lambda anchor, context, cache, width, scan = None, **_: _crafted_tree(drafter, anchor, list(range(2, 9)), width, context, cache)
    monkeypatch.setitem(vars(model.language_model), "_unsloth_warm_drafter", lambda: drafter)
    drawn, offered, draw, fits = [], [], matmul.ranked_head_draw, I.ranked_head_widths
    monkeypatch.setattr(matmul, "ranked_head_draw", lambda x, *a, **kw: drawn.append((x.shape[0], kw["temperature"])) or draw(x, *a, **kw))

    def served(lm, widths):
        offered.append(fits(lm, (2, 3, 8, 9)))
        if len(offered) > 1:
            return fits(lm, widths)
        with monkeypatch.context() as patch:
            patch.setattr(matmul, "ranked_head_supported", lambda *a: False)
            assert not fits(lm, widths)
        with monkeypatch.context() as patch:
            patch.setattr(I, "_LANE_LOW_ROWS", 6)
            assert fits(lm, widths) == (7, 8)
        return fits(lm, widths)
    monkeypatch.setattr(I, "ranked_head_widths", served)
    S.warm_speculative_rounds(model)
    assert drawn == [(n, 1.0) for n in range(3, 9)] and offered == [(3, 8)]
    assert "_unsloth_ranked_head_copy" in vars(head) and isinstance(drafter.tree_budget, S.SizedTreeBudget)
    drafter.sized_trees, drafter.tree_widths = False, (8,)
    del vars(head)["_unsloth_ranked_head_copy"], drawn[:]
    S.warm_speculative_rounds(model)
    assert drawn == [(8, 1.0)] and "_unsloth_ranked_head_copy" in vars(head) and isinstance(drafter.tree_budget, S.SizedTreeBudget)
    drafter.sized_trees, drafter.tree_widths = True, tuple(range(3, 9))
    monkeypatch.setattr(matmul, "ranked_head_draw", Mock(side_effect = RuntimeError("no such kernel")))
    for _ in range(2):   # greedy replies keep their trees, and no later round asks for the failed kernel
        S.warm_speculative_rounds(model)
        assert matmul.ranked_head_draw.call_count == 1 and isinstance(drafter.tree_budget, S.SizedTreeBudget)
    assert offered[2:] == [(3, 8), ()] and "_unsloth_ranked_head_copy" not in vars(head)


@pytest.mark.parametrize("prompt", [58, 2040])
def test_qwen4_tree_rounds_keep_the_reply_and_each_committed_paths_history(qwen4, monkeypatch, prompt):
    from unsloth_zoo.mlx import inference
    from unsloth_zoo.mlx.generate import SamplingParams
    (model, ids), lm = qwen4, qwen4[0].language_model
    ids = [(ids[0] * 64)[:prompt], ids[1]]
    ple, qsa = next(i for i, layer in enumerate(lm.model.layers) if "ple" in layer), [i for i, layer in enumerate(lm.model.layers) if not layer.is_linear]
    monkeypatch.setattr(inference, "_VERIFY_GDN_FOLDS", {})
    # Path-sum tree rows round apart from plain decoding, so the reply is compared on the scan.
    monkeypatch.setattr(inference, "_tree_pathsum_ready", lambda: False)
    with _tree_mode(model, monkeypatch, held = False):
        _qwen4_trees_settled(model, ids[1], 8)
        sparse = Mock(wraps = inference._qsa_tree_attention)
        monkeypatch.setattr(inference, "_qsa_tree_attention", sparse)
        expected = _solo(model, ids[0], 64, SamplingParams())
        engine, reference, commits = _tree_engine(model, monkeypatch, rows = 8, cycle = (("draft", 4), ("draft", 4), ("plain", 3)))
        reference += expected
        sequence, commit, held = ids[0] + expected, inference.tree_commit, []

        def checked(transaction, cache, path):
            held.append(len(found := inference.tree_index_rows(cache)) == 2 * len(qsa) and submitted.keys() >= set(map(id, found)))
            commit(transaction, cache, path)
            fed = cache[qsa[0]].offset
            held.append(cache[ple][3].tolist() == [sequence[fed - 2 : fed]] and all(
                cache[i].index_keys.shape[1] == fed and cache[i].index_position_ids.tolist() == [list(range(fed))] for i in qsa))
        monkeypatch.setattr(inference, "tree_commit", checked)
        submitted, submit = {}, mx.async_eval
        monkeypatch.setattr(mx, "async_eval", lambda *a: submitted.update((id(x), x) for x in (a[0] if len(a) == 1 and isinstance(a[0], list) else a)) or submit(*a))
        tokens, _ = _scored_reply(model, ids, engine, 64)
    assert tokens == expected and held and all(held) and sparse.called == (prompt > 2000)
    assert sum(path != list(range(len(path))) for path in commits) >= 4
    folds = [verdict for key, verdict in inference._VERIFY_GDN_FOLDS.items() if key[-1] is True]   # a tree after a tree
    assert folds and all(folds)


@pytest.mark.parametrize("exact", [False, True])
def test_a_qwen4_tree_reaching_the_indexers_sparse_start_verifies_as_a_chain(qwen4, monkeypatch, exact):
    from unsloth_zoo.mlx import attention, inference
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx.speculative import EngineRow, RoundPlan, RowPlan
    (model, ids), lm = qwen4, qwen4[0].language_model
    indexer = next(layer.self_attn.indexer for layer in lm.model.layers if not layer.is_linear)
    start = (indexer.block_topk + 1) * indexer.compress_ratio
    prompt = (ids[0] * 64)[: start - 8]
    with _tree_mode(model, monkeypatch, held = False):
        for width in (4, 5, 8):
            _qwen4_trees_settled(model, ids[1], width)
        engine, _, _ = _tree_engine(model, monkeypatch, rows = 8)
        cache, first, hidden = _prefill(lm, prompt, SamplingParams(), (), engine.drafter)
        engine.add(EngineRow(cache = cache, pending = first, prompt = prompt, max_tokens = 64, hidden = hidden))
        plan = RoundPlan("round", rows = (RowPlan("draft", 7),))
        assert inference.tree_verify_fits(lm, cache, 7) and not inference.tree_verify_fits(lm, cache, 8)
        assert not engine._tree_plan(plan, engine._states()).tree
        engine.drafter.tree_budget.choose = lambda room: 7
        assert engine._tree_plan(plan, engine._states()).tree == 7
        kept = _clone(cache)
        with pytest.raises(RuntimeError, match = "dense regime"):
            _qwen4_verified(lm, cache, [first, *ids[1][:7]], _tree_block(QWEN4_TREES[8])[0])
        assert _qwen4_held_alike(cache, kept, 0)
        cache = _prefill(lm, (ids[0] * 64)[: start - 1], SamplingParams())[0]
        held = inference._invariant_attention_held
        monkeypatch.setattr(inference, "_invariant_attention_held", lambda module: exact or held(module))
        assert inference.tree_verify_fits(lm, cache, 8) != exact
        verdicts = dict(inference._QSA_TREE_VERDICTS)
        kernel = attention._select_kernel() is not None and os.environ.get("UNSLOTH_MLX_QSA_SELECT", "1") != "0"
        assert {key[2] for key in verdicts} == {False, kernel}
        for switch, fits in (("UNSLOTH_MLX_QSA_SELECT", not exact), ("UNSLOTH_MLX_QSA_DECODE", False)):
            with monkeypatch.context() as patch:
                patch.setenv(switch, "0")
                assert inference.tree_verify_fits(lm, cache, 8) == fits, switch
                assert (inference._qsa_tree_pick_routes() == (False,)) == (switch.endswith("SELECT") or not kernel)
        if kernel:
            with monkeypatch.context() as patch:
                patch.setattr(inference, "_QSA_TREE_VERDICTS", {})
                patch.setattr(attention, "select_blocks", Mock(side_effect = ValueError("unsupported")))
                inference._qsa_tree_admit(lm, cache, 8)
                assert {key[2]: verdict for key, verdict in inference._QSA_TREE_VERDICTS.items()} == {False: True, True: False}
        assert inference._QSA_TREE_SPLIT and all(inference._QSA_TREE_SPLIT.values())
        split = attention.split_attention
        if not exact:
            from unsloth_zoo.mlx import nax as _nax
            seen_nax = []
            with monkeypatch.context() as patch:
                patch.setattr(attention, "split_attention", lambda *a, **kw: (seen_nax.append(kw.get("use_nax")) or split(*a, **kw)))
                patch.setenv("UNSLOTH_MLX_NAX", "0")
                _qwen4_verified(lm, _clone(cache), [first, *ids[1][:7]], _tree_block(QWEN4_TREES[8])[0])[1].abort()
                assert seen_nax and all(flag is False for flag in seen_nax)
                seen_nax.clear()
                patch.delenv("UNSLOTH_MLX_NAX", raising = False)
                patch.setattr(inference, "_QSA_TREE_SPLIT", {k: v for k, v in inference._QSA_TREE_SPLIT.items() if not k[2]})
                inference._qsa_tree_admit(lm, cache, 8)
                seen_nax.clear()
                _qwen4_verified(lm, _clone(cache), [first, *ids[1][:7]], _tree_block(QWEN4_TREES[8])[0])[1].abort()
                assert seen_nax and all(flag is _nax.nax_available() for flag in seen_nax)

        def nudged(*args, **kwargs):
            out = split(*args, **kwargs)
            if len(args) < 8:
                return out
            bits = out.view(mx.uint16).reshape(-1)
            return mx.concatenate([bits[:1] + 1, bits[1:]]).reshape(out.shape).view(out.dtype)

        def failing(*args, **kwargs):
            raise RuntimeError("Unable to build metal library from source")
        with monkeypatch.context() as patch:
            native = inference._qsa_tree_attention
            patch.setattr(inference, "_QSA_TREE_VERDICTS", {})
            patch.setattr(inference, "_QSA_TREE_SPLIT", {})
            patch.setattr(inference, "_qsa_tree_attention", lambda *args: native(*args) * (1 if getattr(args[-1], "split", False) else 1.1))
            inference._qsa_tree_admit(lm, cache, 8)
            assert all(inference._QSA_TREE_VERDICTS.values()) and all(inference._QSA_TREE_SPLIT.values())
            patch.setattr(inference, "_QSA_TREE_VERDICTS", {})
            patch.setattr(attention, "split_attention", failing)
            inference._qsa_tree_admit(lm, cache, 8)
            assert all(inference._QSA_TREE_VERDICTS.values()) and all(inference._QSA_TREE_SPLIT.values())
        gate_only = lambda *args, **kwargs: split(*args, **kwargs) * (1 if kwargs.get("gate") is None else 1.1)
        for broken in (lambda *args, **kwargs: split(*args, **kwargs) * 1.1, nudged, failing, gate_only):
            with monkeypatch.context() as patch:
                patch.setattr(attention, "split_attention", spy := Mock(side_effect = broken))
                patch.setattr(inference, "_QSA_TREE_VERDICTS", {})
                patch.setattr(inference, "_QSA_TREE_SPLIT", {})
                inference._qsa_tree_admit(lm, cache, 8)
                assert all(inference._QSA_TREE_VERDICTS.values()) and inference._QSA_TREE_SPLIT and not any(inference._QSA_TREE_SPLIT.values())
                if not exact:
                    spy.reset_mock()
                    _qwen4_verified(lm, _clone(cache), [first, *ids[1][:7]], _tree_block(QWEN4_TREES[8])[0])[1].abort()
                    assert not spy.called
        for route in inference._qsa_tree_pick_routes():
            monkeypatch.setattr(inference, "_qsa_tree_kernel_picks", lambda indexer: route)
            for served, refused in itertools.product((route, not route), (5, 8)):
                monkeypatch.setattr(inference, "_QSA_TREE_VERDICTS", {**verdicts, **{
                    key: False for key in verdicts if key[1] == refused and key[2] == served}})
                assert inference.tree_verify_fits(lm, cache, 4) != exact
                assert inference.tree_verify_fits(lm, cache, 8) == (served != route and not exact), (route, served, refused)
        monkeypatch.setattr(inference, "_QSA_TREE_VERDICTS", verdicts)
        if exact:
            with pytest.raises(RuntimeError, match = "dense regime"):
                _qwen4_verified(lm, cache, [first, *ids[1][:7]], _tree_block(QWEN4_TREES[8])[0])


@pytest.mark.parametrize("axes,count", [(1, 2), (3, 2), (1, 8), (1, 9)])
def test_qsa_pools_complete_prefix_blocks_only_after_a_bitwise_check(qwen4, monkeypatch, axes, count):
    from unsloth_zoo.mlx import inference
    idx = next(layer.self_attn.indexer for layer in qwen4[0].language_model.model.layers if not layer.is_linear)
    kernel, launches = inference._qsa_index_prep_kernel(), []
    length = count * idx.compress_ratio + 1
    keys = mx.random.normal((1, length, idx.head_dim), key = mx.random.key(12)).astype(mx.bfloat16)
    ids = mx.arange(axes * length).reshape(axes, 1, length) + 7
    args = idx, keys, ids if axes == 3 else ids[0], count
    want = inference._qsa_prefix_blocks(*args, False)
    for corrupt in (False, True):
        def launch(**kw):
            launches.append(kw)
            query, path = kernel(**kw)
            return query, path[::-1] if corrupt else path
        monkeypatch.setattr(inference, "_qsa_index_prep_kernel", lambda: launch)
        monkeypatch.setattr(inference, "_QSA_INDEX_PREP_VERDICTS", {})
        launches.clear()
        for _ in range(2):
            assert _bits(inference._qsa_prefix_blocks(*args, True), want)
        assert len(launches) == (0 if count > 8 else 1 if corrupt else 2)
        if not corrupt and count <= 8:
            for fewer in range(1, count):
                assert _bits(inference._qsa_prefix_blocks(*args[:3], fewer, True), want[:, :, :fewer])
            assert len(inference._QSA_INDEX_PREP_VERDICTS) == 1 and all(kw["template"] == launches[0]["template"] for kw in launches)


def test_qsa_path_blocks_read_prefix_and_projected_keys(qwen4, monkeypatch):
    from unsloth_zoo.mlx import inference
    indexer = next(layer.self_attn.indexer for layer in qwen4[0].language_model.model.layers if not layer.is_linear)
    monkeypatch.setattr(inference, "_QSA_INDEX_PREP_VERDICTS", {})
    kernel, launches = inference._qsa_index_prep_kernel(), []
    monkeypatch.setattr(inference, "_qsa_index_prep_kernel", lambda: lambda **kw: launches.append(kw) or kernel(**kw))
    rows, width = indexer.compress_ratio, indexer.head_dim
    qk = mx.random.normal((1, rows, (indexer.n_heads + 1) * width), key = mx.random.key(7)).astype(mx.bfloat16)
    positions = mx.arange(3 * rows).reshape(3, 1, rows) + 11
    for n in (0, rows - 1):
        keys = mx.random.normal((1, n, width), key = mx.random.key(n)).astype(qk.dtype)
        ids = positions[..., :n] - 5
        joined = mx.concatenate([keys, qk[..., -width:]], axis = 1), mx.concatenate([ids, positions], axis = -1)
        gather = (mx.arange(rows)[:, None] + mx.arange(rows)) % (n + rows)
        args = indexer, qk, *joined, positions, gather, 1
        want = inference._qsa_index_prep(*args)
        got = inference._qsa_index_prep(*args, (keys, ids))
        assert got is not None and want is not None and all(_bits(a, b) for a, b in zip(got, want))
        assert launches[-1]["inputs"][1] is (keys if n else qk)
        assert launches[-1]["inputs"][7] is (ids if n else positions)


@pytest.mark.parametrize("picks", [False, True])
def test_a_qwen4_sparse_tree_preps_its_indexer_rows_in_one_kernel(qwen4, monkeypatch, picks):
    from unsloth_zoo.mlx import attention, inference
    from unsloth_zoo.mlx.generate import SamplingParams
    (model, ids), lm = qwen4, qwen4[0].language_model
    indexer = next(layer.self_attn.indexer for layer in lm.model.layers if not layer.is_linear)
    past = (indexer.block_topk + 1) * indexer.compress_ratio - 1
    cache = _prefill(lm, (ids[0] * 64)[:past], SamplingParams())[0]
    kernel, select, launches, owns, blocks = inference._qsa_index_prep_kernel(), attention.select_blocks, [], [], []
    monkeypatch.setattr(inference, "_QSA_INDEX_PREP_VERDICTS", {})
    monkeypatch.setattr(inference, "_qsa_index_prep_kernel", lambda: lambda **kw: launches.append(kw) or kernel(**kw))
    monkeypatch.setattr(attention, "select_blocks", lambda *args: owns.append(args[4] is not None) or blocks.append(
        args[0].shape[-1]) or select(*args))
    monkeypatch.setattr(inference, "_qsa_tree_kernel_picks", lambda indexer: picks)
    selector, selected = attention._select_kernel, []
    monkeypatch.setattr(attention, "_select_kernel", lambda own = False: lambda **kw: selected.append(kw) or selector(own)(**kw))
    (block, _), tokens, layers = _tree_block(QWEN4_TREES[8]), ids[1][:8], sum(not layer.is_linear for layer in lm.layers)
    with _tree_mode(model, monkeypatch, held = False):
        _qwen4_trees_settled(model, ids[1], 8)
        assert inference.tree_verify_fits(lm, cache, 8)
        with monkeypatch.context() as patch:
            patch.setenv("UNSLOTH_MLX_QSA_TREE_FUSED", "0")
            launches.clear(), owns.clear()
            stock, transaction = _qwen4_verified(lm, _clone(cache), tokens, block)
            transaction.abort()
            assert not launches and owns == [False] * layers * picks
        owns.clear()
        for _ in range(2):
            logits, transaction = _qwen4_verified(lm, _clone(cache), tokens, block)
            transaction.abort()
            assert _bits(logits, stock)
        assert len(launches) == 2 * layers and all(kw["inputs"][2].shape[1] == 2 * indexer.compress_ratio for kw in launches)
        suffix = past % indexer.compress_ratio
        assert all(kw["inputs"][1].shape[1] == kw["inputs"][7].shape[-1] == suffix + len(tokens) for kw in launches)
        assert owns == [True] * 2 * layers * picks and inference._QSA_INDEX_PREP_VERDICTS and all(
            inference._QSA_INDEX_PREP_VERDICTS.values())
        with monkeypatch.context() as patch:
            history_rows = inference._qsa_history_rows
            def promoted(*args):
                keys, positions = history_rows(*args)
                return keys, positions.astype(mx.int64)
            patch.setattr(inference, "_qsa_history_rows", promoted)
            launches.clear()
            assert _bits(_qwen4_verified(lm, _clone(cache), tokens, block)[0], stock)
            assert len(launches) == layers and all(kw["inputs"][1].shape[1] == kw["inputs"][7].shape[-1] == suffix for kw in launches)
        run = _clone(cache)
        inference.tree_commit(_qwen4_verified(lm, run, tokens, block)[1], run, [0])
        with monkeypatch.context() as patch:
            patch.setenv("UNSLOTH_MLX_QSA_TREE_FUSED", "0")
            want = _qwen4_verified(lm, _clone(run), tokens, block)[0]
        bare = _clone(run)
        for entry in bare:
            if hasattr(entry, "index_block_keys"):
                entry.index_block_keys = None
        starts = lambda: [(kw["inputs"][2][0, 0].item(), kw["inputs"][1].shape[1]) for kw in launches if dict(kw["template"])["H"]]
        blocks.clear(), launches.clear()
        assert _bits(_qwen4_verified(lm, run, tokens, block)[0], want) and blocks == [(past + 1) // indexer.compress_ratio] * picks
        assert sum(dict(kw["template"])["H"] == 0 for kw in launches) == layers
        assert starts() == [(4, 4)] * layers
        launches.clear()
        assert _bits(_qwen4_verified(lm, bare, tokens, block)[0], want) and starts() == [(past + 1, past + 1)] * layers
        launches.clear()
        def built():
            pipelines = {(tuple(kw["template"]), *((x.dtype, x.size < 8) for x in kw["inputs"])) for kw in launches + selected}
            launches.clear(), selected.clear()
            return pipelines
        built()
        inference.warm_tree_select(run, lm.model.layers, (3, 8))
        warmed = built()
        assert {dict(template).get("EMPTY") for template, *_ in warmed} == {None, False, True}
        assert sum(key[0] == "prefix" for key in inference._QSA_INDEX_PREP_VERDICTS) == 2
        for width in (3, 5, 8):
            if width != 8:
                _qwen4_trees_settled(model, ids[1], width)
            built()
            for committed in ([0], [0, 1], [0]):
                _qwen4_verified(lm, _clone(run), tokens[:width], _tree_block(QWEN4_TREES[width])[0])[1].abort()
                inference.tree_commit(_qwen4_verified(lm, run, tokens, block)[1], run, committed)
            seen = built()
            assert seen and seen <= warmed
        qk, keys, ids = mx.zeros((1, 3, 5 * 128), mx.bfloat16), mx.zeros((1, 8, 128), mx.bfloat16), mx.arange(8)[None]
        assert inference._qsa_index_prep(indexer, qk, keys, ids, ids[:, :3], None, 0) is not None
        with monkeypatch.context() as patch:
            patch.setattr(indexer, "compress_ratio", 1)   # MLX's mean over one key keeps -0
            assert inference._qsa_index_prep(indexer, qk, keys, ids, ids[:, :3], mx.zeros((3, 1), mx.int32), 1) is None

        def nudged(**kw):
            query, path = kernel(**kw)
            bits = path.view(mx.uint32).reshape(-1)
            return query, mx.concatenate([bits[:-1], bits[-1:] ^ 1]).reshape(path.shape).view(mx.float32)
        def negated(**kw):
            query, path = kernel(**kw)
            return -query, path
        for broken in (nudged, negated):
            monkeypatch.setattr(inference, "_QSA_INDEX_PREP_VERDICTS", {})
            monkeypatch.setattr(inference, "_qsa_index_prep_kernel", lambda: broken)
            for _ in range(2):
                logits, transaction = _qwen4_verified(lm, _clone(cache), tokens, block)
                transaction.abort()
                assert _bits(logits, stock) and list(inference._QSA_INDEX_PREP_VERDICTS.values()) == [False]


def _glimmer_round_model(monkeypatch, dtype = mx.float32, vocab_size = 128, heads = (2, 1, 64)):
    from mlx_vlm.models.muse_glimmer.config import TextConfig
    from mlx_vlm.models.muse_glimmer.language import LanguageModel

    monkeypatch.delenv("UNSLOTH_MLX_FAST_VERIFY", raising = False)
    mx.random.seed(0)
    model = LanguageModel(TextConfig(hidden_size = 128, intermediate_size = 256, head_dim = heads[2], vocab_size = vocab_size,
                                     num_hidden_layers = 2, num_attention_heads = heads[0], num_key_value_heads = heads[1],
                                     sliding_window = 16))
    model.eval()
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


def _glimmer_round_row(model, uid, length, **kwargs):
    from unsloth_zoo.mlx.speculative import EngineRow

    prompt = [(uid * 11 + i) % 100 + 1 for i in range(length)]
    cache = model.make_cache()
    mx.eval(model(mx.array([prompt]), cache = cache).logits)
    return EngineRow(cache, 1, prompt, uid = uid, **kwargs)


def _glimmer_round_follows(lm, entries, tokens, emitted = 0, atol = 2e-5):
    logits = lm(mx.array([tokens])).logits[0].astype(mx.float32)
    actual = lm(mx.array([tokens[-1:]]), cache = entries).logits[0, -1]
    assert [entry.offset for entry in entries] == [len(tokens)] * len(entries)
    assert mx.allclose(actual, logits[-1], atol = atol).item()
    for i in range(len(tokens) - emitted, len(tokens)):
        assert (logits[i - 1].max() - logits[i - 1, tokens[i]]).item() <= atol


@pytest.mark.parametrize("kept", [(1, 3), (3, 1)])
@pytest.mark.parametrize("mode", ["default", "undeclared", "uniform", "fast", "rectangular", "wrapped-drafter", "two-only"])
def test_glimmer_round_gate_uses_live_cache_layout_and_target_policy(mode, kept, monkeypatch):
    from mlx_vlm.models import cache
    from unsloth_zoo.mlx import inference, speculative as S
    from unsloth_zoo.mlx.generate import generation_mode

    lm = _glimmer_round_model(monkeypatch)
    native = callable(lm.requires_uniform_batch_acceptance)
    if mode == "undeclared":
        monkeypatch.delattr(type(lm), "requires_uniform_batch_acceptance")
    elif mode == "uniform":
        monkeypatch.setattr(lm, "requires_uniform_batch_acceptance", lambda entries: True)
    elif mode in ("rectangular", "two-only"):
        monkeypatch.setattr(lm, "requires_uniform_batch_acceptance",
                            lambda entries: mode == "two-only" and entries[0].offset.shape[0] != 2)
    elif mode == "fast":
        monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    engine = S.SpeculativeEngine(lm, _rounds_only())
    left, right, third = [_glimmer_round_row(lm, uid, 10 + uid, max_tokens = 32) for uid in range(3)]
    if mode == "rectangular":
        for row in (left, right, third):
            ragged = row.cache[1]
            entry = cache.KVCache()
            entry.state = ragged.state
            row.cache[1] = entry

    def decode(*kept):
        """One step: a round keeping `kept` tokens per row where the gate is open, else one plain token each."""
        rounds, drafted = engine._rounds_allowed(), [row.draft_n for row in engine._rows]
        for row, keep in zip(engine._rows, kept):
            tokens = list(row.tokens)
            for _ in range(keep):
                tokens.append(mx.argmax(lm(mx.array([tokens])).logits[0, -1]).item())
            drafts = (tokens[-keep:-1] + [(tokens[-1] + 1) % 128] * 4)[:4]
            row.proposer = SimpleNamespace(propose = lambda history, size, drafts = drafts: drafts[:size])
        with generation_mode(lm, call = ("batch", "speculative")):
            assert inference._fast_verify_held(lm) == (mode == "fast")
            outputs = list(engine.step(lambda: True))
        assert [(len(out.tokens), out.draft_n) for out in outputs] == [(keep, n + 4) if rounds else (1, n) for keep, n in zip(kept, drafted)]
        for i, row in enumerate(engine._rows):
            _glimmer_round_follows(lm, [entry.extract(i) for entry in engine.cache], row.tokens, len(outputs[i].tokens))

    engine.add(left)
    assert engine._rounds_allowed()
    engine.add(right)
    if mode == "wrapped-drafter":
        engine.drafter = SimpleNamespace(model = SimpleNamespace(requires_uniform_batch_acceptance = True))
        engine._refresh_batch_rounds()
        engine.drafter = None
    assert engine._rounds_allowed() == (native and mode in ("default", "two-only"))
    decode(*kept)
    engine.add(third)
    assert engine._rounds_allowed() == (native and mode in ("default", "wrapped-drafter"))
    decode(*kept, 2)
    engine.remove(1)
    assert engine._rounds_allowed() == (native and mode in ("default", "two-only", "wrapped-drafter"))
    decode(*kept)
    engine.remove(0)
    assert engine.rows == [2] and engine._rounds_allowed()


@pytest.mark.parametrize("format", ["bf16", "fp16", "nvfp4"])
@pytest.mark.parametrize("lengths,ticks", [((9, 11), 0), ((13, 16), 0), ((25, 26), 3)])
def test_glimmer_round_commit_retains_each_rows_verified_kv(format, lengths, ticks, monkeypatch):
    import mlx.nn as nn
    from mlx_vlm.models import cache
    from unsloth_zoo.mlx import speculative as S

    if not hasattr(cache, "RaggedBatchKVCache"):
        pytest.skip("Needs mlx-vlm's ragged full cache")
    lm = _glimmer_round_model(monkeypatch, mx.float16 if format == "fp16" else mx.bfloat16)
    if format == "nvfp4":
        nn.quantize(lm, group_size = 16, bits = 4, mode = "nvfp4")
        mx.eval(lm.parameters())
    engine = S.SpeculativeEngine(lm, _rounds_only())
    for uid, length in enumerate(lengths):
        engine.add(_glimmer_round_row(lm, uid, length))
    assert engine._rounds_allowed()
    for tick in range(ticks):
        mx.eval(lm(mx.array([[tick + 2], [tick + 10]]), cache = engine.cache).logits)
    for keeps, tokens in [((1, 3), [[1, 2, 3, 4], [11, 12, 13, 14]]), ((3, 1), [[31, 32, 33, 34], [41, 42, 43, 44]])]:
        previous = [[layer.extract(i) for i in range(2)] for layer in engine.cache]
        starts = [None if isinstance(layer, cache.BatchRotatingKVCache)
                  else (layer.offset + layer.left_padding).tolist() for layer in engine.cache]
        logits, _, txn = engine._verify(mx.array(tokens))
        mx.eval(logits)
        expected = []
        for layer, prior, start in zip(engine.cache, previous, starts):
            update = txn._rotating[id(layer)].updates[0] if start is None else None
            for i, (single, kept) in enumerate(zip(prior, keeps)):
                for key, name in enumerate(("keys", "values")):
                    past = getattr(single, name)
                    if start is None:
                        past = single._temporal_order(past)[..., -single.size():, :]
                        added = update[key][i:i+1, :, :kept]
                    else:
                        past = past[..., :single.size(), :]
                        added = getattr(layer, name)[i:i+1, :, start[i]:start[i]+kept]
                    prefix = mx.concatenate([past, added], axis = 2)
                    size = min(single.size() + kept, layer.max_size) if start is None else single.size() + kept
                    expected.append((layer, i, name, single.offset + kept, prefix[..., -size:, :]))
        txn.commit(keeps)
        for layer, i, name, offset, wanted in expected:
            row = layer.extract(i)
            assert row.offset == offset
            assert _bits(getattr(row, name)[..., -row.size():, :], wanted)


@pytest.mark.parametrize("dtype, lengths, pieces, route", [
    (mx.bfloat16, (23, 9), [8], "split"), (mx.float16, (9, 23, 14), [3], "split"),
    (mx.bfloat16, (9, 23), [5], "off"), (mx.bfloat16, (9, 23), [8], "slower"), (mx.float32, (23, 9), [8], "fp32"), (mx.bfloat16, (23,), [8], "stock"),
    (mx.bfloat16, (23, 9), [13], "split"), (mx.float16, (9, 23, 14), [8, 3], "split"), (mx.bfloat16, (23, 9), [8, 5], "off"),
])
def test_glimmer_round_attends_each_requests_own_keys(dtype, lengths, pieces, route, monkeypatch):
    from mlx_vlm.models import cache
    from mlx_vlm.models.muse_glimmer import language
    from unsloth_zoo.mlx import inference, speculative as S

    if not hasattr(cache, "RaggedBatchKVCache") or not hasattr(language, "_verify_attention"):
        pytest.skip(reason="Needs mlx-vlm's ragged full cache and grouped verify attention")
    monkeypatch.setenv("UNSLOTH_MLX_SPLIT_VERIFY_ATTENTION", str(int(route != "off")))
    monkeypatch.setattr(inference.attention, "split_batch_pays", lambda *args: route != "slower")
    if route == "split" and not inference.attention.split_tree_attention_ready(max(pieces)):
        pytest.skip(reason="Needs the split kernel")
    lm, rows, width, seen = _glimmer_round_model(monkeypatch, dtype, heads = (32, 2, 128)), len(lengths), sum(pieces), []
    engine, histories = S.SpeculativeEngine(lm, _rounds_only()), []
    for uid, length in enumerate(lengths):
        engine.add(row := _glimmer_round_row(lm, uid, length))
        histories.append(list(row.prompt))
    kernel, sdpa = inference.attention.split_verify_attention, mx.fast.scaled_dot_product_attention
    monkeypatch.setattr(inference.attention, "split_verify_attention", lambda q, *args, mask, **kwargs: seen.append(mask.shape[:2]) or kernel(q, *args, mask = mask, **kwargs))
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", lambda q, *args, **kwargs: seen.append(q.shape[1:3]) or sdpa(q, *args, **kwargs))
    shape = {"split": lambda piece: (rows, piece), "stock": lambda piece: (32, piece)}.get(route, lambda piece: (4, 8 * piece))
    for keeps in ((1, 3, 2)[:rows], None):
        block = mx.random.randint(1, 100, (rows, width), key = mx.random.key(width))
        with inference.fused_centered_decoder(lm):
            logits, _, txn = engine._verify(block)
        assert seen == [shape(piece) for piece in pieces for _ in lm.layers]
        for tokens, ids, got in zip(histories, block.tolist(), logits):
            assert mx.allclose(got, lm(mx.array([tokens + ids])).logits[0, -width:], atol = 2e-5 if dtype == mx.float32 else 0.02).item()
        if keeps:
            txn.commit(keeps)
            histories = [tokens + ids[:keep] for tokens, ids, keep in zip(histories, block.tolist(), keeps)]
        seen.clear()


@pytest.mark.parametrize("dtype, prompt, width, passes, split", [
    (mx.bfloat16, 260, 16, [16], [16]), (mx.float16, 260, 11, [11], [11]), (mx.bfloat16, 23, 16, [16], []),
    (mx.bfloat16, 260, 18, [8, 8, 2], []), (mx.float32, 260, 11, [8, 3], []),
])
def test_glimmer_round_of_one_request_reads_a_wide_block_in_one_pass(dtype, prompt, width, passes, split, monkeypatch):
    from mlx_vlm.models import cache
    from unsloth_zoo.mlx import inference, speculative as S

    if not inference.attention.split_tree_attention_ready(16):
        pytest.skip(reason="Needs the split kernel at 16 rows")
    lm, seen = _glimmer_round_model(monkeypatch, dtype, heads = (32, 2, 128)), []
    engine = S.SpeculativeEngine(lm, _rounds_only())
    engine.add(row := _glimmer_round_row(lm, 0, prompt))
    history, call, launched, kernel = list(row.prompt), type(lm).__call__, [], inference.attention.split_verify_attention
    monkeypatch.setattr(inference.attention, "split_verify_attention", lambda q, *args, **kwargs: launched.append(q.shape[2]) or kernel(q, *args, **kwargs))
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", inference.attention.fused_sdpa_over(mx.fast.scaled_dot_product_attention))
    monkeypatch.setattr(type(lm), "__call__", lambda self, ids, *args, **kwargs: seen.append(ids.shape[1]) or call(self, ids, *args, **kwargs))
    for keep in (3, width):
        block = mx.random.randint(1, 100, (1, width), key = mx.random.key(keep))
        with inference.fused_centered_decoder(lm):
            logits, _, txn = engine._verify(block)
        assert seen == passes and launched == split
        history += block[0].tolist()
        want = lm(mx.array([history])).logits[0, -width:]
        assert mx.allclose(logits[0], want, atol = 2e-5 if dtype == mx.float32 else 0.02).item()
        txn.commit([keep])
        history = history[: len(history) - width + keep]
        seen.clear()
        launched.clear()


@pytest.mark.parametrize("change", ["lose", "gain"])
def test_glimmer_round_splits_wrapped_caches_after_a_request_leaves_or_joins(change, monkeypatch):
    from mlx_vlm.models import cache
    from unsloth_zoo.mlx import inference, speculative as S

    if not hasattr(cache, "RaggedBatchKVCache") or not inference.attention.split_tree_attention_ready():
        pytest.skip(reason="Needs mlx-vlm's ragged full cache and the split kernel")
    monkeypatch.setattr(inference.attention, "split_batch_pays", lambda *args: True)
    lm, seen = _glimmer_round_model(monkeypatch, mx.bfloat16, heads = (32, 2, 128)), []
    engine, rows = S.SpeculativeEngine(lm, _rounds_only()), [_glimmer_round_row(lm, uid, length) for uid, length in enumerate((23, 9, 18, 12))]
    for row in rows[:3]:
        engine.add(row)
    steps = mx.random.randint(1, 100, (3, 10), key = mx.random.key(0))
    for step in range(10):
        mx.eval(lm(steps[:, step : step + 1], cache = engine.cache).logits)
    histories = [row.prompt + ids for row, ids in zip(rows, steps.tolist())]
    assert [entry.rotated for entry in engine.cache if isinstance(entry, cache.BatchRotatingKVCache)] == [True]
    if change == "lose":
        engine.remove(0)
        del histories[0]
    else:
        engine.add(rows[3])
        histories.append(rows[3].prompt)
    kernel = inference.attention.split_verify_attention
    monkeypatch.setattr(inference.attention, "split_verify_attention", lambda q, *args, mask, **kwargs: seen.append(mask.shape[:2]) or kernel(q, *args, mask = mask, **kwargs))
    block = mx.random.randint(1, 100, (len(histories), 8), key = mx.random.key(1))
    with inference.fused_centered_decoder(lm):
        logits = engine._verify(block)[0]
    assert seen == [(len(histories), 8)] * 2
    for tokens, ids, got in zip(histories, block.tolist(), logits):
        assert mx.allclose(got, lm(mx.array([tokens + ids])).logits[0, -8:], atol = 0.02).item()


@pytest.mark.parametrize("stop_uid", [0, 1])
def test_glimmer_round_stop_keeps_scored_prefix_for_prompt_cache_reuse(stop_uid, monkeypatch):
    from mlx_vlm.models import cache
    from unsloth_zoo.mlx import speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams

    if not hasattr(cache, "RaggedBatchKVCache"):
        pytest.skip("Needs mlx-vlm's ragged full cache")
    lm = _glimmer_round_model(monkeypatch)
    engine = S.SpeculativeEngine(lm, _script(("plain", 4), ("copy", 4)), logprobs = True)

    def processor(history, logits):
        left, ids = (history * mx.arange(1, history.size + 1)).sum() % 61 + 1, mx.arange(logits.shape[-1])
        return mx.where(ids == left, 0.0, mx.where(ids == left + 64, -0.01 * history.size, -20.0))[None]

    processor.history_only = True
    # The splitmix64 stream of seed 71 from its second output: draw keys for positions 1 to 5.
    keys = [0x7208f77cd2fb905a, 0xa1f3b74f09a42ffb, 0xc9e8ea6a0f96a238, 0x5598637517ec9f7b, 0xb4c9e2bdf3efa38]
    histories, gold, retired = [], [], {}
    for uid in range(2):
        row = _glimmer_round_row(lm, uid, 19 + uid, processors = (processor,), sampling = SamplingParams(temperature = 0.7 * uid, seed = 71),
                                 max_tokens = 7 if uid == stop_uid else 6)
        tokens, scores = [*row.prompt, row.pending], []
        for key in keys:
            raw = processor(mx.array(tokens), mx.zeros((1, 128)))[0]
            tokens.append(mx.argmax(raw / 0.7 + uid * mx.random.gumbel(raw.shape, key = mx.random.key(key))).item())
            scores.append((raw[tokens[-1]] - mx.logsumexp(raw)).item())
        histories.append(tokens)
        gold.append(scores)
        drafts = list(tokens)
        if uid == stop_uid:
            row.stop_tokens = frozenset(tokens[21 + uid : 22 + uid])
        else:
            drafts[23] = 127
        engine.add(row)
        engine._rows[-1].proposer = SimpleNamespace(propose = lambda history, size, drafts = drafts: drafts[len(history):len(history) + size])
        engine.retiring[uid] = lambda take, uid = uid: retired.update({uid: take()})
        if uid == 0:
            first = list(engine.step(lambda: True))
            assert first[0].tokens == tokens[20:21] and engine.controller.steps_planned == 1

    assert engine._rounds_allowed()
    survivor, ends = 1 - stop_uid, [24, 24]
    ends[stop_uid] = 22 + stop_uid
    outputs = list(engine.step())
    assert engine.rows == [survivor] and set(retired) == {stop_uid} and all(out.draft_n > 0 for out in outputs)
    for out in outputs:
        assert out.tokens == histories[out.uid][21:ends[out.uid]]
        assert out.logprobs == pytest.approx(gold[out.uid][1 - out.uid : ends[out.uid] - 20 - out.uid])
    live = _clone(engine.cache)
    engine.remove(survivor)
    for uid, entries in ((stop_uid, retired[stop_uid]), (survivor, live), (survivor, retired[survivor])):
        _glimmer_round_follows(lm, entries, histories[uid][:ends[uid]])


@pytest.mark.parametrize("tree", [False, True])
def test_glimmer_round_admission_consumes_prefetched_context(tree, monkeypatch):
    import mlx.nn as nn
    from mlx_vlm.models import cache
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
    from unsloth_zoo.mlx import matmul, speculative as S

    if not hasattr(cache, "RaggedBatchKVCache"):
        pytest.skip("Needs mlx-vlm's ragged full cache")
    if tree and not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    lm = _glimmer_round_model(monkeypatch, mx.bfloat16, 1024)
    nn.quantize(lm, group_size = 64, bits = 4, class_predicate = lambda path, module: path == "lm_head")
    lm.eval()
    config = DFlash2Config(hidden_size = 128, intermediate_size = 256, vocab_size = 1024, head_dim = 64,
                           num_hidden_layers = 1, num_attention_heads = 2, num_key_value_heads = 1,
                           num_target_layers = 2, target_layer_ids = [0], block_size = 4, mask_token_id = 127,
                           conv_kernel_size = 2, conv_group_size = 32, selector_rank = 8, selector_top_k = 4)
    model = DFlash2DraftModel(config)
    model.set_dtype(mx.bfloat16)
    drafter = S._built(S.ContextDrafter, model, lm)
    if tree:
        drafter.tree_budget = S.SizedTreeBudget({4: 1.0}, compare_chain = True)
    engine = S.SpeculativeEngine(lm, _script(("draft", 3)), drafter)
    left, right = [_glimmer_round_row(lm, i, 18 + i, max_tokens = 16) for i in range(2)]
    for row in (left, right):
        row.hidden = drafter.features(lm(mx.array([row.prompt]), **drafter.capture))
    native, proposed = drafter.draft, []
    alone = [native([], [drafter.start(row.prompt, row.hidden, row.pending)[0]], 3, []) for row in (left, right)]
    drafter.draft = lambda *args: proposed.append(native(*args)) or proposed[-1]
    engine.add(left)
    draft = engine._rows[0].draft
    draft.tree_rows = 4 * tree
    drafter.prefetch([draft])
    assert (draft.prefetched_tree is not None and draft.lattice is not None) if tree else draft.prefetched is not None
    assert not draft.features and draft.cache[0].offset == len(left.prompt)
    engine.add(right)
    output = list(engine.step())
    assert [out.draft_n for out in output] == [3, 3] and mx.array_equal(proposed[0], mx.concatenate(alone))
    assert draft.tree_rows == 0 and draft.prefetched_tree is None and draft.prefetched is not None
    for i, row in enumerate(engine._rows):
        assert row.draft.cache[0].offset == len(row.tokens) - 1
        _glimmer_round_follows(lm, [entry.extract(i) for entry in engine.cache], row.tokens, len(output[i].tokens), 0.02)
    ahead = draft.prefetched
    engine.remove(1)
    assert engine.rows == [0] and engine._rounds_allowed() and engine._rows[0].draft is draft
    output, tokens = list(engine.step()), engine._rows[0].tokens
    assert output[0].draft_n == 6 and mx.array_equal(proposed[1], ahead)
    assert draft.cache[0].offset == len(tokens) - 1
    _glimmer_round_follows(lm, engine.cache, tokens, len(output[0].tokens), 0.02)


@pytest.mark.parametrize("scoped", [False, True])
def test_qwen4_rounds_verify_and_commit_ragged_rows_as_their_own_decode_steps(qwen4, scoped):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx.speculative import EngineRow, SpeculativeEngine
    (model, ids), greedy = qwen4, SamplingParams()
    lm, engine, stepped = model.language_model, SpeculativeEngine(model, _rounds_only()), []
    prompts, streams = [ids[0][:30], ids[1][:16], ids[0][:23]], [ids[0][30:44], ids[0][2:16], ids[0][23:37]]
    # Per-row MRoPE deltas, as image prompts leave them; the last row's is the model's own.
    for uid, (prompt, stream, delta) in enumerate(zip(prompts, streams, (0, -4, 7))):
        cache = make_prompt_cache(lm)
        lm(mx.array([prompt]), cache = cache)
        engine.add(EngineRow(cache = _clone(cache), pending = stream[0], prompt = prompt, sampling = greedy, max_tokens = 32,
                             uid = uid, rope_delta = delta))
        outs = [lm(mx.array([[token]]), cache = cache, rope_deltas = mx.array([[delta]]), return_hidden = True) for token in stream]
        stepped.append((mx.concatenate([out.logits for out in outs], 1), mx.concatenate([out.hidden_states[-1] for out in outs], 1)))
    for row in engine._rows:
        row.draft = object()  # a drafting row, so verify returns the hidden states an MTP head reads
    assert engine._invariant and engine._batch_rounds
    # Rows keep ragged lengths, so a rejected tail left in any cache shows in the next block.
    starts, taped = [0, 0, 0], []
    for keeps in ((5, 2, 3), (1, 5, 2), (4, 3, 1)):
        with inference.exact_batch_invariant_decode(model) if scoped else contextlib.nullcontext():
            logits, hidden, transaction = engine._verify(mx.array([stream[start : start + 5] for stream, start in zip(streams, starts)]))
        assert all(_same([("logits", want_logits[:, start : start + 5]), ("hidden", want_hidden[:, start : start + 5])],
                         [("logits", logits[i : i + 1]), ("hidden", hidden[i : i + 1])])
                   for i, ((want_logits, want_hidden), start) in enumerate(zip(stepped, starts)))
        taped.append(sum("_unsloth_tapes" in vars(entry) for entry in engine.cache))
        transaction.commit(list(keeps))
        for entry in engine.cache:  # as a round does after a ragged commit
            padding = getattr(entry, "left_padding", None)
            if isinstance(padding, mx.array) and not hasattr(entry, "metadata_revision"):
                entry.left_padding = padding + 0
        starts = [start + keep for start, keep in zip(starts, keeps)]
    assert not any("keys" in vars(entry) for entry in engine.cache)
    assert taped == [sum(layer.is_linear for layer in lm.layers) if scoped else 0] * 3


@pytest.mark.parametrize("read", ["next", "mixer"])
def test_a_qwen4_dflash_drafter_reads_its_layer_taps_off_the_decode_and_verify_forward(qwen4, monkeypatch, read):
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.models.qwen4_exp.language import _QWEN4_BATCH_INVARIANT_FORWARD as forward
    from unsloth_zoo.mlx import inference, speculative as S
    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx.generate import SamplingParams
    (model, ids), lm = qwen4, qwen4[0].language_model
    monkeypatch.setenv("UNSLOTH_MLX_QWEN4_DFLASH_TAPS", read) if read == "mixer" else monkeypatch.delenv("UNSLOTH_MLX_QWEN4_DFLASH_TAPS", raising = False)
    drafter = S._built(S.ContextDrafter, _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2"), lm)
    # Checkpoint order; includes layer 0, read by the next PLE layer, and the last, which none reads.
    taps = drafter.capture["capture_layer_ids"] = sorted({0, *drafter.config.target_layer_ids, len(lm.model.layers) - 1}, reverse = True)
    assert "ple" in lm.model.layers[1]
    classes = [type(layer) for layer in lm.model.layers]
    rel = lambda a, b: (mx.linalg.norm((a - b).astype(mx.float32)) / mx.linalg.norm(b.astype(mx.float32))).item()
    assert not S.SpeculativeEngine(model, _rounds_only(), drafter)._invariant
    prompt, block = ids[0][:24], ids[0][24:29]
    cache = make_prompt_cache(lm)
    lm(mx.array([prompt]), cache = cache)
    native = mx.concatenate(lm(mx.array([block]), cache = _clone(cache), capture_layer_ids = taps).hidden_states, axis = -1)
    stepped = _clone(cache)
    logits = mx.concatenate([lm(mx.array([[token]]), cache = stepped).logits for token in block], 1)
    ar = importlib.import_module("mlx_vlm.generate.ar")
    prefill = S._prompt_tail_prefill(getattr(ar.SpeculativePrefill, "unsloth_upstream", ar.SpeculativePrefill))
    one_row = lambda **kwargs: lm(mx.array([[block[0]]]), cache = _clone(cache), **kwargs).hidden_states
    with inference.exact_batch_invariant_decode(model):
        stock = {"capture": one_row(capture_layer_ids = taps), "mtp": one_row(return_hidden = True)}
        with patch.object(inference, "_qwen4_decode_plan", return_value = object()), inference.fused_qwen4_decode(model):
            assert getattr(forward._hyper_connection, "func", None) is inference._qwen4_decode_read
        engine = S.SpeculativeEngine(model, _rounds_only(), drafter)
        assert engine._invariant and engine._taps == taps
        engine.add(S.EngineRow(cache = _clone(cache), pending = block[0], prompt = prompt, sampling = SamplingParams(), max_tokens = 32))
        engine._rows[0].draft = object()  # a drafting row, so verify returns the drafter's features
        with patch.object(forward, "_hyper_connection", Mock(wraps = forward._hyper_connection)) as hc:
            verified, hidden, transaction = engine._verify(mx.array([block]))
        assert "commit" not in vars(transaction)
        reads = [id(call.args[0]) for call in hc.call_args_list]
        layers = lm.model.layers
        assert reads.count(id(lm.model.hyper_connection_mixer)) == (len(taps) if read == "mixer" else 1)
        if read == "next":
            for layer in (layers[i + 1] for i in taps if i + 1 < len(layers)):
                assert reads.count(id(layer.attn_hyper_connection)) == 1 + ("ple" in layer)
        transaction.abort()
        _, _, step = engine._step(mx.array([[block[0]]]))
        # mlx-vlm sends prefill's last token alone to this forward, which drops the captures it asks for.
        draft = S.SpeculativeDraft(_rounds_only(), drafter)
        chunked = prefill("dflash", draft)
        with inference.layer_tap_requests():
            pass
        chunks = _clone(cache)
        chunked.append(lm(mx.array([block[:4]]), cache = chunks, capture_layer_ids = taps))
        want = mx.concatenate(chunked.finish(lm(mx.array([block[4:]]), cache = chunks, capture_layer_ids = taps)).hidden_states, axis = -1)
        prefilling = prefill("dflash", draft)
        prefill("dflash", draft).finish(SimpleNamespace(hidden_states = []))
        row = lm(mx.array([[block[0]]]), cache = _clone(cache), capture_layer_ids = taps)
        prefilling._recorded(row)
        tapped = mx.concatenate(row.hidden_states, axis = -1)
        prefilling.finish(SimpleNamespace(hidden_states = []))
        mtp = one_row(return_hidden = True)

        def failing(*_, draft_model, **__):
            started = prefill("dflash", draft_model)  # noqa: F841 - the traceback keeps it alive
            raise RuntimeError("prefill failed")
            yield

        monkeypatch.setattr(ar, "generate_step", failing)
        with pytest.raises(RuntimeError, match = "prefill failed") as failure:
            draft.admit(model, None, mx.array([prompt]))
        after_failure = one_row(capture_layer_ids = taps)
        del failure
        held = lambda: [str(entry.offset) if hasattr(entry, "offset") else [mx.array(v) for _, v in tree_flatten(entry.state)]
                        for entry in engine._cache]
        offsets = held()
        with monkeypatch.context() as patched, pytest.raises(RuntimeError, match = "skipped its layer taps"):
            patched.setattr(inference, "layer_taps", lambda *_: contextlib.nullcontext([None] * len(taps)))
            engine._verify(mx.array([block]))
        with monkeypatch.context() as patched, pytest.raises(RuntimeError, match = "outside the verify scopes"):
            patched.setitem(vars(lm), "_supports_batch_invariant_decode", lambda: False)
            engine._step(mx.array([[block[1]]]))
    same = lambda: all(a == b if isinstance(a, str) else all(mx.array_equal(x, y).item() for x, y in zip(a, b))
                       for a, b in zip(held(), offsets))
    assert same()
    with pytest.raises(RuntimeError, match = "outside the verify scopes"):
        engine._step(mx.array([[block[1]]]))
    assert same()
    assert _same([("logits", logits)], [("logits", verified)])
    assert hidden.shape[1] == len(block) and step.shape[1] == tapped.shape[1] == 1
    for got in (hidden, step, tapped):
        expected = want[:, : got.shape[1]]
        assert got.shape == expected.shape and mx.allclose(got, expected, atol = 2e-2, rtol = 2e-2).item()
    with inference.exact_batch_invariant_decode(model):
        left = prefill("dflash", draft)  # noqa: F841 - alive, never finished
    with inference.exact_batch_invariant_decode(model):
        after_scope = one_row(capture_layer_ids = taps)
        finished = prefill("dflash", draft)
        with inference.layer_tap_requests():   # released here, so leaving must not restore it
            finished.finish(SimpleNamespace(hidden_states = []))
        after_finish = one_row(return_hidden = True)
        outer, abandoned = prefill("dflash", draft), prefill("dflash", draft)
        del abandoned
        kept = mx.concatenate(outer.finish(lm(mx.array([block]), cache = _clone(cache), capture_layer_ids = taps)).hidden_states, axis = -1)
        assert [type(layer) for layer in lm.model.layers] == classes
        wrapped = []
        elsewhere = threading.Thread(target = lambda: wrapped.append((prefill("dflash", draft), type(lm.model.layers[1]) is not classes[1])[1]))
        elsewhere.start(), elsewhere.join()
        assert wrapped == [read == "next"] and [type(layer) for layer in lm.model.layers] == classes
    # Outside the scopes prefill keeps mlx-vlm's captures, even past a scope entered later.
    unscoped = prefill("dflash", draft)
    with inference.exact_batch_invariant_decode(model):
        tail = mx.concatenate(one_row(capture_layer_ids = taps), axis = -1)
    assert mx.array_equal(mx.concatenate(unscoped.finish(lm(mx.array([block]), cache = _clone(cache), capture_layer_ids = taps)).hidden_states, axis = -1), native).item()
    for untapped, kind in ((mtp, "mtp"), (after_failure, "capture"), (after_scope, "capture"), (after_finish, "mtp")):
        assert len(untapped) == len(stock[kind]) and all(mx.array_equal(a, b).item() for a, b in zip(untapped, stock[kind]))
    assert len(stock["mtp"]) == 1 and stock["mtp"][0].shape[-1] == lm.args.hc_count * lm.args.hidden_size
    slots = [slice(n * lm.args.hidden_size, (n + 1) * lm.args.hidden_size) for n in range(len(taps))]
    # Forwards differ by under 0.2% (relative norm); the next layer's read differs from the mixer's by over 1.4%.
    assert rel(tail, native[:, :1]) < 5e-3 and rel(want[..., slots[-1]], native[..., slots[-1]]) < 5e-3 and rel(kept, want) < 5e-3
    assert [rel(want[..., n], native[..., n]) > 5e-3 for n in slots[:-1]] == [read == "next"] * (len(taps) - 1)
    assert [type(layer) for layer in lm.model.layers] == classes and not any("_unsloth_tap_recording" in vars(layer) for layer in lm.model.layers)


@pytest.mark.parametrize("version,generation,expected", [
    ("0.32.5", 13, {1: 8, 4: 8, 8: 4, 16: 2}), ("0.33.0", 15, {1: 8, 4: 8, 8: 4, 16: 2}),
    ("0.33.0", 13, {1: 8, 4: 2, 8: 1, 16: 1}), ("0.33.0", 14, {1: 8, 4: 2, 8: 1, 16: 1}),
])
def test_causal_chunk_rows_stay_under_the_split_sdpa_threshold(version, generation, expected, monkeypatch):
    from unsloth_zoo.mlx import inference
    monkeypatch.setattr(inference.mx, "__version__", version); monkeypatch.setattr(inference, "_gpu_generation", lambda: generation)
    assert {gqa: inference._causal_chunk_rows(gqa) for gqa in expected} == expected
    assert (inference._vector_launch(16, 1, 9000, 128)[0] == 3) == (expected[16] == 1)


def test_causal_chunk_rows_avoid_split_reductions(monkeypatch):
    from unsloth_zoo.mlx import inference

    monkeypatch.setattr(mx, "__version__", "0.34.0.dev")
    monkeypatch.setattr(inference, "_gpu_generation", lambda: 15)
    monkeypatch.setattr(inference, "_exact_attention_kernels", lambda: None)
    for flag in ("serving", "lane"):
        monkeypatch.setattr(inference._VERIFY_STATE, flag, True, raising = False)
    monkeypatch.setattr(inference.attention, "_stock_runs_nax", lambda: False)
    monkeypatch.setattr(inference, "_gpu_class", lambda: "p")
    calls = []
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", lambda q, *a, **kw: calls.append(q.shape[2]) or q)
    for batch, heads, gqa, length, expected in (
        (1, 2, 8, 511, [2]), (1, 2, 8, 512, [1, 1]), (2, 2, 8, 256, [1, 1]),
        (1, 2, 8, 512, [4, 3, 1]), (1, 1, 8, 1024, [4]), (1, 3, 8, 341, [2]), (1, 3, 8, 342, [1, 1]),
        (1, 2, 2, 520, [7, 1]), (1, 2, 4, 520, [3, 1]), (1, 2, 16, 520, [1, 1]),
    ):
        calls.clear()
        q = mx.zeros((batch, heads * gqa, sum(expected), 128), mx.bfloat16)
        k = mx.zeros((batch, heads, length, 128), mx.bfloat16)
        inference._native_causal_attention(q, k, k, 1.0, None, "causal", None)
        assert calls == expected


@pytest.mark.parametrize("heads", [(24, 4), (16, 2), (8, 2)])
def test_a_block_read_in_one_pass_over_the_kv_prefix_matches_one_row_sdpa_calls_bit_for_bit(heads, monkeypatch):
    from unsloth_zoo.mlx import inference
    gqa = heads[0] // heads[1]
    monkeypatch.setattr(inference, "_EXACT_ATTENTION_THREADS", {})
    first, second = inference._exact_attention_kernels()
    templates = set()
    monkeypatch.setattr(inference, "_exact_attention_kernels", lambda: (lambda **kw: templates.add(tuple(kw["template"])) or first(**kw), second))
    # Batched rows, more rows than one threadgroup, and key counts around MLX's block-count steps.
    cases = ((1, 3, 5000, mx.bfloat16), (2, 5, 9000, mx.float16), (1, 8, 40000, mx.bfloat16), (1, 13, 70000, mx.bfloat16), (1, 4, 70000, mx.bfloat16))
    for batch, width, keys, dtype in cases:
        blocks = inference._sdpa_vector_blocks(gqa, keys - width + 1)
        assert blocks == inference._sdpa_vector_blocks(gqa, keys)
        # Cache-shaped: capacity-padded buffer cut to `keys`, queries transposed from (B, L, H, D).
        k, v = (mx.random.normal((batch, heads[1], keys + 100, 256)).astype(dtype)[..., :keys, :] for _ in range(2))
        q = (2 * mx.random.normal((batch, width, heads[0], 256))).astype(dtype).transpose(0, 2, 1, 3)
        rows = mx.concatenate([mx.fast.scaled_dot_product_attention(
            q[:, :, i : i + 1], k[:, :, : keys - width + i + 1], v[:, :, : keys - width + i + 1], scale = 0.0625)
            for i in range(width)], axis = 2)
        try:
            out = inference._exact_attention_rows(q, k, v, 0.0625, blocks)
            mx.eval(out)
        except ValueError as error:
            # M1-class GPUs refuse the widest threadgroup, so fewer row pairs are launched per threadgroup.
            assert inference._fit_threadgroup(error, dtype, gqa)
            out = inference._exact_attention_rows(q, k, v, 0.0625, blocks)
        assert mx.array_equal(out.view(mx.uint16), rows.view(mx.uint16)).item()
        with monkeypatch.context() as patch:
            patch.setitem(inference._EXACT_ATTENTION_THREADS, (dtype, gqa), 32 * gqa)
            narrow = inference._exact_attention_rows(q, k, v, 0.0625, blocks)
            assert mx.array_equal(narrow.view(mx.uint16), rows.view(mx.uint16)).item()
    # The row count is a kernel input, not a template parameter: one compile per layout.
    assert templates == {(("T", dtype), ("D", 256), ("G", gqa), ("BLOCKS", inference._sdpa_vector_blocks(gqa, keys - width + 1)))
                         for _, width, keys, dtype in cases}
    monkeypatch.undo()
    monkeypatch.setattr(inference, "_EXACT_ATTENTION_MIN_KEYS", 0)
    monkeypatch.setattr(inference, "_VERIFY_VERDICTS", {})
    blocks = lambda n: inference._sdpa_vector_blocks(gqa, n)
    q, k = mx.zeros((1, heads[0], 4, 256), mx.bfloat16), mx.zeros((1, heads[1], 70000, 256), mx.bfloat16)
    for n in (1024, 4096, 8192, 16384, 32768, 65536):
        if blocks(n - 1) != blocks(n) or blocks(n) != blocks(n + 1):
            assert inference._exact_attention(q, k[:, :, : n + 1], k[:, :, : n + 1], 0.0625, None, None, lambda: "rows") == "rows"
    for args in ((q, k, k, 0.0625, None, mx.ones((1, 1, 4, k.shape[2]), mx.bool_)), (q, k, k, 0.0625, SimpleNamespace(bits = 8), None),
                 (q.astype(mx.float32), k.astype(mx.float32), k.astype(mx.float32), 0.0625, None, None)):
        assert inference._exact_attention(*args, lambda: "rows") == "rows"
    assert isinstance(inference._exact_attention(q, k, k, 0.0625, None, None, lambda: q), mx.array) and inference._VERIFY_VERDICTS


def test_exact_attention_refits_threadgroup_and_remembers_refusals(monkeypatch):
    from unsloth_zoo.mlx import inference as I
    q, k = mx.zeros((1, 24, 4, 256), mx.bfloat16), mx.zeros((1, 4, 4, 256), mx.bfloat16)
    monkeypatch.setattr(I, "_EXACT_ATTENTION_THREADS", limits := {})
    launch = Mock(side_effect = [ValueError("maximum allowed threads per threadgroup (640)"), q])
    monkeypatch.setattr(I, "_exact_attention_rows", launch)
    assert I._launched_rows(q, k, k, 1, 32) is q and launch.call_count == 2 and limits == {(q.dtype, 6): 640}
    k_long = mx.zeros((1, 4, 9000, 256), mx.bfloat16)
    monkeypatch.setattr(I, "_verify_nax_gpu", lambda: True)
    monkeypatch.setattr(I, "_VERIFY_VERDICTS", {})
    monkeypatch.setattr(I, "_native_causal_attention", lambda *args: None)
    launch = Mock(side_effect = [RuntimeError("allocation refused"), ValueError("maximum allowed threads per threadgroup (96)")])
    monkeypatch.setattr(I, "_exact_attention_rows", launch)
    for width in (2, 3, 4, 4, 4):
        assert I._exact_attention(q[:, :, :width], k_long, k_long, 1, None, None, lambda: "native") == "native"
    assert [args.args[0].shape[2] for args in launch.call_args_list] == [4, 4]


def test_long_verify_blocks_read_attention_in_one_pass_and_match_the_native_verifier(qwen_4bit, monkeypatch):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import inference
    model, ids, _ = qwen_4bit
    lm, block = model.language_model, mx.array([ids[0][24:36]])
    cache, prompt = make_prompt_cache(lm), (ids[0] * 64)[:4200]
    lm(mx.array([prompt]), cache = cache, skip_logits = True)
    mx.eval([entry.state for entry in cache])
    native, unscoped = {keep: _verified(lm, cache, block, keep) for keep in (0, 2, 6)}, __import__("copy").copy(lm)
    attention = lambda: [key for key in served if key[0] == "causal attention"]
    served = _serving(monkeypatch)
    with inference.exact_speculative_verify(model):
        assert _same(native[0], _verified(unscoped, cache, block, 0)) and not attention()
        assert all(_same(expected, _verified(lm, cache, block, keep)) for keep, expected in native.items())
    layers = sum(not layer.is_linear for layer in lm.model.layers)
    assert len(attention()) == layers * len(native) and all(inference._VERIFY_VERDICTS[key] for key in attention())


def test_mtp_rounds_match_solo_decoding(qwen_mtp, monkeypatch):
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx.inference import exact_speculative_verify
    from unsloth_zoo.mlx.speculative import DraftController, _ShortlistHead, tree_flatten
    model, ids = qwen_mtp
    greedy = SamplingParams()
    solo = [_solo(model, prompt, 96, greedy) for prompt in ids]
    submitted = _submissions(monkeypatch)
    out, drafted, _ = _run(model, ids, 96, _script(("draft", 3), ("copy", 4)), greedy, drafter = _drafter(model))
    assert out == solo and all(accepted >= 0.6 * count for count, accepted in drafted.values())
    unscoped = len(submitted)
    with exact_speculative_verify(model):
        assert _run(model, ids, 96, _script(("draft", 3), ("copy", 4)), greedy, drafter = _drafter(model))[0] == solo
    assert len(submitted) > 2 * unscoped + len(model.language_model.model.layers)
    built = _drafter(model)
    assert isinstance(built._shortlist, _ShortlistHead) and built._shortlist.columns == model.language_model.args.hidden_size
    assert built.weight_bytes == sum(a.nbytes for _, a in tree_flatten(built.model.parameters())) + built._shortlist.nbytes
    (out,), drafted, _ = _run(model, ids[:1], 96, DraftController(max_depth = 4, max_copy = 16), greedy, drafter = built)
    assert out == solo[0] and drafted[0][1] > 0


def test_the_shortlist_head_takes_the_tables_own_best_of_its_coarse_copys_few(monkeypatch):
    from unsloth_zoo.mlx import speculative
    [monkeypatch.setattr(speculative, name, value) for name, value in (("_SHORTLIST_CHUNK", 100), ("_SHORTLIST_KEEP", 8), ("_SHORTLIST_COLUMNS", 128))]
    nn, _, hidden = speculative.nn, mx.random.seed(0), mx.random.normal((6, 1, 192))
    dense, narrow, packed = nn.Linear(192, 512, bias = False), nn.Linear(96, 512, bias = False), lambda linear: nn.QuantizedLinear.from_linear(linear, group_size = 32, bits = 8)
    lm = lambda table, tied: SimpleNamespace(args = SimpleNamespace(tie_word_embeddings = tied), lm_head = None if tied else table, model = SimpleNamespace(embed_tokens = table if tied else None))
    for tied, (group, table) in enumerate(((64, dense), (32, packed(dense)))):
        (head := speculative._ShortlistHead.of(lm(table, bool(tied)))).prepare()
        table.update({name: table[name][::-1] for name in ("weight", "scales", "biases") if name in table})
        head.prepare()
        rows = mx.dequantize(table.weight, table.scales, table.biases, group, 8) if tied else table.weight
        scan = mx.quantize(rows[:, :128], 64, 2)
        assert all(mx.array_equal(a, b) for a, b in zip(head._scan, scan)) and head.nbytes == sum(a.nbytes for a in scan)
        coarse, logits = mx.quantized_matmul(hidden[..., :128], *scan, True, 64, 2), hidden @ rows.T
        few = mx.argsort(-coarse, axis = -1)[..., :8]
        best = mx.take_along_axis(few, mx.argmax(mx.take_along_axis(logits, few, axis = -1), axis = -1, keepdims = True), axis = -1)
        assert head(hidden).tolist() == best.squeeze(-1).tolist() != mx.argmax(coarse, axis = -1).tolist()
    assert speculative._ShortlistHead.of(lm(packed(dense), False)).nbytes == speculative._ShortlistHead.of(lm(dense, False)).nbytes
    mixed = packed(dense)
    mixed.scales = mixed.scales.astype(mx.bfloat16)
    (head := speculative._ShortlistHead.of(lm(mixed, False))).prepare()
    assert head.nbytes == sum(a.nbytes for a in head._scan)
    assert all(speculative._ShortlistHead.of(lm(uncovered, False)) is None for uncovered in (nn.QuantizedLinear(64, 512, bias = False, bits = 4), nn.Linear(192, 512), narrow, packed(narrow), nn.Linear(192, 8, bias = False), nn.QuantizedLinear(192, 512, bias = False, bits = 2)))
    for ids, vals in (([99, 7, 42], [3.0, 3.0, 2.0]), ([50, 10, 30], [float("-inf")] * 3), ([50, 10, 30], [1.0, float("nan"), 5.0])):
        tied_head = speculative._ShortlistHead(dense, 128, 0)
        tied_head._candidates = lambda h, b = mx.array([ids], mx.uint32), e = mx.array([vals], mx.bfloat16): (b, e)
        assert mx.array_equal(tied_head.vocabulary_argmax(hidden[:1]), mx.argmax(tied_head.logits(hidden[:1]), axis = -1)).item()
    assert speculative._ShortlistHead.__call__(SimpleNamespace(_candidates = lambda h: (mx.array([[99, 7, 42]]), mx.array([[3.0, 3.0, 2.0]]))), hidden[:1]).item() == 99


@pytest.mark.parametrize("max_lag", [128, 4])
def test_mtp_catches_up_after_plain_windows_and_copies(qwen_mtp, max_lag, monkeypatch):
    from mlx_vlm.speculative.common import generation_stream
    from unsloth_zoo.mlx.generate import SamplingParams
    model, ids = qwen_mtp
    controller = _script(("plain", 8), ("draft", 3), ("copy", 4), ("draft", 3))
    accepted, apart, synced = [], [], []
    monkeypatch.setattr(mx, "synchronize", lambda stream = None, sync = mx.synchronize: synced.append(stream) or sync(stream))
    record = controller.record_round
    def record_drafts(plan, rows, counts, **kwargs):
        accepted.extend((count, row.length) for row, count in zip(plan.rows, counts) if row.source == "draft")
        if any(row.source == "draft" for row in plan.rows):
            apart.append(kwargs["catch_up_seconds"] > 0 and synced == [generation_stream])
        synced.clear()
        record(plan, rows, counts, **kwargs)
    controller.record_round, controller.interrupts_plain = record_drafts, lambda rows: False
    drafter = _drafter(model, max_lag = max_lag)
    (out,), _, _ = _run(model, ids[:1], 128, controller, SamplingParams(), drafter = drafter)
    assert out == _solo(model, ids[0], 128, SamplingParams())
    assert any(drafter.dropped.values()) == (max_lag < 8)
    assert apart[:4] == [True, False, max_lag >= 8, False]
    # Dropping context past max_lag lowers acceptance; a misaligned catch-up would accept next to nothing.
    assert sum(count for count, _ in accepted) >= (0.6 if max_lag >= 8 else 0.5) * sum(length for _, length in accepted)


def test_an_mtp_heads_cache_holds_only_target_hidden_pairs_however_its_drafts_fared(qwen_mtp):
    from unsloth_zoo.mlx.generate import SamplingParams
    model, ids = qwen_mtp
    drafter, chunks, compared = _drafter(model, max_lag = 4096), [[]], []
    start, push, catch_up, draft = drafter.start, drafter.push, drafter.catch_up, drafter.draft
    def traced_start(prompt, hidden, pending):
        result = start(prompt, hidden, pending)
        if getattr(result[0], "prefix", None) is not None:
            count = min(hidden.shape[1], len(prompt))
            chunks[0].insert(0, ([*prompt[len(prompt) - count + 1:], pending], hidden[0, -count:]))
        return result
    drafter.start = traced_start
    drafter.push = lambda row, tokens, hidden: chunks[-1].append((list(tokens), hidden)) or push(row, tokens, hidden)
    drafter.catch_up = lambda cache, rows: (catch_up(cache, rows), chunks.append([]))[0]
    def against_replay(cache, rows, depth, target):
        fresh, position = drafter.new_cache(), 0
        for chunk in filter(None, chunks):
            tokens, hidden = sum((t for t, _ in chunk), []), mx.concatenate([h for _, h in chunk])
            last = drafter._forward(fresh, mx.array([tokens]), hidden[None], mx.arange(position, position + len(tokens))[None])[:, -1:]
            position += len(tokens)
        compared.append(mx.array_equal(rows[0].last, last).item() and all(mx.array_equal(a, b).item() for x, y in zip(cache, fresh) for a, b in zip(x.state, y.state)))
        return draft(cache, rows, depth, target)
    drafter.draft = against_replay
    _, drafted, _ = _run(model, ids[:1], 96, _script(("draft", 3), ("draft", 3), ("plain", 6), ("copy", 4), ("draft", 2)), SamplingParams(), drafter = drafter)
    assert len(compared) > 6 and all(compared) and drafted[0][1] > 0


def test_native_mtp_head_is_built_in_memory_from_mtp_tensors_only(qwen_mtp, monkeypatch):
    from mlx_vlm.speculative.drafters.mtp_split import MTPSplitter
    model, _ = qwen_mtp
    loaded, load_shard = [], MTPSplitter.load_shard
    monkeypatch.setattr(MTPSplitter, "load_shard", lambda self, file, keys: loaded.extend(keys) or load_shard(self, file, keys))
    monkeypatch.setattr(mx, "save_safetensors", lambda *args, **kwargs: pytest.fail("the build wrote a checkpoint"))
    assert _drafter(model) is not None
    assert loaded and all(key.startswith("mtp.") for key in loaded)


def test_a_head_kept_under_the_language_model_of_an_mlx_conversion_is_built_with_its_per_module_quantization(qwen_mtp, tmp_path):
    from mlx.utils import tree_flatten
    from mlx_vlm.speculative.drafters.mtp_split import get_model_path
    from mlx_vlm.speculative.drafters.qwen3_5_mtp.split import Qwen3_5MTPSplitter
    from unsloth_zoo.mlx.speculative import MTPDrafter, has_native_mtp_head, native_mtp_drafter
    source = get_model_path(MTP_MODEL)
    _, head = Qwen3_5MTPSplitter().prepare(source)
    quantization, tensors = {"group_size": 64, "bits": 4, "mode": "affine"}, {"language_model.model.norm.weight": mx.ones(8)}
    for key, value in head.items():
        module, bits = key.removesuffix(".weight"), 8 if ".self_attn." in key else 4
        if value.ndim == 2 and key != "fc.weight":
            tensors.update(zip([f"language_model.mtp.{module}.{part}" for part in ("weight", "scales", "biases")], mx.quantize(value, 64, bits)))
            if bits == 8:
                quantization[f"language_model.mtp.{module}"] = {"group_size": 64, "bits": 8, "mode": "affine"}
        else:
            tensors[f"language_model.mtp.{key}"] = value
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors, metadata = {"format": "mlx"})
    (tmp_path / "config.json").write_text(json.dumps({**json.loads((source / "config.json").read_text()), "quantization": quantization}))
    assert has_native_mtp_head(tmp_path) and not has_native_mtp_head(get_model_path(MODEL))
    drafter = native_mtp_drafter(tmp_path, qwen_mtp[0])
    built = dict(tree_flatten(drafter.model.parameters()))
    assert type(drafter) is MTPDrafter and drafter.model.layers[0].self_attn.q_proj.bits == 8 and drafter.model.layers[0].mlp.up_proj.bits == 4
    assert built.keys() == {key.removeprefix("language_model.mtp.") for key in tensors if ".mtp." in key}
    assert all(mx.array_equal(built[key.removeprefix("language_model.mtp.")], value) for key, value in tensors.items() if ".mtp." in key)


def test_a_head_whose_overrides_name_its_checkpoint_paths_is_built_at_its_stored_widths(qwen4, tmp_path):
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_vlm.speculative.drafters import qwen4_exp_mtp
    from unsloth_zoo.mlx.speculative import DraftController, SpeculativeEngine, companion_drafter, native_mtp_drafter
    default = {"group_size": 64, "bits": 4, "mode": "affine"}
    wide = {"fc_hidden": {**default, "bits": 8}, "layers.0.self_attn.q_proj": {**default, "bits": 8},
            "layers.0.mlp.shared_expert.down_proj": {**default, "bits": 8, "group_size": 128}}
    head = qwen4_exp_mtp.Model(qwen4_exp_mtp.ModelConfig.from_dict({"text_config": QWEN4_TEXT}))
    nn.quantize(head, class_predicate = lambda name, layer: hasattr(layer, "to_quantized") and not name.endswith("mlp.gate") and wide.get(name, default))
    tensors = {f"mtp.{key}": value for key, value in tree_flatten(head.parameters())}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors, metadata = {"format": "mlx"})
    quantization = {**default, **{f"mtp.{name}": spec for name, spec in wide.items()}}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "text_config": QWEN4_TEXT, "quantization": quantization}))
    drafter = native_mtp_drafter(tmp_path, qwen4[0])
    model, built = drafter.model, dict(tree_flatten(drafter.model.parameters()))
    layer = model.layers[0]
    modules = (model.fc_embedding, model.fc_hidden, layer.self_attn.q_proj, layer.self_attn.k_proj, layer.mlp.shared_expert.down_proj, layer.mlp.switch_mlp.up_proj)
    assert [(module.bits, module.group_size) for module in modules] == [(4, 64), (8, 64), (8, 64), (4, 64), (8, 128), (4, 64)]
    assert built.keys() == {key.removeprefix("mtp.") for key in tensors}
    assert all(mx.array_equal(built[key.removeprefix("mtp.")], value) for key, value in tensors.items())
    companion = companion_drafter(tmp_path, qwen4[0])
    for head, builtin in ((drafter, True), (companion, False)):
        controller = DraftController(max_depth = 2)
        SpeculativeEngine(qwen4[0], controller, head)
        assert controller.reply_local_doubt is builtin
        assert (controller._mtp_costs is not None) is builtin



@pytest.mark.parametrize("bits", [None, "0"])
def test_a_bf16_qwen4_head_on_a_quantized_target_is_quantized(qwen4, tmp_path, monkeypatch, bits):
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_vlm.speculative.drafters import qwen4_exp_mtp
    from unsloth_zoo.mlx.speculative import native_mtp_drafter
    monkeypatch.delenv("UNSLOTH_MLX_DRAFTER_BITS", raising = False) if bits is None else monkeypatch.setenv("UNSLOTH_MLX_DRAFTER_BITS", bits)
    head = qwen4_exp_mtp.Model(qwen4_exp_mtp.ModelConfig.from_dict({"text_config": QWEN4_TEXT}))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {f"mtp.{k}": v for k, v in tree_flatten(head.parameters())}, metadata = {"format": "mlx"})
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "text_config": QWEN4_TEXT}))
    model = native_mtp_drafter(tmp_path, qwen4[0]).model
    layer = model.layers[0]
    assert isinstance(model.fc_hidden, nn.QuantizedLinear) is (bits is None) and type(layer.mlp.gate) is nn.Linear
    assert bits is not None or (model.fc_hidden.bits, model.fc_hidden.group_size) == (4, 64)


def test_a_head_without_mlx_vlm_mtp_base_keeps_its_class(monkeypatch):
    import sys
    from unsloth_zoo.mlx import speculative
    head = SimpleNamespace()
    monkeypatch.delitem(sys.modules, "mlx_vlm.speculative.drafters.mtp_base", raising = False)
    speculative._enable_direct_shortlist(head)
    assert type(head) is SimpleNamespace

def _qwen4_moe_config(model):
    args = model.language_model.args
    pinned = {k: getattr(args, k) for k in ("indexer_head_dim", "split_ngram_parts", "output_gate_type", "rope_parameters")}
    vision = dict(model_type = "qwen4_moe_vision", depth = 1, hidden_size = 64, num_heads = 2, intermediate_size = 128, out_hidden_size = 512,
                  patch_size = model.config.vision_config.patch_size)
    return {"model_type": "qwen4_moe", "text_config": {**QWEN4_TEXT, **pinned, "model_type": "qwen4_moe_text"}, "vision_config": vision}


def test_a_qwen4_moe_checkpoint_loads_and_drafts_as_qwen4_exp(qwen4, tmp_path, monkeypatch):
    import inspect
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_vlm import utils as vlm_utils
    from mlx_vlm.models import qwen4_exp
    from mlx_vlm.speculative.drafters import mtp_split, qwen4_exp_mtp
    from transformers import AutoProcessor
    from unsloth_zoo.mlx import loader
    from unsloth_zoo.mlx.speculative import _Qwen4HeadDrafter, companion_drafter, has_native_mtp_head, native_mtp_drafter
    if "qwen4_moe" in vlm_utils.MODEL_REMAPPING and "qwen4_moe" not in loader._MLX_VLM_FAMILY_ALIASES_CHECKED:
        pytest.skip("mlx-vlm maps qwen4_moe itself")
    native = importlib.util.find_spec("mlx_vlm.models.qwen4_moe") is not None
    drafter_cls = importlib.import_module("mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp").Qwen4ExpMTPDraftModel
    for package in ("qwen4_moe", "qwen4_moe_text"):   # registers its processor on first import, so before the snapshot
        with contextlib.suppress(ImportError):
            importlib.import_module(f"mlx_vlm.models.{package}")
    for owner, name in ((qwen4_exp.VisionModel, "__init__"), (AutoProcessor, "from_pretrained"), (drafter_cls, "validate_target_compatibility")):
        monkeypatch.setattr(owner, name, inspect.getattr_static(owner, name))
    monkeypatch.setattr(mtp_split, "MTP_SPLITTERS", {k: v for k, v in mtp_split.MTP_SPLITTERS.items() if not k.startswith("qwen4_moe")})
    monkeypatch.setattr(loader, "_MLX_VLM_FAMILY_ALIASES_CHECKED", set())
    monkeypatch.setattr(vlm_utils, "MODEL_REMAPPING", {k: v for k, v in vlm_utils.MODEL_REMAPPING.items() if k != "qwen4_moe"})
    alias = loader._alias_mlx_vlm_family
    monkeypatch.setattr(loader, "_alias_mlx_vlm_family", lambda *args: False)
    loader._ensure_mlx_vlm_family_alias("qwen4_moe")
    assert "qwen4_moe" not in loader._MLX_VLM_FAMILY_ALIASES_CHECKED
    monkeypatch.setattr(loader, "_alias_mlx_vlm_family", alias)
    model, ids = qwen4
    default = {"group_size": 32, "bits": 4, "mode": "affine"}
    head = qwen4_exp_mtp.Model(qwen4_exp_mtp.ModelConfig.from_dict({"text_config": QWEN4_TEXT}))
    nn.quantize(head, group_size = 32, bits = 4, class_predicate = lambda name, layer: hasattr(layer, "to_quantized") and not name.endswith("mlp.gate"))
    target = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {**target, **{f"mtp.{k}": v for k, v in tree_flatten(head.parameters())}},
                        metadata = {"format": "mlx"})
    modules = dict(model.named_modules())
    wide = {path: {"group_size": modules[path].group_size, "bits": modules[path].bits, "mode": "affine"}
            for path in (key.removesuffix(".scales") for key in target if key.endswith(".scales")) if modules[path].bits != 4}
    (tmp_path / "config.json").write_text(json.dumps({**_qwen4_moe_config(model), "quantization": {**default, **wide}}))
    if not native:
        with pytest.raises(ValueError):
            vlm_utils.load_model(tmp_path)
    assert has_native_mtp_head(tmp_path)   # read before any load, as Unsloth Studio does; sets up the alias
    loaded = vlm_utils.load_model(tmp_path)
    assert loaded.config.model_type == "qwen4_moe" and loaded.language_model.args.model_type == "qwen4_moe_text"
    assert loaded.vision_tower.model_type == "qwen4_moe_vision"
    params = dict(tree_flatten(loaded.parameters()))
    assert params.keys() == target.keys() and all(mx.array_equal(params[k], v) and params[k].dtype == v.dtype for k, v in target.items())
    prompt = mx.array([ids[0]])
    assert mx.array_equal(loaded.language_model(prompt).logits, model.language_model(prompt).logits)
    drafter = native_mtp_drafter(tmp_path, loaded)
    assert type(drafter) is _Qwen4HeadDrafter
    built, expected = dict(tree_flatten(drafter.model.parameters())), dict(tree_flatten(head.parameters()))
    assert built.keys() == expected.keys() and all(mx.array_equal(built[k], v) for k, v in expected.items())

    monkeypatch.setattr(loader, "_MLX_VLM_FAMILY_ALIASES_CHECKED", set())
    monkeypatch.setattr(mtp_split, "MTP_SPLITTERS", {k: v for k, v in mtp_split.MTP_SPLITTERS.items() if not k.startswith("qwen4_moe")})
    monkeypatch.setattr(vlm_utils, "MODEL_REMAPPING", {k: v for k, v in vlm_utils.MODEL_REMAPPING.items() if k != "qwen4_moe"})
    patched = inspect.getattr_static(drafter_cls, "validate_target_compatibility")
    assert type(companion_drafter(tmp_path, loaded)) is _Qwen4HeadDrafter
    assert inspect.getattr_static(drafter_cls, "validate_target_compatibility") is patched
    monkeypatch.setattr(loader, "_MLX_VLM_FAMILY_ALIASES_CHECKED", set())
    monkeypatch.setattr(mtp_split, "MTP_SPLITTERS", {k: v for k, v in mtp_split.MTP_SPLITTERS.items() if not k.startswith("qwen4_moe")})
    loader._ensure_mlx_vlm_family_alias("qwen4_moe_text")
    assert "qwen4_moe_text" in mtp_split.MTP_SPLITTERS


def test_a_cold_prequantized_qwen4_moe_load_routes_by_its_alias(tmp_path, monkeypatch):
    import inspect
    from mlx_vlm import utils as vlm_utils
    from mlx_vlm.models import qwen4_exp
    from mlx_vlm.speculative.drafters import mtp_split, qwen4_exp_mtp
    from transformers import AutoProcessor
    from unsloth_zoo.mlx import loader
    if importlib.util.find_spec("mlx_vlm.models.qwen4_moe") is not None:
        pytest.skip("mlx-vlm has qwen4_moe itself")
    drafter_cls = qwen4_exp_mtp.qwen4_exp_mtp.Qwen4ExpMTPDraftModel
    for owner, name in ((qwen4_exp.VisionModel, "__init__"), (AutoProcessor, "from_pretrained"), (drafter_cls, "validate_target_compatibility")):
        monkeypatch.setattr(owner, name, inspect.getattr_static(owner, name))
    monkeypatch.setattr(mtp_split, "MTP_SPLITTERS", dict(mtp_split.MTP_SPLITTERS))
    monkeypatch.setattr(loader, "_MLX_VLM_FAMILY_ALIASES_CHECKED", set())
    monkeypatch.setattr(vlm_utils, "MODEL_REMAPPING", {k: v for k, v in vlm_utils.MODEL_REMAPPING.items() if k != "qwen4_moe"})
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": QWEN4_TEXT,
        "vision_config": {"model_type": "qwen4_moe_vision"}, "quantization_config": {"quant_method": "gptq", "bits": 4}}))
    with pytest.raises(NotImplementedError, match = "mlx-vlm"):   # the mlx-vlm path cannot restore a dequantized load
        loader.FastMLXModel.from_pretrained(str(tmp_path), text_only = True)


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_moe_text"])
def test_a_qwen4_moe_checkpoint_in_mlx_lm_layout_loads_as_the_model_it_was_converted_from(qwen4, tmp_path, monkeypatch, model_type):
    import inspect
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_vlm import utils as vlm_utils
    from mlx_vlm.models import qwen4_exp
    from mlx_vlm.speculative.drafters import mtp_split, qwen4_exp_mtp
    from unsloth_zoo.mlx import loader, utils as zoo_utils
    from unsloth_zoo.mlx.offload import offload_ple
    from unsloth_zoo.mlx.speculative import _Qwen4HeadDrafter, native_mtp_drafter
    drafter_cls = qwen4_exp_mtp.qwen4_exp_mtp.Qwen4ExpMTPDraftModel
    from transformers import AutoProcessor
    for package in ("qwen4_moe", "qwen4_moe_text"):   # registers its processor on first import, so before the snapshot
        with contextlib.suppress(ImportError):
            importlib.import_module(f"mlx_vlm.models.{package}")
    for owner, name in ((qwen4_exp.VisionModel, "__init__"), (AutoProcessor, "from_pretrained"), (drafter_cls, "validate_target_compatibility")):
        monkeypatch.setattr(owner, name, inspect.getattr_static(owner, name))
    monkeypatch.setattr(vlm_utils, "MODEL_REMAPPING", dict(vlm_utils.MODEL_REMAPPING))
    monkeypatch.setattr(mtp_split, "MTP_SPLITTERS", {k: v for k, v in mtp_split.MTP_SPLITTERS.items() if not k.startswith("qwen4_moe")})
    monkeypatch.setattr(loader, "_MLX_VLM_FAMILY_ALIASES_CHECKED", set())
    loader._ensure_mlx_vlm_family_alias(model_type)
    if model_type == "qwen4_moe_text" and importlib.util.find_spec("mlx_vlm.models.qwen4_moe_text") is None:
        pytest.skip("mlx-vlm has no qwen4_moe_text")
    cls = loader._resolve_mlx_vlm_model_class(model_type)
    sanitize = inspect.getattr_static(cls, "sanitize")
    monkeypatch.setattr(cls, "sanitize", getattr(sanitize, "__wrapped__", sanitize))
    model, ids = qwen4
    folded = ("q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight", "hc_norm.weight",
              "norm_key.weight", "norm_query.weight", "norm_conv.weight")
    lm = {k: v.astype(mx.float32) + 1 if k.endswith(folded) else v
          for k, v in tree_flatten(model.language_model.parameters())}
    spec = lambda m: {"group_size": m.group_size, "bits": m.bits, "mode": "affine"}
    quantization = {"group_size": 64, "bits": 6, "mode": "affine"}
    for path, module in model.language_model.named_modules():
        parts = ("weight", "scales", "biases")
        if hasattr(module, "bits") and ".shards." not in path and not path.endswith("block_inject_weight"):
            quantization[path] = spec(module)
        if "block_inject_weight" in module:
            for part in parts:
                down, inject = f"{path}.input_mix_weight_down.{part}", f"{path}.block_inject_weight.{part}"
                lm[down] = mx.concatenate([lm[down], lm.pop(inject)])
        if path.endswith("ple_embedding"):
            for constant in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                del lm[f"{path}.{constant}"]
            shards = range(len(module.ngram_embedding.shards))
            table = {part: mx.concatenate([lm.pop(f"{path}.ngram_embedding.shards.{i}.{part}") for i in shards]) for part in parts}
            sizes, offsets = module.ngram_heads_vocab_sizes.tolist(), module.ngram_heads_offsets.tolist()
            assert len(sizes) > 1 and table["weight"].shape[0] >= sum(sizes)   # mlx-vlm pads its joined table
            for head, (start, size) in enumerate(zip(offsets, sizes)):
                lm.update({f"{path}.ngram_embedding.{head}.{part}": table[part][start:start + size] for part in parts})
                quantization[f"{path}.ngram_embedding.{head}"] = spec(module.ngram_embedding.shards[0])
    # The HF-layout MTP head's block_inject_weight must not read as a non-mlx-lm trunk.
    head = qwen4_exp_mtp.Model(qwen4_exp_mtp.ModelConfig.from_dict({"text_config": QWEN4_TEXT}))
    nn.quantize(head, group_size = 32, bits = 4, class_predicate = lambda name, layer: hasattr(layer, "to_quantized") and not name.endswith("mlp.gate"))
    prefix = "model.mtp." if model_type == "qwen4_moe" else "language_model.mtp."
    mtp = {f"{prefix}{k}": v for k, v in tree_flatten(head.parameters())}
    assert any(".block_inject_weight." in k for k in mtp)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {**lm, **mtp}, metadata = {"format": "mlx"})
    # mlx-vlm resolves the family case-insensitively and keeps the config's spelling.
    config = {**_qwen4_moe_config(model), "model_type": "Qwen4_moe"} if model_type == "qwen4_moe" else _qwen4_moe_config(model)["text_config"]
    (tmp_path / "config.json").write_text(json.dumps({**config, "quantization": quantization}))
    # mlx-vlm 0.8.5 unfolds these norms in qwen4_exp's sanitize; the export's measurement must not see it.
    shapes = {k: v.shape for k, v in tree_flatten(model.parameters())}
    assert zoo_utils._mlx_measure_norm_offsets(lambda probe: zoo_utils._mlx_sanitize_probe(model, probe), lm) == {}
    assert {k: v.shape for k, v in tree_flatten(model.parameters())} == shapes
    tower = {**lm, "model.vision_tower.patch_embed.proj.weight": mx.zeros(1)}
    assert "vision_tower.patch_embed.proj.weight" in loader._from_qwen4_mlx_lm_layout(model, tower)
    text_only = SimpleNamespace(language_model = model.language_model)
    assert not any("vision_tower" in k for k in loader._from_qwen4_mlx_lm_layout(text_only, tower))
    if not hasattr(importlib.import_module("mlx_vlm.models.qwen4_exp.qwen4_exp"), "_is_mlx_lm_layout"):
        with pytest.raises(Exception):
            vlm_utils.load_model(tmp_path)
    loader._ensure_qwen4_mlx_lm_layout(model_type)
    loaded = vlm_utils.load_model(tmp_path)
    loader._ensure_qwen4_mlx_lm_layout(model_type)
    assert cls.sanitize.__wrapped__ is getattr(sanitize, "__wrapped__", sanitize)
    assert zoo_utils._mlx_measure_norm_offsets(lambda probe: zoo_utils._mlx_sanitize_probe(loaded, probe), {**lm, **mtp}) == {}
    prompt, expected = mx.array([ids[0]]), model.language_model(mx.array([ids[0]])).logits
    assert mx.allclose(loaded.language_model(prompt).logits, expected, atol = 2e-2, rtol = 2e-2)
    norms = {k: v for k, v in tree_flatten(model.language_model.parameters()) if k.endswith(folded)}
    params = dict(tree_flatten(loaded.language_model.parameters()))
    assert len({k.rsplit(".", 2)[-2] for k in norms}) == len(folded) and all(mx.allclose(v, params[k], atol = 1e-2) for k, v in norms.items())
    report = offload_ple(loaded, str(tmp_path), 1.0)
    assert report["tables"] > 0 and report["skipped"] == []
    assert mx.allclose(loaded.language_model(prompt).logits, expected, atol = 2e-2, rtol = 2e-2)
    assert type(native_mtp_drafter(tmp_path, loaded)) is _Qwen4HeadDrafter


GLM5_TEXT = dict(model_type = "glm5_next_text", hidden_size = 256, num_hidden_layers = 4, num_nextn_predict_layers = 1, vocab_size = 512,
                 num_attention_heads = 2, num_key_value_heads = 2, q_lora_rank = 128, kv_lora_rank = 64, qk_head_dim = 64, qk_nope_head_dim = 64,
                 qk_rope_head_dim = 0, v_head_dim = 64, head_dim = 0, intermediate_size = 256, moe_intermediate_size = 64, n_routed_experts = 4,
                 n_shared_experts = 1, num_experts_per_tok = 2, first_k_dense_replace = 1, index_head_dim = 32, index_n_heads = 2, index_topk = 16,
                 index_kpool = 4, n_group = 1, topk_group = 1, routed_scaling_factor = 2.5, rms_norm_eps = 1e-5, hc_mult = 4, hc_eps = 1e-6,
                 hc_sinkhorn_iters = 4, swiglu_limit = 10.0, max_position_embeddings = 4096, layer_types = ["linear_attention"] * 3 + ["deepseek_sparse_attention"],
                 indexer_types = ["full"] * 4, mlp_layer_types = ["dense"] + ["sparse"] * 3,
                 linear_attn_config = {"num_heads": 2, "gate_lower_bound": -5.0, "head_dim": 64, "short_conv_kernel_size": 4, "kda_layers": [0, 1, 2], "full_attn_layers": [3]})


def test_a_nextn_head_omlx_stores_as_mtp_blocks_is_built_as_from_its_source_layout(monkeypatch, tmp_path):
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_vlm.speculative.drafters import glm5_next_mtp
    from unsloth_zoo.mlx import speculative
    head = glm5_next_mtp.Model(glm5_next_mtp.ModelConfig.from_dict({"model_type": "glm5_next_mtp", "text_config": GLM5_TEXT, "block_size": 2}))
    # Distinct values per tensor, so swapping two same-shaped tensors (enorm, hnorm) shows.
    head.update(tree_unflatten([(key, mx.random.normal(value.shape, key = mx.random.key(i)) * 0.05) for i, (key, value) in enumerate(tree_flatten(head.parameters()))]))
    default, wide = {"group_size": 64, "bits": 4, "mode": "affine"}, {"group_size": 64, "bits": 8, "mode": "affine"}
    nn.quantize(head, class_predicate = lambda name, layer: hasattr(layer, "to_quantized") and not name.endswith("mlp.gate")
                and layer.weight.shape[-1] % 64 == 0 and (wide if ".self_attn." in name or "shared_experts" in name else default))
    expected = dict(tree_flatten(head.parameters()))
    # omlx layout: nextn decoder layer as the target's sanitize leaves it, fusion tensors beside it.
    stored, split = {}, {"mlp.shared_experts.gate_up_proj": (("gate_proj", "up_proj"), 2), "self_attn.qkv_a_proj": (("q_a_proj", "kv_a_proj_with_mqa"), [GLM5_TEXT["q_lora_rank"]])}
    for key, value in expected.items():
        module, leaf = key.rsplit(".", 1)
        name = f"mtp.0.block.{module.removeprefix('mtp_block.')}" if module.startswith("mtp_block.") else "mtp.0.norm" if module == "shared_head_norm" else f"mtp.0.{module}"
        fused = next((part for part in split if module.endswith(part)), None)
        if fused is None:
            stored[f"language_model.{name}.{leaf}"] = value
            continue
        (first, second), at = split[fused]
        base = name.removesuffix(fused.split(".")[-1])
        stored.update(zip((f"language_model.{base}{first}.{leaf}", f"language_model.{base}{second}.{leaf}"), mx.split(value, at, axis = 0)))
    stored["language_model.model.norm.weight"] = mx.ones(8)  # a trunk tensor the head must not take
    mx.save_safetensors(str(tmp_path / "model.safetensors"), stored, metadata = {"format": "mlx"})
    overrides = {key.rsplit(".", 1)[0]: wide for key in stored if key.endswith(".scales") and (".self_attn." in key or "shared_experts" in key)}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "glm5_next", "text_config": GLM5_TEXT, "quantization": {**default, **overrides}}))
    monkeypatch.setattr(speculative, "_built", lambda wrapper, model, target, **kwargs: model)
    assert speculative.has_native_mtp_head(tmp_path)
    built = dict(tree_flatten(speculative.native_mtp_drafter(tmp_path, None).parameters()))
    assert built.keys() == expected.keys() and all(mx.array_equal(built[key], value) for key, value in expected.items())


def test_a_separate_mtp_head_checkpoint_is_wrapped_as_the_built_in_head(qwen_mtp, tmp_path):
    from mlx_vlm.speculative.drafters.mtp_split import detect_mtp_splitter, get_model_path
    from unsloth_zoo.mlx.speculative import MTPDrafter, companion_drafter
    assert detect_mtp_splitter(source := get_model_path(MTP_MODEL)).split(str(source), str(tmp_path)) and type(companion_drafter(tmp_path, qwen_mtp[0])) is MTPDrafter and qwen_mtp[0]._unsloth_speculates



def test_an_assistant_merged_into_its_target_checkpoint_is_built_as_its_own_checkpoint_would_be(gemma, tmp_path):
    from mlx.utils import tree_flatten
    from mlx_vlm.utils import get_model_path
    from unsloth_zoo.mlx.speculative import AssistantDrafter, has_native_mtp_head, native_mtp_drafter
    model, _, companion = gemma
    assistant, target = get_model_path(GEMMA_ASSISTANT), json.loads((get_model_path(GEMMA) / "config.json").read_text())
    # As omlx merges it: assistant config inside the target's, weights under language_model.mtp.
    target["text_config"]["mtp_assistant_config"] = json.loads((assistant / "config.json").read_text())
    tensors = {f"language_model.mtp.{key}": value for key, value in mx.load(str(assistant / "model.safetensors")).items()}
    # A target tensor the build must leave out.
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {**tensors, "language_model.model.norm.weight": mx.ones(8)}, metadata = {"format": "mlx"})
    (tmp_path / "config.json").write_text(json.dumps(target))
    assert has_native_mtp_head(tmp_path) and not has_native_mtp_head(get_model_path(GEMMA))
    drafter = native_mtp_drafter(tmp_path, model)
    built, expected = dict(tree_flatten(drafter.model.parameters())), dict(tree_flatten(companion.model.parameters()))
    assert type(drafter) is AssistantDrafter and built.keys() == expected.keys()
    # The stored int64 token ordering becomes int32 only after the assistant's own sanitize.
    assert all(built[key].dtype == value.dtype and mx.array_equal(built[key], value) for key, value in expected.items())
    # Only a Gemma 4 assistant drafts against its target's KV, so other kinds are not a head.
    for model_type in ("muse_glimmer_assistant", "gemma4_dflash"):
        target["text_config"]["mtp_assistant_config"]["model_type"] = model_type
        (tmp_path / "config.json").write_text(json.dumps(target))
        assert not has_native_mtp_head(tmp_path)


def test_assistant_drafts_from_the_target_kv_alone_and_in_batches(gemma, monkeypatch):
    from unsloth_zoo.mlx.generate import SamplingParams
    model, ids, drafter = gemma
    lm, cache = model.language_model, model.language_model.make_cache()
    out = lm(mx.array([ids[0]]), cache = cache, return_hidden = True, return_shared_kv = True)
    bound, bind, n = [], drafter.model.set_shared_kv, len(ids[0])
    monkeypatch.setattr(drafter.model, "set_shared_kv", lambda shared, offset, **kwargs: bound.append((shared, kwargs)) or bind(shared, offset, **kwargs))
    drafter.draft([], [drafter.start(ids[0], out.hidden_states[-1], 0)[0]], 3, cache)
    assert [where["position"].tolist() + where["kv_valid_len"].tolist() for _, where in bound] == [[n - 1, n]]
    assert all(mx.array_equal(bound[0][0][kind][0], keys) for kind, (keys, _) in out.shared_kv_states.items())
    packed = pytest.importorskip("mlx_vlm.speculative.drafters").load_drafter(GEMMA_ASSISTANT)[0]
    packed.model.embed_tokens = packed.model.embed_tokens.to_quantized(32, 4, mode = "mxfp4")
    assert type(drafter)(pytest.importorskip("unsloth_zoo.mlx.speculative")._dense_table(packed), model).draft([], [drafter.start(ids[0], out.hidden_states[-1], 0)[0]], 3, cache).shape == (1, 3)

    compared, draft = [], drafter.draft
    def against_each_row(cache, rows, depth, target):
        drafts = draft(cache, rows, depth, target)
        alone = [draft(cache, [row], depth, [entry.extract(i) for entry in target]) for i, row in enumerate(rows) if len(rows) > 1 and row]
        compared.extend(row.tolist()[0] == batch for row, batch in zip(alone, drafts.tolist()))
        return drafts
    monkeypatch.setattr(drafter, "draft", against_each_row)
    _run(model, ids, 64, _script(("plain", 4), ("draft", 3)), SamplingParams(), drafter = drafter)
    assert len(compared) > 20 and sum(compared) >= 0.9 * len(compared)
    _, drafted, _ = _run(model, ids[:1], 64, _script(("draft", 3)), SamplingParams(), drafter = drafter)
    assert drafted[0][1] >= 0.4 * drafted[0][0]




@pytest.mark.parametrize("native", [False, True])
def test_generate_step_decodes_our_drafter_through_the_engine(request, monkeypatch, native):
    import importlib
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx.speculative import SpeculativeDraft, install_speculative_seam
    ar, (model, ids) = importlib.import_module("mlx_vlm.generate.ar"), request.getfixturevalue("qwen_mtp" if native else "qwen")
    monkeypatch.setattr(ar, "run_speculative_rounds", lambda *args, **kwargs: iter([("upstream", None)]))
    monkeypatch.setattr(ar, "SpeculativePrefill", ar.SpeculativePrefill)
    install_speculative_seam()
    install_speculative_seam()
    with monkeypatch.context() as patch:
        patch.setattr("unsloth_zoo.mlx.speculative.speculative_unavailable_reason", lambda: "too old") or pytest.raises(RuntimeError, install_speculative_seam)
    assert list(ar.run_speculative_rounds(model, object(), max_tokens = 1)) == [("upstream", None)]
    draft, rounds, started = SpeculativeDraft(_script(("draft", 3)) if native else _script(("copy", 4), ("plain", 3)), _drafter(model, max_lag = 32) if native else None), [], []
    monkeypatch.setattr(draft.controller, "record_round", lambda plan, *args, **kwargs: rounds.append(plan))
    kept, append = [], ar.SpeculativePrefill.append
    monkeypatch.setattr(ar.SpeculativePrefill, "append", lambda self, output: append(self, output) or kept.append(sum(int(chunk.shape[1]) for chunk in self.chunks)))
    if native:
        draft.drafter.prompt_tail, start = 48, draft.drafter.start
        monkeypatch.setattr(draft.drafter, "start", lambda prompt, hidden, pending: started.append(hidden) or start(prompt, hidden, pending))
    generate = lambda **kwargs: [int(token) for token, _ in ar.generate_step(mx.array([ids[0]]), model, None, None, max_tokens = 96, temperature = 0.0, **kwargs)]
    for prefill_step_size in (16, None):  # unchunked, the final forward returns every prompt position's hidden
        # Chunked prefill can flip a bf16 near-tie on Metal (M1), so the reference is chunked alike.
        plain = generate(prefill_step_size = prefill_step_size)
        penalized = generate(prefill_step_size = prefill_step_size, logits_processors = [_presence()])
        draft.prepare(ids[0], SamplingParams())
        assert generate(draft_model = draft, draft_kind = draft.draft_kind, prefill_step_size = prefill_step_size) == plain
        draft.prepare(ids[0], SamplingParams(), [penalty := _presence()])
        assert generate(draft_model = draft, draft_kind = draft.draft_kind, prefill_step_size = prefill_step_size, logits_processors = [penalty]) == penalized != plain
        favoured = generate(prefill_step_size = prefill_step_size, logits_processors = [_parity()])
        draft.prepare(ids[0], SamplingParams(), [favour := _parity()])
        assert generate(draft_model = draft, draft_kind = draft.draft_kind, prefill_step_size = prefill_step_size, logits_processors = [favour]) == favoured != plain
        assert favour.committed[-1] == favoured
    assert rounds and [hidden.shape[1] for hidden in started] == ([48] * 6 if native else []) and draft.draft_n >= draft.draft_n_accepted > 0
    assert not native or (len(ids[0]) > max(kept) == 48 and not any(draft.drafter.dropped.values()))
    # Chunking moves hiddens ~0.07 on average; a one-position shift moves them ~3.3.
    assert not native or (started[0] - started[3]).abs().mean().item() < 0.5
    with pytest.raises(RuntimeError, match = "prepare"):
        generate(draft_model = draft, draft_kind = draft.draft_kind)


def test_a_copies_only_draft_prefills_in_chunks_on_a_target_naming_no_chunking_policy(qwen, monkeypatch):
    import importlib
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx.speculative import SpeculativeDraft, install_speculative_seam
    ar, (model, ids), lm = importlib.import_module("mlx_vlm.generate.ar"), qwen, type(qwen[0].language_model)
    monkeypatch.delattr(lm, "chunked_prefill_policy")  # as mlx-vlm's Qwen3 text model, which then prefills a drafted prompt whole
    [monkeypatch.setattr(ar, name, getattr(ar, name)) for name in ("run_speculative_rounds", "SpeculativePrefill", "_chunked_prefill_enabled")]
    install_speculative_seam()
    widths, forward = [], lm.__call__
    rows = lambda args, kwargs: next(x.shape[1] for x in (*args, kwargs.get("inputs"), kwargs.get("inputs_embeds")) if getattr(x, "ndim", 0) >= 2)
    monkeypatch.setattr(lm, "__call__", lambda self, *args, **kwargs: widths.append(rows(args, kwargs)) or forward(self, *args, **kwargs))
    generate = lambda **kwargs: [int(token) for token, _ in ar.generate_step(
        mx.array([ids[0]]), model, None, None, max_tokens = 32, temperature = 0.0, prefill_step_size = 16, **kwargs)]
    plain = generate()
    widths.clear()
    (copies := SpeculativeDraft(_script(("copy", 4), ("plain", 3)))).prepare(ids[0], SamplingParams())
    assert generate(draft_model = copies, draft_kind = copies.draft_kind) == plain and len(ids[0]) > 16 >= max(widths)
    gate = lambda draft: ar._chunked_prefill_enabled(model, input_ids = mx.array([ids[0]]), draft_model = draft, draft_kind = "mtp")
    assert gate(copies) and not gate(SpeculativeDraft(_script(("draft", 3)), object()))


@pytest.mark.parametrize("path", ["copies", "mtp", "plain"])
def test_only_the_last_prefill_chunk_overlaps_the_first_token_step(request, monkeypatch, path):
    import functools
    import importlib
    from contextvars import ContextVar
    from mlx.utils import tree_flatten
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import generate, inference, speculative
    from unsloth_zoo.mlx.speculative import EngineRow, SpeculativeDraft, install_speculative_seam
    ar, dispatch = importlib.import_module("mlx_vlm.generate.ar"), importlib.import_module("mlx_vlm.generate.dispatch")
    model, ids = request.getfixturevalue("qwen_mtp" if path == "mtp" else "qwen")[:2]
    [monkeypatch.setattr(ar, name, getattr(ar, name)) for name in ("run_speculative_rounds", "SpeculativePrefill", "_chunked_prefill_enabled")]
    monkeypatch.setattr(dispatch, "generate_step", ar.generate_step)
    install_speculative_seam()
    calls, built = [], []

    class Recorded:
        def __getattr__(self, name):
            value = getattr(mx, name)
            if name == "array":
                return lambda *args, **kw: built.append(len(calls) if isinstance(args[0], list) else None) or value(*args, **kw)
            return (lambda *args: calls.append(name) or value(*args)) if name in ("eval", "async_eval", "clear_cache") else value

    monkeypatch.setattr(ar, "mx", Recorded())

    def run(overlapped, step = 16):
        calls.clear(), built.clear()
        cache, marks, copies, hidden = make_prompt_cache(model.language_model), [], [], None
        # A checkpoint 1 token short of the last makes a 1-token chunk; one at the last reads lazy state.
        keep = lambda n, entries: marks.append(n) or copies.extend(mx.array(a) for _, a in tree_flatten([e.state for e in entries]))
        options = dict(prefill_step_size = step, prompt_cache = cache, prompt_cache_checkpoint = keep,
                       prompt_cache_checkpoint_lengths = [len(ids[0]) - 2, len(ids[0]) - 1])
        with monkeypatch.context() as patched:
            if path == "plain":
                overlapped and generate.install_overlapped_prefill()
                tokens = [int(token) for token, _ in dispatch.generate_step(mx.array([ids[0]]), model, None, None, max_tokens = 8, temperature = 0.0, **options)]
            else:
                overlapped or patched.setattr(speculative, "_overlapped_prefill", lambda _: None)
                draft = SpeculativeDraft(_script(("draft", 3)), _drafter(model)) if path == "mtp" else SpeculativeDraft(_script(("copy", 4)))
                row, logprob = draft.admit(model, EngineRow(None, 0, ids[0]), mx.array([ids[0]]), **options)
                tokens, hidden = [row.pending, logprob], row.hidden
        return tokens + marks, [a for _, a in tree_flatten(([entry.state for entry in cache], hidden, copies)) if isinstance(a, mx.array)], list(calls)

    chunks = -(-(len(ids[0]) - 2) // 16) + 1
    with patch.object(generate, "_int8_prefill", wraps=generate._int8_prefill) as checked:
        stock, early = run(False), built.count(0)
        overlapped = run(True)
        assert built.count(0) == early + 1   # the last token, on the host before anything is submitted
        assert not checked.called
        with patch.object(inference, "_INT8_PREFILL_CHECKS", ContextVar("checks", default=True)):
            assert run(True)[0] == stock[0]
        assert checked.call_count == chunks and all(c.args[:2] == (model.language_model, False) for c in checked.call_args_list)
    # Earlier chunks still wait and release; the last is submitted, and released once the first-token step is.
    assert chunks > 2 and stock[2][:2 * chunks] == ["eval", "clear_cache"] * chunks
    assert overlapped[2][:2 * chunks + 1] == ["eval", "clear_cache"] * (chunks - 1) + ["async_eval"] * 2 + ["clear_cache"]
    assert overlapped[0] == stock[0] and stock[0][-2:] == [len(ids[0]) - 2, len(ids[0]) - 1]
    assert all(mx.array_equal(a, b).item() for a, b in zip(stock[1], overlapped[1], strict = True))
    if path == "plain":
        seam = lambda *args, **kwargs: None
        monkeypatch.setattr(dispatch, "generate_step", seam)
        generate.install_overlapped_prefill()
        assert dispatch.generate_step is seam and generate._overlapped_prefill(seam) is None
        monkeypatch.setattr(dispatch, "generate_step", ar.generate_step)
        unchunked, early = run(False, step = None), built.count(0)
        monkeypatch.setattr(dispatch, "generate_step", generate._overlapped_prefill(ar.generate_step))
        assert run(True, step = None)[::2] == unchunked[::2] and built.count(0) == early   # no chunk, no early read
        assert generate._overlapped_prefill(functools.wraps(ar.generate_step)(lambda *args, **kwargs: None)) is None
        # An image is one token and many embeddings, so its chunks can use the tokens up before the last step.
        embed, call, sizes = model.get_input_embeddings, type(model.language_model).__call__, []
        monkeypatch.setattr(model, "get_input_embeddings", lambda tokens, *args, **kw: embed(mx.repeat(tokens, 2, axis = 1), *args, **kw), raising = False)
        monkeypatch.setattr(type(model.language_model), "__call__", lambda self, *args, **kw: sizes.append((args[0] if args else kw["inputs"]).shape[1]) or call(self, *args, **kw))
        monkeypatch.setattr(dispatch, "generate_step", ar.generate_step)
        stock = run(False)[0], sizes[:], sizes.clear()
        assert (run(True)[0], sizes) == stock[:2] and 0 in sizes


@pytest.mark.parametrize("companion", [None, "z-lab/Qwen3.5-4B-DFlash"])
def test_a_lazy_drafter_weighs_its_checkpoint_and_holds_a_started_row_without_allocating(request, companion):
    from mlx_vlm.utils import load
    from unsloth_zoo.mlx import speculative
    model = request.getfixturevalue("qwen_mtp")[0] if companion is None else load("mlx-community/Qwen3.5-4B-4bit", lazy = True)[0]
    before, lazy = mx.get_active_memory(), _drafter(model, lazy = True) if companion is None else speculative.companion_drafter(companion, model, lazy = True)
    grown = speculative.probe_drafter(model, lazy, 40) and mx.get_active_memory() - before  # before any eager build below
    mx.reset_peak_memory()
    held, stored = mx.get_active_memory(), (_drafter(model) if companion is None else speculative.companion_drafter(companion, model)).weight_bytes
    # An eager build quantizes a bf16 DFlash drafter before eval, never holding it whole.
    assert companion is None or mx.get_peak_memory() - held < 2 * stored
    assert grown < lazy.weight_bytes / 100 and lazy.weight_bytes == stored > 0 and (companion or _probe_matches_a_started_row(model, _drafter(model), list(range(1, 41)), lambda started: started[1]))


def test_rounds_the_transaction_cannot_record_replay_the_accepted_prefix(qwen, monkeypatch):
    from mlx_vlm.speculative.cache_state import SpeculativeCacheTransaction
    from unsloth_zoo.mlx.generate import SamplingParams
    model, ids = qwen
    monkeypatch.setattr(SpeculativeCacheTransaction, "validate", lambda self, lengths: (_ for _ in ()).throw(RuntimeError("no record")))
    (out,), drafted, _ = _run(model, ids[:1], 128, _rounds_only(), SamplingParams())
    assert drafted[0][0] > 0 and out == _solo(model, ids[0], 128, SamplingParams())

def test_other_mtp_heads_match_a_head_that_never_drafted_even_in_a_wrapping_window():
    import copy
    from mlx_vlm.speculative.drafters import deepseek_v4_mtp
    from mlx_vlm.utils import get_model_and_args
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx.speculative import HeadDrafter, _head_drafter
    config = dict(model_type = "deepseek_v4", vocab_size = 256, hidden_size = 64, moe_intermediate_size = 32, num_hidden_layers = 2, compress_ratios = [0, 4],
                  num_attention_heads = 2, head_dim = 16, qk_rope_head_dim = 8, q_lora_rank = 16, o_groups = 1, o_lora_rank = 16, n_routed_experts = 4,
                  num_experts_per_tok = 2, index_n_heads = 1, index_head_dim = 16, num_hash_layers = 0, hc_mult = 2, sliding_window = 16)
    model = (arch := get_model_and_args(dict(config))[0]).Model(arch.ModelConfig.from_dict(config))
    head = deepseek_v4_mtp.Model(deepseek_v4_mtp.ModelConfig.from_dict({"model_type": "deepseek_v4_mtp", "text_config": config}))
    assert _head_drafter(head, model, max_lag = 4).prompt_tail == 4
    drafter, chunks, compared, prompt = HeadDrafter(head, model, max_lag = 4), [[]], [], [(7 * i + 3) % 200 + 1 for i in range(37)]
    start, push, catch_up, draft = drafter.start, drafter.push, drafter.catch_up, drafter.draft
    drafter.start = lambda prompt, hidden, token: start(prompt, hidden[:, -20:], token)  # as after a reused prompt prefix
    drafter.push = lambda row, tokens, hidden: chunks[-1].append((list(tokens), hidden)) or push(row, tokens, hidden)
    drafter.catch_up = lambda cache, rows: (catch_up(cache, rows), chunks.append([]))[0]
    def against_replay(cache, rows, depth, target):
        (fresh := copy.copy(head)).reset(model)
        fresh._next_position = len(prompt) - 20
        for chunk in filter(None, chunks):
            tokens, hidden = sum((t for t, _ in chunk), []), mx.concatenate([h for _, h in chunk])[None]
            fresh.accept_verified_tokens(hidden, mx.array([tokens[:-1]]), len(tokens) - 1, tokens[-1:], None, greedy = True)
        compared.append(all(mx.array_equal(a, b).item() for a, b in zip(*[(h._seed_hidden, h._cache[0].keys, h._cache[0].values) for h in (rows[0].head, fresh)])))
        return draft(cache, rows, depth, target)
    drafter.draft = against_replay
    _run(model, [prompt], 96, _script(("draft", 3), ("draft", 3), ("plain", 12), ("copy", 4), ("draft", 2)), SamplingParams(), drafter = drafter)
    assert len(compared) > 6 and all(compared)
    assert [len(t) for t, _ in chunks[0]] == [20]
    assert max(sum(len(t) for t, _ in chunk) for chunk in chunks[1:]) <= 8  # max_lag - 1 pending plus one 5-token round
    assert _probe_matches_a_started_row(model, HeadDrafter(head, model), prompt, lambda started: started[0].head._cache)


@pytest.mark.parametrize("accept_all", [False, True])
def test_a_qwen4_head_primes_a_long_tail_in_max_lag_pieces_and_holds_only_verified_pairs(qwen4, monkeypatch, accept_all):
    import copy
    from mlx import nn
    from mlx.utils import tree_map
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import Qwen4ExpMTPDraftModel
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx.inference import exact_qsa_trim
    from unsloth_zoo.mlx.speculative import HeadDrafter, MTPDrafter, SpeculativeDraft, _head_drafter
    model, ids = qwen4
    head = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig(text_config = model.language_model.args))
    head.update(tree_map(lambda a: mx.random.normal(a.shape, key = mx.random.key(a.size)) * 0.05 if mx.issubdtype(a.dtype, mx.floating) else a, head.parameters()))
    head.set_dtype(mx.bfloat16)
    monkeypatch.setattr(model, "_unsloth_speculates", False, raising = False)
    if accept_all: monkeypatch.setattr(model.language_model, "lm_head", nn.Linear(512, 1024, bias = False).update({"weight": mx.zeros((1024, 512), mx.bfloat16)}))
    drafter = _head_drafter(head, model, max_lag = 4)
    assert SpeculativeDraft(None, drafter).prompt_tail == MTPDrafter.prompt_tail and HeadDrafter(head, model, max_lag = 4).prompt_tail == 4
    with exact_qsa_trim(head): _assert_head_early_replay(kept := type(drafter)(head, model), ids, accept_all)
    verdicts = dict(kept._replay_verdicts)
    _assert_head_early_replay(kept, ids, accept_all)  # The native trim drops the pooled indexer blocks.
    assert not any(kept._replay_verdicts.values())
    lane = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig(text_config = model.language_model.args)).update(head.parameters())
    nn.quantize(lane, group_size = 32, bits = 4, class_predicate = lambda path, m: hasattr(m, "to_quantized") and not path.endswith("mlp.gate"))
    stock = lane.fc_hidden
    lane.fc_hidden = lambda x: stock(x) + (x.shape[1] == 4) * 0.25  # as a matmul whose kernel changes at 4 tokens' stream rows
    with exact_qsa_trim(lane):
        _assert_head_early_replay(lane := _head_drafter(lane, model), ids, accept_all)
    assert verdicts == lane._replay_verdicts == {(3, 1): True, (4, 1): True, (4, 2): True}
    chunks, compared, started, start, push, catch_up, draft = [[]], [], [], drafter.start, drafter.push, drafter.catch_up, drafter.draft
    drafter.start = lambda *args: (start(*args), started.append(len(chunks)))[0]
    drafter.push = lambda row, tokens, hidden: chunks[-1].append((list(tokens), hidden)) or push(row, tokens, hidden)
    drafter.catch_up = lambda cache, rows: (catch_up(cache, rows), chunks.append([]))[0]
    state = lambda h: [h._seed_hidden, *(a for entry in h._cache for a in entry.state if isinstance(a, mx.array))]
    prefetched, prefetch = [], drafter.prefetch
    def ahead(rows):
        prefetch(rows)
        prefetched.append([(row, row.replay) for row in rows if getattr(row, "replay", None) is not None])
    drafter.prefetch = ahead
    def against_replay(cache, rows, depth, target):
        assert all(row.head is p[2] for row, p in (prefetched[-1] if prefetched else []) if tuple(map(id, p[1])) == tuple(id(h) for _, h in chunks[-2]))
        (fresh := copy.copy(head)).reset(model)
        for chunk in filter(None, chunks):
            tokens, hidden = sum((t for t, _ in chunk), []), mx.concatenate([h for _, h in chunk])[None]
            fresh.accept_verified_tokens(hidden, mx.array([tokens[:-1]]), len(tokens) - 1, tokens[-1:], None, greedy = True)
        compared.append(all(a.shape == b.shape and mx.array_equal(a, b).item() for a, b in zip(state(rows[0].head), state(fresh))))
        return draft(cache, rows, depth, target)
    drafter.draft = against_replay
    _run(model, [ids[0]], 64, _script(("draft", 3), ("draft", 3), ("plain", 6), ("copy", 4), ("draft", 2)), SamplingParams(), drafter = drafter)
    priming = [len(tokens) for chunk in chunks[: started[0]] for tokens, _ in chunk]
    assert sum(priming) == len(ids[0]) and max(priming) == 4
    assert len(compared) > 4 and all(compared) and any(prefetched)


def test_qwen4_submits_only_cache_until_the_last_prompt_piece(qwen4, monkeypatch):
    from mlx_vlm.speculative.drafters import qwen4_exp_mtp
    from unsloth_zoo.mlx.speculative import HeadDrafter, _head_drafter
    model, ids = qwen4
    head = qwen4_exp_mtp.Model(qwen4_exp_mtp.ModelConfig(text_config = model.language_model.args))
    head.set_dtype(mx.bfloat16)
    drafter = _head_drafter(head, model, max_lag = 4)
    hidden = mx.random.normal((1, 12, head.args.hidden_size * head.args.hc_count)).astype(mx.bfloat16)
    submitted, submit = [], mx.async_eval
    def record(state):
        if isinstance(state, list):
            submitted.append(state)
        submit(state)
    monkeypatch.setattr(mx, "async_eval", record)
    for count in (12, 10, 4):
        submitted.clear()
        row, _ = drafter.start(ids[0][:15], hidden[:, :count], ids[0][15])
        assert all(len(state) == len(row.head._cache) for state in submitted[:-1])
        assert [state[0][0].shape[2] for state in submitted[:-1]] == list(range(4, count, 4))
        assert len(submitted[-1]) == 2 + len(row.head._cache)
        assert submitted[-1][2][0].shape[2] == count
        assert submitted[-1][0] is row.head._seed_token and submitted[-1][1] is row.head._seed_hidden
        assert row.head._next_position == 15
    submitted.clear()
    row, _ = drafter.start([], None, 0)
    drafter.push(row, ids[0][:4], hidden[0, :4])
    assert submitted[0][0] is row.head._seed_token
    submitted.clear()
    HeadDrafter(head, model, max_lag = 4, prompt_tail = 12).start(ids[0][:12], hidden, ids[0][12])
    assert len(submitted) == 3 and all(isinstance(state[0], mx.array) for state in submitted)


def test_a_qwen4_head_drafts_from_the_target_tables_shortlist(qwen4, monkeypatch):
    from mlx.utils import tree_map
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.config import Qwen4ExpMTPConfig
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import Qwen4ExpMTPDraftModel
    from unsloth_zoo.mlx import speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams
    [monkeypatch.setattr(S, name, value) for name, value in (("_SHORTLIST_KEEP", 2), ("_SHORTLIST_COLUMNS", 128))]
    model, ids = qwen4
    head = Qwen4ExpMTPDraftModel(Qwen4ExpMTPConfig(text_config = model.language_model.args))
    head.update(tree_map(lambda a: mx.random.normal(a.shape, key = mx.random.key(a.size)) * 0.05 if mx.issubdtype(a.dtype, mx.floating) else a, head.parameters()))
    head.set_dtype(mx.bfloat16)
    monkeypatch.setattr(model, "_unsloth_speculates", False, raising = False)
    drafter, table = S._head_drafter(head, model, max_lag = 4), model.language_model.lm_head
    assert S.HeadDrafter(head, model)._shortlist is None and drafter._shortlist.table is table
    (full_head := S._head_drafter(head, model, max_lag = 4))._shortlist = None
    native = _run(model, ids, 48, _script(("draft", 3), ("copy", 4)), SamplingParams(), drafter = full_head)
    calls, logits_calls, call = [], [], S._ShortlistHead.vocabulary_argmax
    logits = S._ShortlistHead.logits
    monkeypatch.setattr(S._ShortlistHead, "vocabulary_argmax", lambda self, hidden: calls.append((hidden, call(self, hidden))) or calls[-1][1])
    monkeypatch.setattr(S._ShortlistHead, "logits", lambda self, hidden: logits_calls.append(hidden) or logits(self, hidden))
    monkeypatch.setattr(S._ShortlistHead, "__call__", lambda self, hidden: pytest.fail("candidate-order pick"))
    out, drafted, _ = _run(model, ids, 48, _script(("draft", 3), ("copy", 4)), SamplingParams(), drafter = drafter)
    assert out == native[0] and all(n for n, _ in drafted.values()) and calls and not logits_calls
    hidden = mx.concatenate([c[0].reshape(-1, c[0].shape[-1]) for c in calls])
    chosen = mx.concatenate([c[1].reshape(-1) for c in calls])
    sparse = logits(drafter._shortlist, hidden)
    full, kept = table(hidden), mx.isfinite(sparse)
    assert (kept.sum(-1) == 2).all().item() and mx.allclose(mx.where(kept, sparse, 0), mx.where(kept, full, 0), atol = 0.05).item()
    assert mx.array_equal(chosen, mx.argmax(sparse, axis = -1)).item()
    assert not mx.array_equal(mx.argmax(sparse, axis = -1), mx.argmax(full, axis = -1)).item()
    row, _ = drafter.start(ids[0][:8], mx.zeros((1, 8, head.args.hidden_size * head.args.hc_count), mx.bfloat16), ids[0][8])
    pre_hc = row.head._seed_hidden
    logits_calls.clear()
    fixed = lambda x: mx.full(x.shape[:-1], 5, mx.int32)
    row.head._set_seed_from_hidden(calls[0][0], fixed, False)
    row.head._seed_hidden = pre_hc
    assert len(logits_calls) == 1 and (row.head.draft_block(0, None, None, 3, fixed, greedy = False) == 5).all().item() and len(logits_calls) == 2
    base, rebound, seed = type(row.head).__mro__[1], [], type(row.head).__mro__[1]._set_seed_from_hidden
    monkeypatch.setattr(base, "_set_seed_from_hidden", lambda self, *a: rebound.append(a))
    row.head._set_seed_from_hidden(calls[0][0], None, True)
    monkeypatch.setattr(base, "_set_seed_from_hidden", seed)
    monkeypatch.setattr(base, "draft_block", lambda self, *a, **k: rebound.append(a))
    row.head.draft_block(0, None, None, 3, None, greedy = True)
    assert len(rebound) == 2


def _assert_head_early_replay(drafter, ids, cancel):
    import copy
    from unsloth_zoo.mlx import speculative as S
    dims = drafter.model.args.hidden_size * drafter.model.args.hc_count
    for width in (2, 3, 4, 5):
        for accepted in range(width):
            row, _ = drafter.start(ids[0][:8], mx.random.normal((1, 8, dims)).astype(mx.bfloat16), ids[0][8])
            drafter.draft([], [row], width - 1, [])
            native = copy.copy(row)
            native.head, native.tokens, native.hidden = copy.copy(row.head), [], []
            native.head._cache = copy.deepcopy(row.head._cache)
            hidden, tokens = mx.random.normal((width, dims)).astype(mx.bfloat16), mx.array(ids[0][9:9 + width])
            early = drafter.prepare_replay(row, hidden, tokens, mx.array(accepted))
            assert (early is not None) == (width <= 4)
            for current in (row, native):
                drafter.settle([], [current], width - 2, [0])
                drafter.push(current, tokens.tolist()[:accepted + 1], hidden[:accepted + 1])
            S.HeadDrafter.catch_up(drafter, [], [native])
            if early is not None:
                assert early(accepted) == (accepted == width - 1 or accepted > 0 and drafter._replay_verdicts[width, accepted])
                if cancel:
                    early(None)
                    assert getattr(row, "replay", None) is None
            drafter.catch_up([], [row])
            state = lambda h: _state(SimpleNamespace(logits = h._seed_token, hidden_states = h._seed_hidden), h._cache)
            assert row.head._next_position == native.head._next_position and _same(state(row.head), state(native.head))
            assert mx.array_equal(drafter.draft([], [row], 3, []), drafter.draft([], [native], 3, [])).item()


def test_eagle3_narrower_than_its_target_drafts_from_the_concatenated_layers_row_by_row(qwen):
    from mlx_vlm.speculative.drafters import eagle3
    from mlx_vlm.utils import load_config
    from unsloth_zoo.mlx import generate, speculative
    (model, ids), config, text = qwen, load_config("RedHatAI/gemma-4-26B-A4B-it-speculator.eagle3"), qwen[0].language_model.config.text_config
    config["transformer_layer_config"].update(hidden_size = 256, vocab_size = text.vocab_size, intermediate_size = 256, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64)
    config.update(target_hidden_size = text.hidden_size, draft_vocab_size = 4096, eagle_aux_hidden_state_layer_ids = [2, text.num_hidden_layers // 2, text.num_hidden_layers - 1])
    drafter, SamplingParams = speculative.Eagle3Drafter(eagle3.Model(eagle3.ModelConfig.from_dict(config)), model.language_model), generate.SamplingParams
    for prompts, script in ((ids[:1], (("draft", 3), ("plain", 9), ("copy", 4), ("draft", 4))), (ids[:2], (("copy/draft", 4), ("draft", 3), ("copy", 4)))):
        out, drafted, _ = _run(model, prompts, 48, _script(*script), SamplingParams(), drafter = drafter)
        assert out == [_solo(model, prompt, 48, SamplingParams()) for prompt in prompts] and all(n for n, _ in drafted.values()) and drafter.start(prompts[0], None, 0) == (None, [])


@pytest.mark.parametrize("companion", [None, "z-lab/Qwen3.5-4B-DFlash"])
def test_speculative_batch_stream_rows_join_and_leave_as_if_decoded_alone(qwen, monkeypatch, companion):
    from copy import deepcopy
    from dataclasses import replace
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx.generate import BatchStream, GenerationRequest, SamplingParams
    from unsloth_zoo.mlx.speculative import ContextDrafter, SpeculativeDraft
    (model, _), ar = qwen, __import__("mlx_vlm.generate.ar", fromlist = ["ar"])
    monkeypatch.setattr(model, "_is_vlm_model", True, raising = False)
    tok = model._processor.tokenizer
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt = True, tokenize = False) for p in PROMPTS]
    banked, size = {}, len(tok.encode(texts[0], add_special_tokens = False))
    state = SimpleNamespace(checkpoint = lambda count, cache: banked.update({count: deepcopy(cache)}))
    state.open = lambda prompt: (deepcopy(banked[max(banked)]) if banked else make_prompt_cache(model.language_model), [size - 9, size - 1])
    retired, state.retire = [], lambda take: retired.append(take()) or mx.eval([entry.state for entry in retired[-1]])
    resumed = GenerationRequest(prompt = texts[0], max_tokens = 24, prompt_cache_state = state)
    greedy = [GenerationRequest(prompt = texts[0], max_tokens = 40), GenerationRequest(prompt = texts[1], max_tokens = 200)]
    sampled = GenerationRequest(prompt = texts[1], max_tokens = 32, sampling = SamplingParams(temperature = 0.8, top_k = 20, seed = 7))
    # Single-chunk prefill like BatchStream, so BF16 rounding matches stock.
    reference = lambda request: list(ar.generate_step(mx.array([tok.encode(request.prompt, add_special_tokens = False)]), model, None, None,
                                                      max_tokens = request.max_tokens, temperature = 0.0, prefill_step_size = None, logits_processors = request.logits_processors))
    upstream = [reference(request) for request in greedy]
    bias = mx.zeros_like(upstream[1][0][1]).at[upstream[1][0][0]].add(-1e9)
    greedy.append(GenerationRequest(prompt = texts[1], max_tokens = 24, logits_processors = [lambda tokens, logits: logits + bias]))
    upstream.append(reference(greedy[2]))

    def run(schedule):
        # Rounds only: batched plain windows carry ordinary batched numerics.
        drafter = companion and ContextDrafter(_tiny_companion(model, companion), model.language_model)
        with BatchStream(model, None, speculative = SpeculativeDraft(_script(("draft", 3), ("copy", 4)) if drafter else _rounds_only(), drafter)) as stream:
            rows, results, step = {}, {}, 0
            while step <= max(schedule) or stream.rows_in_flight:
                if step in schedule:
                    rows[stream.add(schedule[step])] = step
                results.update({rows[event.index]: event.result for event in stream.step() if event.result is not None})
                step += 1
        return results

    by_ids = GenerationRequest(prompt_token_ids = tok.encode(texts[0], add_special_tokens = False), max_tokens = 40)
    undrafted = replace(greedy[0], drafts = False)
    batched, alone = run({0: greedy[0], 3: greedy[1], 6: sampled, 7: greedy[2], 8: resumed, 9: by_ids, 10: undrafted}), run({0: sampled})
    for request, result, expected in zip(greedy, (batched[0], batched[3], batched[7]), upstream):
        n = len(result.token_ids)
        # A stop token ends the reply without joining its text.
        assert result.token_ids == [token for token, _ in expected[:n]] and (n == request.max_tokens or expected[n][0] in tok.stopping_criteria.eos_token_ids)
        assert result.logprobs == pytest.approx([logprobs[token].item() for token, logprobs in expected[:n]], abs = 0.02)
    assert (batched[6].token_ids, batched[6].logprobs) == (alone[0].token_ids, alone[0].logprobs)
    assert batched[9].token_ids == batched[0].token_ids
    assert (batched[10].token_ids, batched[10].draft_tokens) == (batched[0].token_ids, 0)
    assert [batched[0].finish_reason, batched[3].finish_reason] == ["length", "stop"]
    assert batched[0].draft_tokens >= batched[0].accepted_draft_tokens > 0
    assert (batched[8].cached_token_count, sorted(banked)) == (0, [size - 9, size - 1])
    del banked[size - 1]
    warm = run({0: resumed})[0]
    assert (warm.cached_token_count, sorted(banked), warm.token_ids) == (size - 9, [size - 9, size - 1], batched[8].token_ids) and warm.draft_tokens > 0
    run({0: replace(resumed, max_tokens = 1)})
    kv = [(i, entry) for i, entry in enumerate(banked[size - 9]) if hasattr(entry, "keys")]
    assert len(retired) == 3 and kv and all(mx.array_equal(getattr(taken[i], name)[..., : size - 9, :], getattr(entry, name)[..., : size - 9, :]).item()
                                             for taken in retired for i, entry in kv for name in ("keys", "values"))
    assert not companion or all(batched[row].draft_tokens > 0 for row in (3, 6))



def test_speculative_batch_stream_leaves_no_row_behind_when_admission_fails(qwen, monkeypatch):
    from dataclasses import replace
    from unsloth_zoo.mlx import generate
    from unsloth_zoo.mlx.speculative import DraftController, SpeculativeDraft
    model, request = qwen[0], generate.GenerationRequest(prompt = "Name three colours.", max_tokens = 4)
    call = type(model.language_model).__call__
    monkeypatch.setattr(model, "_is_vlm_model", True, raising = False)
    with generate.BatchStream(model, None, speculative = SpeculativeDraft(_rounds_only())) as stream:
        with monkeypatch.context() as patch:
            patch.setattr(generate, "_new_detokenizer", lambda *args, **kwargs: 1 / 0)
            pytest.raises(ZeroDivisionError, stream.add, request)
        with monkeypatch.context() as patch:
            # Encoder-decoder models hand encoder state to every later forward.
            patch.setattr(type(model.language_model), "__call__", lambda self, *args, **kwargs: replace(call(self, *args, **kwargs), encoder_outputs = mx.zeros(1)))
            pytest.raises(generate.BatchRowRefused, stream.add, request)
        assert (stream.rows_in_flight, stream._session.engine.rows, stream._session.usable) == (0, [], True)
        assert stream.add(request) is not None and next(events := stream.iter_step()) and (owner := stream._owner) and setattr(stream, "_owner", None) is None and pytest.raises(RuntimeError, next, events) and setattr(stream, "_owner", owner) is None
    with generate.BatchStream(model, None, speculative = SpeculativeDraft(DraftController(max_depth = 0, can_copy = False))) as stream:
        row, events = stream.add(replace(request, max_tokens = 12)), stream.iter_step()
        assert next(events).index == row and stream._session.engine._rows[0].emitted <= 3
        pytest.raises(RuntimeError, stream.withdraw, row)
        assert len(list(events)) >= 8 and len(stream.withdraw(row).token_ids) >= 9
        assert stream.add(replace(request, max_tokens = 12)) is not None and next(events := stream.iter_step()) and (state := stream._session.engine._rows[0]) and (before := state.emitted) and stream.close() is None and (list(events), state.emitted) == ([], before)


def test_a_speculative_batch_row_that_reads_no_logprobs_verifies_as_a_greedy_row(qwen, qwen4, monkeypatch):
    from types import SimpleNamespace
    from unsloth_zoo.mlx import generate, inference, speculative
    from unsloth_zoo.mlx.speculative import SpeculativeDraft
    model, ids = qwen4
    replay, seen = inference._verify_with_lazy_replay, []

    def spy(lm, inputs, cache, sampler, greedy_rows = ()):
        seen.append(tuple(greedy_rows))
        return replay(lm, inputs, cache, sampler, greedy_rows)

    monkeypatch.setattr(inference, "_verify_with_lazy_replay", spy)
    normalize, skipped = speculative._Row.normalize, []

    def normalized(row, logits):
        out = normalize(row, logits)
        skipped.append(out is logits)
        return out

    monkeypatch.setattr(speculative._Row, "normalize", normalized)
    monkeypatch.setattr(model, "_is_vlm_model", True, raising = False)
    processor = SimpleNamespace(tokenizer = qwen[0]._processor.tokenizer)
    alone = {}
    for prompt, logprobs in ((0, True), (0, False), (1, True)):
        seen.clear()
        with generate.BatchStream(model, processor, speculative = SpeculativeDraft(_rounds_only())) as stream:
            row = stream.add(generate.GenerationRequest(prompt_token_ids = ids[prompt], max_tokens = 12, **({} if logprobs else {"logprobs": False})))
            alone[prompt, logprobs] = next(event.result for _ in range(24) for event in stream.iter_step() if event.index == row and event.result is not None)
        assert seen and set(seen) == {(not logprobs,)}
        assert len(alone[prompt, logprobs].token_ids) == 12 and len(alone[prompt, logprobs].logprobs) == (12 if logprobs else 0)
    assert alone[0, False].token_ids == alone[0, True].token_ids and skipped and not any(skipped)
    skipped.clear()
    for order in ((0, 1), (1, 0)):
        seen.clear()
        with generate.BatchStream(model, processor, speculative = SpeculativeDraft(_script(("plain", 2), ("copy", 4)))) as stream:
            rows = {i: stream.add(generate.GenerationRequest(prompt_token_ids = ids[i], max_tokens = 12, logprobs = i == 1)) for i in order}
            results = {}
            for _ in range(48):
                results.update((event.index, event.result) for event in stream.iter_step() if event.result is not None)
                if len(results) == 2:
                    break
        flags = tuple(i == 0 for i in order)
        assert flags in seen and all(seen_flags == flags for seen_flags in seen if len(seen_flags) == 2)
        for i, row in rows.items():
            assert (results[row].token_ids, results[row].logprobs) == (alone[i, i == 1].token_ids, alone[i, i == 1].logprobs)
    assert skipped and not any(skipped)


def test_speculative_batch_rows_prefill_on_the_batch_step(qwen, monkeypatch):
    from unsloth_zoo.mlx import generate
    from unsloth_zoo.mlx.speculative import SpeculativeDraft
    model, seen, admit = qwen[0], [], SpeculativeDraft.admit
    monkeypatch.setattr(model, "_is_vlm_model", True, raising = False)
    monkeypatch.setattr(SpeculativeDraft, "admit", lambda self, *args, **kwargs: (seen.append(kwargs.get("prefill_step_size")), admit(self, *args, **kwargs))[1])
    for step in (None, 8):
        with generate.BatchStream(model, None, defaults = generate.GenerationDefaults(max_tokens = 2, prefill_step_size = step), speculative = SpeculativeDraft(_rounds_only())) as stream:
            stream.add(generate.GenerationRequest(prompt = "Name three colours."))
    assert seen == [None, 8]


def _tiny_companion_config(model, repo, **overrides):
    from mlx_vlm.utils import load_config
    config, n = load_config(repo), (text := model.language_model.config.text_config).num_hidden_layers
    config.update(hidden_size = text.hidden_size, vocab_size = text.vocab_size, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2,
                  head_dim = 64, intermediate_size = 256, num_target_layers = n, layer_types = config.get("layer_types", [])[:2], **overrides)
    config["dflash_config"].update(target_layer_ids = sorted({1, n // 2, n - 2}), num_target_layers = n, selector_rank = 16, markov_rank = 16)
    if "mask_token_id" in config["dflash_config"]:
        config["dflash_config"]["mask_token_id"] = min(config["dflash_config"]["mask_token_id"], text.vocab_size - 1)
    return config


def _tiny_companion(model, repo, **overrides):
    from mlx_vlm.speculative.drafters import dflash2, dspark, qwen3_dflash
    config = _tiny_companion_config(model, repo, **overrides)
    module = {"DFlash2DraftModel": dflash2, "DSparkDraftModel": dspark}.get(config["architectures"][0], qwen3_dflash)
    return module.Model(module.ModelConfig.from_dict(config))


def test_a_specforge_dflash2_export_loads_with_the_target_depth_and_its_causal_blocks(qwen4, tmp_path):
    from mlx.utils import tree_flatten
    from mlx_vlm.speculative.drafters.dflash2 import dflash2
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    from unsloth_zoo.mlx import inference, speculative
    model, native = qwen4[0], vars(DFlash2Config)["from_dict"]
    config = _tiny_companion_config(model, "incoai/Qwen3.8-27B-DFlash2")
    tiny = dflash2.Model(DFlash2Config.from_dict(config))
    config.update(num_target_layers = None, is_causal = True)
    config["dflash_config"].pop("num_target_layers")
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(tiny.parameters())))
    drafter = speculative.companion_drafter(tmp_path, model)
    assert drafter.config.num_target_layers == len(model.language_model.layers)
    assert drafter.config.is_causal and all(layer.self_attn.is_causal for layer in drafter.model.layers)
    assert drafter.predraft_rows
    layer, (cache, stock) = drafter.model.layers[0].self_attn, (drafter.model.make_cache()[0] for _ in range(2))
    [entry.update_and_fetch(*(mx.random.normal((1, layer.n_kv_heads, layer.sliding_window + 9, layer.head_dim), key = mx.random.key(i)) for i in (1, 2))) for entry in (cache, stock)]
    x, context = (mx.random.normal((1, rows, drafter.config.hidden_size), key = mx.random.key(rows)) for rows in (4, 3))
    got = layer(x, context, drafter.model.rope, inference.PredraftCache(cache, mx.array([True, True, False]), mx.array(cache.offset + 2, mx.int32)))
    assert mx.allclose(got, type(layer)._unsloth_predraft_native.__call__(layer, x, context[:, :2], drafter.model.rope, stock), atol = 1e-4, rtol = 1e-3).item()
    omitted = {key: value for key, value in config.items() if key not in ("num_target_layers", "is_causal")}
    with speculative._dflash2_exports(model):
        assert DFlash2Config.from_dict(omitted).num_target_layers == native.__func__(DFlash2Config, omitted).num_target_layers
    assert vars(DFlash2Config)["from_dict"] is vars(DFlash2Config)["from_hf_dict"] is native
    with pytest.raises(ValueError, match = "causal"):
        DFlash2Config.from_dict({**config, "num_target_layers": 4})


def _loop_companion(path, depth, taps, declared = "top", **dflash):
    from mlx.utils import tree_flatten
    from mlx_vlm.speculative.drafters import dflash2
    dflash = {**dict(block_size = 8, conv_group_size = 16, conv_kernel_size = 2, final_logit_softcapping = 30.0, mask_token_id = 500,
                     selector_rank = 16, selector_top_k = 16, target_layer_ids = taps, **({"num_target_layers": depth} if declared == "nested" else {})), **dflash}
    config = dict(architectures = ["DFlash2DraftModel"], model_type = "qwen3", hidden_size = 256, intermediate_size = 256, num_hidden_layers = 2,
                  num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64, vocab_size = 512, layer_types = ["sliding_attention"] * 2,
                  sliding_window = 64, dflash_config = dflash, **({} if declared == "omitted" else {"num_target_layers": 2 if declared == "nested" else depth}))
    shape_only = max(taps) + 1   # weights don't depend on it; mlx-vlm < 0.8.3 refuses a null depth
    model = dflash2.Model(dflash2.ModelConfig.from_dict({**config, "num_target_layers": shape_only,
                                                         "dflash_config": {**dflash, "num_target_layers": shape_only}}))
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(path / "model.safetensors"), dict(tree_flatten(model.parameters())))
    return path


def _skip_unpinned_dflash2():
    from importlib.metadata import version
    from packaging.version import Version
    if Version(version("mlx-vlm")) < Version("0.8.3"):
        pytest.skip("mlx-vlm < 0.8.3 has other DFlash2 bodies, so stock's refusal stands")


@pytest.mark.parametrize("declared", ["top", "nested", "omitted"])
def test_a_dflash2_companion_of_a_looped_inkling2_target_taps_its_visits_on_its_normalized_embedding(inkling2, tmp_path, monkeypatch, declared):
    import dataclasses
    from mlx_vlm.models.inkling2 import language
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx import speculative
    from unsloth_zoo.mlx.speculative import companion_drafter
    _skip_unpinned_dflash2()
    (model, ids), lm = inkling2, inkling2[0].language_model
    visits, prompt = len(lm.model.layer_indices), mx.array([ids[0][:8]])
    assert visits > len(lm.model.layers)
    drafter = companion_drafter(_loop_companion(tmp_path / "companion", visits, [1, 3, visits], declared), lm)
    draft = drafter.model
    assert type(draft) is DFlash2DraftModel and draft.config.num_target_layers == visits and drafter.capture == {"capture_layer_ids": [1, 3, visits]}
    assert draft.argmax_from_hidden is None
    embedded = draft._embed_input_tokens(prompt)
    assert mx.array_equal(embedded, lm.model.embed(prompt)).item() and not mx.array_equal(embedded, lm.model.embed_tokens(prompt)).item()
    assert _run(model, ids[:1], 24, _script(("draft", 4)), SamplingParams(), drafter = drafter)[1][0][0] > 0
    if declared == "omitted":
        physical = companion_drafter(_loop_companion(tmp_path / "physical", None, [1, 3, 5]), lm).model
        assert physical.config.num_target_layers == visits and mx.array_equal(physical._embed_input_tokens(prompt), lm.model.embed(prompt)).item()
        with pytest.raises(ValueError, match = "layer-count mismatch"):
            companion_drafter(_loop_companion(tmp_path / "declared", len(lm.model.layers), [1, 3, 5]), lm)

    other = language.LanguageModel(lm.config)
    other.speculative_argmax_from_hidden = lambda hidden: hidden
    draft.bind(target_model = other)   # upstream's keyword
    assert draft.argmax_from_hidden is None and mx.array_equal(draft._embed_input_tokens(prompt), other.model.embed(prompt)).item()
    names = ("embed_tokens", "embed_scale", "lm_head", "argmax_from_hidden")
    previous, third = [getattr(draft, name) for name in names], language.LanguageModel(lm.config)
    third.speculative_argmax_from_hidden, third.model.embed_scale = (lambda hidden: hidden), 2.0   # so the native bind changes every field

    calls, looped = [], speculative._looped_text_model

    def failing(target_model, bindings):   # validation's lookup passes; the one after the native bind set every field fails
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("late")
        return looped(target_model, bindings)
    with monkeypatch.context() as patch:
        patch.setattr(speculative, "_looped_text_model", failing)
        with pytest.raises(RuntimeError, match = "late"):
            draft.bind(third)
    assert all(getattr(draft, name) is value for name, value in zip(names, previous))
    for changed in (dict(loop_config = None), dict(loop_config = {**vars(lm.config.loop_config), "num_passes": 3}),
                    dict(vocab_size = 1024, unpadded_vocab_size = 1024)):
        with pytest.raises(ValueError, match = "mismatch"):
            draft.bind(language.LanguageModel(dataclasses.replace(lm.config, **changed)))
        assert mx.array_equal(draft._embed_input_tokens(prompt), other.model.embed(prompt)).item()
    draft.config.target_layer_ids = [1, 3, visits + 1]
    with pytest.raises(ValueError, match = "exceed the target depth"):
        draft.bind(other)
    draft.config.target_layer_ids = [1, 3, visits]
    monkeypatch.setattr(DFlash2DraftModel, "bind", lambda self, target, native = DFlash2DraftModel.bind: native(self, target))
    with pytest.raises(ValueError, match = "layer-count mismatch"):   # an unpinned bind keeps mlx-vlm's physical depth
        draft.bind(other)


def test_a_dflash2_companion_loads_while_another_load_holds_the_adapted_parser(inkling2, tmp_path, monkeypatch):
    import threading
    from unsloth_zoo.mlx import speculative
    _skip_unpinned_dflash2()
    lm, (arrived, held) = inkling2[0].language_model, (threading.Event(), threading.Event())
    path, lock = _loop_companion(tmp_path / "companion", visits := len(lm.model.layer_indices), [1, 3, visits]), speculative._DFLASH2_EXPORTS
    gate = type("Gate", (), {"__enter__": lambda self: (threading.current_thread() is threading.main_thread() and arrived.set(), lock.__enter__())[1],
                             "__exit__": lambda self, *exc: lock.__exit__(*exc)})
    monkeypatch.setattr(speculative, "_DFLASH2_EXPORTS", gate())

    def other_load():
        with speculative._dflash2_exports(lm):
            held.set()
            arrived.wait(60)
    (worker := threading.Thread(target = other_load)).start()
    try:
        assert held.wait(60)
        assert speculative.companion_drafter(path, lm).model.config.num_target_layers == visits
    finally:
        arrived.set()
        worker.join(60)


@pytest.mark.parametrize("case", ["unlooped", "single_pass", "past_visits", "other_depth", "own_embed", "parse_contract", "bind_contract"])
def test_a_dflash2_companion_keeps_physical_taps_unless_a_pinned_loop_visits_them(inkling2, tmp_path, monkeypatch, case):
    import dataclasses
    from mlx_vlm.models.inkling2 import language
    from unsloth_zoo.mlx import speculative
    lm = target = inkling2[0].language_model
    depth = len(lm.model.layer_indices)
    taps = [1, 3, depth + 1 if case == "past_visits" else depth]
    if case in ("unlooped", "single_pass"):
        loop = None if case == "unlooped" else {**vars(lm.config.loop_config), "num_passes": 1}
        target = language.LanguageModel(dataclasses.replace(lm.config, loop_config = loop))
        depth = taps[-1] = len(target.model.layer_indices)
    elif case == "other_depth":
        depth = taps[-1] = depth - 1
    elif case == "own_embed":
        target = language.LanguageModel(lm.config)
        target.model.__class__ = type("TextModel", (language.TextModel,), {"embed": lambda self, inputs: self.embed_tokens(inputs)})
    path, state = _loop_companion(tmp_path / "companion", depth, taps), set(vars(target))
    contract = {"parse_contract": speculative._DFLASH2_LOOP_PARSE, "bind_contract": speculative._DFLASH2_LOOP_BIND}.get(case, {})
    for names, name in [(names, name) for names in contract.values() for name in names] or [({}, None)]:
        with monkeypatch.context() as patch:
            if name is not None:
                patch.setitem(names, name, "0" * 16)
            with pytest.raises(ValueError, match = "inside the target layer range"):
                speculative.companion_drafter(path, target)
    assert set(vars(target)) == state


def _reference_walk(selector, hidden, candidates, unary, anchors, fp32 = True, softcap = None):
    """Drafts and their probabilities, of scores capped by `softcap` if given, each edge summed in FP32 and rounded once as
    the kernel does, or as stock if not `fp32`."""
    projected, choice, path, confidence = selector.hidden_projection(hidden), anchors, [], []
    for position in range(candidates.shape[1]):
        product = (selector.predecessor_codebook(choice) * projected[:, position])[:, None] * selector.successor_codebook(candidates[:, position])
        score = unary[:, position] + (mx.sum(product.astype(mx.float32), axis = -1).astype(product.dtype) if fp32 else mx.sum(product, axis = -1))
        best = mx.argmax(score, axis = -1)[:, None]
        row = score.astype(mx.float32) if softcap is None else softcap * mx.tanh(score.astype(mx.float32) / softcap)
        confidence.append(mx.take_along_axis(mx.softmax(row, axis = -1), best, axis = -1)[:, 0])
        choice = mx.take_along_axis(candidates[:, position], best, axis = -1)[:, 0]
        path.append(choice)
    return mx.stack(path, axis = 1), mx.stack(confidence, axis = 1)


def _softcapped_companion(inkling2, tmp_path, monkeypatch, mode, real, cap):
    """A tiny DFlash2 companion of `inkling2` capping at `cap`, whose head's padded rows lead so drafts select them unless
    they are cut, plus hidden states to select over and the head's raw logits."""
    import mlx.nn as nn
    from unsloth_zoo.mlx.speculative import companion_drafter
    lm = inkling2[0].language_model
    monkeypatch.setattr(lm.config, "unpadded_vocab_size", real)
    visits = len(lm.model.layer_indices)
    mx.random.seed(0)
    path = _loop_companion(tmp_path / "companion", visits, [1, 3, visits], final_logit_softcapping = cap,
                           **({} if mode is None else {"selector_softcap_mode": mode}))
    model = companion_drafter(path, lm).model
    model.candidate_selector.set_dtype(mx.bfloat16)
    weight = mx.random.normal((512, 256), key = mx.random.key(31)) * 0.2
    model.lm_head = nn.Linear(256, 512, bias = False)
    model.lm_head.weight = mx.concatenate([weight[:real], weight[real:] * 3]).astype(mx.bfloat16)
    hidden = mx.random.normal((2, 7, 256), key = mx.random.key(32)).astype(mx.bfloat16)
    return lm, model, hidden, model.lm_head(hidden) * model.config.output_multiplier


@pytest.mark.parametrize("mode", ["after_correction", "before_correction", None])
def test_a_dflash2_companion_selects_as_its_softcap_mode_says_over_the_targets_real_vocabulary(inkling2, tmp_path, monkeypatch, mode):
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import CandidateSelector, DFlash2DraftModel
    from unsloth_zoo.mlx import inference
    _skip_unpinned_dflash2()
    real, cap = 400, 2.0
    lm, model, hidden, raw = _softcapped_companion(inkling2, tmp_path, monkeypatch, mode, real, cap)
    selector = model.candidate_selector
    walks, walk = [], inference._draft_selector
    monkeypatch.setattr(inference, "_draft_selector", lambda *args: walks.append(path := walk(*args)) or path)
    anchors, greedy = mx.array([3, 29]), lambda scores: mx.argmax(scores, axis = -1)
    capped = mx.tanh(raw / cap) * cap
    def native(logits):
        return CandidateSelector.select(selector, hidden, logits, anchors, greedy)

    close, loose = (functools.partial(mx.allclose, atol = 2e-5, rtol = 0),
                    functools.partial(mx.allclose, atol = 2e-6, rtol = 2 * mx.finfo(mx.bfloat16).eps))

    def reference(logits, softcap = None, fp32 = True):
        candidates = mx.argpartition(logits, -selector.top_k, axis = -1)[..., -selector.top_k:]
        return _reference_walk(selector, hidden, candidates, mx.take_along_axis(logits, candidates, axis = -1), anchors, fp32, softcap)

    drafts = selector.select(hidden, model._logits(hidden), anchors, greedy)
    assert mx.any(native(capped)[1] >= real).item()
    if mode != "after_correction":
        assert "_unsloth_selection_correction" not in vars(selector) and walks[-1] is not None
        expected, probability = reference(capped)
        assert mx.array_equal(drafts, expected) and close(selector.__dict__["_unsloth_confidence"], probability).item()
        return
    assert type(model) is DFlash2DraftModel and mx.array_equal(model._logits(hidden), capped)
    expected = native(raw[..., :real])
    drafted, probability = reference(raw[..., :real], cap)
    assert mx.array_equal(drafts, drafted) and mx.max(drafts).item() < real and walks[-1] is not None
    for other in (native(capped[..., :real]), native(raw)):
        assert not mx.array_equal(other[1, 1:], expected[1, 1:])
    confidence = selector.__dict__["_unsloth_confidence"]
    candidates = inference._top_candidates(raw[..., :real], selector.top_k)
    previous = mx.concatenate([mx.broadcast_to(anchors[:, None, None], (2, 1, selector.top_k)), candidates[:, :-1]], axis = 1)
    tables = (selector.predecessor_codebook(previous), selector.hidden_projection(hidden), selector.successor_codebook(candidates),
              mx.take_along_axis(raw[..., :real], candidates, axis = -1), candidates, True)
    walked, walked_confidence = inference._candidate_walk(*tables, cap)
    stock = reference(raw[..., :real], cap, fp32 = False)[1]
    assert mx.array_equal(walked, expected) and close(confidence, probability).item() and close(walked_confidence, stock).item()
    uncapped = inference._candidate_walk(*tables)[1]
    assert not loose(stock[1], uncapped[1]).item()
    monkeypatch.setattr(inference, "_draft_selector", lambda *args: None)
    selector.__dict__.pop("_unsloth_confidence")
    assert mx.array_equal(selector.select(hidden, model._logits(hidden), anchors, greedy), expected)
    assert close(selector.__dict__["_unsloth_confidence"], stock).item()
    projected = []
    model.__class__ = type("Shared", (DFlash2DraftModel,), {"_unsloth_vocabulary_native": DFlash2DraftModel,
                                                           "_unsloth_vocabulary_head": lambda self: lambda x: projected.append(x) or self.lm_head(x)})
    assert inference.correct_drafter_selection(model, lm, "after_correction")
    assert mx.array_equal(selector.select(hidden, model._logits(hidden), anchors, greedy), expected) and projected


@pytest.mark.parametrize("link", ["class _logits", "instance _logits", "class draft_block", "instance draft_block", "class draft_batch",
                                  "instance draft_batch", "subclass _logits", "base _logits under a subclass", "class select",
                                  "instance select", "selector", "drafter class", "dead drafter", "no softcap", "shared head",
                                  "quantized layers", "sampler", "cpu", "convolution"])
def test_a_corrected_dflash2_companion_corrects_only_while_its_drafter_would_hand_stock_logits_to_its_select(inkling2, tmp_path, monkeypatch, link):
    import mlx.nn as nn
    from types import MethodType
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import CandidateSelector, DFlash2DraftModel, GroupedDynamicCausalConv
    from unsloth_zoo.mlx import inference
    _skip_unpinned_dflash2()
    real, cap, anchors, greedy = 400, 2.0, mx.array([3, 29]), lambda scores: mx.argmax(scores, axis = -1)
    lm, model, hidden, raw = _softcapped_companion(inkling2, tmp_path, monkeypatch, "after_correction", real, cap)
    capped, native, original = mx.tanh(raw / cap) * cap, CandidateSelector.select, model.candidate_selector
    def passthrough(method):
        return lambda self, *args: method(self, *args)

    def walk(logits, softcap = None):
        candidates = mx.argpartition(logits, -16, axis = -1)[..., -16:]
        return _reference_walk(original, hidden, candidates, mx.take_along_axis(logits, candidates, axis = -1), anchors, True, softcap)

    def drafts_as(expected, selector, sampler = greedy):
        selector.__dict__.pop("_unsloth_confidence", None)
        drafts = selector.select(hidden, model._logits(hidden), anchors, sampler)
        confidence = selector.__dict__.get("_unsloth_confidence")
        assert mx.array_equal(drafts, expected[0]) and (confidence is None if expected[1] is None else
                                                        mx.allclose(confidence, expected[1], atol = 2e-5, rtol = 0).item())

    corrected = walk(raw[..., :real], cap)
    drafts_as(corrected, original)
    with monkeypatch.context() as patch, contextlib.ExitStack() as scope:
        sampler, owner, logits = greedy, CandidateSelector if link.endswith("select") else DFlash2DraftModel, capped
        if link.startswith("class "):
            patch.setattr(owner, link[6:], passthrough(getattr(owner, link[6:])))
            if link == "class draft_batch":
                assert not inference.correct_drafter_selection(model, lm, "after_correction")
        elif link.startswith("instance "):
            instance = original if owner is CandidateSelector else model
            patch.setitem(vars(instance), link[9:], MethodType(getattr(owner, link[9:]), instance))
        elif link in ("subclass _logits", "base _logits under a subclass"):
            subclass = type("Drafter", (DFlash2DraftModel,), {"_unsloth_vocabulary_native": DFlash2DraftModel,
                                                              "_logits": lambda self, hidden: DFlash2DraftModel._logits(self, hidden)})
            patch.setattr(model, "__class__", subclass)
            patch.setitem(vars(original), "_unsloth_selection_correction", vars(original)["_unsloth_selection_correction"])
            assert inference.correct_drafter_selection(model, lm, "after_correction")
            drafts_as(corrected, original)
            patch.setattr(subclass if link.startswith("subclass") else DFlash2DraftModel, "_logits", passthrough(DFlash2DraftModel._logits))
        elif link == "selector":
            patch.setitem(model, "candidate_selector", copy.copy(original))
        elif link == "drafter class":
            patch.setattr(model, "__class__", type("Drafter", (DFlash2DraftModel,), {}))
        elif link == "dead drafter":
            patch.setitem(vars(original), "_unsloth_selection_correction", (lambda: None, *vars(original)["_unsloth_selection_correction"][1:]))
        elif link == "no softcap":
            patch.setattr(model.config, "final_logit_softcapping", None)
            logits = raw
        elif link == "shared head":
            probe = {"binding": walk}
            bindings = [*inference._sparse_dflash2_bindings(report = False), (probe, "binding", walk)]
            patch.setattr(model, "__class__", type("Drafter", (inference._shared_vocabulary_class(DFlash2DraftModel, bindings),), {
                "_unsloth_vocabulary_native": DFlash2DraftModel, "_unsloth_vocabulary_project": lambda self, x: -self.lm_head(x)}))
            patch.setitem(vars(original), "_unsloth_selection_correction", vars(original)["_unsloth_selection_correction"])
            assert inference.correct_drafter_selection(model, lm, "after_correction")
            assert mx.array_equal(model._logits(hidden), mx.tanh(-raw / cap) * cap)
            drafts_as(walk(-raw[..., :real], cap), original)
            patch.setitem(probe, "binding", None)
            assert mx.array_equal(model._logits(hidden), capped)
        elif link == "quantized layers":
            for cls, name in ((nn.QuantizedLinear, "__call__"), (nn.QuantizedEmbedding, "as_linear")):
                patch.setattr(cls, name, passthrough(getattr(cls, name)))
            patch.setitem(vars(original), "_unsloth_selection_correction", vars(original)["_unsloth_selection_correction"])
            assert inference.correct_drafter_selection(model, lm, "after_correction")
        elif link == "sampler":
            sampler = SimpleNamespace(sample_proposal = greedy)
        elif link == "cpu":
            scope.enter_context(mx.stream(mx.cpu))
        else:
            patch.setattr(GroupedDynamicCausalConv, "prepare", passthrough(GroupedDynamicCausalConv.prepare))
        declined = link in ("class select", "instance select", "sampler", "cpu", "convolution")
        stock = (native(original, hidden, logits, anchors, greedy), None) if declined else walk(logits)
        if corrects := link in ("shared head", "quantized layers"):
            stock = corrected
        assert corrects or not mx.array_equal(stock[0], corrected[0])
        drafts_as(stock, model.candidate_selector, sampler)
        if link == "selector":
            drafts_as(stock, original)
    drafts_as(corrected, original)


def test_unquantized_companion_mtp_heads_and_dflash_drafters_load_at_4_bits_unless_turned_off(qwen, qwen_mtp, monkeypatch, tmp_path):
    import shutil
    import mlx.nn as nn
    from mlx_vlm.speculative.drafters.mtp_split import detect_mtp_splitter, get_model_path
    from unsloth_zoo.mlx import speculative
    detect_mtp_splitter(source := get_model_path(MTP_MODEL)).split(str(source), str(split := tmp_path / "bf16"))
    shutil.copytree(split, packed := tmp_path / "packed")
    for file in split.glob("*.safetensors"):
        tensors = mx.load(str(file))
        for key in [key for key in tensors if ".mlp." in key and key.endswith("_proj.weight")]:
            tensors[key], tensors[key[: -len("weight")] + "scales"], tensors[key[: -len("weight")] + "biases"] = mx.quantize(tensors[key], 64, 4)
        mx.save_safetensors(str(packed / file.name), tensors, metadata = {"format": "mlx"})
    (packed / "config.json").write_text(json.dumps({**json.loads((split / "config.json").read_text()), "quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}))
    def built(bits):
        monkeypatch.delenv("UNSLOTH_MLX_DRAFTER_BITS", raising = False) if bits is None else monkeypatch.setenv("UNSLOTH_MLX_DRAFTER_BITS", bits)
        dflash = _tiny_companion(qwen[0], "incoai/Qwen3.8-27B-DFlash2")
        return speculative.companion_drafter(split, qwen_mtp[0]), speculative._built(speculative.ContextDrafter, dflash, qwen[0].language_model, quantize = True)
    head, dflash = built(None)
    # A head read whole from a checkpoint stays as stored; partly quantized ones keep full-precision layers.
    kept, native, whole = (build(path, qwen_mtp[0]) for build, path in ((speculative.companion_drafter, packed), (speculative.native_mtp_drafter, source), (speculative.companion_drafter, source)))
    plain_head, plain_dflash = built("0")
    assert head.model.fc.bits == head.model.layers[0].mlp.up_proj.bits == dflash.model.fc.bits == dflash.model.layers[0].mlp.up_proj.bits == 4
    assert type(plain_head.model.fc) is type(plain_dflash.model.fc) is nn.Linear and head.weight_bytes < plain_head.weight_bytes
    assert type(kept.model.fc) is type(native.model.fc) is type(whole.model.fc) is nn.Linear and kept.model.layers[0].mlp.up_proj.bits == 4


def test_a_dflash2_drafter_convolves_bit_for_bit_and_selects_with_fp32_edges_in_fewer_kernels(qwen, monkeypatch):
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import CandidateSelector, GroupedDynamicCausalConv
    from unsloth_zoo.mlx import inference, speculative
    model, _ = qwen
    ran, convolve, walk = [], inference._draft_convolution, inference._draft_selector
    def record(name, result):
        ran.append(name if result is not None else "declined")
        return result

    monkeypatch.setattr(inference, "_draft_convolution", lambda *args: record("conv", convolve(*args)))
    monkeypatch.setattr(inference, "_draft_selector", lambda *args: record("walk", walk(*args)))
    mx.random.seed(0)
    companion = _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2")
    companion.set_dtype(mx.bfloat16)
    drafter = speculative._built(speculative.ContextDrafter, companion, model.language_model, quantize = True)
    convs = [m for _, m in drafter.model.named_modules() if isinstance(m, GroupedDynamicCausalConv)]
    selector, size = drafter.model.candidate_selector, companion.config.hidden_size
    assert convs and {type(m)._unsloth_fused_native for m in convs} == {GroupedDynamicCausalConv}
    assert type(selector)._unsloth_fused_native is CandidateSelector
    conv = convs[-1]
    conv.base_kernel = (mx.random.normal(conv.base_kernel.shape) * 0.1).astype(mx.bfloat16)
    # Distinct rows and positions catch a result that reads the first one for all.
    hidden = mx.random.normal((2, 5, size)).astype(mx.bfloat16)
    (prepared, dynamic), (native, native_dynamic) = conv.prepare(hidden), GroupedDynamicCausalConv.prepare(conv, hidden)
    finished, native_finished = conv.finish(hidden, dynamic), GroupedDynamicCausalConv.finish(conv, hidden, native_dynamic)
    assert mx.array_equal(prepared, native) and mx.array_equal(finished, native_finished)
    assert prepared.dtype == native.dtype and finished.dtype == native_finished.dtype and ran == ["conv", "conv"]
    with monkeypatch.context() as patch:
        patch.setattr(inference, "_draft_convolution", lambda *args: None)
        assert mx.array_equal(conv.prepare(hidden)[0], native) and mx.array_equal(conv.finish(hidden, dynamic), native_finished)
    # Coarse logits tie often; candidates must keep argpartition's order to break ties alike.
    logits = (mx.round(mx.random.normal((2, 5, selector.predecessor_codebook.weight.shape[0])) * 2) / 2).astype(mx.bfloat16)
    top, expected = inference._top_candidates(logits, selector.top_k), mx.argpartition(logits, -selector.top_k, axis = -1)[..., -selector.top_k:]
    assert mx.array_equal(top, expected) and top.dtype == expected.dtype
    greedy, anchors = lambda scores: mx.argmax(scores, axis = -1), mx.array([3, 7])
    selector.__dict__["_unsloth_wants_confidence"], separated = True, False
    for key in range(6):
        states = mx.random.normal((2, 5, size), key = mx.random.key(1000 + key)).astype(mx.bfloat16)
        grid = (mx.round(mx.random.normal((2, 5, logits.shape[-1]), key = mx.random.key(2000 + key)) * 2) / 2).astype(mx.bfloat16)
        candidates = mx.argpartition(grid, -selector.top_k, axis = -1)[..., -selector.top_k:]
        expected, probability = _reference_walk(selector, states, candidates, mx.take_along_axis(grid, candidates, axis = -1), anchors)
        stock = CandidateSelector.select(selector, states, grid, anchors, greedy)
        separated |= not mx.array_equal(expected, stock).item()
        drafts = selector.select(states, grid, anchors, greedy)
        assert mx.array_equal(drafts, expected) and drafts.dtype == expected.dtype and ran[-1] == "walk"
        assert mx.allclose(selector.__dict__["_unsloth_confidence"], probability, atol = 2e-5, rtol = 0).item()
        with monkeypatch.context() as patch:
            patch.setattr(inference, "_draft_selector", lambda *args: None)
            assert mx.array_equal(selector.select(states, grid, anchors, greedy), stock)
    assert separated
    assert mx.array_equal(inference._top_candidates(logits, 600), mx.argpartition(logits, -600, axis = -1)[..., -600:])
    # The CPU argpartition does not sort, so native methods run there.
    served = len(ran)
    mx.set_default_device(mx.cpu)
    try:
        mx.eval(selector.select(hidden, logits, anchors, greedy), conv.prepare(hidden)[0])
    finally:
        mx.set_default_device(mx.gpu)
    assert len(ran) == served
    monkeypatch.setattr(GroupedDynamicCausalConv, "prepare", lambda self, hidden: ("native", None))
    monkeypatch.setattr(CandidateSelector, "select", lambda self, *args: "native")
    assert conv.prepare(hidden)[0] == "native" and selector.select(hidden, logits, anchors, greedy) == "native"


@pytest.mark.parametrize("bits,dtype", [(4, mx.bfloat16), (8, mx.bfloat16), (4, mx.float16), (8, mx.float16),
                                        (2, mx.bfloat16), (3, mx.float16), (5, mx.bfloat16), (6, mx.float16)])
def test_sparse_draft_head_refines_each_shortlisted_row(monkeypatch, bits, dtype):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, matmul
    readers, lane_qmm = [], matmul.lane_qmm
    monkeypatch.setattr(matmul, "lane_qmm", lambda *args, **kwargs: readers.append(kwargs["reader"]) or lane_qmm(*args, **kwargs))
    for group_size, N in itertools.product((32, 64, 128), (8200, 8224, 16416)):
        K = 256
        head = nn.QuantizedLinear(K, N, bias = False, group_size = group_size, bits = bits).eval()
        head.set_dtype(dtype)
        weight = mx.dequantize(head.weight, head.scales.astype(mx.float32), head.biases.astype(mx.float32), group_size = group_size, bits = bits)
        shape = inference._sparse_head_shape(head)
        hidden = mx.random.normal((2, 3, K), key = mx.random.key(17)).astype(dtype)
        fixed_ids = mx.broadcast_to(mx.array([0, N - 1, 7, 7], dtype = mx.uint32), (6, 4))
        for sign in (-1, 1):
            changed = mx.concatenate([hidden[:1], hidden[1:] * sign], axis = 0)
            ids, values = inference._sparse_head_candidates(head, changed, shape)
            flat = changed.reshape(-1, K)
            fixed_values = matmul._lane_indexed(flat, head.weight, head.scales, head.biases, fixed_ids, group_size, bits)
            ids, values = mx.concatenate([ids, fixed_ids], axis = 1), mx.concatenate([values, fixed_values], axis = 1)
            expected = mx.sum(flat[:, None].astype(mx.float32) * weight[ids].astype(mx.float32), axis = -1)
            magnitude = mx.sum(mx.abs(flat[:, None].astype(mx.float32) * weight[ids].astype(mx.float32)), axis = -1)
            assert values.dtype == dtype and mx.all(ids < N)
            assert mx.all(mx.abs(values.astype(mx.float32) - expected) <= mx.finfo(dtype).eps * mx.abs(expected) + 2e-5 * magnitude)
            reversed_values = matmul._lane_indexed(flat[::-1], head.weight, head.scales, head.biases, ids[::-1, ::-1], group_size, bits)
            assert mx.array_equal(reversed_values.view(mx.uint16), values[::-1, ::-1].view(mx.uint16))
        changed = mx.concatenate([hidden[:1], mx.concatenate([hidden[1:, :, :K // 2], -hidden[1:, :, K // 2:]], axis = -1)])
        before_ids, before_values = inference._sparse_head_candidates(head, hidden, shape)
        after_ids, after_values = inference._sparse_head_candidates(head, changed, shape)
        assert mx.array_equal(before_ids, after_ids) and mx.array_equal(before_values[:3], after_values[:3])
        assert not mx.array_equal(before_values[3:], after_values[3:])
    assert set(readers) == {matmul.lane_shortlist_reader(6, bits)}
    assert inference._sparse_head_candidates(head, hidden[:, :1], shape) and readers[-1] == matmul.lane_shortlist_reader(2, bits)


def test_draft_mlp_shares_sums_in_the_lane_kernels_order(monkeypatch):
    from functools import partial
    from unsloth_zoo.mlx import matmul, nax

    monkeypatch.setattr(nax, "nax_available", lambda: False)
    N, K = 64, 512
    weights = mx.quantize(mx.random.normal((N, K), key = mx.random.key(84)).astype(mx.bfloat16), group_size = 64, bits = 4)
    # Magnitudes spread over 2^20 make a group's fp32 sum depend on addition order.
    spread = 2.0 ** mx.random.randint(-10, 11, (16, K), key = mx.random.key(83))
    x = (mx.random.normal((16, K), key = mx.random.key(82)) * spread).astype(mx.bfloat16)
    launch = partial(matmul._lane_simd_launch, 16, (N,), K, 64, 4, mx.bfloat16, mx.float32, K // 64, None)
    own = launch()(inputs = [x, *weights])[0]
    paired, in_order = (launch(input_sums = True)(inputs = [x, *weights, matmul._lane_sums_launch(
        16, K, 64, mx.bfloat16, paired = order)(inputs = [x])[0]])[0] for order in (True, False))
    assert mx.array_equal(paired, own) and not mx.array_equal(in_order, own)


@pytest.mark.parametrize("bits", [None, 4, 5, 6, 8])
def test_draft_mlp_shares_affine_input_sums(monkeypatch, bits):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, matmul, nax

    if bits == 4 and not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    monkeypatch.setenv("UNSLOTH_MLX_LANE_QMM", "1")
    mlp = nn.Module()
    mlp.gate = nn.Linear(128, 512, bias = False)
    mlp.up = nn.Linear(128, 512, bias = False)
    if bits is not None:
        nn.quantize(mlp, group_size = 64, bits = bits)
    mlp.set_dtype(mx.bfloat16)
    mlp.eval()
    inference.lane_drafter_projections(mlp)
    inputs = mx.random.normal((1, 16, 128), key = mx.random.key(82)).astype(mx.bfloat16)
    apply = lambda x: (mlp.gate(x), mlp.up(x))
    expected = apply(inputs)
    mx.eval(expected)
    sums, products = [], []
    original_sums, original_product = matmul._lane_sums_launch, matmul._lane_simd_launch

    def count_sums(*args, **kwargs):
        sums.append(args[0])
        return original_sums(*args, **kwargs)

    def count_product(*args, **kwargs):
        if kwargs.get("input_sums"):
            products.append(args[0])
        return original_product(*args, **kwargs)

    monkeypatch.setattr(matmul, "_lane_sums_launch", count_sums)
    monkeypatch.setattr(matmul, "_lane_simd_launch", count_product)
    for source in (inputs, -inputs):
        expected = apply(source)
        with inference.native_lane_projections():
            mx.eval(inference._draft_mlp(apply, source))
        assert not sums and not products
        actual = inference._draft_mlp(apply, source)
        for a, b in zip(actual, expected):
            assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16))
        assert sums == ([16] if bits == 4 else [])
        assert products == ([16, 16] if bits == 4 else [])
        sums.clear()
        products.clear()
        mx.eval(apply(source))
        assert not sums and not products


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
def test_grouped_draft_head_rescore_matches_each_candidate(bits):
    from unsloth_zoo.mlx import matmul

    weights = mx.random.normal((64, 128), key = mx.random.key(101)).astype(mx.bfloat16)
    rows = mx.random.normal((3, 128), key = mx.random.key(103)).astype(mx.bfloat16)
    arrays = mx.quantize(weights, group_size = 64, bits = bits)
    ids = ((mx.arange(33).reshape(3, 11) * 19) % 64).astype(mx.uint32)
    expected = matmul._lane_indexed(rows, *arrays, ids, 64, bits)
    assert mx.array_equal(matmul._lane_indexed(rows, *arrays, ids, 64, bits, simdgroups = 4).view(mx.uint16),
                          expected.view(mx.uint16))
    assert mx.array_equal(matmul._lane_indexed(rows[::-1], *arrays, ids[::-1, ::-1], 64, bits,
                                              simdgroups = 4).view(mx.uint16), expected[::-1, ::-1].view(mx.uint16))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_radix_shortlist_keeps_the_top_columns_and_the_lowest_tied_ones(dtype):
    from unsloth_zoo.mlx import matmul
    for N in (520, 8192, 8200, 16400, 70000):
        base = mx.random.normal((7, N), key = mx.random.key(N)).astype(dtype)
        signed_zeros = mx.where(mx.arange(N)[None] % 2 == 0, mx.array(0.0, dtype = dtype), mx.array(-0.0, dtype = dtype))
        rows = [base, mx.round(base * 2) / 2, mx.zeros_like(base), mx.where(mx.arange(N)[None] % 11 == 0, -float("inf"), base),
                mx.broadcast_to(mx.where(mx.arange(N)[None] < 100, mx.array(1.0, dtype = dtype), signed_zeros), base.shape),
                mx.where(mx.arange(N)[None] % 5 == 0, mx.array(float("nan"), dtype = dtype), base),
                mx.where(mx.arange(N)[None] % 7 == 0, mx.array(float("nan"), dtype = dtype),
                         mx.where(mx.arange(N)[None] % 3 == 0, -float("inf"), base)),
                mx.where(mx.arange(N)[None] % 10 == 0, base, mx.array(float("nan"), dtype = dtype)),
                mx.where(mx.arange(N)[None] // 32 % 2 == 0, mx.array(1.0, dtype = dtype), base)]
        for values in rows:
            shards = -(-N // matmul._SHORTLIST_CHUNK)
            histogram = matmul._shortlist_histogram(False)(
                inputs = [values], template = [("T", dtype), ("CHUNK", matmul._SHORTLIST_CHUNK), ("K_SELECT", 512)],
                grid = (256 * shards, 7, 1), threadgroup = (256, 1, 1), output_shapes = [(7, shards, 256)], output_dtypes = [mx.uint32])[0]
            assert (histogram.sum(axis = (1, 2)) == N).all()
            got = matmul.radix_shortlist(values)
            by_value = mx.argsort(-mx.where(mx.isnan(values), -float("inf"), values).astype(mx.float32), axis = -1)
            nan_last = mx.argsort(mx.take_along_axis(mx.isnan(values), by_value, axis = -1).astype(mx.int32), axis = -1)
            order = mx.take_along_axis(by_value, nan_last, axis = -1)[:, :512]
            assert got.dtype == mx.uint32 and got.shape == (7, 512)
            assert mx.array_equal(got, mx.sort(order, axis = -1).astype(mx.uint32))


def test_sparse_draft_head_shortlists_from_the_blocks_a_reply_has_seen(monkeypatch):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, matmul
    monkeypatch.setattr(inference, "_HEAD_SCAN_BLOCK", 1024)
    monkeypatch.setattr(inference, "_HEAD_SCAN_BASE", 2048)
    N, K = 8224, 256
    head = nn.QuantizedLinear(K, N, bias = False, group_size = 64, bits = 4).eval()
    head.set_dtype(mx.float16)
    shape = inference._sparse_head_shape(head)
    weight = mx.dequantize(head.weight, head.scales.astype(mx.float32), head.biases.astype(mx.float32), group_size = 64, bits = 4)
    hidden = mx.concatenate([mx.random.normal((1, 2, K), key = mx.random.key(3)), weight[mx.array([[5000, 3100]])]], axis = 1).astype(mx.float16)
    coarse = lambda: matmul.lane_qmm(hidden[0], head.weight, head.scales, head.biases, 64, 4, groups = 2, reader = matmul.lane_shortlist_reader(4, 4))
    scan = inference._HeadScan(N, [7, 3100])
    for blocks in ({3, 8}, {3, 4, 8}):   # the last block is always read
        ids, values = inference._sparse_head_candidates(head, hidden, shape, scan)
        scanned = mx.array([i for i in range(N) if i < 2048 or i // 1024 in blocks])
        assert scan.blocks == blocks and mx.array_equal(ids, scanned[matmul.radix_shortlist(coarse()[:, scanned])])
        assert mx.array_equal(values, matmul._lane_indexed(hidden[0], head.weight, head.scales, head.biases, ids, 64, 4))
        assert mx.any(ids[2] == 5000).item() == (4 in blocks) and mx.any(ids[3] == 3100).item()
        scan.note([5000, N + 2000])
    for name in ("scales", "biases"):
        head[name] = -head[name]
        assert mx.array_equal(inference._sparse_head_candidates(head, hidden, shape, scan)[0], scanned[matmul.radix_shortlist(coarse()[:, scanned])])
    scan.note([5200, 6200])   # past three quarters of the head
    full = inference._sparse_head_candidates(head, hidden, shape)
    assert scan.runs(head) is None and mx.array_equal(inference._sparse_head_candidates(head, hidden, shape, scan)[0], full[0])
    assert mx.array_equal(inference._sparse_head_candidates(head, hidden, shape, inference._HeadScan(N + 8))[0], full[0])


def test_context_rows_pass_their_reply_tokens_to_the_head_scan():
    import mlx.nn as nn
    from unsloth_zoo.mlx.speculative import ContextDrafter, SizedTreeBudget
    seen, scans, taken = [], [], []
    class Scan:
        def __init__(self, tokens):
            self.tokens = list(tokens)
        def note(self, tokens):
            self.tokens += tokens
    class Draft:
        def head_scan(self, tokens):
            scans.append(Scan(tokens))
            return scans[-1]
        def __call__(self, *args, scan = None):
            seen.append(scan)
            return mx.zeros((1, 7), mx.int32)
        def tree(self, *args):
            seen.append(args[-3])
            taken.append(args[-2:])
            return SimpleNamespace(tokens = mx.zeros(1))
    class Head(nn.Module):
        def bind(self, target):
            pass
        def draft_block(self, *args):
            seen.append(args)
            return mx.zeros((1, 7), mx.int32)
        def make_cache(self):
            return []
    model = Head()
    model.config = SimpleNamespace(block_size = 8, target_layer_ids = [0])
    drafter, hidden = ContextDrafter(model, nn.Module()), mx.zeros((1, 2, 4))
    plain, _ = drafter.start([1, 2], hidden, 3)
    drafter._block(plain, 7)
    assert plain.scan is None and len(seen[0]) == 6
    drafter._draft = Draft()
    row, _ = drafter.start([1, 2], hidden, 3)
    drafter.push(row, [4, 5], hidden[0])
    assert row.scan is scans[0] and row.scan.tokens == [1, 2, 3, 4, 5]
    drafter._block(row, 7)
    drafter.push(row, [6], hidden[0, :1])
    drafter.tree(row, 8)
    row.tree_rows = 8
    drafter.push(row, [7], hidden[0, :1])
    drafter.sized_trees = True
    drafter.tree_budget = SizedTreeBudget({8: 1.0})
    drafter.tree_budget.sampled = SizedTreeBudget({8: 1.0})
    drafter.tree_budget.calibration = SimpleNamespace(parameters = "fit")
    drafter.tree_budget.sampled.calibration = SimpleNamespace(parameters = "sampled")
    drafter.prefetch([row])
    row.tree_sampling = (1, 2.0)
    drafter.predraft_rows = 8
    for row.tree_rows in (8, 0):
        row.prefetched_tree = None
        assert drafter.predraft(row, hidden[0], mx.array(1), mx.array(5))
    assert seen[1:] == [row.scan] * 5 and row.scan.tokens == [1, 2, 3, 4, 5, 6, 7]
    assert taken == [(False, None), (True, "fit"), (True, "sampled")]


def test_sparse_draft_selection_preserves_canonical_ties_and_call_ownership():
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import CandidateSelector
    from unsloth_zoo.mlx import inference
    mx.random.seed(11)
    selector = CandidateSelector(SimpleNamespace(vocab_size = 1024, hidden_size = 16, selector_rank = 8, selector_top_k = 8))
    selector.set_dtype(mx.bfloat16)
    # Training mode, so the compiled walk serves; key 163 makes near-tied edges that FP32 sums draft apart from stock.
    hidden = mx.random.normal((2, 3, 16), key = mx.random.key(163)).astype(mx.bfloat16)
    ids = (mx.arange(512)[None] + mx.arange(6)[:, None] * 71) % 1024
    values = (mx.arange(512)[None] % 7 + mx.arange(6)[:, None] % 3).astype(mx.bfloat16)
    anchors, greedy = mx.array([3, 7]), lambda logits: mx.argmax(logits, axis = -1)
    def dense(candidate_ids, scores):
        logits = mx.put_along_axis(mx.full((6, 1024), -float("inf"), mx.bfloat16), candidate_ids, scores * 1.25, axis = -1)
        return CandidateSelector.select(selector, hidden, logits.reshape(2, 3, 1024), anchors, greedy)
    for k in (1, 8, 512):
        selector.top_k = k
        first = inference._sparse_candidate_walk(selector, hidden, anchors, ids, values, 1.25)
        second = inference._sparse_candidate_walk(selector, hidden, anchors, (ids + 17) % 1024, -values, 1.25)
        reverse = inference._sparse_candidate_walk(selector, hidden, anchors, ids[:, ::-1], values[:, ::-1], 1.25)
        assert mx.array_equal(first, dense(ids, values)) and mx.array_equal(reverse, first)
        order = mx.argsort(ids, axis = -1)
        ascending = lambda: inference._sparse_candidate_walk(selector, hidden, anchors, mx.take_along_axis(ids, order, axis = -1),
                                                             mx.take_along_axis(values, order, axis = -1), 1.25, ascending = True)
        assert mx.array_equal(ascending(), first)
        assert mx.array_equal(second, dense((ids + 17) % 1024, -values))
        selector.__dict__["_unsloth_wants_confidence"] = True
        assert mx.array_equal(inference._sparse_candidate_walk(selector, hidden, anchors, ids, values, 1.25), first)
        confidence = selector.__dict__.pop("_unsloth_confidence")
        assert mx.array_equal(ascending(), first) and mx.array_equal(selector.__dict__.pop("_unsloth_confidence"), confidence)
        del selector.__dict__["_unsloth_wants_confidence"]
        assert confidence.shape == (2, 3) and bool(mx.all((confidence > 0) & (confidence <= 1)))


def test_top_candidates_chunks_non_divisible_vocabularies_bit_for_bit(monkeypatch):
    from unsloth_zoo.mlx import inference
    widths, argpartition = [], mx.argpartition
    monkeypatch.setattr(mx, "argpartition", lambda x, *a, **kw: widths.append(x.shape[-1]) or argpartition(x, *a, **kw))
    for n, k in ((202048, 16), (1030, 16), (1040, 16)):
        base = mx.random.normal((2, 3, n), key = mx.random.key(n)).astype(mx.bfloat16)
        ties = (mx.round(base * 2) / 2).astype(mx.bfloat16)
        tail_wins = mx.concatenate([mx.full((2, 3, n - 5), -1.0, mx.bfloat16), mx.full((2, 3, 5), 10.0, mx.bfloat16)], axis = -1)
        signed = mx.where(mx.arange(n) % 2 == 0, mx.array(0.0, mx.bfloat16), mx.array(-0.0, mx.bfloat16))
        neg_inf = mx.where(mx.arange(n) == n - 2, mx.array(5.0, mx.bfloat16), mx.array(-float("inf"), mx.bfloat16))
        with_nan = mx.where(mx.arange(n) % 997 == 0, mx.array(float("nan"), mx.bfloat16), base)
        for logits in (base, ties, tail_wins, mx.broadcast_to(signed, base.shape), mx.broadcast_to(neg_inf, base.shape), with_nan):
            widths.clear()
            got = inference._top_candidates(logits, k)
            expected = argpartition(logits, -k, axis = -1)[..., -k:]
            assert mx.array_equal(got, expected) and got.dtype == expected.dtype
            assert widths and max(widths) < n


def test_sparse_drafter_engages_and_matches_stock_draft_block(monkeypatch):
    import mlx.nn as nn
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
    from unsloth_zoo.mlx import inference, matmul
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    N, K = 8224, 256
    extra = {"layer_types": ["sliding_attention", "sliding_attention"], "sliding_window": 8} if hasattr(DFlash2DraftModel, "_window_context") else {}
    config = DFlash2Config(hidden_size = K, intermediate_size = K, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64, vocab_size = N,
        block_size = 5, mask_token_id = 0, target_layer_ids = [0], num_target_layers = 1,
        conv_kernel_size = 3, conv_group_size = 64, selector_rank = 16, selector_top_k = 16, **extra)
    model = DFlash2DraftModel(config).eval()
    model.set_dtype(mx.bfloat16)
    w = mx.concatenate([mx.random.normal((N, K // 2), key = mx.random.key(1)) * 2.0,
                        mx.random.normal((N, K // 2), key = mx.random.key(2)) * 0.05], axis = -1).astype(mx.bfloat16)
    head = nn.QuantizedLinear(K, N, bias = False, group_size = 64, bits = 6).eval()
    head.weight, head.scales, head.biases = mx.quantize(w, 64, 6)
    model.embed_tokens, model.lm_head = nn.Embedding(N, K), head
    model.embed_tokens.set_dtype(mx.bfloat16)
    reference = copy.deepcopy(model)
    target = nn.Module()
    target.lm_head = head
    assert inference.fused_drafter_ops(model) > 0 and inference.fused_drafter_ops(reference) > 0
    sparse = inference.sparse_drafter(model, target, model.draft_block)
    assert isinstance(sparse, inference._SparseDrafter)
    model.candidate_selector.__dict__["_unsloth_wants_confidence"] = True
    reference.candidate_selector.__dict__["_unsloth_wants_confidence"] = True
    greedy = lambda logits: mx.argmax(logits, axis = -1)
    for rows, batch in ((4, 2), (12, 1)):
        hidden = mx.random.normal((batch, rows, K), key = mx.random.key(rows + batch)).astype(mx.bfloat16)
        anchors = mx.array([3, 7][:batch], mx.int32)
        c_sparse, c_ref = model.make_cache(), reference.make_cache()
        calls_before = sparse.sparse_calls
        got = sparse(anchors, hidden, c_sparse, 5, greedy, mx.int32)
        got_conf = model.candidate_selector.__dict__.pop("_unsloth_confidence")
        expected = reference.draft_block(anchors, hidden, c_ref, 5, greedy, mx.int32)
        exp_conf = reference.candidate_selector.__dict__.pop("_unsloth_confidence")
        assert sparse.sparse_calls == calls_before + 1
        assert mx.array_equal(got, expected) and mx.allclose(got_conf, exp_conf, rtol = 2e-2, atol = 2e-2)
        assert [c.offset for c in c_sparse] == [c.offset for c in c_ref]
    if hasattr(DFlash2DraftModel, "_window_context"):
        hidden = mx.random.normal((1, 12, K), key = mx.random.key(29)).astype(mx.bfloat16)
        seen_ctx, native_hidden = [], model._hidden
        monkeypatch.setattr(model, "_hidden", lambda x, h, c: seen_ctx.append(h.shape[1]) or native_hidden(x, h, c))
        sparse.hidden = model._hidden
        c_call, c_tree, c_fallback = model.make_cache(), model.make_cache(), model.make_cache()
        sparse(3, hidden, c_call, 5, greedy, mx.int32)
        tree = sparse.tree(3, hidden, c_tree, 5, 4)
        assert seen_ctx == [7, 7] and [c.offset for c in c_call] == [12, 12] and [c.offset for c in c_tree] == [12, 12]
        assert tree.tokens.size == 4
        before_ineligible = sparse.sparse_calls
        sampler = SimpleNamespace(sample_proposal = greedy)
        sparse(3, hidden, c_fallback, 5, sampler, mx.int32)
        assert sparse.sparse_calls == before_ineligible and [c.offset for c in c_fallback] == [12, 12]
        override_calls = []
        with monkeypatch.context() as patch:
            patch.setattr(model, "_window_context", lambda h, c: override_calls.append(h.shape[1]) or DFlash2DraftModel._window_context(model, h, c))
            before = sparse.sparse_calls
            sparse(3, hidden, model.make_cache(), 5, greedy, mx.int32)
            assert sparse.sparse_calls == before and override_calls == [12]
    with monkeypatch.context() as patch:
        patch.setattr(DFlash2DraftModel, "draft_block", lambda self, *args, **kwargs: mx.zeros((1, 4), mx.int32))
        assert inference.sparse_drafter(model, target, model.draft_block) == model.draft_block


def test_a_sixteen_row_draft_shares_mlp_sums_and_groups_its_rescore(monkeypatch):
    import mlx.nn as nn
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
    from unsloth_zoo.mlx import inference, matmul, nax
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    monkeypatch.setenv("UNSLOTH_MLX_LANE_QMM", "1")
    N, K, layers = 8224, 256, 2
    extra = {"layer_types": ["full_attention"] * layers} if hasattr(DFlash2DraftModel, "_window_context") else {}
    model = DFlash2DraftModel(DFlash2Config(hidden_size = K, intermediate_size = 512, num_hidden_layers = layers,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64, vocab_size = N, block_size = 16,
        mask_token_id = 0, target_layer_ids = [0], num_target_layers = 1, conv_kernel_size = 3, conv_group_size = 64,
        selector_rank = 16, selector_top_k = 16, **extra))
    for layer in model.layers:
        nn.quantize(layer.mlp, group_size = 64, bits = 4)
    model.set_dtype(mx.bfloat16)
    model.embed_tokens = nn.Embedding(N, K)
    model.embed_tokens.set_dtype(mx.bfloat16)
    model.lm_head = nn.QuantizedLinear(K, N, bias = False, group_size = 64, bits = 6)
    model.lm_head.set_dtype(mx.bfloat16)
    model.eval()
    target = nn.Module()
    target.lm_head = model.lm_head
    assert (inference.fused_drafter_ops(model) and inference.fused_drafter_layers(model) == layers
            and inference.lane_drafter_projections(model))
    sparse = inference.sparse_drafter(model, target, model.draft_block)
    assert isinstance(sparse, inference._SparseDrafter)
    sums, groups, launch_sums, indexed = [], [], matmul._lane_sums_launch, matmul._lane_indexed
    monkeypatch.setattr(matmul, "_lane_sums_launch", lambda *a, **kw: sums.append(a[0]) or launch_sums(*a, **kw))
    monkeypatch.setattr(matmul, "_lane_indexed",
                        lambda *a, **kw: groups.append((a[0].shape[0], kw["simdgroups"])) or indexed(*a, **kw))
    greedy = lambda logits: mx.argmax(logits, axis = -1)
    hidden = mx.random.normal((1, 4, K), key = mx.random.key(5)).astype(mx.bfloat16)
    for block, shared, grouped in ((16, [16] * layers, 4), (8, [], 1)):
        mx.eval(sparse(mx.array([3], mx.int32), hidden, model.make_cache(), block, greedy, mx.int32))
        assert sums == shared and [count for _, count in groups] == [grouped], (block, sums, groups)
        sums.clear()
        groups.clear()


def test_head_scan_gates_row_skipping_on_measured_miss_budget(qwen_4bit, monkeypatch):
    import gc, math, weakref
    from contextlib import ExitStack
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, matmul, speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams, _SpeculativeBatchSession
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    monkeypatch.setattr(inference, "_HEAD_SCAN_BLOCK", 1024)
    monkeypatch.setattr(inference, "_HEAD_SCAN_BASE", 2048)
    N, K = 8224, 256
    head = nn.QuantizedLinear(K, N, bias = False, group_size = 64, bits = 6).eval()
    head.set_dtype(mx.bfloat16)
    cold = inference._HeadScan(N, [1, 2, 3, 8200], miss_budget = 0.0)
    assert cold.runs(head) is None and cold.packed_spans() is None
    cold.miss_budget = 0.02
    assert cold.runs(head) is not None and cold.packed_spans() is not None
    scan = inference._HeadScan(N, [1] * 19 + [3100], miss_budget = 0.08)
    assert scan.runs(head) is None and scan.packed_spans() is None
    scan.note([-1, N, N + 500] * 10)
    assert scan.runs(head) is None
    scan.note([3105])
    assert scan.runs(head) is not None and scan.packed_spans() is not None
    draft = inference._SparseDrafter.__new__(inference._SparseDrafter)
    draft.head = head
    draft.model = SimpleNamespace(config = SimpleNamespace(block_size = 5))
    draft._head_seconds = []
    first = draft.head_seconds()
    assert isinstance(first, float) and first > 0
    with monkeypatch.context() as patch:
        patch.setattr(inference, "_sparse_head_candidates", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("retimed")))
        assert draft.head_seconds() == first
    record = S.DraftController(max_depth = 3).head_misses
    assert draft.head_scan([1], record)._past is record
    def expected_budget(eng, head_s):
        lost, prob = 0.0, 1.0
        for k, ema in enumerate(eng.controller.draft_acceptance, 1):
            prob *= ema.value
            lost += k * prob
        return head_s / (lost * eng.token_wall_cost.value)
    calibrations = []
    fake_draft = SimpleNamespace(head_seconds = lambda retime: calibrations.append(1) or first)
    controller = S.DraftController(max_depth = 3)
    for ema, p in zip(controller.draft_acceptance, (0.5, 0.5, 0.5)):
        ema.value, ema.count = p, 5
    engine = S.SpeculativeEngine.__new__(S.SpeculativeEngine)
    engine.controller, engine.drafter, engine._rows, engine.token_wall_cost = controller, SimpleNamespace(_draft = fake_draft), [], S._Ema()
    assert engine._scan_miss_budget(cold) == 0.0 and not calibrations
    engine.token_wall_cost = S._Ema(0.02, 3)
    full_scan = inference._HeadScan(N, [3100, 4100, 5100, 6100, 7100])
    assert not full_scan.below_coverage_cap() and engine._scan_miss_budget(full_scan) is None and not calibrations
    finished_row = SimpleNamespace(finished = True, draft = SimpleNamespace(scan = cold))
    engine._rows = [finished_row]
    engine._update_scan_budget()
    assert not calibrations
    assert math.isclose(engine._scan_miss_budget(cold), expected_budget(engine, first), rel_tol = 1e-9)
    assert calibrations == [1]
    engine.token_wall_cost = S._Ema(0.04, 3)
    assert math.isclose(engine._scan_miss_budget(cold), expected_budget(engine, first), rel_tol = 1e-9)
    model, ids, _ = qwen_4bit
    def attach_scan(drafter, *, on_head = None, seed = None):
        orig_draft = drafter._draft
        def wrapped(*a, **kw):
            return orig_draft(*a, **kw)
        if hasattr(orig_draft, "tree"):
            wrapped.tree = orig_draft.tree
        base_tokens = [1, 2, 3, 8200] if seed is None else list(seed)
        wrapped.head_scan = lambda tokens, past = None: inference._HeadScan(N, base_tokens, past = past)
        wrapped.head_seconds = lambda retime: (on_head() if on_head is not None else first)
        drafter._draft = wrapped
        return drafter
    def add_row(eng, drafter, prompt_idx = 0, uid = 0, **kw):
        c, tok, h = _prefill(model.language_model, ids[prompt_idx][:16], SamplingParams(), (), drafter)
        eng.add(S.EngineRow(cache = c, pending = tok, prompt = ids[prompt_idx][:16], sampling = SamplingParams(), max_tokens = 24, hidden = h, uid = uid, **kw))
    def assert_close_collects(holder):
        eng = holder.pop()
        sess = _SpeculativeBatchSession.__new__(_SpeculativeBatchSession)
        sess.engine, sess._held, sess._pending, sess._drawn, sess._stack = eng, None, {}, {}, ExitStack()
        refs = weakref.ref(eng), weakref.ref(eng._cache[0])
        del eng
        sess.close()
        gc.collect()
        assert refs[0]() is None and refs[1]() is None
    drafter1 = attach_scan(S._built(S.ContextDrafter, _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2"), model.language_model))
    seen_cold, orig_push = [], drafter1.push
    with monkeypatch.context() as patch:
        patch.setattr(drafter1, "push", lambda row, tokens, hidden: seen_cold.append((row.scan.miss_budget, row.scan.runs(head))) or orig_push(row, tokens, hidden))
        shared_ctrl = _script(("draft", 3), ("draft", 3), ("draft", 3), ("draft", 3))
        eng1 = S.SpeculativeEngine(model, shared_ctrl, drafter1)
        add_row(eng1, drafter1)
        assert seen_cold == [(0.0, None)] and eng1._rows[0].draft.scan.miss_budget == 0.0
        first_step_tokens = []
        for _ in range(4):
            outs = list(eng1.step())
            if not first_step_tokens and outs:
                first_step_tokens = list(outs[0].tokens)
            if eng1.token_wall_cost.value is not None:
                break
        assert eng1.token_wall_cost.value is not None and eng1.token_wall_cost.value > 0
        assert math.isclose(eng1._rows[0].draft.scan.miss_budget, expected_budget(eng1, first), rel_tol = 1e-9)
        assert eng1._rows[0].draft.scan.runs(head) is not None and eng1._rows[0].draft.scan._past is shared_ctrl.head_misses
        eng1_before = eng1.token_wall_cost.value
        eng_fresh = S.SpeculativeEngine(model, shared_ctrl, drafter1)
        assert eng_fresh.token_wall_cost.value is None and eng_fresh._scan_miss_budget(cold) == 0.0
        add_row(eng_fresh, drafter1)
        assert eng_fresh.token_wall_cost.value is None and eng_fresh._rows[0].draft.scan.miss_budget == 0.0 and eng_fresh._rows[0].draft.scan.runs(head) is None
        assert eng1.token_wall_cost.value == eng1_before
        del eng_fresh
        h1 = [eng1]; del eng1
        assert_close_collects(h1)
    finish_cals = []
    with monkeypatch.context() as patch:
        patch.setattr(drafter1._draft, "head_seconds", lambda retime: finish_cals.append(1) or first)
        eng_fin = S.SpeculativeEngine(model, _script(("draft", 3), ("draft", 3)), drafter1)
        add_row(eng_fin, drafter1, stop_tokens = frozenset(first_step_tokens))
        gen_fin = eng_fin.step()
        assert next(gen_fin).finished and eng_fin.token_wall_cost.value is not None and not finish_cals
        list(gen_fin)
        assert not eng_fin.rows and eng_fin.token_wall_cost.value is None
    del drafter1, eng_fin
    drafter_plain = S._built(S.ContextDrafter, _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2"), model.language_model)
    eng_plain = S.SpeculativeEngine(model, S.DraftController(max_depth = 3), drafter_plain)
    add_row(eng_plain, drafter_plain)
    hp = [eng_plain]; del eng_plain
    assert_close_collects(hp)
    del drafter_plain
    drafter2 = attach_scan(S._built(S.ContextDrafter, _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2"), model.language_model))
    eng2 = S.SpeculativeEngine(model, _script(("draft", 3), ("draft", 3), ("draft", 3), ("draft", 3)), drafter2)
    for uid in (0, 1):
        add_row(eng2, drafter2, prompt_idx = uid, uid = uid)
    assert all(r.draft.scan.miss_budget == 0.0 for r in eng2._rows)
    clock, work_id = [100.0], [100]
    round_events, orig_round = [(0.50, True), (0.24, False), (0.04, False)], eng2._round
    def timed_round(plan, states):
        dt, bump = round_events.pop(0)
        res = orig_round(plan, states)
        clock[0] += dt
        if bump:
            work_id[0] += 1
        return res
    with monkeypatch.context() as patch:
        patch.setattr(S.time, "perf_counter", lambda: clock[0])
        patch.setattr(inference, "first_use_work", lambda: work_id[0])
        patch.setattr(eng2, "_round", timed_round)
        list(eng2.step())
        assert eng2.token_wall_cost.value is None and all(r.draft.scan.miss_budget == 0.0 for r in eng2._rows)
        outs0 = list(eng2.step())
        c0 = sum(len(o.tokens) for o in outs0)
        assert c0 >= 2 and math.isclose(eng2.token_wall_cost.value, 0.24 / c0, rel_tol = 1e-9)
        clock[0] += 5.0
        outs1 = list(eng2.step())
        c1 = sum(len(o.tokens) for o in outs1)
        assert c1 >= 2 and math.isclose(eng2.token_wall_cost.value, 0.04 / c1, rel_tol = 1e-9)
        want2 = expected_budget(eng2, first)
        assert all(math.isclose(r.draft.scan.miss_budget, want2, rel_tol = 1e-9) and r.draft.scan.runs(head) is not None for r in eng2._rows)
        eng2._step_started = 123.0
        eng2.remove(1)
        assert eng2._step_started is None and eng2.token_wall_cost.value is None and eng2._rows[0].draft.scan.miss_budget == 0.0
        eng2.token_wall_cost, eng2._step_started = S._Ema(0.02, 2), 123.0
        eng2._rows[0].draft.scan.miss_budget = 0.05
        add_row(eng2, drafter2, prompt_idx = 1, uid = 2)
        assert eng2._step_started is None and eng2.token_wall_cost.value is None and all(r.draft.scan.miss_budget == 0.0 for r in eng2._rows)
        for target, attr, msg in ((eng2, "_round", "boom"), (eng2.controller, "plan", "plan-boom")):
            eng2.token_wall_cost = S._Ema(0.02, 2)
            for r in eng2._rows:
                r.draft.scan.miss_budget = 0.05
            with monkeypatch.context() as err_patch:
                err_patch.setattr(target, attr, lambda *a, **kw: (_ for _ in ()).throw(RuntimeError(msg)))
                with pytest.raises(RuntimeError, match = msg):
                    list(eng2.step())
            assert eng2._step_started is None and eng2.token_wall_cost.value is None and all(r.draft.scan.miss_budget == 0.0 for r in eng2._rows)
        def run_plain_pause(history_only, dts, pause_s, expected_s, expected_count):
            eng_p = S.SpeculativeEngine(model, _script(("plain", len(dts))), drafter2)
            add_row(eng_p, drafter2)
            eng_p._rows[0].history_only = history_only
            if not history_only:
                eng_p._rows[0].processors = [lambda h, l: l]
            orig_p, rem = eng_p._plain, list(dts)
            def timed_p(*a, **kw):
                for taken in orig_p(*a, **kw):
                    clock[0] += rem.pop(0)
                    yield taken
            with monkeypatch.context() as p_patch:
                p_patch.setattr(eng_p, "_plain", timed_p)
                g_p = eng_p.step()
                for _ in range(len(dts) - 1):
                    next(g_p)
                assert eng_p._plain_pipelined is history_only and math.isclose(eng_p.token_wall_cost.value, dts[0], rel_tol = 1e-9)
                clock[0] += pause_s
                list(g_p)
                assert eng_p.token_wall_cost.count == expected_count and math.isclose(eng_p.token_wall_cost.value, expected_s, rel_tol = 1e-9)
        run_plain_pause(True, [0.10, 0.10, 0.0002], 0.50, 0.10, 2)
        run_plain_pause(True, [0.10, 0.06], 0.02, 0.08, 2)
        run_plain_pause(False, [0.10, 0.04], 5.0, 0.04, 2)
    del timed_round, run_plain_pause, eng2
    orig_push = orig_round = drafter2 = None   # a live drafter keeps Fast Verify, and so trees, off
    gc.collect()
    assert inference._FAST_VERIFY_PIN not in inference._fast_verify_state(model)
    with _tree_mode(model, monkeypatch):
        _warm_tree_widths(model.language_model, _prefill(model.language_model, ids[0][:16], SamplingParams())[0], ids[1][:6])
        eng3, ref3, commits = _tree_engine(model, monkeypatch, rows = 6, cycle = (("draft", 4), ("draft", 4), ("draft", 4), ("draft", 4)))
        ref3 += _solo(model, ids[0][:16], 24, SamplingParams())
        attach_scan(eng3.drafter, seed = [1, 2, 3, 8200] + [t for t in ref3 if 2048 <= t < N - 1024] * 2)
        add_row(eng3, eng3.drafter)
        assert eng3._rows[0].draft.scan.miss_budget == 0.0 and eng3._rows[0].draft.scan.runs(head) is None
        for _ in range(4):
            list(eng3.step())
            if eng3.token_wall_cost.value is not None:
                break
        assert commits and eng3.token_wall_cost.value is not None and eng3.token_wall_cost.value > 0
        scan3 = eng3._rows[0].draft.scan
        assert math.isclose(scan3.miss_budget, expected_budget(eng3, first), rel_tol = 1e-9)
        assert scan3.runs(head) is not None


def test_a_drafter_head_built_inside_fast_verify_keeps_low_rows_on_the_lane_kernel():
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, matmul
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    (head := nn.QuantizedLinear(256, 64, bias = False)).eval().set_dtype(mx.bfloat16)
    head._unsloth_lane_verify_scopes = 1
    drafter = nn.Module()
    drafter.lm_head = head
    assert inference.lane_drafter_head(drafter, head) and drafter.lm_head is not head
    assert not inference._lane_low(drafter.lm_head, 1) and inference._lane_low(head, 1)


def test_a_quantized_drafter_projects_on_the_lane_kernel_unless_switched_off(qwen, monkeypatch):
    import mlx.nn as nn
    from unsloth_zoo.mlx import generate, inference, matmul, speculative
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    (model, ids), rows, kernel = qwen, [], matmul.lane_qmm
    monkeypatch.setattr(matmul, "lane_qmm", lambda *args, **kwargs: rows.append(len(args[0])) or kernel(*args, **kwargs))
    for switch in ("0", None):
        monkeypatch.setenv("UNSLOTH_MLX_LANE_QMM", switch) if switch else monkeypatch.delenv("UNSLOTH_MLX_LANE_QMM", raising = False)
        rows.clear()
        companion = _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2")
        companion.set_dtype(mx.bfloat16)
        nn.quantize(companion, group_size = 64, bits = 4, class_predicate = lambda _, layer: (
            isinstance(layer, nn.Linear) and layer.weight.shape[-1] % 64 == 0))
        drafter = speculative._built(speculative.ContextDrafter, companion, model.language_model)
        quantized = [m for _, m in drafter.model.named_modules() if isinstance(m, nn.QuantizedLinear)]
        out, drafted, _ = _run(model, ids[:1], 32, _script(("draft", 3), ("draft", 5)), generate.SamplingParams(), drafter = drafter)
        # Drafts only propose, so output is the target's own whichever kernel drafted.
        assert out == [_solo(model, ids[0], 32, generate.SamplingParams())] and all(n for n, _ in drafted.values())
        on = [m for m in quantized if m.__dict__.get("_unsloth_lane_qmm")]
        assert (on, rows) == ([], []) if switch else (on == quantized and type(on[0]).__name__.startswith("_Lane") and rows)
        (head := nn.QuantizedLinear(64, 64, bias = False)).eval().set_dtype(mx.bfloat16)
        drafter.model.lm_head = head
        bound = [inference.lane_drafter_head(drafter.model, head) for _ in range(2)]
        assert (bound, type(drafter.model.lm_head).__name__ != "QuantizedLinear", drafter.model.lm_head.weight is head.weight,
                type(head)) == ([not switch, False], not switch, True, nn.QuantizedLinear)
    x = mx.random.normal((1, 3, on[0].weight.shape[1] * 32 // on[0].bits)).astype(mx.bfloat16)
    monkeypatch.setattr(matmul, "lane_qmm", lambda *args, **kwargs: kernel(*args, **kwargs) * 2)
    assert mx.array_equal(on[0](x).reshape(3, -1), kernel(x.reshape(3, -1), on[0].weight, on[0].scales, on[0].biases, on[0].group_size, on[0].bits) * 2)
    assert not any(k.startswith("_unsloth_lane") for _, m in model.named_modules() for k in m.__dict__)


def test_a_predraft_projects_a_layers_queries_keys_and_values_in_two_launches(qwen, monkeypatch):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, matmul, speculative
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    companion = _tiny_companion(qwen[0], "incoai/Qwen3.8-27B-DFlash2")
    companion.set_dtype(mx.bfloat16)
    nn.quantize(companion, group_size = 64, bits = 4, class_predicate = lambda _, layer: (
        isinstance(layer, nn.Linear) and layer.weight.shape[-1] % 64 == 0))
    drafter = speculative._built(speculative.ContextDrafter, companion, qwen[0].language_model)
    attention, cache = drafter.model.layers[0].self_attn, drafter.model.make_cache()[0]
    K, kv = attention.q_proj.weight.shape[1] * 8, (1, attention.n_kv_heads, 5, attention.head_dim)
    cache.update_and_fetch(*(mx.random.normal(kv, key = mx.random.key(i)).astype(mx.bfloat16) for i in (1, 2)))
    x, context = (mx.random.normal((1, rows, K), key = mx.random.key(rows)).astype(mx.bfloat16) for rows in (4, 3))
    predraft = lambda: attention(x, context, drafter.model.rope, inference.PredraftCache(
        cache, mx.array([True, False, True]), mx.array(cache.offset + 3, mx.int32)))
    launches, qmms = [], matmul.lane_qmms
    monkeypatch.setattr(matmul, "lane_qmms", lambda x, ws, *args: launches.append(len(ws)) or qmms(x, ws, *args))
    with monkeypatch.context() as patch:
        patch.setattr(inference, "_lane_projections", lambda *args: {})
        alone = predraft()
    tensor = matmul.lane_qmms_reader(attention.q_proj.weight.shape[0], K, 64, 4, mx.bfloat16) is not None
    assert mx.array_equal(predraft(), alone).item() and launches == ([2, 3] if tensor else [])
    monkeypatch.setenv("UNSLOTH_MLX_LANE_QMM", "0")
    assert mx.array_equal(predraft(), alone).item() and launches == ([2, 3] if tensor else [])


def test_a_predraft_reads_its_window_in_place_and_attends_as_stock_does(qwen, monkeypatch):
    from unsloth_zoo.mlx import attention as kernels, inference, speculative
    if not kernels.invariant_attention_available():
        pytest.skip("the draft attention kernel needs an Apple GPU")
    companion = _tiny_companion(qwen[0], "incoai/Qwen3.8-27B-DFlash2")
    companion.set_dtype(mx.bfloat16)
    drafter = speculative._built(speculative.ContextDrafter, companion, qwen[0].language_model)
    layer, cache = drafter.model.layers[0].self_attn, drafter.model.make_cache()[0]
    cache.update_and_fetch(*(mx.random.normal((1, layer.n_kv_heads, 300, layer.head_dim), key = mx.random.key(i)).astype(mx.bfloat16) for i in (1, 2)))
    K = drafter.config.hidden_size
    x, context = (mx.random.normal((1, rows, K), key = mx.random.key(rows)).astype(mx.bfloat16) for rows in (4, 3))
    predraft = lambda: layer(x, context, drafter.model.rope, inference.PredraftCache(
        cache, mx.array([True, False, True]), mx.array(cache.offset + 3, mx.int32)))
    assert inference._draft_attention_on()
    read, kernel, concatenate = [], kernels.draft_attention, mx.concatenate
    monkeypatch.setattr(kernels, "draft_attention", lambda q, k, *args: read.append(k.shape[2]) or kernel(q, k, *args))
    got = predraft()
    assert read == [300]
    joined = []
    monkeypatch.setattr(mx, "concatenate", lambda arrays, *args, **kwargs: joined.append(sum(a.shape[2] for a in arrays if a.ndim == 4)) or concatenate(arrays, *args, **kwargs))
    predraft()
    assert all(rows < 300 for rows in joined)
    monkeypatch.undo()
    monkeypatch.setattr(inference, "_draft_attention_on", lambda: False)
    want = predraft()
    assert mx.abs((got - want).astype(mx.float32)).max().item() <= 0.02 * mx.abs(want.astype(mx.float32)).max().item()


def test_a_causal_predraft_reads_its_wrapped_ring_in_place_and_drops_what_its_window_left(qwen, monkeypatch):
    from unsloth_zoo.mlx import attention as kernels, inference, speculative
    if not kernels.invariant_attention_available():
        pytest.skip("the draft attention kernel needs an Apple GPU")
    companion = _tiny_companion(qwen[0], "incoai/Qwen3.8-27B-DFlash2", sliding_window = 64)
    companion.set_dtype(mx.bfloat16)
    drafter = speculative._built(speculative.ContextDrafter, companion, qwen[0].language_model)
    layer, cache = drafter.model.layers[0].self_attn, drafter.model.make_cache()[0]
    layer.is_causal = True   # as a causal export loads; stock's config refuses one built directly
    assert layer.is_sliding
    for i in range(83):   # one row at a time: the ring wraps and its oldest row sits mid-buffer
        cache.update_and_fetch(*(mx.random.normal((1, layer.n_kv_heads, 1, layer.head_dim), key = mx.random.key(2 * i + j)).astype(mx.bfloat16) for j in (0, 1)))
    held, written = cache.keys.shape[2], cache._idx
    assert held == 63 and 0 < written < held
    cache.values[:, :, (written + mx.arange(3)) % held] = 50.0
    cache.values[:, :, (written + 3 + mx.arange(3)) % held] = -50.0
    K = drafter.config.hidden_size
    x, context = (mx.random.normal((1, rows, K), key = mx.random.key(rows)).astype(mx.bfloat16) for rows in (4, 3))
    predraft = lambda: layer(x, context, drafter.model.rope, inference.PredraftCache(
        cache, mx.array([True, False, True]), mx.array(cache.offset + 3, mx.int32)))
    assert inference._draft_causal_attention_on()
    read, kernel, concatenate = [], kernels.draft_causal_attention, mx.concatenate
    monkeypatch.setattr(kernels, "draft_causal_attention", lambda q, k, *args: read.append(k.shape[2]) or kernel(q, k, *args))
    got = predraft()
    with mx.stream(mx.cpu):
        predraft()
    assert read == [held]
    joined = []
    monkeypatch.setattr(mx, "concatenate", lambda arrays, *args, **kwargs: joined.append(sum(a.shape[2] for a in arrays if a.ndim == 4)) or concatenate(arrays, *args, **kwargs))
    predraft()
    assert all(rows < held for rows in joined)
    monkeypatch.undo()
    monkeypatch.setattr(inference, "_draft_causal_attention_on", lambda: False)
    want = predraft()
    assert mx.abs((got - want).astype(mx.float32)).max().item() <= 0.02 * mx.abs(want.astype(mx.float32)).max().item()


@pytest.mark.parametrize("repo", ["z-lab/Qwen3.5-4B-DFlash", "incoai/Qwen3.8-27B-DFlash2", "RadixArk/Qwen3.8-27B-DSpark"])
def test_dflash_family_drafts_from_every_committed_feature_alone_batched_and_through_the_seam(qwen, repo, monkeypatch):
    from unsloth_zoo.mlx import generate, speculative
    (model, ids), ar, SamplingParams = qwen, __import__("mlx_vlm.generate.ar", fromlist = ["ar"]), generate.SamplingParams
    drafter, blocks, rows, sequences = speculative.ContextDrafter(_tiny_companion(model, repo), model.language_model, max_lag = 8), [], [], []
    # Only the lone row mixes in plain windows: batched ones carry batched numerics.
    cases = ((ids[:1], (("draft", 3), ("plain", 9), ("copy", 4), ("draft", 5))), (ids[:2], (("draft", 3), ("copy", 4), ("draft", 5))))
    ahead, predrafted = speculative.ContextDrafter(drafter.model, model.language_model, max_lag = 8), []
    predraft = ahead.predraft
    ahead.predraft = lambda *args: predrafted.append(got := predraft(*args)) or got
    for prompts, script in cases:
        predrafted.clear()
        assert _run(model, prompts, 48, _script(*script), SamplingParams(), drafter = ahead)[0] == [_solo(model, prompt, 48, SamplingParams()) for prompt in prompts]
        assert any(predrafted)
    assert drafter.predraft_rows
    # Predrafts read all verified rows, which stock matmul rounds by row count; checks below are bitwise.
    drafter.predraft_rows = 0
    block, start = drafter._block, drafter.start
    drafter._block = lambda row, depth: blocks.append((row, row.pending, mx.concatenate(row.features), got := block(row, depth))) or got
    drafter.start = lambda prompt, hidden, pending, **kwargs: rows.append((started := start(prompt, hidden, pending, **kwargs))[0]) or started
    for prompts, script in cases:
        out, drafted, _ = _run(model, prompts, 48, _script(*script), SamplingParams(), drafter = drafter)
        assert out == [_solo(model, prompt, 48, SamplingParams()) for prompt in prompts] and all(n for n, _ in drafted.values())
        sequences += [[*prompt, *tokens] for prompt, tokens in zip(prompts, out)]
    [monkeypatch.setattr(ar, name, getattr(ar, name)) for name in ("run_speculative_rounds", "SpeculativePrefill")]
    speculative.install_speculative_seam()
    (draft := speculative.SpeculativeDraft(_script(("draft", 4)), drafter)).prepare(ids[0], SamplingParams())
    step = lambda **kwargs: [*ids[0], *(int(token) for token, _ in ar.generate_step(
        mx.array([ids[0]]), model, None, None, max_tokens = 48, temperature = 0.0, prefill_step_size = 16, **kwargs))]
    sequences.append(step(draft_model = draft, draft_kind = draft.draft_kind))
    # Compare with plain decoding chunked alike: chunking can flip a bf16 near-tie on Metal.
    assert sequences[-1] == step() and start(ids[0], None, 0) == (None, [])
    for row, sequence in zip(rows, sequences, strict = True):
        reference, fed, fresh = drafter.features(model.language_model(mx.array([sequence]), **drafter.capture))[0], 0, drafter.model.make_cache()
        for pending, context, got in [block[1:] for block in blocks if block[0] is row]:
            fed += len(context)
            assert pending == sequence[fed] and (context - reference[fed - len(context) : fed]).abs().mean().item() < 0.5
            assert mx.array_equal(got, drafter.model.draft_block(pending, context[None], fresh, got.shape[-1] + 1, lambda logits: mx.argmax(logits, axis = -1)))
    assert _probe_matches_a_started_row(model, speculative.ContextDrafter(drafter.model, model.language_model, max_lag = 8), ids[0][:40], lambda started: started[0].cache)


@pytest.mark.parametrize("initial_rows", [0, 3])
def test_a_dflash_block_drafted_before_its_acceptance_is_read_drafts_and_caches_as_one_drafted_after(qwen, initial_rows, monkeypatch):
    import random
    from unsloth_zoo.mlx import speculative
    from unsloth_zoo.mlx.speculative import ContextDrafter, ContextRow
    model, _ = qwen
    from unsloth_zoo.mlx import inference
    placed, in_place = [], inference._append_in_place
    monkeypatch.setattr(inference, "_append_in_place", lambda *args: placed.append(got := in_place(*args)) or got)
    # A short window makes rows rotate out; as loaded, projections round each row alike.
    drafter = speculative._built(ContextDrafter, _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2", sliding_window = 24), model.language_model, quantize = True)
    assert drafter.predraft_rows == 23
    mx.random.seed(0)
    size, rng, (ahead, after) = len(drafter.config.target_layer_ids) * drafter.config.hidden_size, random.Random(0), (ContextRow(drafter.model.make_cache()) for _ in range(2))
    if initial_rows:
        for row in (ahead, after):
            drafter.push(row, [5], mx.ones((initial_rows, size)))
        assert not drafter.predraft(ahead, mx.ones((3, size)), mx.array(0), mx.array(7))
        mx.eval(drafter._block(ahead, 1), drafter._block(after, 1))
    for width in (0, 24):
        assert not drafter.predraft(ahead, mx.zeros((width, size)), mx.array(0), mx.array(7))
    for step in range(40):
        width = rng.choice([1, 3, 5, 8])
        count, anchor, hidden = rng.randrange(width), rng.randrange(1000), mx.random.normal((width, size))
        assert drafter.predraft(ahead, hidden, mx.array(count), mx.array(anchor))
        prefetched = ahead.prefetched
        assert not drafter.predraft(ahead, hidden, mx.array(count), mx.array(anchor + 1))
        assert ahead.prefetched is prefetched
        if step % 10 == 9:
            # A host count disagreeing with the device's redrafts the block from pushed rows.
            drafter.discard(ahead)
            count = (count + 1) % width
        drafter.push(ahead, [0] * count + [anchor], hidden[: count + 1])
        drafter.push(after, [0] * count + [anchor], hidden[: count + 1])
        assert ahead.pending == after.pending == anchor
        got, expected = drafter.draft([], [ahead], drafter.max_depth, []), drafter.draft([], [after], drafter.max_depth, [])
        assert mx.array_equal(got, expected), step
        for a, b in zip(ahead.cache, after.cache):
            assert a.offset == b.offset and all(x.shape == y.shape and mx.allclose(x, y, atol = 1e-5).item() for x, y in zip(a.state, b.state))
    assert ahead.cache[0].offset > 24 and any(placed)
    from types import SimpleNamespace
    import sys
    layer = drafter.model.layers[1]
    from mlx_vlm.models.rope_utils import SuScaledRoPE
    for target, attribute, value in ((layer, "self_attn", SimpleNamespace(is_causal = False)), (drafter.model, "rope", SuScaledRoPE.__new__(SuScaledRoPE))):
        with monkeypatch.context() as patch:
            (patch.setitem if attribute in target else patch.setattr)(target, attribute, value)
            assert inference.predraft_attention(drafter.model) == 0
    with monkeypatch.context() as patch:
        patch.setattr(drafter.model, "make_cache", lambda: [object()])
        assert inference.predraft_attention(drafter.model) == 0
    assert inference.predraft_attention(SimpleNamespace(layers = [])) == 0
    with monkeypatch.context() as patch:
        patch.delitem(sys.modules, inference._DFLASH)
        assert inference.predraft_attention(drafter.model) == 23
        parent, _, name = inference._DFLASH.rpartition(".")
        patch.delattr(sys.modules[parent], name)
        assert inference.predraft_attention(drafter.model) == 0
    with monkeypatch.context() as patch:
        patch.setattr(inference, "_resolved_bindings", lambda contract: None)
        assert inference.predraft_attention(drafter.model) == 0
    with monkeypatch.context() as patch:
        for layer in drafter.model.layers:
            patch.setattr(layer.self_attn, "is_sliding", False)
        assert inference.predraft_attention(drafter.model) > 24


def test_a_context_block_projects_only_the_rows_its_sliding_layers_keep(qwen, monkeypatch):
    from unsloth_zoo.mlx import speculative
    from unsloth_zoo.mlx.speculative import ContextDrafter, ContextRow
    model, _ = qwen
    drafter = speculative._built(ContextDrafter, _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2", sliding_window = 24), model.language_model, quantize = True)
    assert drafter.context_rows == 23
    with monkeypatch.context() as patch:
        patch.setattr(drafter.model.layers[1].self_attn, "is_sliding", False)
        assert ContextDrafter(drafter.model, model.language_model).context_rows is None
    hidden = mx.random.normal((40, len(drafter.config.target_layer_ids) * drafter.config.hidden_size), key = mx.random.key(0)).astype(mx.bfloat16)
    projected, fc = [], drafter.model.fc
    monkeypatch.setattr(drafter.model, "fc", lambda x: projected.append(x.shape[1]) or fc(x))
    rows = []
    monkeypatch.setattr(drafter.model, "prefill_context_limit", None, raising = False)   # mlx-vlm 0.8.6 trims the context itself
    for context_rows in (23, None):
        drafter.context_rows, row = context_rows, ContextRow(drafter.model.make_cache())
        drafter.push(row, [5], hidden)
        rows.append((row, drafter.draft([], [row], drafter.max_depth, [])))
    (trimmed, got), (full, expected) = rows
    assert projected == [23, 40] and mx.array_equal(got, expected).item()
    for a, b in zip(trimmed.cache, full.cache):
        assert a.offset == b.offset == 40 and all(mx.allclose(x, y, rtol = 2e-2, atol = 2e-2).item() for x, y in zip(a.state, b.state))


class _KeepsEveryChunk:
    """SpeculativePrefill as mlx-vlm had it before 0.8.6."""

    def __init__(self, draft_kind, drafter):
        self.chunks = []

    def append(self, output):
        self.chunks.append(output.hidden_states)

    def finish(self, output):
        if self.chunks:
            output.hidden_states = [mx.concatenate(parts, axis = 1) for parts in zip(*self.chunks, output.hidden_states)]
        return output


@pytest.mark.parametrize("installed", [True, False])
def test_sliding_draft_prompt_capture(installed):
    from mlx_vlm.speculative.utils import SpeculativePrefill
    from unsloth_zoo.mlx import speculative as S
    context = S.ContextDrafter.__new__(S.ContextDrafter)
    context.model, context.target_language = SimpleNamespace(config = SimpleNamespace(target_layer_ids = [0, 1])), lambda: None
    draft, x = S.SpeculativeDraft(None, context), mx.arange(40).reshape(1, 20, 2)
    batch = S.EngineRow([], 0, range(20))
    draft.prepare(range(20), S.SamplingParams())
    for context.context_rows, context.max_lag, request, last, kept in (
            (8, 8, batch, 19, [7, 8, 8, 8]), (6, 6, batch, 14, [6, 6, 6]), (4, 4, batch, 14, [4, 4, None]), (19, 4, batch, 19, [7, 14, 19, 19]),
            (8, 9, batch, 19, [7, 14, 19, 20]), (None, 8, batch, 19, [7, 14, 19, 20]),
            (8, 9, draft._request, 19, [7, 14, 19, 20]),
            (8, 8, draft._request, 19, [7, 8, 8, 8]), (8, 8, None, 19, [7, 14, 19, 20])):
        draft._request = request
        prefill = S._prompt_tail_prefill(SpeculativePrefill if installed else _KeepsEveryChunk)("dflash", draft)
        held, borders = [], [n for n in (0, 7, 14, 19) if n <= last]
        for part in (x[:, start:end] for start, end in zip(borders, borders[1:])):
            prefill.append(SimpleNamespace(hidden_states = [part, -part]))
            held.append(sum(chunk[0].shape[1] for chunk in prefill.chunks))
        out = prefill.finish(SimpleNamespace(hidden_states = [x[:, last:], -x[:, last:]]))
        rows = out.hidden_states[0].shape[1]
        assert [*held, rows if kept[-1] else None] == kept and rows >= min(context.context_rows or 20, 20)
        assert mx.array_equal(mx.stack(out.hidden_states), mx.stack([x, -x])[:, :, -rows:]).item()
        assert getattr(out, "prompt_rows", 0) == (20 if request is not None and (context.context_rows or 0) >= context.max_lag else 0)
    context.context_rows, context.max_lag, draft._request = 8, 8, S.EngineRow([], 0, range(20))
    full = [x, -x]
    for chunks, last in (([], full), ([], None), ([full], None), ([full], []), ([[]], full), ([full, []], full), ([full, [], full], full)):
        prefill = S._prompt_tail_prefill(SpeculativePrefill if installed else _KeepsEveryChunk)("dflash", draft)
        for chunk in chunks:
            prefill.append(SimpleNamespace(hidden_states = chunk))
        out = prefill.finish(SimpleNamespace(hidden_states = last))
        assert (out.hidden_states, getattr(out, "prompt_rows", 0)) == ((full, 20) if last and not chunks else ([], 0))


def test_a_prefill_that_drops_unread_features_drafts_as_one_that_keeps_them(qwen, monkeypatch):
    import importlib
    from unsloth_zoo.mlx import speculative
    from unsloth_zoo.mlx.speculative import ContextDrafter, EngineRow, SpeculativeDraft, SpeculativeEngine
    (model, ids), ar = qwen, importlib.import_module("mlx_vlm.generate.ar")
    drafter = speculative._built(ContextDrafter, _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2", sliding_window = 24), model.language_model, quantize = True)
    [monkeypatch.setattr(ar, name, getattr(ar, name)) for name in ("run_speculative_rounds", "SpeculativePrefill", "_chunked_prefill_enabled")]
    speculative.install_speculative_seam()

    def drafted(max_lag):
        draft, engine, seen = SpeculativeDraft(_rounds_only(), drafter), SpeculativeEngine(model, _rounds_only(), drafter), []

        def admit(uid, tokens, start = 0, dropped = 0, **options):
            drafter.max_lag = max_lag
            # Media forwards run more positions than the prompt has tokens.
            row, _ = draft.admit(model, EngineRow(None, 0, tokens[dropped:], uid = uid), mx.array([tokens[start:]]), prefill_step_size = 16, **options)
            drafter.max_lag = 16
            engine.add(row)
            state = engine._rows[-1].draft
            seen.append((row.hidden.shape[1], [state.prefetched, *(x for entry in state.cache for x in entry.state)], [entry.offset for entry in state.cache]))
            return row

        text = ids[0][:80]
        admit("text", text)
        admit("short", text[:20])
        admit("media", text, dropped = 5)
        admit("mostly media", text, dropped = 70)
        for uid, end in (("hit", 50), ("hit past the window", 70)):
            first, _ = draft.admit(model, EngineRow(None, 0, text[:35], uid = "prefix"), mx.array([text[:35]]), prefill_step_size = 16)
            admit(uid, text[:end], start = 35, prompt_cache = first.cache, position_ids = mx.broadcast_to(mx.arange(end), (3, 1, end)))
        # Only prompts whose features sit at their tokens' positions serve later ones.
        assert sorted(len(prompt) for _, prompt, *_ in draft._contexts._entries) == [20, 35, 50, 70, 80]
        return seen

    kept, cropped = drafted(1 << 20), drafted(16)
    assert [rows for rows, *_ in kept] == [80, 20, 80, 80, 23, 35] and [rows for rows, *_ in cropped] == [23, 20, 23, 23, 23, 23]
    assert [offsets for *_, offsets in cropped] == [offsets for *_, offsets in kept] == [[n] * 2 for n in (80, 20, 80, 80, 50, 70)]
    for (_, want, _), (_, got, _) in zip(kept, cropped):
        assert all(mx.array_equal(a, b).item() for a, b in zip(want, got, strict = True))


def test_a_context_started_from_its_windows_last_rows_drafts_as_from_the_whole_prompt(qwen):
    from unsloth_zoo.mlx import speculative
    from unsloth_zoo.mlx.speculative import ContextDrafter
    model, _ = qwen
    drafter = speculative._built(ContextDrafter, _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2", sliding_window = 24), model.language_model, quantize = True)
    hidden = mx.random.normal((1, 40, len(drafter.config.target_layer_ids) * drafter.config.hidden_size), key = mx.random.key(0)).astype(mx.bfloat16)
    drafted = []
    for features in (hidden, hidden[:, -drafter.context_rows :]):
        row, _ = drafter.start(list(range(1, 41)), features, 5)
        drafted.append((drafter.draft([], [row], drafter.max_depth, []), [entry.offset for entry in row.cache]))
    (whole, offsets), (resumed, resumed_offsets) = drafted
    assert mx.array_equal(whole, resumed).item() and offsets == resumed_offsets
    row, _ = drafter.start(list(range(1, 41)), hidden[:, -1:], 5)
    assert drafter.draft([], [row], drafter.max_depth, []).shape == whole.shape


def test_predraft_context_rows_append_in_place_and_wrap_once_the_window_fills():
    from mlx_vlm.models.cache import RotatingKVCache
    from unsloth_zoo.mlx import inference
    native, ahead = RotatingKVCache(600), RotatingKVCache(600)
    steps = [(5, 5), (3, 261), (300, 308), (200, 564), (40, 564), (40, 600), (100, 600), (650, 1249), (7, 600), (590, 600)]
    for i, (rows, size) in enumerate(steps):
        keys, values = (mx.random.normal((1, 2, rows, 4), key = mx.random.key(2 * i + j)).astype(mx.bfloat16) for j in range(2))
        native.update_and_fetch(keys, values)
        placed = inference._append_in_place(ahead, keys, values)
        if not placed:
            ahead.update_and_fetch(keys, values)
        assert placed == (0 < i and rows <= 600) and ahead.keys.shape[2] == size and ahead.offset == native.offset
        held = min(ahead.offset, 600)
        for got, want in ((ahead.keys, native.keys), (ahead.values, native.values)):
            assert mx.array_equal(ahead._temporal_order(got)[..., -held:, :], native._temporal_order(want)[..., -held:, :]).item()
        history = inference.PredraftCache(ahead, mx.zeros((0,), mx.bool_), mx.array(0)).history()[0]
        assert history.shape[2] == min(ahead.offset, size)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("width,taps", [(64, 3), (264, 2)])
def test_draft_convolution_reads_strides_and_rounds_before_residual(monkeypatch, dtype, width, taps):
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import _grouped_dynamic_convolve
    from unsloth_zoo.mlx import inference
    hidden = mx.random.normal((4, 9, width * 2), key = mx.random.key(22)).astype(dtype)[::2, 1::2, ::2]
    base = mx.random.normal((2, taps, width * 2), key = mx.random.key(23)).astype(dtype)[1, :, ::2]
    dynamic = mx.random.normal((4, 9, 2, taps, width // 8), key = mx.random.key(24)).astype(dtype)[::2, 1::2, 1]
    residual = mx.random.normal((4, 9, width * 2), key = mx.random.key(25)).astype(dtype)[::2, 1::2, ::2]
    for sign in (None, -1, 1):
        changed = hidden if sign is None else mx.concatenate([hidden[:1], hidden[1:] * sign])
        expected = _grouped_dynamic_convolve(changed, dynamic, base, 8)
        for add in (None, residual):
            actual = inference._draft_convolution(changed, dynamic, base, 8, add)
            assert mx.array_equal(actual.view(mx.uint16), (expected if add is None else residual + expected).view(mx.uint16))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_draft_selector_walks_each_batch_and_position(monkeypatch, dtype):
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import CandidateSelector
    from unsloth_zoo.mlx import inference
    mx.random.seed(26)
    selector = CandidateSelector(SimpleNamespace(hidden_size = 64, vocab_size = 97, selector_rank = 256, selector_top_k = 16)).eval()
    selector.set_dtype(dtype)
    hidden = mx.random.normal((2, 7, 64), key = mx.random.key(26)).astype(dtype)
    candidates = (mx.arange(224).reshape(2, 7, 16) * 17 % 97).astype(mx.uint32)
    unary = mx.random.normal((2, 7, 16), key = mx.random.key(27)).astype(dtype)
    previous = mx.concatenate([mx.broadcast_to(mx.array([3, 29])[:, None, None], (2, 1, 16)), candidates[:, :-1]], axis = 1)
    selector.__dict__["_unsloth_wants_confidence"] = True
    for sign in (-1, 1):
        changed = mx.concatenate([hidden[:1], hidden[1:] * sign])
        expected, confidence = _reference_walk(selector, changed, candidates, unary, previous[:, 0, 0])
        actual = inference._draft_selector(selector, previous, changed, candidates, unary)
        assert actual is not None and mx.array_equal(actual, expected)
        assert mx.allclose(selector.__dict__["_unsloth_confidence"], confidence, atol = 2e-6, rtol = 0)
    tie, zero = mx.random.normal((2, 7, 64), key = mx.random.key(545 if dtype == mx.bfloat16 else 653)).astype(dtype), mx.zeros_like(unary)
    logits = mx.put_along_axis(mx.full((2, 7, 97), -float("inf"), dtype), candidates.astype(mx.int32), zero, axis = -1)
    ordered = mx.argpartition(logits, -16, axis = -1)[..., -16:]
    after = mx.concatenate([previous[:, :1], ordered[:, :-1]], axis = 1)
    fp32 = _reference_walk(selector, tie, ordered, zero, previous[:, 0, 0])[0]
    stock = CandidateSelector.select(selector, tie, logits, previous[:, 0, 0], lambda scores: mx.argmax(scores, axis = -1))
    tables = (selector.predecessor_codebook(after), selector.hidden_projection(tie), selector.successor_codebook(ordered), zero, ordered)
    assert not mx.array_equal(fp32, stock).item()
    assert mx.array_equal(inference._draft_selector(selector, after, tie, ordered, zero), fp32)
    assert mx.array_equal(inference._candidate_walk(*tables), stock)
    selector.predecessor_codebook.weight = mx.zeros_like(selector.predecessor_codebook.weight)
    assert mx.array_equal(inference._draft_selector(selector, previous, hidden, candidates, mx.zeros_like(unary)), candidates[:, :, 0])
    assert mx.allclose(selector.__dict__["_unsloth_confidence"], mx.full((2, 7), 1 / 16))
    ids = mx.arange(18, dtype = mx.uint32).reshape(2, 3, 3)
    scores = mx.array([[[mx.nan, 1, 2], [0, mx.nan, 1], [-1, -1, -2]],
                       [[1, 3, 3], [300, 500, 400], [-mx.inf, -mx.inf, -mx.inf]]], dtype)
    path = inference._draft_selector(selector, previous[:, :3, :3], hidden[:, :3], ids, scores, softcap = 30.0)
    assert path.tolist() == [[0, 5, 6], [10, 13, 15]]
    confidence = selector.__dict__["_unsloth_confidence"]
    assert mx.all(mx.isnan(confidence[0, :2])) and mx.allclose(confidence[1, 1:], mx.full((2,), 1 / 3))
    # Each exp(-17) rounds away after 1.0, but fifteen of them added first contribute five float32 ulps.
    scores = mx.full(unary.shape, -17, dtype)
    scores[0, :, 0], scores[1, :, -1] = 0, 0
    inference._draft_selector(selector, previous, hidden, candidates, scores)
    assert selector.__dict__["_unsloth_confidence"].tolist() == [[1.0] * 7, [1.0 - 5 * 2**-23] * 7]


def _contract_target():
    return 1


def test_only_a_body_no_accepted_contract_matches_is_reported(monkeypatch, caplog):
    import sys
    import types
    from unsloth_zoo.mlx import inference
    module = types.ModuleType("unsloth_contract_target")
    module.body = module.renamed = _contract_target
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(inference, "_CONTRACT_MISSES", set())
    real = inference._ast_fingerprint(_contract_target)
    older, newer = {module.__name__: {"body": "0" * 16}}, {module.__name__: {"renamed": real}}
    with caplog.at_level("WARNING"):
        assert inference._first_resolved((older, newer)) == inference._resolved_bindings(newer)
        assert "differs" not in caplog.text
        assert inference._first_resolved((older, {module.__name__: {"renamed": "0" * 16}})) is None
    assert "unsloth_contract_target.renamed differs" in caplog.text
    assert "unsloth_contract_target.body differs" not in caplog.text


@pytest.mark.parametrize("no_rope_layers", [None, [1]], ids = ["rope", "no_rope_layer"])
def test_draft_layer_folds_convolution_residual_and_keeps_context_cache(monkeypatch, no_rope_layers):
    import copy
    import dataclasses
    import mlx.nn as nn
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
    from unsloth_zoo.mlx import inference, speculative
    extra = {}
    if no_rope_layers is not None:
        if "no_rope_layers" not in {f.name for f in dataclasses.fields(DFlash2Config)}:
            pytest.skip("this mlx-vlm applies rotary on every draft layer")
        extra["no_rope_layers"] = no_rope_layers
    config = DFlash2Config(hidden_size = 128, intermediate_size = 256, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 32, vocab_size = 1024,
        block_size = 8, mask_token_id = 0, target_layer_ids = [0], num_target_layers = 2,
        conv_kernel_size = 3, conv_group_size = 32, selector_rank = 16, selector_top_k = 8, **extra)
    model = DFlash2DraftModel(config).eval()
    model.set_dtype(mx.bfloat16)
    for layer in model.layers:
        for conv in (layer.attention_conv, layer.mlp_conv):
            conv.base_kernel = mx.random.normal(conv.base_kernel.shape).astype(mx.bfloat16)
    reference = copy.deepcopy(model)
    target = nn.Module()
    target.config, target.rollback_speculative_cache = config, lambda *args: None
    target.embed_tokens, target.lm_head = nn.Embedding(1024, 128), nn.QuantizedLinear(128, 1024, bias = False)
    target.eval().set_dtype(mx.bfloat16)
    speculative._built(speculative.ContextDrafter, model, target)
    folds, convolution = [], inference._draft_convolution
    def counted(*args, **kwargs):
        out = convolution(*args, **kwargs)
        if len(args) == 5 and out is not None: folds.append(args[-1].shape)
        return out
    monkeypatch.setattr(inference, "_draft_convolution", counted)
    actual_cache, expected_cache = model.make_cache(), reference.make_cache()
    for rows in (5, 3):
        hidden = mx.random.normal((1, 7, 128), key = mx.random.key(rows)).astype(mx.bfloat16)
        context = mx.random.normal((1, rows, 128), key = mx.random.key(rows + 1)).astype(mx.bfloat16)
        actual, expected = hidden, hidden
        for a, e, ac, ec in zip(model.layers, reference.layers, actual_cache, expected_cache):
            actual = a(actual, context, model.rope, ac)
            expected = e(expected, context, reference.rope, ec)
            assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16))
            assert ac.offset == ec.offset and mx.array_equal(ac.keys, ec.keys) and mx.array_equal(ac.values, ec.values)
    assert folds == [(1, 7, 128)] * 8


@pytest.mark.parametrize("few", [None, 4, 6])
def test_draft_projections_keep_their_arrays_and_read_as_their_targets_do(monkeypatch, few):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, matmul, nax
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    monkeypatch.setattr(nax, "stock_few_rows", lambda N, K, group_size, bits: few if (N, K, group_size, bits) == (16384, 1024, 64, 4) else None)
    model = nn.Module()
    model.layers = [nn.QuantizedLinear(1024, n, bias = False, bits = 4, group_size = 64) for n in (128, 16384)]
    model.eval().set_dtype(mx.bfloat16)
    hidden = mx.random.normal((40, 1024), key = mx.random.key(31)).astype(mx.bfloat16)
    arrays = [(layer.weight, layer.scales, layer.biases) for layer in model.layers]
    calls = [(hidden[:rows], [rows]) for rows in (1, 3, 4, 5, 6, 16, 17)] + [
        (hidden[:batch * rows].reshape(batch, rows, -1), [32, batch * rows - 32]) for batch, rows in ((3, 12), (2, 20))]
    lanes, lane = [], matmul.lane_qmm
    def expect(x, blocks, weights, stock):
        if stock:
            return mx.quantized_matmul(x, *weights, group_size = 64, bits = 4)
        flat = x.reshape(-1, 1024)
        return mx.concatenate([lane(flat[start:start + 32], *weights, 64, 4, reader = "slices")
                               for start in range(0, sum(blocks), 32)]).reshape(*x.shape[:-1], -1)
    assert inference.lane_drafter_projections(model) == 2
    monkeypatch.setattr(matmul, "lane_qmm", lambda x, *a, **k: lanes.append(x.shape[0]) or lane(x, *a, **k))
    for layer, weights, threshold in zip(model.layers, arrays, (None, few)):
        assert all(layer[name] is a for name, a in zip(("weight", "scales", "biases"), weights))
        for x, blocks in calls:
            stock = threshold is not None and threshold <= sum(blocks) <= 16
            lanes.clear()
            assert mx.array_equal(layer(x).view(mx.uint16), expect(x, blocks, weights, stock).view(mx.uint16)), blocks
            assert lanes == ([] if stock else blocks)


@pytest.mark.parametrize("weights, few", [
    ((512, 1024, 64, 4), 4), ((512, 1024, 32, 5), 6), ((512, 1024, 64, 6), 6), ((512, 1024, 64, 8), 6), ((512, 1024, 64, 3), None),
    ((512, 1024, 128, 4), None), ((480, 1024, 64, 4), None), ((528, 1024, 64, 4), None), ((512, 896, 64, 4), None), ((512, 1088, 64, 4), None),
])
def test_stock_few_rows_follow_mlx_dispatch(monkeypatch, weights, few):
    from unsloth_zoo.mlx import nax
    for name in ("_nax_gpu", "_stock_nax_kernels", "stock_qmm_mirrored"):
        monkeypatch.setattr(nax, name, lambda: True)
    assert nax.stock_few_rows(*weights) == few
    for name in ("_nax_gpu", "_stock_nax_kernels", "stock_qmm_mirrored"):
        with monkeypatch.context() as patch:
            patch.setattr(nax, name, lambda: False)
            assert nax.stock_few_rows(*weights) is None


def test_a_long_prompts_first_round_reads_its_backlog_flush_and_prices_no_width(qwen_4bit, monkeypatch):
    from unsloth_zoo.mlx.generate import SamplingParams
    from unsloth_zoo.mlx import speculative as S
    model, ids, _ = qwen_4bit
    reads, colds = [], []
    draft, wait = S.ContextDrafter.draft, S.SpeculativeEngine._time_cycle
    monkeypatch.setattr(S.ContextDrafter, "draft", lambda self, cache, rows, *args: reads.append(
        [getattr(row, "flushed", None) for row in rows]) or draft(self, cache, rows, *args))
    monkeypatch.setattr(S.SpeculativeEngine, "_time_cycle", lambda self, *args: colds.append(args[-1]) or wait(self, *args))
    companion = _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2")
    companion.set_dtype(mx.bfloat16)
    drafter = S._built(S.ContextDrafter, companion, model.language_model)
    drafter._selector = companion.candidate_selector
    drafter._selector.__dict__["_unsloth_wants_confidence"] = True
    drafter.confidences, drafter.max_lag = True, 16
    controller = S.DraftController(max_depth = 3, max_copy = 0)
    controller.plain_cost[1] = S._Ema(0.1, 10)
    controller.verify_cost[1] = {4: S._Ema(0.1, 10)}
    assert len(ids[0]) >= drafter.max_lag
    _run(model, ids[:1], 24, controller, SamplingParams(), drafter = drafter)
    # The prompt's backlog flush serves the first round, which is cold.
    assert reads[0] == [True] and colds[0] and not any(flags[0] for flags in reads[1:]) and False in colds


@pytest.mark.parametrize("lane,moe", [(False, False), (False, True), (True, False), (True, True)])
def test_confidence_budget_skips_only_the_modes_dense_targets(monkeypatch, lane, moe):
    import mlx.nn as nn
    from unsloth_zoo.mlx import matmul
    from unsloth_zoo.mlx.speculative import ContextDrafter
    if lane and not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", str(int(lane)))
    class Head(nn.Module):
        def bind(self, target):
            pass
        def draft_block(self, *args):
            pass
    model, target = Head(), nn.Module()
    model.config = SimpleNamespace(block_size = 8, target_layer_ids = [0])
    model.candidate_selector = nn.Module()
    if moe:
        target.switch_mlp = nn.Module()
    drafter = ContextDrafter(model, target)
    assert drafter.confidences == (moe or not lane)
    assert bool(model.candidate_selector.__dict__.get("_unsloth_wants_confidence")) == drafter.confidences


def _lanes_held(model):
    return any("_unsloth_lane_qmm" in module.__dict__ for _, module in model.named_modules())


def test_fast_verify_takes_the_argument_then_the_env_and_the_outermost_scope_decides(qwen_4bit, monkeypatch):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, matmul
    from unsloth_zoo.mlx.generate import generation_mode
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    model = qwen_4bit[0]
    monkeypatch.delenv("UNSLOTH_MLX_FAST_VERIFY", raising = False)
    speculative = ("batch", "speculative")
    with generation_mode(model, call = speculative):
        assert not _lanes_held(model) and not inference.fast_verify_enabled(model)
    with generation_mode(model, call = speculative, fast_verify = True):
        assert _lanes_held(model) and inference.fast_verify_enabled(model) and inference._fast_verify_held(model)
        with inference.inference_scopes(model, speculative, fast_verify = False):
            assert _lanes_held(model) and inference._fast_verify_held(model)
    assert not _lanes_held(model) and not inference._fast_verify_held(model) and not inference.fast_verify_enabled(model)
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    with generation_mode(model, call = speculative, fast_verify = False):
        assert not _lanes_held(model)
    with generation_mode(model, call = speculative):
        assert _lanes_held(model)
    assert all(scope.speculative for scope in inference.INFERENCE_SCOPES if scope.fast_verify)
    with generation_mode(model, fast_verify = True):
        assert not _lanes_held(model)
    with generation_mode(model, call = ("batch",), fast_verify = True):
        assert not _lanes_held(model) and inference._fast_verify_held(model)
        with generation_mode(model, call = speculative):
            assert _lanes_held(model)
    monkeypatch.setattr(inference, "_verifies_row_exact", lambda modules: True)
    other = nn.Module()
    other.proj = nn.QuantizedLinear(512, 512, bias = False, group_size = 64, bits = 4)
    other.eval()
    with generation_mode(model, call = speculative), inference.inference_scopes(other, speculative, fast_verify = False):
        assert "_unsloth_singleton_scopes" in vars(other.proj) and not inference._fast_verify_held(other)
    with generation_mode(model, fast_verify = False):
        with pytest.raises(ValueError, match = "open scope"):
            inference.pin_fast_verify(model, True)
        assert not inference.pin_fast_verify(model)


@pytest.mark.parametrize("pinned", [False, True])
def test_a_drafter_pins_fast_verify_for_its_target(qwen_4bit, monkeypatch, pinned):
    from unsloth_zoo.mlx import inference, matmul, speculative
    from unsloth_zoo.mlx.generate import generation_mode
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    model = qwen_4bit[0]
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", str(int(not pinned)))
    drafter = speculative._built(speculative.ContextDrafter, _tiny_companion(model, "incoai/Qwen3.8-27B-DFlash2"), model, fast_verify = pinned)
    assert drafter.fast_verify == pinned == inference.fast_verify_enabled(model) and drafter.confidences != pinned
    with generation_mode(model, call = ("batch", "speculative")):
        assert _lanes_held(model) == pinned
    with generation_mode(model, call = ("batch",)):
        assert not _lanes_held(model) and inference._fast_verify_held(model) == pinned
    with pytest.raises(ValueError, match = "reload"), generation_mode(model, call = ("batch",), fast_verify = not pinned):
        pass
    assert not _lanes_held(model) and not inference._fast_verify_held(model)
    with pytest.raises(ValueError, match = "reload"):
        speculative._built(speculative.ContextDrafter, None, model, fast_verify = not pinned)


def test_fast_verify_available_reports_what_the_lane_kernel_takes(qwen_4bit, monkeypatch, tmp_path):
    import subprocess, sys
    from unsloth_zoo.mlx import inference, matmul, nax
    if not matmul.lane_qmm_available():
        pytest.skip("the lane kernel needs an Apple GPU")
    model = qwen_4bit[0]
    status = inference.fast_verify_available(model)
    assert status and status.reason == "" and status.projections > 0 and not _lanes_held(model)
    assert inference.fast_verify_available(object()) == (False, "no_eligible_projections", 0)

    def checkpoint(config, tensors):
        (tmp_path / "config.json").write_text(json.dumps(config))
        header = json.dumps(tensors).encode()
        (tmp_path / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
        return tuple(inference.fast_verify_checkpoint_available(tmp_path))

    assert tuple(inference.fast_verify_checkpoint_available(tmp_path)) == (False, "not_downloaded", 0)
    quantization = dict(group_size = 64, bits = 4, mode = "affine")
    row = lambda n, m: {f"p{n}.weight": dict(shape = [n, m]), f"p{n}.scales": dict(shape = [n, 2]), f"p{n}.biases": dict(shape = [n, 2])}
    tensors = {**row(136, 16), **row(132, 16), **row(8, 16)}   # 132 outputs are no multiple of 8
    assert checkpoint(dict(model_type = "qwen3_5_moe", quantization = quantization), tensors) == (True, "", 2)
    assert checkpoint(dict(model_type = "gemma4", quantization = quantization), tensors) == (False, "no_eligible_projections", 0)
    text, prefixed = {f"model.{k}": v for k, v in tensors.items()}, dict(mode = "mxfp4", **{"model.language_model.p136": quantization})
    assert checkpoint(dict(model_type = "qwen3_5_moe", quantization = prefixed), text) == (True, "", 1)
    checkpoint(dict(model_type = "qwen4", quantization = quantization), tensors)
    cold = subprocess.run([sys.executable, "-c", f"import sys; from unsloth_zoo.mlx import inference; print(inference.fast_verify_checkpoint_available({str(tmp_path)!r}).available, 'mlx_vlm' in sys.modules)"], capture_output = True, text = True, check = True)
    assert cold.stdout.split()[-2:] == [str(importlib.util.find_spec("mlx_vlm.models.qwen4") is not None), "False"]
    for listed in ("inkling2_loop", "muse_glimmer"):
        assert checkpoint(dict(model_type = listed, quantization = quantization), tensors) == (True, "", 2)
    for model_type in ("qwen4_exp", "qwen4_moe", "Qwen4_Moe", *[t for t in ("qwen4", "Qwen4_Text", "qwen4_moe_text") if importlib.util.find_spec(f"mlx_vlm.models.{t.lower()}")]):
        assert checkpoint(dict(model_type = model_type, quantization = quantization), tensors) == (True, "", 2)
    if importlib.util.find_spec("mlx_vlm.models.inkling2") is not None:
        assert all(hasattr(importlib.import_module(name), "LanguageModel") for name in set(inference.LANE_FAMILIES.values()))
    with monkeypatch.context() as patch:
        patch.setattr(nax, "kernel_probe_passed", lambda *args: False)
        assert inference.fast_verify_available(model) == (False, "probe_failed", status.projections)
    with monkeypatch.context() as patch:
        patch.setattr(model, "_unsloth_mlx_distributed_parallel_mode", "pipeline", raising = False)
        assert inference.fast_verify_available(model) == (False, "distributed", 0)
    monkeypatch.setenv("UNSLOTH_MLX_LANE_QMM", "0")
    assert inference.fast_verify_available(model) == (False, "no_lane_kernel", 0)
    assert tuple(inference.fast_verify_checkpoint_available(tmp_path)) == (False, "no_lane_kernel", 0)


@pytest.mark.parametrize("path", [[0, 1, 2], [0, 2, 3]])
def test_deferred_gdn_replay_skips_eager_graph_and_preserves_abort_and_zero_commit(pathsum_engine, monkeypatch, path):
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen3_5.language import _extract_row_cache
    from unsloth_zoo.mlx import inference as I, speculative as S
    lm, base_cache = pathsum_engine.lm, pathsum_engine.cache
    tokens, tokens2 = [10, 11, 12, 13], [14, 15, 16, 17]
    fork = _tree_block([-1, 0, 0, 2])[0]
    tree = fork if path == [0, 2, 3] else None

    warm = _clone(base_cache)
    _chain_verified(lm, warm, tokens)
    _, tx = _tree_verified(lm, warm, tokens, tree)
    I.tree_commit(tx, warm, path)
    _, tx = _tree_verified(lm, warm, tokens2, tree)
    I.tree_commit(tx, warm, [0, 1])

    mat_calls, orig_mat = [], I._materialize_deferred
    monkeypatch.setattr(I, "_materialize_deferred", lambda c, store = None: mat_calls.append(c) or orig_mat(c, store))
    fast_res, replay_calls = [], []
    orig_fast, orig_replay = I._fast_commit_taped_single, I._replay_tapes
    monkeypatch.setattr(I, "_fast_commit_taped_single", lambda *a, **kw: (fast_res.append(r := orig_fast(*a, **kw)), r)[1])
    monkeypatch.setattr(I, "_replay_tapes", lambda *a, **kw: (replay_calls.append(a[1]), orig_replay(*a, **kw))[1])

    run, ref = _clone(base_cache), _clone(base_cache)
    _, tx_r = _tree_verified(lm, ref, tokens, tree)
    I.tree_commit(tx_r, ref, path)
    ref_state1 = ref[0][1]
    ref_l2, tx_r2 = _tree_verified(lm, ref, tokens2, tree)
    tx_r2.abort()
    ref_after_abort = ref[0][1]
    ref_step = _stepped(lm, _clone(ref), [18])[0]

    mat_calls.clear(); fast_res.clear(); replay_calls.clear()
    store = {}
    with I._defer_gdn_replay(store):
        _, tx1 = _tree_verified(lm, run, tokens, tree)
        I.tree_commit(tx1, run, path)
        assert id(run[0]) in store and type(run[0]) is ArraysCache and len(mat_calls) == 0
        if path == [0, 1, 2]:
            assert fast_res == [True] and not replay_calls
        l2_abort, tx_a = _tree_verified(lm, run, tokens2, tree)
        assert len(mat_calls) == 0 and _bits(l2_abort, ref_l2)
        tx_a.abort()
        assert id(run[0]) in store and len(mat_calls) == 0
        fast_res.clear(); replay_calls.clear()
        l2_zero, tx_z = _tree_verified(lm, run, tokens2, tree)
        assert len(mat_calls) == 0 and _bits(l2_zero, ref_l2)
        tx_z.commit([0])
        assert id(run[0]) in store and fast_res == [True] and not replay_calls and len(mat_calls) == 0

    eng = object.__new__(S.SpeculativeEngine)
    eng._cache, eng._deferred = run, store
    out_cache = eng.cache
    gdn_layers = sum(type(c) is ArraysCache for c in base_cache)
    assert not store and len(mat_calls) == gdn_layers and type(out_cache[0]) is ArraysCache
    assert _bits(out_cache[0][-1], ref_state1) and _bits(out_cache[0][1], ref_after_abort)
    assert _bits(_stepped(lm, _clone(out_cache), [18])[0], ref_step)
    merged = ArraysCache.merge([out_cache[0], _clone(base_cache)[0]])
    ext_other = _clone(base_cache)[0]; ext_other.extend(out_cache[0])
    assert type(merged) is ArraysCache and _bits(merged[1][0:1], ref_state1) and _bits(ext_other[1][1:2], ref_state1)
    assert _bits(_extract_row_cache(out_cache[0], 0)[1], ref_state1) and _bits(copy.deepcopy(out_cache[0])[1], ref_state1)

    if path == [0, 2, 3]:
        from unsloth_zoo.mlx import generate as G
        def _def_eng():
            c, st = _clone(base_cache), {}
            with I._defer_gdn_replay(st):
                _, t = _tree_verified(lm, c, tokens, tree); I.tree_commit(t, c, path)
            e = object.__new__(S.SpeculativeEngine)
            ctrl = S.DraftController(max_depth = 4); ctrl.plan = lambda *a: S.RoundPlan("round", rows = ())
            e.__dict__.update(_cache = c, _deferred = st, _rows = [SimpleNamespace(uid = 1, finished = False, draft_n = 0, draft_n_accepted = 0, scores = None)],
                              controller = ctrl, drafter = None, retiring = {}, _prepared_plan = None, round_refusal = None, _batch_rounds = False)
            return e, c, st
        for trigger in (
            lambda e: e.remove(1),
            lambda e: (setattr(e, "_states", lambda **k: []), setattr(e, "_extend", lambda p, s: p), setattr(e, "_tree_plan", lambda p, s: p), setattr(e, "_round", lambda p, s: [[1]]), (g := e.step()), next(g), g.close()),
            lambda e: (setattr(e, "_states", lambda **k: []), setattr(e, "_extend", lambda p, s: p), setattr(e, "_tree_plan", lambda p, s: p), setattr(e, "_round", lambda p, s: (_ for _ in ()).throw(RuntimeError("x"))), pytest.raises(RuntimeError, next, e.step())),
            lambda e: (s := object.__new__(G._SpeculativeBatchSession), s.__dict__.update(engine = e, _pending = {}, _drawn = {}, _stack = SimpleNamespace(close = lambda: None)), s.close()),
        ):
            e, c, st = _def_eng(); trigger(e)
            assert not st and type(c[0]) is ArraysCache and _bits(c[0][1], ref_state1)
        for low_rows, seq, want_mat in ((0, tokens2, 0), (4, tokens2[:3], 1)):
            monkeypatch.setattr(I, "_LANE_LOW_ROWS", low_rows)
            if low_rows == 4:
                for _ in range(2):
                    w3 = _clone(base_cache); _, tw = _tree_verified(lm, w3, tokens, None); I.tree_commit(tw, w3, [0, 1, 2])
                    _, tw2 = _tree_verified(lm, w3, seq, None); tw2.abort()
            c_run, c_ref, st = _clone(base_cache), _clone(base_cache), {}
            with I._defer_gdn_replay(st):
                _, ta = _tree_verified(lm, c_run, tokens, tree); I.tree_commit(ta, c_run, path)
                _, tb = _tree_verified(lm, c_ref, tokens, tree); I.tree_commit(tb, c_ref, path)
                I._materialize_all_deferred({id(c): st.pop(id(c)) for c in c_ref if id(c) in st})
                mat_calls.clear()
                got_c, tc = _tree_verified(lm, c_run, seq, None)
                ref_c, tr = _tree_verified(lm, c_ref, seq, None)
                tc.abort(); tr.abort()
                assert len(mat_calls) == want_mat * gdn_layers and _bits(got_c, ref_c)
        _, t_ok = _tree_verified(lm, c_b := _clone(base_cache), tokens, None)
        c_b[0].cache[0] = mx.concatenate([c_b[0].cache[0]] * 2, axis = 0); fast_res.clear()
        with pytest.raises(ValueError): t_ok.commit([1])
        assert fast_res == [False]
        _, t_s3 = _tree_verified(lm, c_s := _clone(base_cache), tokens, None)
        c_s[0].cache.append(mx.ones((1,))); c_s[0]._speculation["initial_state"].append(mx.zeros((1,))); fast_res.clear()
        with pytest.raises(RuntimeError): t_s3.commit([1])
        assert fast_res == [False]
        _, t_rot = _tree_verified(lm, c_r := _clone(base_cache), tokens, None)
        t_rot._rotating = {0: SimpleNamespace(validate = lambda _: None, commit = lambda *_: None)}; fast_res.clear(); replay_calls.clear()
        t_rot.commit([2])
        assert fast_res == [False] and replay_calls == [[2]]


def test_normalized_tree_argmax_keeps_rounded_ties_and_masked_rows(monkeypatch):
    from unsloth_zoo.mlx import inference, speculative
    for dtype, step in ((mx.float32, 2**-23), (mx.bfloat16, 2**-7)):
        x = mx.zeros((7, 65539), dtype)
        x[0, 13], x[0, 1024] = 1, 1 + step
        x[1, 65538], x[2, 65537], x[4], x[5, 333] = 4, mx.inf, -mx.inf, mx.nan
        x[3, 2047], x[3, 31] = 3, 3
        x[6, 2049], x[6, 1025] = 8, 5
        assert mx.argmax(x[0]).item() == 1024
        target = mx.argmax(x - mx.logsumexp(x, axis = -1, keepdims = True), axis = -1)
        assert target.tolist() == [13, 65538, 65537, 31, 0, 0, 2049]
        assert _bits(inference._normalized_tree_argmax(x), target)
        assert inference._normalized_tree_argmax(x[:, :65536]) is not None
    assert all(inference._normalized_tree_argmax(y) is None for y in (x[:, :1024], x.astype(mx.float16)))
    with monkeypatch.context() as patch:
        patch.setattr(mx, "default_device", lambda: mx.cpu)
        assert inference._normalized_tree_argmax(x) is None
    engine = object.__new__(speculative.SpeculativeEngine)
    monkeypatch.setattr(inference, "_verify_nax_gpu", lambda: False)
    for invariant, metal, fast, greedy, normalizes in itertools.product((False, True), repeat = 5):
        engine._invariant, engine.lm = invariant, SimpleNamespace()
        monkeypatch.setattr(mx.metal, "is_available", lambda m = metal: m)
        monkeypatch.setattr(inference, "_fast_verify_held", lambda _, f = fast: f)
        row = SimpleNamespace(greedy = greedy, normalizes = normalizes)
        assert (engine._greedy_tree_target(row, x) is not None) == (invariant and metal and fast and greedy and normalizes)


def test_row_sampler_expands_tree_positions_in_one_kernel(monkeypatch):
    from unsloth_zoo.mlx import speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams

    seed = 2 ** 64 - 1
    sampler = S._RowSampler(SamplingParams(temperature = 0.7, seed = seed))
    kernel = Mock(wraps = S._ranked_position_keys_kernel())
    monkeypatch.setattr(S, "_ranked_position_keys_kernel", lambda: kernel)
    positions = mx.array([4, 0, -1, 1, 4, 2, 2 ** 31 - 1], mx.int32)[::2]
    expected = mx.stack([mx.random.key(S._position_seed(seed, p)) for p in positions.tolist()])
    assert mx.array_equal(sampler._keys(4, positions), expected).item()
    kernel.assert_called_once()
    for other in (positions[None], positions.astype(mx.int64), positions[:0]):
        assert mx.array_equal(sampler._keys(other.size, other), S._position_keys(seed, other)).item()
    with mx.stream(mx.cpu):
        assert mx.array_equal(sampler._keys(4, positions), expected).item()
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    assert mx.array_equal(sampler._keys(4, positions), expected).item()
    kernel.assert_called_once()


def test_sampled_top_k_orders_ties_across_partial_simd_groups():
    from unsloth_zoo.mlx.inference import _sampled_topk_kernels

    x = mx.stack([mx.arange(127) % 32, mx.arange(127, 0, -1) % 41]).astype(mx.float32)
    rows = x.tolist()
    for k in (1, 2, 3, 4, 5, 33, 63):
        values, ids, _ = _sampled_topk_kernels()[0](
            inputs = [x, mx.zeros((2,))],
            template = [("T", x.dtype), ("TOP_K", k), ("TILE_ELEMS", 128), ("HAS_NORM", False), ("NEED_MASS", False)],
            grid = (32, 2, 1), threadgroup = (32, 1, 1),
            output_shapes = [(2, 1, k)] * 2 + [(2, 1)], output_dtypes = [mx.float32, mx.uint32, mx.float32],
        )
        expected = [sorted(range(len(row)), key = row.__getitem__, reverse = True)[:k] for row in rows]
        assert ids[:, 0].tolist() == expected
        assert values[:, 0].tolist() == [[row[i] for i in order] for row, order in zip(rows, expected)]


def _lowest_ids_of_top_k(logprobs, top_k):
    """apply_top_k, but of equal scores the lowest ids stay: which ones argpartition keeps depends on the MLX version."""
    rows = [sorted(range(len(row)), key = row.__getitem__, reverse = True)[:top_k] for row in logprobs.tolist()]
    kept = mx.array(rows)
    return mx.put_along_axis(mx.full(logprobs.shape, -mx.inf, logprobs.dtype), kept, mx.take_along_axis(logprobs, kept, axis = -1), axis = -1)


def _top_p_with_ties(sample_utils, logprobs, top_p):
    """apply_top_p, but mlx-lm before 0.32 cuts some scores equal to the last one kept, and needs exact sums to 1."""
    exact = logprobs.astype(mx.float32)
    kept = sample_utils.apply_top_p(exact - mx.logsumexp(exact, axis = -1, keepdims = True), top_p) > -mx.inf
    least = mx.min(mx.where(kept, logprobs, mx.array(mx.inf, logprobs.dtype)), axis = -1, keepdims = True)
    return mx.where(logprobs >= least, logprobs, mx.array(-mx.inf, logprobs.dtype))


def test_sampled_top_k_logits_matches_stock_sampler():
    from mlx_lm import sample_utils
    from unsloth_zoo.mlx import inference, speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams

    mx.random.seed(11)
    for dtype in (mx.bfloat16, mx.float32):
        logits = (mx.random.normal((16, 4101)) * 3.0).astype(dtype)   # odd, and past one tile
        logits = logits.at[:, :6].add(mx.array([6.0, 5.2, 4.7, 4.7, 4.0, 3.5], dtype))
        logits = logits.at[0].multiply(0)  # all tied
        logits[1, 3:], logits[2, 4100] = -mx.inf, 60.0   # three tokens left; one holds all the mass
        logits[3] = -mx.inf   # none left
        # top_p cuts inside the top k only when a few tokens, here often tied, hold the mass.
        peaked = mx.full((48, 4101), -20.0, dtype)
        peaked[:, 4090:] = (mx.random.randint(0, 7, (48, 11)) / 2).astype(dtype)
        logits = mx.concatenate([logits, peaked])
        positions = mx.array([0, 1, 1, 2, 5, 5, 6, 7, 10, 11, 11, 12, 13, 14, 15, 16, *range(17, 65)], mx.int32)
        for params in (
            SamplingParams(temperature = 1.0, top_p = 0.95, top_k = 20, seed = 42),
            SamplingParams(temperature = 0.7, top_p = 0.8, min_p = 0.05, top_k = 12, seed = 7),
            SamplingParams(temperature = 0.6, top_p = 1.0, top_k = 32, seed = 99),
            SamplingParams(temperature = 1.3, top_p = 0.9, top_k = 64, seed = 5),
            SamplingParams(temperature = 1.0, top_p = 1.0, min_p = 0.2, top_k = 20, seed = 8),   # min_p cuts first
            SamplingParams(temperature = 0.6, top_p = 1.0, min_p = 0.5, top_k = 10, seed = 9),
            SamplingParams(temperature = 1.0, top_p = 0.9, top_k = 1, seed = 6),
            SamplingParams(temperature = 1.0, top_p = 0.9, top_k = 2, seed = 6),
            SamplingParams(temperature = 1.0, top_p = 0.9, top_k = 3, seed = 6),
            SamplingParams(temperature = 1.0, top_p = 0.9, top_k = 4, seed = 6),
        ):
            keys = S._position_keys(params.seed, positions)
            ref_keys = mx.stack([mx.random.key(S._position_seed(params.seed, int(p))) for p in positions.tolist()])
            assert mx.array_equal(keys, ref_keys).item()
            lp = logits - mx.logsumexp(logits, axis = -1, keepdims = True)
            filtered = lp
            if 0 < params.top_p < 1:
                filtered = _top_p_with_ties(sample_utils, filtered, params.top_p)
            if params.min_p:
                filtered = sample_utils.apply_min_p(filtered, params.min_p, 1)
            filtered = _lowest_ids_of_top_k(filtered, params.top_k)
            ref_tok = mx.vmap(lambda r, k: mx.random.categorical(r * (1 / params.temperature), key = k))(filtered, ref_keys)
            ref_sc = mx.take_along_axis(lp, ref_tok[:, None], axis = -1)[:, 0]
            got_tok, got_sc = inference._sampled_top_k_logits(
                logits, keys, params.top_k, params.temperature, params.top_p, params.min_p,
                norm = mx.logsumexp(logits, axis = -1),
            )
            got_lp_tok, _ = inference._sampled_top_k_logits(
                lp, keys, params.top_k, params.temperature, params.top_p, params.min_p, norm = None,
            )
            assert mx.array_equal(got_tok, ref_tok).item() and mx.array_equal(got_lp_tok, ref_tok).item()
            assert mx.array_equal(got_sc[4:], ref_sc[4:]).item() and mx.array_equal(got_sc[:3], ref_sc[:3]).item()
        for extreme in ((1e-40, 1.0), (1e38, 1.0), (1.0, 1 - 1e-8)):
            assert inference._sampled_top_k_logits(logits, keys, 1, *extreme) is None


def test_a_ranked_head_takes_the_kept_rows_keys_and_only_widths_the_full_head_serves(monkeypatch):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference as I, matmul

    head = nn.QuantizedLinear(256, 2048, bias = False, group_size = 64, bits = 8)
    head.set_dtype(mx.bfloat16)
    head._unsloth_lane_qmm = True
    target, taken = I._TargetHeadFP32(head.eval(), ()), []
    monkeypatch.setattr(I, "_ranked_head_cache", lambda *a: ())
    monkeypatch.setattr(matmul, "ranked_head_supported", lambda *a: serves)
    monkeypatch.setattr(matmul, "ranked_head_draw", lambda x, *a, keys, **kw: taken.append((x.shape[0], keys.tolist())) or (None, None))
    checks, check = [], I._nax_small_m_qmm
    monkeypatch.setattr(I, "_nax_small_m_qmm", lambda head, x, *a: checks.append(x.shape[1]) or check(head, x, *a))
    monkeypatch.setattr(I._VERIFY_STATE, "lane", True, raising = False)
    monkeypatch.setenv("UNSLOTH_MLX_VERIFY_HEAD_SHORTLIST", "0")
    verdicts = {}
    monkeypatch.setattr(I, "_packing_cache", lambda cache: verdicts)
    serves = False
    monkeypatch.setattr(I._VERIFY_STATE, "ranked_head", I._RankedHeadRequest(0, 0.0, 1.0, 0.0, None, None, []), raising = False)
    assert target.verify_rows(mx.zeros((1, 3, 256), mx.bfloat16)) is None and not checks
    serves = True
    keys = mx.arange(16, dtype = mx.uint32).reshape(8, 2)
    for cutoff, widths in ((4, [3, 5, 8]), (6, [8]), (8, [])):
        monkeypatch.setattr(I, "_LANE_LOW_ROWS", cutoff)
        taken.clear()
        monkeypatch.setattr(I._VERIFY_STATE, "ranked_head", I._RankedHeadRequest(20, 1.0, 0.95, 0.0, keys, None, []), raising = False)
        for rows in (2, 3, 5, 8, 9):
            target.verify_rows(mx.zeros((1, rows, 256), mx.bfloat16))
        assert taken == [(rows, keys[:rows].tolist()) for rows in widths], cutoff
    monkeypatch.setattr(I, "_LANE_LOW_ROWS", 4)
    for top_k, top_p, compiles in ((20, 0.95, 0), (20, 1.0, 1), (20, 1.0, 0), (1, 1.0, 1)):
        monkeypatch.setattr(I._VERIFY_STATE, "ranked_head", I._RankedHeadRequest(top_k, 1.0, top_p, 0.0, keys, None, []), raising = False)
        work = I.first_use_work()
        target.verify_rows(mx.zeros((1, 3, 256), mx.bfloat16))
        assert I.first_use_work() - work == compiles
    assert 0 < len(checks) == len(verdicts) and all(verdicts.values())
    verdicts.update(dict.fromkeys(verdicts, False))
    head.__dict__.pop("_unsloth_lane_qmm_ready")
    taken.clear()
    for rows in (3, 5, 8):
        assert target.verify_rows(mx.zeros((1, rows, 256), mx.bfloat16)) is None
    assert not taken


def test_sampled_tree_round_uses_depth_keys_and_matches_categorical(monkeypatch):
    from unsloth_zoo.mlx import inference, speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams

    # Forked tree: root 0 (depth 0), siblings 1 & 2 (depth 1, parent 0), child 3 of row 2 (depth 2, parent 2).
    tokens = mx.array([5, 1, 2, 3], mx.int32)
    parent = mx.array([-1, 0, 0, 2], mx.int32)
    depth = mx.array([0, 1, 1, 2], mx.int32)
    path = mx.array([[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 2, 3]], mx.int32)
    neg = mx.full((4,), -1, mx.int32)
    tree = inference.DraftTree(tokens, parent, inference.TreeBlock(depth, path, neg, neg), mx.arange(4, dtype = mx.int32))
    # Row 0 picks 2 (enters row 2); row 2 picks 3 (enters row 3); row 3 picks among {0, 1, 2, 3} with distinct logits.
    row_logits = mx.array([
        [-20.0, -20.0, 10.0, -20.0, -20.0, -20.0],
        [-20.0, -20.0, -20.0, -20.0, -20.0, -20.0],
        [-20.0, -20.0, -20.0, 10.0, -20.0, -20.0],
        [0.4, 0.9, 1.3, 0.1, -0.5, -0.2],
    ], mx.float32)

    discarded, ahead = [], ("prefetched", "prefetched_confidence", "prefetched_tree")

    def run_round(seed, *, stop = frozenset(), max_tokens = None, logits = row_logits, check_sync = False, ranked = None):
        ctrl = S.DraftController(max_depth = 7)
        params = SamplingParams(temperature = 0.8, top_p = 0.9, top_k = 4, seed = seed)
        row = S._Row(S.EngineRow([], 5, [9], sampling = params, max_tokens = max_tokens, emitted = 3, stop_tokens = stop), ctrl, scored = ranked is None)
        row.draft = S.ContextRow([])
        eval_before_predraft, predrafted = [], []
        real_eval = mx.eval
        drafter = SimpleNamespace(
            trained_depth = 7, tree_budget = None, sized_trees = False,
            tree = lambda d, n: tree, push = lambda *a: None, prefetch = lambda *a: None,
            predraft = lambda draft, *a, **kw: (predrafted.append((len(eval_before_predraft), kw["emitted"].item())),
                                                vars(draft).update(dict.fromkeys(ahead, "drafted from the round's picks"))),
            discard = discarded.append,
        )
        engine = S.SpeculativeEngine.__new__(S.SpeculativeEngine)
        engine.__dict__.update(
            lm = SimpleNamespace(), controller = ctrl, drafter = drafter, _rows = [row],
            _stream = mx.default_stream(mx.default_device()), _cache = [], draft_cache = None,
            _exact = True, _invariant = False, _mrope = False, _taps = None, logprobs = True,
            _verify = lambda x: (logits[None], mx.zeros((1, 4, 2)), SimpleNamespace(abort = lambda: None)),
            _prepare_next_plan = lambda: None, _materialize_deferred = lambda: None,
        )
        if ranked is not None:
            hit = (*(mx.array(part, mx.uint32) for part in ranked), None, None, None)
            engine._ranked_head_request = lambda *a: inference._RankedHeadRequest(4, 0.8, 0.9, 0.0, None, None, [hit])
        monkeypatch.setattr(inference, "tree_commit", lambda *a: None)
        if check_sync:
            monkeypatch.setattr(mx, "eval", lambda *a: (eval_before_predraft.append(a), real_eval(*a))[1])
        taken = engine._tree_round(S.RoundPlan("round", rows = (S.RowPlan("draft", 7),), tree = 4), [row.state])[0]
        if check_sync:
            assert predrafted == [(0, 3 + 2 + 1)]   # emitted, two accepted, the target's own
        return taken, row

    # Exact depth-key check: row 3 (depth 2) must use position emitted+2 = 5, NOT row index emitted+3 = 6.
    lp3 = row_logits[3:4] - mx.logsumexp(row_logits[3:4], axis = -1, keepdims = True)
    diff_seed = next(
        s for s in range(1, 200)
        if S._RowSampler(SamplingParams(temperature = 0.8, top_p = 0.9, top_k = 4, seed = s))(lp3, 5).item()
        != S._RowSampler(SamplingParams(temperature = 0.8, top_p = 0.9, top_k = 4, seed = s))(lp3, 6).item()
    )
    taken, row = run_round(diff_seed, check_sync = True)
    want_tok = S._RowSampler(SamplingParams(temperature = 0.8, top_p = 0.9, top_k = 4, seed = diff_seed))(lp3, 5).item()
    assert taken == [2, 3, want_tok]
    assert row.scores[-1] == pytest.approx(lp3[0, want_tok].item(), abs = 1e-5)

    # A ranked head's round takes the full head when a row on the accepted path is uncertain, and only then.
    monkeypatch.setattr(inference, "_ranked_head_fallback", lambda *a: mx.array([2, 0, 3, want_tok], mx.uint32))
    other = (want_tok + 1) % 4
    for picks, uncertain, fell_back in (([2, 0, 3, other], [0, 0, 0, 1], 1), ([4, 0, 3, want_tok], [1, 0, 0, 0], 1),
                                        ([2, 0, 3, want_tok], [0, 1, 0, 0], 0)):
        discarded.clear()
        taken, row = run_round(diff_seed, ranked = (picks, uncertain))
        assert taken == [2, 3, want_tok] and len(discarded) == fell_back, uncertain
        assert [getattr(row.draft, name) is None for name in ahead] == [bool(fell_back)] * 3, uncertain

    # Stop token, reply end (max_tokens), and seed=None.
    stop_taken, stop_row = run_round(diff_seed, stop = frozenset({3}))
    assert stop_taken == [2, 3] and stop_row.finished
    cap_taken, cap_row = run_round(diff_seed, max_tokens = 5)
    assert cap_taken == [2, 3] and cap_row.finished
    none_taken, none_row = run_round(None)
    assert len(none_taken) == 3 and isinstance(none_row.sample.seed, int)

    # Distribution check over 600 seeds: tree draws match direct categorical draws (exact) and theoretical probs (chi-square).
    from mlx_lm import sample_utils
    filtered = sample_utils.apply_top_k(sample_utils.apply_top_p(lp3, 0.9), 4)
    probs = mx.softmax(filtered / 0.8, axis = -1)[0].tolist()
    counts = [0] * 6
    n_seeds = 600
    for s in range(n_seeds):
        t, _ = run_round(s)
        ref = mx.random.categorical(filtered[0] * (1 / 0.8), key = mx.random.key(S._position_seed(s, 5))).item()
        assert t[2] == ref
        counts[t[2]] += 1
    active = [i for i, p in enumerate(probs) if p > 0]
    chi2 = sum((counts[i] - n_seeds * probs[i]) ** 2 / (n_seeds * probs[i]) for i in active)
    assert all(counts[i] == 0 for i, p in enumerate(probs) if p == 0) and chi2 < 25.0


@pytest.mark.parametrize("vocab", [248320, 248321])
def test_draft_tree_noise_matches_target_gumbel_and_lifts_winning_candidates(vocab):
    from unsloth_zoo.mlx import inference, speculative as S

    mx.random.seed(5)
    top, length, rank = 8, 4, 32
    pred = mx.zeros((vocab, rank), mx.float32)
    succ = mx.zeros((vocab, rank), mx.float32)
    proj = mx.zeros((1, length, rank), mx.float32)
    candidates = mx.array([[[10, 500, 124159, 124160, 124161, 200000, 240000, 248319]] * length], mx.int32)
    unary = mx.array([[[2.0, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3]] * length], mx.float32)
    anchor = mx.array([7], mx.int32)
    seed, base_pos, temp, share = 12345, 9, 0.7, 0.5
    tree_int = inference._lattice_tree(pred, proj, succ, anchor, candidates, unary, 8, taken = True,
                                       noise = (seed, base_pos, 1.0 / temp, share, vocab))
    tree_dev = inference._lattice_tree(pred, proj, succ, anchor, candidates, unary, 8, taken = True,
                                       noise = (seed, mx.array(base_pos, mx.int32), 1.0 / temp, share, vocab))
    assert mx.array_equal(tree_int.tokens, tree_dev.tokens).item()
    assert mx.array_equal(tree_int.logq, tree_dev.logq).item()
    # Compare every verified node's logq against independent mx.random.gumbel at (seed, base_pos + parent_depth).
    cands = candidates[0, 0].tolist()
    g_by_depth = {}
    for d in range(length):
        g = mx.random.gumbel((vocab,), key = mx.random.key(S._position_seed(seed, base_pos + d)))
        sc = unary[0, d] / temp + share * g[candidates[0, d]]
        g_by_depth[d] = (sc - mx.logsumexp(sc)).tolist()
    toks, depths, logqs = tree_int.tokens.tolist(), tree_int.block.depth.tolist(), tree_int.logq.tolist()
    for row in range(1, 8):
        j = cands.index(toks[row])
        assert logqs[row] == pytest.approx(g_by_depth[depths[row] - 1][j], abs = 1e-5)
    # Without noise, candidate 0 (token 10) is always first; with noise, some seed lifts a lower candidate to row 1.
    plain = inference._lattice_tree(pred, proj, succ, anchor, candidates, unary, 8, taken = True)
    assert plain.tokens[1].item() == 10
    assert any(
        inference._lattice_tree(pred, proj, succ, anchor, candidates, unary, 8, taken = True,
                                noise = (s, base_pos, 1.0 / temp, share, vocab)).tokens[1].item() != 10
        for s in range(1, 30)
    )


def test_fused_gdn_reads_split_windows():
    from mlx_vlm.models.cache import ArraysCache
    from unsloth_zoo.mlx import inference

    rows, taps, heads, dim = 5, 4, 2, 128
    key_heads = 1
    channels = (2 * key_heads + heads) * dim
    mx.random.seed(1406)
    prefix, current = (mx.random.normal((1, n, channels)).astype(mx.bfloat16) for n in (taps - 1, rows))
    weight = mx.random.normal((channels, taps)).astype(mx.bfloat16)
    z = mx.random.normal((1, rows, heads, dim)).astype(mx.bfloat16)
    a, b = (mx.random.normal((1, rows, heads)).astype(mx.bfloat16) for _ in range(2))
    a_log, dt = mx.zeros((heads,), mx.float32), mx.zeros((heads,), mx.bfloat16)
    norm, state = mx.ones((dim,), mx.bfloat16), mx.zeros((1, heads, dim, dim), mx.float32)
    for inputs in (current, current[:, ::-1]):
        joined = mx.concatenate((prefix, inputs), axis = 1)
        window = inference._GDNConvWindow(prefix, inputs)
        assert inference._GDNConvWindow(prefix[..., :-1], inputs[..., :-1]).gather(mx.arange(3)) is None
        for order in ([1, 2, 3], [2, 3, 4], [2, 3, 6], [3, 6, 7]):
            got = window.gather(rows_kept := mx.array(order, mx.int32))
            assert got is not None and _bits(got, mx.take(joined, rows_kept, axis = 1))
            if order[2] == order[0] + 2 and hasattr(ArraysCache, "_select_speculative_window"):
                assert _bits(ArraysCache._select_speculative_window(("window", window, taps - 1), [order[0]]), got)
        args = (weight, a, b, a_log, dt, z, norm, 1e-6, 1e-6, state, key_heads)
        reference = inference._verify_gdn_block(joined, *args)
        split = inference._verify_gdn_block(window, *args)
        assert all(mx.array_equal(x, y).item() for x, y in zip(reference, split, strict = True))
        tree = _tree_block([-1, 0, 1, 0, 3])[0]
        pending = (*reference[3:5], a, b, mx.array([3], mx.uint32), mx.array([0, 3, 4], mx.int32))
        assert not any(name in source.split("for (uint dv = sg;")[1] for name in ("back[", "fork[")
                       for source in (inference._VERIFY_GDN_TREE_SOURCE, inference._VERIFY_GDN_TREE_FOLD_SOURCE))
        for folded in (False, True):
            block = functools.partial(inference._verify_gdn_folded_block, pending = pending) if folded else inference._verify_gdn_block
            assert all(mx.array_equal(x, y).item() for x, y in zip(block(joined, *args, tree = tree), block(window, *args, tree = tree), strict = True))


def test_fast_verify_resident_ple_dequantizes_the_selected_shard_rows(qwen4, monkeypatch):
    from unsloth_zoo.mlx import inference as I

    model, _ = qwen4
    ngram = next(m for _, m in model.named_modules() if type(m).__name__ == "Qwen4ExpNGramEmbedding")
    table, start, size = ngram.ngram_embedding, ngram.ngram_heads_offsets, ngram.ngram_heads_vocab_sizes
    assert start[0].item() == 0
    shard = table.shards[0]
    for name in ("scales", "biases"):
        monkeypatch.setitem(shard, name, mx.where(mx.arange(shard[name].shape[0])[:, None] == 0, -0.0, shard[name]))
    rows = mx.stack([start, start + size - 1, start + size // 3, start + size // 2])[None]
    expected = table(rows)
    monkeypatch.setattr(I, "_PLE_LOOKUP_VERDICTS", {})
    monkeypatch.setattr(I, "_ple_lookup_decoded", compiled := Mock(wraps = I._ple_lookup_decoded))
    with I.resident_ple_lookup(model):
        assert _bits(table(rows), expected) and compiled.call_count == 0
        monkeypatch.setattr(I._VERIFY_STATE, "lane", True, raising = False)
        assert _bits(table(rows), expected) and _bits(table(rows[:, ::-1]), expected[:, ::-1])
        assert compiled.call_count == 2


def test_fast_verify_residual_inject_keeps_the_rounded_product_and_pending_inputs(monkeypatch):
    import mlx_vlm.models.qwen4_exp.language as language
    from unsloth_zoo.mlx import inference as I
    branch, hidden, weights = (mx.random.normal(shape, key = mx.random.key(seed)).astype(mx.bfloat16) for seed, shape in enumerate(((1, 4, 32), (1, 4, 128), (1, 4, 4))))
    monkeypatch.setattr(I, "_qwen4_inject_kernel", fused := Mock(wraps = I._qwen4_inject_kernel))
    monkeypatch.setattr(I._QWEN4_LAST_INJECT, "slot", None, raising = False)
    monkeypatch.setattr(I._VERIFY_STATE, "lane", True, raising = False)
    assert _bits(output := I._qwen4_decode_inject(language._QWEN4_BATCH_INVARIANT_FORWARD, branch, hidden, weights), language._qwen4_inject(branch, hidden, weights)) and fused.call_count == 1
    assert all(a is b for a, b in zip(I._qwen4_pending_inject(output), (branch, hidden, weights))) and I._resolved_bindings(I._QWEN4_DECODE_CONTRACT, report = False) is not None
    monkeypatch.setattr(language, "_qwen4_inject", lambda *args: args[1])
    assert I._resolved_bindings(I._QWEN4_DECODE_CONTRACT, report = False) is None


def test_the_engine_times_each_round_to_the_next_plan(qwen):
    from unsloth_zoo.mlx.generate import SamplingParams
    _, _, engine = _run(*qwen, 24, controller := _rounds_only(), SamplingParams())
    assert controller.round_overhead and engine._round_started is None


def test_qwen4_verify_speculative_engine_keeps_invariant_and_batch_rounds_with_int8_prefill(qwen4, monkeypatch):
    from unsloth_zoo.mlx import generate as G, inference as I, nax, speculative as S
    model, lm, native_type = qwen4[0], qwen4[0].language_model, type(qwen4[0].language_model)
    for k, v in (("nax_available", lambda: True), ("kernel_probe_passed", lambda *a: True), ("_INT8_PREFILL_MIN_N", 0), ("_INT8_PREFILL_MIN_K", 0)): monkeypatch.setattr(nax, k, v)
    with G.generation_mode(model, call = ("batch", "speculative"), int8_prefill = False): e_off = S.SpeculativeEngine(model, _rounds_only())
    with G.generation_mode(model, call = ("batch", "speculative"), int8_prefill = True):
        assert I._INT8_PREFILL_CHECKS.get() is True and type(lm) is native_type and type(lm).__module__ == native_type.__module__
        e_on = S.SpeculativeEngine(model, _rounds_only())
    assert (e_off._invariant, e_off._batch_rounds) == (e_on._invariant, e_on._batch_rounds) == (True, True)


def _tiny_glimmer(monkeypatch, seed, dtype):
    from mlx_vlm.models.muse_glimmer import language
    from mlx_vlm.speculative.drafters.dflash2 import dflash2 as D
    from unsloth_zoo.mlx import inference as I, speculative as S

    mx.random.seed(seed)
    lm = language.LanguageModel(language.TextConfig(
        vocab_size=80, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=16,
    )).eval()
    lm.set_dtype(dtype)
    model = D.DFlash2DraftModel(D.DFlash2Config(hidden_size=64, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=1, num_key_value_heads=1, head_dim=64, vocab_size=80, mask_token_id=0, block_size=8,
        target_layer_ids=[0, 1], conv_kernel_size=2, conv_group_size=16, selector_rank=8, selector_top_k=4)).eval()
    model.set_dtype(dtype)
    I.fused_drafter_ops(model)
    drafter = S.ContextDrafter(model, lm)
    drafter.attention_tree = drafter.sized_trees = True
    sparse = drafter._draft = I._SparseDrafter(model, lm, model.draft_block, ())
    monkeypatch.setattr(sparse, "head_shape", lambda *args: (80, 64, dtype))

    def shortlist(head, hidden, *args):
        scores = head(hidden[0])
        ids = mx.argpartition(scores, -8, axis=-1)[:, -8:]
        return ids, mx.take_along_axis(scores, ids, axis=-1)

    monkeypatch.setattr(I, "_sparse_head_candidates", shortlist)
    return lm, drafter, sparse


def test_attention_tree_short_lattice_hands_off_to_chain(monkeypatch):
    from unsloth_zoo.mlx import speculative as S

    _, drafter, sparse = _tiny_glimmer(monkeypatch, 53, mx.bfloat16)
    drafter.tree_budget = S.SizedTreeBudget({4: 0.070}, compare_chain=True)
    features = mx.random.normal((9, 128)).astype(mx.bfloat16)
    ahead, plain = [drafter.start([1, 2, 3], features[None, :3], 9)[0] for _ in range(2)]
    mx.eval(drafter.draft([], [ahead, plain], drafter.max_depth, []))
    ahead.tree_rows = 4
    assert drafter.predraft(ahead, features[3:7], mx.array(1), mx.array(17), short=True)
    assert drafter.predraft(plain, features[3:7], mx.array(1), mx.array(17))
    assert ahead.lattice.hidden.shape[1] == 3 and ahead.prefetched_tree.tokens.size == 4
    ahead.tree_rows = 0
    for tokens, hidden, offset, calls in (([12, 17], features[3:5], 5, 1), ([19, 23, 29], features[5:8], 8, 2)):
        for row in (ahead, plain):
            drafter.push(row, tokens, hidden)
        before = sparse.sparse_calls
        got = drafter.draft([], [ahead, plain], drafter.max_depth, [])
        left, right = drafter.confidence
        assert sparse.sparse_calls == before + calls
        assert mx.array_equal(got[0], got[1]) and mx.array_equal(left, right)
        for a, b in zip(ahead.cache, plain.cache, strict=True):
            assert a.offset == b.offset == offset
            for x, y in zip(a.state, b.state, strict=True):
                assert mx.array_equal(x, y)


@pytest.mark.parametrize("stop, limit, taken", [(None, 14, 14), (11, 14, 12), (11, 12, 12)])
@pytest.mark.parametrize("branched", [False, True])
def test_attention_tree_reply_ends_inside_its_last_tree(monkeypatch, stop, limit, taken, branched):
    from unsloth_zoo.mlx import inference as I, speculative as S
    from unsloth_zoo.mlx.generate import SamplingParams

    lm, drafter, _ = _tiny_glimmer(monkeypatch, 2, mx.float32)
    prompt, reply, cache = [3, 14, 15, 9, 26, 5], [], lm.make_cache()
    tokens = prompt
    for _ in range(14):
        reply.append(lm(mx.array([tokens]), cache=cache).logits[0, -1].argmax().item())
        tokens = reply[-1:]
    assert stop is None or reply.index(reply[stop]) == stop
    monkeypatch.setattr(lm.args, "max_position_embeddings", len(prompt) + 8)
    drafter.fast_verify = True
    drafter.tree_budget = S.SizedTreeBudget(dict.fromkeys(range(3, 9), 0.07), frontier=True, compare_chain=True)
    engine, rounds, drafted = S.SpeculativeEngine(lm, S.DraftController(max_depth=7), drafter), [], drafter.tree

    def tree(draft, rows):
        drafted(draft, rows)
        row, line = engine._rows[0], mx.arange(rows)
        ahead = (reply[len(row.tokens) - len(prompt) - 1:] + [0] * rows)[:rows - branched]
        parents, paths = [-1, *range(rows - 1)], [[0]]
        if branched:
            ahead.insert(1, (ahead[1] + 1) % 80)
            parents[2] = 0
        for at in range(1, rows):
            paths.append([*paths[parents[at]], at])
        rounds.append((row.remaining, rows))
        block = I.TreeBlock(mx.array([len(path) - 1 for path in paths]), mx.array([path + [0] * (rows - len(path)) for path in paths]), line * 0 - 1, line * 0 - 1)
        return I.DraftTree(mx.array(ahead, mx.int32), mx.array(parents), block, line, line * -0.01, line * 0.0)

    monkeypatch.setattr(drafter, "tree", tree)
    cache = lm.make_cache()
    hidden = mx.concatenate(lm(mx.array([prompt]), cache=cache, capture_layer_ids=[0, 1]).hidden_states, axis=-1)
    engine.add(S.EngineRow(cache, reply[0], prompt, hidden=hidden, sampling=SamplingParams(), max_tokens=limit,
                           stop_tokens=set() if stop is None else {reply[stop]}))
    got = reply[:1]
    with I.fused_centered_decoder(lm):
        while engine.rows:
            got += [token for step in engine.step() for token in step.tokens]
    assert got == reply[:taken] and rounds == [(limit - 1, 8), (limit - (8 - branched) - 1, 8)]
    assert all(entry.offset == len(prompt) + len(got) - 1 for entry in cache)


@pytest.mark.parametrize("limit", [5, 14])
@pytest.mark.parametrize("device_accept", [False, True])
def test_glimmer_round_single_chain_commits_only_through_the_token_before_eos(monkeypatch, limit, device_accept):
    from unsloth_zoo.mlx import inference as I
    from unsloth_zoo.mlx import speculative as S

    lm, drafter, _ = _tiny_glimmer(monkeypatch, 2, mx.float32)
    prompt, reply, cache = [3, 14, 15, 9, 26, 5], [], lm.make_cache()
    tokens = prompt
    for _ in range(9):
        reply.append(lm(mx.array([tokens]), cache=cache).logits[0, -1].argmax().item())
        tokens = reply[-1:]
    assert reply.index(reply[4]) == 4
    controller = type(_script(("draft", 7)))(max_depth=7, fixed_depth=True)
    controller.steps_planned = 0
    monkeypatch.setattr(drafter, "draft", lambda *args: mx.array([reply[1:8]]))
    engine, cache = S.SpeculativeEngine(lm, controller, drafter), lm.make_cache()
    if device_accept:
        engine._invariant = drafter.confidences = True
        drafter.predraft_rows = 8
        monkeypatch.setattr(drafter, "_predraft_retained", lambda *_: False)
        accept = Mock(wraps=I._checked_draft_chain_accept)
        monkeypatch.setattr(I, "_checked_draft_chain_accept", accept)
        verify = engine._verify

        def verified(inputs):
            with monkeypatch.context() as patch:
                patch.setattr(engine, "_invariant", False)
                logits, hidden, transaction = verify(inputs)
            commit = transaction.commit

            def commit_checked(prefix):
                retained = I._VERIFY_STATE.retained
                if limit == 5:
                    assert retained is not None and retained.item() == prefix[0]
                else:
                    assert retained is None
                commit(prefix)

            transaction.commit = commit_checked
            return logits, hidden, transaction

        monkeypatch.setattr(engine, "_verify", verified)
    hidden = mx.concatenate(lm(mx.array([prompt]), cache=cache, capture_layer_ids=[0, 1]).hidden_states, axis=-1)
    engine.add(S.EngineRow(cache, reply[0], prompt, hidden=hidden, max_tokens=limit, stop_tokens={reply[4]}))
    with I.fused_centered_decoder(lm):
        (step,) = engine.step()
    assert step.tokens == reply[1:5] and step.finished
    assert step.draft_n_accepted == min(7, limit - 2)
    assert all(entry.offset == len(prompt) + len(step.tokens) for entry in cache)
    if device_accept:
        accept.assert_called_once()


@pytest.mark.parametrize("prefix,window,split", [(3, 8, False), (13, 8, False), (7, 2, False), (13, 8, True)])
def test_attention_only_tree_verifies_and_commits_each_path(prefix, window, split):
    from dataclasses import replace

    from mlx_vlm.models.muse_glimmer import language
    from mlx_vlm.speculative.drafters.dflash2 import dflash2 as D
    from unsloth_zoo.mlx import inference as I, speculative as S

    mx.random.seed(72 if split else 71)
    lm = language.LanguageModel(language.TextConfig(
        vocab_size=80, hidden_size=64, intermediate_size=128, num_hidden_layers=2, sliding_window=window,
        num_attention_heads=32 if split else 4, num_key_value_heads=2, head_dim=64 if split else 16))
    lm.set_dtype(mx.float16 if split else mx.float32)
    lm.eval()
    tokens, paths = [19, 7, 31, 62, 54], [[0], [0, 1], [0, 2], [0, 2, 3], [0, 1, 4]]
    depths, ancestors = [len(path) - 1 for path in paths], [path + [0] * (3 - len(path)) for path in paths]
    block = I.TreeBlock(mx.array(depths), mx.array(ancestors), None, None)
    def prefill():
        cache = lm.make_cache()
        for token in range(prefix):
            mx.eval(lm(mx.array([[token + 3]]), cache=cache).logits)
        return cache
    with I.fused_centered_decoder(lm):
        cache = prefill()
        assert I.attention_tree_fits(lm, cache) and not I.attention_tree_fits(lm, cache[:1])
        assert prefix <= window or cache[0]._idx != cache[0].keys.shape[2]
        capture, inputs, tol = {"capture_layer_ids": [0, 1]}, mx.array([tokens]), 0.02 if split else 2e-5
        model = D.DFlash2DraftModel(D.DFlash2Config(hidden_size=64, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=1, num_key_value_heads=1, head_dim=64, vocab_size=80, mask_token_id=0, block_size=5,
            target_layer_ids=[0, 1], conv_kernel_size=2, conv_group_size=16, selector_rank=8, selector_top_k=4)).eval()
        model.set_dtype(lm.model.embed_tokens.weight.dtype)
        drafter = S.ContextDrafter(model, lm)
        drafter.attention_tree = drafter.sized_trees = True
        drafter.fast_verify, drafter.predraft_rows, drafter.tree_widths = not split, 0, (2, 5, 17)
        engine = S.SpeculativeEngine(lm, S.DraftController(max_depth=4), drafter)
        engine.add(S.EngineRow(cache, tokens[0], [], hidden=mx.ones((1, 1, 128), model.fc.weight.dtype)))
        def verify(cache):
            engine._cache = cache
            return engine._verify_tree(inputs, block, None)
        if split:
            sparse = drafter._draft = I._SparseDrafter(model, lm, model.draft_block, ())
            drafter.weight_bytes = 0
            with patch.object(engine, "_round", return_value=[[]]):
                S._warm_trees(engine, drafter, float)
            assert tuple(drafter.tree_budget.prior_work) == (5,)
            assert drafter.tree_budget._plain_prior > 0
            cache = prefill()
            engine = S.SpeculativeEngine(lm, S.DraftController(max_depth=4), drafter)
            engine.add(S.EngineRow(cache, tokens[0], [], hidden=mx.ones((1, 1, 128), model.fc.weight.dtype)))
            with patch.object(I, "_gated_prologue_verified", return_value=False):
                assert not I.attention_tree_fits(lm, cache)
            with patch.object(engine, "_hidden", side_effect=ValueError("missing taps")), pytest.raises(ValueError, match="missing taps"):
                verify(cache)
            assert [entry.offset for entry in cache] == [prefix, prefix]
            engine.controller.plan = lambda *a: S.RoundPlan("round", rows=(S.RowPlan("draft", 4),))
            row, ids = engine._rows[0], mx.arange(76, 80)
            def refuse(*args):
                assert not row.draft.ready and row.draft.cache[0].offset == 1
                before = _clone(engine._cache)
                with patch.object(I, "_gated_prologue_verified", lambda layer, *_: layer is lm.model.layers[0].self_attn):
                    try:
                        S.SpeculativeEngine._verify_tree(engine, *args)
                    finally:
                        for actual, expected in zip(engine._cache, before):
                            assert (actual.offset, getattr(actual, "_idx", None)) == (expected.offset, getattr(expected, "_idx", None))
                            assert _bits(actual.keys, expected.keys) and _bits(actual.values, expected.values)
            shortlist = lambda head, hidden, *_: (mx.broadcast_to(ids, (hidden.shape[1], ids.size)), head(hidden[0])[:, -ids.size:])
            clock = SimpleNamespace(perf_counter=iter((1., 1., 1.5, 1.5, 1.52, 1.52, 2., 2., 2.02, 2.02)).__next__)
            with (patch.object(engine, "_verify_tree", side_effect=refuse), patch.object(S, "time", clock), patch.object(sparse, "head_shape", return_value=(80, 64)),
                  patch.object(I, "_sparse_head_candidates", shortlist), patch.object(engine, "_verify", wraps=engine._verify) as chain,
                  patch.object(drafter, "draft", wraps=drafter.draft) as draft):
                got = [list(engine.step())[0].tokens[0] for _ in range(2)]
            assert [call.kwargs.get("retry", False) for call in draft.call_args_list] == [True, False]
            assert mx.min(chain.call_args_list[0].args[0][:, 1:]).item() >= 76
            reference = lm(mx.array([[tokens[0], got[0]]]), cache=prefill()).logits[0]
            assert (reference.max(axis=-1) - mx.sort(reference, axis=-1)[:, -2]).min().item() >= 0.02
            assert got == reference.argmax(axis=-1).tolist() and [entry.offset for entry in cache] == [prefix + 2] * 2
            assert engine.token_wall_cost.value == pytest.approx(0.02)
            cache = prefill()
        logits, hidden_states, txn = verify(cache)
        mx.eval(logits, hidden_states)
        txn.abort()
        assert [entry.offset for entry in cache] == [prefix, prefix]
        for row, path in enumerate(paths):
            replay_cache = prefill()
            replay = lm(mx.array([[tokens[i] for i in path]]), cache=replay_cache, **capture)
            for got, want in zip([logits, *mx.split(hidden_states, 2, axis=-1)], [replay.logits, *replay.hidden_states]):
                assert mx.allclose(got[0, row], want[0, -1], atol=tol, rtol=tol).item()
            if row in (3, 4):
                cache = prefill()
                I.tree_commit(verify(cache)[2], cache, path)
                assert [entry.offset for entry in cache] == [prefix + len(path)] * 2
                after = mx.array([[53, 23, 11]])
                assert mx.allclose(lm(after, cache=cache).logits, lm(after, cache=replay_cache).logits, atol=tol, rtol=tol).item()
        if split:
            engine._cache, reference = prefill(), prefill()
            linear = mx.array([[19, 7, 31, 62, 54, 11, 8, 21]])
            path = mx.arange(8)
            block = I.TreeBlock(path, mx.broadcast_to(path, (8, 8)), None, None)
            wide = mx.random.randint(3, 80, (1, 16), key=mx.random.key(5))
            parents, routes = [-1, 0, 0, 1, 1, 2, 3, 3, 5, 6, 8, 9, 9, 10, 12, 14], [[0]]
            for row, parent in enumerate(parents[1:], 1):
                routes.append([*routes[parent], row])
            deep = I.TreeBlock(mx.array([len(route) - 1 for route in routes]),
                               mx.array([route + [0] * (8 - len(route)) for route in routes]), None, None)
            cache = engine._cache = prefill()
            with patch.object(I.attention, "split_verify_attention", wraps=I.attention.split_verify_attention) as fused:
                logits, _, txn = engine._verify_tree(wide, deep, None)
            assert [call.kwargs["mask"].shape[0] for call in fused.call_args_list] == [16, 16]
            for row, route in enumerate(routes):
                replay_cache = prefill()
                replay = lm(wide[:, mx.array(route)], cache=replay_cache).logits
                assert mx.allclose(logits[0, row], replay[0, -1], atol=tol, rtol=tol).item(), row
            I.tree_commit(txn, cache, routes[-1])
            after = mx.array([[53, 23, 11]])
            assert mx.allclose(lm(after, cache=cache).logits, lm(after, cache=replay_cache).logits, atol=tol, rtol=tol).item()
            engine._cache = prefill()
            with patch.object(engine, "_verify", wraps=engine._verify) as causal:
                _, _, txn = engine._verify_tree(linear, block, lambda: 8)
                causal.assert_not_called()
            I.tree_commit(txn, engine._cache, [0, 1, 2])
            mx.eval(lm(linear[:, :3], cache=reference).logits)
            assert [entry.offset for entry in engine._cache] == [prefix + 3] * 2
            follow = mx.array([[53, 23]])
            assert mx.allclose(lm(follow, cache=engine._cache).logits,
                               lm(follow, cache=reference).logits, atol=tol, rtol=tol).item()
            for tensor, fast, covers, tile, wide in ((False, False, True, 16, False), (True, False, True, 8, True), (False, True, True, 16, True),
                                                     (True, True, True, 8, False), (True, True, False, 0, True), (False, True, False, 0, False)):
                for size, offered, tried in ((5, (3, 4, 5), 0), (16, (3, 4, 5, 6, 7, 8, *([16] if wide else [])), 16)):
                    companion = D.DFlash2DraftModel(replace(model.config, block_size=size))
                    with (patch.object(I, "sparse_drafter", lambda model, target, draft: I._SparseDrafter(model, target, draft, ())),
                          patch.object(I.nax, "nax_available", lambda: tensor), patch.object(I, "fast_verify_requested", lambda _: fast),
                          patch.object(I, "fast_verify_covers", lambda _: covers), patch.object(I, "lane_tile_rows", lambda _: tile)):
                        loaded = S._built(S.ContextDrafter, companion, lm, lazy=True)
                    assert loaded.attention_tree and loaded.trained_depth == size - 1 and (loaded.tree_widths, loaded.wide_rows) == (offered, tried)


def _window_prefilled(rows, *, one_by_one=False):
    from mlx_vlm.models.muse_glimmer import language

    mx.random.seed(11)
    lm = language.LanguageModel(language.TextConfig(
        vocab_size=80, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"],
        sliding_window=16, num_attention_heads=4, num_key_value_heads=2, head_dim=16)).eval()
    cache = lm.make_cache()
    for part in (mx.arange(rows)[None].split(rows, axis=1) if one_by_one else [mx.arange(rows)[None]]):
        mx.eval(lm(part * 7 % 80, cache=cache).logits)
    return lm, cache


def _same_windows(got, want, *, ordered=False):
    for a, b in zip(got, want, strict=True):
        assert type(a.offset) is int and a.offset == b.offset
        if not hasattr(b, "max_size"):
            assert all(map(_bits, a.state, b.state))
        elif ordered:
            assert a._idx == b.max_size and _bits(a.keys, b._temporal_order(b.keys)) and _bits(a.values, b._temporal_order(b.values))
        else:
            assert a._idx == b._idx and _bits(a.keys, b.keys) and _bits(a.values, b.values)


@pytest.mark.parametrize("prompt", [5, 15, 20])
@pytest.mark.parametrize("ring", [False, True])
def test_glimmer_round_reuses_partial_window_arrays(prompt, ring):
    import numpy as np
    from mlx_vlm.models.cache import CacheList
    from mlx_vlm.speculative.cache_state import start_speculative_cache
    from unsloth_zoo.mlx import inference as I

    def address(entry):
        return [np.array(a, copy=False).ctypes.data for a in (entry.keys, entry.values)]

    lm, held = _window_prefilled(prompt, one_by_one=ring)
    for width, kept in ((4, 1), (4, 2), (4, 3), (5, [0, 2, 3]), (12, 9), (12, 10)):
        count = kept if isinstance(kept, int) else len(kept)
        last = count - (width - 1) // 8 * 8
        lone = last == 1 and prompt + count >= 16
        got, want = _clone(held), _clone(held)
        for caches in (got, want):
            txn, moved = start_speculative_cache([CacheList(*caches)], width), {}
            for start in range(0, width, 8):
                mx.eval(lm(mx.arange(start, min(width, start + 8))[None], cache=caches).logits)
            for entry in caches[:2]:
                entry._extra = "verify"
            mx.eval([entry.state for entry in caches])
            mx.synchronize()
            written, shared = [address(entry) for entry in caches[:2]], None
            if isinstance(kept, list):
                moved = {id(e): tuple(mx.take(rows, mx.array(kept), axis=2) for rows in txn._rotating[id(e)].updates[0]) for e in caches[:2]}
                shared = caches[0].keys, caches[0].keys + 0
                mx.eval(shared)
            if caches is want:
                for key, rows in moved.items():
                    txn._rotating[key].updates[:] = [rows]
                txn.commit([count])
                continue
            I.commit_verified(txn, [count], moved)
            mx.eval([(entry.keys, entry.values) for entry in caches[:2]])
            if moved:
                assert _bits(*shared)
            else:
                assert ([address(entry) for entry in caches[:2]] == written) == (last > 1 or lone), (width, kept)
            assert not any("_extra" in vars(entry) for entry in caches[:2])
        _same_windows(got, want, ordered=lone)
        assert mx.allclose(lm(mx.array([[53]]), cache=got).logits, lm(mx.array([[53]]), cache=want).logits, atol=1e-4).item()


def test_glimmer_round_commits_trees_and_kept_heads():
    from mlx_vlm.models.cache import CacheList, RotatingKVCache
    from mlx_vlm.speculative.cache_state import start_speculative_cache
    from unsloth_zoo.mlx import inference as I, speculative as S

    lm, held = _window_prefilled(20)
    caches, want = _clone(held), _clone(held)
    for cur in (caches, want):
        txn = start_speculative_cache([CacheList(*cur)], 5)
        mx.eval(lm(mx.arange(5)[None], cache=cur).logits)
        with patch.object(I, "_verified_window", wraps=I._verified_window) as served:
            I.tree_commit(txn, cur, [0, 1]) if cur is caches else txn.commit([2])
        assert served.call_count == 2 * (cur is caches)
    _same_windows(caches, want)

    engine = S.SpeculativeEngine(lm, S.DraftController(max_depth=0, max_copy=4))
    first = lm(mx.array([[0]]), cache=_clone(held)).logits[0, -1].argmax().item()
    wrong = (lm(mx.array([[first]]), cache=_clone(held)).logits[0, -1].argmax().item() + 1) % 80
    engine.add(S.EngineRow(cache=held, pending=first, prompt=list(range(20)), uid=0))
    engine._rows[0].proposer = SimpleNamespace(propose=lambda *_: [wrong] * 3)
    engine.controller.plan = lambda *_: S.RoundPlan("round", rows=(S.RowPlan("copy", 3),))
    with patch.object(I, "_verified_window", wraps=I._verified_window) as served:
        list(engine.step())
    assert served.call_count == 2 and all(entry._idx == 16 for entry in held[:2])

    for kept in (1, 2):
        got, want = ([RotatingKVCache(max_size=16, keep=4)] for _ in range(2))
        for caches in (got, want):
            rows = mx.arange(24 * 32, dtype=mx.float32).reshape(1, 2, 24, 16)
            mx.eval(caches[0].update_and_fetch(rows[:, :, :20], -rows[:, :, :20]))
            txn = start_speculative_cache(caches, 4)
            mx.eval(caches[0].update_and_fetch(rows[:, :, 20:], -rows[:, :, 20:]))
            I.commit_verified(txn, [kept]) if caches is got else txn.commit([kept])
        _same_windows(got, want, ordered=kept == 1)


def test_glimmer_round_leaves_other_transactions_to_mlx_vlm(monkeypatch):
    from mlx_vlm.models.cache import CacheList, RotatingKVCache
    from mlx_vlm.speculative import cache_kernels
    from mlx_vlm.speculative.cache_state import SpeculativeCacheTransaction, start_speculative_cache
    from unsloth_zoo.mlx import inference as I

    lm, held = _window_prefilled(20)
    verified_window, served = I._verified_window, []
    monkeypatch.setattr(I, "_verified_window", lambda *a: served.append(window := verified_window(*a)) or window)

    def declined(width, lengths, change=lambda caches, txn: None, *, caches=held):
        got, want = _clone(caches), _clone(caches)
        for cur in (got, want):
            txn = start_speculative_cache([CacheList(*cur)], width)
            for start in range(0, width, 8):
                mx.eval(lm(mx.arange(start, min(width, start + 8))[None], cache=cur).logits)
            change(cur[:2], txn)
            I.commit_verified(txn, lengths) if cur is got else txn.commit(lengths)
        assert not any(served)
        _same_windows(got, want)

    class Window(RotatingKVCache):
        pass

    class Transaction(SpeculativeCacheTransaction):
        pass

    with patch.object(I, "_window_commit_bindings", side_effect=AssertionError("not a partial commit")):
        declined(4, [0])
        declined(4, [4])
    declined(4, [1], caches=_window_prefilled(10)[1])
    for width, lengths in ((10, [3]), (10, [8]), (4, [2.0]), (4, [mx.array(2)]), (4, [True])):
        declined(width, lengths)
    declined(4, [2], lambda caches, txn: [setattr(entry, "__class__", Window) for entry in caches])
    declined(4, [2], lambda caches, txn: setattr(txn, "__class__", Transaction))
    declined(4, [2], lambda caches, txn: setattr(txn, "commit", functools.partial(SpeculativeCacheTransaction.commit, txn)))
    for owner, name in ((cache_kernels, "commit_rotating_prefix"), (SpeculativeCacheTransaction, "validate"), (RotatingKVCache, "_trim")):
        with monkeypatch.context() as patched:
            stock = getattr(owner, name)
            patched.setattr(owner, name, lambda *a, stock=stock, **k: stock(*a, **k))
            declined(4, [2])


def test_glimmer_round_restores_the_transaction_after_a_failed_commit():
    from mlx_vlm.models.cache import CacheList
    from mlx_vlm.speculative.cache_state import _RotatingCacheTransaction, start_speculative_cache
    from unsloth_zoo.mlx import inference as I

    lm, held = _window_prefilled(20)
    for fails_at in ("validate", "commit"):
        got, want = _clone(held), _clone(held)
        for cur in (got, want):
            txn = start_speculative_cache([CacheList(*cur)], 4)
            mx.eval(lm(mx.arange(4)[None], cache=cur).logits)
            second = txn._rotating[id(cur[1])]
            setattr(second, fails_at, Mock(side_effect=RuntimeError("rejected")))
            with pytest.raises(RuntimeError, match="rejected"):
                I.commit_verified(txn, [2]) if cur is got else txn.commit([2])
            assert txn.active and all(type(rotation) is _RotatingCacheTransaction for rotation in txn._rotating.values())
            if fails_at == "commit":
                txn.abort()
            else:
                del second.validate
                I.commit_verified(txn, [1]) if cur is got else txn.commit([1])
        _same_windows(got, want, ordered=fails_at == "validate")


@pytest.mark.parametrize("prefix,window,split,first_type,head", [
    (3, 8, False, "sliding_attention", 1),
    (13, 8, False, "sliding_attention", 1),
    (13, 8, True, "sliding_attention", 1),
    (13, 8, False, "full_attention", 2),
])
def test_attention_tree_sizes_itself_after_its_first_layers(prefix, window, split, first_type, head, monkeypatch):
    from mlx_vlm.models.muse_glimmer import language
    from unsloth_zoo.mlx import inference as I, speculative as S

    monkeypatch.setattr(I, "_TREE_HEAD_LAYERS", head)
    mx.random.seed(80 + split)
    layer_types = [first_type, "sliding_attention", "sliding_attention", "full_attention"]
    sliding = layer_types.count("sliding_attention")
    lm = language.LanguageModel(language.TextConfig(
        vocab_size=80, hidden_size=64, intermediate_size=128, num_hidden_layers=4, sliding_window=window, layer_types=layer_types,
        num_attention_heads=32 if split else 4, num_key_value_heads=2, head_dim=64 if split else 16))
    lm.set_dtype(mx.float16 if split else mx.float32)
    lm.eval()
    paths = [[0], [0, 1], [0, 2], [0, 1, 3], [0, 2, 4], [0, 2, 4, 5], [0, 1, 3, 6], [0, 2, 7]]
    none, line = mx.full((8,), -1, mx.int32), mx.arange(8, dtype=mx.int32)
    tree = I.TreeBlock(mx.array([len(path) - 1 for path in paths]), mx.array([path + [0] * (4 - len(path)) for path in paths]), none, none)
    chain = I.TreeBlock(line, mx.broadcast_to(line, (8, 8)), none, none)
    inputs, follow, tol = mx.array([[19, 7, 31, 62, 54, 11, 45, 29]]), mx.array([[53, 23, 11]]), 0.02 if split else 2e-5
    def close(a, b):
        return a.shape == b.shape and mx.allclose(a, b, atol=tol, rtol=tol).item()

    def prefill():
        cache = lm.make_cache()
        for token in range(prefix):
            mx.eval(lm(mx.array([[token + 3]]), cache=cache).logits)
        return cache

    def verified(block, size, rows=8):
        cache = prefill()
        ask = None if size is None else (lambda: size(cache))
        out, txn = I.verify_attention_tree(lm, inputs[:, :rows], cache, block.first(rows), ask, require_split=split, capture_layer_ids=[0, 3])
        return cache, out, txn

    def same_after(got, want):
        for a, b in zip(got, want, strict=True):
            assert (a.offset, getattr(a, "_idx", None)) == (b.offset, getattr(b, "_idx", None)) and all(map(close, a.state, b.state))
        assert close(lm(follow, cache=got).logits, lm(follow, cache=want).logits)

    with I.fused_centered_decoder(lm):
        for block, width, path in ((tree, 5, [0, 1, 2, 3, 4]), (tree, 5, [0, 2, 4]), (tree, 5, [0, 1]), (tree, 8, [0, 2, 7]), (chain, 5, [0, 1, 2, 3, 4])):
            asked = []
            with patch.object(I, "_submit", wraps=I._submit) as submit, patch.object(I, "_split_tree_attention", wraps=I._split_tree_attention) as masked:
                got, out, txn = verified(block, lambda cache: asked.append(([entry.offset for entry in cache], submit.call_count)) or width)
            assert asked == [([prefix + 8] * head + [prefix] * (4 - head), layer_types[:head - 1].count("sliding_attention") + 1)]
            assert masked.call_count == (head if block is chain else 4)
            want, reference, stock = verified(block, None, width)
            assert close(out.logits, reference.logits) and all(map(close, out.hidden_states, reference.hidden_states))
            for invalid in ([0, width], list(range(width + 1))):
                with pytest.raises(ValueError):
                    txn.commit_path(invalid)
            with patch.object(I._DeferredWindow, "commit", autospec=True, side_effect=I._DeferredWindow.commit) as kept:
                txn.commit_path(path)
            assert kept.call_count == (sliding if len(path) < width else 0)
            stock.commit_path(path)
            views = [weakref.ref(view) for view in txn.views]
            gc.disable()
            try:
                del txn
                assert not any(view() for view in views)
            finally:
                gc.enable()
            same_after(got, want)

        before = prefill()
        failures = [(S._TreeCut, Mock(side_effect=S._TreeCut())), (ValueError, lambda _: 0), (ValueError, lambda _: 9)]
        if not split and head == 1:
            failures.append((I._AttentionTreeUnavailable, lambda _: 1))
        for error, size in failures:
            cache = prefill()
            with pytest.raises(error):
                I.verify_attention_tree(lm, inputs, cache, tree, lambda: size(cache), require_split=split)
            _same_windows(cache, before)
        if split:
            with patch.object(I.attention, "split_tree_attention_ready", side_effect=[True] * head + [False] * 4), pytest.raises(I._AttentionTreeUnavailable):
                verified(chain, lambda _: 5)
        elif head == 1:
            for owner, name, value in ((type(lm.model.layers[0]), "_unsloth_centered_cut", False),
                                       (I, "_window_commit_bindings", lambda: None)):
                with patch.object(owner, name, value):
                    got, out, txn = verified(tree, lambda cache: asked.append([entry.offset for entry in cache]) or 5)
                want, reference, stock = verified(tree, None, 5)
                assert asked[-1] == [prefix] * 4 and close(out.logits, reference.logits)
                txn.commit_path([0, 2, 4])
                stock.commit_path([0, 2, 4])
                same_after(got, want)


def test_ranked_head_exact_bounds_and_lifecycle():
    import gc, weakref
    import mlx.nn as nn
    import numpy as np
    from unsloth_zoo.mlx import inference as I, matmul, nax, speculative as S

    assert matmul.ranked_head_supported(256, 256, 64, 8, "affine", mx.bfloat16) == nax.nax_available()
    assert not matmul.ranked_head_supported(256, 256, 64, 4, "affine", mx.bfloat16)
    assert not matmul.ranked_head_supported(256, 18 * 64, 64, 8, "affine", mx.bfloat16)   # its full head adds the bias otherwise
    positions = mx.array([-1, 0, 1, 7, 2 ** 31 - 2], mx.int32)
    for seed in (0, 37, 2 ** 64 - 1):
        assert mx.array_equal(S._ranked_position_keys(seed, positions), S._position_keys(seed, positions)).item(), seed
    if not nax.nax_available():
        return

    N, K = 4096, 256
    key = mx.random.key(0)
    dense = mx.random.normal((N, K), key=key).astype(mx.bfloat16) * 0.25
    boost = mx.array(np.linspace(0.0, 1.5, 24, dtype=np.float32), mx.bfloat16)[:, None]
    dense = mx.concatenate([dense[:-24], dense[-24:] + boost], axis=0)
    w, scales, biases = mx.quantize(dense, group_size=64, bits=8)
    mx.eval(w, scales, biases)
    planes = matmul.ranked_head_build(w, scales, biases, group_size=64)

    settled, compiled = {}, set()
    I._RANKED_HEAD_SEEN.clear()

    def check_case(x, *, top_k, temperature, top_p=1.0, min_p=0.0, seed=1, seeds=None, force_fallback=False):
        keys = None if temperature == 0 else S._position_keys(seed, mx.arange(x.shape[0], dtype=mx.int32))
        ref_logits = matmul.lane_qmm(x, w, scales, biases, 64, 8, output_dtype=mx.float32)
        ref = (mx.argmax(ref_logits - mx.logsumexp(ref_logits, axis=-1, keepdims=True), axis=-1).astype(mx.uint32)
               if temperature == 0
               else I._sampled_top_k_logits(ref_logits, keys, top_k, temperature, top_p, min_p,
                                            norm=mx.logsumexp(ref_logits, axis=-1))[0])
        tok, unc = matmul.ranked_head_draw(x, *planes, top_k=top_k, temperature=temperature,
                                           top_p=top_p, min_p=min_p, keys=keys, seed_tokens=seeds,
                                           group_size=64, force_fallback=force_fallback)
        mx.eval(ref, tok, unc)
        got, u = tok.tolist(), unc.tolist()
        settled[top_k] = settled.get(top_k, 0) + len(u) - sum(u)
        if any(u):
            req = I._RankedHeadRequest(top_k, temperature, top_p, min_p, keys, seeds, [], force_fallback)
            fb_head = type("_H", (dict,), {"group_size": 64, "bits": 8})(weight=w, scales=scales, biases=biases)
            I._ranked_head_first_use("draw", x, fb_head, req)   # the round's own kernels came first
            work = I.first_use_work()
            fb = I._ranked_head_fallback(fb_head, x, req, keys)
            kernels = (x.shape[0], top_k, 0 < top_p < 1, min_p > 0)
            assert I.first_use_work() - work == (kernels not in compiled)
            compiled.add(kernels)
            mx.eval(fb)
            for idx, flag in enumerate(u):
                if flag:
                    got[idx] = fb[idx].item()
        assert got == ref.tolist()
        return u

    for rows in (3, 5, 8):
        x = mx.random.normal((rows, K), key=mx.random.key(10 + rows)).astype(mx.bfloat16)
        hi_seeds = mx.arange(N - 24, N, dtype=mx.uint32)
        for seeds in (hi_seeds, None):
            assert not any(check_case(x, top_k=0, temperature=0.0, seeds=seeds))
        for seed in (1, 17, 99):
            for k, temp, tp, mp in ((20, 1.0, 0.95, 0.0), (20, 0.7, 0.80, 0.0), (64, 0.6, 0.95, 0.0), (20, 1.0, 0.95, 0.05),
                                    (20, 1.0, 1.0, 0.0), (1, 1.0, 0.95, 0.0)):
                check_case(x, top_k=k, temperature=temp, top_p=tp, min_p=mp, seed=seed, seeds=hi_seeds)
    assert min(settled[20], settled[64]) > 0
    x_zero = mx.zeros((3, K), mx.bfloat16)
    check_case(x_zero, top_k=0, temperature=0.0)
    check_case(x_zero, top_k=20, temperature=1.0, top_p=0.95, seed=7)
    u_fb = check_case(mx.ones((5, K), mx.bfloat16), top_k=20, temperature=1.0, top_p=0.95, force_fallback=True)
    for _ in range(2):
        check_case(mx.ones((5, K), mx.bfloat16), top_k=20, temperature=1.0, top_p=0.95, min_p=0.05, force_fallback=True)
    assert all(u_fb)

    # Adversarial 1-ULP bound check: tile 0 unseeded, token 0 saturates Cauchy-Schwarz and ties token 32 (lower id wins).
    Na, Ga = 2080, 4
    codes = np.zeros((Na, K), dtype=np.uint8)
    sc_a = np.zeros((Na, Ga), dtype=np.float32)
    bi_a = np.zeros((Na, Ga), dtype=np.float32)
    sc_a[[0, 32, 33]] = 2.0 ** -10
    sa = mx.array(sc_a, mx.bfloat16)
    xa = mx.ones((3, K), mx.bfloat16)
    seeds = mx.arange(32, Na, 32, dtype=mx.uint32)
    for step, code in enumerate((7, 3)):
        codes[[0, 32, 33]] = code
        wa = mx.array(codes).view(mx.uint32)
        la, ta, norms, source = matmul.ranked_head_build(wa, sa, sa * (-code * 0.5))
        tok, unc = matmul.ranked_head_draw(xa, la, ta, norms, source, top_k=0, temperature=0.0, seed_tokens=seeds)
        assert tok.tolist() == [0] * 3 and unc.tolist() == [1] * 3
        raw = np.float32(16.0 * code * 0.5 * (2.0 ** -10))
        bad = np.array(norms)
        bad[step, 0] = np.nextafter(raw, np.float32(0.0))
        tok, _ = matmul.ranked_head_draw(xa, la, ta, mx.array(bad), source, top_k=0, temperature=0.0, seed_tokens=seeds)
        assert tok.tolist() == [32] * 3

    # Tokens 18 and 19 tie only once the normalizer is subtracted, right at the top_p cutoff: the full sampler decides.
    bi_a[:] = 0
    bi_a[:, 0] = -24
    bi_a[:21, 0] = [0.5] * 18 + [2.0 ** -24, 0, -8]
    planes = matmul.ranked_head_build(mx.zeros_like(wa), mx.full(sa.shape, 2.0 ** -20, mx.bfloat16), mx.array(bi_a, mx.bfloat16))
    x_tie = mx.broadcast_to((mx.arange(K) == 0).astype(mx.bfloat16), (5, K))
    keys = S._position_keys(37, mx.arange(5, dtype=mx.int32))
    for tp, want in ((0.95, 1), (0.93, 0)):
        _, unc = matmul.ranked_head_draw(x_tie, *planes, top_k=20, temperature=1.0, top_p=tp, keys=keys)
        assert unc.tolist() == [want] * 5, tp

    # Heads whose rounding picks the leader: group sums bf16 parts cannot hold (whole 16s, a tail), and cancelling code and bias terms.
    def check_rounding(groups, codes, bias, x):
        ws = mx.array(codes.reshape(2048, groups * 16, 4)).view(mx.uint32).reshape(2048, groups * 16)
        ss, bs = mx.full((2048, groups), 2.0 ** -9, mx.bfloat16), mx.array(bias, mx.bfloat16)
        packed = matmul.ranked_head_build(ws, ss, bs, group_size=64)
        for rows in (3, 5, 8):
            xs = mx.broadcast_to(mx.array(x.reshape(-1), mx.bfloat16), (rows, groups * 64))
            full = mx.argmax(matmul.lane_qmm(xs, ws, ss, bs, 64, 8, output_dtype=mx.float32), axis=-1)
            tok, unc = matmul.ranked_head_draw(xs, *packed, top_k=0, temperature=0.0)
            assert all(u or t == want for t, u, want in zip(tok.tolist(), unc.tolist(), full.tolist())), (groups, rows, tok, unc, full)

    for groups, held, lead in ((16, slice(0, 15), 2.0 ** -10), (20, slice(16, 19), 2.0 ** -13)):
        codes, bias, group = np.zeros((2048, groups, 64), np.uint8), np.full((2048, groups), -0.25, np.float32), np.zeros((groups, 64), np.float32)
        bias[:2] = 0
        codes[0, held], bias[0, held], bias[1, -1] = 128, -0.25, lead
        group[held], group[held, 0], group[held, 1], group[-1, 0] = 1, 2.125, 2.0 ** -11, 1
        check_rounding(groups, codes, bias, group)
    codes, bias, group = np.zeros((2048, 64, 64), np.uint8), np.full((2048, 64), -1.0, np.float32), np.zeros((64, 64), np.float32)
    bias[:2] = 0
    codes[:2, :32], bias[:2, :32], codes[1, 32:, 0] = 128, -0.25, 1
    group[:32], group[32:, 0] = 1, 2.0 ** -9
    check_rounding(64, codes, bias, group)

    head = nn.QuantizedLinear(K, N, bias=False, group_size=64, bits=8)
    head.weight, head.scales, head.biases = w, scales, biases
    first_work = I.first_use_work()
    held = I._ranked_head_cache(head, N, K)
    assert held is not None and I.first_use_work() == first_work + 1
    assert I._ranked_head_cache(head, N, K) is held and I.first_use_work() == first_work + 1
    head.scales = mx.zeros_like(scales)
    previous = weakref.ref(head.scales)
    swapped = I._ranked_head_cache(head, N, K)
    assert swapped is not held
    swapped_lead = weakref.ref(swapped[0])
    del swapped
    head.scales = scales
    gc.collect()
    assert previous() is None and swapped_lead() is None
    assert "_unsloth_ranked_head_copy" not in vars(head)
    held = I._ranked_head_cache(head, N, K)
    ref_lead = weakref.ref(held[0])
    del held, head
    gc.collect()
    assert ref_lead() is None


def test_ranked_head_extreme_operands_and_candidate_overflow(monkeypatch):
    from unsloth_zoo.mlx import matmul, nax

    if not nax.nax_available():
        return
    n, k = 4096, 256
    assert not matmul.ranked_head_supported(n, 512 * 64, 64, 8, "affine", mx.bfloat16)
    w = mx.full((n, k // 4), 0x08080808, mx.uint32)
    w[37] = 0x10101010
    bias = mx.zeros((n, 4), mx.bfloat16)
    for power in (-40, 40):
        scale = mx.full(bias.shape, 2.0 ** power, mx.bfloat16)
        packed = matmul.ranked_head_build(w, scale, bias)
        x = mx.full((3, k), 2.0 ** -power, mx.bfloat16)
        tok, unc = matmul.ranked_head_draw(x, *packed, top_k=0, temperature=0.0)
        assert tok.tolist() == [37] * 3 and not any(unc.tolist())
        x[1, 3] = 2.0 ** -76
        x[2, 7] = 2.0 ** 63
        _, unc = matmul.ranked_head_draw(x, *packed, top_k=0, temperature=0.0)
        assert unc.tolist() == [0, 1, 1]
    assert matmul.ranked_head_build(w, mx.full(scale.shape, 2.0 ** -76, mx.bfloat16), bias) is None
    assert matmul.ranked_head_build(w, scale, mx.full(bias.shape, 2.0 ** 63, mx.bfloat16)) is None
    monkeypatch.setattr(matmul, "_RANKED_HEAD_MAX_TRIP", 1)
    # Keep the unique winner even if the queue is silently truncated.
    _, unc = matmul.ranked_head_draw(mx.ones_like(x), *packed, top_k=0, temperature=0.0, seed_tokens=mx.array([37]))
    assert unc.tolist() == [1] * 3


def test_merged_last_token_keeps_drafter_features_including_last_row(qwen, monkeypatch):
    from mlx_vlm.models.cache import make_prompt_cache
    from unsloth_zoo.mlx import speculative
    model, ids, ar = qwen[0], qwen[1], __import__("mlx_vlm.generate.ar", fromlist=["ar"])
    [monkeypatch.setattr(ar, n, getattr(ar, n)) for n in ("run_speculative_rounds", "SpeculativePrefill", "_chunked_prefill_enabled")]; speculative.install_speculative_seam()
    lm, seen, orig = model.language_model, [], type(model.language_model).__call__
    monkeypatch.setattr(type(lm), "__call__", functools.wraps(orig)(lambda self, *a, **kw: (seen.append(kw["inputs_embeds"].shape[1]) if kw.get("inputs_embeds") is not None else None, orig(self, *a, **kw))[1]))
    ctx = type("_Ctx", (speculative.ContextDrafter,), {"__init__": lambda s: None, "target_language": lambda s: None})()
    ctx.model, ctx.kind, ctx.context_rows, ctx.max_lag, prompt = SimpleNamespace(config=SimpleNamespace(target_layer_ids=[0, 1])), "dflash", None, 1, ids[0][:25]
    def admit(merged):
        seen.clear(); draft = speculative.SpeculativeDraft(speculative.DraftController(max_depth=2, max_copy=4), ctx)
        with monkeypatch.context() as p:
            if not merged: p.setattr(speculative, "_overlapped_prefill", lambda _: None)
            row, lp = draft.admit(model, speculative.EngineRow(None, 0, prompt), mx.array([prompt]), prompt_cache=make_prompt_cache(lm), prefill_step_size=16)
        return row, lp, list(seen)
    (s_row, s_lp, s_calls), (m_row, m_lp, m_calls) = admit(False), admit(True)
    assert s_calls == [16, 8, 1] and m_calls == [16, 9] and m_row.pending == s_row.pending and abs(m_lp - s_lp) < 0.05 and m_row.hidden.shape == s_row.hidden.shape and m_row.hidden.shape[1] == len(prompt) and mx.allclose(m_row.hidden.astype(mx.float32), s_row.hidden.astype(mx.float32), atol=5e-2, rtol=2e-2).item()
