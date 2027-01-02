# SPDX-License-Identifier: AGPL-3.0-only
import contextlib
from contextvars import ContextVar
import functools
from importlib import metadata
import re
import sys
import time
import types
from unittest.mock import Mock, patch

import pytest
try:
    import mlx.core as mx
    import mlx.nn as nn
    _METAL = mx.metal.is_available()
except Exception:  # module-level nn.Module subclasses below need mlx to exist
    pytest.skip("requires mlx", allow_module_level=True)
metal_only = pytest.mark.skipif(not _METAL, reason="requires Apple Silicon Metal")
# Imports can succeed against the shim installed during collection (test_mlx_attention_metal.py).
from mlx_simulation import mlx_is_simulated  # noqa: E402

_HAS_REAL_MLX = not mlx_is_simulated()
real_mlx_only = pytest.mark.skipif(
    not _HAS_REAL_MLX, reason="needs real mlx.nn; the simulation has no set_dtype or Sequential"
)


def _nax_available():
    if not _METAL:
        return False
    from unsloth_zoo.mlx import nax
    return nax.nax_available()


def _stock_qmm_mirrored():
    if _METAL: from unsloth_zoo.mlx import nax
    return _METAL and nax.stock_qmm_mirrored()


# NAX needs MetalPerformancePrimitives: not built on macOS 15, not loaded on paravirtual/pre-M5 GPUs.
nax_only = pytest.mark.skipif(not _nax_available(), reason="requires an Apple GPU with neural accelerators")
MODEL = "mlx-community/SmolLM-135M-Instruct-4bit"
VLM_MODEL = "mlx-community/FastVLM-0.5B-bf16"
QWEN_VLM_MODEL = "mlx-community/Qwen3.5-0.8B-bf16"
QWEN_VLM_4BIT_MODEL = "mlx-community/Qwen3.5-0.8B-4bit"

class _CompileBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear, self.dropout, self.seen_states = nn.Linear(8, 8), nn.Dropout(0.2), []
    def __call__(self, hidden):
        self.seen_states.append((self.training, hasattr(type(self), "_orig_call")))
        return self.dropout(nn.relu(self.linear(hidden)))

class _CompileLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed, self.layers, self.proj = (
            nn.Embedding(16, 8), [_CompileBlock()], nn.Linear(8, 16, bias=False))
    def make_cache(self):
        return []
    def __call__(self, tokens, cache=None):
        return self.proj(self.layers[0](self.embed(tokens)))

def _current_limit(name, expected):
    setter = getattr(mx, f"set_{name}_limit")
    current = setter(expected)
    setter(current)
    return current

@metal_only
def test_generation_mode_restores_flags_and_limits_when_nested_or_raised():
    from unsloth_zoo.mlx.generate import generation_mode
    model = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.2))
    model.train()
    model.modules()[-1]._set_training_mode(False)
    original_training = [module.training for module in model.modules()]
    recommended = int(mx.device_info()["max_recommended_working_set_size"])
    targets = {
        "memory": int(recommended * 0.75),
        "cache": int(recommended * 0.10),
        "wired": int(recommended * 0.50),
    }
    previous = {
        name: getattr(mx, f"set_{name}_limit")(value)
        for name, value in targets.items()
    }
    try:
        with pytest.raises(RuntimeError, match="injected"):
            with generation_mode(model):
                assert all(not module.training for module in model.modules())
                inner = nn.Linear(4, 4)
                inner.train()
                with generation_mode(inner):
                    assert inner.training is False
                assert inner.training is True
                changed = {
                    "memory": int(recommended * 0.65),
                    "cache": int(recommended * 0.05),
                    "wired": int(recommended * 0.40),
                }
                for name, value in changed.items():
                    getattr(mx, f"set_{name}_limit")(value)
                    assert _current_limit(name, value) == value
                raise RuntimeError("injected")
        assert [module.training for module in model.modules()] == original_training
        for name, target in targets.items():
            assert _current_limit(name, target) == target
    finally:
        for name, value in previous.items():
            getattr(mx, f"set_{name}_limit")(value)

@metal_only
@pytest.mark.parametrize("case", ["evaluating", "training", "override", "instance", "instance_mode", "delegated", "walk", "untracked"])
def test_generation_mode_switches_to_eval_only_where_that_changes_something(case, monkeypatch):
    from unsloth_zoo.mlx.generate import generation_mode
    Override = type("Override", (nn.Linear,), {"_set_training_mode": lambda self, mode: nn.Linear._set_training_mode(self, mode)})
    model = nn.Sequential(nn.Linear(4, 4), (Override if case == "override" else nn.Linear)(4, 4))
    model.eval()
    if case == "training":
        model.layers[1].train()
    calls, train = [], nn.Module.train
    monkeypatch.setattr(nn.Module, "train", lambda self, mode = True: calls.append(mode) or train(self, mode))
    if case == "instance":
        model.eval = lambda: calls.append(False) or train(model, False)
    elif case == "instance_mode":
        model.layers[1]._set_training_mode = lambda mode: nn.Module._set_training_mode(model.layers[1], mode)
    elif case == "delegated":   # switches bound to a module the walk does not reach
        inner = nn.Linear(4, 4)
        model.eval, model.train = inner.eval, inner.train
    elif case == "walk":   # a walk that leaves out what eval() would reach
        model.named_modules = lambda: [("", model)]
    elif case == "untracked":   # a module with no flag to snapshot, which eval() would give one
        del model.layers[1].__dict__["_training"]
    with generation_mode(model):
        assert not any(module.training for module in model.modules())
    assert calls == ([] if case == "evaluating" else [False]) and model.layers[1].training is (case == "training")


@metal_only
def test_batched_greedy_matches_sequential_and_preserves_sampled_ids():
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    import unsloth_zoo.mlx.generate as generate_module
    from unsloth_zoo.mlx.generate import (
        GenerationDefaults,
        GenerationRequest,
        generate_batch,
    )
    model, tokenizer = load(MODEL)
    generate_module._ARRAYS_CACHE_ADVANCE_RESOLVED = False
    requests = [
        GenerationRequest(prompt="The capital of France is", max_tokens=8),
        GenerationRequest(prompt="Two plus two equals", max_tokens=8),
    ]
    defaults = GenerationDefaults()
    order = []
    real_install = generate_module._install_arrays_cache_advance_fix
    real_adapter_stream = generate_module._TextBatchAdapter.stream

    def record_install():
        order.append("install")
        return real_install()

    def record_stream(self, requests):
        order.append("stream")
        return real_adapter_stream(self, requests)

    generate_module._install_arrays_cache_advance_fix = record_install
    generate_module._TextBatchAdapter.stream = record_stream
    try:
        batched = generate_batch(model, tokenizer, requests, defaults=defaults)
    finally:
        generate_module._install_arrays_cache_advance_fix = real_install
        generate_module._TextBatchAdapter.stream = real_adapter_stream
    from mlx_lm.models.cache import ArraysCache
    assert order == ["install", "stream"]
    assert generate_module._ARRAYS_CACHE_ADVANCE_RESOLVED
    assert isinstance(ArraysCache.left_padding, property)
    sequential = []
    for request in requests:
        prompt_ids = tokenizer.encode(request.prompt, add_special_tokens=False)
        events = list(stream_generate(
            model,
            tokenizer,
            prompt_ids,
            max_tokens=request.max_tokens,
            sampler=make_sampler(temp=0.0),
        ))
        token_ids = [
            int(event.token) for event in events
            if event.finish_reason != "stop"
        ]
        logprobs = [float(event.logprobs[event.token].item()) for event in events
                    if event.finish_reason != "stop"]
        text = "".join(event.text for event in events)
        sequential.append((token_ids, logprobs, events[-1].finish_reason, text))
    for result, (token_ids, logprobs, reason, text) in zip(batched, sequential):
        assert result.token_ids == token_ids
        assert result.logprobs == pytest.approx(logprobs, abs=0.02)
        assert result.finish_reason == reason
        assert result.text == text
    from unsloth_zoo.mlx.loader import _patch_mlx_saving
    _patch_mlx_saving(model, tokenizer)
    smoke = model.fast_generate([request.prompt for request in requests], max_tokens=2)
    assert len(smoke) == 2 and all(result.token_ids for result in smoke)

@metal_only
def test_compiled_training_state_survives_generation(monkeypatch):
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx.generate import (
        GenerationRequest, SamplingParams, generate_batch,
    )
    from unsloth_zoo.mlx.utils import (
        apply_gradient_checkpointing, gradient_checkpointing_bypassed, remove_gradient_checkpointing,
    )
    model, optimizer = _CompileLM(), optim.SGD(learning_rate=1e-2)
    optimizer.init(model.trainable_parameters())
    loss_and_grad = nn.value_and_grad(
        model, lambda current, x, y: nn.losses.cross_entropy(
            current(x), y, reduction="mean"),
    )
    def step(x, y):
        loss, gradients = loss_and_grad(model, x, y)
        optimizer.update(model, gradients)
        return loss
    state = [model.state, optimizer.state, mx.random.state]
    compiled_step = mx.compile(step, inputs=state, outputs=state)
    x, y = mx.array([[1, 2, 3]]), mx.array([[2, 3, 4]])
    tokenizer = type("Tok", (), {"eos_token_ids": [0], "decode": lambda _, ids: str(ids)})()
    apply_gradient_checkpointing(model)
    try:
        mx.eval(state, before := compiled_step(x, y))
        def snapshot():
            return [(name, value.tolist()) for name, value in tree_flatten(model.parameters())]
        state_after_train = snapshot()
        model.train()
        model.layers[0].seen_states.clear()
        def sample(seed):
            mx.random.seed(seed)
            return generate_batch(model, tokenizer, [GenerationRequest(
                prompt_token_ids=[1, 2], max_tokens=3,
                sampling=SamplingParams(temperature=0.7))])[0].token_ids
        real, wrapped = mx.checkpoint, []
        monkeypatch.setattr(mx, "checkpoint", lambda fn: wrapped.append(fn) or real(fn))
        # Sampling consumes the global RNG stream, so the same seed reproduces.
        result, repeat = [types.SimpleNamespace(token_ids=sample(11))], sample(11)
        assert not wrapped and model.eval()(x) is not None and len(wrapped) == 1
        with gradient_checkpointing_bypassed(): assert model.train()(x) is not None and len(wrapped) == 2  # noqa: E701
        assert result[0].token_ids and repeat == result[0].token_ids
        assert snapshot() == state_after_train
        assert (False, True) in model.layers[0].seen_states
        assert hasattr(_CompileBlock, "_orig_call")
        assert all(module.training for module in model.modules())
        mx.eval(state, after := compiled_step(x, y))
        assert snapshot() != state_after_train
        assert optimizer.state["step"].item() == 2
        assert all(mx.isfinite(value).item() for value in (before, after))
    finally:
        remove_gradient_checkpointing(model)


@metal_only
@pytest.mark.parametrize("seed", [None, 42])
def test_ordered_filter_preserves_masks_draws_and_fallback(monkeypatch, seed):
    from mlx_lm import sample_utils as utils
    from unsloth_zoo.mlx import generate as engine, inference

    if mx.__version__ != "0.33.0" or not inference._resolved_bindings(engine._SAMPLING_ORDER, report=False):
        pytest.skip("requires the checked Metal sampling order")
    params = engine.SamplingParams(temperature=.85, top_p=.75, top_k=5, seed=seed)
    ordered = engine._ordered_filter(utils, params, utils.make_sampler)
    assert ordered is not None and engine._ordered_filter(utils, params, lambda: None) is None
    assert engine._ordered_filter(utils, engine.SamplingParams(1., .9, 20, .1), utils.make_sampler) is None
    assert engine._ordered_filter(utils, engine.SamplingParams(1., 1e-60, 20), utils.make_sampler) is None
    assert ordered(mx.zeros((2, 32768))) is None and ordered(mx.zeros((1, 4))) is None
    with mx.stream(mx.cpu):
        assert ordered(mx.zeros((1, 32768))) is None
    with mx.config.scoped_update(MLX_METAL_RUNTIME_COMPILE=0):
        assert ordered(mx.zeros((1, 32768))) is None
    ids = mx.arange(32768)[None]
    rows = []
    for dtype in (mx.float32, mx.float16, mx.bfloat16):
        for logits in (ids % 19, mx.where(ids % 14999 == 8, 5., -mx.inf), mx.where(ids == 21, 12., 0.),
                       mx.where(ids >= 24107, (24107 - ids) * .2, -mx.inf)):
            row = (logits - mx.logsumexp(logits.astype(mx.float32), axis=-1, keepdims=True)).astype(dtype)
            rows.append(row)
            stock = utils.apply_top_k(utils.apply_top_p(row, .75), 5)
            assert mx.array_equal(ordered(row).view(mx.uint8), stock.view(mx.uint8)).item()
    assert not mx.array_equal(ordered(rows[-1]), utils.apply_top_p(utils.apply_top_k(rows[-1], 5), .75)).item()

    def draws(fn):
        mx.random.seed(401)
        return [fn(row).item() for row in rows] + [mx.random.uniform().item()]

    stock = engine._seeded_sampler(utils, params) if seed else utils.make_sampler(temp=.85, top_p=.75, top_k=5)
    candidate = engine._sampler_for(utils, params, utils.make_sampler)
    with patch.object(engine, "_ordered_filter", wraps=engine._ordered_filter) as factory:
        monitored = Mock(wraps=ordered)
        factory.return_value = monitored
        assert draws(engine._sampler_for(utils, params, utils.make_sampler)) == draws(stock)
        assert monitored.call_count == len(rows)
    hooked = Mock(wraps=utils.apply_top_p)
    monkeypatch.setattr(utils, "apply_top_p", hooked)
    assert ordered(rows[0]) is None
    candidate(rows[-1]).item()
    hooked.assert_called_once()


@metal_only
@pytest.mark.parametrize("seed", [None, 42])
@pytest.mark.parametrize("vlm", [False, True])
def test_batched_replies_use_the_ordered_filter_and_keep_their_tokens(monkeypatch, vlm, seed):
    from unsloth_zoo.mlx import generate as engine, inference

    if mx.__version__ != "0.33.0" or not inference._resolved_bindings(engine._SAMPLING_ORDER, report=False):
        pytest.skip("requires the checked Metal sampling order")
    sampling = engine.SamplingParams(temperature=1., top_p=.95, top_k=20, seed=seed)
    if vlm:
        from PIL import Image
        from mlx_vlm import load
        from mlx_vlm.prompt_utils import apply_chat_template
        model, processor = load(VLM_MODEL)
        model._is_vlm_model = True
        requests = [engine.GenerationRequest(
            prompt=apply_chat_template(processor, model.config, "Describe the picture.", num_images=1),
            image=Image.new("RGB", (64, 64), "red"), sampling=sampling)]
    else:
        from mlx_lm import load
        model, processor = load(MODEL)
        requests = [engine.GenerationRequest(prompt=p, sampling=sampling) for p in ("Once upon a time", "The sea is")]
    build, served = engine._ordered_filter, []

    def counted(*args):
        ordered = build(*args)

        def apply(x):
            result = ordered(x)
            served.append(result is not None)
            return result
        return apply

    def tokens(factory):
        monkeypatch.setattr(engine, "_ordered_filter", factory)
        mx.random.seed(7)
        results = engine.generate_batch(model, processor, requests, defaults=engine.GenerationDefaults(max_tokens=16))
        return [result.token_ids for result in results]

    fast = tokens(counted)
    assert served and all(served)
    assert fast == tokens(lambda *_: None)


@metal_only
def test_16bit_filter_preserves_tied_bins_and_raw_values():
    if mx.__version__ != "0.33.0":
        pytest.skip("requires the checked Metal sampling order")
    from unsloth_zoo.mlx.matmul import filter_16bit

    bits = mx.array([0x7FC1, 0xFFC2, 0x8000, 0, 0x8000, 0x7F80, 0], dtype=mx.uint16)
    x = mx.concatenate([bits, mx.full((65530,), 0xFF80, dtype=mx.uint16)])[None]
    expected = mx.array([0xFF80, 0xFF80, 0x8000, 0, 0x8000, 0x7F80, 0xFF80], dtype=mx.uint16)
    result = filter_16bit(x.view(mx.bfloat16), .95, 4)
    assert mx.array_equal(result[0, :7].view(mx.uint16), expected).item()
    assert mx.all(result[0, 7:] == -mx.inf).item()
    raw = mx.array([0x8002, 1, 127, 0xFFC3], dtype=mx.uint16)
    x = mx.tile(raw, (1, 8192)).view(mx.bfloat16)
    result = filter_16bit(x, .95, 2).view(mx.uint16)
    assert result[0, :4].tolist() == [0x8000, 0, 0xFF80, 0xFF80]
    nan_row = mx.broadcast_to(x[:, 3:4], x.shape)
    assert filter_16bit(nan_row, .95, 1).view(mx.uint16)[0, :2].tolist() == [0x7FC0, 0xFF80]
    raw[3] = 0x7E03  # fp16 keeps its subnormals and NaN payloads
    x = mx.tile(raw, (1, 8192)).view(mx.float16)
    assert filter_16bit(x, .95, 2).view(mx.uint16)[0, :8].tolist() == [0xFC00, 0xFC00, 127, 0xFC00] * 2
    nan_row = mx.broadcast_to(x[:, 3:4], x.shape)
    assert filter_16bit(nan_row, .95, 1).view(mx.uint16)[0, :2].tolist() == [0x7E03, 0xFC00]
    x = mx.concatenate([mx.array([0x8002, 0x8000, 0], dtype=mx.uint16), mx.full((32768,), 0xFC00, dtype=mx.uint16)])[None]
    assert filter_16bit(x.view(mx.float16), .95, 2).view(mx.uint16)[0, :4].tolist() == [0xFC00, 0x8000, 0, 0xFC00]
    ids = mx.arange(131074)[None, ::2]
    logits = mx.where(ids == 12, 4., mx.where(ids % 997 == 0, 0., -mx.inf)).astype(mx.bfloat16)
    row = mx.stack([logits, -logits], axis=-1).reshape(1, -1)[:, ::2]
    assert mx.array_equal(filter_16bit(row, .25, 128), mx.where(ids == 12, 4., -mx.inf)).item()


@metal_only
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_sampling_block_carries_match_exclusive_mass_and_stable_ranks(monkeypatch, dtype):
    if mx.__version__ != "0.33.0":
        pytest.skip("requires the checked Metal sampling order")
    import numpy as np
    from mlx_lm import sample_utils as utils
    from unsloth_zoo.mlx import generate as engine, inference, matmul

    if not matmul._uses_full_scan_blocks():
        pytest.skip("requires the full scan block size")
    checked_order = inference._resolved_bindings(engine._SAMPLING_ORDER, report=False)
    scan = Mock(wraps=matmul._sample_scan_blocks)
    monkeypatch.setattr(matmul, "_sample_scan_blocks", scan)
    for n in (32768, 32769, 36870, 131071, 1048576):
        row = -(8. + (mx.arange(n)[None] % 137) / 64)
        row[:, ::1631] = -3.
        row[:, -8:] = -mx.arange(1, 9) / 4
        row = row.astype(getattr(mx, dtype))
        probs = mx.exp(mx.sort(row).astype(mx.float32))
        above = mx.cumsum(probs, axis=-1, reverse=True, inclusive=False)
        cut = np.float32((above[0, -8] / (above[0, 0] + probs[0, 0])).item())
        for p in (np.nextafter(cut, np.float32(0)), cut, np.nextafter(cut, np.float32(1)), .95):
            with monkeypatch.context() as native:
                native.setattr(matmul, "_uses_full_scan_blocks", lambda: False)
                expected = matmul.filter_16bit(row, float(p), 20)
            if checked_order:
                stock = utils.apply_top_k(utils.apply_top_p(row, float(p)), 20)
                assert mx.array_equal(expected, stock).item(), (n, p)
            actual = matmul.filter_16bit(row, float(p), 20)
            assert mx.array_equal(actual, expected).item(), (n, p)
    assert scan.call_count == 20
    monkeypatch.setattr(matmul, "_uses_full_scan_blocks", lambda: False)
    assert mx.array_equal(matmul.filter_16bit(row, .95, 20), expected).item()
    assert scan.call_count == 20


@real_mlx_only
def test_batched_draws_keep_each_row_on_its_own_seeded_stream_as_rows_join_and_leave(monkeypatch):
    from unsloth_zoo.mlx import generate as engine
    from unsloth_zoo.mlx.generate import SamplingParams, _BatchedDraws, _seeded_sampler

    monkeypatch.setattr(engine, "_mlx_lm_batches_one_sampler", lambda: True)  # the draws, not mlx-lm's sampling loop

    generator = types.SimpleNamespace(_generation_batch=types.SimpleNamespace(uids=[]),
                                      _prompt_batch=types.SimpleNamespace(split=lambda uids: types.SimpleNamespace(uids=uids)))
    assert _BatchedDraws.serves(generator)
    draws, params = _BatchedDraws(generator), {uid: SamplingParams(temperature=0.8, seed=uid * 7) for uid in (10, 11, 12)}
    alone = {uid: _seeded_sampler(None, row) for uid, row in params.items()}
    for uid, row in params.items():
        draws.register(uid, row)
    for uids, admitted in (([10, 11], True), ([10, 11], False), ([10, 11], False), ([12], True), ([10, 11, 12], False),
                           ([12, 10], False)):
        draws.release(11) if uids == [12, 10] else None
        logprobs = mx.random.normal((len(uids), 50))
        generator._prompt_batch.split(uids) if admitted else setattr(generator._generation_batch, "uids", list(uids))
        assert draws(logprobs).tolist() == [alone[uid](logprobs[row:row + 1]).item() for row, uid in enumerate(uids)]


@metal_only
@pytest.mark.parametrize("warps", [False, True])
def test_batched_draws_and_logits_warp_sample_the_tokens_per_row_samplers_do(warps):
    from mlx_lm import load
    from unsloth_zoo.mlx.generate import GenerationDefaults, GenerationRequest, SamplingParams, generate_batch
    from unsloth_zoo.mlx.grpo import GRPOSampling, _rollout_sampling, hf_logits_warper

    model, tokenizer = load(MODEL)
    sampling = GRPOSampling(temperature=0.8, top_p=0.9, min_p=0.05) if warps else GRPOSampling()
    prompts = [tokenizer.encode(p, add_special_tokens=False) for p in ("The capital of France is", "Two plus two equals")]

    def tokens(batched):
        requests = [GenerationRequest(prompt_token_ids=ids, max_tokens=16, sampling=SamplingParams(temperature=1.0, seed=seed),
                                      logits_processors=None if batched else (hf_logits_warper(sampling, ids),) if sampling.warps else None)
                    for seed, ids in enumerate(prompts * 2)]
        defaults = GenerationDefaults(max_tokens=16, logits_warp=_rollout_sampling(sampling, ())[1] if batched else None, batched_draws=batched)
        return [result.token_ids for result in generate_batch(model, tokenizer, requests, defaults=defaults)]

    assert tokens(True) == tokens(False)


@metal_only
def test_vlm_batched_generation_is_ordered_and_aligned():
    from PIL import Image
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template
    from unsloth_zoo.mlx.generate import (
        GenerationDefaults,
        GenerationRequest,
        generate_batch,
    )
    model, processor = load(VLM_MODEL)
    model._is_vlm_model = True
    # One prompt, several images: many processors reject unequal prompt lengths, so batching is exercised through the images.
    prompt = apply_chat_template(processor, model.config, "Name the colour.", num_images=1)
    requests = [
        GenerationRequest(prompt=prompt, image=Image.new("RGB", size, colour), max_tokens=4)
        for colour, size in (("red", (64, 64)), ("blue", (64, 64)), ("green", (96, 96)))
    ]
    defaults = GenerationDefaults(max_tokens=4)
    results = generate_batch(model, processor, requests, defaults=defaults)
    assert len(results) == 3
    for result in results:
        assert result.token_ids
        assert result.logprobs is None or len(result.logprobs) == len(result.token_ids)
        assert result.finish_reason in ("stop", "length")
    # Upstream mlx-vlm's own sequential decoding; proves the bypassed preprocessing agrees with it.
    from mlx_vlm import stream_generate
    from mlx_lm.sample_utils import make_sampler
    events = [event for event in stream_generate(
        model, processor, requests[0].prompt, image=[requests[0].image],
        max_tokens=4, sampler=make_sampler(temp=0.0))]
    tail = events[-1]
    body = events[:-1]
    assert results[0].token_ids == [int(event.token) for event in body]
    # bf16 logprobs near 19 sit on a 0.125 grid; M1 + mlx-vlm 0.7.x lands one step apart.
    assert results[0].logprobs == pytest.approx(
        [float(event.logprobs[event.token].item()) for event in body], abs=0.125)
    assert results[0].text == "".join(event.text for event in events)
    assert tail is not None
    assert results[0].finish_reason == ("stop" if len(body) < 4 else "length")
    # Chunking must not pair a prompt with an earlier chunk's embeddings.
    chunked = generate_batch(model, processor, requests, defaults=GenerationDefaults(
        max_tokens=4, prefill_batch_size=1, completion_batch_size=1))
    assert [item.token_ids for item in chunked] == [item.token_ids for item in results]
    # Concurrent sequences must not share a detokenizer buffer, so text must match too, not just ids.
    assert [item.text for item in chunked] == [item.text for item in results]
    assert all(r.text == "" or not r.text.startswith(results[0].text + results[1].text) for r in results)  # noqa: E501


def _record_widths(monkeypatch, module):
    widths, call = [], type(module).__call__
    def recording(self, *args, **kwargs):
        shown = [v for v in (*args[:1], kwargs.get("inputs"), kwargs.get("inputs_embeds")) if isinstance(v, mx.array) and v.ndim >= 2]
        widths.append(max((v.shape[1] for v in shown), default=0))
        return call(self, *args, **kwargs)
    monkeypatch.setattr(type(module), "__call__", recording)
    return widths


@metal_only
@pytest.mark.parametrize("stream, rows", ((False, 1), (True, 1), (False, 2)))
def test_spliced_image_rows_report_the_columns_their_prompt_filled(monkeypatch, stream, rows):
    from PIL import Image
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template
    from unsloth_zoo.mlx.generate import BatchStream, GenerationDefaults, GenerationRequest, generate_batch
    model, processor = load(VLM_MODEL)  # FastVLM: one <image> id becomes hundreds of columns
    model._is_vlm_model = True
    prompt = apply_chat_template(processor, model.config, "Name the colour.", num_images=1)
    requests = [GenerationRequest(prompt=prompt, image=Image.new("RGB", (64, 64), c), max_tokens=1) for c in ("red", "blue")[:rows]]
    widths, embed = [], type(model).get_input_embeddings
    def recording(self, *args, **kwargs):
        out = embed(self, *args, **kwargs)
        widths.append(out.inputs_embeds.shape[1])
        return out
    monkeypatch.setattr(type(model), "get_input_embeddings", recording)
    defaults = GenerationDefaults(max_tokens=1, prefill_batch_size=rows, completion_batch_size=rows)
    if stream:
        with BatchStream(model, processor, defaults=defaults) as batch:
            batch.add(requests[0])
            results = [None]
            while results[0] is None:
                for event in batch.step():
                    results[0] = event.result or results[0]
    else:
        results = generate_batch(model, processor, requests, defaults=defaults)
    # One chunk embeds every row at the same width.
    assert widths and max(widths) > 200, widths
    assert [result.prompt_token_count for result in results] == [max(widths)] * rows


@metal_only
@pytest.mark.parametrize("vlm", (False, True))
def test_batch_rows_prefill_in_the_given_step_and_decode_as_a_single_request_would(monkeypatch, vlm):
    from mlx_lm.sample_utils import make_sampler
    from unsloth_zoo.mlx.generate import GenerationDefaults, GenerationRequest, generate_batch
    if vlm:
        from PIL import Image
        from mlx_vlm import load, stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template
        model, processor = load(VLM_MODEL)
        model._is_vlm_model, step = True, 16
        prompt = apply_chat_template(processor, model.config, "Name the colour.", num_images=1)
        requests = [GenerationRequest(prompt=prompt, image=Image.new("RGB", (64, 64), c), max_tokens=4) for c in ("red", "blue")]
        sequential = lambda r: stream_generate(model, processor, r.prompt, image=[r.image], max_tokens=4, sampler=make_sampler(temp=0.0), prefill_step_size=step)  # noqa: E731, E501
        widths = _record_widths(monkeypatch, model.language_model)
    else:
        from mlx_lm import load, stream_generate
        model, processor = load(MODEL)
        step = 2
        requests = [GenerationRequest(prompt=p, max_tokens=4) for p in ("The capital of France is", "Two plus two equals")]
        sequential = lambda r: stream_generate(model, processor, processor.encode(r.prompt, add_special_tokens=False), max_tokens=4, sampler=make_sampler(temp=0.0), prefill_step_size=step)  # noqa: E731, E501
        widths = _record_widths(monkeypatch, model)
    generate_batch(model, processor, requests, defaults=GenerationDefaults(max_tokens=4))
    assert max(widths) > step  # the runtime's own step takes these prompts whole
    widths.clear()
    results = generate_batch(model, processor, requests, defaults=GenerationDefaults(max_tokens=4, prefill_step_size=step))
    assert widths and max(widths) <= step
    for request, result in zip(requests, results):
        assert result.token_ids == [int(e.token) for e in sequential(request) if e.finish_reason != "stop"]


@metal_only
def test_rows_sharing_a_prompt_prefill_it_once_and_decode_as_if_each_prefilled_it(monkeypatch):
    from mlx_lm import load
    from mlx_lm.sample_utils import make_logits_processors
    from unsloth_zoo.mlx.generate import GenerationDefaults, GenerationRequest, generate_batch
    model, tokenizer = load(MODEL)
    prompts = [tokenizer.encode(p, add_special_tokens=False)[:4] for p in ("The capital of France is", "Two plus two equals")]
    def run(share):
        widths, seen, rows = _record_widths(monkeypatch, model), {}, [prompts[0]] * 3 + [prompts[1]] * 3
        requests = [GenerationRequest(prompt_token_ids=ids, max_tokens=12, logits_processors=[
            lambda tokens, logits, row=row: seen.setdefault(row, tokens.tolist()) and logits, *make_logits_processors(repetition_penalty=1.3)])
                    for row, ids in enumerate(rows)]
        results = generate_batch(model, tokenizer, requests, defaults=GenerationDefaults(  # rows of a prompt join in waves
            max_tokens=12, share_prompt_prefill=share, prefill_batch_size=2, completion_batch_size=2))
        monkeypatch.undo()
        return [result.token_ids for result in results], sum(width > 1 for width in widths), seen
    (shared, prefills, seen), (alone, _, seen_alone) = run(True), run(False)
    rows = [prompts[0]] * 3 + [prompts[1]] * 3
    # mlx-lm 0.32.0+ passes the whole prompt to logits processors; 0.31.x passes only the last token.
    whole = tuple(map(int, metadata.version("mlx-lm").split(".")[:2])) >= (0, 32)
    assert shared == alone and prefills == 2 and seen == seen_alone == {
        row: ids if whole else ids[-1:] for row, ids in enumerate(rows)}


@metal_only
def test_qwen3_5_text_rows_decode_as_each_alone_on_a_fresh_model_despite_stale_mrope_state():
    from mlx_vlm import load
    from unsloth_zoo.mlx.generate import GenerationRequest, generate_batch, text_engine_model
    model, processor = load(QWEN_VLM_MODEL)
    engine, rows = text_engine_model(types.SimpleNamespace(_is_vlm_model=True, language_model=model.language_model, config=model.config)), [GenerationRequest(prompt_token_ids=processor.tokenizer.encode(p, add_special_tokens=False), max_tokens=8) for p in ("Hi", "Two plus two is", " ".join(["The quick brown fox jumps over the lazy dog."] * 30))]  # noqa: E501
    assert getattr(engine, "prefill_alone", False) and (alone := [generate_batch(engine, processor.tokenizer, [row])[0].token_ids for row in rows])  # noqa: E501
    assert not setattr(model.language_model, "_position_ids", mx.zeros((3, 1, 512), mx.int32)) and not setattr(model.language_model, "_rope_deltas", mx.array([[40]])) and [result.token_ids for result in generate_batch(engine, processor.tokenizer, rows)] == alone  # noqa: E501


_RECURRENT_CONFIGS = {
    "mamba": dict(intermediate_size=64, state_size=32, conv_kernel=4, use_bias=False, use_conv_bias=True, time_step_rank=2),
    "jamba": dict(intermediate_size=64, num_attention_heads=4, num_key_value_heads=2, attn_layer_offset=1, attn_layer_period=2,
                  expert_layer_offset=1, expert_layer_period=2, num_experts=1, num_experts_per_tok=1, mamba_d_conv=4,
                  mamba_d_state=32, mamba_expand=2, mamba_dt_rank=2, rms_norm_eps=1e-5, max_position_embeddings=512),
    "nemotron_h": dict(intermediate_size=64, num_attention_heads=4, num_key_value_heads=2, attention_bias=False, mlp_bias=False,
                       mamba_num_heads=4, mamba_head_dim=16, mamba_proj_bias=False, ssm_state_size=32, conv_kernel=4, n_groups=1,
                       layer_norm_epsilon=1e-5, use_bias=False, use_conv_bias=True, max_position_embeddings=512,
                       hybrid_override_pattern=["M", "*"]),
}


@metal_only
@pytest.mark.parametrize("window", (None, 20))
@pytest.mark.parametrize("stream", (False, True), ids=("batch", "stream"))
@pytest.mark.parametrize("family", tuple(_RECURRENT_CONFIGS))
def test_rows_of_different_length_leave_no_padding_in_a_recurrent_state(family, stream, window):
    import importlib
    from unsloth_zoo.mlx.generate import BatchStream, GenerationDefaults, GenerationRequest, generate_batch
    module = importlib.import_module(f"mlx_lm.models.{family}")
    mx.random.seed(0)
    model = module.Model(module.ModelArgs.from_dict(
        dict(model_type=family, vocab_size=64, hidden_size=32, num_hidden_layers=2, **_RECURRENT_CONFIGS[family])))
    model.eval()
    lengths = (50, 103, 26, 1)
    requests = [GenerationRequest(prompt_token_ids=mx.random.randint(1, 64, (n,)).tolist(), max_tokens=8) for n in lengths]
    tokenizer = types.SimpleNamespace(eos_token_id=None, decode=lambda ids, **_: "")
    defaults = GenerationDefaults(stop_token_ids=(), max_kv_size=window)
    if stream:
        with BatchStream(model, tokenizer, defaults=defaults) as batch:
            rows, results = [batch.add(request) for request in requests], {}
            while batch.rows_in_flight:
                results.update({event.index: event.result for event in batch.step() if event.result is not None})
        results = [results[row] for row in rows]
    else:
        results = generate_batch(model, tokenizer, requests, defaults=defaults)
    for length, request, result in zip(lengths, requests, results):
        [alone] = generate_batch(model, tokenizer, [request], defaults=defaults)
        assert result.token_ids == alone.token_ids, length
        assert mx.allclose(mx.array(result.logprobs), mx.array(alone.logprobs), rtol=0, atol=2e-5), length


_SMALL = dict(vocab_size=64, hidden_size=32, num_hidden_layers=2, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
              head_dim=8, max_position_embeddings=512, rms_norm_eps=1e-5, norm_eps=1e-5, layer_norm_epsilon=1e-5, rope_theta=1e4)
_SMALL_MOE = dict(moe_intermediate_size=32, num_experts=4, num_experts_per_tok=2, num_shared_experts=1, first_k_dense_replace=1, n_group=1, topk_group=1,
                  shared_expert_intermediate_size=32, moe_shared_expert_intermediate_size=32, routed_scaling_factor=1.0, norm_topk_prob=True)
_SMALL_MLA = dict(q_lora_rank=8, kv_lora_rank=8, qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=8)
_SMALL_GDN = dict(linear_num_value_heads=2, linear_num_key_heads=2, linear_key_head_dim=8, linear_value_head_dim=16, linear_conv_kernel_dim=4, full_attention_interval=2)
_SMALL_KDA = dict(linear_attn_config=dict(kda_layers=[1], full_attn_layers=[2], num_heads=2, head_dim=16, short_conv_kernel_size=4))
_SMALL_LFM = dict(conv_bias=False, conv_L_cache=3, layer_types=["conv", "full_attention"])
_SMALL_SSM = dict(mamba_n_heads=4, mamba_d_head=16, mamba_d_state=32, mamba_d_conv=4, mamba_n_groups=1, mamba_conv_bias=True, mamba_proj_bias=False)
_PAD_MASKING_CONFIGS = {
    "lfm2": dict(_SMALL_LFM, block_dim=32, block_multiple_of=8, block_ffn_dim_multiplier=1.0, block_auto_adjust_ff_dim=False, block_ff_dim=64),
    "lfm2_moe": dict(_SMALL_LFM, **_SMALL_MOE, use_expert_bias=False, num_dense_layers=1),
    "bailing_hybrid": dict(_SMALL_MOE, **_SMALL_MLA, layer_group_size=2, group_norm_size=1),
    "bailing_moe_v3": dict(_SMALL_MOE, **_SMALL_MLA, layer_group_size=2),
    "falcon_h1": dict(_SMALL_SSM, mamba_d_ssm=64, lm_head_multiplier=1.0),
    "gear": dict(layer_types=["full_attention", "conv_mixer"], conv_L_cache=3),
    "kimi_k3": dict(text_config=dict(_SMALL, **_SMALL_MLA, **_SMALL_KDA, first_k_dense_replace=2, attn_res_block_size=1,
                                     activation_situ_beta=1.0, activation_situ_linear_beta=1.0)),
    "kimi_linear": dict(_SMALL_MLA, **_SMALL_KDA, model_max_length=512, num_experts=0, moe_intermediate_size=32, first_k_dense_replace=2),
    "qwen3_5": dict(text_config=dict(_SMALL, **_SMALL_GDN)),
    "qwen3_5_moe": dict(text_config=dict(_SMALL, **_SMALL_GDN, **_SMALL_MOE)),
    "qwen3_next": dict(_SMALL_GDN, **_SMALL_MOE, decoder_sparse_step=1, mlp_only_layers=[], partial_rotary_factor=0.5),
    "granitemoehybrid": dict(_SMALL_SSM, attention_bias=False, embedding_multiplier=1.0, attention_multiplier=0.3, logits_scaling=1.0,
                             residual_multiplier=1.0, layer_types=["mamba", "attention"], shared_intermediate_size=64),
    "mamba2": dict(num_heads=4, head_dim=16, state_size=32, conv_kernel=4, n_groups=1, use_bias=False, use_conv_bias=True,
                   tie_word_embeddings=True, time_step_limit=[0.001, 100.0], time_step_rank="auto"),
    "plamo2": dict(hidden_size_per_head=8, attention_window_size=512, full_attention_idx=[1], mamba_d_state=32, mamba_num_heads=4),
}


@metal_only
@pytest.mark.parametrize("window, step", ((None, 2048), (20, 16)))
@pytest.mark.parametrize("family", tuple(_PAD_MASKING_CONFIGS))
def test_families_that_mask_their_pads_answer_padded_rows_as_each_alone(family, window, step):
    from unsloth_zoo.mlx import generate as engine
    assert set(_PAD_MASKING_CONFIGS) == set(engine._PADS_MASKED_SINCE)
    module = pytest.importorskip(f"mlx_lm.models.{family}")
    mx.random.seed(0)
    model = module.Model(module.ModelArgs.from_dict(dict(_SMALL, model_type=family) | _PAD_MASKING_CONFIGS[family]))
    model.eval()
    if engine._pads_reach_state(model):
        pytest.skip("this mlx-lm lets its pads through, so its rows run unpadded")
    requests = [engine.GenerationRequest(prompt_token_ids=mx.random.randint(1, 64, (n,)).tolist(), max_tokens=4) for n in (50, 103, 26, 2)]
    tokenizer = types.SimpleNamespace(eos_token_id=None, decode=lambda ids, **_: "")
    defaults = engine.GenerationDefaults(stop_token_ids=(), max_kv_size=window, prefill_step_size=step)
    for request, result in zip(requests, engine.generate_batch(model, tokenizer, requests, defaults=defaults)):
        [alone] = engine.generate_batch(model, tokenizer, [request], defaults=defaults)
        assert result.token_ids == alone.token_ids
        assert mx.allclose(mx.array(result.logprobs), mx.array(alone.logprobs), rtol=0, atol=2e-5)


@metal_only
def test_recurrent_rows_prefill_together_and_leave_where_their_prompts_end(monkeypatch):
    from mlx_lm.models import mamba
    from unsloth_zoo.mlx.generate import BatchStream, GenerationDefaults, GenerationRequest, generate_batch
    mx.random.seed(0)
    model = mamba.Model(mamba.ModelArgs.from_dict(
        dict(model_type="mamba", vocab_size=64, hidden_size=32, num_hidden_layers=2, **_RECURRENT_CONFIGS["mamba"])))
    forward, shapes, heard = mamba.Model.__call__, [], {}
    monkeypatch.setattr(mamba.Model, "__call__", lambda self, ids, *a, **k: shapes.append(ids.shape) or forward(self, ids, *a, **k))
    requests = [
        GenerationRequest(prompt_token_ids=[1 + row] * length, max_tokens=1,
                          prompt_progress=lambda *told, row=row: heard.setdefault(row, []).append(told))
        for row, length in enumerate((50, 103, 26, 50))
    ]
    tokenizer, defaults = types.SimpleNamespace(eos_token_id=None, decode=lambda ids, **_: ""), GenerationDefaults(stop_token_ids=())
    generate_batch(model, tokenizer, requests, defaults=defaults)
    assert [shape for shape in shapes if shape[1] > 1] == [(4, 25), (3, 24), (1, 53)]
    assert heard == {row: [(length - 1, length, 0), (length, length, 0)] for row, length in enumerate((50, 103, 26, 50))}
    shapes.clear()
    with BatchStream(model, tokenizer, defaults=defaults) as stream:
        for request in requests:
            stream.add(request)
        assert not shapes
        stream.cancel(1)
        while stream.rows_in_flight:
            stream.step()
    assert [shape for shape in shapes if shape[1] > 1] == [(3, 25), (2, 24)]


def _own_copy(value):
    if isinstance(value, mx.array):
        return value + 0
    if isinstance(value, (list, tuple)):
        items = [_own_copy(item) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    if hasattr(value, "__dict__") and hasattr(type(value), "state"):
        duplicate = type(value).__new__(type(value))
        duplicate.__dict__.update({k: _own_copy(v) for k, v in vars(value).items()})
        return duplicate
    return value


class _RowCacheState:
    def __init__(self, cache, lengths=None):
        self.cache, self.lengths, self.kept = cache, lengths, {}

    def open(self, token_ids):
        return self.cache, self.lengths or range(1, len(token_ids) + 1)

    def checkpoint(self, token_count, cache):
        self.kept[token_count] = _own_copy(cache)


class _SharedPrefixState(_RowCacheState):
    """Resumes the longest prefix any row banked into ``banked``, as a caller's store does."""

    def __init__(self, banked, make_cache):
        super().__init__(None)
        self.banked, self.make_cache = banked, make_cache

    def open(self, token_ids):
        self.ids = tuple(token_ids)
        hits = [ids for ids in self.banked if len(ids) < len(token_ids) and self.ids[:len(ids)] == ids]
        best = max(hits, key=len, default=())
        cache = _own_copy(self.banked[best]) if best else self.make_cache()
        return cache, range(len(best) + 1, len(token_ids))

    def checkpoint(self, token_count, cache):
        super().checkpoint(token_count, cache)
        self.banked[self.ids[:token_count]] = self.kept[token_count]


@metal_only
def test_vlm_prefill_reports_each_chunk_past_the_reused_prefix():
    from mlx_vlm import load, stream_generate
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.prompt_utils import apply_chat_template
    from unsloth_zoo.mlx.generate import (
        BatchStream, GenerationDefaults, GenerationRequest, vlm_prefill_progress,
    )
    model, processor = load(QWEN_VLM_MODEL)
    model._is_vlm_model = True
    rules = " ".join(f"Rule {i}: answer tersely." for i in range(150))
    prompt = apply_chat_template(processor, model.config, f"Name a colour. {rules}", num_images=0)
    chunks = lambda total, *cached: [(n, total, *cached) for n in [*range(256, total - 1, 256), total - 1]]
    merged = lambda total, *cached: [(n, total, *cached) for n in range(256, total, 256)]

    def batched(request):
        heard, order = [], []
        defaults = GenerationDefaults(max_tokens=2, prefill_batch_size=1, completion_batch_size=4, prefill_step_size=256)
        with BatchStream(model, processor, defaults=defaults) as stream:
            stream.add(GenerationRequest(
                prompt=prompt, prompt_cache_state=request,
                prompt_progress=lambda *progress: (heard.append(progress), order.append("prefill"))))
            result = None
            while result is None:
                for event in stream.step():
                    order.append("token")
                    result = event.result or result
        assert order[:len(heard)] == ["prefill"] * len(heard)
        return heard, result

    heard, cold = batched(None)
    length = cold.prompt_token_count
    assert length > 1024 and heard == merged(length, 0)
    single = []
    with vlm_prefill_progress(lambda *progress: single.append(progress)):
        list(stream_generate(model, processor, prompt, None, max_tokens=1, prefill_step_size=256))
    assert single in (chunks(length), merged(length))
    # A row resuming its own cache counts only the columns past it.
    banked = _RowCacheState(make_prompt_cache(model.language_model), {512})
    batched(banked)
    heard, warm = batched(_RowCacheState(_own_copy(banked.kept[512])))
    assert warm.cached_token_count == 512 and heard == chunks(length - 512, 512)


@metal_only
def test_batched_generation_rows_hear_their_prompt_chunks_and_decode_unchanged():
    from mlx_lm import load as load_text
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template
    from unsloth_zoo.mlx.generate import (
        BatchStream, GenerationDefaults, GenerationRequest, generate_batch, speculative_prompt_progress_unavailable_reason,
    )
    from unsloth_zoo.mlx.speculative import DraftController, SpeculativeDraft
    rules = " ".join(f"Rule {i}: answer tersely." for i in range(60))

    def run(model, tokenizer, prompts, watched, **defaults):
        heard = {row: [] for row in watched}
        requests = [GenerationRequest(prompt=prompt, max_tokens=4, prompt_progress=(
            lambda *counts, row=row: heard[row].append(counts)) if row in watched else None) for row, prompt in enumerate(prompts)]
        results = generate_batch(model, tokenizer, requests, defaults=GenerationDefaults(max_tokens=4, prefill_step_size=128, **defaults))
        return [result.token_ids for result in results], heard, results[-1].prompt_token_count
    # Chunk ends up to the held-back last token; mlx-lm then reports the whole prompt as the row starts decoding.
    chunks = lambda total, *last: [(n, total, 0) for n in [*range(128, total - 1, 128), total - 1, *last]]

    model, tokenizer = load_text(MODEL)
    colour, fruit = (tokenizer.apply_chat_template([{"role": "user", "content": f"{rules} Name a {thing}."}],
                                                    add_generation_prompt=True, tokenize=False) for thing in ("colour", "fruit"))
    plain, _, total = run(model, tokenizer, [colour, fruit], ())
    tokens, heard, _ = run(model, tokenizer, [colour, fruit], (1,))
    assert total > 512 and tokens == plain and heard[1] == chunks(total, total)
    # Rows sharing a prompt: the first hears it prefilled once; the rest count it cached.
    plain, _, _ = run(model, tokenizer, [fruit] * 3, (), share_prompt_prefill=True, completion_batch_size=4)
    tokens, heard, _ = run(model, tokenizer, [fruit] * 3, (0, 2), share_prompt_prefill=True, completion_batch_size=4)
    assert tokens == plain and heard[0] == chunks(total, total) and heard[2] == [(1, 1, total - 1)]

    model, processor = load(QWEN_VLM_MODEL)
    model._is_vlm_model = True
    colour, fruit = (apply_chat_template(processor, model.config, f"{rules} Name a {thing}.", num_images=0) for thing in ("colour", "fruit"))
    plain, _, total = run(model, processor, [colour, fruit], (), prefill_batch_size=1)
    tokens, heard, _ = run(model, processor, [colour, fruit], (1,), prefill_batch_size=1)
    assert tokens == plain and heard[1] == [(n, total, 0) for n in range(128, total, 128)]
    assert speculative_prompt_progress_unavailable_reason() is None
    with BatchStream(model, processor, defaults=GenerationDefaults(max_tokens=2, prefill_step_size=128),
                     speculative=SpeculativeDraft(DraftController(max_depth=0, max_copy=16))) as stream:
        spoken = []
        stream.add(GenerationRequest(prompt=fruit, prompt_progress=lambda *counts: spoken.append(counts)))
        assert spoken == heard[1]


@metal_only
@pytest.mark.parametrize("step", [2048, 8])
def test_a_resumed_speculative_row_reads_its_own_per_layer_inputs(step):
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.models.gemma4 import config, gemma4
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from unsloth_zoo.mlx.generate import BatchStream, GenerationDefaults, GenerationRequest
    from unsloth_zoo.mlx.speculative import DraftController, SpeculativeDraft
    text = config.TextConfig(
        hidden_size=64, num_hidden_layers=4, intermediate_size=128, num_attention_heads=2, num_key_value_heads=1,
        head_dim=32, vocab_size=256, vocab_size_per_layer_input=256, hidden_size_per_layer_input=16,
        num_kv_shared_layers=2, layer_types=["sliding_attention", "full_attention"] * 2)
    mx.random.seed(0)
    model = gemma4.Model(config.ModelConfig(
        model_type="gemma4", text_config=text, vision_config=config.VisionConfig(num_hidden_layers=1)))
    model._is_vlm_model = True
    words = Tokenizer(models.WordLevel({str(i): i for i in range(256)}, unk_token="0"))
    processor = types.SimpleNamespace(tokenizer=PreTrainedTokenizerFast(tokenizer_object=words, eos_token="255"))
    prompt = mx.random.randint(1, 250, (40,)).tolist()

    def run(cache):
        state = _RowCacheState(cache, [16])
        with BatchStream(model, processor, defaults=GenerationDefaults(max_tokens=8, prefill_step_size=step),
                         speculative=SpeculativeDraft(DraftController(max_depth=0))) as stream:
            stream.add(GenerationRequest(prompt_token_ids=prompt, prompt_cache_state=state))
            return state.kept, next(event.result for _ in range(16) for event in stream.step() if event.result)

    kept, cold = run(make_prompt_cache(model.language_model))
    _, warm = run(kept[16])
    assert (cold.cached_token_count, warm.cached_token_count) == (0, 16)
    assert warm.token_ids == cold.token_ids and warm.logprobs == pytest.approx(cold.logprobs, abs=1e-3)


@metal_only
def test_vlm_stream_rows_resume_from_their_own_cache_bitwise():
    from mlx_vlm import load
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.prompt_utils import apply_chat_template
    import mlx_vlm
    from mlx.utils import tree_flatten
    from packaging.version import Version
    from PIL import Image
    from unsloth_zoo.mlx.generate import (
        BatchRowRefused, BatchStream, GenerationDefaults, GenerationRequest,
        row_prompt_cache_unavailable_reason,
    )
    model, processor = load(VLM_MODEL)
    model._is_vlm_model = True
    assert row_prompt_cache_unavailable_reason() is None
    rules = " ".join(f"Rule {i}: answer tersely." for i in range(420))
    prompt = apply_chat_template(processor, model.config, f"Name a colour. {rules}", num_images=0)
    state = _RowCacheState
    lm = model.language_model

    def run(*requests):
        defaults = GenerationDefaults(max_tokens=12, prefill_batch_size=1, completion_batch_size=4)
        with BatchStream(model, processor, defaults=defaults) as stream:
            rows = [stream.add(request) for request in requests]
            results = {}
            while len(results) < len(rows):
                results.update((e.index, e.result) for e in stream.step() if e.result is not None)
        return [results[row] for row in rows]

    cold_state = state(make_prompt_cache(lm))
    (cold,) = run(GenerationRequest(prompt=prompt, prompt_cache_state=cold_state))
    length, kept = cold.prompt_token_count, cold_state.kept
    # Checkpoints land at prefill chunk ends: 2048 grid, and the held-back last token from mlx-vlm 0.7.0.
    held_back = [length - 1] if Version(mlx_vlm.__version__) >= Version("0.7.0") else []
    assert sorted(kept) == [*range(2048, length - 1, 2048), *held_back]
    # Alone, as the cold row decoded: batched decode depends on what decodes beside a row.
    for prefix in sorted(kept):
        warm_state = state(_own_copy(kept[prefix]))
        (warm,) = run(GenerationRequest(prompt=prompt, prompt_cache_state=warm_state))
        assert (warm.token_ids, warm.logprobs) == (cold.token_ids, cold.logprobs)
        assert (warm.cached_token_count, warm.prompt_token_count) == (prefix, length)
        assert sorted(warm_state.kept) == [n for n in sorted(kept) if n > prefix]
    # Rows decoding together keep their own caches and checkpoint only the lengths they ask for.
    fruit = apply_chat_template(processor, model.config, f"Name a fruit. {rules}", num_images=0)
    run(GenerationRequest(prompt=fruit, prompt_cache_state=(alone := state(make_prompt_cache(lm), {2048}))))
    first, second = state(_own_copy(kept[2048]), {4096}), state(make_prompt_cache(lm), {2048})
    rows = run(GenerationRequest(prompt=prompt, prompt_cache_state=first),
               GenerationRequest(prompt=fruit, prompt_cache_state=second))
    assert [row.cached_token_count for row in rows] == [2048, 0]
    assert (sorted(first.kept), sorted(second.kept)) == ([4096], [2048])
    states = lambda cache: [v for _, v in tree_flatten([entry.state for entry in cache])]
    for got, want in ((first.kept[4096], kept[4096]), (second.kept[2048], alone.kept[2048])):
        assert all(mx.array_equal(a, b).item() for a, b in zip(states(got), states(want), strict=True))
    ask = lambda question: apply_chat_template(processor, model.config, f"{rules} {question}", num_images=0)
    short, long = ask("Name a colour."), ask("Name a fruit, then a vegetable.")
    seed, make = {}, lambda: make_prompt_cache(lm)
    (cold,) = run(GenerationRequest(prompt=long, prompt_cache_state=_SharedPrefixState(seed, make)))
    # Both rows are added resuming 2048 tokens; the later one takes the 4096 the earlier banks.
    banked = {ids: cache for ids, cache in seed.items() if len(ids) == 2048}
    heard = []
    rows = run(*(GenerationRequest(prompt=p, prompt_cache_state=_SharedPrefixState(banked, make),
                                   prompt_progress=report)
                 for p, report in ((long, lambda *progress: heard.append(progress)), (short, None))))
    assert [row.cached_token_count for row in rows] == [4096, 2048]
    assert heard and {cached for *_, cached in heard} == {4096}  # reported past the reopened prefix
    # Its prefill, which yields the first token, is the cold row's; decode depends on neighbours.
    assert (rows[0].token_ids[0], rows[0].logprobs[0]) == (cold.token_ids[0], cold.logprobs[0])
    # Rows merge by cache class and keep the receiving cache's window.
    for cache in (None, make_prompt_cache(lm, max_kv_size=8192)):
        other = None if cache is None else state(cache)
        with pytest.raises(BatchRowRefused, match="laid out unlike"):
            run(GenerationRequest(prompt=prompt, prompt_cache_state=state(make_prompt_cache(lm, max_kv_size=4096))),
                GenerationRequest(prompt=prompt, prompt_cache_state=other))
    # FastVLM expands its image placeholder, so its ids cannot name cache offsets.
    image = Image.new("RGB", (64, 64), (200, 40, 40))
    pictured = apply_chat_template(processor, model.config, f"Describe it. {rules}", num_images=1)
    cold_state = state(make_prompt_cache(lm))
    run(GenerationRequest(prompt=pictured, image=image, prompt_cache_state=cold_state))
    assert cold_state.kept == {}
    with pytest.raises(BatchRowRefused, match="expands past"):
        run(GenerationRequest(prompt=pictured, image=image, prompt_cache_state=state(_own_copy(kept[2048]))))


class _RetiringState(_RowCacheState):
    def retire(self, take):
        self.taken = getattr(self, "taken", []) + [_own_copy(take())]


@metal_only
def test_vlm_stream_rows_hand_their_own_cache_back_as_they_leave():
    from mlx_vlm import load
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.prompt_utils import apply_chat_template
    from unsloth_zoo.mlx.generate import BatchStream, GenerationDefaults, GenerationRequest, row_retire_unavailable_reason
    model, processor = load(QWEN_VLM_MODEL)
    model._is_vlm_model = True
    assert row_retire_unavailable_reason() is None
    rules = lambda n: " ".join(f"Rule {i}: answer tersely." for i in range(n))  # noqa: E731
    ask = lambda q, n: apply_chat_template(processor, model.config, f"{q} {rules(n)}", num_images=0)  # noqa: E731
    states = [_RetiringState(make_prompt_cache(model.language_model), {2048}) for _ in range(3)]
    defaults = GenerationDefaults(max_tokens=12, prefill_batch_size=1, completion_batch_size=4)
    with BatchStream(model, processor, defaults=defaults) as stream:
        rows = [stream.add(GenerationRequest(prompt=ask(q, n), max_tokens=m, prompt_cache_state=s))
                for q, n, m, s in (("Name a colour.", 420, 3, states[0]),
                                   ("Count from one to fifty in words.", 300, 20, states[1]))]
        finished = []
        while len(finished) < len(rows):
            finished += [e.index for e in stream.step() if e.result is not None]
        assert finished == rows
        withdrawn = stream.add(GenerationRequest(prompt=ask("Name a city.", 420), prompt_cache_state=states[2]))
        while not any(e.index == withdrawn for e in stream.step()):
            pass
        assert stream.withdraw(withdrawn) is not None
    for state in states:
        (taken,) = state.taken
        attention = [(got, kept) for got, kept in zip(taken, state.kept[2048], strict=True) if hasattr(kept, "keys")]
        assert attention and all(type(got) is type(kept) for got, kept in zip(taken, state.kept[2048]))
        for got, kept in attention:
            assert got.offset > 2048 and all(mx.array_equal(a[..., :2048, :], b[..., :2048, :]).item()
                                             for a, b in ((got.keys, kept.keys), (got.values, kept.values)))


@real_mlx_only
@pytest.mark.parametrize("kind", ["BatchKVCache", "RaggedBatchKVCache"])
def test_a_batch_s_last_leaving_row_hands_its_cache_back_without_a_copy(kind):
    import gc
    from mlx_vlm.models import cache as caches
    from unsloth_zoo.mlx.generate import _row_cache
    if not hasattr(caches, kind):
        pytest.skip("mlx-vlm < 0.8.6 has no ragged KV cache")

    def copied(rows):
        cache = getattr(caches, kind)([0] * rows)
        keys = mx.random.normal((rows, 8, 8192, 64)).astype(mx.float16)
        cache.update_and_fetch(keys, keys + 1)
        for _ in range(3):  # decoded past the prompt, so a row's slice is strided
            cache.update_and_fetch(keys[:, :, :1], keys[:, :, :1])
        mx.eval(cache.keys, cache.values, cache.offset, cache.left_padding)
        del keys
        gc.collect()
        mx.clear_cache()
        start = mx.get_active_memory()
        (taken,) = _row_cache([cache], rows - 1)
        assert type(taken) is getattr(caches, kind.replace("Batch", ""))
        mx.eval(taken.keys, taken.values)
        # Read before comparing: array_equal's bool temp is a quarter row and may still be resident after it.
        grown = mx.get_active_memory() - start
        assert mx.array_equal(taken.values, cache.values[rows - 1 : rows, :, : cache._idx]).item()
        return round(grown / (2 * 8 * cache._idx * 64 * 2), 2)

    assert copied(1) == 0 and copied(2) == 1
    if kind == "RaggedBatchKVCache":  # a rolled-back row ends before the batch's cursor
        cache = caches.RaggedBatchKVCache([0])
        cache.update_and_fetch(mx.ones((1, 1, 8, 4)), mx.ones((1, 1, 8, 4)))
        cache.trim_right([3])
        (taken,) = _row_cache([cache], 0)
        assert taken.offset == taken.keys.shape[2] == 5


@real_mlx_only
def test_int8_prefill_can_roll_back_every_kv_cache_mlx_vlm_builds():
    from mlx_vlm.models import cache as caches
    from unsloth_zoo.mlx.generate import _checked_int8_cache_state, _roll_back_int8

    rows = lambda start, n: mx.arange(start, start + n, dtype=mx.float32)[None, None, :, None] * mx.ones(4)
    for name in ("KVCache", "BatchKVCache", "RaggedKVCache", "RaggedBatchKVCache"):
        if not hasattr(caches, name):
            continue
        entry = getattr(caches, name)(*([[0]] if "Batch" in name else []))
        entry.update_and_fetch(rows(1, 8), rows(1, 8))
        cache = [entry]
        state = ((saved, fields),) = _checked_int8_cache_state(cache)
        assert saved is entry and "offset" in fields and not {"keys", "values"} & set(fields)
        entry.update_and_fetch(rows(100, 3), rows(100, 3))  # the rejected prefill
        _roll_back_int8(cache, [entry], state)
        assert mx.array_equal(mx.array(entry.offset).reshape(-1), mx.array([8])).item(), name
        keys, values = entry.update_and_fetch(rows(9, 2), rows(9, 2))
        assert mx.array_equal(keys, rows(1, 10)).item() and mx.array_equal(values, keys).item(), name


@real_mlx_only
def test_int8_prefill_replays_with_evicted_rotating_rows(monkeypatch):
    from mlx_vlm.models.cache import RotatingKVCache

    from unsloth_zoo.mlx import generate, inference

    ring = RotatingKVCache(max_size=4)
    rows = mx.arange(4, dtype=mx.float32)[None, None, :, None]
    ring.update_and_fetch(rows, -rows)
    seen = []
    checks = ContextVar("checks", default=True)
    monkeypatch.setattr(inference, "_INT8_PREFILL_CHECKS", checks)

    def forward(*, cache):
        entry, = cache
        seen.append((entry.offset, entry._idx, entry.keys.tolist(), entry.values.tolist()))
        entry.update_and_fetch(rows + 4, rows - 8)
        if checks.get() is not False:
            return inference._checked_int8_result((1, (mx.array([True, False]),)))
        return 2

    assert generate._prefill_chunk(forward, cache=[ring]) == 2
    assert seen == [(4, 4, rows.tolist(), (-rows).tolist())] * 2 and ring.offset == 8


@real_mlx_only
@pytest.mark.parametrize("looped", [False, True])
def test_int8_prefill_retries_inkling2_after_window_updates(looped, monkeypatch):
    from mlx.utils import tree_flatten, tree_unflatten
    from unsloth_zoo.mlx import generate, inference, nax

    lang = pytest.importorskip("mlx_vlm.models.inkling2.language")
    if not hasattr(lang, "AttentionSinkKVCache"):
        pytest.skip(reason="requires mlx-vlm with Inkling 2's attention sink cache")
    model = lang.LanguageModel(lang.TextConfig(
        hidden_size=32, num_hidden_layers=4, vocab_size=64, unpadded_vocab_size=64,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, swa_num_attention_heads=2,
        swa_num_key_value_heads=1, swa_head_dim=16, d_rel=4, rel_extent=8, sliding_window_size=5,
        local_layer_ids=[0, 2], intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2,
        n_layers_per_attn_res_block=1,
        loop_config=dict(core_start=1, core_end=3, num_passes=2, gate_rank=4) if looped else None,
    ))
    model.update(tree_unflatten([
        (name, 0.1 * mx.random.normal(weight.shape, key=mx.random.key(i)))
        for i, (name, weight) in enumerate(tree_flatten(model.parameters()))
    ]))
    model.set_dtype(mx.bfloat16 if _METAL else mx.float32)
    model.eval()
    mx.eval(model.parameters())
    cache, control = model.make_cache(), model.make_cache()
    assert len(cache) == (6 if looped else 4)
    for entries in (cache, control):
        for kv, conv in (entry.caches for entry in entries):
            kv.step = 8
            conv.left_padding = mx.array([1])

    def fields(entries):
        return [tree_flatten(vars(child)) for entry in entries for child in entry.caches]

    def same_state():
        for observed, expected in zip(fields(cache), fields(control), strict=True):
            for (ka, a), (kb, b) in zip(observed, expected, strict=True):
                assert ka == kb
                if isinstance(b, mx.array):
                    assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item(), ka
                else:
                    assert a == b, ka

    checks = []
    real_check = inference._int8_checks_pass

    def verify(pending):
        checks.append(len(pending))
        return real_check(pending)

    monkeypatch.setattr(inference, "_int8_checks_pass", verify)
    start = 0
    for width in (2, 4, 3, 1, 1, 2):
        calls = []
        tokens = mx.arange(start, start + width)[None, :]
        start += width

        def forward(ids, *, cache):
            pending = inference._INT8_PREFILL_CHECKS.get()
            calls.append(pending is not False)
            if pending is False:
                same_state()
                return model(ids, cache=cache).logits
            assert isinstance(pending, list) and nax._W8A8_ACT_CACHE.get() == [None]
            rejected = model(ids + 31, cache=cache).logits
            mx.eval(rejected, [v for child in fields(cache) for _, v in child if isinstance(v, mx.array)])
            inference._checked_int8_result((rejected, (mx.array(True),)))
            return inference._checked_int8_result((rejected, (mx.array(False),)))

        observed = generate._checked_int8_prefill(forward, False, tokens, cache=cache)
        expected = model(tokens, cache=control).logits
        assert calls == [True, False]
        assert mx.array_equal(observed.view(mx.uint16), expected.view(mx.uint16)).item()
        same_state()
    assert checks == [2] * 6

    class UnprovenArrays(lang.ArraysCache):
        pass

    assert generate._checked_int8_cache_state([lang.CacheList(cache[0][0], UnprovenArrays(4))]) is None
    cache[-1][1].start_speculation(2)
    assert generate._checked_int8_cache_state(cache) is None


@metal_only
def test_vlm_stream_rows_resume_from_their_own_quantized_cache_bitwise(monkeypatch):
    from mlx_vlm import load
    from mlx_vlm.models.cache import QuantizedKVCache, make_prompt_cache
    from mlx_vlm.prompt_utils import apply_chat_template
    from unsloth_zoo.mlx.generate import BatchRowRefused, BatchStream, GenerationDefaults, GenerationRequest
    model, processor = load(VLM_MODEL)
    model._is_vlm_model = True
    rules = " ".join(f"Rule {i}: answer tersely." for i in range(420))
    prompt = apply_chat_template(processor, model.config, f"Name a colour. {rules}", num_images=0)
    fruit = apply_chat_template(processor, model.config, "Name a fruit.", num_images=0)
    quantized = lambda bits: [e.to_quantized(group_size=64, bits=bits) for e in make_prompt_cache(model.language_model)]

    def run(*requests):
        defaults = GenerationDefaults(max_tokens=12, prefill_batch_size=1, completion_batch_size=4)
        with BatchStream(model, processor, defaults=defaults) as stream:
            rows = [stream.add(request) for request in requests]
            results = {}
            while len(results) < len(rows):
                results.update((e.index, e.result) for e in stream.step() if e.result is not None)
        return [results[row] for row in rows]

    # mlx-vlm before 0.7 cannot turn a quantized row into a batch cache.
    mergeable = "prefix_cache_merge" in vars(QuantizedKVCache)
    with monkeypatch.context() as patch:
        patch.delattr(QuantizedKVCache, "prefix_cache_merge", raising=False)
        with pytest.raises(BatchRowRefused, match="cannot batch a row's own quantized cache"):
            run(GenerationRequest(prompt=fruit, prompt_cache_state=_RowCacheState(quantized(4))))
    if not mergeable:
        return
    cold_state = _RowCacheState(quantized(4), {2048})
    (cold,) = run(GenerationRequest(prompt=prompt, prompt_cache_state=cold_state))
    warm_state = _RowCacheState(_own_copy(cold_state.kept[2048]))
    (warm,) = run(GenerationRequest(prompt=prompt, prompt_cache_state=warm_state))
    assert (warm.token_ids, warm.logprobs, warm.cached_token_count) == (cold.token_ids, cold.logprobs, 2048)
    # The short row prefills while the resumed one decodes, so it joins a quantized batch.
    rows = run(GenerationRequest(prompt=prompt, prompt_cache_state=_RowCacheState(_own_copy(cold_state.kept[2048]))),
               GenerationRequest(prompt=fruit, prompt_cache_state=_RowCacheState(quantized(4))))
    assert [row.cached_token_count for row in rows] == [2048, 0]
    assert all(row.finish_reason in ("stop", "length") for row in rows)
    with pytest.raises(BatchRowRefused, match="laid out unlike"):
        run(GenerationRequest(prompt=fruit, prompt_cache_state=_RowCacheState(quantized(4))),
            GenerationRequest(prompt=fruit, prompt_cache_state=_RowCacheState(quantized(8))))
    # A uniformly quantizing stream converts a float row from its first token, as mlx-vlm's batch does.
    streamed = _RowCacheState(make_prompt_cache(model.language_model), {2048})
    defaults = GenerationDefaults(max_tokens=12, prefill_batch_size=1, completion_batch_size=4, kv_bits=4)
    with BatchStream(model, processor, defaults=defaults) as stream:
        row = stream.add(GenerationRequest(prompt=prompt, prompt_cache_state=streamed))
        results = {}
        while row not in results:
            results.update((e.index, e.result) for e in stream.step() if e.result is not None)
    assert results[row].finish_reason in ("stop", "length")
    assert isinstance(streamed.kept[2048][0], QuantizedKVCache)
    ask = lambda question: apply_chat_template(processor, model.config, f"{rules} {question}", num_images=0)
    banked, make = {}, lambda: make_prompt_cache(model.language_model)
    with BatchStream(model, processor, defaults=defaults) as stream:
        rows = [stream.add(GenerationRequest(prompt=ask(q), prompt_cache_state=_SharedPrefixState(banked, make)))
                for q in ("Name a fruit, then a vegetable.", "Name a colour.")]
        results = {}
        while len(results) < len(rows):
            results.update((e.index, e.result) for e in stream.step() if e.result is not None)
    assert results[rows[0]].cached_token_count >= 2048 and results[rows[1]].cached_token_count == 0


@metal_only
def test_vlm_stream_turboquant_rows_quantize_their_own_cache_as_a_single_decode_does(monkeypatch):
    from mlx_vlm import load
    from mlx_vlm.models.cache import QuantizedKVCache, make_prompt_cache
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.turboquant import TurboQuantKVCache
    from unsloth_zoo.mlx.generate import BatchRowRefused, BatchStream, GenerationDefaults, GenerationRequest
    model, processor = load(VLM_MODEL)
    model._is_vlm_model = True
    rules = " ".join(f"Rule {i}: answer tersely." for i in range(420))
    prompt = apply_chat_template(processor, model.config, f"Name a colour. {rules}", num_images=0)
    fruit = apply_chat_template(processor, model.config, "Name a fruit.", num_images=0)
    fresh = lambda: make_prompt_cache(model.language_model)

    def run(*requests, start=0):
        defaults = GenerationDefaults(max_tokens=12, prefill_batch_size=1, completion_batch_size=4,
                                      kv_bits=3.5, kv_quant_scheme="turboquant", quantized_kv_start=start)
        with BatchStream(model, processor, defaults=defaults) as stream:
            rows = [stream.add(request) for request in requests]
            results = {}
            while len(results) < len(rows):
                results.update((e.index, e.result) for e in stream.step() if e.result is not None)
        return [results[row] for row in rows]

    mergeable = "prefix_cache_merge" in vars(QuantizedKVCache)
    with monkeypatch.context() as patch:
        patch.delattr(QuantizedKVCache, "prefix_cache_merge", raising=False)
        with pytest.raises(BatchRowRefused, match="cannot batch a row's own quantized cache"):
            run(GenerationRequest(prompt=fruit, prompt_cache_state=_RowCacheState(fresh())))
    if not mergeable:
        return
    # A float row cache is quantized after each prefill forward, before its checkpoint.
    cold_state = _RowCacheState(fresh(), {2048})
    (cold,) = run(GenerationRequest(prompt=prompt, prompt_cache_state=cold_state))
    assert isinstance(cold_state.kept[2048][0], TurboQuantKVCache)
    (warm,) = run(GenerationRequest(prompt=prompt, prompt_cache_state=_RowCacheState(_own_copy(cold_state.kept[2048]))))
    assert (warm.token_ids, warm.logprobs, warm.cached_token_count) == (cold.token_ids, cold.logprobs, 2048)
    # A cold row opens float but decodes quantized, so it joins the resumed one; so does a one-token row.
    rows = run(GenerationRequest(prompt=prompt, prompt_cache_state=_RowCacheState(_own_copy(cold_state.kept[2048]))),
               GenerationRequest(prompt=fruit, prompt_cache_state=_RowCacheState(fresh())),
               GenerationRequest(prompt="Hi", prompt_cache_state=_RowCacheState(fresh())))
    assert [row.cached_token_count for row in rows] == [2048, 0, 0] and rows[2].prompt_token_count == 1
    assert all(row.finish_reason in ("stop", "length") for row in rows)
    # Rows share one codec, and convert at one length.
    seeded = fresh()
    seeded[:-1] = [TurboQuantKVCache(bits=3.5, seed=1) for _ in seeded[:-1]]
    with pytest.raises(BatchRowRefused, match="laid out unlike"):
        run(GenerationRequest(prompt=fruit, prompt_cache_state=_RowCacheState(fresh())),
            GenerationRequest(prompt=fruit, prompt_cache_state=_RowCacheState(seeded)))
    with pytest.raises(BatchRowRefused, match="quantized_kv_start=0"):
        run(GenerationRequest(prompt=fruit, prompt_cache_state=_RowCacheState(fresh())), start=100)


@metal_only
def test_vlm_stream_prefills_a_short_arrival_ahead_of_a_long_prefill():
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template
    from unsloth_zoo.mlx.generate import BatchStream, GenerationDefaults, GenerationRequest
    model, processor = load(VLM_MODEL)
    model._is_vlm_model = True
    rules = " ".join(f"Rule {i}: answer tersely." for i in range(700))
    long = GenerationRequest(prompt=apply_chat_template(processor, model.config, f"{rules} Name a colour.", num_images=0))
    short = GenerationRequest(prompt=apply_chat_template(processor, model.config, "Name a fruit.", num_images=0))
    defaults = GenerationDefaults(max_tokens=4, prefill_batch_size=1, completion_batch_size=4)

    def run(*requests):
        with BatchStream(model, processor, defaults=defaults) as stream:
            rows, results, first = [stream.add(requests[0])], {}, []
            while len(results) < len(requests):
                for e in stream.step():
                    first += [e.index] if e.index not in first else []
                    if e.result is not None:
                        results[e.index] = e.result
                if len(rows) < len(requests):  # after the long row's first chunk
                    rows.append(stream.add(requests[1]))
        return [results[row] for row in rows], [rows.index(index) for index in first]

    (alone_long,), _ = run(long)
    (alone_short,), _ = run(short)
    (got_long, got_short), order = run(long, short)
    assert got_long.prompt_token_count > 3 * 2048 and order == [1, 0]
    assert (got_short.token_ids[0], got_short.logprobs[0]) == (alone_short.token_ids[0], alone_short.logprobs[0])
    # The arrival splits the long prefill into other chunk sizes, and bf16 matmul is not row-count invariant.
    assert got_long.token_ids[0] == alone_long.token_ids[0]
    assert abs(got_long.logprobs[0] - alone_long.logprobs[0]) <= 0.125


@metal_only
@pytest.mark.parametrize("disagreement", [None, "output", "cache"])
def test_vlm_stream_row_left_alone_decodes_bitwise_without_the_single_row_shortcut(monkeypatch, disagreement):
    from mlx.utils import tree_flatten
    from mlx_vlm import load
    from mlx_vlm.models.qwen3_5 import language
    from mlx_vlm.prompt_utils import apply_chat_template
    from unsloth_zoo.mlx import generate as engine
    from unsloth_zoo.mlx.generate import BatchStream, GenerationDefaults, GenerationRequest
    model, processor = load(QWEN_VLM_MODEL)
    model._is_vlm_model = True
    rules = " ".join(f"Rule {i}: answer at length." for i in range(300))
    story = GenerationRequest(prompt=apply_chat_template(processor, model.config, f"{rules} Tell a story.", num_images=0))
    poem = GenerationRequest(prompt=apply_chat_template(processor, model.config, "Write a poem.", num_images=0), max_tokens=6)
    extracted, native_extract, scope = [], language._extract_row_cache, engine.single_row_batch_decode
    monkeypatch.setattr(language, "_extract_row_cache", lambda entry, row: extracted.append(row) or native_extract(entry, row))
    if disagreement:
        # A batched step that disagrees with the shortcut in its output or its cache alone.
        native_bypass = engine._bypassing_single_row

        def disagreeing(call, cache):
            out = native_bypass(call, cache)
            for entry in cache if disagreement == "cache" else ():
                if isinstance(getattr(entry, "keys", None), mx.array):
                    entry.keys = entry.keys + 1
            return out + 1 if disagreement == "output" else out

        monkeypatch.setattr(engine, "_bypassing_single_row", disagreeing)
    engine._single_row_decode_class.cache_clear()

    def run(single_row_scope):
        monkeypatch.setattr(engine, "single_row_batch_decode", single_row_scope)
        extracted.clear()
        defaults = GenerationDefaults(max_tokens=24, prefill_batch_size=1, completion_batch_size=4)
        results, state = {}, None
        with BatchStream(model, processor, defaults=defaults) as stream:
            row = stream.add(story)
            stream.add(poem)
            while row not in results:
                results.update((e.index, e.result) for e in stream.step() if e.result is not None)
                batch = stream._session.generator._generation_batch
                if row not in results and len(batch.uids) == 1:
                    state = [mx.array(v) for e in batch.prompt_cache for _, v in tree_flatten(e.state) if isinstance(v, mx.array)]
                    mx.eval(state)
        return results[row], state, len(extracted)

    stock_scope = lambda model: contextlib.nullcontext(model)
    stock, stock_state, stock_extracted = run(stock_scope)
    # The story decodes alone once the poem ends; before mlx-vlm 0.7.11 each such step took the shortcut.
    shortcut = stock_extracted > 0
    assert stock_state is not None and (stock_extracted > 10 or not shortcut)
    for again in (False, True):
        scoped, state, scoped_extracted = run(scope)
        assert (scoped.token_ids, scoped.logprobs) == (stock.token_ids, stock.logprobs)
        assert len(state) == len(stock_state)
        assert all(a.dtype == b.dtype and a.shape == b.shape and mx.array_equal(
            mx.contiguous(a).view(mx.uint8), mx.contiguous(b).view(mx.uint8)).item() for a, b in zip(state, stock_state))
        if disagreement or not shortcut:
            # The disagreeing step is replaced by the shortcut's, which the batch then keeps taking.
            assert scoped_extracted == stock_extracted
        elif again:
            assert scoped_extracted == 0
        else:
            # One step runs both paths to compare them; the batch stays on its own path after that.
            assert 0 < scoped_extracted < stock_extracted
    if not disagreement:
        # generate_batch enters the scope too; equal-length prompts only, so the batch shrinks as copies end.
        rows, short_story = {}, GenerationRequest(prompt=story.prompt, max_tokens=6)
        for name, single_row_scope in (("stock", stock_scope), ("scoped", scope)):
            monkeypatch.setattr(engine, "single_row_batch_decode", single_row_scope)
            extracted.clear()
            rows[name] = engine.generate_batch(model, processor, [story, short_story], defaults=GenerationDefaults(max_tokens=24))
            rows[name + " extracted"] = len(extracted)
        assert [(r.token_ids, r.logprobs) for r in rows["scoped"]] == [(r.token_ids, r.logprobs) for r in rows["stock"]]
        assert (rows["stock extracted"] > 10 or not shortcut) and rows["scoped extracted"] == 0


@metal_only
def test_vlm_stop_strings_cut_generation_through_the_public_path():
    from PIL import Image
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template
    from unsloth_zoo.mlx.generate import (
        GenerationDefaults,
        GenerationRequest,
        generate_batch,
    )
    model, processor = load(VLM_MODEL)
    model._is_vlm_model = True
    prompt = apply_chat_template(processor, model.config, "Name the colour.", num_images=1)
    request = GenerationRequest(prompt=prompt, image=Image.new("RGB", (64, 64), "red"))
    free = generate_batch(model, processor, [request],
                          defaults=GenerationDefaults(max_tokens=12))[0]
    assert len(free.text) > 1
    stop = free.text[1]
    stopped = generate_batch(model, processor, [request], defaults=GenerationDefaults(
        max_tokens=12, stop_strings=(stop,)))[0]
    assert (stopped.finish_reason, stopped.stop_match) == ("stop_string", stop)
    assert free.text.startswith(stopped.text) and stop not in stopped.text
    assert len(stopped.token_ids) < len(free.token_ids)

@metal_only
def test_arrays_cache_advance_patch_only_replaces_the_body_it_reproduces():
    from mlx_lm.models.cache import ArraysCache
    import unsloth_zoo.mlx.generate as generate_module
    from unsloth_zoo.mlx.generate import (
        _has_replaceable_advance,
        _install_arrays_cache_advance_fix,
    )

    _install_arrays_cache_advance_fix()
    # Descriptors now mediate these reads, so a second install must be a no-op.
    assert not _has_replaceable_advance(ArraysCache)
    installed = (ArraysCache.left_padding, ArraysCache.lengths)
    generate_module._ARRAYS_CACHE_ADVANCE_RESOLVED = False
    _install_arrays_cache_advance_fix()
    assert (ArraysCache.left_padding, ArraysCache.lengths) == installed

    # Candidacy follows the compiled body, however similar a different one reads.
    class Incrementing:
        lengths = left_padding = None

        def advance(self, N):
            if self.lengths is not None:
                self.lengths += N
            if self.left_padding is not None:
                self.left_padding += N

    class Decrementing(Incrementing):
        def __init__(self):
            raise AssertionError("candidacy must not instantiate the candidate")

        def advance(self, N):
            if self.lengths is not None:
                self.lengths -= N
            if self.left_padding is not None:
                self.left_padding -= N

    class DefaultedStep(Incrementing):
        def advance(self, N=1):
            if self.lengths is not None:
                self.lengths -= N
            if self.left_padding is not None:
                self.left_padding -= N

    assert not _has_replaceable_advance(Incrementing)
    assert not _has_replaceable_advance(DefaultedStep)
    assert _has_replaceable_advance(Decrementing)

    # A failed attempt is not a decision, so installation stays available afterwards.
    def raise_transient(arrays_cache):
        raise RuntimeError("transient")

    generate_module._ARRAYS_CACHE_ADVANCE_RESOLVED = False
    generate_module._has_replaceable_advance = raise_transient
    try:
        _install_arrays_cache_advance_fix()
        assert not generate_module._ARRAYS_CACHE_ADVANCE_RESOLVED
    finally:
        generate_module._has_replaceable_advance = _has_replaceable_advance
    _install_arrays_cache_advance_fix()
    assert generate_module._ARRAYS_CACHE_ADVANCE_RESOLVED

@metal_only
def test_arrays_cache_advance_defers_instead_of_stranding_metal_buffers():
    from mlx_lm.models.cache import ArraysCache
    from unsloth_zoo.mlx.generate import _install_arrays_cache_advance_fix

    _install_arrays_cache_advance_fix()
    cache = ArraysCache(1)
    cache[0] = mx.zeros((2, 4))
    cache.left_padding, cache.lengths = mx.array([0, 3]), mx.array([9, 5])
    mx.eval(cache[0], cache.left_padding, cache.lengths)
    mx.clear_cache()
    before = mx.get_active_memory()
    advances = [1] * 4000 + [2] * 4000
    for step in advances:
        cache.advance(step)
    # Stock strands a live scalar per field per call; clear_cache() cannot reclaim it.
    assert mx.get_active_memory() - before < len(advances)
    total = sum(advances)
    assert cache.left_padding.tolist() == [-total, 3 - total]
    assert cache.lengths.tolist() == [9 - total, 5 - total]

    # Deferred advances have to survive mlx-lm's own metadata plumbing.
    batch = ArraysCache.merge([ArraysCache(1), ArraysCache(1)])
    batch[0] = mx.zeros((2, 4))
    batch.left_padding = mx.array([0, 2])
    batch.advance(1)
    assert batch.make_mask(3).tolist() == [[True] * 3, [False, True, True]]
    batch.filter(mx.array([1]))
    assert batch.left_padding.tolist() == [1] and batch.batch_size == 1
    batch.prepare(lengths=[4])
    batch.advance(2)
    assert (batch.lengths.tolist(), batch.left_padding.tolist()) == ([2], [-1])
    batch.advance(3)
    batch.prepare(lengths=[7])
    assert batch.lengths.tolist() == [7]
    batch.finalize()
    batch.advance(5)
    assert batch.lengths is None and batch.left_padding is None

    # A pre-patch cache keeps its metadata despite the descriptors now shadowing it.
    legacy = ArraysCache(1)
    legacy.__dict__.clear()
    legacy.__dict__.update(cache=[None], left_padding=mx.array([2]), lengths=None)
    legacy.advance(1)
    assert legacy.left_padding.tolist() == [1] and legacy.lengths is None

    left = ArraysCache(1)
    left[0] = mx.zeros((2, 4))
    left.left_padding, left.lengths = mx.array([0, 4]), mx.array([6, 9])
    right = ArraysCache(1)
    right[0] = mx.zeros((1, 4))
    right.left_padding, right.lengths = mx.array([7]), mx.array([3])
    left.advance(2)
    right.advance(5)
    left.extend(right)
    assert left.left_padding.tolist() == [-2, 2, 2]
    assert left.lengths.tolist() == [4, 7, -2]


@metal_only
def test_a_penalised_row_answers_the_same_batched_and_alone():
    """Penalised on the whole prompt, which a row never sees alone; differing lengths rule out one offset."""
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
    from unsloth_zoo.mlx.generate import (
        GenerationDefaults, GenerationRequest, generate_batch,
    )

    model, tokenizer = load(MODEL)
    prompts = ("red red red red red red red red. Name a colour:", "one one one. Count:")
    penalty = dict(repetition_penalty = 1.6, repetition_context_size = 20)
    batched = generate_batch(model, tokenizer, [
        GenerationRequest(prompt = prompt, max_tokens = 12,
                          logits_processors = make_logits_processors(**penalty))
        for prompt in prompts
    ], defaults = GenerationDefaults())

    for prompt, result in zip(prompts, batched):
        alone = [int(event.token) for event in stream_generate(
            model, tokenizer, tokenizer.encode(prompt, add_special_tokens = False),
            max_tokens = 12, sampler = make_sampler(temp = 0.0),
            logits_processors = make_logits_processors(**penalty),
        ) if event.finish_reason != "stop"]
        assert result.token_ids == alone, prompt


@metal_only
def test_an_image_row_batched_through_mlx_lm_decodes_as_its_input_embeddings_do_alone(monkeypatch):
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    from unsloth_zoo.mlx.generate import GenerationDefaults, GenerationRequest, generate_batch

    model, tokenizer = load(MODEL)
    patch, marker = tokenizer.eos_token_id, tokenizer.eos_token * 4

    def embed_inputs(self, inputs, *, pixel_values):
        text = self.model.embed_tokens(inputs)
        image = pixel_values[0][mx.maximum(mx.cumsum(inputs == patch) - 1, 0)].astype(text.dtype)
        return mx.where((inputs == patch)[:, None], image, text)

    processor = lambda text, images: (text.replace("<image>", marker), [mx.array(image) for image in images])
    processor.image_token = tokenizer.eos_token
    monkeypatch.setattr(type(model), "embed_inputs", embed_inputs, raising = False)
    model._unsloth_supports_images, tokenizer._unsloth_image_processor = True, processor
    prompt, pixels = "Look: <image> What is shown?", mx.random.normal((4, 576), key = mx.random.key(0)) * 0.05
    ids = tokenizer.encode(prompt.replace("<image>", marker), add_special_tokens = False)
    alone = [int(event.token) for event in stream_generate(
        model, tokenizer, ids, max_tokens = 8, sampler = make_sampler(temp = 0.0),
        input_embeddings = embed_inputs(model, mx.array(ids), pixel_values = [pixels])) if event.finish_reason != "stop"]
    batched = generate_batch(model, tokenizer, [GenerationRequest(prompt = "Name a colour:", max_tokens = 8),
        GenerationRequest(prompt = prompt, image = pixels, max_tokens = 8)], defaults = GenerationDefaults(prefill_step_size = 3))
    assert batched[1].token_ids == alone and batched[1].prompt_token_count == len(ids)


@metal_only
def test_gemma3n_decodes_as_the_training_forward_scores():
    """A prompt past the sliding window, then a token at a time, against one uncached pass over the whole rows."""
    from mlx_vlm.models.gemma3n import config, gemma3n
    from unsloth_zoo.mlx.loader import _VLM_MODEL_FIXUPS
    from unsloth_zoo.mlx.utils import _vlm_forward_logits

    text = config.TextConfig(
        model_type="gemma3n_text", hidden_size=64, num_hidden_layers=9, intermediate_size=[128] * 9, head_dim=32,
        num_attention_heads=2, num_key_value_heads=1, num_kv_shared_layers=3, sliding_window=8, laurel_rank=4,
        layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 3, vocab_size=256,
        activation_sparsity_pattern=[0.0] * 9, vocab_size_per_layer_input=256, hidden_size_per_layer_input=8)
    mx.random.seed(0)
    model = gemma3n.Model(config.ModelConfig(
        model_type="gemma3n", text_config=text, vision_config=config.VisionConfig(), audio_config=config.AudioConfig()))
    model.vision_tower = model.audio_tower = nn.Identity()
    for layer in model.language_model.layers:
        # It starts at zero, which would silence the per-layer inputs.
        layer.altup.correct_output_scale = mx.ones_like(layer.altup.correct_output_scale)
    for fixup in _VLM_MODEL_FIXUPS:
        fixup(model)
    ids, prompt = mx.random.randint(0, 256, (2, 24)), 16

    language, cache = model.language_model, model.language_model.make_cache()
    features = model.get_input_embeddings(ids[:, :prompt])
    decoded = [language(ids[:, :prompt], inputs_embeds=features.inputs_embeds,
                        per_layer_inputs=features.per_layer_inputs, cache=cache).logits]
    decoded += [language(ids[:, i:i + 1], cache=cache).logits for i in range(prompt, ids.shape[1])]
    scored = _vlm_forward_logits(model, {"input_ids": ids, "attention_mask": mx.ones_like(ids)})
    assert mx.allclose(mx.concatenate(decoded, axis=1), scored, rtol=0, atol=1e-3)


def _residual_equal(actual, expected):
    assert bool(mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)))


class ResidualNormBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.tail_norm = nn.RMSNorm(width)
        self.layer_scalar = mx.array([0.75])

    def __call__(self, h, tail = True):
        residual = h
        h = self.norm(h)
        h = residual + h
        if tail:
            residual = h
            gate = h * 0.5
            gate = self.tail_norm(gate)
            h = residual + gate
        if self.layer_scalar is not None:
            h = h * self.layer_scalar
        return h, tail


@pytest.mark.parametrize("cancel", [False, True])
@metal_only
def test_generation_mode_applies_residual_norm_and_restores(cancel):
    from contextlib import nullcontext
    from unsloth_zoo.mlx.generate import generation_mode

    models = [ResidualNormBlock(128), ResidualNormBlock(128)]
    root = nn.Sequential(*models)
    root.train()
    models[1].eval()
    flags = [module.training for module in root.modules()]
    x = mx.random.normal((1, 1, 128))
    expected = [model(x)[0] for model in models]
    mx.eval(expected)
    with pytest.raises(RuntimeError, match = "cancel") if cancel else nullcontext():
        with generation_mode(root):
            with generation_mode(root):
                assert all(not module.training for module in root.modules())
                for model, native in zip(models, expected):
                    assert type(model) is not ResidualNormBlock
                    _residual_equal(model(x)[0], native)
            assert all(type(model) is not ResidualNormBlock for model in models)
            if cancel:
                raise RuntimeError("cancel")
    assert all(type(model) is ResidualNormBlock for model in models)
    assert [module.training for module in root.modules()] == flags


@pytest.mark.parametrize("vlm", [False, True], ids = ["text", "vlm"])
@pytest.mark.parametrize("cancel", [False, True], ids = ["complete", "cancel"])
@metal_only
def test_loader_generate_applies_residual_norm_and_restores(monkeypatch, vlm, cancel):
    from contextlib import nullcontext
    import mlx_lm
    import mlx_vlm
    from unsloth_zoo.mlx import loader

    models = [ResidualNormBlock(128), ResidualNormBlock(128)]
    root = nn.Sequential(*models)
    root._tokenizer = types.SimpleNamespace(eos_token_ids = {2})
    root._is_vlm_model = vlm
    root.eval()
    x = mx.random.normal((1, 1, 128))
    expected = [model(x)[0] for model in models]
    mx.eval(expected)

    def stream(model, *args, **kwargs):
        assert model is root
        for index, (block, native) in enumerate(zip(models, expected)):
            assert type(block) is not ResidualNormBlock
            _residual_equal(block(x)[0], native)
            yield types.SimpleNamespace(token = 7 + index)
        if cancel:
            raise RuntimeError("cancel")

    monkeypatch.setattr(mlx_vlm if vlm else mlx_lm, "stream_generate", stream)
    with pytest.raises(RuntimeError, match = "cancel") if cancel else nullcontext():
        output = loader._mlx_generate(root, input_ids = [[1, 2]], max_new_tokens = 2)
        assert output.tolist() == [[1, 2, 7, 8]]
    assert all(type(model) is ResidualNormBlock for model in models)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@metal_only
def test_residual_norm_matches_reduction_rounding_and_scale(dtype):
    from unsloth_zoo.mlx import inference as decode
    for width in (63, 127, 128, 129, 1536, 4095, 4096):
        mx.random.seed(width)
        norm = nn.RMSNorm(width, eps = 1e-6)
        norm.weight = mx.random.normal((width,)).astype(dtype)
        norm.eval()
        # The last entry spreads magnitudes within each row; uniform rows agree bitwise even without fma.
        for magnitude in (0.01, 1., 10., None):
            spread = mx.power(10., mx.random.uniform(-4, 4, (1, 1, width)))
            x = (mx.random.normal((1, 1, width)) * (spread if magnitude is None else magnitude)).astype(dtype)
            residual = mx.random.normal(x.shape).astype(dtype)
            for scale in (None, mx.array(0.7, dtype), mx.array([1.5], dtype)):
                expected = residual + norm(x)
                if scale is not None:
                    expected = expected * scale
                _residual_equal(decode._residual_norm_add(norm, x, residual, scale), expected)


@metal_only
def test_residual_norm_scope_mutations_and_restore(monkeypatch):
    from unsloth_zoo.mlx import inference as decode
    models = [ResidualNormBlock(128), ResidualNormBlock(128)]
    root = nn.Sequential(*models)
    root.set_dtype(mx.bfloat16)
    root.eval()
    x = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)
    calls = []
    apply = decode._norm_add_apply
    def observed(*args):
        calls.append(None)
        return apply(*args)
    monkeypatch.setattr(decode, "_norm_add_apply", observed)
    with pytest.raises(RuntimeError, match = "cancel"):
        with decode.fused_residual_norm(root):
            assert all(type(m) is not ResidualNormBlock for m in models)
            with decode.fused_residual_norm(root):
                for model in models:
                    for factor in (2., .25):
                        model.norm.weight = model.norm.weight * factor
                        model.tail_norm.weight = model.tail_norm.weight / factor
                        for tail in (False, True):
                            calls.clear()
                            expected = ResidualNormBlock.__call__(model, x, tail)[0]
                            _residual_equal(model(x, tail)[0], expected)
                            assert len(calls) == 1 + int(tail)
            original = nn.RMSNorm.__call__
            monkeypatch.setattr(nn.RMSNorm, "__call__", lambda self, value: original(self, value) * 0.5)
            for model in models:
                calls.clear()
                _residual_equal(model(x)[0], ResidualNormBlock.__call__(model, x)[0])
                assert not calls
            raise RuntimeError("cancel")
    assert all(type(m) is ResidualNormBlock for m in models)


@metal_only
def test_residual_norm_fallbacks(monkeypatch):
    from unsloth_zoo.mlx import inference as decode
    model = ResidualNormBlock(128)
    model.eval()
    def unexpected(*args):
        pytest.fail("unsupported input reached residual norm kernel")
    monkeypatch.setattr(decode, "_norm_add_apply", unexpected)
    with decode.fused_residual_norm(model):
        for shape in ((2, 1, 128), (1, 3, 128)):
            x = mx.random.normal(shape)
            _residual_equal(model(x)[0], ResidualNormBlock.__call__(model, x)[0])
        x = mx.random.normal((1, 1, 128))
        model.train()
        _residual_equal(model(x)[0], ResidualNormBlock.__call__(model, x)[0])
        model.eval()
        model.norm.train()
        model.tail_norm.train()
        _residual_equal(model(x)[0], ResidualNormBlock.__call__(model, x)[0])
    monkeypatch.setattr(decode, "_residual_norm_kernel", lambda: None)
    with decode.fused_residual_norm(model):
        assert type(model) is ResidualNormBlock


@metal_only
def test_residual_norm_respects_an_existing_native_patch(monkeypatch):
    from unsloth_zoo.mlx import inference as decode
    class FreshBlock(ResidualNormBlock):
        pass
    model = FreshBlock(128)
    model.eval()
    original = mx.fast.rms_norm
    monkeypatch.setattr(mx.fast, "rms_norm", lambda *args, **kwargs: original(*args, **kwargs) * 0.5)
    x = mx.random.normal((1, 1, 128))
    expected = model(x)[0]
    with decode.fused_residual_norm(model):
        _residual_equal(model(x)[0], expected)


def test_residual_norm_scope_tolerates_a_stand_in_without_training(monkeypatch):
    """Reading `.training` on a plain stand-in from named_modules() raises; the scope checks type first."""
    from unsloth_zoo.mlx import inference as decode

    class _StandIn:
        pass

    class _Root:
        def named_modules(self):
            return [("stand_in", _StandIn())]

    # Off Metal the scope returns before the loop, so give it a kernel to get past that.
    monkeypatch.setattr(decode, "_residual_norm_kernel", lambda: object())
    root = _Root()
    with decode.fused_residual_norm(root) as yielded:
        assert yielded is root


def _quantized(N, K, group_size, dtype, bits = 4, seed = 0):
    w = mx.random.normal((N, K), key = mx.random.key(seed)) * 0.05
    return mx.quantize(w.astype(dtype), group_size = group_size, bits = bits)


_EVERY_ROW = ((4, None, 0, None, 1, 16), (8, None, 0, None, 1, 16))


class _QuantizedHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.QuantizedEmbedding(512, 512, group_size = 64, bits = 4)
        self.proj = nn.QuantizedLinear(512, 512, bias = True, group_size = 64, bits = 8)
        self.odd = nn.QuantizedLinear(512, 352, bias = False, group_size = 64, bits = 4)
        self.set_dtype(mx.bfloat16)
        self.eval()

    def __call__(self, x):
        return self.embed.as_linear(self.proj(x)), self.odd(x)


@real_mlx_only
def test_nax_quantized_linear_scope_swaps_a_shared_module_once(monkeypatch):
    from unsloth_zoo.mlx import inference, matmul, nax

    model = _QuantizedHead()
    model.alias = model.proj   # reachable under two paths, as tied or shared modules are
    monkeypatch.setattr(matmul, "_SIMD_QMM_ROWS", _EVERY_ROW)
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)   # UNSLOTH_MLX_NAX=0 alone still leaves stock running NAX (attention._stock_runs_nax)
    monkeypatch.setattr(matmul, "simd_qmm_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    with inference.nax_quantized_linear(model):
        assert type(model.alias).__name__ == "_SimdSmallMQuantizedLinear"
        assert model.proj._unsloth_nax_qmm_scopes == 1
    assert type(model.proj) is nn.QuantizedLinear and "_unsloth_nax_qmm_rows" not in model.proj


def _apple_gpu():
    if not (_METAL and _HAS_REAL_MLX):
        return False
    from unsloth_zoo.mlx import nax
    return nax._gpu_generation() is not None


# simdgroup matrices are only known to lay out their elements this way on Apple's own GPUs.
apple_gpu_only = pytest.mark.skipif(not _apple_gpu(), reason="requires a non-paravirtual Apple GPU")


@real_mlx_only
def test_speculative_decode_keeps_an_unregistered_models_batch_whole():
    from unsloth_zoo.mlx import inference

    model = nn.Module()
    model.proj = nn.QuantizedLinear(128, 128, bias = False, group_size = 64, bits = 4)
    model.eval()
    x = mx.ones((3, 1, 128))
    plain = model.proj(x)
    with patch.object(mx, "quantized_matmul", wraps = mx.quantized_matmul) as multiply:
        with inference.inference_scopes(model, ("batch", "speculative"), fast_verify = False):
            actual = model.proj(x)
    assert [call.args[0].shape for call in multiply.call_args_list] == [x.shape]
    assert mx.array_equal(actual, plain).item()


@apple_gpu_only
def test_singleton_decode_serves_only_a_call_naming_the_speculative_trait(monkeypatch):
    from unsloth_zoo.mlx import inference
    monkeypatch.setattr(inference, "_verifies_row_exact", lambda modules: True)
    monkeypatch.delenv("UNSLOTH_MLX_FAST_VERIFY", raising = False)
    model = nn.Module()
    model.proj = nn.QuantizedLinear(512, 512, bias = False, group_size = 64, bits = 4)
    model.eval()
    for call, served in ((None, False), ((), False), (("batch", "vision"), False), (("batch", "speculative"), True)):
        with inference.inference_scopes(model, call):
            assert ("_unsloth_singleton_scopes" in vars(model.proj)) == served, call


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("bits", [4, 8])
@apple_gpu_only
def test_simd_qmm_matches_native(bits, group_size, dtype):
    from unsloth_zoo.mlx import matmul

    for N, groups in ((328, 68), (72, 17), (64, 1)):   # uneven K splits, and the last one unsplit
        K = group_size * groups
        w, scales, biases = _quantized(N, K, group_size, dtype, bits, seed = groups)
        for M in (2, 3, 5, 6, 8, 9, 16, 21, 24):   # the few-row kernel takes up to 5 rows
            # Rows differ in scale and the rows after M are NaN, so a row mix-up or a read past M shows.
            padded = mx.random.normal((M + 16, K), key = mx.random.key(M)) * (1 + mx.arange(M + 16)[:, None])
            x = mx.where(mx.arange(M + 16)[:, None] < M, padded, mx.nan).astype(dtype)[:M]
            got = matmul.simd_qmm(x, w, scales, biases, group_size, bits).astype(mx.float32)
            with mx.stream(mx.cpu):
                weight = mx.dequantize(w, scales.astype(mx.float32), biases.astype(mx.float32),
                                       group_size = group_size, bits = bits)
                exact = x.astype(mx.float32) @ weight.T
                terms = mx.abs(x.astype(mx.float32)) @ mx.abs(weight).T
                bound = mx.finfo(dtype).eps * mx.abs(exact) + K * 2.0 ** -23 * terms
                mx.eval(exact, bound)
            assert mx.all(mx.abs(got - exact) <= bound).item(), (N, groups, M)


@apple_gpu_only
def test_simd_qmm_takes_the_few_row_kernel_up_to_5_rows(monkeypatch):
    from unsloth_zoo.mlx import matmul

    built, metal_kernel = [], mx.fast.metal_kernel
    monkeypatch.setattr(mx.fast, "metal_kernel", lambda **kwargs: built.append(kwargs) or metal_kernel(**kwargs))
    matmul._simd_qmm_launch.cache_clear()
    took = []
    for bits, M in ((4, 5), (4, 6), (8, 5), (8, 6)):
        w, scales, biases = _quantized(64, 128, 64, mx.bfloat16, bits, seed = M)
        mx.eval(matmul.simd_qmm(mx.ones((M, 128), mx.bfloat16), w, scales, biases, 64, bits))
        took.append(built[-1]["source"].endswith(matmul._SIMD_QMM_FEW_ROW_SOURCE))
    assert took == [True, False, True, False]
    # MLX recompiles a kernel whose name comes back with another source.
    assert len({kwargs["name"] for kwargs in built}) == len(built)
    matmul._simd_qmm_launch.cache_clear()
    # The first-use check is keyed by this, so each row count of the few-row kernel is checked on its own.
    assert len({matmul.simd_qmm_geometry(M, 328, 512, 64) for M in range(1, 9)}) == 6


def test_simd_qmm_covers_4_and_8_bit_weights_where_stock_has_no_nax(monkeypatch):
    from unsloth_zoo.mlx import matmul, nax

    for args in ((328, 512, 64, 4, "affine"), (328, 512, 64, 8, "affine"), (1 << 18, 1 << 14, 64, 8, "affine")):
        assert matmul.simd_qmm_supported(*args)
    for args in ((324, 512, 64, 4, "affine"), (328, 480, 64, 4, "affine"), (328, 512, 16, 4, "affine"),
                 (328, 512, 64, 5, "affine"), (328, 512, 32, 4, "mxfp4"),
                 (1 << 18, 1 << 15, 128, 8, "affine"),   # 2^31 packed words
                 ((1 << 29) - 8, 32, 32, 4, "affine")):   # 5 rows of output past 2^31
        assert not matmul.simd_qmm_supported(*args)
    assert matmul.simd_qmm_geometry(9, 328, 512, 64)[:2] == (16, 8) and matmul.simd_qmm_geometry(8, 328, 128, 64)[:2] == (8, 2)
    monkeypatch.setattr(nax.mx.metal, "is_available", lambda: True)
    # An M5 dispatches no NAX kernels below macOS 26.2 (no NAX GPU) or from a wheel built without them.
    for architecture, nax_gpu, stock_kernels, expected in (
            ("applegpu_g15s", False, True, True), ("applegpu_g17s", True, True, False),
            ("applegpu_g17s", False, True, True), ("applegpu_g17s", True, False, True), ("air64_v27", False, True, False)):
        monkeypatch.setattr(nax, "_gpu_architecture", lambda: architecture)
        monkeypatch.setattr(nax, "_nax_gpu", lambda: nax_gpu)
        monkeypatch.setattr(nax, "_stock_nax_kernels", lambda: stock_kernels)
        assert matmul.simd_qmm_available() is expected, architecture
    # Shipped rows: projections take 3-24, a wide 4-bit head 3-4; wider 8-bit and small projections none.
    assert [matmul.simd_qmm_row_range(*args) for args in (
        (4096, 2048, 64, 4), (4096, 2048, 64, 8), (151936, 2560, 64, 4), (8192, 2048, 64, 8), (1024, 1024, 64, 4))] == [
        (3, 24), (3, 24), (3, 4), (0, -1), (0, -1)]
    low, high = matmul.SIMD_QMM_STOCK_ROWS
    assert 4 < low <= high < 17
    monkeypatch.setattr(matmul, "_SIMD_QMM_ROWS", ((4, None, 1 << 20, 4096, 5, 30), (4, None, 1 << 21, None, 7, 12),
                                                (8, None, 1 << 20, None, 6, 16)))
    assert [matmul.simd_qmm_row_range(N, K, 64, 4) for N, K in ((4096, 256), (8192, 256), (4096, 128))] == [
        (5, 24), (7, 12), (0, -1)]
    assert matmul.simd_qmm_row_range(4096, 256, 64, 8) == (6, 16)


@apple_gpu_only
def test_nax_quantized_linear_scope_routes_without_nax(monkeypatch, caplog):
    from unsloth_zoo.mlx import inference, matmul, nax

    model = _QuantizedHead()
    calls = []
    kernel = matmul.simd_qmm
    monkeypatch.setattr(matmul, "simd_qmm", lambda *args: calls.append(args[0].shape[0]) or kernel(*args))
    checked, check = [], inference._nax_small_m_qmm
    monkeypatch.setattr(inference, "_nax_small_m_qmm", lambda *args: checked.append(1) or check(*args))
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)
    monkeypatch.setattr(matmul, "simd_qmm_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    monkeypatch.setattr(matmul, "_SIMD_QMM_ROWS", ((4, None, 0, None, 1, 20), (8, None, 0, None, 1, 20)))
    monkeypatch.setattr(nax, "int8_prefill_min_rows", lambda N, K: 17)
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    monkeypatch.delenv("UNSLOTH_MLX_SIMD_QMM", raising = False)
    caplog.set_level("INFO", logger = inference.__name__)

    def run(rows):
        calls.clear()
        checked.clear()
        return model(mx.random.normal((rows, 1, 512), key = mx.random.key(rows)).astype(mx.bfloat16))

    monkeypatch.setattr(matmul, "SIMD_QMM_STOCK_ROWS", (6, 12))
    takes_kernel = lambda rows: 2 <= rows <= 20 and not 6 <= rows <= 12
    natives = {rows: run(rows) for rows in (1, 2, 5, 6, 12, 13, 20, 21, 1024)}
    with inference.nax_quantized_linear(model, True):   # int8 prefill needs NAX: asking for it changes nothing
        assert [type(m).__name__ for m in (model.embed, model.proj, model.odd)] == [
            "_SimdSmallMQuantizedEmbedding", "_SimdSmallMQuantizedLinear", "_SimdSmallMQuantizedLinear"]
        assert not any(m._unsloth_nax_int8_prefill_rows for m in (model.embed, model.proj, model.odd))
        for rows, native in natives.items():
            routed = run(rows)
            assert calls == ([rows] * 3 if takes_kernel(rows) else [])
            # Unrouted rows (stock band included) return native unchecked; dense prefill starts at 1024.
            assert len(checked) == (3 if takes_kernel(rows) or rows == 1024 else 0)
            for a, b in zip(routed, native):
                assert mx.allclose(a, b, rtol = 2e-2, atol = 2e-2).item()
        assert len(inference._NAX_QMM_VERIFIED) == 12 and all(inference._NAX_QMM_VERIFIED.values())
        block = mx.random.normal((1, 4, 512), key = mx.random.key(4)).astype(mx.bfloat16)
        for x, routes in ((block, False), (block.reshape(4, 1, 512), True), (block.reshape(2, 2, 512), True),
                          (block.reshape(4, 512), True), (block[0, :1], False)):
            calls.clear()   # one sequence's block of positions stays native; the same rows as sequences route
            checked.clear()
            model(x)
            assert calls == ([4] * 3 if routes else []) and len(checked) == (3 if routes else 0)
        checked.clear()   # a prefill-sized block still reaches the prefill routes
        model(mx.zeros((1, 1024, 512), mx.bfloat16))
        assert len(checked) == 3
        # The memo holds while the weight layout does: new values are read; scales promoted in place go native.
        supported, support = [], matmul.simd_qmm_supported
        monkeypatch.setattr(matmul, "simd_qmm_supported", lambda *args: supported.append(1) or support(*args))
        routed = run(2)
        assert calls == [2] * 3 and not supported
        model.odd.scales, model.odd.biases = model.odd.scales * 2, model.odd.biases * 2
        assert mx.array_equal(run(2)[1], 2 * routed[1]).item() and not supported
        model.odd.scales += mx.array(0, mx.float32)
        assert run(2)[1].dtype == mx.float32 and calls == [2] * 2 and len(supported) == 1
        model.odd.scales = model.odd.scales.astype(mx.bfloat16)
        run(2)
        model.odd.group_size = 128   # the native call refuses what the kernel would misread
        with pytest.raises(ValueError):
            run(2)
        model.odd.group_size = 64
        assert sum("SIMD small-row kernel; UNSLOTH_MLX_SIMD_QMM=0" in r.getMessage() for r in caplog.records) == 1
    assert [type(m) for m in (model.embed, model.proj, model.odd)] == [nn.QuantizedEmbedding] + [nn.QuantizedLinear] * 2
    assert not any("_unsloth_nax_qmm_ready" in m.__dict__ for m in (model.embed, model.proj, model.odd))
    for blocker in ("kill switch", "gap closed", "probe failed", "NAX"):
        with monkeypatch.context() as patch:
            if blocker == "kill switch":
                patch.setenv("UNSLOTH_MLX_SIMD_QMM", "0")
            patch.setattr(nax, "gap_open", lambda name: (blocker, name) != ("gap closed", "small_m_qmm_simd"))
            patch.setattr(nax, "kernel_probe_passed", lambda key, *args: (blocker, key) != ("probe failed", matmul.SIMD_QMM_PROBE_KEY))
            patch.setattr(nax, "nax_available", lambda: blocker == "NAX")   # where stock has NAX, stock serves small rows
            with inference.nax_quantized_linear(model):
                assert type(model.embed) is nn.QuantizedEmbedding


@apple_gpu_only
def test_small_row_scope_composes_restores_and_falls_back(monkeypatch, caplog):
    import functools
    from unsloth_zoo.mlx import inference, matmul, nax
    from unsloth_zoo.mlx.generate import generation_mode

    monkeypatch.setattr(inference, "_verifies_row_exact", lambda modules: True)
    monkeypatch.setenv("UNSLOTH_MLX_DENSE_PREFILL", "1")
    model = _QuantizedHead()
    calls = []
    kernel = matmul.simd_qmm
    monkeypatch.setattr(matmul, "simd_qmm", lambda *args: calls.append((len(args[0]), args[5])) or kernel(*args))
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)
    monkeypatch.setattr(matmul, "simd_qmm_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    # The 8-bit projection routes up to 8 rows only, so at 12 only the 4-bit embedding does; `odd` is too small.
    monkeypatch.setattr(matmul, "_SIMD_QMM_ROWS", ((4, None, 1 << 18, None, 1, 16), (8, None, 0, None, 1, 8)))
    monkeypatch.setattr(matmul, "SIMD_QMM_STOCK_ROWS", (0, -1))
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    caplog.set_level("INFO", logger = inference.__name__)

    def run(rows):
        calls.clear()
        return model(mx.random.normal((rows, 1, 512), key = mx.random.key(rows)).astype(mx.bfloat16))

    natives = {rows: run(rows) for rows in (1, 4, 8, 12)}
    linear_call = nn.QuantizedLinear.__call__
    with monkeypatch.context() as patch:   # a transient wrapper, e.g. training patches during eval sampling
        patch.setattr(nn.QuantizedLinear, "__call__", functools.wraps(linear_call)(lambda *a: linear_call(*a)))
        with inference.nax_quantized_linear(model):
            assert type(model.proj) is nn.QuantizedLinear
    with generation_mode(model, call = ("batch", "speculative")):
        with inference.nax_quantized_linear(model):
            classes = inference._nax_qmm_classes(inference._SIMD_QMM_ROUTE, nn.QuantizedLinear.__call__,
                                                  nn.QuantizedEmbedding.as_linear)
            assert [type(m)._unsloth_singleton_native for m in (model.embed, model.proj)] == [
                classes[nn.QuantizedEmbedding], classes[nn.QuantizedLinear]]
            assert all(m._unsloth_nax_qmm_scopes > 0 for m in (model.embed, model.proj))
            assert type(model.odd)._unsloth_singleton_native is inference._dense_qmm_class(nn.QuantizedLinear.__call__)
            assert model.odd._unsloth_dense_qmm_scopes == 1 and not getattr(model.odd, "_unsloth_nax_qmm_scopes", 0)
        run(4)
        assert not calls   # speculative rows keep stock's one-row arithmetic
    with generation_mode(model, call = ("batch",)):
        with inference.nax_quantized_linear(model):
            pass
        assert type(model.proj) is not nn.QuantizedLinear   # the outer scope still owns it
        for rows, native in natives.items():
            routed = run(rows)
            assert calls == {1: [], 4: [(4, 8), (4, 4)], 8: [(8, 8), (8, 4)], 12: [(12, 4)]}[rows]   # (rows, bits)
            for a, b in zip(routed, native):
                assert mx.allclose(a, b, rtol = 2e-2, atol = 2e-2).item()
        assert inference._NAX_QMM_VERIFIED and all(inference._NAX_QMM_VERIFIED.values())
        assert sum("SIMD small-row kernel" in r.getMessage() for r in caplog.records) == 1
        model.train()
        run(4)
        assert not calls   # training stays native
        model.eval()
        monkeypatch.setattr(nn.QuantizedLinear, "__call__", lambda self, x: linear_call(self, x) * 0)
        assert not any(mx.any(out).item() for out in run(4)) and not calls   # drifted: native, new body
        monkeypatch.undo()
    assert (type(model.embed), type(model.proj), type(model.odd)) == (nn.QuantizedEmbedding, nn.QuantizedLinear, nn.QuantizedLinear)
    assert not any(name in vars(module) for module in (model.embed, model.proj, model.odd)
                   for name in ("_unsloth_nax_qmm_scopes", "_unsloth_dense_qmm_scopes", "_unsloth_singleton_scopes"))
    assert "_unsloth_nax_qmm_rows" not in model.proj
    model._unsloth_mlx_distributed_parallel_mode = "tensor"
    with monkeypatch.context() as patch:
        patch.setattr(nax, "nax_available", lambda: False)
        patch.setattr(matmul, "simd_qmm_available", lambda: True)
        patch.setattr(nax, "kernel_probe_passed", lambda *args: True)
        patch.setattr(matmul, "_SIMD_QMM_ROWS", ((8, None, 0, None, 1, 8),))
        with inference.nax_quantized_linear(model):
            assert type(model.proj) is nn.QuantizedLinear   # a distributed model stays native
        model._unsloth_mlx_distributed_parallel_mode = None
        with inference.nax_quantized_linear(model):
            assert type(model.proj) is not nn.QuantizedLinear


@apple_gpu_only
def test_small_row_first_use_check_rejects_a_wrong_kernel(monkeypatch):
    from unsloth_zoo.mlx import inference, matmul, nax

    model = _QuantizedHead()
    kernel = matmul.simd_qmm
    monkeypatch.setattr(matmul, "simd_qmm", lambda *args: kernel(*args) * 1.1)
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)
    monkeypatch.setattr(matmul, "simd_qmm_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    monkeypatch.setattr(matmul, "_SIMD_QMM_ROWS", _EVERY_ROW)
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    native = model.proj(x := mx.random.normal((3, 512), key = mx.random.key(3)).astype(mx.bfloat16))
    compiled = mx.compile(model.proj)(x)   # stock compiled and eager can differ in the last bit
    with inference.nax_quantized_linear(model):
        assert mx.array_equal(mx.compile(model.proj)(x), compiled).item()   # unverifiable in a transform
        assert mx.array_equal(model.proj(x), native).item()
    assert list(inference._NAX_QMM_VERIFIED.values()) == [False]


@apple_gpu_only
def test_small_row_first_use_check_refuses_a_kernel_that_fails_to_build(monkeypatch):
    from unsloth_zoo.mlx import inference, matmul, nax

    model, checks = _QuantizedHead(), []

    def unbuilt(x):   # MLX's own build error, so the refusal matches what MLX raises
        kernel = mx.fast.metal_kernel(name = "unsloth_unbuildable", input_names = ["x"], output_names = ["out"],
                                      source = "not metal;")
        return kernel(inputs = [x], grid = (32, 1, 1), threadgroup = (32, 1, 1), output_shapes = [x.shape],
                      output_dtypes = [x.dtype])[0]

    def unbuildable(x, *args):
        checks.append(1)
        mx.eval(unbuilt(x))

    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)
    monkeypatch.setattr(matmul, "simd_qmm_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    monkeypatch.setattr(matmul, "_SIMD_QMM_ROWS", _EVERY_ROW)
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    native = model.proj(x := mx.random.normal((3, 512), key = mx.random.key(3)).astype(mx.bfloat16))
    with inference.nax_quantized_linear(model):
        with pytest.raises(RuntimeError, match = re.escape(inference._FAILED_BUILD)):
            mx.eval(model.proj(unbuilt(x)))
    assert inference._NAX_QMM_VERIFIED == {}
    monkeypatch.setattr(inference, "_nax_qmm_matches_native", unbuildable)
    work = inference.first_use_work()
    with inference.nax_quantized_linear(model):
        for _ in range(2):
            assert mx.array_equal(model.proj(x), native).item()
    assert len(checks) == 1 and list(inference._NAX_QMM_VERIFIED.values()) == [False]
    assert inference.first_use_work() == work + 1


class _PrefillProjections(nn.Module):
    def __init__(self):
        super().__init__()
        self.wide = nn.QuantizedLinear(512, 2048, bias = True, group_size = 64, bits = 8)
        self.small = nn.QuantizedLinear(512, 32, bias = False, group_size = 64, bits = 4)  # too few output tiles
        self.wide.bias = mx.random.normal((2048,), key = mx.random.key(5))
        self.set_dtype(mx.bfloat16)
        self.eval()

    def __call__(self, x):
        return self.wide(x), self.small(x)


def _same_bits(outputs, natives):
    return all(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item() for a, b in zip(outputs, natives))


@pytest.fixture
def lane_metal_launches(monkeypatch):
    from unsloth_zoo.mlx import matmul

    launches, build = [], mx.fast.metal_kernel

    def traced(*args, **kwargs):
        kernel, name = build(*args, **kwargs), kwargs.get("name", "")
        if name.startswith("unsloth_lane_qmm_"):
            return lambda **options: launches.append((name, options["grid"], kwargs["source"])) or kernel(**options)
        return kernel

    monkeypatch.setattr(mx.fast, "metal_kernel", traced)
    matmul._lane_simd_kernel.cache_clear()
    yield launches
    matmul._lane_simd_kernel.cache_clear()


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits,group_size", [(4, 64), (8, 32), (6, 128), (3, 64), (3, 32), (5, 32), (6, 32), (2, 128)])
@apple_gpu_only
def test_lane_qmm_rows_do_not_depend_on_the_call_and_stay_within_fp32_reordering(monkeypatch, bits, group_size, dtype, lane_metal_launches):
    from unsloth_zoo.mlx import matmul, nax

    built, metal_kernel = [], mx.fast.metal_kernel
    monkeypatch.setattr(mx.fast, "metal_kernel", lambda **kwargs: built.append(kwargs["name"]) or metal_kernel(**kwargs))
    monkeypatch.setattr(matmul, "_LANE_WIDE_COLUMNS", 192)
    matmul._lane_simd_kernel.cache_clear()
    K = 64 * group_size
    for N in (136, 160, 192):
        w, scales, biases = _quantized(N, K, group_size, dtype, bits, seed = bits)
        x = (mx.random.normal((32, K), key = mx.random.key(group_size)) * (1 + mx.arange(32)[:, None])).astype(dtype)
        full = matmul.lane_qmm(x, w, scales, biases, group_size, bits)
        if not matmul._lane_tensor_units(N, bits):
            for M, groups in ((32, None), (8, None), (8, 40)):
                matmul._lane_simd_kernel.cache_clear()
                seen = len(built)
                two = matmul.lane_qmm(x[:M], w, scales, biases, group_size, bits, groups = groups)
                assert built[seen:] and all("_twogroups_" in name for name in built[seen:]), built[seen:]
                seen = len(built)
                one = matmul.lane_qmm(x[:M], w, scales, biases, group_size, bits, groups = groups, reader = "slices")
                assert built[seen:] and not any("_twogroups_" in name for name in built[seen:]), built[seen:]
                assert mx.array_equal(mx.view(one, mx.uint16), mx.view(two, mx.uint16)).item(), (N, M, groups)
        for start, M in ((0, 1), (3, 1), (5, 6), (9, 16), (0, 17), (15, 17), (31, 1)):
            launched = len(lane_metal_launches)
            part = matmul.lane_qmm(x[start:start + M], w, scales, biases, group_size, bits)
            assert mx.array_equal(mx.view(part, mx.uint16), mx.view(full[start:start + M], mx.uint16)).item(), (N, start, M)
            if group_size == 32 and bits in (3, 5, 6) and M in (6, 16, 17):
                assert any("_pairs32_" in name for name, _, _ in lane_metal_launches[launched:]) == (M <= 16 and not nax.nax_available())
                if N == 192 and M <= 16 and not nax.nax_available():
                    assert [grid[1] for _, grid, _ in lane_metal_launches[launched:]] == [N // 32]
        with mx.stream(mx.cpu):
            weight = mx.dequantize(w, scales.astype(mx.float32), biases.astype(mx.float32), group_size = group_size,
                                   bits = bits)
            exact = x.astype(mx.float32) @ weight.T
            bound = mx.finfo(dtype).eps * mx.abs(exact) + K * 2.0 ** -23 * (mx.abs(x.astype(mx.float32)) @ mx.abs(weight).T)
            mx.eval(exact, bound)
        assert mx.all(mx.abs(full.astype(mx.float32) - exact) <= bound).item(), N
    matmul._lane_simd_kernel.cache_clear()
    tensor = nax.nax_available() and bits in (4, 8)
    assert any("tensor" in name for name in built) == tensor
    assert any("paired" in name for name in built) == (bits in (2, 4))
    column_tiles = 192 // 8 // matmul._lane_launch(1, 192, K, group_size, bits, dtype).keywords["grid"][1]
    shallow = bits >= 8 or bits >= 6 and K // 8 < 640
    assert tensor or column_tiles == (1 if not nax.nax_available() and shallow else 4 if bits in (2, 4) else 2)
    assert [matmul._lane_launch(16, n, K, group_size, bits, dtype).keywords["grid"][2] for n in (160, 192)] == [1, 2 if bits == 2 else 1]
    folded = tensor and bits == 8 and dtype == mx.bfloat16   # the bias reader splits K four ways
    assert matmul._lane_launch(1, 160, K, group_size, bits, dtype).keywords["threadgroup"][0] == 32 * (4 if folded else 8)


@pytest.mark.parametrize("bits,N,K,group_size", [(2, 8192, 4160, 64), (3, 8192, 2112, 64), (5, 8192, 2112, 64), (6, 8192, 8256, 64),
                                                 (2, 8192, 4160, 32), (2, 8192, 4096, 32)])
@nax_only
def test_staged_affine_lane_keeps_each_rows_bits(monkeypatch, bits, N, K, group_size, dtype = mx.bfloat16):
    from unsloth_zoo.mlx import matmul

    w = _quantized(N, K, group_size, dtype, bits, seed = bits)
    x = mx.random.normal((32, K), key = mx.random.key(bits + 1)).astype(dtype)
    lane = lambda a, weight = w: matmul.lane_qmm(a, *weight, group_size, bits, output_dtype = mx.float32)
    order = [(7 * i + 5) % 32 for i in range(32)]
    full = lane(x)
    for m in range(1, 33):
        assert matmul.lane_qmm_geometry(m, N, K, group_size, bits = bits, dtype = dtype, packed = False)[1] == "codes"
        part = lane(mx.contiguous(x[order[:m]]))
        assert mx.array_equal(part.view(mx.uint32), full[order[:m]].view(mx.uint32)).item(), m
    other = tuple(mx.contiguous(mx.concatenate((a, a[:32]))[::-1]) for a in w)
    z = x[9:21]
    a, b = matmul.lane_qmms(z, (w, other), group_size, bits)
    assert _same_bits((a, b), (full[9:21].astype(dtype), lane(z, other).astype(dtype)))
    with mx.stream(mx.cpu):
        w32 = mx.dequantize(w[0], w[1].astype(mx.float32), w[2].astype(mx.float32), group_size = group_size, bits = bits)
        z32 = z.astype(mx.float32)
        exact = z32 @ w32.T
        bound = mx.finfo(dtype).eps * mx.abs(exact) + K * 2.0 ** -23 * (mx.abs(z32) @ mx.abs(w32).T)
        mx.eval(exact, bound)
    assert mx.all(mx.abs(a.astype(mx.float32) - exact) <= bound).item()

    simd = matmul._lane_simd_launch(12, (N,), K, group_size, bits, dtype, mx.float32, K // group_size, None)
    expected = simd(inputs = [z, *w])[0].view(mx.uint32)
    with monkeypatch.context() as env:
        env.setenv("UNSLOTH_MLX_NAX", "0")
        assert mx.array_equal(lane(z).view(mx.uint32), expected).item()
    monkeypatch.setattr(matmul, "_lane_codes_probe_passed", lambda: False)
    assert mx.array_equal(lane(z).view(mx.uint32), expected).item()


@pytest.mark.parametrize("bits", (2, 3, 5, 6))
@nax_only
def test_fast_verify_stages_deep_code_lanes(monkeypatch, bits):
    from unsloth_zoo.mlx import inference, matmul
    n, k, dtype = 2048, 4096, mx.bfloat16
    geometry = lambda m, columns = n, inner = k: matmul.lane_qmm_geometry(
        m, columns, inner, 64, bits = bits, dtype = dtype, packed = False)[1]
    assert geometry(16) == "simd"
    weights = tuple(_quantized(n, k, 64, dtype, bits, seed = seed) for seed in (bits, bits + 1))
    x = mx.random.normal((16, k), key = mx.random.key(126)).astype(dtype)
    params = dict(zip(("weight", "scales", "biases"), weights[0]))
    module = type("Arrays", (dict,), {})(params)   # read as a module's parameter dict
    vars(module).update(training = False, bits = bits, mode = "affine", group_size = 64, scales = params["scales"])
    monkeypatch.setattr(inference, "_lane_coverage", lambda *_: (None, None, [], [module]))
    monkeypatch.setattr(inference, "_nax_qmm_shape", lambda *_: (columns, inner))
    for opt_in, columns, inner, cutoff, vote in (("0", 4 * n, k, 4, 8), ("1", n, k - 64, 4, 8),
                                                ("1", n, k, 16, 8), ("1", n, k, 4, 16)):
        monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", opt_in)
        monkeypatch.setattr(inference, "_LANE_LOW_ROWS", cutoff)
        assert inference.lane_tile_rows(module) == vote
    check = lambda: inference._nax_small_m_qmm(module, x, (), inference._LANE_QMM_ROUTE, (1, 32))
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    monkeypatch.setattr(inference, "_nax_qmm_matches_native", lambda *_: not matmul.fast_lane_verify.get())
    assert check() is not None
    monkeypatch.setattr(matmul, "fast_lane_verify", ContextVar("test_fast_lane_verify", default = True))
    assert all(geometry(*shape) == "simd" for shape in ((8, 3 * n // 2), (9, n - 16), (16, n, k - 64)))
    assert geometry(9, 32) == geometry(16) == "codes_guarded"
    for result, weight in zip(matmul.lane_qmms(x, weights, 64, bits), weights, strict = True):
        assert mx.array_equal(result, matmul.lane_qmm(x, *weight, 64, bits)).item()
        assert mx.allclose(result, mx.quantized_matmul(x, *weight, group_size = 64, bits = bits), atol = 0.125, rtol = 0.01).item()
    assert check() is None and inference._lane_ready_key(module, x) == (inference._lane_ready_shape(x.shape), "codes_guarded")
    cancel = mx.zeros_like(x)
    cancel[4, [0, 64 + 32 // bits, 3 * 64]], cancel[5, 0] = mx.array([1, 2.0 ** -26, -1], dtype), 1
    codes, coeff = mx.full_like(params["weight"], 0xFFFFFFFF), mx.full_like(module.scales, 0.25)
    coeff[7, :4] = 0.5
    checked = matmul.lane_qmm(cancel, codes, coeff, mx.full_like(params["biases"], 0.5), 64, bits)
    assert checked[5, 7].item() == 2.0 ** (bits - 1)
    assert checked[4, 7].item() == 2.0 ** (bits - 27)
    module.update({name: array[:-16] for name, array in params.items()})
    assert inference._lane_ready_key(module, x) == inference._lane_ready_shape(x.shape)
    monkeypatch.setenv("UNSLOTH_MLX_NAX", "0")
    assert geometry(16) == "simd" and inference.lane_tile_rows(module) == 8


@apple_gpu_only
def test_fast_lane_reader_is_scoped_to_speculative_verify():
    from unsloth_zoo.mlx import matmul, speculative

    def verify_block(inputs):
        assert matmul.fast_lane_verify.get() is expected
        raise RuntimeError("verify stopped")

    engine = types.SimpleNamespace(lm = types.SimpleNamespace(training = False), _verify_block = verify_block)
    engine._verifying = speculative.SpeculativeEngine._verifying.__get__(engine)
    for scopes, shape, expected in ((0, (1, 16), False), (1, (1, 8), False), (1, (3, 3), True), (1, (1, 16), True)):
        engine.lm._unsloth_lane_verify_scopes = scopes
        with pytest.raises(RuntimeError, match = "verify stopped"):
            speculative.SpeculativeEngine._verify(engine, mx.zeros(shape, mx.int32))
        assert not matmul.fast_lane_verify.get()


@apple_gpu_only
@pytest.mark.parametrize("held", [True, False])
def test_tree_probe_rejects_corrupted_logits(held):
    from unsloth_zoo.mlx import inference
    pending, width = 42, 16
    split = width // 2 + 1

    def verify(tokens):
        tree = getattr(inference._VERIFY_STATE, "tree", None)
        call = ("fork" if tree.back[split].item() == 0 else "chain") if tree is not None else (
            "straight" if tokens[0, 1].item() == pending + 1 else "branch")
        offset = mx.where(tokens == pending + split - 1, 0, tokens - pending)
        values = mx.where(offset == split + 1, 100, 1 + offset / 128)[..., None]
        logits = mx.where(mx.arange(32) == tokens[..., None] % 32, 200, values)   # each token its own winner
        if call == damaged:
            if kind == "dtype":
                logits = logits.view(mx.int32)
            elif kind == "order":
                logits = mx.roll(logits, 1, axis = 1)
            else:
                logits[0, row] = logits[0, row, ::-1] if kind == "swap" else logits[0, row] * 1.01
        return logits, None, types.SimpleNamespace(abort = lambda: None)

    lm = nn.Module()
    if held:
        lm.__dict__.update(_unsloth_invariant_attention = 1, _unsloth_invariant_bindings = [])
    engine = types.SimpleNamespace(lm = lm, _rows = [types.SimpleNamespace(pending = pending)], _stream = mx.default_stream(mx.gpu), _verify = verify)
    for damaged, row in (("", 0), ("straight", 1), ("chain", 1), ("fork", 0), ("fork", split - 1),
                         ("fork", split), ("branch", 1), ("fork", width - 1), ("branch", width - split)):
        for kind in ("swap", "dtype", "drift", "order"):
            rounds = kind == "drift" and not held   # off the invariant hold, a row may round keeping its argmax
            assert inference.tree_verify_matches(engine, width) == (not damaged or rounds), (damaged, row, kind)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits", [4, 8])
@nax_only
def test_tensor_lane_readers_keep_each_rows_bits_within_fp32_reordering(monkeypatch, bits, dtype):
    from unsloth_zoo.mlx import matmul

    built, metal_kernel = [], mx.fast.metal_kernel

    def nan_filled(**kwargs):   # every launch starts from NaN, so an output a reader leaves unwritten cannot pass
        built.append(kwargs["name"])
        kernel = metal_kernel(**kwargs)
        return lambda **call: kernel(**call, init_value = float("nan"))

    monkeypatch.setattr(mx.fast, "metal_kernel", nan_filled)
    matmul._lane_simd_kernel.cache_clear()
    matmul._lane_sums_launch.cache_clear()
    wide = "bias" if dtype == mx.bfloat16 else "slices" if bits == 8 else "staged"
    narrow, runs = "slices" if bits == 4 else "staged", "scales" if bits == 4 else "staged"
    if bits == 8 and dtype == mx.bfloat16:
        narrow = runs = "bias"
    for (N, K), reader in (((matmul._LANE_TENSOR_WIDE, 1280), wide), ((matmul._LANE_TENSOR_WIDE, 256), wide),
                           ((96, 1280), narrow), ((96, 1216), "slices"),
                           ((96, 1536), runs), ((32, 16384), runs)):
        built.clear()
        w, scales, biases = _quantized(N, K, 64, dtype, bits, seed = N + K)
        x = (mx.random.normal((32, K), key = mx.random.key(K)) * (1 + mx.arange(32)[:, None] % 5)).astype(dtype)
        assert matmul._lane_tensor_x(x, bits).shape == (x.T.shape if bits == 8 else x.shape)
        full = matmul.lane_qmm(x, w, scales, biases, 64, bits)
        widened = matmul.lane_qmm(x, w, scales, biases, 64, bits, output_dtype = mx.float32)
        assert _same_bits([widened.astype(dtype)], [full]) and mx.any(widened != full.astype(mx.float32)).item()
        for start, M in ((5, 1), (2, 3), (7, 8), (11, 9), (16, 16), (1, 17), (0, 32)):
            part = matmul.lane_qmm(x[start:start + M], w, scales, biases, 64, bits)
            wide_part = matmul.lane_qmm(x[start:start + M], w, scales, biases, 64, bits, output_dtype = mx.float32)
            assert _same_bits([part, wide_part], [full[start:start + M], widened[start:start + M]]), (N, K, start, M)
        assert {name.split("_")[4] for name in built if "tensor" in name} == {reader}, (N, K, built)
        if reader == "scales":
            for groups in (None, K // 128):
                got, want = (matmul.lane_qmm(x, w, scales, biases, 64, bits, groups = groups, reader = r) for r in ("scales", "slices"))
                assert _same_bits([got], [want]), groups
        with mx.stream(mx.cpu):
            weight = mx.dequantize(w, scales.astype(mx.float32), biases.astype(mx.float32), group_size = 64, bits = bits)
            exact = x.astype(mx.float32) @ weight.T
            bound = mx.finfo(dtype).eps * mx.abs(exact) + K * 2.0 ** -23 * (mx.abs(x.astype(mx.float32)) @ mx.abs(weight).T)
            mx.eval(exact, bound)
        assert mx.all(mx.abs(full.astype(mx.float32) - exact) <= bound).item(), (N, K)
        if N == matmul._LANE_TENSOR_WIDE:
            for rows in (1, 2):
                few = matmul.lane_qmm(x[:rows], w, scales, biases, 64, bits, reader = "interleaved")
                assert mx.all(mx.abs(few.astype(mx.float32) - exact[:rows]) <= bound[:rows]).item(), rows
    matmul._lane_simd_kernel.cache_clear()
    matmul._lane_sums_launch.cache_clear()


@apple_gpu_only
def test_inference_scopes_hold_fast_verify_around_every_scope_they_enter(monkeypatch):
    from unsloth_zoo.mlx import inference
    monkeypatch.setattr(inference, "_verifies_row_exact", lambda modules: True)
    head = nn.QuantizedLinear(512, 136, bias = False, group_size = 64, bits = 4)
    head._unsloth_lane_qmm = True
    head.__class__ = inference._lane_module_class(type(head))
    model = nn.Module()
    model.proj, model.lm_head = nn.QuantizedLinear(512, 512, bias = False, group_size = 64, bits = 4), head
    model.eval()
    for flag in ("0", "1", "1"):
        monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", flag)
        with pytest.raises(RuntimeError, match = "exit"), inference.inference_scopes(model, ("speculative",)):
            with inference.inference_scopes(model, ("speculative",)):
                held = inference._fast_verify_held(model)
                assert held == (flag == "1") and "_unsloth_singleton_scopes" in vars(model.proj)   # lanes do not cover it
                assert isinstance(model.lm_head, inference._TargetHeadFP32) == held
            assert inference._fast_verify_held(model) == held
            raise RuntimeError("exit")
        assert not inference._fast_verify_held(model)
        assert type(model.proj) is nn.QuantizedLinear and model.lm_head is head


@apple_gpu_only
def test_greedy_fast_verify_blocks_score_the_8_bit_target_head_at_each_rows_shortlist(monkeypatch):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward as native
    from unsloth_zoo.mlx import inference, matmul

    def lane_head(bits):
        head = nn.QuantizedLinear(512, 1536, bias = False, group_size = 64, bits = bits)
        head.eval().set_dtype(mx.bfloat16)
        head._unsloth_lane_qmm, head._unsloth_lane_verify_scopes = True, 1
        head.__class__ = inference._lane_module_class(nn.QuantizedLinear)
        return head

    head = lane_head(8)
    fp32 = inference._TargetHeadFP32(head, ())
    verifier = inference._lane_verify_class(inference._exact_verify_class(native, "qwen3_5", "head_scan"))()
    verifier._unsloth_lane_bindings = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
    x = mx.random.normal((1, 6, 512), key = mx.random.key(3)).astype(mx.bfloat16)
    scan = mx.quantize(mx.dequantize(head.weight, head.scales, head.biases, 64, 8)[:, :256], 64, 4)

    def expected(rows, *, native_scores = False):
        ids = matmul.radix_shortlist(matmul.lane_qmm(rows[:, :256], *scan, 64, 4))
        if native_scores:
            full = mx.concatenate([nn.QuantizedLinear.__call__(head, row[None]) for row in rows])
            values = mx.take_along_axis(full, ids, axis = -1)
        else:
            values = matmul._lane_indexed(rows.astype(mx.float32), head.weight, head.scales, head.biases, ids, 64, 8)
        return mx.put_along_axis(mx.full((rows.shape[0], 1536), -mx.inf, values.dtype), ids.astype(mx.int32), values, axis = -1)

    state = types.SimpleNamespace(lane = True, serving = True)
    monkeypatch.setattr(inference, "_VERIFY_STATE", state)
    monkeypatch.setattr(inference, "_LANE_LOW_ROWS", 4)

    def verify(inputs, cache, sampler):
        return None, {}, types.SimpleNamespace(), [verifier._linear(fp32, x[:, rows]) for rows in (slice(0, 3), slice(2, 6), slice(0, 6))]

    assert verifier._linear(fp32, x[:, :3]).dtype == mx.bfloat16 and "_unsloth_verify_head_scan" not in vars(head)
    blocks = inference._verify_with_lazy_replay(types.SimpleNamespace(speculative_verify_logits = verify), mx.zeros((1, 3)), [], None, [True])[3]
    assert state.greedy_rows == ()
    assert [y.dtype for y in blocks] == [mx.bfloat16, mx.bfloat16, mx.float32]
    assert _same_bits([y[0] for y in blocks], [expected(x[0, :3], native_scores = True), expected(x[0, 2:], native_scores = True), expected(x[0])])
    assert all(mx.isfinite(y).sum(axis = -1).tolist() == [[512] * y.shape[1]] for y in blocks)
    held = vars(head)["_unsloth_verify_head_scan"]
    assert _same_bits(list(held[1]), list(scan))
    state.greedy_rows = (True,)
    verifier._linear(fp32, x)
    assert vars(head)["_unsloth_verify_head_scan"] is held
    pair = mx.concatenate([x[:, 3:], x[:, :3]])
    state.greedy_rows = (True, True)
    small = pair[:, :2]
    assert _same_bits([fp32.verify_rows(small).reshape(4, -1)], [expected(small.reshape(4, -1), native_scores = True)])
    assert _same_bits([fp32.verify_rows(pair).reshape(6, -1)], [expected(pair.reshape(6, -1))])
    # A row that samples, has processors or keeps logprobs, or flags not covering the block's rows: the full head.
    for greedy, rows in (((False,), x), ((True, False), pair), ((False, True), pair), ((True,), pair)):
        state.greedy_rows = greedy
        assert fp32.verify_rows(rows) is None
    state.greedy_rows = (True,)
    assert fp32.verify_rows(mx.zeros((1, matmul.LANE_QMM_MAX_ROWS + 1, 512), mx.bfloat16)) is None
    head.biases = head.biases + 1
    assert "_unsloth_verify_head_scan" not in vars(head)
    fp32.verify_rows(x)
    rebuilt = mx.quantize(mx.dequantize(head.weight, head.scales, head.biases, 64, 8)[:, :256], 64, 4)
    assert _same_bits(list(vars(head)["_unsloth_verify_head_scan"][1]), list(rebuilt))
    head.scales[1:] = head.scales[1:] * 0.5
    scan = mx.quantize(mx.dequantize(head.weight, head.scales, head.biases, 64, 8)[:, :256], 64, 4)
    assert _same_bits([fp32.verify_rows(x)[0]], [expected(x[0])])
    original = head.scales, head.biases
    aliases = tuple(a.view(mx.float16) for a in original)
    for head.scales, head.biases in (aliases, original):
        assert inference._verify_head_scan(head, 1536, 512)[1].dtype == head.scales.dtype
    with inference.native_lane_projections():
        assert fp32.verify_rows(x) is None
    state.lane = False
    assert fp32.verify_rows(x) is None
    state.lane = True
    assert inference._TargetHeadFP32(lane_head(4), ()).verify_rows(x) is None
    monkeypatch.setenv("UNSLOTH_MLX_VERIFY_HEAD_SHORTLIST", "0")
    assert fp32.verify_rows(x) is None


@apple_gpu_only
def test_an_inference_only_model_holds_stock_modules_between_fast_verify_generations(monkeypatch):
    from mlx.utils import tree_flatten
    from unsloth_zoo.mlx import inference
    head = nn.QuantizedLinear(512, 136, bias = False, group_size = 64, bits = 4)
    head._unsloth_lane_qmm = True
    head.__class__ = inference._lane_module_class(type(head))
    model = nn.Module()
    model.proj, model.lm_head = nn.QuantizedLinear(512, 512, bias = False, group_size = 64, bits = 4), head
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    keys = lambda: [key for key, _ in tree_flatten(model.parameters())]
    stock = keys()
    inference.serve_inference_only(model)
    try:
        for _ in range(2):
            with inference.inference_scopes(model, ("speculative",)):
                assert isinstance(model.lm_head, inference._TargetHeadFP32)
            assert model.lm_head is head and keys() == stock
        assert vars(model)[inference._RESIDENT_SCOPES].stack is not None
    finally:
        inference.release_inference_only(model)

def test_lane_qmm_covers_affine_2_to_8_bit_weights_on_apple_gpus(monkeypatch):
    from unsloth_zoo.mlx import matmul, nax

    for args in ((136, 2048, 64, 4, "affine"), (8, 64, 32, 3, "affine"), (8192, 5120, 128, 6, "affine")):
        assert matmul.lane_qmm_supported(*args)
    for args in ((132, 2048, 64, 4, "affine"), (136, 2000, 64, 4, "affine"), (136, 2048, 16, 4, "affine"),
                 (0, 2048, 64, 4, "affine"), (136, 0, 64, 4, "affine"),
                 (136, 2048, 64, 7, "affine"), (136, 2048, 32, 4, "mxfp4")):
        assert not matmul.lane_qmm_supported(*args)
    monkeypatch.setattr(nax.mx.metal, "is_available", lambda: True)
    for architecture, expected in (("applegpu_g13s", True), ("applegpu_g17s", True), ("air64_v27", False)):
        monkeypatch.setattr(nax, "_gpu_architecture", lambda: architecture)
        assert matmul.lane_qmm_available() is expected, architecture


@apple_gpu_only
@apple_gpu_only
def test_verify_lane_keeps_a_column_of_zero_codes_under_a_tiny_scale(monkeypatch):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference

    # 40 outputs keep the simdgroup-matrix kernel, whose folded code offset leaves such a column a tiny nonzero error.
    proj = nn.QuantizedLinear(2048, 40, bias = False, group_size = 64, bits = 8).eval()
    proj.weight = mx.zeros_like(proj.weight)
    proj.scales = mx.full(proj.scales.shape, -1e-7, mx.bfloat16)
    proj.biases = mx.zeros(proj.biases.shape, mx.bfloat16)
    proj.set_dtype(mx.bfloat16)
    proj._unsloth_lane_qmm = True
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    monkeypatch.setattr(inference._VERIFY_STATE, "lane", True, raising = False)
    bindings = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
    offsets = []
    for rows in (1, 8):
        block = (mx.random.normal((1, rows, 2048), key = mx.random.key(rows)) * 8).astype(mx.bfloat16)
        routed = inference._verify_lane(proj, block, bindings)
        assert routed is not None, rows
        offsets.append(mx.any(routed != 0).item())
    assert any(offsets)


@apple_gpu_only
def test_sibling_lane_projections_share_one_launch_per_reader_with_each_ones_bits(
    monkeypatch, lane_metal_launches):
    import mlx.nn as nn
    from unsloth_zoo.mlx import inference, matmul

    tensor = matmul._lane_tensor_units(64, 4)
    ps = [nn.QuantizedLinear(512, n, bias = n == 32, group_size = 64, bits = 4) for n in (64, 48, 96, 16, 32)]
    for p in ps:
        p.set_dtype(mx.bfloat16)
        p.eval()._unsloth_lane_qmm = True
    bindings = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    monkeypatch.setattr(inference._VERIFY_STATE, "lane", True, raising = False)
    x = (mx.random.normal((1, 8, 512), key = mx.random.key(3)) * (1 + mx.arange(8)[:, None] % 3)).astype(mx.bfloat16)
    assert inference._lane_projections(ps, x, bindings) == {}
    alone = [inference._verify_lane(p, x, bindings) for p in ps]
    launches, qmms = [], matmul.lane_qmms
    monkeypatch.setattr(matmul, "lane_qmms", lambda x, ws, *args: launches.append([w.shape[0] for w, _, _ in ws]) or qmms(x, ws, *args))
    shared = inference._verify_lanes(ps, x, bindings)
    assert launches == ([[64, 96], [48, 16]] if tensor else [[64, 48, 96, 16]]) and sorted(shared) == [0, 1, 2, 3]
    assert _same_bits([shared[i] for i in sorted(shared)], [alone[i] for i in sorted(shared)])
    rows = qmms(x[0, 2:5], [(p.weight, p.scales, p.biases) for p in ps[1:4:2]], 64, 4)
    assert _same_bits(rows, [alone[i][0, 2:5] for i in (1, 3)])
    other = nn.QuantizedLinear(512, 24, bias = False, group_size = 64, bits = 4)
    assert qmms(x[0, 2:5], [(ps[1].weight, ps[1].scales, ps[1].biases), (other.weight, other.scales, other.biases)], 64, 4) is None
    if tensor:
        rows = qmms(x[0, 2:5], [(p.weight, p.scales, p.biases) for p in ps[0:3:2]], 64, 4)
        assert _same_bits(rows, [alone[i][0, 2:5] for i in (0, 2)])
        assert qmms(x[0], [(p.weight, p.scales, p.biases) for p in ps[:2]], 64, 4) is None
    launches.clear()
    with inference.native_lane_projections():
        assert inference._verify_lanes(ps, x, bindings) == {}
    assert inference._verify_lanes(ps, x[:, :3], bindings) == {} and not launches
    monkeypatch.setattr(inference._VERIFY_STATE, "lane", False)
    assert inference._verify_lanes(ps, x, bindings) == {} and not launches
    monkeypatch.setattr(matmul.nax, "nax_available", lambda: False)
    monkeypatch.setattr(matmul, "_LANE_WIDE_COLUMNS", 192)
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    ps = [nn.QuantizedLinear(512, n, bias = False, group_size = 32, bits = 5).eval() for n in (192, 48, 48)]
    for p in ps:
        p.set_dtype(mx.bfloat16)
        p._unsloth_lane_qmm = True
    alone = [inference._lane_rows(p, x[:, :6], bindings) for p in ps]
    lane_metal_launches.clear()
    shared = inference._lane_projections(ps, x[:, :6], bindings)
    assert list(shared) == [1, 2]
    assert [(grid[1], matmul._LANE_G32_PAIR in source) for _, grid, source in lane_metal_launches] == [(6, True)]
    assert _same_bits(list(shared.values()), alone[1:])


@apple_gpu_only
def test_non_nax_deep_simd_preserves_rows_when_column_tiles_change():
    from unsloth_zoo.mlx import matmul, nax

    if nax.nax_available():
        pytest.skip("non-NAX SIMD geometry")
    n, k = 48, 17408
    weights = [_quantized(n, k, 64, mx.bfloat16, 8, seed=seed) for seed in (1, 2)]
    x = mx.random.normal((9, k), key=mx.random.key(3)).astype(mx.bfloat16)
    groups = mx.array([0, 17, 18])
    w, scales, biases = weights[0]
    w[0], scales[0], biases[0] = 0, 0, 0
    biases[0, groups] = mx.array([2**24, -(2**24), -1], mx.bfloat16)
    x[1] = 0
    x[1, 64 * groups] = 1
    layouts = [matmul.lane_qmms_reader(n, k, 64, 8, x.dtype, rows=m) for m in (8, 9)]
    assert [(r.columns, r.simdgroups) for r in layouts] == [(1, 16), (2, 16)]
    inline = [matmul.lane_qmm(x, *arrays, 64, 8)[1:] for arrays in weights]
    assert _same_bits(matmul.lane_qmms(x[1:], weights, 64, 8), inline)
    layouts = [matmul.lane_qmms_reader(n, depth, 64, 6, x.dtype, rows=8) for depth in (k, 4096)]
    assert [(r.columns, r.simdgroups) for r in layouts] == [(2, 16), (1, 8)]
    assert [matmul._lane_column_tiles(n, depth, 64, 6, rows=8) for depth in (4608, 5120)] == [1, 2]
    assert [matmul._lane_column_tiles(n, depth, gs, 6, rows=8) for gs in (32, 128) for depth in (4608, 5120)] == [1, 2, 1, 2]
    assert matmul._lane_simdgroups(512, 8192, 32) == 16
    assert [matmul._lane_column_tiles(512, depth, 32, 6, rows=8) for depth in (8192, 10240)] == [1, 2]
    six = _quantized(n, k, 64, mx.bfloat16, 6, seed=4)
    one = matmul._lane_simd_launch(8, (n,), k, 64, 6, mx.bfloat16, mx.bfloat16, k // 64, None, columns=1)
    assert _same_bits([matmul.lane_qmm(x[1:], *six, 64, 6)], one(inputs=[x[1:], *six]))


@apple_gpu_only
def test_non_nax_paired_half_2g32_preserves_rows_and_wide_columns(monkeypatch):
    from unsloth_zoo.mlx import matmul

    monkeypatch.setattr(matmul.nax, "nax_available", lambda: False)
    n, k = 8192, 512
    assert matmul.lane_qmms_reader(n, k, 32, 2, mx.bfloat16, rows=8).columns == 4
    ws = [_quantized(n, k, 32, mx.bfloat16, 2, seed=seed) for seed in (11, 12)]
    x = mx.random.normal((17, k), key=mx.random.key(13)).astype(mx.bfloat16)
    full = matmul.lane_qmms(x, ws, 32, 2)
    for start, m in ((0, 1), (3, 5), (9, 8)):
        assert _same_bits(matmul.lane_qmms(x[start:start + m], ws, 32, 2), [y[start:start + m] for y in full])
        assert _same_bits([matmul.lane_qmm(x[start:start + m], *w, 32, 2) for w in ws], [y[start:start + m] for y in full])
    launch = lambda m: matmul._lane_simd_launch(m, (n,), k, 32, 2, mx.bfloat16, mx.bfloat16, k // 32, None)(inputs = [x[:m], *ws[0]])[0]
    paired = [launch(m) for m in (8, 17)]
    monkeypatch.setattr(matmul, "_lane_paired_half", lambda *a: False)
    assert _same_bits(paired, [launch(m) for m in (8, 17)])


@pytest.mark.parametrize("bits,group_size,dtype", [(4, 64, mx.bfloat16), (2, 32, mx.float16), (3, 32, mx.bfloat16),
                                                   (6, 128, mx.float16), (8, 64, mx.bfloat16), (5, 64, mx.bfloat16),
                                                   (2, 128, mx.bfloat16), (8, 64, mx.float16)])
@apple_gpu_only
def test_non_nax_lanes_store_x_first_where_it_pays_with_the_same_bits(monkeypatch, bits, group_size, dtype, lane_metal_launches):
    from unsloth_zoo.mlx import matmul

    monkeypatch.setattr(matmul.nax, "nax_available", lambda: False)
    paired = (bits, group_size) in ((4, 64), (2, 128))
    k = 5120
    weights = [_quantized(n, k, group_size, dtype, bits, seed=n) for n in (4096, 256)]
    x = (mx.random.normal((32, k), key=mx.random.key(29)) * (1 + mx.arange(32)[:, None])).astype(dtype)
    with monkeypatch.context() as m:
        m.setattr(matmul, "_lane_table_pays", lambda *a: False)
        expected = [matmul.lane_qmm(x, *w, group_size, bits) for w in weights]
        mx.eval(expected)
    stored, passes = set(), {}
    for rows in (4, 5, 8, 9, 13, 16, 17, 23, 24, 25, 32):
        want = [y[-rows:] for y in expected]
        lane_metal_launches.clear()
        assert _same_bits(matmul.lane_qmms(x[-rows:], weights, group_size, bits), want), rows
        (name, grid, _), = lane_metal_launches
        passes[rows] = grid[2]
        stored |= {rows} if "_table_" in name else set()
        assert _same_bits([matmul.lane_qmm(x[-rows:], *w, group_size, bits) for w in weights], want), rows
        assert ["_table_" in name for name, _, _ in lane_metal_launches[1:]] == [rows in stored, False]
    assert stored == {13, 16, 17, 23, 24, 25, 32} | ({9} if bits != 8 else set()) | ({5, 8} if paired else set())
    assert [passes[rows] for rows in (17, 23, 24, 32)] == [1 if bits == 8 else 2] * 3 + [2]
    assert not matmul._lane_stored_layout(8, (8192,), 1024, group_size, bits, False).stored
    wide = _quantized(8192, k, group_size, dtype, bits, seed=3)
    with monkeypatch.context() as m:
        m.setattr(matmul, "_lane_table_pays", lambda *a: False)
        want = matmul.lane_qmm(x[:16], *wide, group_size, bits)
        mx.eval(want)
    lane_metal_launches.clear()
    assert _same_bits([matmul.lane_qmm(x[:16], *wide, group_size, bits)], [want])
    assert lane_metal_launches[0][1][1] == 8192 // 16
    kernel, taken, view = matmul._lane_simd_kernel, [], mx.concatenate([x[:16], x[:16]], axis=1)[:, :k]
    with monkeypatch.context() as m:
        m.setattr(matmul, "_lane_simd_kernel", lambda *a: lambda inputs: taken.extend(inputs) or kernel(*a)(inputs=inputs))
        assert _same_bits([matmul.lane_qmm(view, *wide, group_size, bits)], [want])
    assert taken and not any(a is view for a in taken)
    odd = _quantized(1024, 65 * group_size, group_size, dtype, bits, seed=5)   # a table threadgroup makes four groups
    y = mx.random.normal((17, 65 * group_size), key=mx.random.key(31)).astype(dtype)
    got = matmul.lane_qmm(y, *odd, group_size, bits)
    assert "_table_" in lane_metal_launches[-1][0]
    with monkeypatch.context() as m:
        m.setattr(matmul, "_lane_table_pays", lambda *a: False)
        assert _same_bits([got], [matmul.lane_qmm(y, *odd, group_size, bits)])
    if dtype == mx.bfloat16:
        lane_metal_launches.clear()
        assert _same_bits(matmul._lane_simd_dense(x[-6:], weights, bits=bits), [y[-6:] for y in expected])
        assert ["_table_" in name for name, _, _ in lane_metal_launches] == [paired]


@apple_gpu_only
def test_non_nax_dense_simd_keeps_eight_column_tails_without_a_table(monkeypatch):
    from unsloth_zoo.mlx import matmul

    monkeypatch.setattr(matmul.nax, "nax_available", lambda: False)
    weights = [_quantized(n, 512, 64, mx.bfloat16, 4, seed=n) for n in (24, 16)]
    x = mx.random.normal((5, 512), key=mx.random.key(23)).astype(mx.bfloat16)
    expected = [matmul.lane_qmm(x, *arrays, 64, 4) for arrays in weights]
    assert _same_bits(matmul._lane_simd_dense(x, weights), expected)


@apple_gpu_only
def test_non_nax_dense_simd_table_takes_two_tiles_only_on_deep_weights(monkeypatch):
    from unsloth_zoo.mlx import inference, matmul

    monkeypatch.setattr(inference.nax, "nax_available", lambda: False)
    launch, columns = matmul._lane_simd_dense_launch, []
    monkeypatch.setattr(matmul, "_lane_simd_dense_launch", lambda *a, **k: columns.append(k["columns"]) or launch(*a, **k))
    for bits, width in ((5, 5120), (5, 2048), (8, 5120)):
        gate, up, skip, arrays, expected = _dense_swiglu_case(8, width, 48, 64, bits)
        assert _same_bits([inference._dense_simd_down(gate, up, skip, arrays, bits=bits)], [expected])
    assert columns == [2, 1, 1]


@apple_gpu_only
def test_lane_qmms_keeps_each_weights_bits_on_every_reader():
    from unsloth_zoo.mlx import matmul

    tensor, readers = matmul._lane_tensor_units(32, 4), set()
    for bits, dtype, K, Ns in ((8, mx.bfloat16, 512, (96, 32)), (8, mx.float16, 512, (96, 32)), (4, mx.float16, 576, (64, 32)),
                               (4, mx.bfloat16, 256, (16384, 16384))):
        ws = [mx.quantize(mx.random.normal((N, K), key = mx.random.key(N + i)).astype(dtype) * 0.05, group_size = 64, bits = bits)
              for i, N in enumerate(Ns)]
        reader = matmul.lane_qmms_reader(Ns[0], K, 64, bits, dtype)
        readers.add(reader.columns if isinstance(reader, tuple) else reader)
        for rows in (1, 5, 20):
            x = mx.random.normal((rows, K), key = mx.random.key(rows)).astype(dtype)
            assert _same_bits(matmul.lane_qmms(x, ws, 64, bits), [matmul.lane_qmm(x, *w, 64, bits) for w in ws]), (bits, K, rows)
    assert readers == ({"staged", "slices", "bias"} if tensor else {1, 2, 4})


@apple_gpu_only
@pytest.mark.parametrize("rows, width, group_size", [(4, 2048, 64), (5, 4160, 64), (8, 5120, 64), (8, 8192, 64),
                                                     (5, 4160, 32), (8, 5120, 32), (8, 8192, 32), (5, 2048, 128), (8, 5120, 128)])
def test_dense_simd_normalization_publishes_lane_operands_for_its_output(monkeypatch, rows, width, group_size):
    from unsloth_zoo.mlx import inference, matmul

    monkeypatch.setattr(inference.nax, "nax_available", lambda: False)
    norm = nn.RMSNorm(width)
    norm.weight = mx.random.normal((width,), key = mx.random.key(11)).astype(mx.bfloat16)
    x, residual = [mx.random.normal((1, rows, width), key = mx.random.key(k)).astype(mx.bfloat16) for k in (12, 13)]
    ps = [nn.QuantizedLinear(width, n, False, group_size, 4).eval() for n in (8192, 48)]
    bindings = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
    for p in ps:
        p.set_dtype(mx.bfloat16)
        p._unsloth_lane_qmm = True
    merged = x + residual
    expected = norm(merged)
    reference = [inference._lane_rows(p, expected, bindings) for p in ps]
    calls = []
    simd = matmul._lane_simd_dense
    monkeypatch.setattr(matmul, "_lane_simd_dense", lambda *a, **kw: calls.append(kw) or simd(*a, **kw))
    other = 128 if group_size == 64 else 64
    with inference._dense_simd_normalized(norm, x, residual, layout = (other, 4)) as (_, normalized):
        if width % other == 0:
            got = inference._lane_projections(ps, normalized, bindings)
            assert not calls and _same_bits([got[i] for i in got], [reference[i] for i in got])
    with inference._dense_simd_normalized(norm, x, residual, layout = (group_size, 4)) as (skip, normalized):
        assert _same_bits((skip, normalized), (merged, expected))
        got = inference._lane_projections(ps, normalized, bindings)
        # Only one K split shares a table launch: the split orders each output's sums.
        shared = len({matmul._lane_simdgroups(p.weight.shape[0], width, group_size) for p in ps}) == 1
        assert sorted(got) == ([0, 1] if shared else []) and _same_bits([got[i] for i in got], [reference[i] for i in got])
        assert not inference._lane_projections(ps, normalized + 0, bindings)
        assert len(calls) == shared and all(len(call["operands"]) == 2 for call in calls)
        p = ps[0]
        p.weight, p.scales, p.biases = p.weight[:2048, :512], p.scales[:2048, :4096 // group_size], p.biases[:2048, :4096 // group_size]
        p.__class__ = inference._lane_module_class(nn.QuantizedLinear)
        raw = mx.random.normal((1, max(rows, 5), min(width, 4096)), key = mx.random.key(14)).astype(x.dtype)
        previous = inference._lane_rows(p, raw, bindings)
        monkeypatch.setattr(inference._VERIFY_STATE, "lane", True, raising = False)
        assert _same_bits([inference._verify_lane(p, raw, bindings)], [previous]) and calls[shared:] == [dict(bits=4, operands=None)]
    assert getattr(inference._VERIFY_STATE, "dense_simd_norm", None) is None
    def native_only(activation, extra):
        with inference._dense_simd_normalized(norm, activation, extra) as (skip, normalized):
            assert mx.array_equal(skip, activation + extra).item()
            assert mx.array_equal(normalized, norm(activation + extra)).item()
            assert getattr(inference._VERIFY_STATE, "dense_simd_norm", None) is None

    native_only(x, residual.astype(mx.float32))
    native_only(x.astype(mx.float32), residual)
    norm.set_dtype(mx.float32)
    native_only(x, residual)


def _dense_swiglu_case(rows, width, n, group_size, bits):
    from mlx_vlm.models.activations import swiglu
    from unsloth_zoo.mlx import matmul
    rand = lambda shape, seed: mx.random.normal(shape, key = mx.random.key(seed)).astype(mx.bfloat16)
    gate, up, skip = rand((1, rows, width), 19), rand((1, rows, width), 27), rand((1, rows, n), 61)
    arrays = mx.quantize(rand((n, width), 43), group_size = group_size, bits = bits)
    return (gate, up, skip, arrays, skip + matmul.lane_qmm(
        swiglu(gate, up).reshape(rows, width), *arrays, group_size, bits).reshape(skip.shape))


@apple_gpu_only
@pytest.mark.parametrize("bits", [3, 4, 5, 6, 8])
@pytest.mark.parametrize("width, n, group_size", [(11072, 544, 64), (17408, 5120, 64), (11072, 544, 32), (17408, 5120, 128)])
def test_dense_simd_swiglu_down_rounds_before_adding_residual(monkeypatch, width, n, group_size, bits, lane_metal_launches):
    from unsloth_zoo.mlx import inference, matmul

    monkeypatch.setattr(inference.nax, "nax_available", lambda: False)
    gate, up, skip, arrays, expected = _dense_swiglu_case(7, width, n, group_size, bits)
    output = inference._dense_simd_down(gate, up, skip, arrays, bits = bits)
    assert _same_bits([output], [expected])
    if group_size == 32 and bits in (3, 5, 6):
        assert "_residual_pairs32_" in lane_metal_launches[-1][0] and matmul._LANE_G32_PAIR in lane_metal_launches[-1][2]
    with monkeypatch.context() as m:
        m.setattr(inference, "_dense_simd_swiglu_launch", lambda *a: pytest.fail("invalid operands reached SwiGLU"))
        for changed in range(3):
            operands = [gate, up, skip]
            operands[changed] = operands[changed].astype(mx.float32)
            assert inference._dense_simd_down(*operands, arrays, bits = bits) is None
        m.setattr(inference, "_qwen4_table", lambda *a: mx.zeros((1 << 16,), mx.float32))
        assert inference._dense_simd_down(gate, up, skip, arrays, bits = bits) is None
    w, scales, biases = arrays
    for layout in ((w.astype(mx.int32), scales, biases), (w, scales.astype(mx.float32), biases),
                   (w, scales, biases.astype(mx.float32))):
        assert inference._dense_simd_down(gate, up, skip, layout, bits = bits) is None
    inference.probe_dense_simd_tables()
    down = inference._dense_simd_down
    probed = inference._DENSE_SIMD_PROBE[1] // group_size
    monkeypatch.setattr(inference, "_dense_simd_down",
                        lambda *a, **kw: down(*a, **kw) + (kw["bits"] == bits and a[3][1].shape[-1] == probed))
    pytest.raises(AssertionError, inference.probe_dense_simd_tables)


@apple_gpu_only
@pytest.mark.parametrize("readers, post, down, launches", [   # launches: (on the table, dense without one)
    ([(4, 64, 1024), (5, 64, 512), (5, 64, 48)], (4, 64), 5, (1, 0)),   # a lone 4-bit reader of a layer whose down is not
    ([(3, 64, 512), (3, 64, 48), (3, 64, 48)], (3, 64), 3, (1, 0)),
    ([(2, 64, 512), (4, 64, 256)], (2, 128), 2, (1, 1)),   # paired at 2 and 4 bits hold different runs
    ([(4, 64, 512), (2, 64, 256)], (2, 128), 2, (1, 0)),
    ([(5, 32, 512), (6, 32, 256), (2, 32, 48)], (6, 32), 8, (2, 0))])
def test_dense_simd_norm_tables_follow_their_widest_readers(monkeypatch, readers, post, down, launches, lane_metal_launches):
    from unsloth_zoo.mlx import inference as inf, matmul
    monkeypatch.setattr(inf.nax, "nax_available", lambda: False)
    width, bindings = 2048, inf._resolved_bindings(inf._NAX_QMM_CONTRACT)
    def lane(bits, group_size, n, k = width):
        p = nn.QuantizedLinear(k, n, False, group_size, bits).eval()
        p.__class__, p._unsloth_lane_qmm = inf._lane_module_class(nn.QuantizedLinear), True
        return p
    layout = lambda p: (p.group_size, inf._dense_simd_half(p.group_size, p.bits))
    norm, layer, layer.linear_attn, layer.mlp, layer.is_linear = nn.RMSNorm(width), nn.Module(), nn.Module(), nn.Module(), True
    norm.weight = mx.random.normal((width,), key = mx.random.key(3)).astype(mx.bfloat16)
    x, residual = mx.random.normal((2, 1, 7, width), key = mx.random.key(5)).astype(mx.bfloat16)
    ps = [lane(*reader) for reader in readers]
    dict.update(layer.linear_attn, zip(inf._DENSE_NORM_READERS["linear_attn"], ps))
    post = layer.mlp.gate_proj = layer.mlp.up_proj = lane(*post, 512)
    layer.mlp.down_proj = lane(down, 128, width, 512)
    layer.eval().set_dtype(mx.bfloat16)
    *reference, residual_ref = [inf._lane_rows(p, norm(x + residual if p is post else x), bindings) for p in (*ps, post)]
    inf._lane_rows(layer.mlp.down_proj, x[..., :512], bindings)
    monkeypatch.setattr(inf, "_VERIFY_STATE", types.SimpleNamespace(serving = True, lane = True))
    tables = inf._dense_simd_fits(layer, x)
    monkeypatch.setattr(inf, "_dense_simd_tables_available", lambda gs: gs != 128)
    refused = inf._dense_simd_fits(layer, x)
    assert tables == (layout(ps[0]), layout(post), 128) and refused == (layout(ps[0]), None if post.group_size == 128 else layout(post), None)
    args = layer.mlp.down_proj, x[..., :512], residual[..., :512], x, bindings
    seen = len(lane_metal_launches)
    assert tables.swiglu_down(*args) is not None and refused.swiglu_down(*args) is None
    assert sum("_residual_" in name for name, _, _ in lane_metal_launches[seen:]) == 1
    calls, simd, lane_rows = [], matmul._lane_simd_dense, inf._lane_rows
    monkeypatch.setattr(matmul, "_lane_simd_dense", lambda *a, **kw: calls.append(kw["operands"] is not None) or simd(*a, **kw))
    monkeypatch.setattr(inf, "_lane_rows", lambda p, *a, **kw: pytest.fail("table result discarded")
                        if p is post or any(p is q for q in ps if layout(q) == tables[0]) else lane_rows(p, *a, **kw))
    with inf._dense_simd_normalized(norm, x, layout = tables[0]) as (_, y):
        got = inf._lane_projections(ps, y, bindings)
        assert _same_bits([got[i] if i in got else inf._verify_lane(p, y, bindings) for i, p in enumerate(ps)], reference)
    assert (calls.count(True), calls.count(False)) == launches
    with inf._dense_simd_normalized(norm, x, residual, layout = tables[1]) as (_, y):
        assert _same_bits([inf._verify_lane(post, y, bindings)], [residual_ref]) and calls[-1]
    monkeypatch.setattr(inf.nax, "nax_available", lambda: True)
    assert inf._dense_simd_fits(layer, x) is None   # NAX tables follow a 4-bit down projection only


@apple_gpu_only
@pytest.mark.parametrize("low_cutoff, group_size", [(0, 64), (4, 64), (4, 32), (4, 128)])
def test_dense_simd_verify_admission_uses_live_lane_layout(monkeypatch, low_cutoff, group_size):
    from unsloth_zoo.mlx import inference as inf

    layer, mlp = nn.Module(), nn.Module()
    layer.mlp = mlp
    native = inf._dense_qmm_class(nn.QuantizedLinear.__call__)
    p = dict.__new__(inf._lane_module_class(native))
    nn.Module.__init__(p)
    mlp.gate_proj = mlp.up_proj = mlp.down_proj = p
    p.group_size, p.bits, p.mode = group_size, 4, "affine"
    p.weight = mx.zeros((5120, 2176), mx.uint32)
    p.scales = p.biases = mx.zeros((5120, 17408 // group_size), mx.bfloat16)
    layer.eval()
    x = mx.zeros((1, 8, 5120), mx.bfloat16)
    ready = (x.dtype, p.weight.dtype, p.weight.shape, p.scales.dtype, p.scales.shape,
             p.biases.dtype, p.biases.shape, group_size, 4, "affine")
    p._unsloth_lane_qmm = p._unsloth_lane_verify_scopes = True
    vars(p)["_unsloth_lane_qmm_ready"] = {(1, 8, 17408): (8, ready), (1, 4, 17408): (4, ready)}
    for mark in ("serving", "lane"):
        monkeypatch.setattr(inf._VERIFY_STATE, mark, True, raising = False)
    monkeypatch.setattr(inf.nax, "nax_available", lambda: False)
    monkeypatch.setattr(inf, "_LANE_LOW_ROWS", low_cutoff)
    def rejected(patch):
        with monkeypatch.context() as m:
            patch(m)
            assert not inf._dense_simd_fits(layer, x)
    assert inf._dense_simd_fits(layer, x)
    for name in ("gate_proj", "switch_mlp"):
        rejected(lambda m: m.setitem(mlp, name, None if name == "gate_proj" else p))
    for module, name in ((layer, "mlp"), (mlp, "down_proj")):
        shadow = type("Shadowing", (nn.Module,), {name: property(lambda self: nn.Identity())})
        rejected(lambda m: m.setattr(module, "__class__", shadow))
    assert inf._dense_simd_fits(layer, x)
    for name in ("down_proj", "switch_mlp"):
        rejected(lambda m: m.setitem(vars(mlp), name, nn.Identity()))
    assert not inf._dense_simd_fits(layer, x[:, :4])
    assert not inf._dense_simd_fits(layer, mx.zeros((1, 9, x.shape[-1]), x.dtype))
    for module in (layer, mlp, p):
        rejected(lambda m: m.setattr(module, "_training", True))
    for mark in ("serving", "lane"):
        rejected(lambda m: m.delattr(inf._VERIFY_STATE, mark))
    rejected(lambda m: m.setattr(inf.nax, "nax_available", lambda: True))
    p.scales = p.scales.astype(mx.float32)
    assert not inf._dense_simd_fits(layer, x)
    mlp.down_proj = nn.Linear(8, x.shape[-1], bias=False).eval()
    assert not inf._dense_simd_fits(layer, x)


@nax_only
@pytest.mark.parametrize("split", [False, True])
def test_lane_norm_operands_match_stock_and_feed_verify_readers(monkeypatch, split):
    from unsloth_zoo.mlx import inference, matmul
    norm = nn.RMSNorm(2048, eps = 1e-6)
    norm.weight = mx.random.uniform(0.5, 1.5, (2048,), key = mx.random.key(13)).astype(mx.bfloat16)
    for rows in (5, 6, 7, 8):
        x = mx.random.normal((1, rows, 2048), key = mx.random.key(rows)).astype(mx.bfloat16) * norm.weight
        expected = norm(x)
        flat = expected.reshape(rows, 2048)
        sums = matmul._lane_sums_launch(rows, 2048, 64, x.dtype, split)(inputs = [flat])
        with inference._lane_normalized(norm, x, **({"split": True} if split else {})) as y:
            operands = inference._lane_norm_operands(y)
            assert len(operands) == (4 if split else 1)
            assert _same_bits([y, *operands], [expected, *sums, *([matmul._lane_tensor_x(flat, 8)] if split else [])])
            assert inference._lane_norm_operands(y + 0) is None
        assert inference._lane_norm_operands(y) is None
    ps = tuple(nn.QuantizedLinear(2048, n, bias = False, group_size = 64, bits = b).eval() for n, b in ((64, 4), (96, 8)))
    for projection in ps:
        projection.set_dtype(mx.bfloat16)
        projection._unsloth_lane_qmm = True
    bindings = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
    monkeypatch.setattr(inference._VERIFY_STATE, "lane", True, raising = False)
    rx = mx.random.normal((1, 7, 2048), key = mx.random.key(21)).astype(mx.bfloat16)
    ref = [inference._verify_lane(projection, norm(rx), bindings) for projection in ps]
    with inference._lane_normalized(norm, rx, split = split) as y, monkeypatch.context() as m:
        if not split:
            assert _same_bits([inference._verify_lane(ps[1], y, bindings)], ref[-1:])
            ps, ref = ps[:-1], ref[:-1]
        m.setattr(matmul, "_lane_sums_launch", lambda *a: pytest.fail("recomputed activation sums"))
        m.setattr(matmul, "_lane_tensor_x", lambda *a: pytest.fail("recomputed the activation transpose"))
        assert _same_bits([inference._verify_lane(projection, y, bindings) for projection in ps], ref)
        mixed = tuple(projection for projection in ps for _ in range(2))
        got = inference._verify_lanes(mixed, y, bindings)
        assert _same_bits([got[i] for i in range(len(mixed))], [value for value in ref for _ in range(2)])
    norm.set_dtype(mx.float32)
    for activation in (x, x + mx.ones(x.shape, mx.float32)):
        with inference._lane_normalized(norm, activation, split = split) as y:
            assert y.dtype == mx.float32 and _same_bits([y], [norm(activation)])
            assert inference._lane_norm_operands(y) is None


@nax_only
@pytest.mark.parametrize("width", [640, 2048, 4096, 5120, 8192])
@pytest.mark.parametrize("gs", [32, 64, 128])
def test_lane_residual_norm_matches_rounded_sum(width, gs):
    from unittest.mock import patch
    from unsloth_zoo.mlx import inference, matmul
    norm = nn.RMSNorm(width)
    norm.weight = mx.random.uniform(0.5, 1.5, (width,), key = mx.random.key(7)).astype(mx.bfloat16)
    x, res = mx.random.normal((2, 1, 7, width), key = mx.random.key(width)).astype(mx.bfloat16)
    for skip in (res, res.astype(mx.float32)):
        rounded = x + skip
        expected, reference = norm(rounded), ()
        if rounded.dtype == mx.bfloat16:
            flat = expected.reshape(-1, width)
            sums = matmul._lane_sums_launch(flat.shape[0], width, gs, flat.dtype, True)(inputs = [flat])
            reference = (*sums, matmul._lane_tensor_x(flat, 8))
        with (patch.object(inference, "_lane_norm_launch", wraps = inference._lane_norm_launch) as launch,
              inference._lane_residual_normalized(norm, x, skip, gs) as (merged, result)):
            operands = inference._lane_norm_operands(result) or ()
            assert len(operands) == len(reference) and _same_bits(operands, reference)
            assert _same_bits([merged, result], [rounded, expected])
        if skip is res:
            with inference._lane_normalized(norm, x, group_size = gs) as y:
                flat, prepared = y.reshape(-1, width), inference._lane_norm_operands(y)
                assert _same_bits([y], [norm(x)])
                for bits in (4, 5):
                    with patch.object(matmul, "_lane_sums_launch", side_effect = AssertionError):
                        _, kept = matmul._lane_tensor_inputs(flat, gs, bits, "codes_guarded", prepared)
                        assert kept[0] is prepared[0]
                other = 64 if gs != 64 else 128
                _, recomputed = matmul._lane_tensor_inputs(flat, other, 5, "codes_guarded", prepared)
                assert recomputed[0].shape == (flat.shape[0], width // other)
            launch.assert_called_once_with(x.shape[1], width, True, True, gs)
        else:
            launch.assert_not_called()


@real_mlx_only
@metal_only
def test_dense_prefill_linear_matches_native_and_restores(monkeypatch):
    from unsloth_zoo.mlx import inference, nax
    from unsloth_zoo.mlx.generate import generation_mode

    model = _PrefillProjections()
    # below the row floor, ragged, two tile-aligned row counts, and a batch whose row count MLX decides
    xs = [mx.random.normal(shape, key = mx.random.key(shape[1])).astype(mx.bfloat16)
          for shape in ((1, 1023, 512), (1, 1025, 512), (1, 2048, 512), (1, 1088, 512), (2, 1100, 512))]
    natives = [model(x) for x in xs]
    mx.eval(natives)
    dequantized, dequantize = [], mx.dequantize
    monkeypatch.setattr(mx, "dequantize", lambda *a, **k: dequantized.append(None) or dequantize(*a, **k))
    monkeypatch.setattr(inference, "_DENSE_QMM_VERIFIED", {})
    monkeypatch.setattr(inference, "_tiled_prefill_enabled", lambda: False)
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)
    with generation_mode(model):
        with inference.dense_prefill_linear(model):
            pass
        assert type(model.wide) is type(model.small) is not nn.QuantizedLinear  # until the outer scope exits
        for x in xs[1:]:
            mx.eval(model(x))  # the first call of each row count is compared with the native matmul
        for x, native, dense in zip(xs, natives, (0, 1, 1, 1, 0)):
            dequantized.clear()
            assert _same_bits(model(x), native)
            assert len(dequantized) == dense
        model.train()
        dequantized.clear()
        mx.eval(model(xs[2]))
        assert not dequantized
        model.eval()
        linear_call = nn.QuantizedLinear.__call__
        with monkeypatch.context() as patch:  # a wrapper installed after the scope resolved the native body
            patch.setattr(nn.QuantizedLinear, "__call__", lambda self, x: linear_call(self, x) + 1)
            assert _same_bits(model(xs[2]), [native + 1 for native in natives[2]])
            assert not dequantized
        with monkeypatch.context() as patch:
            patch.setattr(inference, "_DENSE_QMM_MAX_WEIGHTS", 2048 * 512 - 1)
            mx.eval(model(xs[2]))
            assert not dequantized
        assert inference.prefill_route(model.wide, 2048) == "dense"
        with monkeypatch.context() as patch:   # where stock runs its NAX kernels, they serve prefill
            patch.setattr(nax, "nax_available", lambda: True)
            assert _same_bits(model(xs[2]), natives[2]) and not dequantized
            assert inference.prefill_route(model.wide, 2048) == "stock"
        with monkeypatch.context() as patch:   # `UNSLOTH_MLX_NAX=0` leaves stock's NAX kernels running
            patch.setenv("UNSLOTH_MLX_NAX", "0")
            patch.setattr(nax, "_nax_gpu", lambda: True)
            patch.setattr(nax, "_stock_nax_kernels", lambda: True)
            assert _same_bits(model(xs[2]), natives[2]) and not dequantized
            assert inference.prefill_route(model.wide, 2048) == "stock"
            patch.setattr(nax, "_nax_gpu", lambda: False)   # without NAX the flag leaves the route on
            assert inference.prefill_route(model.wide, 2048) == "dense"
        model.wide.biases = model.wide.biases.astype(mx.float32)  # the native result is float32 now
        assert model(xs[2])[0].dtype == mx.float32
    assert type(model.wide) is type(model.small) is nn.QuantizedLinear
    assert "_unsloth_dense_qmm_scopes" not in model.wide.__dict__
    assert sorted(inference._DENSE_QMM_VERIFIED.values()) == [False, False, True, True, True]
    monkeypatch.setenv("UNSLOTH_MLX_DENSE_PREFILL", "0")
    with inference.dense_prefill_linear(model):
        assert type(model.wide) is nn.QuantizedLinear


@real_mlx_only
@metal_only
def test_dense_prefill_linear_composes_with_the_small_row_scope(monkeypatch):
    from unsloth_zoo.mlx import inference, matmul, nax
    from unsloth_zoo.mlx.generate import generation_mode

    monkeypatch.setattr(inference, "_verifies_row_exact", lambda modules: True)
    model = _PrefillProjections()
    x = mx.random.normal((1, 2048, 512), key = mx.random.key(2)).astype(mx.bfloat16)
    few = mx.random.normal((2, 2, 512), key = mx.random.key(3)).astype(mx.bfloat16)   # a single sequence stays native
    native = model(x)
    mx.eval(native)
    monkeypatch.setattr(matmul, "_SIMD_QMM_ROWS", _EVERY_ROW)
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)
    monkeypatch.setattr(matmul, "simd_qmm_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    small_rows, small = [], inference._nax_small_m_qmm
    monkeypatch.setattr(inference, "_nax_small_m_qmm", lambda module, x, bindings: small_rows.append(x.shape[-2]) or None)
    dequantized, dequantize = [], mx.dequantize
    monkeypatch.setattr(mx, "dequantize", lambda *a, **k: dequantized.append(None) or dequantize(*a, **k))
    monkeypatch.setattr(inference, "_DENSE_QMM_VERIFIED", {})
    with inference.nax_quantized_linear(model):
        assert type(model.wide).__name__ == "_SimdSmallMQuantizedLinear"
        mx.eval(model(x))
        assert not dequantized   # outside the dense scope the small-row linear falls back to the native call
        with generation_mode(model, call = ("batch", "speculative")):
            assert type(model.wide)._unsloth_singleton_native.__name__ == "_SimdSmallMQuantizedLinear"
            mx.eval(model(x))
            dequantized.clear()
            assert _same_bits(model(x), native) and len(dequantized) == 1
            small_rows.clear()
            mx.eval(model(few))   # the small-row route is still asked first, and small calls never dequantize
            assert small_rows and len(dequantized) == 1
        assert type(model.wide).__name__ == "_SimdSmallMQuantizedLinear"
        assert "_unsloth_dense_qmm_scopes" not in model.wide.__dict__
        dequantized.clear()
        mx.eval(model(x))
        assert not dequantized
    assert type(model.wide) is nn.QuantizedLinear


@real_mlx_only
@metal_only
def test_dense_prefill_linear_first_use_check_rejects_a_different_result(monkeypatch, caplog):
    from unsloth_zoo.mlx import inference, nax
    monkeypatch.setattr(nax, "nax_available", lambda: False)   # dense prefill runs only without NAX
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)

    model = _PrefillProjections()
    x = mx.random.normal((1, 2048, 512)).astype(mx.bfloat16)
    native = model(x)
    mx.eval(native)
    dequantize = mx.dequantize
    monkeypatch.setattr(mx, "dequantize", lambda *a, **k: dequantize(*a, **k) * 1.5)
    monkeypatch.setattr(inference, "_DENSE_QMM_VERIFIED", {})
    with inference.dense_prefill_linear(model):
        for rows in (2048, 2048, 1536):   # the differing shape is not tried again at another row count
            assert _same_bits(model(x[:, :rows]), [out[:, :rows] for out in native])
    assert list(inference._DENSE_QMM_VERIFIED.values()) == [False, False]
    assert "the dense route stays disabled" in caplog.text


@real_mlx_only
@metal_only
@pytest.mark.parametrize("bits", [4, 8])
def test_rejected_dense_prefill_keeps_exact_tile_on_first_and_cached_calls(monkeypatch, bits):
    from unsloth_zoo.mlx import inference

    _skip_with_stock_nax()
    model = nn.Sequential(nn.QuantizedLinear(512, 2048, bias = False, group_size = 64, bits = bits))
    model.set_dtype(mx.bfloat16)
    model.eval()
    xs = [mx.random.normal((1, rows, 512), key = mx.random.key(rows)).astype(mx.bfloat16)
          for rows in (2048, 1536)]
    native = [model(x) for x in xs]
    mx.eval(native)
    tiled, tile = [], inference.tiled_qmm
    monkeypatch.setattr(inference, "tiled_qmm", lambda x, *args: tiled.append(x.shape[0]) or tile(x, *args))
    monkeypatch.setattr(inference, "_tiled_prefill_enabled", lambda: True)
    monkeypatch.setattr(inference, "_DENSE_QMM_VERIFIED", {})
    dequantize = mx.dequantize
    monkeypatch.setattr(mx, "dequantize", lambda *a, **k: dequantize(*a, **k) * 1.5)
    with inference.dense_prefill_linear(model):
        for i in (0, 1, 0):
            assert _same_bits([model(xs[i])], [native[i]])
            assert inference.prefill_route(model.layers[0], xs[i].shape[-2]) == "tiled"
        assert tiled == [2048, 1536, 2048]
        del model.layers[0].__dict__["_unsloth_tiled_qmm"]
        assert _same_bits([model(xs[1])], [native[1]])
        assert inference.prefill_route(model.layers[0], 1536) == "stock"
        assert tiled == [2048, 1536, 2048]


def _skip_with_stock_nax():
    from unsloth_zoo.mlx import nax

    if nax._nax_gpu() and nax._stock_nax_kernels():
        pytest.skip("stock runs qmm_nax here, which sums K in another order")


@real_mlx_only
@metal_only
def test_tiled_prefill_takes_what_stock_runs_as_plain_qmm_bit_for_bit(monkeypatch):
    from unsloth_zoo.mlx import inference, matmul
    from unsloth_zoo.mlx.generate import generation_mode

    _skip_with_stock_nax()
    model = _PrefillProjections()
    xs = [mx.random.normal((1, rows, 512), key = mx.random.key(rows)).astype(mx.bfloat16)
          for rows in (449, 576, 700, 961, 1023, 1024)]
    natives = [model(x) for x in xs]
    mx.eval(natives)
    tiled, tile = [], inference.tiled_qmm
    monkeypatch.setattr(inference, "tiled_qmm", lambda x, *args: tiled.append(x.shape[0]) or tile(x, *args))
    monkeypatch.setattr(inference, "_verifies_row_exact", lambda modules: True)
    monkeypatch.setattr(inference, "_tiled_prefill_enabled", lambda: True)
    monkeypatch.setattr(matmul, "_SIMD_QMM_ROWS", _EVERY_ROW)
    monkeypatch.setattr(inference, "_DENSE_QMM_VERIFIED", {})
    seen, quantized_matmul = [], mx.quantized_matmul
    monkeypatch.setattr(mx, "quantized_matmul", lambda a, w, *args, **kwargs: (
        seen.append(a.shape[-2]) if w.shape[0] == 2048 else None, quantized_matmul(a, w, *args, **kwargs))[1])
    with generation_mode(model, call = ("batch", "speculative")):
        if matmul.simd_qmm_available():   # the small-row class must leave the tile's rows to the dense scope
            assert type(model.wide)._unsloth_singleton_native.__name__ == "_SimdSmallMQuantizedLinear"
            assert model.wide._unsloth_nax_qmm_next == 33 * 512   # a 64-row tile pads no more from 33 rows
        for x, native in zip(xs, natives):
            assert _same_bits(model(x), native)
        # the wide projection unless the tile pads more rows, its grid is small or the dense route takes it
        assert tiled == [1023]
        assert seen == [449, 576, 700, 961, 1024]   # native calls and the dense route's check; none for the tile
        with monkeypatch.context() as patch:   # a call the dense route declines
            patch.setattr(inference, "_DENSE_QMM_MAX_WEIGHTS", 0)
            assert _same_bits(model(xs[-1]), natives[-1]) and tiled[-1] == 1024
        model.train()
        tiled.clear()
        mx.eval(model(xs[4]))
        assert not tiled
        model.eval()
    mx.eval(model(xs[4]))
    assert not tiled and "_unsloth_tiled_qmm" not in model.wide.__dict__
    strided = mx.random.normal((2046, 1, 512), key = mx.random.key(9)).astype(mx.bfloat16)[::2]
    native = model(strided)   # MLX runs a batch of one-row products on this layout
    with inference.dense_prefill_linear(model):   # no small-row class in front
        assert _same_bits(model(xs[0]), natives[0]) and _same_bits(model(strided), native) and not tiled


@real_mlx_only
@pytest.mark.parametrize("N, rows, bits, mode, training", [
    (8224, 300, 4, "affine", False),   # N not a whole number of 64-wide tiles: the kernel would read past it
    (1024, 256, 4, "affine", False),   # stock splits K
    (16384, 270, 4, "affine", False),  # the last 64-row tile pads more rows than stock's 32-row tiles
    (1024, 320, 4, "affine", False),   # 80 threadgroups: fewer than stock's split-K aims for
    (32768, 32, 4, "affine", False),
    (1024, 0, 4, "affine", False),
    (8192, 300, 4, "mxfp4", False),
    (8192, 300, 4, "affine", True),
])
def test_tiled_prefill_declines_what_stock_does_not_run_as_plain_qmm(monkeypatch, N, rows, bits, mode, training):
    from unsloth_zoo.mlx import inference

    group_size = 32 if mode == "mxfp4" else 64
    linear = nn.QuantizedLinear(512, N, bias = False, group_size = group_size, bits = bits, mode = mode)
    linear.set_dtype(mx.bfloat16)
    linear.train(training)
    monkeypatch.setattr(inference, "tiled_qmm", lambda *args: pytest.fail("routed"))
    x = mx.zeros((rows, 512), mx.bfloat16)
    assert inference._tiled_prefill_qmm(linear, x, linear.weight, linear.scales, linear.get("biases"), rows, N, 512,
                                        inference._dense_qmm_bindings(nn.QuantizedLinear.__call__)) is None


@real_mlx_only
@metal_only
def test_tiled_prefill_differentiates_through_stock(monkeypatch):
    from unsloth_zoo.mlx import inference

    _skip_with_stock_nax()
    linear = nn.QuantizedLinear(512, 8192, bias = False, group_size = 64, bits = 4)
    linear.set_dtype(mx.bfloat16)
    linear.eval()
    x = mx.random.normal((1, 300, 512)).astype(mx.bfloat16)
    cotangent = mx.random.normal((1, 300, 8192))   # a different one per output element

    def loss(x, scales, biases):
        linear.update({"scales": scales, "biases": biases})
        with mx.stream(mx.gpu):
            return (linear(x).astype(mx.float32) * cotangent).sum()

    def grads():   # the backward pass outside the forward's stream as well
        with mx.stream(mx.cpu):
            return list(mx.grad(loss, argnums = (0, 1, 2))(x, linear.scales, linear.biases))

    native = grads()
    tiled, tile = [], inference.tiled_qmm
    monkeypatch.setattr(inference, "tiled_qmm", lambda x, *args: tiled.append(x.shape[0]) or tile(x, *args))
    monkeypatch.setattr(inference, "_tiled_prefill_enabled", lambda: True)
    with inference.dense_prefill_linear(linear):
        assert _same_bits(grads(), native) and tiled == [300]


@real_mlx_only
def test_tiled_prefill_leaves_cpu_calls_to_stock(monkeypatch):
    from unsloth_zoo.mlx import inference

    linear = nn.QuantizedLinear(512, 8192, bias = False, group_size = 64, bits = 4)
    linear.set_dtype(mx.bfloat16)
    linear.eval()
    monkeypatch.setattr(inference, "tiled_qmm", lambda *args: pytest.fail("routed"))
    x = mx.zeros((300, 512), mx.bfloat16)
    with mx.stream(mx.cpu):   # stock's CPU quantized matmul rounds differently
        assert inference._tiled_prefill_qmm(linear, x, linear.weight, linear.scales, linear.biases, 300, 8192, 512,
                                            inference._dense_qmm_bindings(nn.QuantizedLinear.__call__)) is None


@real_mlx_only
@metal_only
@pytest.mark.parametrize("N, rows, bits", [(8192, 300, 2), (8192, 300, 3), (8192, 300, 5), (8192, 300, 6),
                                           (8192, 300, 8), (32768, 33, 4)])
def test_tiled_prefill_takes_every_affine_width_from_33_rows(N, rows, bits):
    from unsloth_zoo.mlx import inference

    _skip_with_stock_nax()
    linear = nn.QuantizedLinear(512, N, bias = False, group_size = 64, bits = bits)
    linear.set_dtype(mx.bfloat16)
    linear.eval()
    x = mx.random.normal((rows, 512)).astype(mx.bfloat16)
    routed = inference._tiled_prefill_qmm(linear, x, linear.weight, linear.scales, linear.biases, rows, N, 512,
                                          inference._dense_qmm_bindings(nn.QuantizedLinear.__call__))
    assert routed is not None and _same_bits([routed], [linear(x)])


@real_mlx_only
@metal_only
def test_tiled_qmm_reproduces_stock_plain_qmm():
    from unsloth_zoo.mlx import inference

    _skip_with_stock_nax()
    inference.probe_tiled_qmm()   # each bit width, group size and dtype, ragged and aligned rows


_QMM_T_IMPL = ("template <typename T, const int group_size, const int bits, const bool aligned_N,@ const int BM = 32,"
               " const int BK = 32, const int BN = 32>\nMETAL_FUNC void qmm_t_impl(const device uint32_t* w,"
               " const device T* scales, const device T* biases, const device T* x, device T* y, threadgroup T* Xs,"
               " threadgroup T* Ws, const constant int& K, const constant int& N, const constant int& M,"
               " const constant int& K_eff, uint3 tid [[threadgroup_position_in_grid]],"
               " uint lid [[thread_index_in_threadgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]],"
               " uint simd_lid [[thread_index_in_simdgroup]]) {")


@real_mlx_only
@pytest.mark.parametrize("header, template", [
    (_QMM_T_IMPL.replace("@", ""), "T, GS, BITS, true, BM, BK, BN"),                     # MLX 0.32.3
    (_QMM_T_IMPL.replace("@", " typename U = T,"), "T, GS, BITS, true, T, BM, BK, BN"),  # MLX 0.32.4
    (_QMM_T_IMPL.replace("@", " const int WM = 2,"), None),
    (_QMM_T_IMPL.replace("@", "").replace(" const constant int& K_eff,", ""), None),
    ("", None),
])
def test_tiled_qmm_fills_qmm_t_impl_by_parameter_name(header, template):
    from unsloth_zoo.mlx import inference

    source = inference._tiled_qmm_source(header)
    assert (source if source is None else source.split("qmm_t_impl<")[1].split(">")[0]) == template
    installed = inference._inline("mlx/backend/metal/kernels/quantized.h", set(), None, "qmm_n_impl")
    assert inference._tiled_qmm_source(installed) is not None


@real_mlx_only
@pytest.mark.parametrize("M, N, loses", [
    (1024, 2048, False),
    (960, 2048, True),      # 480 threadgroups: fewer than stock's split-K aims for
    (320, 16384, False),
    (270, 16384, True),     # 320 rows padded against stock's 288
    (33, 32768, False),
    (32, 32768, True),      # one 64-row tile for one 32-row one
    (0, 32768, True),
])
def test_tiled_qmm_shape_rule(M, N, loses):
    from unsloth_zoo.mlx import inference

    assert inference._tile_shape_loses(M, N) is loses


@real_mlx_only
def test_tiled_prefill_probes_only_for_a_quantized_linear(monkeypatch):
    from unsloth_zoo.mlx import inference

    asked = []
    monkeypatch.setattr(inference, "_tiled_prefill_enabled", lambda: asked.append(1) or False)
    with inference.dense_prefill_linear(nn.Sequential(nn.Linear(64, 64)).eval()):
        assert not asked
    with inference.dense_prefill_linear(nn.Sequential(nn.QuantizedLinear(64, 64, group_size = 64, bits = 4)).eval()):
        assert asked == [1]
    linear = nn.QuantizedLinear(64, 64, group_size = 64, bits = 4).eval()
    monkeypatch.setattr(inference, "_tiled_prefill_enabled", lambda: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        with inference.dense_prefill_linear(nn.Sequential(linear)):
            pass
    assert type(linear) is nn.QuantizedLinear and "_unsloth_dense_qmm_scopes" not in linear.__dict__


def test_tiled_prefill_serves_wherever_stock_runs_no_nax(monkeypatch):
    from unsloth_zoo.mlx import inference, matmul, nax

    monkeypatch.setattr(inference, "_TILED_QMM_DISPATCH_MLX", (mx.__version__,))
    monkeypatch.setattr(inference, "_tiled_qmm_kernel", lambda: object())
    monkeypatch.setattr(matmul, "simd_qmm_available", lambda: True)
    probe = [True]
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda key, module, function, available: (
        key == inference.TILED_QMM_PROBE_KEY and function == "probe_tiled_qmm" and probe[0]))
    for generation in (13, 14, 15, 16, 17, None):
        monkeypatch.setattr(nax, "_gpu_generation", lambda: generation)
        assert inference._tiled_prefill_enabled()
    probe[0] = False
    assert not inference._tiled_prefill_enabled()
    probe[0] = True
    monkeypatch.setenv("UNSLOTH_MLX_TILED_PREFILL", "0")
    assert not inference._tiled_prefill_enabled()
    monkeypatch.delenv("UNSLOTH_MLX_TILED_PREFILL")
    monkeypatch.setenv("UNSLOTH_MLX_DENSE_PREFILL", "0")
    assert not inference._tiled_prefill_enabled()
    monkeypatch.delenv("UNSLOTH_MLX_DENSE_PREFILL")
    monkeypatch.setattr(inference, "_tiled_qmm_kernel", lambda: None)   # an installed header it does not know
    assert not inference._tiled_prefill_enabled()
    monkeypatch.setattr(inference, "_tiled_qmm_kernel", lambda: object())
    monkeypatch.setattr(inference, "_TILED_QMM_DISPATCH_MLX", ("0.0.0",))
    assert not inference._tiled_prefill_enabled()
    monkeypatch.setattr(inference, "_TILED_QMM_DISPATCH_MLX", (mx.__version__,))
    monkeypatch.setattr(matmul, "simd_qmm_available", lambda: False)   # stock runs its NAX kernels
    assert not inference._tiled_prefill_enabled()


@real_mlx_only
@pytest.mark.parametrize("N, K, rows, same", [
    (2048, 2048, (1100, 1300), True),
    (1024, 4600, (1501, 1601), False),   # NAX split K
    (1024, 512, (2047, 2049), False),    # both sides within 2048
    (6000, 8192, (1501, 2201), False),   # K over M + N
    (1500, 512, (1401, 1601), False),    # N over M
    (1009, 512, (1025, 1041), False),    # a million outputs
    (1024, 4000, (1999, 2001), False),   # K under twice the widest side
    (2048, 2048, (1088, 1056), False),   # 64- against 32-row alignment
    (2048, 2048, (1152, 1088), False),   # 128- against 64-row alignment
    (2048, 2048, (1056, 1100), False),   # 32-row alignment against none
])
def test_dense_prefill_row_key_splits_at_each_mlx_row_decision(N, K, rows, same):
    from unsloth_zoo.mlx import inference

    first, second = (inference._dense_qmm_rows(M, N, K) for M in rows)
    assert (first == second) is same


@real_mlx_only
@metal_only
@pytest.mark.parametrize("mlx_version, quantized, verdicts", [
    (None, [1100, 1152], 2),
    ("0.0.0", [1100, 1300, 1152], 0),   # another MLX takes the native call at every row count
])
def test_dense_prefill_linear_compares_once_per_row_count_decision(monkeypatch, mlx_version, quantized, verdicts):
    from unsloth_zoo.mlx import inference, nax
    monkeypatch.setattr(nax, "nax_available", lambda: False)   # dense prefill runs only without NAX
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)

    model = _PrefillProjections()
    x = mx.random.normal((1, 1300, 512), key = mx.random.key(4)).astype(mx.bfloat16)
    rows = (1100, 1300, 1152)   # 1300 decides as 1100 does; 1152 aligns on 128 rows
    natives = [model(x[:, :n]) for n in rows]
    mx.eval(natives)
    seen, quantized_matmul = [], mx.quantized_matmul
    monkeypatch.setattr(mx, "quantized_matmul", lambda a, w, *args, **kwargs: (
        seen.append(a.shape[-2]) if w.shape[0] == 2048 else None, quantized_matmul(a, w, *args, **kwargs))[1])
    verified = {}
    monkeypatch.setattr(inference, "_DENSE_QMM_VERIFIED", verified)
    if mlx_version is not None:
        monkeypatch.setattr(inference, "_DENSE_QMM_DISPATCH_MLX", (mlx_version,))
    with inference.dense_prefill_linear(model):
        for n, native in zip(rows, natives):
            assert _same_bits(model(x[:, :n]), native)
    assert seen == quantized and len(verified) == verdicts


class _OneColumn(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.QuantizedLinear(64, 1, bias = False, group_size = 64, bits = 4)
        self.set_dtype(mx.bfloat16)
        self.eval()

    def __call__(self, x):
        return self.proj(x)


@real_mlx_only
@metal_only
def test_dense_prefill_leaves_a_one_column_output_native(monkeypatch):
    from unsloth_zoo.mlx import inference

    model = _OneColumn()
    x = mx.random.normal((1, 65553, 64)).astype(mx.bfloat16)   # past the tile floor
    native = model(x)
    mx.eval(native)
    verified = {}
    monkeypatch.setattr(inference, "_DENSE_QMM_VERIFIED", verified)
    with inference.dense_prefill_linear(model):
        assert _same_bits([model(x)], [native])
    assert not verified


_FAILED = "[METAL] Command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)."


def _first_use_checks():
    from mlx_lm.models.gated_delta import gated_delta_kernel
    from unsloth_zoo.mlx import inference as I

    rows = lambda *shape: mx.random.normal(shape).astype(mx.bfloat16)
    delta = (rows(1, 2, 1, 128), rows(1, 2, 1, 128), rows(1, 2, 1, 8), mx.ones((1, 2, 1)), rows(1, 2, 1),
             mx.zeros((1, 1, 8, 128)))
    model = _PrefillProjections()

    def dense():
        with I.dense_prefill_linear(model):
            return model(rows(1, 2048, 512))

    class TapedCache:
        history_capacity = 3

        def __getitem__(self, index):
            return mx.zeros((1, 2))

        def update_recurrent(self, index, length, update):
            return update(None, length)

    def tape():
        with_states = lambda *args, mask = None, use_kernel = True, state_steps = None: (rows(1, 3, 2), rows(1, 2), rows(1, 3, 2))
        I._VERIFY_STATE.tapes = []
        try:
            return I._taped_update(None, with_states)(*(rows(1, 3, 1, 2) for _ in range(7)), cache = TapedCache())
        finally:
            del I._VERIFY_STATE.tapes

    return {
        "add_norm": (lambda: I._add_norm_verified(mx.bfloat16, 256), "_ADD_NORM_VERDICTS"),
        "router": (lambda: I._moe_router_verified(mx.bfloat16, mx.float32, 64, 4, I._QWEN_ROUTING, True), None),
        "router_shared": (lambda: I._moe_router_shared_verified(mx.bfloat16, 64, 4, True), None),
        "combine": (lambda: I._moe_combine_verified(mx.bfloat16, 2, 64), None),
        "gated_delta": (lambda: I._packed_gated_delta_route(gated_delta_kernel, [])(*delta), "_GATED_DELTA_VERDICTS"),
        "verify": (lambda: I._verify_admitted("key", lambda: rows(2, 4), lambda: rows(2, 4)), "_VERIFY_VERDICTS"),
        "qwen4": (lambda: I._qwen4_verified("key", lambda: rows(2, 4), lambda: rows(2, 4), "read"), "_QWEN4_PREFILL_VERDICTS"),
        "dense": (dense, "_DENSE_QMM_VERIFIED"),
        "tape": (tape, "_TAPE_VERDICTS"),
    }


@real_mlx_only
@metal_only
@pytest.mark.parametrize("site", ["add_norm", "router", "router_shared", "combine", "gated_delta", "verify", "qwen4", "dense", "tape"])
def test_a_first_use_mismatch_from_a_failed_command_buffer_raises_instead_of_recording(monkeypatch, site):
    from unsloth_zoo.mlx import inference, nax
    if site == "dense":
        monkeypatch.setattr(nax, "nax_available", lambda: False)   # dense prefill runs only without NAX
        monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)

    check, verdicts = _first_use_checks()[site]
    for cached in (inference._moe_router_verified, inference._moe_router_shared_verified, inference._moe_combine_verified):
        cached.cache_clear()
    if verdicts:
        monkeypatch.setattr(inference, verdicts, {})

    def failed(*_):
        raise RuntimeError(_FAILED)

    monkeypatch.setattr(mx, "array_equal", lambda *a, **k: mx.array(False))
    monkeypatch.setattr(mx, "synchronize", failed)
    with pytest.raises(RuntimeError, match = "Command buffer execution failed"):
        check()
    assert not getattr(inference, verdicts) if verdicts else True
    for cached in (inference._moe_router_verified, inference._moe_router_shared_verified, inference._moe_combine_verified):
        assert not cached.cache_info().currsize
        cached.cache_clear()


@real_mlx_only
@metal_only
@pytest.mark.parametrize("error, raised", [
    (RuntimeError(_FAILED), True),
    (ValueError("[eval] Attempting to eval an array during function transformations like compile or vmap"), False),
    (RuntimeError("[metal::Device] Unable to build metal library from source"), False),
])
def test_a_first_use_check_defers_only_what_cannot_evaluate_now(monkeypatch, error, raised):
    from unsloth_zoo.mlx import inference, nax
    monkeypatch.setattr(nax, "nax_available", lambda: False)   # dense prefill runs only without NAX
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)

    model = _PrefillProjections()
    x = mx.random.normal((1, 2048, 512)).astype(mx.bfloat16)
    native = model(x)
    mx.eval(native)

    def refuse(*_, **__):
        raise error

    monkeypatch.setattr(mx, "array_equal", refuse)
    verified = {}
    monkeypatch.setattr(inference, "_DENSE_QMM_VERIFIED", verified)
    with inference.dense_prefill_linear(model):
        if raised:
            with pytest.raises(RuntimeError, match = "Command buffer execution failed"):
                model(x)
        else:
            outputs = model(x)
            monkeypatch.undo()
            assert _same_bits(outputs, native)
    assert not verified


@metal_only
def test_vlm_cache_materialization_finishes_the_previous_snapshot(monkeypatch):
    from unsloth_zoo.mlx.generate import _VLMCacheMaterializer

    monkeypatch.setenv("MLX_VLM_BATCH_CACHE_EVAL_INTERVAL", "2")
    states = [mx.array([0.0]), mx.array([10.0])]
    generator = types.SimpleNamespace(
        _cache_eval_interval=2, _steps_counter=0, stream=mx.new_stream(mx.gpu),
        _generation_batch=types.SimpleNamespace(cache_states=lambda: [states], prompt_cache=[]),
    )
    def advance():
        with mx.stream(generator.stream):
            states[0] = states[0] + 1
            states[1][:] = states[1] - 3
            generator._steps_counter += 1
        return generator._steps_counter
    generator.next = advance
    evaluations, submissions = [], []
    real_eval, real_async = mx.eval, mx.async_eval
    monkeypatch.setattr(mx, "eval", lambda *xs: (evaluations.append(tuple(xs)), real_eval(*xs))[-1])
    monkeypatch.setattr(mx, "async_eval", lambda *xs: (submissions.append(tuple(xs)), real_async(*xs))[-1])
    materializer = _VLMCacheMaterializer(generator)
    try:
        assert generator._cache_eval_interval == 0
        assert materializer.next() == 1
        assert not submissions and not evaluations
        assert materializer.next() == 2
        snapshot = submissions[0]
        assert len(submissions) == 1 and len(snapshot) == 2 and not evaluations
        assert materializer.next() == 3
        assert len(evaluations) == 1 and len(evaluations[0]) == 2
        assert all(a is b for a, b in zip(evaluations[0], snapshot))
        assert [x.item() for x in snapshot] == [2, 4]
        assert [x.item() for x in states] == [3, 1]
        assert materializer.next() == 4
        final = submissions[-1]
    finally:
        materializer.close()
    assert len(evaluations) == 2 and len(evaluations[1]) == 2
    assert all(a is b for a, b in zip(evaluations[1], final))
    assert [x.item() for x in final] == [4, -2]
    assert generator._cache_eval_interval == 2 and not materializer.pending
    assert materializer.generator is None
    materializer.close()


@metal_only
def test_the_installed_mlx_vlm_passes_the_batch_api_probe():
    from unsloth_zoo.mlx import generate

    assert generate._probe_vlm_api(generate._resolve_vlm_batch_module())
    assert generate.row_logits_processors_unavailable_reason() is None


@metal_only
def test_vlm_cache_materialization_preserves_a_disabled_generator():
    from unsloth_zoo.mlx.generate import _VLMCacheMaterializer

    generator = types.SimpleNamespace(_cache_eval_interval=0, stream=mx.new_stream(mx.gpu), next=lambda: "unchanged")
    materializer = _VLMCacheMaterializer(generator)
    assert materializer.next() == "unchanged"
    materializer.close()
    assert generator._cache_eval_interval == 0


@metal_only
@pytest.mark.parametrize("max_tokens", [6, 1])
def test_a_batch_row_releases_the_buffer_cache_after_its_first_token(monkeypatch, max_tokens):
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template
    from unsloth_zoo.mlx import generate
    from unsloth_zoo.mlx.generate import BatchStream, GenerationDefaults, GenerationRequest, SamplingParams

    model, processor = load(QWEN_VLM_MODEL)
    model._is_vlm_model = True
    prompt, marks, clear = apply_chat_template(processor, model.config, "Name a fruit. " * 40, num_images=0), [], mx.clear_cache
    monkeypatch.setattr(mx, "clear_cache", lambda: marks.append("clear") or clear())
    defaults = GenerationDefaults(max_tokens=max_tokens, prefill_step_size=64, sampling=SamplingParams(temperature=0.0))

    def run(deferred):
        marks.clear()
        with monkeypatch.context() as patched:
            deferred or patched.setattr(generate, "_owed_release_admission", lambda _: None)
            with BatchStream(model, processor, defaults=defaults) as stream:
                stream.add(GenerationRequest(prompt=prompt))
                result = None
                while result is None:
                    for event in stream.step():
                        marks.append("token") if event.generated_tokens else None
                        result = event.result or result
                generator, end = stream._session.generator, len(marks)
        first = marks.index("token")
        return list(result.token_ids), marks[:first].count("clear"), marks[first:end].count("clear"), vars(generator)

    stock, deferred = run(False), run(True)
    # A reply ending at its first token releases as its row retires, so that release does not move.
    moved = int(max_tokens > 1)
    assert deferred[0] == stock[0] and (deferred[1] + moved, deferred[2] - moved) == stock[1:3]
    assert not {"_advance_prompt_batch", "_unsloth_release_owed", "_unsloth_release_due"} & set(deferred[3])


@metal_only
def test_vlm_cache_materialization_drains_before_a_failed_step(monkeypatch):
    from unsloth_zoo.mlx.generate import _VLMCacheMaterializer

    monkeypatch.setenv("MLX_VLM_BATCH_CACHE_EVAL_INTERVAL", "1")
    state = mx.array([4.0, -3.0]) * 2
    generator = types.SimpleNamespace(
        _cache_eval_interval=1, _steps_counter=0, stream=mx.new_stream(mx.gpu),
        _generation_batch=types.SimpleNamespace(cache_states=lambda: [[state]]),
    )
    def advance():
        if generator._steps_counter:
            raise RuntimeError("decode failed")
        generator._steps_counter += 1
        return 1
    generator.next = advance
    materializer = _VLMCacheMaterializer(generator)
    assert materializer.next() == 1
    pending = materializer.pending[0]
    assert pending is not state
    evaluations = []
    real_eval = mx.eval
    monkeypatch.setattr(mx, "eval", lambda *xs: (evaluations.append(tuple(xs)), real_eval(*xs))[-1])
    with pytest.raises(RuntimeError, match="decode failed"):
        materializer.next()
    assert len(evaluations) == 1 and evaluations[0][0] is pending
    materializer.close()
    assert len(evaluations) == 1 and evaluations[0][0] is pending
    assert not materializer.pending and state.tolist() == [8, -6]
    assert generator._cache_eval_interval == 1


@metal_only
@pytest.mark.parametrize("configured, upstream, steps", [(None, 50, 256), ("50", 50, 50), (None, 300, 300)])
def test_vlm_cache_materialization_spaces_out_the_default_interval(monkeypatch, configured, upstream, steps):
    from unsloth_zoo.mlx.generate import _VLMCacheMaterializer

    if configured is None:
        monkeypatch.delenv("MLX_VLM_BATCH_CACHE_EVAL_INTERVAL", raising=False)
    else:
        monkeypatch.setenv("MLX_VLM_BATCH_CACHE_EVAL_INTERVAL", configured)
    state = mx.array([1.0])
    generator = types.SimpleNamespace(
        _cache_eval_interval=upstream, _steps_counter=0, stream=mx.new_stream(mx.gpu),
        _generation_batch=types.SimpleNamespace(cache_states=lambda: [state], prompt_cache=[]),
    )
    def advance():
        generator._steps_counter += 1
    generator.next = advance
    materializer = _VLMCacheMaterializer(generator)
    flushed = []
    for _ in range(600):
        materializer.next()
        if materializer.pending:
            flushed.append(generator._steps_counter)
    materializer.close()
    assert flushed[0] == steps and len(flushed) == 600 // steps
    assert generator._cache_eval_interval == upstream


def _settled_active_memory():
    """Metal may free finished buffers shortly after mx.eval returns, so poll until the reading settles."""
    import time

    mx.synchronize()
    reading = mx.get_active_memory()
    for _ in range(100):
        time.sleep(0.01)
        again = mx.get_active_memory()
        if again == reading:
            return reading
        reading = again
    return reading


@metal_only
def test_vlm_cache_materialization_reuses_cache_buffers(monkeypatch):
    from unsloth_zoo.mlx.generate import _VLMCacheMaterializer

    monkeypatch.setenv("MLX_VLM_BATCH_CACHE_EVAL_INTERVAL", "1")
    states = [mx.ones((1024, 1024)), mx.full((1024, 1024), 2.0)]
    mx.eval(states)
    generator = types.SimpleNamespace(
        _cache_eval_interval=1, _steps_counter=0, stream=mx.new_stream(mx.gpu),
        _generation_batch=types.SimpleNamespace(cache_states=lambda: [states], prompt_cache=[]),
    )
    def advance():
        with mx.stream(generator.stream):
            generator._steps_counter += 1
            for index, state in enumerate(states):
                state[index, index + 1] = generator._steps_counter * (1 if index else -1)
            mx.eval(states)
        return generator._steps_counter
    generator.next = advance
    materializer = _VLMCacheMaterializer(generator)
    try:
        initial = _settled_active_memory()
        materializer.next()
        mx.eval(materializer.pending)
        # One 1024 x 1024 float32 state is 4 MiB: a copied cache buffer stays held by `pending` and shows here.
        assert _settled_active_memory() - initial < 1024 * 1024
        initial = _settled_active_memory()
        mx.reset_peak_memory()
        materializer.next()
        mx.eval(materializer.pending)
        assert mx.get_peak_memory() - initial < 1024 * 1024
        assert [state[index, index + 1].item() for index, state in enumerate(states)] == [-2, 2]
    finally:
        materializer.close()


@metal_only
def test_vlm_cache_materialization_leaves_deferred_qsa_projections_pending(monkeypatch):
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache
    from unsloth_zoo.mlx.generate import _VLMCacheMaterializer
    from unsloth_zoo.mlx.inference import _PendingQSA, _deferred_qsa_cache_class
    cache = BatchQSAKVCache([0, 0])
    cache.update_and_fetch(mx.ones((2, 1, 4, 64)), mx.ones((2, 1, 4, 64)))
    cache.__class__ = _deferred_qsa_cache_class(BatchQSAKVCache)
    cache._unsloth_qsa_pending = _PendingQSA(None, [None], [None], None, 0, None)
    generator = types.SimpleNamespace(_cache_eval_interval = 256, _steps_counter = 0, stream = mx.new_stream(mx.gpu),
                                      _generation_batch = types.SimpleNamespace(prompt_cache = [cache]))
    generator.next = lambda: generator.__dict__.update(_steps_counter = 256)
    clears = []
    monkeypatch.setattr(mx, "clear_cache", lambda: clears.append(1))
    mat = _VLMCacheMaterializer(generator)
    mat.next()
    assert "_unsloth_qsa_pending" in cache.__dict__ and len(mat.pending) == 4
    mat.pending = []
    with mx.stream(mx.cpu):  # a CPU caller keeps its GPU default
        g0 = mx.default_stream(mx.gpu); mat.close(); assert len(clears) == 1 and mx.default_stream(mx.gpu) == g0


@metal_only
def test_terminal_vlm_batch_skips_discarded_forward_and_preserves_multistep_rows():
    import mlx_vlm
    from packaging.version import Version
    from mlx_vlm.generate.ar import GenerationBatch
    from unsloth_zoo.mlx.generate import _is_terminal_vlm_batch, _next_vlm_batch
    lm = Mock(side_effect = lambda x, **kw: mx.zeros((x.shape[0], 1, 8)))
    b = GenerationBatch(types.SimpleNamespace(language_model = lm), [0, 1], mx.array([3, 5], mx.int32), [],
                        lambda lp: mx.argmax(lp, axis = -1), lambda tok: False, [1, 2])
    b._next_lps = mx.array([-0.5, -0.25])
    gen = types.SimpleNamespace(_generation_batch = b, _prompt_batch = None, _unprocessed_sequences = (),
                                apc = None, next = lambda: ([], b.next()))
    _, r1 = _next_vlm_batch(gen)
    assert lm.call_count == 1 and [r.token for r in r1] == [3, 5] and [r.finish_reason for r in r1] == ["length", None]
    b._unsloth_retiring = {1: None}
    assert not _is_terminal_vlm_batch(gen, b)
    del b._unsloth_retiring
    gen.apc = object()  # BatchGenerator keeps its prefix cache manager as `apc`
    assert not _is_terminal_vlm_batch(gen, b)
    gen.apc = None
    pinned = Version("0.7.12") <= Version(mlx_vlm.__version__) <= Version("0.8.6")
    _, r2 = _next_vlm_batch(gen)
    assert lm.call_count == (1 if pinned else 2) and len(r2) == 1 and r2[0].finish_reason == "length" and len(b) == 0
    assert "_step" not in b.__dict__ and "filter" not in b.__dict__


@real_mlx_only
@pytest.mark.parametrize("vlm", [False, True], ids = ["text", "vlm"])
@pytest.mark.parametrize("scope_name", ["nax_quantized_linear", "dense_prefill_linear", "ane_prefill_mlp"])
def test_loader_generate_enters_the_quantized_linear_scopes(monkeypatch, vlm, scope_name):
    from contextlib import contextmanager
    import mlx_lm
    import mlx_vlm
    from unsloth_zoo.mlx import inference, loader

    root = nn.Sequential(nn.Linear(4, 4))
    root._tokenizer = types.SimpleNamespace(eos_token_ids = {2})
    root._is_vlm_model = vlm
    entered = []

    @contextmanager
    def scope(model, *args, _modules):
        entered.append((model, *args))
        yield model

    def stream(model, *args, **kwargs):
        decision = {"nax_quantized_linear": vlm, "ane_prefill_mlp": not vlm}.get(scope_name)
        assert entered == [(root, decision) if decision is not None else (root,)]
        assert "int8_prefill" not in kwargs and "ane_prefill" not in kwargs
        yield types.SimpleNamespace(token = 7)

    monkeypatch.setattr(inference, "INFERENCE_SCOPES", [
        entry._replace(enter = scope) if entry.name == scope_name else entry for entry in inference.INFERENCE_SCOPES])
    monkeypatch.setattr(mlx_vlm if vlm else mlx_lm, "stream_generate", stream)
    generated = loader._mlx_generate(root, input_ids = [[1, 2]], max_new_tokens = 1, int8_prefill = vlm, ane_prefill = not vlm)
    assert generated.tolist() == [[1, 2, 7]]


@real_mlx_only
@pytest.mark.parametrize("vlm", [False, True], ids = ["text", "vlm"])
@pytest.mark.parametrize("state", ["trained", "lora_added", "loaded"])
def test_loader_generate_turns_dropout_off_for_the_reply(monkeypatch, vlm, state):
    import mlx_lm
    import mlx_vlm
    from unsloth_zoo.mlx import loader

    root = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5))
    if state != "trained":
        root.eval()
    if state == "lora_added":
        root.layers[1].train()
    root._tokenizer = types.SimpleNamespace(eos_token_ids = {2})
    root._is_vlm_model = vlm
    training = lambda: [module.training for _, module in root.named_modules()]
    before, during = training(), []

    def stream(*args, **kwargs):
        during.extend(training())
        yield types.SimpleNamespace(token = 7)

    monkeypatch.setattr(mlx_vlm if vlm else mlx_lm, "stream_generate", stream)
    loader._mlx_generate(root, input_ids = [[1, 2]], max_new_tokens = 1)
    assert any(before) == (state != "loaded") and during == [False] * len(before) and training() == before


@real_mlx_only
def test_an_inference_only_model_keeps_added_dropout_off_after_a_reply(monkeypatch):
    import mlx_lm
    from unsloth_zoo.mlx import inference, loader
    from unsloth_zoo.mlx.generate import generation_mode

    root = nn.Sequential(nn.Linear(4, 4))
    root._tokenizer = types.SimpleNamespace(eos_token_ids = {2})
    inference.serve_inference_only(root)
    inference.invalidate_inference_scopes(root)
    root.layers.append(nn.Dropout(0.5))
    during = []

    def stream(*args, **kwargs):
        during.append(root.layers[1].training)
        yield types.SimpleNamespace(token = 7)

    monkeypatch.setattr(mlx_lm, "stream_generate", stream)
    loader._mlx_generate(root, input_ids = [[1, 2]], max_new_tokens = 1)
    with generation_mode(root):
        during.append(root.layers[1].training)
    inference.release_inference_only(root)
    assert during == [False, False]


@real_mlx_only
@pytest.mark.parametrize("other", ["reply", "batch"])
def test_overlapping_replies_keep_dropout_off_until_the_last_one_ends(monkeypatch, other):
    import threading
    import mlx_lm
    from unsloth_zoo.mlx import loader
    from unsloth_zoo.mlx.generate import generation_mode

    root = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.5))
    root._tokenizer = types.SimpleNamespace(eos_token_ids = {2})
    entered, leave, during = threading.Event(), threading.Event(), []

    def stream(model, tokenizer, prompt, **kwargs):
        if prompt == [1]:
            entered.set()
            assert leave.wait(30)
        else:
            during.append(root.layers[1].training)
            leave.set()
            first.join(30)
            during.append(root.layers[1].training)
        yield types.SimpleNamespace(token = 7)

    def batch():
        with generation_mode(root):
            entered.set()
            assert leave.wait(30)

    monkeypatch.setattr(mlx_lm, "stream_generate", stream)
    reply = lambda prompt: loader._mlx_generate(root, input_ids = [prompt], max_new_tokens = 1)
    first = threading.Thread(target = batch if other == "batch" else lambda: reply([1]))
    first.start()
    assert entered.wait(30)
    reply([3])
    assert not first.is_alive() and during == [False, False]
    assert all(module.training for _, module in root.named_modules())


@real_mlx_only
@metal_only
@pytest.mark.parametrize("trained", [False, True], ids = ["lora_added", "trained"])
def test_greedy_replies_with_lora_dropout_repeat_and_match_the_eval_reply(monkeypatch, trained):
    import mlx_lm
    from mlx_lm.generate import generate_step
    from mlx_lm.models.llama import Model, ModelArgs
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from unsloth_zoo.mlx import loader

    mx.random.seed(0)
    model = Model(ModelArgs(model_type = "llama", hidden_size = 64, num_hidden_layers = 2, intermediate_size = 128,
                            num_attention_heads = 4, rms_norm_eps = 1e-5, vocab_size = 512))
    model.eval()
    linear_to_lora_layers(model, 2, {"rank": 8, "scale": 4.0, "dropout": 0.5})
    for name, module in model.named_modules():
        if name.endswith(("q_proj", "v_proj")):
            module.lora_b = mx.random.normal(module.lora_b.shape)
    model._tokenizer = types.SimpleNamespace(eos_token_ids = set())
    if trained:
        model.train()

    def stream(model, tokenizer, prompt, **kwargs):
        for token, _ in generate_step(mx.array(prompt), model, **kwargs):
            yield types.SimpleNamespace(token = token)

    monkeypatch.setattr(mlx_lm, "stream_generate", stream)
    reply = lambda: loader._mlx_generate(model, input_ids = [[1, 2, 3, 4]], max_new_tokens = 24).tolist()
    replies = [reply() for _ in range(3)]
    model.eval()
    assert replies == [reply()] * 3


@real_mlx_only
@metal_only
def test_warm_inference_leaves_no_shape_keyed_check_to_the_first_request(monkeypatch):
    from unsloth_zoo.mlx import inference
    from unsloth_zoo.mlx.loader import FastMLXModel

    verdicts = ("_ADD_NORM_VERDICTS", "_DECODE_STEP_VERDICTS")
    for name in verdicts:
        monkeypatch.setattr(inference, name, {})
    model, _ = FastMLXModel.from_pretrained(QWEN_VLM_MODEL)
    inference.warm_inference(model)
    warmed = {name: dict(getattr(inference, name)) for name in verdicts}
    assert all(warmed.values()), warmed
    model.generate(mx.arange(100, 137)[None], max_tokens = 3, do_sample = False)
    assert {name: getattr(inference, name) for name in verdicts} == warmed


def _packed_codes(codes, bits):   # MLX's layout: a little-endian bitstream of `bits`-wide codes
    import numpy as np
    stream = (codes[..., None].astype(np.uint8) >> np.arange(bits, dtype = np.uint8)) & 1
    packed = np.packbits(stream.reshape(*codes.shape[:-1], -1), axis = -1, bitorder = "little")
    return mx.array(np.ascontiguousarray(packed).view(np.uint32))


@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("groups", [17, 20])
@nax_only
def test_nax_int8_prefill_partial_is_exact(bits, group_size, groups):
    import numpy as np
    from unsloth_zoo.mlx import nax

    rng = np.random.default_rng(bits)
    E, N, K, G, span = 3, 320, groups * group_size, groups, min(group_size, 64)
    assert nax.int8_qmm_supported(N, K, group_size, bits, "affine") and nax.int8_prefill_expert_min_rows(E, bits)
    peaks = (np.arange(0, K, span)[:, None] + [0, 11, 22]).ravel()
    codes = rng.integers(0, 1 << bits, (E, N, K), dtype = np.uint8)
    s = rng.integers(1, 3, (E, N, G)).astype(np.float32)
    codes[..., peaks] = np.repeat(rng.integers(0, 4, (E, N, G)), len(peaks) // G, -1)
    b = -s * codes[..., ::group_size]
    a = np.zeros((131, K), np.float32)
    a[:, peaks] = 127
    off_peak = np.setdiff1d(np.arange(K), peaks)
    for row in a:
        row[rng.choice(off_peak, 2, replace = False)] = rng.choice([-1, 1], 2)
    a *= rng.choice([1, 2], (131, 1)) if bits == 8 else np.repeat(rng.choice([1, 2], (131, G)), group_size, -1)
    W = codes * np.repeat(s, group_size, -1) + np.repeat(b, group_size, -1)
    exact = np.einsum("mk,enk->emn", a.astype(np.float64), W.astype(np.float64)).astype(np.float32)
    a, s, b = (mx.array(v).astype(mx.bfloat16) for v in (a, s, b))
    w = _packed_codes(codes, bits)
    experts_1 = np.repeat([0, 2], [60, 71]).astype(np.uint32)
    experts_2, tokens = np.repeat([0, 2], [400, 648]).astype(np.uint32), rng.integers(0, 131, 1048).astype(np.uint32)
    with patch.object(nax, "_int8_qmm", wraps = nax._int8_qmm) as launch:
        dense = nax.int8_qmm(a, w[1], s[1], b[1], bits, fallback = False)
        gathered_1 = nax.int8_gather_qmm(a, w, s, b, mx.array(experts_1), bits, fallback = False)
        gathered_2 = nax.int8_gather_qmm(a, w, s, b, mx.array(experts_2), bits, mx.array(tokens), fallback = False)
    assert launch.call_count == 3 and dense is not None and gathered_1 is not None and gathered_2 is not None
    assert mx.array_equal(dense.view(mx.uint16), mx.array(exact[1]).astype(mx.bfloat16).view(mx.uint16)).item()
    assert mx.array_equal(gathered_1.view(mx.uint16), mx.array(exact[experts_1, np.arange(131)]).astype(mx.bfloat16).view(mx.uint16)).item()
    assert mx.array_equal(gathered_2.view(mx.uint16), mx.array(exact[experts_2, tokens]).astype(mx.bfloat16).view(mx.uint16)).item()
    x = mx.where(mx.arange(131)[:, None] == 70, mx.nan, a)
    y = nax.int8_qmm(x, w[0], s[0], b[0], bits)
    rows = mx.isnan(y).any(axis = 1)
    assert rows.tolist() == [i == 70 for i in range(131)]


@nax_only
def test_int8_activation_quads():
    import numpy as np
    from unsloth_zoo.mlx import nax

    rng = np.random.default_rng(94)
    codes = rng.integers(-126, 127, (3, 67, 64), dtype=np.int8)
    codes[:, :, -1] = -127
    scales = rng.choice([1, 2, 4, 8], codes.shape[:2])
    x = mx.array((codes * scales[:, :, None]).reshape(3, -1), mx.bfloat16)
    for bits in (4, 5):
        q, s, high, low, valid = nax._int8_quantize_activations(x, 64, bits, bounded=True)
        order = [0, 2, 4, 6, 1, 3, 5, 7] if bits == 4 else list(range(8))
        assert mx.all(valid).item() and np.array_equal(np.asarray(s), scales.T)
        assert np.array_equal(np.asarray(q).reshape(-1, 8), codes.reshape(-1, 8)[:, order])
        sums = high.astype(mx.float32) + low.astype(mx.float32)
        assert np.array_equal(np.asarray(sums), np.pad(codes.sum(-1) * scales, ((0, 0), (0, 13))))
    x[1, -1], x[2, 7 * 64 + 23] = mx.inf, mx.nan
    assert mx.all(nax._int8_quantize_activations(x, 64, 4)[-1], axis=1).tolist() == [True, False, False]


@nax_only
def test_nax_w8a8_checked_output_catches_overflow():
    from unsloth_zoo.mlx import nax

    w, s, b = mx.quantize(mx.ones((128, 256), mx.bfloat16) * 1e18, group_size = 64, bits = 8)
    ok_x = mx.ones((128, 256), mx.bfloat16)
    y_ok, (in_ok, out_ok) = nax._int8_qmm(ok_x, w, s, b, 64, 8, (2, 2), check_finite = True)
    assert bool(mx.all(in_ok).item()) and bool(mx.all(out_ok).item())
    ref = mx.quantized_matmul(ok_x, w, s, b, transpose = True, group_size = 64, bits = 8)
    assert mx.abs(y_ok.astype(mx.float32) - ref.astype(mx.float32)).max().item() <= 1e18
    ov_x = mx.where(mx.arange(128)[:, None] == 70, mx.array(1e20, mx.bfloat16), ok_x)
    _, (in_ov, out_ov) = nax._int8_qmm(ov_x, w, s, b, 64, 8, (2, 2), check_finite = True)
    assert bool(mx.all(in_ov).item()) and not bool(mx.all(out_ov).item())
    bad_x = mx.where(mx.arange(128)[:, None] == 70, mx.array(float("inf"), mx.bfloat16), ok_x)
    _, (in_bad, _) = nax._int8_qmm(bad_x, w, s, b, 64, 8, (2, 2), check_finite = True)
    assert not bool(mx.all(in_bad).item())


@nax_only
def test_nax_w8a8_rowwise_and_stage_a_cache(monkeypatch, tmp_path):
    from mlx_lm.models.switch_layers import SwitchGLU
    from unsloth_zoo.mlx import inference, nax
    for gs in (32, 64, 128):
        assert all(nax.int8_prefill_dense_min_rows(n, k, 8, gs) == 17 for n, k in ((512, 2048), (1024, 1024), (384, 4096)))
        xg = mx.random.normal((70, 256), key = mx.random.key(gs)).astype(mx.bfloat16)
        wg, sg, bg = mx.quantize(mx.random.normal((128, 256), key = mx.random.key(gs + 1)).astype(mx.bfloat16), group_size = gs, bits = 8)
        assert all(inference._nax_int8_qmm_matches_native(xg, wg, sg, bg, gs, 8, nax.int8_qmm(xg, wg, sg, bg, 8, fallback = False, rowwise = rw), None, rowwise = rw) for rw in (False, True))
    src = tmp_path / "m.py"; src.write_text("rowwise = True\n"); k0 = nax._source_probe_key("p", src); src.write_text("rowwise = False\n")
    assert nax._source_probe_key("p", src) != k0 and nax.INT8_QMM_PROBE_KEY == nax._source_probe_key("int8_qmm_v5", nax.__file__, inference.__file__) and all(nax.int8_prefill_dense_min_rows(*s) == 0 for s in ((512, 2048, 4, 64), (256, 2048, 8, 64), (512, 1024, 8, 64), (384, 2048, 8, 64), (2048, 512, 8, 64)))
    act_k, qmm_k = nax._w8a8_qmm_kernels(False, False)
    x, x2 = (mx.random.normal((70, 256), key = mx.random.key(k)).astype(mx.bfloat16) for k in (61, 64))
    (w1, s1, b1), (w2, s2, b2) = (mx.quantize(mx.random.normal((128, 256), key = mx.random.key(k)).astype(mx.bfloat16), group_size = 64, bits = 8) for k in (62, 63))
    y1 = nax.int8_qmm(x, w1, s1, b1, 8, fallback = False)
    assert nax.int8_qmm(x.astype(mx.float16), w1, s1.astype(mx.float16), b1.astype(mx.float16), 8, fallback = False, rowwise = True) is None and inference._nax_int8_qmm_matches_native(x, w1, s1, b1, 64, 8, y1, None) and not inference._nax_int8_qmm_matches_native(x, w1, s1, b1, 64, 8, y1 * 1.05, None)
    act_calls = []
    with monkeypatch.context() as mp:
        mp.setattr(nax, "_w8a8_qmm_kernels", lambda p = False, c = False: ((lambda *a, **kw: act_calls.append(1) or act_k(*a, **kw)), qmm_k))
        tok = nax._W8A8_ACT_CACHE.set([None])
        try: c1, c2, c3 = (nax.int8_qmm(xi, wi, si, bi, 8, fallback = False, act_cache_key = xi) for xi, wi, si, bi in ((x, w1, s1, b1), (x, w2, s2, b2), (x2, w1, s1, b1)))
        finally: nax._W8A8_ACT_CACHE.reset(tok)
    assert len(act_calls) == 2 and mx.array_equal(c1, y1).item() and inference._nax_int8_qmm_matches_native(x, w2, s2, b2, 64, 8, c2, None) and inference._nax_int8_qmm_matches_native(x2, w1, s1, b1, 64, 8, c3, None)
    p_src, p_narrow = _packed_pair(512, mx.bfloat16, False, 2048, 8); repack.prepare_repacked_int8(p_narrow, (p_src.weight, p_src.scales, p_src.biases))
    pair = nn.Module(); pair.narrow, pair.wide, pair.packed, pair.moe = nn.QuantizedLinear(2048, 512, bias = False, group_size = 64, bits = 8), nn.QuantizedLinear(2048, 1024, bias = False, group_size = 64, bits = 8), p_narrow, SwitchGLU(2048, 512, 8, bias = False)
    nn.quantize(pair.moe, group_size = 64, bits = 4); pair.set_dtype(mx.bfloat16); pair.eval()
    run_pair = lambda v, idx: (pair.narrow(v), pair.wide(v), pair.packed(v), pair.moe(v, idx))
    x_dec, idx_dec = mx.random.normal((32, 1, 2048), key = mx.random.key(65)).astype(mx.bfloat16), mx.random.randint(0, 8, (32, 1, 2), key = mx.random.key(67)).astype(mx.uint32)
    x_pre, idx_pre = mx.random.normal((1, 32, 2048), key = mx.random.key(66)).astype(mx.bfloat16), mx.random.randint(0, 8, (1, 32, 2), key = mx.random.key(68)).astype(mx.uint32)
    x_bat, ref_dec, a8_calls, real_low = mx.random.normal((8, 4, 2048), key = mx.random.key(69)).astype(mx.bfloat16), run_pair(x_dec, idx_dec), [], nax._int8_qmm
    with monkeypatch.context() as mp:
        mp.setattr(nax, "_int8_qmm", lambda *a, **kw: a8_calls.append(a[0].shape[0]) or real_low(*a, **kw))
        mp.setattr(nax, "nax_available", lambda: True); mp.setattr(nax, "kernel_probe_passed", lambda *a: True); mp.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
        with inference.fused_moe_gate_up(pair), inference.nax_quantized_linear(pair, int8_prefill = True):
            got_dec = run_pair(x_dec, idx_dec)
            assert vars(p_narrow).get("_unsloth_repacked_int8_ready") is not None and repack.repacked_prefill_qmm("int8", 64, record = False, bits = 8)(x_dec, pair.packed.repacked) is None and a8_calls == []
            got_bat = (pair.narrow(x_bat), pair.wide(x_bat), pair.packed(x_bat))
            assert a8_calls == [32, 32, 32] and (a8_calls.clear() or True)
            got_pre = run_pair(x_pre, idx_pre)
            assert len(a8_calls) >= 5
    assert all(mx.array_equal(a, b).item() for a, b in zip(got_dec, ref_dec)); mx.eval(*got_bat, *got_pre)


@nax_only
def test_nax_int8_prefill_unchunked_vlm_prompt_issues_a8(monkeypatch):
    from types import SimpleNamespace; from mlx_vlm.generate import ar; from mlx_vlm.models.gemma4.language import LanguageModel, TextConfig
    cfg = TextConfig(hidden_size = 256, intermediate_size = 512, num_hidden_layers = 2, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64, global_head_dim = 64, vocab_size = 64, hidden_size_per_layer_input = 0, num_kv_shared_layers = 0, layer_types = ["sliding_attention", "full_attention"])
    vlm = nn.Module(); vlm.language_model = LanguageModel(cfg); nn.quantize(vlm.language_model, group_size = 64, bits = 8); vlm.set_dtype(mx.bfloat16); vlm.eval()
    vlm.get_input_embeddings = lambda input_ids, *a, **kw: SimpleNamespace(inputs_embeds = vlm.language_model.model.embed_tokens(input_ids), to_dict = lambda: {})
    a8_calls, real_low = [], nax._int8_qmm
    with monkeypatch.context() as mp:
        mp.setattr(nax, "_int8_qmm", lambda *a, **kw: a8_calls.append(a[0].shape[0]) or real_low(*a, **kw))
        for k, v in (("nax_available", lambda: True), ("kernel_probe_passed", lambda *a: True), ("_INT8_PREFILL_MIN_N", 0), ("_INT8_PREFILL_MIN_K", 0)): mp.setattr(nax, k, v)
        mp.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
        with inference.nax_quantized_linear(vlm, int8_prefill = True):
            tokens = [int(t) for t, _ in ar.generate_step(mx.arange(32, dtype = mx.int32)[None], vlm, None, None, max_tokens = 2, temperature = 0.0, prefill_step_size = None)]
    assert len(tokens) == 2 and a8_calls and all(rows == 32 for rows in a8_calls)


@nax_only
def test_nax_qxa8_gather_swiglu_and_routing(monkeypatch):
    from mlx_lm.models.switch_layers import SwitchGLU
    from unsloth_zoo.mlx import inference, nax

    w, s, b = mx.quantize((mx.random.normal((4, 128, 256), key = mx.random.key(0)) * 0.05).astype(mx.bfloat16),
                          group_size = 64, bits = 4)
    x = mx.random.normal((131, 256), key = mx.random.key(1)).astype(mx.bfloat16)
    experts = mx.array([0] * 60 + [2] * 71, mx.uint32)
    tokens = mx.random.randint(0, 131, (131,), key = mx.random.key(2)).astype(mx.uint32)
    for bits, gs in ((2, 32), (3, 64), (4, 64), (5, 128), (6, 32), (8, 128)):
        wq, sq, bq = mx.quantize((mx.random.normal((4, 128, 256), key = mx.random.key(bits + gs)) * 0.05).astype(mx.bfloat16), group_size = gs, bits = bits)
        for sw in (False, True):
            got = nax.int8_gather_qmm(x, wq, sq, bq, experts, bits, tokens if sw else None, fallback = False, swiglu = sw)
            assert got.shape == (131, 64 if sw else 128) and got.dtype == mx.bfloat16 and inference._nax_int8_qmm_matches_native(x[tokens] if sw else x, wq, sq, bq, gs, bits, got, experts, swiglu = sw)
    got = nax.int8_gather_qmm(x, w, s, b, experts, 4, None, fallback = False, swiglu = True)
    assert not inference._nax_int8_qmm_matches_native(x, w, s, b, 64, 4, got * 1.05, experts, swiglu = True)
    w_big, s_big, b_big = mx.quantize((mx.random.normal((4, 128, 5184), key = mx.random.key(3)) * 0.02).astype(mx.bfloat16),
                                      group_size = 64, bits = 4)
    x_big = mx.random.normal((64, 5184), key = mx.random.key(4)).astype(mx.bfloat16)
    e_big = mx.array([0] * 30 + [2] * 34, mx.uint32)
    got_big = nax.int8_gather_qmm(x_big, w_big, s_big, b_big, e_big, 4, fallback = False, swiglu = True)
    assert inference._nax_int8_qmm_matches_native(x_big, w_big, s_big, b_big, 64, 4, got_big, e_big, swiglu = True)
    w_ov, s_ov, b_ov = mx.quantize(mx.ones((4, 128, 256), mx.bfloat16) * 1e15, group_size = 64, bits = 4)
    starts, tiles, row_tiles = nax._expert_tiles(e_big, 4, 64)
    _, (in_ok, out_ok) = nax._int8_qmm(mx.ones((64, 256), mx.bfloat16), w_ov, s_ov, b_ov, 64, 4, (1, 2),
                                       starts, tiles, row_tiles, check_finite = True, swiglu = True)
    assert bool(mx.all(in_ok).item()) and bool(mx.all(out_ok).item())
    _, (in_ov, out_ov) = nax._int8_qmm(mx.ones((64, 256), mx.bfloat16) * 1e5, w_ov, s_ov, b_ov, 64, 4, (1, 2),
                                       starts, tiles, row_tiles, check_finite = True, swiglu = True)
    assert bool(mx.all(in_ov).item()) and not bool(mx.all(out_ov).item())
    assert nax.int8_gather_beats_a16(2048, 512, 4, False) and not nax.int8_gather_beats_a16(1024, 512, 4, False)
    assert not nax.int8_gather_beats_a16(2048, 512, 5, False) and nax.int8_gather_beats_a16(2048, 512, 5, True)
    moe = SwitchGLU(256, 128, 8, bias = False)
    nn.quantize(moe, group_size = 64, bits = 4, class_predicate = lambda p, m: p in ("gate_proj", "up_proj"))
    nn.quantize(moe, group_size = 64, bits = 5, class_predicate = lambda p, m: p == "down_proj")
    moe.set_dtype(mx.bfloat16)
    moe.eval()
    calls = []
    real_int8 = nax.int8_gather_qmm
    monkeypatch.setattr(nax, "int8_gather_qmm", lambda *a, **kw: calls.append((a[4].shape[0], a[5], kw.get("swiglu", False))) or real_int8(*a, **kw))
    monkeypatch.setattr(nax, "nax_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *a: True)
    monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {4: (8, 8), 5: (8, 8)})
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
    x_m = mx.random.normal((1, 100, 256), key = mx.random.key(5)).astype(mx.bfloat16)
    idx_m = mx.random.randint(0, 8, (1, 100, 2), key = mx.random.key(6)).astype(mx.uint32)
    with inference.fused_moe_gate_up(moe), inference.nax_quantized_linear(moe, True):
        out = moe(x_m, idx_m); mx.eval(out)
        assert calls == [(200, 4, True)]
        real_a16 = nax.sorted_gather_qmm
        for patch_fn in (
            lambda mp: mp.setattr(inference, "_NAX_SORTED_GATHER_VERIFIED", {inference._nax_sorted_gather_key(8, 256, 128, 64, 5, mx.bfloat16, None, False, 200): False}),
            lambda mp: mp.setattr(nax, "_SORTED_GATHER_ROWS", {4: (4, 128), 5: (4, 10)}),
            lambda mp: (mp.setattr(inference, "_NAX_SORTED_GATHER_VERIFIED", {}), mp.setattr(nax, "sorted_gather_qmm", lambda *a: real_a16(*a) * 2)),
        ):
            calls.clear()
            with monkeypatch.context() as mp:
                patch_fn(mp); mx.eval(moe(x_m, idx_m))
            assert calls == [(200, 4, True), (200, 5, False)]
        # On a traced/undecided cold call, A16 must not be probed twice before falling back to stock.
        a16_bits = []
        with monkeypatch.context() as mp:
            mp.setattr(inference, "_NAX_SORTED_GATHER_VERIFIED", {}); mp.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
            mp.setattr(nax, "sorted_gather_qmm", lambda *a: a16_bits.append(a[5]) or real_a16(*a))
            out_traced = mx.compile(lambda v, idx: moe(v, idx))(x_m, idx_m); mx.eval(out_traced)
        assert a16_bits.count(5) == 1
    ref = moe(x_m, idx_m)
    assert mx.allclose(out, ref, rtol = 5e-2, atol = 5e-2).item() and mx.allclose(out_traced, ref, rtol = 1e-3, atol = 1e-3).item()


@nax_only
@pytest.mark.parametrize("case", ["dense_q4", "dense_w8a8", "swiglu_rowwise", "swiglu_groupwise"])
def test_nax_int8_fp16_stays_on_stock(case, monkeypatch, tmp_path):
    from unsloth_zoo.mlx import inference, nax

    x = mx.zeros((64, 128), mx.float16)
    if case in ("dense_q4", "dense_w8a8"):
        bits = 4 if case == "dense_q4" else 8
        a0, a1, w0, w1 = (32768.0, 32672.0, 1.0, 1.0) if bits == 4 else (1024.0, 1.0, 64.0, -128.0)
        c1 = 1 if bits == 4 else 64
        x = mx.where(mx.arange(128)[None] == 0, mx.array(a0, mx.float16), x)
        x = mx.where(mx.arange(128)[None] == c1, mx.array(a1, mx.float16), x)
        wf = mx.zeros((64, 128), mx.float16)
        wf = mx.where(mx.arange(128)[None] == 0, mx.array(w0, mx.float16), wf)
        wf = mx.where(mx.arange(128)[None] == c1, mx.array(w1, mx.float16), wf)
        w, s, b = mx.quantize(wf, group_size = 64, bits = bits)
        ref = mx.quantized_matmul(x, w, s, b, transpose = True, group_size = 64, bits = bits)
        key = ("dense", 64, 128, 64, bits, mx.float16)
        with monkeypatch.context() as mp:
            mp.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {key: True})
            tok = inference._INT8_PREFILL_CHECKS.set(True)
            try:
                assert inference._nax_verified_int8_qmm(key, x, w, s, b, 64, bits) is None
            finally:
                inference._INT8_PREFILL_CHECKS.reset(tok)
        assert nax._int8_qmm(x, w, s, b, 64, bits, (2, 2)) is None
        tile = repack._tile_view(matmul.lane_pack(w, s, b, 64, bits = bits), mx.float16, mx.float16, 64, bits)
        assert repack._repacked_int8_qmm(x, tile, 64, bits, record = False) is None
        assert nax.int8_qmm(x, w, s, b, bits, fallback = False) is None
        got = nax.int8_qmm(x, w, s, b, bits, fallback = True)
        fp16_m = nn.Module()
        fp16_m.p = nn.QuantizedLinear(1024, 1024, bias = False, group_size = 64, bits = bits)
        fp16_m.set_dtype(mx.float16)
        assert not inference.int8_prefill_available(fp16_m).available
        (tmp_path / "config.json").write_text(f'{{"quantization":{{"bits":{bits},"group_size":64}}}}')
        mx.save_safetensors(str(tmp_path / "model.safetensors"), {"p.weight": fp16_m.p["weight"], "p.scales": fp16_m.p["scales"]})
        if bits == 4:
            matmul.probe_lane_packed()
        assert not inference.int8_prefill_checkpoint_available(tmp_path).available
    else:
        a1, g1, u1 = (2.0, 0.0, -8.0) if case == "swiglu_rowwise" else (1.0, 1.0 / 256.0, -1.25)
        x = mx.where(mx.arange(128)[None] == 0, mx.array(1024.0, mx.float16), x)
        x = mx.where(mx.arange(128)[None] == 64, mx.array(a1, mx.float16), x)
        wg = mx.where(mx.arange(128)[None, None] == 0, mx.array(1.0 / 64.0, mx.float16),
                      mx.where(mx.arange(128)[None, None] == 64, mx.array(g1, mx.float16), mx.zeros((2, 64, 128), mx.float16)))
        wu = mx.where(mx.arange(128)[None, None] == 0, mx.array(4.0, mx.float16),
                      mx.where(mx.arange(128)[None, None] == 64, mx.array(u1, mx.float16), mx.zeros((2, 64, 128), mx.float16)))
        w, s, b = mx.quantize(mx.concatenate([wg, wu], axis = 1), group_size = 64, bits = 4)
        idx = mx.zeros((64,), mx.uint32)
        ref_gu = mx.gather_qmm(x[:, None, :], w, s, b, rhs_indices = idx,
                               transpose = True, group_size = 64, bits = 4, sorted_indices = True).squeeze(1)
        ref = nn.silu(ref_gu[:, :64]) * ref_gu[:, 64:]
        key = ("gather", 2, 128, 128, 64, 4, mx.float16, False, True)
        with monkeypatch.context() as mp:
            mp.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {key: True})
            tok = inference._INT8_PREFILL_CHECKS.set(True)
            try:
                assert inference._nax_verified_int8_qmm(key, x, w, s, b, 64, 4, idx, swiglu = True) is None
            finally:
                inference._INT8_PREFILL_CHECKS.reset(tok)
        assert nax.int8_gather_qmm(x, w, s, b, idx, 4, fallback = False, swiglu = True) is None
        got = nax.int8_gather_qmm(x, w, s, b, idx, 4, fallback = True, swiglu = True)
    assert bool(mx.all(mx.isfinite(got)).item()) and mx.array_equal(got, ref).item()


def _int8_prefill_dense_from_64_rows(monkeypatch):
    from unsloth_zoo.mlx import nax
    for name, value in (("_INT8_PREFILL_MIN_ROWS", 64), ("_INT8_PREFILL_MIN_N", 0), ("_INT8_PREFILL_MIN_K", 0)):
        monkeypatch.setattr(nax, name, value)


class _QuantizedMoE(nn.Module):
    def __init__(self):
        super().__init__()
        from mlx_lm.models.switch_layers import SwitchGLU
        self.proj = nn.QuantizedLinear(256, 320, bias = True, group_size = 64, bits = 8)
        self.small = nn.QuantizedLinear(256, 256, bias = False, group_size = 128, bits = 4)
        self.odd = nn.QuantizedLinear(256, 256, bias = False, group_size = 32, bits = 8, mode = "mxfp8")
        self.moe = SwitchGLU(256, 128, 8, bias = False)
        nn.quantize(self.moe, group_size = 64, bits = 8)
        self.set_dtype(mx.bfloat16)
        self.eval()

    def __call__(self, x, indices):
        return self.proj(x), self.small(x) + self.odd(x), self.moe(x, indices)


@nax_only
def test_nax_int8_prefill_routes_dense_and_expert_calls_from_their_row_minimum(monkeypatch):
    from unsloth_zoo.mlx import inference, nax
    from unsloth_zoo.mlx.generate import generation_mode

    model = _QuantizedMoE()
    calls = []
    for name in ("int8_qmm", "int8_gather_qmm"):
        kernel = getattr(nax, name)
        monkeypatch.setattr(nax, name, lambda *a, kernel = kernel, name = name, **kw: calls.append(
            ("gather" if "gather" in name else "dense", a[0].shape[0], a[1].shape[-2])) or kernel(*a, **kw))
    monkeypatch.setattr(nax, "nax_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    _int8_prefill_dense_from_64_rows(monkeypatch)
    monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {8: (20, 30)})
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})

    def run(rows, top = 2):
        calls.clear()
        x = mx.random.normal((1, rows, 256), key = mx.random.key(rows)).astype(mx.bfloat16)
        indices = mx.random.randint(0, 8, (1, rows, top), key = mx.random.key(rows + 1)).astype(mx.uint32)
        return model(x, indices)

    natives = {rows: run(rows) for rows in (1, 20, 64, 100, 128)}
    monkeypatch.delenv("UNSLOTH_MLX_INT8_PREFILL", raising = False)
    with generation_mode(model):   # off by default: bitwise stock
        assert all(mx.array_equal(a, b).item() for a, b in zip(run(100), natives[100])) and not calls
    monkeypatch.setenv("UNSLOTH_MLX_INT8_PREFILL", "1")
    with inference.nax_quantized_linear(model, False), inference.nax_quantized_linear(model, True), \
            inference.nax_quantized_linear(model):   # the outermost scope decides
        assert all(mx.array_equal(a, b).item() for a, b in zip(run(100), natives[100])) and not calls
    monkeypatch.delenv("UNSLOTH_MLX_INT8_PREFILL")
    for scope, packed in ((inference.nax_quantized_linear, False), (generation_mode, True)):
        with scope(model, True):   # alone, and with the gate and up projections packed into one gathered call
            assert not type(model.odd).__name__.startswith("_NaxGather")
            assert type(model.moe.down_proj).__name__.startswith("_NaxGather")
            assert (type(model.moe).__name__ != "SwitchGLU") is packed
            for rows, native in natives.items():
                routed = run(rows)
                # Dense routes from 64 rows; 2*rows expert rows route from 30 per expert, or 20 when packed.
                T = 2 * rows
                down = [("gather", T, 256)] * (T >= 240)
                unpacked = [("gather", T, 128)] * 2 * (T >= 240)
                experts = ([("gather", rows, 256)] * (T >= 160) if packed else unpacked) + down
                assert calls == [("dense", rows, 320), ("dense", rows, 256)] * (rows >= 64) + experts
                for a, b in zip(routed, native):
                    assert mx.allclose(a, b, rtol = 5e-2, atol = 5e-2).item()
            model.train()
            run(100)
            assert not calls
            model.eval()
    assert type(model.moe.down_proj).__name__ == "QuantizedSwitchLinear" and type(model.proj) is nn.QuantizedLinear
    assert "_unsloth_nax_int8_prefill_rows" not in model.proj.__dict__
    assert "_unsloth_nax_int8_prefill" not in model.moe.up_proj.__dict__
    verified = inference._NAX_INT8_QMM_VERIFIED
    assert sorted(key[0] for key in verified) == ["dense", "dense", "gather", "gather", "gather"]
    assert all(inference._NAX_INT8_QMM_VERIFIED.values())


@nax_only
def test_nax_int8_prefill_packs_moe_gate_and_up_in_either_scope_order(monkeypatch):
    import contextlib
    from unsloth_zoo.mlx import inference, nax

    model = _QuantizedMoE()
    calls = []
    kernel = nax.int8_gather_qmm
    monkeypatch.setattr(nax, "int8_gather_qmm", lambda *a, **kw: calls.append(a[0].shape[0]) or kernel(*a, **kw))
    monkeypatch.setattr(nax, "nax_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    # Per-token rows only: the gate and up projections route once packed.
    monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {8: (20, 0)})
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
    x = mx.random.normal((1, 100, 256), key = mx.random.key(0)).astype(mx.bfloat16)
    indices = mx.random.randint(0, 8, (1, 100, 2), key = mx.random.key(1)).astype(mx.uint32)
    int8 = lambda m: inference.nax_quantized_linear(m, True)
    with int8(model):   # swapped ahead of a pack, but unpacked calls stay native
        assert type(model.moe.gate_proj).__name__.startswith("_NaxGather")
        mx.eval(model.moe(x, indices))
        assert not calls
    outputs = []
    for scopes in ((inference.fused_moe_gate_up, int8), (int8, inference.fused_moe_gate_up)):
        calls.clear()
        with contextlib.ExitStack() as stack:
            for scope in scopes:
                stack.enter_context(scope(model))
            assert type(model.moe).__name__.startswith("_FusedMoEGateUp")
            outputs.append(model.moe(x, indices))
        assert calls == [100]   # one packed call over the tokens, quantized once each
        assert type(model.moe).__name__ == "SwitchGLU" and "_unsloth_moe_gate_up" not in model.moe.__dict__
        assert all(type(p).__name__ == "QuantizedSwitchLinear" and "_unsloth_nax_int8_prefill" not in p.__dict__
                   for p in (model.moe.gate_proj, model.moe.up_proj, model.moe.down_proj))
    assert mx.array_equal(*outputs).item()


def _int8_launches(monkeypatch):
    from unsloth_zoo.mlx import inference, nax
    launches, kernel = [], nax._int8_qmm
    monkeypatch.setattr(nax, "_int8_qmm", lambda *a, **kw: launches.append(a[0].shape[0]) or kernel(*a, **kw))
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
    return launches


def _int8_batch_run(monkeypatch, launches, model, tokenizer, length, max_tokens, int8, **defaults):
    """Token ids of 32 rows generated together, and the int8 launches they took."""
    from unsloth_zoo.mlx.generate import GenerationDefaults, GenerationRequest, generate_batch
    monkeypatch.setenv("UNSLOTH_MLX_INT8_PREFILL", "1" if int8 else "0")
    launches.clear()
    requests = [GenerationRequest(prompt_token_ids = [(7 * row + i) % 1900 + 100 for i in range(length)]) for row in range(32)]
    results = generate_batch(model, tokenizer, requests, defaults = GenerationDefaults(
        max_tokens = max_tokens, prefill_batch_size = 32, completion_batch_size = 32, stop_token_ids = (),
        token_ids_only = True, **defaults))
    return [result.token_ids for result in results], len(launches)


def _int8_text_model(kind):
    from mlx_lm import load
    from mlx_lm.models import llama, mixtral

    shape = dict(hidden_size = 1024, num_hidden_layers = 2, intermediate_size = 2048, num_attention_heads = 8,
                 num_key_value_heads = 8, rms_norm_eps = 1e-5, vocab_size = 2048)
    mx.random.seed(0)
    if kind == "dense":
        model = llama.Model(llama.ModelArgs(model_type = "llama", **shape))
    else:
        model = mixtral.Model(mixtral.ModelArgs(model_type = "mixtral", num_local_experts = 8, num_experts_per_tok = 2, **shape))
    nn.quantize(model, group_size = 64, bits = 4)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    mx.random.seed(time.time_ns())
    return model.eval(), load(MODEL)[1]


def _one_token_chunk_step(rows = 32):
    from unsloth_zoo.mlx import generate
    # mlx-vlm splits the step over the rows from 0.7.12; before, a chunk is the step.
    return rows if hasattr(generate._resolve_vlm_batch_module().BatchGenerator, "_prefill_chunk_size") else 1


def _int8_batch_checks(monkeypatch, model, tokenizer, short, short_step = None, **defaults):
    launches = _int8_launches(monkeypatch)
    run = functools.partial(_int8_batch_run, monkeypatch, launches, model, tokenizer)
    shorts = functools.partial(run, short, 6, **(defaults if short_step is None else {**defaults, "prefill_step_size": short_step}))
    tokens, launched = shorts(True)
    assert launched == 0 and tokens == shorts(False)[0]
    run = functools.partial(run, **defaults)
    run(40, 2, True)   # warm-up: the first int8 call of each shape also checks the kernel
    assert run(40, 2, True)[1] == run(40, 6, True)[1] > 0


@nax_only
@pytest.mark.parametrize("kind", ["dense", "moe", "packed_moe"])
def test_int8_prefill_skips_one_token_forwards_of_batched_text_generation(kind, monkeypatch):
    from unsloth_zoo.mlx import inference

    model, tokenizer = _int8_text_model(kind)
    if kind == "moe":
        monkeypatch.setattr(inference, "INFERENCE_SCOPES", [
            scope for scope in inference.INFERENCE_SCOPES if scope.enter is not inference.fused_moe_gate_up])
    _int8_batch_checks(monkeypatch, model, tokenizer, 2)


@nax_only
@pytest.mark.parametrize("vlm", [False, True])
def test_int8_prefill_skips_one_token_forwards_after_another_stream_closes(vlm, monkeypatch):
    from mlx_vlm import load
    from unsloth_zoo.mlx import generate
    from unsloth_zoo.mlx.generate import BatchStream, GenerationDefaults, GenerationRequest

    step = {}
    if vlm:
        model, tokenizer = load(QWEN_VLM_4BIT_MODEL)
        model._is_vlm_model = True
        public, current = generate._row_prefill_seam()
        monkeypatch.setattr(public, "PromptProcessingBatch", getattr(current, "_unsloth_row_prefill_base", current))
        step = dict(prefill_step_size = _one_token_chunk_step())
    else:
        model, tokenizer = _int8_text_model("dense")
    launches = _int8_launches(monkeypatch)
    monkeypatch.setenv("UNSLOTH_MLX_INT8_PREFILL", "1")
    defaults = GenerationDefaults(max_tokens = 6, prefill_batch_size = 32, completion_batch_size = 32, stop_token_ids = (), **step)

    def serve(stream, rows):
        for row in range(rows):
            stream.add(GenerationRequest(prompt_token_ids = [(7 * row + i) % 1900 + 100 for i in range(2)]))
        done = 0
        while done < rows:
            done += sum(event.result is not None for event in stream.step())

    first, second = BatchStream(model, tokenizer, defaults = defaults), BatchStream(model, tokenizer, defaults = defaults)
    first.close()
    with second:
        serve(second, 32)
    assert not launches


@nax_only
@pytest.mark.parametrize("chunked", [False, True])
def test_int8_prefill_keeps_vlm_prompts_and_skips_one_token_forwards(chunked, monkeypatch):
    from mlx_vlm import load
    from unsloth_zoo.mlx import generate
    model, processor = load(QWEN_VLM_4BIT_MODEL)
    model._is_vlm_model = True
    if chunked:
        _int8_batch_checks(monkeypatch, model, processor, 2, _one_token_chunk_step(), prefill_step_size = 512)
    else:
        monkeypatch.setattr(generate._resolve_vlm_batch_module(), "_chunked_prefill_enabled", lambda *a, **k: False)
        _int8_batch_checks(monkeypatch, model, processor, 1)


@nax_only
def test_nax_int8_prefill_checks_each_group_size_apart(monkeypatch):
    from mlx_lm.models.switch_layers import SwitchGLU
    from unsloth_zoo.mlx import inference, nax
    from unsloth_zoo.mlx.generate import generation_mode

    class Pairs(nn.Module):   # projections that differ only in group size
        def __init__(self):
            super().__init__()
            self.dense = [nn.QuantizedLinear(256, 256, bias = False, group_size = g, bits = 4) for g in (64, 128)]
            self.moe = [SwitchGLU(256, 128, 8, bias = False) for _ in range(2)]
            for moe, group_size in zip(self.moe, (64, 128)):
                nn.quantize(moe, group_size = group_size, bits = 8)
            self.set_dtype(mx.bfloat16)
            self.eval()

        def __call__(self, x, indices):
            return [layer(x) for layer in self.dense] + [moe(x, indices) for moe in self.moe]

    monkeypatch.setattr(nax, "nax_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    _int8_prefill_dense_from_64_rows(monkeypatch)
    monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {8: (20, 30)})
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
    model = Pairs()
    x = mx.random.normal((1, 128, 256), key = mx.random.key(0)).astype(mx.bfloat16)
    indices = mx.random.randint(0, 8, (1, 128, 2), key = mx.random.key(1)).astype(mx.uint32)
    with generation_mode(model, True):
        mx.eval(model(x, indices))
    # Each kernel variant gets its own first-use check: two dense, and a packed gate/up and a down per MoE.
    assert sorted(key[0] for key in inference._NAX_INT8_QMM_VERIFIED) == ["dense"] * 2 + ["gather"] * 4
    assert all(inference._NAX_INT8_QMM_VERIFIED.values())


@nax_only
def test_nax_int8_prefill_first_use_check_rejects_a_wrong_kernel(monkeypatch):
    from unsloth_zoo.mlx import inference, nax

    model = _QuantizedMoE()
    kernel = nax.int8_qmm
    monkeypatch.setattr(nax, "int8_qmm", lambda *args, **kw: kernel(*args, **kw) * 1.05)
    monkeypatch.setattr(nax, "nax_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    _int8_prefill_dense_from_64_rows(monkeypatch)
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
    x = mx.random.normal((96, 256), key = mx.random.key(3)).astype(mx.bfloat16)
    native = model.proj(x)
    with inference.nax_quantized_linear(model, int8_prefill = True):
        assert mx.array_equal(model.proj(x), native).item()
    assert list(inference._NAX_INT8_QMM_VERIFIED.values()) == [False]


@nax_only
def test_nax_int8_prefill_first_use_check_accepts_all_zero_rows():
    import itertools
    from unsloth_zoo.mlx import inference, nax

    # mx.quantize stores an all-zero row as codes 0, biases 0 and a tiny scale.
    w = mx.random.normal((256, 512), key = mx.random.key(0)) * 0.05
    w = mx.where(mx.arange(256)[:, None] % 7 == 0, 0.0, w).astype(mx.bfloat16)
    x = mx.random.normal((200, 512), key = mx.random.key(1)).astype(mx.bfloat16)
    for bits, group_size in itertools.product((2, 3, 4, 5, 6, 8), (32, 64, 128)):
        wq, s, b = mx.quantize(w, group_size = group_size, bits = bits)
        routed = nax.int8_qmm(x, wq, s, b, bits)
        assert inference._nax_int8_qmm_matches_native(x, wq, s, b, group_size, bits, routed, None)
        assert not inference._nax_int8_qmm_matches_native(x, wq, s, b, group_size, bits, routed * 1.05, None)
    # The allowance for those rows stays small enough to reject a 5% error on deeper bf16 rows, while fp16 is rejected.
    x = mx.random.normal((160, 3072), key = mx.random.key(1)).astype(mx.bfloat16)
    wq, s, b = mx.quantize((mx.random.normal((1024, 3072), key = mx.random.key(2)) * 0.03).astype(mx.bfloat16),
                           group_size = 64, bits = 4)
    routed = nax.int8_qmm(x, wq, s, b, 4)
    assert inference._nax_int8_qmm_matches_native(x, wq, s, b, 64, 4, routed, None)
    assert not inference._nax_int8_qmm_matches_native(x, wq, s, b, 64, 4, routed * 1.05, None)
    assert not inference._nax_int8_qmm_matches_native(x.astype(mx.float16), wq, s.astype(mx.float16), b.astype(mx.float16), 64, 4, routed.astype(mx.float16), None)


@nax_only
def test_nax_int8_prefill_differentiates_through_the_stock_op(monkeypatch):
    from unsloth_zoo.mlx import inference, nax
    from mlx.utils import tree_flatten

    model = _QuantizedMoE()
    calls = []
    kernel = nax._int8_qmm
    monkeypatch.setattr(nax, "_int8_qmm", lambda *args: calls.append(args[1].ndim) or kernel(*args))
    monkeypatch.setattr(nax, "nax_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    _int8_prefill_dense_from_64_rows(monkeypatch)
    monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {8: (20, 20)})
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
    x = mx.random.normal((1, 100, 256), key = mx.random.key(5)).astype(mx.bfloat16)
    indices = mx.random.randint(0, 8, (1, 100, 2), key = mx.random.key(6)).astype(mx.uint32)
    model.proj.unfreeze(keys = ["scales", "biases"], recurse = False)
    weight = mx.random.normal((1, 100, 320), key = mx.random.key(7))   # a non-uniform cotangent
    loss = lambda x: (model.proj(x).astype(mx.float32) * weight).sum()
    dense = lambda x: {"x": mx.grad(loss)(x), **dict(tree_flatten(nn.value_and_grad(model.proj, loss)(x)[1]))}
    moe = mx.grad(lambda x: model.moe(x, indices).astype(mx.float32).sum())
    native_dense, native_moe = dense(x), moe(x)
    state = tree_flatten(model.parameters())
    with inference.nax_quantized_linear(model, int8_prefill = True):
        model(x, indices)
        calls.clear()
        routed_dense = dense(x)
        routed_moe = mx.compile(moe, inputs = model.state, outputs = model.state)(x)
    assert 2 in calls and 3 in calls
    # The dense gradients never read the forward output, so they match stock bitwise.
    assert sorted(routed_dense) == sorted(native_dense) == ["biases", "scales", "x"]
    assert all(mx.array_equal(routed_dense[k], native_dense[k]).item() for k in native_dense)
    assert mx.allclose(routed_moe, native_moe, rtol = 5e-2, atol = 5e-2).item()
    w, s, b = (model.moe.up_proj[name] for name in ("weight", "scales", "biases"))
    rows = mx.sort(indices.reshape(-1))
    tokens = mx.random.randint(0, 100, (200,), key = mx.random.key(8)).astype(mx.uint32)
    token_loss = lambda f: mx.grad(lambda x: (f(x).astype(mx.float32) * mx.arange(128)).sum())(x[0])
    mapped = token_loss(lambda x: nax.int8_gather_qmm(x, w, s, b, rows, 8, tokens))
    stock = token_loss(lambda x: mx.gather_qmm(x[tokens][:, None], w, s, b, rhs_indices = rows, transpose = True,
                                               bits = 8, sorted_indices = True)[:, 0])
    assert mx.allclose(mapped, stock, rtol = 1e-2, atol = 1.0).item()   # bf16 scatter-adds in either order
    after = tree_flatten(model.parameters())
    assert [k for k, _ in after] == [k for k, _ in state]
    assert all(mx.array_equal(a, b).item() for (_, a), (_, b) in zip(after, state))


@nax_only
def test_nax_sorted_gather_reproduces_stock_bitwise():
    from unsloth_zoo.mlx import nax

    nax.probe_sorted_gather_qmm()


# Builds mlx_vlm's own SwiGLU and checks its source bindings: the torch simulation has neither.
@real_mlx_only
def test_is_plain_swiglu_admits_stock_switch_layers(monkeypatch):
    from mlx_vlm.models import switch_layers
    from unsloth_zoo.mlx import inference as inf

    SwiGLU = switch_layers.SwiGLU
    stock = SwiGLU()
    assert inf._is_plain_swiglu(stock)
    limited = SwiGLU()
    limited.limit = 7.0
    assert not inf._is_plain_swiglu(limited)
    def __call__(self, x, g):
        return x + g
    custom = type("SwiGLU", (SwiGLU,), {"__module__": SwiGLU.__module__, "__call__": __call__})()
    assert not inf._is_plain_swiglu(custom)
    inst = SwiGLU()
    inst.__call__ = __call__
    assert not inf._is_plain_swiglu(inst)
    monkeypatch.setattr(SwiGLU, "__call__", __call__)
    assert not inf._is_plain_swiglu(stock)
    monkeypatch.undo()
    monkeypatch.setattr(switch_layers, "swiglu", lambda g, x: x)
    assert not inf._is_plain_swiglu(stock)


@nax_only
@pytest.mark.parametrize("bits, group_size, N, K", [
    (2, 32, 96, 256), (3, 64, 128, 256), (4, 128, 128, 256),
    (4, 64, 65, 256), (5, 64, 100, 256), (6, 32, 96, 192), (8, 128, 192, 256), (4, 64, 128, 2048), (8, 32, 100, 2048),
])
def test_nax_sorted_gather_5bit_and_swiglu_epilogue_bitwise(bits, group_size, N, K):
    from unsloth_zoo.mlx import nax

    assert not nax.sorted_gather_qmm_supported(96, 288, 32, 2, "affine")
    for bad_k in (32, 288):
        bw, bs, bb = mx.quantize(mx.zeros((2, 64, bad_k), mx.bfloat16), group_size = 32, bits = 4)
        with pytest.raises(ValueError):
            nax.sorted_gather_qmm(mx.zeros((8, bad_k), mx.bfloat16), bw, bs, bb, mx.zeros((8,), mx.uint32), 4)
    for dtype in (mx.bfloat16, mx.float16):
        counts = [70, 0, 5, 33, 64, 17, 11, 400]
        indices = mx.array([e for e, c in enumerate(counts) for _ in range(c)], mx.uint32)
        M = indices.shape[0]
        tokens = mx.random.randint(0, M, (M,), key = mx.random.key(7)).astype(mx.uint32)
        w = (mx.random.normal((len(counts), N, K), key = mx.random.key(bits + group_size)) * 0.05).astype(dtype)
        wq, s, b = mx.quantize(w, group_size = group_size, bits = bits)
        x = mx.random.normal((M, K), key = mx.random.key(bits + 1)).astype(dtype)
        got = nax.sorted_gather_qmm(x, wq, s, b, indices, bits, tokens)
        native = mx.gather_qmm(x[tokens][:, None], wq, s, b, rhs_indices = indices, transpose = True,
                               group_size = group_size, bits = bits, sorted_indices = True)[:, 0]
        assert mx.array_equal(got.view(mx.uint16), native.view(mx.uint16)).item()
        if N % 2 == 0:
            got_act = nax.sorted_gather_qmm(x, wq, s, b, indices, bits, tokens, True)
            gate, up = mx.split(native, 2, axis = -1)
            native_act = (gate * mx.sigmoid(gate)) * up
            assert mx.array_equal(got_act.view(mx.uint16), native_act.view(mx.uint16)).item()


@nax_only
def test_nax_sorted_gather_routes_sorted_expert_calls_in_its_row_range(monkeypatch):
    from unsloth_zoo.mlx import inference, nax
    from unsloth_zoo.mlx.generate import generation_mode

    model = _QuantizedMoE()
    calls = []
    kernel = nax.sorted_gather_qmm
    monkeypatch.setattr(nax, "sorted_gather_qmm", lambda *a: calls.append(
        (a[0].shape[0], a[1].shape[1], len(a) > 6 and a[6] is not None)) or kernel(*a))
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    monkeypatch.setattr(nax, "_SORTED_GATHER_ROWS", {8: (16, 100)})
    monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {8: (20, 30)})
    monkeypatch.setattr(inference, "_NAX_SORTED_GATHER_VERIFIED", {})
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})

    def run(rows):
        calls.clear()
        x = mx.random.normal((1, rows, 256), key = mx.random.key(rows)).astype(mx.bfloat16)
        indices = mx.random.randint(0, 8, (1, rows, 2), key = mx.random.key(rows + 1)).astype(mx.uint32)
        return model.moe(x, indices)

    natives = {rows: run(rows) for rows in (40, 100, 600)}
    packed, down = (100, 256, True), (200, 256, False)
    for scope, expected in ((generation_mode, [packed, down]),
                            (inference.nax_quantized_linear, [(200, 128, False)] * 2 + [down])):
        with scope(model):
            assert type(model.moe.down_proj).__name__.startswith("_NaxGather")
            for rows, native in natives.items():
                assert mx.array_equal(run(rows), native).item()
                assert calls == (expected if rows == 100 else [])
            model.train()
            run(100)
            assert not calls
            model.eval()
        assert type(model.moe.down_proj).__name__ == "QuantizedSwitchLinear"
        assert "_unsloth_nax_sorted_gather" not in model.moe.down_proj.__dict__
    assert len(inference._NAX_SORTED_GATHER_VERIFIED) == 3 and all(inference._NAX_SORTED_GATHER_VERIFIED.values())
    with generation_mode(model, True):
        monkeypatch.setattr(nax, "_INT8_PREFILL_MIN_N", 0)
        run(100)
        assert calls == [down]
        monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {8: (20, 20)})
        run(100)
        assert not calls
    monkeypatch.setenv("UNSLOTH_MLX_NAX_SORTED_GATHER", "0")
    with generation_mode(model):
        assert mx.array_equal(run(100), natives[100]).item() and not calls


@nax_only
def test_nax_sorted_gather_first_use_check_rejects_a_wrong_kernel(monkeypatch):
    from unsloth_zoo.mlx import inference, nax

    model = _QuantizedMoE()
    kernel = nax.sorted_gather_qmm
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    monkeypatch.setattr(inference, "_NAX_SORTED_GATHER_VERIFIED", {})
    x = mx.random.normal((1, 100, 256), key = mx.random.key(0)).astype(mx.bfloat16)
    indices = mx.random.randint(0, 8, (1, 100, 2), key = mx.random.key(1)).astype(mx.uint32)
    native = model.moe(x, indices)
    with inference.nax_quantized_linear(model):
        assert mx.array_equal(model.moe(x, indices), native).item()
        # A verdict for the 64-row tile does not vouch for the 96-row one.
        monkeypatch.setattr(nax, "_sorted_gather_tile_rows", lambda *args: nax._SORTED_GATHER_TALL_TILE)
        monkeypatch.setattr(nax, "sorted_gather_qmm", lambda *a: kernel(*a) * (1 + 2.0 ** -7))
        assert mx.array_equal(model.moe(x, indices), native).item()
    assert sorted(inference._NAX_SORTED_GATHER_VERIFIED.values()) == [False] * 2 + [True] * 2


@metal_only
def test_nax_sorted_gather_stays_off_unmeasured_widths(monkeypatch):
    from unsloth_zoo.mlx import inference, nax

    model = _QuantizedMoE()
    monkeypatch.setattr(nax, "nax_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    for generation in (17, 18):
        monkeypatch.setattr(nax, "_gpu_generation", lambda: generation)
        assert nax.sorted_gather_row_range(256, 8) == (1024, 32768) and nax.sorted_gather_row_range(2, 4) == (16, 256)
    assert nax.sorted_gather_row_range(256, 7) == (1024, -256)
    for b in (2, 3, 4, 5, 6, 8):
        assert nax.sorted_gather_row_range(256, b) == (1024, 32768)
    assert nax.sorted_gather_row_range(512, 8) == (2048, 32768)
    tall, short = nax._SORTED_GATHER_TALL_TILE, nax._SORTED_GATHER_TILE
    assert nax._sorted_gather_tile_rows(2048, 64 * 8, 8) == tall and nax._sorted_gather_tile_rows(4096, 10 ** 4, 8) == tall
    assert nax._sorted_gather_tile_rows(2048, 64 * 8 - 1, 8) == short and nax._sorted_gather_tile_rows(1024, 10 ** 4, 8) == short
    for shape in ((1024, 2048, 64, 8, "affine"), (2048, 512, 64, 5, "affine"),
                  (1056, 2048, 64, 8, "affine"), (1024, 2048, 64, 6, "affine")):
        assert nax.sorted_gather_qmm_supported(*shape)
    for shape in ((1024, 2080, 32, 8, "affine"), (1024, 2080, 64, 8, "affine"), (1024, 2048, 16, 4, "affine"),
                  (1024, 2048, 64, 7, "affine"), (1024, 2048, 32, 4, "mxfp4")):
        assert not nax.sorted_gather_qmm_supported(*shape)
    monkeypatch.setattr(nax, "_SORTED_GATHER_ROWS", {4: (4, 128)})
    with inference.nax_quantized_linear(model):
        assert type(model.moe.down_proj).__name__ == "QuantizedSwitchLinear"


@metal_only
def test_nax_int8_prefill_probes_gate_their_own_route(monkeypatch):
    from unsloth_zoo.mlx import inference, nax

    def probe_kernel(group_size, bits, _gather, _int8 = True, swiglu = False):
        return lambda x, w, scales, biases, *indices: (
            nax._stock_qmm(x, w, scales, biases, group_size, bits, *indices, swiglu = swiglu) * (2.0 if bad_num and (len(indices), swiglu) == rejected else 1.0),
            (mx.array(bad_num or (len(indices), swiglu) != rejected),))
    for bad_num in (False, True):
        for rejected in ((0, False), (1, False), (2, False), (2, True)):
            with patch.object(nax, "_differentiable_qmm", probe_kernel), pytest.raises(AssertionError, match = None if bad_num else "launch declined"):
                nax.probe_int8_qmm()

    model = _QuantizedMoE()
    monkeypatch.setattr(nax, "nax_available", lambda: True)
    monkeypatch.setattr(nax, "_gpu_generation", lambda: 17)
    _int8_prefill_dense_from_64_rows(monkeypatch)
    monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {8: (20, 20)})
    for failed in (nax.INT8_QMM_PROBE_KEY, nax.SORTED_GATHER_PROBE_KEY):
        monkeypatch.setattr(nax, "kernel_probe_passed", lambda key, *args: key != failed)
        with inference.nax_quantized_linear(model, True):
            # Stock serves small rows on NAX, so a linear without int8 prefill stays native.
            assert (type(model.proj) is nn.QuantizedLinear) is (failed == nax.INT8_QMM_PROBE_KEY)
            assert (("_unsloth_nax_int8_prefill" in model.moe.down_proj.__dict__)
                    is (failed != nax.INT8_QMM_PROBE_KEY))
            assert (("_unsloth_nax_sorted_gather" in model.moe.down_proj.__dict__)
                    is (failed != nax.SORTED_GATHER_PROBE_KEY))


@metal_only
def test_nax_int8_prefill_available_reports_what_the_route_takes(monkeypatch):
    from unsloth_zoo.mlx import inference, nax
    from unsloth_zoo.mlx.generate import generation_mode

    model = _QuantizedMoE()
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)
    assert inference.int8_prefill_available(model) == (False, "nax_unavailable", 0)
    monkeypatch.setattr(nax, "nax_available", lambda: True)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {})
    status = inference.int8_prefill_available(model)   # linears too small, and no expert threshold
    assert status == (False, "no_eligible_projections", 0) and not status
    _int8_prefill_dense_from_64_rows(monkeypatch)
    monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {8: (20, 20)})

    def routed(model):
        with generation_mode(model, True):
            assert inference.int8_prefill_available(model) == status
            return sum("_unsloth_nax_int8_prefill_rows" in m.__dict__ or "_unsloth_nax_int8_prefill" in m.__dict__
                       for _, m in model.named_modules())

    model.train()   # a model loaded for training is reported as it would generate
    status = inference.int8_prefill_available(model)
    with inference.nax_quantized_linear(model, True):   # while a scope entered in training swaps nothing
        assert not any("_unsloth_nax_int8_prefill_rows" in m.__dict__ or "_unsloth_nax_int8_prefill" in m.__dict__
                       for _, m in model.named_modules())
    model.eval()
    assert status == (True, "", 5) and status and routed(model) == 5   # two dense linears and three experts
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda key, *args: key != nax.INT8_QMM_PROBE_KEY)
    assert inference.int8_prefill_available(model) == (False, "probe_failed", 5)
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    # Per-token calls only: the gate and up qualify packed, the down projection never.
    monkeypatch.setattr(nax, "_INT8_PREFILL_EXPERT_ROWS", {8: (20, 0)})
    status = inference.int8_prefill_available(model)
    assert status == (True, "", 4) and routed(model) == 4
    trainable = _QuantizedMoE()   # a projection with trainable parameters never packs
    trainable.moe.gate_proj.unfreeze(keys = ["scales"], recurse = False)
    status = inference.int8_prefill_available(trainable)
    assert status == (True, "", 2) and routed(trainable) == 2
    custom = _QuantizedMoE()   # nor does a custom callable projection, which must not break generation
    gate = custom.moe.gate_proj
    custom.moe.gate_proj = lambda x, indices, sorted_indices = False: gate(x, indices, sorted_indices)
    custom.floats = [nn.Linear(256, 256), nn.Embedding(128, 256)]   # unquantized layers are skipped
    status = inference.int8_prefill_available(custom)
    assert status == (True, "", 2) and routed(custom) == 2
    mixed = _QuantizedMoE()   # gate and up quantized differently never pack
    up = mixed.moe.up_proj
    w = mx.dequantize(up.weight, up.scales, up.biases, group_size = 64, bits = 8)
    up.weight, up.scales, up.biases = mx.quantize(w, group_size = 64, bits = 4)
    up.bits = 4
    status = inference.int8_prefill_available(mixed)
    assert status == (True, "", 2) and routed(mixed) == 2
    model.proj.scales = model.proj.scales.astype(mx.float32)   # the kernel takes 16-bit scales only
    status = inference.int8_prefill_available(model)
    assert status == (True, "", 3) and routed(model) == 3
    call = nn.QuantizedLinear.__call__   # a rebound linear call is left to its owner
    monkeypatch.setattr(nn.QuantizedLinear, "__call__", lambda self, x: call(self, x))
    assert inference.int8_prefill_available(model) == (True, "", 2)
    model._unsloth_mlx_distributed_parallel_mode = "tensor"
    assert inference.int8_prefill_available(model) == (False, "distributed", 0)


@metal_only
def test_nax_int8_prefill_checkpoint_available_reads_the_headers_alone(monkeypatch, tmp_path):
    import json
    from unsloth_zoo.mlx import inference, nax
    model = _QuantizedMoE()
    model.save_weights(str(tmp_path / "model.safetensors"))
    for name, value in (("nax_available", lambda: True), ("kernel_probe_passed", lambda *args: True),
                        ("_INT8_PREFILL_EXPERT_ROWS", {8: (20, 30)}), ("_INT8_PREFILL_MIN_N", 0),
                        ("_INT8_PREFILL_MIN_K", 0)):
        monkeypatch.setattr(nax, name, value)
    def available(**layers):
        layers = {"group_size": 64, "bits": 8, "small": {"group_size": 128}, "odd": {"mode": "mxfp8"}, **layers}
        (tmp_path / "config.json").write_text(json.dumps({"quantization": layers}))
        return tuple(inference.int8_prefill_checkpoint_available(str(tmp_path)))

    assert available() == tuple(inference.int8_prefill_available(model)) == (True, "", 5)
    assert available(small = False) == available(small = {"mode": "mxfp4"}) == (True, "", 4)
    (tmp_path / "model.safetensors").unlink()
    assert available() == (False, "not_downloaded", 0)


def test_nax_int8_prefill_row_thresholds():
    from unsloth_zoo.mlx import nax

    dense, expert = nax.int8_prefill_min_rows, nax.int8_prefill_expert_min_rows
    cases = (   # (lookup, arguments, rows)
        (dense, (1024, 1024), 17), (dense, (4096, 4096), 17), (dense, (65536, 1024), 17),
        (dense, (8192, 512), 0), (dense, (4096, 1023), 0), (dense, (512, 4096), 0), (dense, (960, 4096), 0),
        (dense, (65600, 1024), 0), (dense, (151936, 2048), 0),
        (expert, (8, 1, True), 0), (expert, (8, 1), 0), (expert, (8, 2, True), 64), (expert, (8, 2), 64),
        (expert, (8, 3, True), 64), (expert, (8, 3), 256),
        (expert, (8, 4, True), 64), (expert, (8, 4), 64), (expert, (8, 5, True), 64), (expert, (8, 5), 256),
        (expert, (8, 6, True), 64), (expert, (8, 6), 256), (expert, (8, 8, True), 128), (expert, (8, 8), 256),
        (expert, (16, 8), 512), (expert, (16, 4, True), 128))
    assert [lookup(*args) for lookup, args, _ in cases] == [rows for _, _, rows in cases]


@real_mlx_only
@metal_only
def test_generation_mode_discovers_fusion_modules_once_per_entry(monkeypatch):
    from unsloth_zoo.mlx.generate import generation_mode

    root = nn.Sequential(ResidualNormBlock(128), ResidualNormBlock(128))
    named_modules = type(root).named_modules
    walks = []

    def counted(model):
        walks.append(model)
        return named_modules(model)

    monkeypatch.setattr(type(root), "named_modules", counted)
    x = mx.random.normal((1, 1, 128))
    for _ in range(2):
        root.train()
        root.layers[1].eval()
        flags = [module.training for module in root.modules()]
        expected = [layer(x)[0] for layer in root.layers]
        mx.eval(expected)
        before = len(walks)
        with generation_mode(root):
            assert len(walks) - before == 1  # Training flags and fusion discovery share it.
            with generation_mode(root):
                assert len(walks) - before == 2
                for layer, native in zip(root.layers, expected):
                    assert type(layer) is not ResidualNormBlock
                    _residual_equal(layer(x)[0], native)
            assert all(type(layer) is not ResidualNormBlock for layer in root.layers)
        assert all(type(layer) is ResidualNormBlock for layer in root.layers)
        assert [module.training for module in root.modules()] == flags
        root.layers[1] = ResidualNormBlock(128)


@pytest.mark.parametrize("nax_gpu, groups", [(True, (2, 2)), (False, (8, 2))])
@metal_only
def test_qmv_rows_prefetch_with_word_offset(monkeypatch, nax_gpu, groups):
    from unsloth_zoo.mlx import matmul
    monkeypatch.setattr(matmul.nax, "_nax_gpu", lambda: nax_gpu)
    monkeypatch.setattr(matmul, "_qmv_rows_launch", matmul._qmv_rows_launch.__wrapped__)
    x = mx.random.normal((4, 768), key = mx.random.key(4)).astype(mx.bfloat16)
    w, s, b = _quantized(4096, 768, 64, x.dtype, 8)
    assert (":narrow_w4:" in matmul.qmv_rows_probe(x.dtype, 64, 8)[0]) == (not nax_gpu)
    assert tuple(matmul._qmv_rows_launch((m,), 4096, x.dtype, 64, 8, False)["threadgroup"][1] for m in (3, 4)) == groups
    enabled = lambda n, inline: dict(matmul._qmv_rows_launch((4,), n, x.dtype, 64, 8, False, inline)["template"])["PREFETCH"]
    assert enabled(4096, True) == enabled(8192, True) == nax_gpu
    assert not enabled(4096, False) and not enabled(248320, True)
    assert matmul.qmv_rows_matches(x, mx.pad(w.flatten(), (1, 0))[1:].reshape(w.shape), s, b, 64, 8, kinds = ("inline",))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@metal_only
def test_qmv_rows_gives_each_row_its_one_row_stock_bits(bits, group_size, dtype):
    from unsloth_zoo.mlx import matmul

    K = 3 * (512 if bits in (2, 3, 4, 5) else 256)  # three of qmv_fast's K steps
    groups = lambda m, n = 544, staged = False: matmul._qmv_rows_launch((m,), n, dtype, group_size, bits, staged)["threadgroup"][1]
    expected = [8] * 4
    if bits == 8 and group_size == 64 and dtype == mx.bfloat16:
        expected = [8, 2, 2, 8] if matmul.nax._nax_gpu() else [8, 8, 2, 8]
    assert [groups(m) for m in range(2, 6)] == expected
    assert (groups(4, 520), groups(4, 528), groups(4, staged = True)) == (2, 4, 4)
    for N in (520, 544):
        w, scales, biases = _quantized(N, K, group_size, dtype, bits, seed = group_size)
        for M in range(1, matmul.QMV_ROWS_STAGED_MAX + 1):
            # Rows differ in scale, so a row mix-up shows.
            x = (mx.random.normal((M, K), key = mx.random.key(M)) * (1 + mx.arange(M)[:, None])).astype(dtype)
            alone = mx.concatenate([mx.quantized_matmul(x[i:i + 1], w, scales, biases, transpose = True,
                                                        group_size = group_size, bits = bits) for i in range(M)])
            for kind in (kind for kind in matmul.QMV_ROWS_KINDS if M <= matmul.qmv_rows_most(kind)):
                y = matmul.qmv_rows(x, w, scales, biases, group_size, bits, *matmul.qmv_rows_args(x, bits, kind))
                assert mx.array_equal(mx.view(y, mx.uint16), mx.view(alone, mx.uint16)).item(), (N, M, kind)
    hits = matmul._qmv_rows_launch.cache_info().hits
    matmul.qmv_rows(x[:1], w, scales, biases, group_size, bits)
    assert matmul._qmv_rows_launch.cache_info().hits == hits + 1  # launch geometry is worked out once per shape
    for args in ((520, 768, 64, 6, "affine"), (8, 256, 32, 8, "affine"), (520, 1024, 32, 4, "affine"),
                 (520, 512, 128, 5, "affine"), (520, 1024, 64, 3, "affine")):
        assert matmul.qmv_rows_supported(*args)
    for args in ((516, 768, 64, 6, "affine"), (520, 640, 64, 6, "affine"), (520, 768, 64, 4, "affine"),
                 (520, 768, 16, 6, "affine"), (520, 768, 64, 3, "affine"), (520, 768, 64, 8, "mxfp8")):
        assert not matmul.qmv_rows_supported(*args)


@metal_only
def test_folded_lane_reduction_is_in_the_generated_kernel_and_probe_key(monkeypatch):
    from unsloth_zoo.mlx import matmul
    monkeypatch.setattr(mx.fast, "metal_kernel", lambda **kw: lambda **_: kw["source"])
    args = 8, (64,), 1024, 64, 8, mx.bfloat16, mx.bfloat16, 16, "bias"
    for fold in (False, True):
        source = matmul._lane_tensor_launch.__wrapped__(*args, fold = fold)()
        assert (matmul._LANE_PACKED_SHORT_REDUCE in source) == fold
        assert f"partials[(NSG > 1 ? NSG - 1 : 1) * {8 if fold else 16} * 32];" in source
    monkeypatch.setattr(matmul, "_LANE_PACKED_SHORT_REDUCE", "")
    assert matmul._lane_qmm_probe_key() != matmul.LANE_QMM_PROBE_KEY


@metal_only
def test_lane_qmm_probe_key_tracks_generated_source(monkeypatch):
    from unsloth_zoo.mlx import matmul
    monkeypatch.setattr(matmul._lane_tensor_launch, "__wrapped__", matmul._lane_parts)
    assert matmul._lane_qmm_probe_key() != matmul.LANE_QMM_PROBE_KEY


@nax_only
def test_folded_tensor_lane_keeps_wide_rows_and_weight_groups():
    from unsloth_zoo.mlx import inference, matmul

    language = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")

    class Probe(language.Qwen4ExpBatchInvariantForward):
        _unsloth_verify_native = language.Qwen4ExpBatchInvariantForward

        def __call__(self, model, tokens):
            return matmul.qwen4_verify_operands.get()

    verify = inference._lane_verify_class(Probe)()
    model = types.SimpleNamespace(_unsloth_lane_verify_scopes = 1, training = False)
    assert verify(model, mx.zeros((3, 4))) and verify(model, mx.zeros((4, 5)))
    assert not verify(model, mx.zeros((4, 2))) and not verify(model, mx.zeros((4, 6)))

    group_size, k, dtype = 64, 2048, mx.bfloat16
    weights = [mx.quantize(mx.random.normal((n, k), key = mx.random.key(n)).astype(dtype),
                           group_size = group_size, bits = 8) for n in (32, 64)]
    x = mx.random.normal((32, k), key = mx.random.key(5)).astype(dtype)
    scope = matmul.qwen4_verify_operands.set(True)
    try:
        for m in (9, 16, 17, 20):
            for rows in (x[:m], x[:m][::-1]):
                native = matmul._lane_tensor_launch(m, (32, 64), k, group_size, 8, dtype, dtype, k // group_size, "bias")
                operand, sums = matmul._lane_tensor_inputs(rows, group_size, 8, "bias", None)
                expected = native(inputs = [operand, *(a for weight in weights for a in weight), *sums])
                got = matmul._lane_folded(rows, weights, group_size, dtype, k // group_size)
                assert got is not None
                assert all(mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item() for a, b in zip(got, expected, strict = True))
        assert matmul._lane_folded(x[:21], weights, group_size, dtype, k // group_size) is None
    finally:
        matmul.qwen4_verify_operands.reset(scope)


@nax_only
def test_wide_tensor_bias_reduces_row_tiles_together(monkeypatch):
    from unsloth_zoo.mlx import matmul

    k, gs, bits, dtype = 2048, 64, 8, mx.bfloat16
    ns = (matmul._LANE_WIDE_COLUMNS, 32)
    weights = [a for n in ns for a in _quantized(n, k, gs, dtype, bits, seed = n)]
    x = mx.random.normal((32, k), key = mx.random.key(411)).astype(dtype)
    build, names = mx.fast.metal_kernel, []

    def traced(**kwargs):
        names.append(kwargs["name"])
        return build(**kwargs)

    monkeypatch.setattr(mx.fast, "metal_kernel", traced)
    for m, groups, fold in ((16, 32, False), (17, 19, True), (20, 32, True), (24, 32, False), (32, 19, False)):
        args = m, ns, k, gs, bits, dtype, dtype, groups, "bias"
        launch = matmul._lane_tensor_launch.__wrapped__(*args, fold = fold)
        assert ("_wide_reduce" in names[-1]) == (m > 16)
        with monkeypatch.context() as before:
            before.setattr(matmul, "_LANE_WIDE_COLUMNS", ns[0] + 1)
            reference = matmul._lane_tensor_launch.__wrapped__(*args)
        assert "_wide_reduce" not in names[-1]
        for rows in (x[:m], x[:m][::-1]):
            operand, sums = matmul._lane_tensor_inputs(rows, gs, bits, "bias", None)
            inputs = [operand, *weights, *sums]
            assert _same_bits(launch(inputs = [rows, *weights] if fold else inputs), reference(inputs = inputs))
    matmul._lane_tensor_launch.__wrapped__(20, ns, 9728, gs, bits, dtype, dtype, 152, "bias", fold = True)
    assert "_wide_reduce" not in names[-1]


@apple_gpu_only
@pytest.mark.parametrize("offset", [0, 1])
def test_simd_lane_one_row_tail_matches_full_tile(monkeypatch, lane_metal_launches, offset):
    from unsloth_zoo.mlx import inference, matmul

    monkeypatch.setattr(matmul.nax, "nax_available", lambda: False)
    n, k, gs, bits, dtype = 48, 512, 64, 8, mx.bfloat16
    w, scales, biases = _quantized(n, k, gs, dtype, bits, seed = 417)
    if offset:
        w = mx.concatenate((mx.zeros((offset,), dtype = w.dtype), w.reshape(-1)))[offset:].reshape(w.shape)
    weights = (w, scales, biases)
    x = mx.random.normal((10, k), key = mx.random.key(409)).astype(dtype)
    keys = [inference._small_m_runtime_key(inference._LANE_QMM_ROUTE, rows, n, k, gs, bits, dtype, False)
            for rows in (8, 9, 10)]
    assert len(set(keys)) == len(keys)
    for rows in (x, x[::-1]):
        reference = matmul.lane_qmm(rows, *weights, gs, bits)
        assert "_tail1_" not in lane_metal_launches[-1][0]
        for m in (8, 9):
            output = matmul.lane_qmm(rows[:m], *weights, gs, bits)
            name, _, source = lane_metal_launches[-1]
            assert ("_tail1_" in name) == (m == 9)
            if m == 9 and offset:
                assert "const device packed_uint4*" in source
            assert _same_bits([output], [reference[:m]])


@apple_gpu_only
def test_simd_lane_short_tail_preserves_all_rows(lane_metal_launches):
    from unsloth_zoo.mlx import inference, matmul

    k, group_size, bits = 512, 64, 8
    weights = _quantized(48, k, group_size, mx.bfloat16, bits, seed = 17)
    x = mx.random.normal((32, k), key = mx.random.key(10)).astype(mx.bfloat16)
    keys = [inference._small_m_runtime_key(inference._LANE_QMM_ROUTE, count, 48, k, group_size, bits, x.dtype, False)
            for count in (17, 24, 25)]
    assert keys[0] == keys[1] and keys[1] != keys[2]
    for rows in (x, x[::-1]):
        full = matmul.lane_qmm(rows, *weights, group_size, bits)
        for count in (16, 17, 24, 25):
            start = len(lane_metal_launches)
            part = matmul.lane_qmm(rows[:count], *weights, group_size, bits)
            assert mx.array_equal(part.view(mx.uint8), full[:count].view(mx.uint8)).item()
            assert any("_tail8_" in name for name, _, _ in lane_metal_launches[start:]) == (16 < count <= 24)


@apple_gpu_only
def test_lane_qmm_probe_covers_and_specializes_short_tensor_rows():
    from unittest.mock import patch
    from unsloth_zoo.mlx import matmul
    with patch.object(matmul, "lane_qmm", wraps = matmul.lane_qmm) as stock:
        matmul.probe_lane_qmm()
    assert {5, 6, 7, 8}.issubset(call.args[0].shape[0] for call in stock.call_args_list)
    with patch.object(mx.fast, "metal_kernel", side_effect = lambda **kernel: lambda **_: kernel["source"]):
        for reader, bits in (("scales", 4), ("bias", 8)):
            for rows in (3, 4, 5, 7, 8, 9):
                source = matmul._lane_tensor_launch.__wrapped__(
                    rows, (64,), 1024, 64, bits, mx.bfloat16, mx.bfloat16, 16, reader)()
                assert (f"constexpr int M = {rows};" in source) == (5 <= rows <= 8)


@nax_only
def test_short_tensor_rows_verify_per_row_on_first_use(monkeypatch):
    from unsloth_zoo.mlx import inference
    p = nn.QuantizedLinear(512, 64, group_size = 64, bits = 4, bias = False).eval()
    p.set_dtype(mx.bfloat16)
    bindings = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    monkeypatch.setattr(inference, "_nax_qmm_matches_native", lambda x, *args: x.shape[0] != 6)
    for rows in (5, 6, 7, 8):
        x = mx.random.normal((1, rows, 512), key = mx.random.key(rows)).astype(mx.bfloat16)
        got = inference._nax_small_m_qmm(p, x, bindings, inference._LANE_QMM_ROUTE, (1, 32))
        assert (got is not None) == (rows != 6)
    assert len(inference._NAX_QMM_VERIFIED) == 4


@pytest.mark.parametrize("rejected", (1, 5))
@apple_gpu_only
def test_g32_lane_readers_check_first_use_independently(monkeypatch, rejected):
    from unsloth_zoo.mlx import inference, nax

    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    monkeypatch.setattr(inference, "_nax_qmm_matches_native", lambda x, *_: len(x) == 6 - rejected)
    p = nn.QuantizedLinear(2048, 128, bias = False, group_size = 32, bits = 5).eval()
    p.set_dtype(mx.bfloat16)
    result = [inference._nax_small_m_qmm(p, mx.ones((m, 2048), mx.bfloat16), (), inference._LANE_QMM_ROUTE, (1, 7)) for m in (1, 5, 4, 7)]
    assert [y is not None for y in result] == [rejected == 5, rejected == 1] * 2


if _HAS_REAL_MLX:
    from unsloth_zoo.mlx import generate, inference, loader, matmul, nax, repack


def _stub_warm(monkeypatch, model):
    model.generate = lambda *a, **k: None
    monkeypatch.setattr(inference, "inference_scopes", lambda *a, **k: contextlib.nullcontext())
    for name in ("_warm_qmv_rows", "_warm_verify_moe", "_warm_verify_gdn"):
        monkeypatch.setattr(inference, name, lambda model, **_: None)


def _qlinear(k, n, *, bias = False, bits = 4, group_size = 64, dtype = mx.bfloat16, freeze = False):
    p = nn.QuantizedLinear(k, n, bias = bias, group_size = group_size, bits = bits)
    p.set_dtype(dtype)
    return p.eval().freeze() if freeze else p.eval()


@metal_only
def test_warm_inference_and_target_packable_gate_on_fast_verify_decision(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MLX_FAST_VERIFY", raising = False)
    monkeypatch.setattr(nax, "nax_available", lambda: True)
    monkeypatch.setattr(inference, "_lane_kernel_on", lambda: True)
    monkeypatch.setattr("unsloth_zoo.mlx.speculative.warm_speculative_rounds", lambda model: None)
    model, seen = nn.Module().eval(), []
    real_repack = repack.repack_target
    _stub_warm(monkeypatch, model)
    for speculates in (False, True):
        order = []
        model._unsloth_speculates = speculates
        def check_generate(*a, **k):
            assert order == [model]   # packing runs before the first generation
        model.generate = check_generate
        monkeypatch.setattr(repack, "repack_target", order.append)
        inference.warm_inference(model, int8_prefill = True, fast_verify = True)
    model.generate = lambda *a, **k: None
    monkeypatch.setattr(repack, "repack_target", lambda target: seen.append(repack._target_repackable(target)))
    assert not repack._target_repackable(model) and [inference.warm_inference(model, fast_verify = fv) for fv in (None, False)] == [None, None]
    monkeypatch.setenv("UNSLOTH_MLX_FAST_VERIFY", "1")
    assert repack._target_repackable(model) and inference.warm_inference(model, fast_verify = False) is None and seen == []
    monkeypatch.delenv("UNSLOTH_MLX_FAST_VERIFY", raising = False)
    inference.warm_inference(model, fast_verify = True)
    assert seen == [True] and not repack._target_repackable(model) and inference.pin_fast_verify(model, True) and seen == [True, True]
    cov = []
    monkeypatch.setattr(repack, "repack_target", real_repack)
    monkeypatch.setattr(inference, "_lane_coverage", lambda m, *a: cov.append(m) or (None, None, [m], []))
    loaded = nn.Module().eval()
    loaded.generate = lambda *a, **k: None
    assert inference.pin_fast_verify(loaded, True)
    inference.warm_inference(loaded)
    assert len(cov) == 1


@nax_only
@pytest.mark.parametrize("int8_prefill", [False, True])
def test_warm_inference_packs_inside_prefill_scopes(monkeypatch, int8_prefill):
    monkeypatch.setattr(repack, "_calibrate_tile", lambda *args, **kwargs: 0)
    monkeypatch.setattr(repack, "cached", lambda key, run, *args: run())
    monkeypatch.setattr(repack, "worth_repacking", lambda *_: True)
    model = nn.Module()
    model.model, layer = nn.Module(), nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.up_proj = nn.QuantizedLinear(1024, 4096, group_size = 64, bits = 4)
    layer.mlp.gate_proj = nn.QuantizedLinear(1024, 4096, group_size = 64, bits = 4)
    model.model.layers = [layer]
    model.set_dtype(mx.bfloat16)
    model.eval().freeze()
    p = layer.mlp.up_proj
    monkeypatch.setattr(inference, "_lane_coverage", lambda *a: (None, None, [model], [p]))
    x = mx.random.normal((1, 17 if int8_prefill else 8, 1024), key = mx.random.key(3)).astype(mx.bfloat16)
    def generate(*args, **kwargs):
        assert layer.mlp.up_proj is p and isinstance(p, repack.RepackedLinear)
        assert vars(p).get("_unsloth_repacked_nax_call") is scoped_call
        assert getattr(p, "_unsloth_nax_int8_prefill_rows", 0) == (17 if int8_prefill else 0)
        assert _same_bits([p(x)], [expected])
    model.generate = generate
    with inference.nax_quantized_linear(model, int8_prefill), inference.ane_prefill_mlp(model, False):
        assert (type(p) is not nn.QuantizedLinear) is int8_prefill
        scoped_call = type(p).__call__ if int8_prefill else None
        fields = ("weight", "scales", "biases")
        held = [sys.getrefcount(p[f]) for f in fields]
        expected = p(x)
        mx.eval(expected)
        assert [sys.getrefcount(p[f]) for f in fields] == held   # ready entries never pin weights, which packing needs
        p.update({f: mx.array(p[f]) for f in fields})   # same-signature replacements refresh the entry
        assert _same_bits([p(x)], [expected])
        p.scales += mx.array(0, mx.float32)   # in place: identity holds, the layout does not
        assert p(x).dtype == mx.float32
        p.scales = p.scales.astype(mx.bfloat16)
        with inference.nax_quantized_linear(model, not int8_prefill):
            inference.warm_inference(model, int8_prefill = int8_prefill, fast_verify = True)
        generate()
    assert isinstance(p, repack.RepackedLinear) and "_unsloth_repacked_nax_call" not in vars(p)
    assert "_unsloth_nax_int8_prefill_rows" not in vars(p) and "_unsloth_nax_qmm_rows" not in p and type(layer.mlp.gate_proj) is nn.QuantizedLinear


@pytest.mark.parametrize("dtype,tiny,bounded", [
    (mx.bfloat16, False, True), (mx.bfloat16, True, True), (mx.bfloat16, True, False),
])
@nax_only
def test_repacked_int8_prefill_retries_with_original_cache(dtype, tiny, bounded, monkeypatch):
    from mlx_vlm.generate.ar import PromptProcessingBatch
    from mlx_vlm.models.cache import ArraysCache, BatchKVCache
    k = 1024
    shape = (k, k // 64)
    bias = 2.0 ** 33 if tiny and not bounded else 1
    stock = (mx.zeros((k, k // 8), mx.uint32), mx.full(shape, 0.0625, dtype), mx.full(shape, bias, dtype))
    model = nn.Module()
    model.head = head = repack.RepackedLinear(matmul.lane_pack(*stock, 64), dtype)
    model.eval()
    monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {})
    repack.prepare_repacked_int8(head, stock)
    assert vars(head)["_unsloth_repacked_int8_ready"][1] is bounded
    band = mx.where(mx.arange(k) % 64 == 0, 64, 63.9375) if dtype == mx.float16 else mx.full((k,), 2.0 ** 33)
    x = mx.broadcast_to(band.astype(dtype), (37, k))
    if tiny:
        x = mx.zeros_like(x)
        x[-3, -128:-64], x[-2, -64:], x[-1, -64:] = 2.0 ** -129, 2.0 ** -120, 2.0 ** -121
        _, _, _, _, valid = nax._int8_quantize_activations(x, 64, 4, bounded=bounded)
        assert mx.all(valid, axis=1).tolist() == [True] * 34 + [False] * 3
    recurrent, kv = ArraysCache(1), BatchKVCache([0])
    recurrent[0] = mx.array([7], dtype)
    kv.update_and_fetch(mx.ones((1, 1, 1, 1), dtype), mx.ones((1, 1, 1, 1), dtype))
    calls = []
    def forward(_, *, cache, inputs_embeds, **kwargs):
        calls.append(cache[0][0][0].item())
        with patch.object(mx, "eval", wraps=mx.eval) as wait, patch.object(mx, "synchronize", wraps=mx.synchronize) as sync:
            result = head(inputs_embeds[0])
            key = head(inputs_embeds[0])[-1, -1].reshape(1, 1, 1, 1)
        if len(calls) == 1:
            assert not wait.called and not sync.called
        cache[0][0][0] = result[-1, -1]
        cache[1].update_and_fetch(key, key)
        return result[None]
    expected = mx.quantized_matmul(x, *stock, transpose=True, group_size=64, bits=4)
    batch = generate._row_prefill_batch_class(PromptProcessingBatch)(
        forward, uids=[0], input_ids=[[0] * 38], max_tokens=[1],
        inputs_embeds=mx.concatenate([x, x[:1]])[None], prompt_kwargs={}, warm_cache=[recurrent, kv],
        right_pad_per_row=[0], suffix_lens=[37])
    with inference.nax_quantized_linear(model, int8_prefill=True), patch.object(
            inference, "_int8_checks_pass", wraps=inference._int8_checks_pass) as check:
        assert batch.prompt_step() == len(x)
        assert check.call_count == 1 and len(check.call_args.args[0]) == 2
    with inference.nax_quantized_linear(model, int8_prefill=True):
        assert mx.array_equal(head(x), expected).item()
    assert calls == [7, 7] and mx.array_equal(batch._finished_prompt_logits[0], expected[-1]).item()
    assert kv._idx == 2 and kv.keys[0, 0, 0, 0].item() == 1
    assert recurrent[0][0].item() == kv.keys[0, 0, 1, 0].item() == expected[-1, -1].item()
    with inference.nax_quantized_linear(model, int8_prefill=True):
        traced = mx.compile(lambda value: head(value))
        for _ in range(2):
            y = generate._checked_int8_prefill(lambda *, cache: traced(x), False, cache=[])
            assert mx.array_equal(y, expected).item()
        runs = []
        with patch.object(inference, "_int8_checks_pass", wraps=inference._int8_checks_pass) as check:
            mx.eval(generate._checked_int8_prefill(lambda *, cache: runs.append(1) or head(mx.ones_like(x)), False, cache=[]))
        assert runs == [1] and check.call_count == 1


@metal_only
def test_checked_int8_prefill_defers_and_rolls_back_qsa_caches(request):
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache, QSAKVCache, QSAQuantizedKVCache
    dt, caches, seen = mx.bfloat16, [QSAKVCache(), BatchQSAKVCache([0]), QSAQuantizedKVCache(group_size = 64, bits = 8)], []
    kv0 = lambda c, i: [(mx.dequantize(*a, group_size = 64, bits = 8) if isinstance(a, tuple) else a)[0, 0, i, 0].item() for a in ((c.kv_cache.keys, c.kv_cache.values) if hasattr(c, "kv_cache") else (c.keys, c.values))]
    put = lambda c, v, n, bk = None: (c.update_and_fetch(mx.full((1, 1, n, 64), v, dt), mx.full((1, 1, n, 64), v, dt)), c.update_indexer(mx.full((1, n, 8), v, dt), mx.full((1, n), v, mx.int32)), None if bk is None else setattr(c, "index_block_keys", bk))
    def step(*, cache):
        d = isinstance(inference._INT8_PREFILL_CHECKS.get(), list); seen.append(d)
        assert d or all((getattr(c, "_idx", c.offset), None if c.index_block_keys is None else (c.index_block_keys.shape[2], c.index_block_keys[0, 0, 0, 0].item()), (c.index_keys.shape[1], c.index_keys[0, 0, 0].item()), c.index_position_ids[0, 0].item(), kv0(c, 0)) == (1, None if isinstance(c, QSAQuantizedKVCache) else (1, 1.0), (1, 1.0), 1, [1.0, 1.0]) for c in cache)
        return inference._checked_int8_result((mx.array([2], dt), (mx.array([False]),))) if ([put(c, 5 - 3 * d, 2, mx.full((1, 1, 2, 8), 2, dt) if d else None) for c in cache] and d) else mx.array([5], dt)
    [put(c, 1, 1, None if isinstance(c, QSAQuantizedKVCache) else mx.ones((1, 1, 1, 8), dt)) for c in caches]; request.addfinalizer(lambda tok = inference._INT8_PREFILL_CHECKS.set(True): inference._INT8_PREFILL_CHECKS.reset(tok))
    assert generate._checked_int8_prefill(step, False, cache = caches).item() == 5.0 and seen == [True, False] and generate._checked_int8_prefill(lambda *, cache: inference._INT8_PREFILL_CHECKS.get(), False, cache = [object()]) is True and all(getattr(c, "_idx", c.offset) == 3 and c.index_keys.shape[1] == 3 and (c.index_keys[0, 0, 0].item(), c.index_keys[0, 1, 0].item(), c.index_position_ids[0, 0].item(), c.index_position_ids[0, 1].item()) == (1.0, 5.0, 1, 5) and kv0(c, 0) == [1.0, 1.0] and kv0(c, 1) == [5.0, 5.0] for c in caches)


def _tiny_qwen4():
    language = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
    from mlx_vlm.models.qwen4_exp.config import TextConfig
    config = TextConfig(
        model_type = "qwen4_exp_text", hidden_size = 1024, num_hidden_layers = 4, num_attention_heads = 8,
        num_key_value_heads = 8, head_dim = 128, linear_num_value_heads = 8, linear_num_key_heads = 4,
        linear_key_head_dim = 128, linear_value_head_dim = 128, linear_conv_kernel_dim = 4, num_experts = 8,
        num_experts_per_tok = 2, shared_expert_intermediate_size = 1024, moe_intermediate_size = 1024,
        rms_norm_eps = 1e-6, vocab_size = 512, max_position_embeddings = 4096, hc_count = 2, hc_lowrank = 64,
        indexer_head_dim = 128, indexer_budget = 32, ngram_vocab_size_base = 100,
        layer_types = ["linear_attention", "full_attention", "linear_attention", "full_attention"])
    mx.random.seed(0)
    lm = language.LanguageModel(config)
    lm.config = types.SimpleNamespace(vision_config = types.SimpleNamespace(spatial_merge_size = 2), image_token_id = -1,
                                      video_token_id = -2, vision_start_token_id = -3)
    nn.quantize(lm, group_size = 64, bits = 4, class_predicate = lambda _, m: isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0)
    lm.set_dtype(mx.bfloat16)
    mx.eval(lm.parameters())
    return lm.eval()


def _prefill_rows(lm, chunks, cache = None, model = None):
    from mlx_vlm.generate.ar import PromptProcessingBatch
    from mlx.utils import tree_flatten
    ids = [(7 * i) % 500 + 3 for i in range(64 * chunks + 1)]
    batch = generate._row_prefill_batch_class(PromptProcessingBatch)(
        model or lm, uids = [0], input_ids = [ids], max_tokens = [1], inputs_embeds = lm.model.embed_tokens(mx.array(ids)[None]),
        prompt_kwargs = {}, warm_cache = lm.make_cache() if cache is None else cache, prefill_step_size = 64)
    while batch.prompt_step():
        mx.eval([c.state for c in batch.prompt_cache])
    return [v for c in batch.prompt_cache for _, v in tree_flatten(c.state)]


@metal_only
def test_prompt_steps_feed_each_chunk_its_ids_from_the_host():
    from mlx.utils import tree_flatten; from mlx_vlm.generate.ar import PromptProcessingBatch as Base
    lm, seen, ids = _tiny_qwen4(), [], [(7 * i) % 500 + 3 for i in range(129)]
    batch = lambda kind: kind(lambda x, **kw: seen.append(x.tolist()[0]) or lm(x, **kw), uids = [0], input_ids = [ids], max_tokens = [1], prompt_kwargs = {},
                              prefill_step_size = 64, inputs_embeds = lm.model.embed_tokens(mx.array(ids)[None]), warm_cache = lm.make_cache())
    stock, ours, poisoned, replaced = batch(Base), *(batch(generate._row_prefill_batch_class(Base)) for _ in range(3))
    while stock.prompt_step() + ours.prompt_step(): pass
    states = [[v for c in b.prompt_cache for _, v in tree_flatten(c.state)] for b in (stock, ours)]
    assert seen == [ids[:64]] * 2 + [ids[64:128]] * 2 and all(mx.array_equal(x, y).item() for x, y in zip(*states, strict = True))
    assert ours._unsloth_host_ids[0] is ours._input_ids and ours._unsloth_host_ids[1:] == ([ids], 128)
    # The host copy feeds a step only while the batch still holds the ids it mirrors.
    [(b.prompt_step(), setattr(b, "_unsloth_host_ids", (b._input_ids, [[1] * 129], 64))) for b in (poisoned, replaced)]
    seen.clear(), setattr(replaced, "_input_ids", mx.array(replaced._input_ids.tolist())), poisoned.prompt_step(), replaced.prompt_step()
    assert seen == [[1] * 64, ids[64:128]]
    assert generate._host_ids_forward(lambda x, **kw: (x.tolist(), kw), [[5, 6]], 1, mx.array([[0]]), rows = 1, start = 2) == ([[6]], {"rows": 1, "start": 2})


@metal_only
def test_cache_only_prompt_step_declines_int8_after_the_final_cache_update(monkeypatch, request):
    from mlx_vlm.generate.ar import PromptProcessingBatch
    lm, seen = _tiny_qwen4(), []

    class Spy(nn.Module):
        def __init__(self, inner, at):
            super().__init__()
            self.inner, self.at = inner, at

        def __call__(self, x):
            state = inference._INT8_PREFILL_CHECKS.get()
            seen.append((self.at, "list" if isinstance(state, list) else state))
            return self.inner(x)

    for i in (1, 3):
        lm.model.layers[i].self_attn.o_proj = Spy(lm.model.layers[i].self_attn.o_proj, f"o{i}")
    lm.model.layers[3].self_attn.v_proj = Spy(lm.model.layers[3].self_attn.v_proj, "v3")
    lm.model.layers[3].mlp = Spy(lm.model.layers[3].mlp, "mlp3")
    request.addfinalizer(lambda tok = inference._INT8_PREFILL_CHECKS.set(True): inference._INT8_PREFILL_CHECKS.reset(tok))
    attended, mark = [], inference._cache_only_attended
    monkeypatch.setattr(inference, "_cache_only_attended", lambda cache: (attended.append(cache), mark(cache))[1])
    with inference.fast_qsa_prefill(lm):
        _prefill_rows(lm, 2)
        # The decline sits in the fast QSA prefill dispatch, which this GPU's route and plan may not reach.
        if attended:
            assert seen == [("o1", "list"), ("v3", "list"), ("o3", False), ("mlp3", False)] * 2
            assert inference._INT8_PREFILL_CHECKS.get() is True
            seen.clear()
            monkeypatch.setattr(generate, "_cache_only_step", lambda *_: False)
            _prefill_rows(lm, 1)
            assert seen == [("o1", "list"), ("v3", "list"), ("o3", "list"), ("mlp3", "list")]
    cache = lm.make_cache()
    assert inference.cache_only_tail_entry(lm, cache) is cache[-1] and inference.cache_only_tail_entry(lm, cache[1:]) is None
    assert inference.cache_only_tail_entry(lm, [*cache[:3], cache[1]]) is None   # an earlier layer would attend on it
    final, layer = lm.model.layers[3], type(lm.model.layers[3])
    dense = type("Dense", (layer,), {})
    for kind in (inference._qwen4_layer_prefill_class(layer), dense, inference._qwen4_layer_prefill_class(dense)):
        final.__class__ = kind
        assert inference.cache_only_tail_entry(lm, cache) is cache[-1]
    final.__class__ = layer
    wide = lambda kind: type("Wide", (kind,), {"__call__": lambda self, *a, **kw: None})
    for owner, kind in ((final, wide(layer)), (final, wide(inference._qwen4_layer_prefill_class(layer))),
                        (final.self_attn, None), (lm.model, None), (lm, None)):
        monkeypatch.setattr(owner, "__class__", kind or wide(type(owner)))
        assert inference.cache_only_tail_entry(lm, cache) is None
        monkeypatch.undo()
    monkeypatch.setattr(final, "is_linear", True)
    assert inference.cache_only_tail_entry(lm, cache) is None
    monkeypatch.undo()
    checks = []
    token = inference._INT8_PREFILL_CHECKS.set(checks)
    with inference.cache_only_tail(cache[-1]):
        inference._cache_only_attended(cache[1])
        with inference.cache_only_tail(None):
            inference._cache_only_attended(cache[-1])
        nested = lambda *, cache, entry = cache[-1]: inference._cache_only_attended(entry)
        generate._checked_int8_prefill(nested, False, cache = [object()])
        assert inference._INT8_PREFILL_CHECKS.get() is checks
        inference._cache_only_attended(cache[-1])
        assert inference._INT8_PREFILL_CHECKS.get() is False
    assert inference._INT8_PREFILL_CHECKS.get() is checks and inference._CACHE_ONLY_TAIL.get() is None
    inference._INT8_PREFILL_CHECKS.reset(token)
    from mlx_vlm.speculative.utils import SpeculativePrefill
    one = types.SimpleNamespace(uids = [0], _right_pad_per_row = None, _speculative_prefill = SpeculativePrefill(None, None))
    drafted = SpeculativePrefill(None, None)
    drafted.kwargs = {"return_hidden": True}
    assert generate._cache_only_step(one, PromptProcessingBatch)
    assert not generate._cache_only_step(one, type("Other", (PromptProcessingBatch,), {}))
    for change in ({"uids": [0, 1]}, {"_right_pad_per_row": [0]},
                   {"_speculative_prefill": drafted},
                   {"_speculative_prefill": type("Kept", (SpeculativePrefill,), {})(None, None)}):
        assert not generate._cache_only_step(types.SimpleNamespace(**{**vars(one), **change}), PromptProcessingBatch)
    ar = sys.modules["mlx_vlm.generate.ar"]
    from unsloth_zoo.mlx.speculative import _prompt_tail_prefill
    seam = _prompt_tail_prefill(SpeculativePrefill)
    for kind, declares in ((seam, True), (type("Kept", (seam,), {}), False)):
        monkeypatch.setattr(ar, "SpeculativePrefill", kind)
        prefilled = types.SimpleNamespace(**{**vars(one), "_speculative_prefill": kind(None, None)})
        assert generate._cache_only_step(prefilled, PromptProcessingBatch) is declares
    monkeypatch.undo()
    monkeypatch.setattr(inference._VERIFY_STATE, "tap_request", types.SimpleNamespace(released = False, outer = None), raising = False)
    assert not generate._cache_only_step(one, PromptProcessingBatch)


@nax_only
def test_cache_only_prompt_step_prunes_the_int8_tail_and_keeps_rollback(monkeypatch):
    lm, events, fail = _tiny_qwen4(), [], [None]
    launch, attended, checked = nax._int8_qmm, inference._cache_only_attended, inference._checked_int8_result
    monkeypatch.setattr(nax, "_int8_qmm", lambda *a, **kw: events.append("a8") or launch(*a, **kw))
    monkeypatch.setattr(inference, "_cache_only_attended", lambda cache: events.append(cache) or attended(cache))

    def check(result, **kwargs):
        if result is not None and events.count("a8") == fail[0]:
            result = (result[0], (mx.array([False]),))
        return checked(result, **kwargs)

    monkeypatch.setattr(inference, "_checked_int8_result", check)
    forward = generate._int8_prefill
    monkeypatch.setattr(generate, "_int8_prefill", lambda *a: events.append("forward") or forward(*a))
    split = lambda: [i for i, e in enumerate(events) if not isinstance(e, str)]
    tail = lambda: [events[i + 1:j].count("a8") for i, j in zip(
        [max(k for k in split() if k < j) for j in [*starts()[1:], len(events)]], [*starts()[1:], len(events)])]
    starts = lambda: [i for i, e in enumerate(events) if e == "forward"]
    with generate.generation_mode(lm, int8_prefill = True, call = ("batch",)):
        assert inference._INT8_PREFILL_CHECKS.get() is True
        _prefill_rows(lm, 2)
        events.clear()
        pruned = _prefill_rows(lm, 2, model = generate._ForwardWidth(lm))
        assert tail() == [0, 0] and events.count("a8") > 0
        a8 = events.count("a8")
        events.clear()
        with monkeypatch.context() as patched:
            patched.setattr(generate, "_cache_only_step", lambda *_: False)
            kept = _prefill_rows(lm, 2)
        assert min(tail()) > 0 and events.count("a8") > a8
        assert all(mx.array_equal(a, b).item() for a, b in zip(pruned, kept)) and len(pruned) == len(kept)
        events.clear()
        int8 = _prefill_rows(lm, 1)
        last = events.count("a8")
        assert tail() == [0] and events[:split()[-1]].count("a8") == last and events[split()[0]:].count("a8") > 0
        token = inference._INT8_PREFILL_CHECKS.set(False)
        native = _prefill_rows(lm, 1)
        inference._INT8_PREFILL_CHECKS.reset(token)
        assert not all(mx.array_equal(a, b).item() for a, b in zip(int8, native))
        for fail[0] in (1, last):
            events.clear()
            assert all(mx.array_equal(a, b).item() for a, b in zip(_prefill_rows(lm, 1), native)), fail[0]
            assert events.count("a8") == last and len(split()) == 4


@nax_only
def test_prompt_steps_read_int8_checks_a_chunk_late_and_redo_both_chunks_on_a_failure(monkeypatch):
    from mlx.utils import tree_flatten; from mlx_vlm.generate.ar import PromptProcessingBatch
    lm, events, fail, ids = _tiny_qwen4(), [], [0], [(7 * i) % 500 + 3 for i in range(193)]
    passes, forward = inference._int8_checks_pass, generate._int8_prefill
    monkeypatch.setattr(inference, "_int8_checks_pass", lambda checks: events.append("read") or (events.count("read") != fail[0] and passes(checks)))
    monkeypatch.setattr(generate, "_int8_prefill", lambda *a: events.append("forward") or forward(*a))
    def prefill():
        events.clear()
        batch = generate._row_prefill_batch_class(PromptProcessingBatch)(lm, uids = [0], input_ids = [ids], max_tokens = [1], prompt_kwargs = {},
                                                                         inputs_embeds = lm.model.embed_tokens(mx.array(ids)[None]), warm_cache = lm.make_cache())
        for batch.prefill_step_size in (64, 32, 64, 32):   # the generator sets each chunk's size
            batch.prompt_step()
        return [v for c in batch.prompt_cache for _, v in tree_flatten(c.state)] if not batch.needs_processing() else None
    same = lambda a, b: len(a) == len(b) and all(mx.array_equal(x, y).item() for x, y in zip(a, b))
    monkeypatch.setattr(inference, "_QSA_VERDICTS", {}); monkeypatch.setattr(inference, "_QSA_FUSED_VERDICTS", {})
    with generate.generation_mode(lm, int8_prefill = True, call = ("batch",)):
        prefill()   # first use verifies every int8 route
        multi = dict(inference._QSA_VERDICTS); single = {(*key[:3], True): True for key in multi}   # as the prompt's decode records
        def gate(kept, fused, expected):   # a chunk is read late only once every QSA verdict a later chunk could record is in
            inference._QSA_VERDICTS.clear(); inference._QSA_VERDICTS.update(kept); fused or inference._QSA_FUSED_VERDICTS.clear()
            assert prefill() and events == expected
        for kept, fused in ((single, True), ({**multi, **single}, False)):   # the first chunk, read at once, records the missing one
            gate(kept, fused, ["forward", "read", "forward", "forward", "read", "forward", "read", "read"])
        gate(multi, True, ["forward", "read"] * 4); inference._QSA_VERDICTS.update(single)   # these chunks never record the single-row one
        with monkeypatch.context() as now:   # each chunk's checks read before the next is built, as without the hold
            now.setattr(generate, "_unread_int8_prefill", lambda model, cache_only, _, *a, **kw: generate._checked_int8_prefill(model, cache_only, *a, **kw))
            read_now = {fail[0]: prefill() for fail[0] in range(5)}
        fail[0] = 0
        late = (prefill(), list(events))
        assert late[1] == ["forward"] * 2 + ["read", "forward"] * 2 + ["read"] * 2 and same(late[0], read_now[0]) and not same(read_now[0], read_now[2])
        for fail[0] in range(1, 5):   # a failed check in each chunk (the last read as the prompt ends) gives the same cache
            assert same(prefill(), read_now[fail[0]]), fail[0]


def _packed_pair(n = 64, dtype = mx.bfloat16, bias = False, k = 512, bits = 4, group_size = 64):
    p = nn.QuantizedLinear(k, n, bias = bias, group_size = group_size, bits = bits)
    p.set_dtype(dtype)
    if bias:
        p.bias = mx.linspace(-0.5, 0.5, n).astype(dtype)
    p.eval().freeze()
    tile = matmul.lane_pack(p.weight, p.scales, p.biases, group_size, bits = bits)
    return p, repack.RepackedLinear(tile, dtype, p.get("bias"), group_size = group_size, bits = bits)


@metal_only
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("inline", [True, False])
def test_repacked_one_row_replacement_and_derivatives(monkeypatch, inline, bits):
    monkeypatch.setattr("unsloth_zoo.mlx.nax.nax_available", lambda: inline)
    p, q = _packed_pair(bias = True, bits = bits)
    other, replacement = _packed_pair(bias = True, bits = bits)
    x = mx.random.normal((1, 1, 512)).astype(p.scales.dtype)
    assert _same_bits([p(x)], [q(x)])
    assert inference._code_shape(q) == p.weight.shape   # verdict keys see the stock code shape at every width
    dict.__setitem__(q, "repacked", replacement.repacked)
    assert _same_bits([other(x)], [q(x)])
    q.update({"repacked": replacement.repacked})
    assert _same_bits([other(x)], [q(x)])
    def derivatives(model, v):
        y, dy = mx.jvp(model, [v], [v * 2])
        return (*y, *dy, mx.grad(lambda z: model(z)[..., 3].sum())(v))
    for dtype in (mx.bfloat16, mx.float16):
        other.set_dtype(dtype)
        q.set_dtype(dtype)
        assert q.dtype == dtype and _same_bits(derivatives(other, x.astype(dtype)), derivatives(q, x.astype(dtype)))
    def widen():
        q.set_dtype(mx.float32)
        return q.scales
    cast = mx.compile(widen, inputs = q.state, outputs = q.state)
    for _ in range(2):
        q.set_dtype(mx.float16)
        assert cast().dtype == q.dtype == mx.float32


@metal_only
def test_repacked_decode_submits_a_prefix(monkeypatch):
    p, q = _packed_pair()
    x = mx.ones((1, 1, 512), q.dtype)
    batch = types.SimpleNamespace(uids = [1])
    generator = types.SimpleNamespace(_generation_batch = batch, next = lambda: (q._one_row(x), q(x), q(x), q(x)))
    monkeypatch.setattr(repack, "_DECODE_SUBMIT_BYTES", 2 * q.repacked.nbytes)
    with patch.object(mx, "async_eval", wraps = mx.async_eval) as submit:
        values = generate._next_vlm_batch(generator)
        assert _same_bits(values, [p(x)] * 4) and [id(c.args[0]) for c in submit.call_args_list] == [id(values[1]), id(values[3])]
    pending = generate._PACKED_DECODE_BYTES
    token = pending.set(123)
    try:
        for rows, speculative, prompt, queued in (
            *((rows, False, None, ()) for rows in (0, 1, 2, 3, 4, 5, 8)),
            (2, True, None, ()), (3, False, object(), ()), (4, False, None, (1,)),
        ):
            batch.uids, batch.is_speculative = list(range(rows)), speculative
            generator._prompt_batch, generator._unprocessed_sequences = prompt, queued
            generator.next = pending.get
            assert generate._next_vlm_batch(generator) == (0 if 1 <= rows <= 4 and not (speculative or prompt or queued) else None)
            assert pending.get() == 123
    finally:
        pending.reset(token)


@metal_only
def test_vlm_decode_steps_size_command_buffers_by_expert_banks(monkeypatch, request):
    import contextvars
    from mlx_lm.models.switch_layers import SwitchLinear
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear
    from unsloth_zoo.mlx import speculative

    class Adapted(nn.Module):
        num_experts = 4

    class Block(nn.Module):
        num_experts = 4

    def projection(kind, **arrays):
        module = kind.__new__(kind)
        nn.Module.__init__(module)
        for name, array in arrays.items():
            setattr(module, name, array)
        return module

    def model(*banks):
        root = nn.Module()
        root.layers = [nn.Module() for _ in banks]
        for layer, projections in zip(root.layers, banks):
            block = layer.mlp = Block() if projections[-1] is Block else nn.Module()
            block.switch_glu = nn.Module()
            for name, module in zip(("gate_proj", "up_proj", "down_proj"), projections[:2]):
                setattr(block.switch_glu, name, module)
            if isinstance(block, Block):
                block.router = projection(nn.Module, weight = mx.zeros((4, 1 << 16), mx.uint8))
                block.shared_experts = projection(nn.Module, weight = mx.zeros((2, 1024, 51200), mx.uint8))
        return root

    from mlx_vlm.generate.ar import GenerationBatch, PromptProcessingBatch

    caps = lambda: tuple(map(speculative._mlx_buffer_setting, ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER")))
    pin = mx.config.scoped_update(MLX_MAX_OPS_PER_BUFFER = 50, MLX_MAX_MB_PER_BUFFER = 40)
    pin.__enter__()
    request.addfinalizer(lambda: pin.__exit__(None, None, None))
    stock, log, async_eval, evaluate = caps(), [], mx.async_eval, mx.eval
    monkeypatch.setattr(mx, "async_eval", lambda *arrays: log.append(("submit", caps())) or async_eval(*arrays))
    monkeypatch.setattr(mx, "eval", lambda *arrays: log.append(("eval", caps())) or evaluate(*arrays))

    def language_model(inputs, cache = None, **kwargs):
        log.append(("forward", caps()))
        hidden = mx.zeros((inputs.shape[0], 1, 8)) + (joined.pop() if joined else 0)
        inference._decode_submit(hidden)
        inference._submit(hidden)
        copies.append(contextvars.copy_context())
        generate._next_vlm_batch(nested)
        return hidden

    def tag(name, value):
        log.append((name, caps()))
        return value

    copies, joined = [], []
    nested = types.SimpleNamespace(_generation_batch = types.SimpleNamespace(uids = []),
                                   next = lambda: inference._decode_submit(mx.zeros((1,))))

    batch = GenerationBatch(types.SimpleNamespace(language_model = language_model), list(range(5)), mx.arange(5),
                            [], lambda lp: tag("sample", mx.argmax(lp, -1)),
                            lambda token: tag("stop", False), [1000] * 5,
                            logits_processors = [[lambda tokens, logits: tag("processor", logits)]] * 5)
    generator = types.SimpleNamespace(_generation_batch = batch, _prompt_batch = None, _unprocessed_sequences = (),
                                      apc = None)
    class Prompt:
        language_model = staticmethod(lambda *args, **kwargs: pytest.fail("the prompt path ran the decode forward"))

        def __call__(self, input_ids, cache = None, **kwargs):
            log.append(("prompt", caps()))
            inference._decode_submit(mx.zeros((1,)))
            return mx.zeros((*input_ids.shape, 8))

    def prefill():
        prompt = PromptProcessingBatch(Prompt(), [9], [[1, 2]], [8], mx.zeros((1, 2, 8)), {}, prefill_step_size = 1,
                                       warm_cache = [])
        while prompt.needs_processing():
            prompt.prompt_step()
        prompt.generate(lambda lp: mx.argmax(lp, -1), lambda token: False)
        assert [entry[0] for entry in log].count("prompt") == 2

    generator.next = lambda: ([], batch.next(), prefill())

    def step():
        del log[:]
        generate._next_vlm_batch(generator)
        zoo = {i + 1 for i, entry in enumerate(log[:-1]) if entry[0] == "forward" and log[i + 1][0] == "submit"}
        assert all(entry[1] == stock for i, entry in enumerate(log) if i not in zoo) and caps() == stock
        return [log[i][1] for i in sorted(zoo)]

    # Mi elements (not bytes) of num_experts-led arrays of 2+ dims: routers and biases count, shared experts don't.
    wide = (4, 3, 1 << 22)
    moe = model((projection(SwitchLinear, weight = mx.zeros((4, 1024, 10240), mx.uint32)), None),
                (projection(QuantizedSwitchLinear, weight = mx.zeros(wide, mx.uint8),
                            scales = mx.zeros((4, 1, 1 << 19), mx.bfloat16), weight_scale_2 = mx.array(1.0)),
                 projection(Adapted, weight = mx.zeros(wide, mx.uint8), bias = mx.zeros((4, 2))), None),
                (projection(QuantizedSwitchLinear, weight = mx.zeros((4, 1024, 23040), mx.uint8)), Block),
                (projection(QuantizedSwitchLinear, weight = mx.zeros((4, 1024, 7680), mx.uint8)), None))
    moe.switch_mlp = nn.Module()
    moe.switch_mlp.weight = mx.zeros((200 << 20,), mx.uint8)
    raised_caps = (50, 99)
    generator.model = moe
    assert step() == [stock] and step() == [raised_caps]
    for prompt, queued in ((object(), ()), (None, (1,)), (None, ())):
        generator._prompt_batch, generator._unprocessed_sequences = prompt, queued
        assert step() == [raised_caps]
    copies[-1].run(inference._decode_submit, mx.zeros((1,)))
    assert log[-1] == ("submit", stock)
    batch.is_speculative = True
    assert step() == [stock]
    batch.is_speculative = False
    assert step() == [stock] and step() == [raised_caps]
    plain_next = generator.next
    generator.next = lambda: (batch._language_model(mx.zeros((1, 1))), 1 / 0)
    del log[:]
    with pytest.raises(ZeroDivisionError):
        generate._next_vlm_batch(generator)
    assert log[1] == ("submit", raised_caps) and generate._DECODE_BUFFER_FLOOR.get() is None and caps() == stock
    assert batch._language_model is language_model
    generator.next = plain_next
    assert step() == [stock] and step() == [raised_caps]
    batch.filter([1, 2, 3, 4])
    assert step() == [stock] and step() == [raised_caps]
    batch.max_tokens[0] = batch._num_tokens[0] + 1
    assert step() == [raised_caps] and len(batch) == 3 and step() == [stock] and step() == [raised_caps]
    joiner = GenerationBatch(types.SimpleNamespace(language_model = language_model), [7], mx.arange(1), [],
                             lambda lp: mx.argmax(lp, -1), lambda token: False, [1000])
    joiner._next_lps = batch._next_lps[:1]
    generator.next = lambda: (joined.append(mx.ones((1,)) * 3), batch.extend(joiner), batch.next())
    assert step() == [stock] and len(batch) == 4 and not joined
    generator.next = plain_next
    assert step() == [raised_caps]
    with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER = 1000):
        del log[:]
        generate._next_vlm_batch(generator)
    assert log[:2] == [("forward", (stock[0], 1000)), ("submit", (stock[0], 1000))]
    generator.model = model((projection(SwitchLinear, weight = mx.zeros((4, 1024, 17920), mx.uint8)), None))
    assert step() == [(50, 70)]
    generator.model = model((projection(QuantizedSwitchLinear, weight = mx.zeros((4, 1024, 25344), mx.uint8)), Block))
    assert step() == [(50, 100)]
    inference._decode_submit(mx.zeros((1,)))
    assert log[-1] == ("submit", stock)

    generator.model = model()
    assert step() == [stock]


@metal_only
def test_repacked_root_casts_and_logical_read():
    root = nn.Module()
    with patch.object(nn.Module, "set_dtype", repack._native_cast):
        loader._patch_mixed_precision_set_dtype(root)
    stock, root.a = _packed_pair(bias = True)
    _, root.b = _packed_pair(96)
    root.w = mx.array([1.0])
    assert set(root.a) == {"repacked", "bias"} and not root.a.trainable_parameters()
    read = root.a.__getitem__
    with patch.object(mx, "eval", side_effect = MemoryError):
        root.set_dtype(mx.float16)
        with pytest.raises(MemoryError):
            mx.eval(root.parameters())
    assert root.a.dtype == root.b.dtype == root.w.dtype == mx.float16
    stock.set_dtype(mx.float16)
    for model in (root, stock):
        def widen():
            model.set_dtype(mx.float32)
            return model.a.scales if model is root else model.scales
        scales = mx.compile(widen, inputs = model.state, outputs = model.state)()
        assert scales.dtype == mx.float32
    assert _same_bits(root.a.borrow(), (stock.weight, stock.scales, stock.biases))
    with patch.object(mx, "eval", side_effect = MemoryError):
        root.a.set_dtype(mx.float32, predicate = None)
    assert type(root.a) is nn.QuantizedLinear and read("weight") is root.a.weight and list(root.a) == list(stock)
    _, q = _packed_pair(bias = True)
    q.gain = mx.ones(1)
    assert type(q) is nn.QuantizedLinear and list(q) == [*stock, "gain"]


@metal_only
@pytest.mark.parametrize("child", ["_private", "proj"])
def test_stock_cast_predicates_can_rendezvous(monkeypatch, child):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event
    monkeypatch.setattr(repack, "_live", type(repack._live)())
    roots = [nn.Module(), nn.Module()]
    for root in roots:
        root.w = mx.array([1.0])
        setattr(root, child, _packed_pair()[1])
    def cast(root, dtype, predicate):
        with mx.stream(mx.new_stream(mx.gpu)):
            root.set_dtype(dtype, predicate)
            mx.eval(root.parameters())
    with ThreadPoolExecutor(2) as pool:
        barrier = Barrier(2, timeout = 3)
        list(pool.map(lambda r: cast(r, mx.float16, lambda d: barrier.wait() >= 0 and d != mx.uint32), roots))
        assert all(r.w.dtype == mx.float16 for r in roots)
        if child == "proj":
            assert all(r.proj.dtype == mx.float16 for r in roots)
            entered, finished = Event(), Event()
            def reject(d):
                if d == mx.uint32:
                    entered.set()
                    finished.wait(0.75)
                return False
            first = pool.submit(cast, roots[0].proj, mx.float32, reject)
            assert entered.wait(3)
            pool.submit(cast, roots[0].proj, mx.bfloat16, lambda d: d != mx.uint32).result(5)
            finished.set()
            first.result(5)
            assert roots[0].proj.dtype == mx.bfloat16
    for root in roots:
        del root[child]
    assert not repack._live
    monkeypatch.setattr(repack, "_cast_repacked", lambda *args: pytest.fail("inactive hook walked the root"))
    root.set_dtype(mx.float32)


@metal_only
def test_repacked_lane_uses_stock_first_use_verdict(monkeypatch):
    mx.random.seed(17)
    p, q = _packed_pair(1024, mx.float16, k = 2048)
    x = mx.random.normal((8, 2048), key = mx.random.key(7)).astype(q.dtype)
    native = p(x)
    assert not _same_bits([native], [matmul.lane_qmm(x, p.weight, p.scales, p.biases, 64, 4)])
    p.__class__ = inference._lane_module_class(nn.QuantizedLinear)
    p._unsloth_lane_qmm = q._unsloth_lane_qmm = p._unsloth_lane_verify_scopes = q._unsloth_lane_verify_scopes = 1
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    assert _same_bits([mx.compile(q)(x)], [mx.compile(p)(x)]) and not inference._NAX_QMM_VERIFIED
    with monkeypatch.context() as patch:
        patch.setattr(matmul, "lane_qmm_supported", lambda *args: False)
        assert _same_bits([q(x)], [native]) and not inference._NAX_QMM_VERIFIED
    monkeypatch.setattr(inference, "_nax_qmm_matches_native", lambda *args: False)
    assert _same_bits([p(x), q(x)], [native, native])
    key = inference._small_m_runtime_key(inference._LANE_QMM_ROUTE, len(x), *q.logical_shape, q.group_size,
                                         q.bits, x.dtype, False)
    assert inference._NAX_QMM_VERIFIED == {key: False}
    q._unsloth_repacked_prefill_covered = True
    with monkeypatch.context() as refused:
        refused.setattr(matmul, "lane_packed_simd_qmms", lambda *a, **kw: pytest.fail("overrode the refusal"))
        refused.setattr(matmul, "_lane_tensor_launch", lambda *a, **kw: pytest.fail("overrode the refusal"))
        assert inference._lane_rows(q, x, q._lane_bindings, packed = True) is None and _same_bits([q(x)], [native])
    with monkeypatch.context() as patch:
        patch.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "0")
        patch.setattr(matmul, "qmv_rows", lambda *args, **kwargs: pytest.fail("disabled exact reader"))
        assert _same_bits([q(x[:1])], [p(x[:1])])
    call = nn.QuantizedLinear.__call__
    monkeypatch.setattr(nn.QuantizedLinear, "__call__", lambda self, v: call(self, v) * 2)
    assert _same_bits([q(x[:m]) for m in (1, 8)], [p(x[:m]) for m in (1, 8)])


@metal_only
@pytest.mark.parametrize("reader", ["staged", "batched", "lane", "joint", "qmv", "one-row", "dense", "int8"])
def test_repacked_launches_honor_stock_refusal(monkeypatch, reader):
    n, k, dtype = 2048, 2048, mx.bfloat16
    p, q = _packed_pair(n, dtype, True, k)
    tile = q.repacked
    m = {"staged": 1024, "batched": 1024, "dense": 1024, "joint": 16, "qmv": 3, "one-row": 1}.get(reader, 8)
    x = mx.ones((m, k), dtype)
    fail = lambda *a, **kw: pytest.fail(f"launched refused {reader} reader")
    if reader in ("staged", "batched"):
        monkeypatch.setattr(repack, "_REPACKED_STAGED_VERIFIED", {(m, n, k, 64, 4, dtype): False})
        monkeypatch.setattr(repack, "_repacked_staged_kernel", fail)
        if reader == "batched":
            assert repack.repacked_batched_qmm(mx.concatenate([x, x]), tile, m) is None
        else:
            monkeypatch.setattr(repack, "native_qmm_staged", lambda *a: True)
            monkeypatch.setattr(repack, "_REPACKED_QMM_VERIFIED", {(n, k, 64, dtype, 4): True})
            q._unsloth_repacked_prefill_covered = True
            family = (n, k, 4, 64, "affine", dtype, mx.uint32, dtype, dtype)
            monkeypatch.setattr(inference, "_DENSE_QMM_VERIFIED", {family: False})
            bindings = inference._resolved_bindings(inference._DENSE_QMM_CONTRACT)
            assert _same_bits([inference._dense_linear(q, x, bindings, repack.RepackedLinear._native)],
                              [inference._dense_linear(p, x, bindings, type(p).__call__)])
    elif reader in ("lane", "joint"):
        route = inference._LANE_QMM_ROUTE
        if reader == "joint":
            monkeypatch.setattr(nax, "nax_available", lambda: True)
        width = n // 2 if reader == "joint" else n
        key = inference._small_m_runtime_key(route, m, width, k, 64, 4, dtype, False)
        monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {key: False})
        if reader == "lane":
            for name in ("_lane_tensor_launch", "lane_packed_simd_qmms"):
                monkeypatch.setattr(matmul, name, fail)
            assert matmul.lane_packed_qmms(x, [tile], 64) is None
        else:
            s = _qlinear(k, 48, dtype = dtype)
            _, z = _packed_pair(width, dtype, False, k)
            scalar = (s.weight, s.scales, s.biases)
            monkeypatch.setattr(matmul, "_gdn_input_qmm_kernel", fail)
            assert matmul.joint_gdn_inputs(x, (tile, z.repacked), (scalar, scalar)) is None
    elif reader in ("qmv", "one-row"):
        monkeypatch.setattr(inference, "_QMV_ROWS_LAYOUTS", {})
        read = repack.repacked_one_row(64)
        if reader == "one-row":
            mx.eval(read(x, tile))
        monkeypatch.setitem(inference._QMV_ROWS_LAYOUTS, (dtype, 64, 4, p.weight.shape), False)
        if reader == "qmv":
            monkeypatch.setattr(matmul, "_qmv_rows_kernel", fail)
            assert matmul.qmv_rows(x, tile, None, None, 64, 4) is None
        else:
            native = mx.quantized_matmul(x, p.weight, p.scales, p.biases, transpose = True, group_size = 64, bits = 4)
            launches = set()
            token = matmul.packed_launches.set(launches)
            try:
                assert _same_bits([read(x, tile)], [native])
            finally:
                matmul.packed_launches.reset(token)
            assert (matmul._packed_native_qmv_kernel, dtype) in launches
    elif reader == "dense":
        family = (n, k, 4, 64, "affine", dtype, mx.uint32, dtype, dtype)
        monkeypatch.setattr(inference, "_DENSE_QMM_VERIFIED", {family: False})
        monkeypatch.setattr(matmul, "_packed_dequantize_kernel", fail)
        assert matmul.packed_dequantize(tile, 64, dtype, dense_key = (inference._dense_qmm_rows(m, n, k), *family)) is None
    else:
        monkeypatch.setattr(inference, "_NAX_INT8_QMM_VERIFIED", {("dense", n, k, 64, 4, dtype): False})
        monkeypatch.setattr(nax, "_int8_qmm", fail)
        assert repack.repacked_prefill_qmm("int8", 64)(x, tile) is None


@metal_only
def test_repacked_split_bias_gradient(monkeypatch):
    p, q = _packed_pair(64, mx.float16, True, 2048)
    p.__class__ = inference._lane_module_class(nn.QuantizedLinear)
    p._unsloth_lane_qmm = q._unsloth_lane_qmm = p._unsloth_lane_verify_scopes = q._unsloth_lane_verify_scopes = 1
    x = mx.random.normal((2, 19, 2048), key = mx.random.key(7)).astype(q.dtype)
    cot = mx.zeros((38, 64), q.dtype)
    cot[0, 0], cot[32, 0], cot[33, 0] = 4096, -4096, 1
    def bias_grad(layer):
        layer.unfreeze(keys = "bias")
        return nn.value_and_grad(layer, lambda: (layer(x) * cot.reshape(2, 19, 64)).sum())()[1]["bias"]
    for v in (x[:1, :1], x[:1, :4], x):
        assert _same_bits([q(v)], [p(v)])
    assert _same_bits([bias_grad(p), bias_grad(q)], [mx.zeros_like(p.bias)] * 2)
    product = inference._nax_small_m_qmm
    for reject, launched in ((True, []), (False, [])):
        def exit_scope(layer, block, *args):
            launched.append(block.shape[0])
            if reject:
                return None
            y = product(layer, block, *args)
            del layer.__dict__["_unsloth_lane_qmm"]
            return y
        monkeypatch.setattr(inference, "_nax_small_m_qmm", exit_scope)
        assert _same_bits([p(x), q(x)], [nn.QuantizedLinear.__call__(p, x)] * 2)
        assert launched == ([32, 6] * 2 if reject else [32, 32])


@nax_only
@pytest.mark.parametrize("scope, rows, reader", [("plain", 184, "repacked_staged_qmm"), ("plain", 128, "repacked_staged_qmm"),
                                                 ("plain", 64, None), ("prefill", 1024, "repacked_staged_qmm"),
                                                 ("int8", 184, "_int8_qmm"), ("plain_batched", 184, "repacked_staged_qmm")])
@pytest.mark.parametrize("dtype, bits", [(mx.float16, 4), (mx.bfloat16, 4), (mx.bfloat16, 8)])
def test_repacked_wide_readers_and_derivatives(monkeypatch, scope, rows, reader, dtype, bits):
    monkeypatch.setattr(repack, "_REPACKED_QMM_VERIFIED", {})
    monkeypatch.setattr(repack, "_REPACKED_STAGED_VERIFIED", {})
    for name in ("_DENSE_QMM_VERIFIED", "_NAX_INT8_QMM_VERIFIED"):
        monkeypatch.setattr(inference, name, {})
    p, q = _packed_pair(2048, dtype, True, 2048, bits)
    batch = 2 if scope == "plain_batched" else 1
    model, (x, c) = nn.Module(), (mx.random.normal((batch, rows, 2048), key = mx.random.key(i)).astype(q.dtype) for i in (1, 2))
    model.stock, model.tile = p, q
    if scope == "int8" and dtype == mx.float16:
        reader = "repacked_staged_qmm"
    source = nax if reader == "_int8_qmm" else repack if reader == "repacked_staged_qmm" else matmul
    with contextlib.ExitStack() as scopes:
        if not scope.startswith("plain"):
            scopes.enter_context(inference.nax_quantized_linear(model, scope == "int8"))
            scopes.enter_context(inference.dense_prefill_linear(model))
        mx.eval(q(x))   # settles first-use checks; split-K and batched calls never reach the stand-in
        assert reader or not repack._REPACKED_QMM_VERIFIED
        with patch.object(matmul, "lane_unpack", wraps = matmul.lane_unpack) as borrows:
            assert _same_bits([q(x)], [p(x)]) and borrows.call_count == (reader is None)
        derivatives = []
        for layer in (p, q):
            with patch.object(source, reader or "lane_unpack", wraps = getattr(source, reader or "lane_unpack")) as read:
                derivatives.append(mx.grad(lambda v: (layer(v) * c).astype(mx.float32).sum())(x))
                try:
                    derivatives.append(mx.jvp(layer, [x], [c])[1][0])
                except (ValueError, RuntimeError) as error:
                    assert "jvp" in str(error).lower()
                    derivatives.append(None)
            assert read.called or layer is p
    vjp_only = scope == "int8" and dtype == mx.bfloat16
    assert _same_bits(derivatives[:1], derivatives[2:3]) and (derivatives[1] is None) == vjp_only
    assert derivatives[1] is derivatives[3] is None or _same_bits(derivatives[1:2], derivatives[3:])


@metal_only
def test_stock_probe_comparisons_raise_a_failed_command_buffer(monkeypatch):
    def failed():
        raise RuntimeError(matmul._FAILED_BUFFER)
    a = mx.arange(8).astype(mx.bfloat16)
    monkeypatch.setattr(mx, "synchronize", failed)
    assert matmul._settled_equal(a, a) and repack._same(a, a)   # a match needs no synchronize
    for compare in (matmul._settled_equal, repack._same):
        with pytest.raises(RuntimeError, match = "Command buffer execution failed"):
            compare(a, a + 1)
    if _stock_qmm_mirrored():
        monkeypatch.setattr(repack, "_stock_split_budget", lambda: 96)
        assert repack._native_qmm_splits(64, 2048, 2048, 64) == -2
        assert repack._native_qmm_splits(192, 2048, 2048, 64) == 1


@nax_only
@pytest.mark.skipif(not _stock_qmm_mirrored(), reason = "pinned MLX offset dispatch")
def test_repacked_staged_first_use_rejects_an_offset_mismatch(monkeypatch):
    import numpy as np
    _, tile = _packed_pair(2048, k = 2048)
    x = mx.random.normal((320, 2048), key = mx.random.key(31)).astype(tile.dtype)
    monkeypatch.setattr(repack, "_REPACKED_QMM_VERIFIED", {})
    launch, calls = repack.repacked_staged_qmm, []
    def checked(values, *args, **kwargs):
        calls.append(values)
        result = launch(values, *args, **kwargs)
        return result + 1 if len(calls) == 2 else result
    monkeypatch.setattr(repack, "repacked_staged_qmm", checked)
    assert not repack.repacked_qmm_ready(tile, x)
    assert len(calls) == 2 and _same_bits(calls, [x, x])
    assert [np.asarray(v.view(mx.uint16), copy = False).ctypes.data % 16 for v in calls] == [0, 2]
    assert not repack.repacked_qmm_ready(tile, x)
    assert len(calls) == 2


@nax_only
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("n,k,rows", [(5120, 6144, 5), (5120, 6144, 6), (5120, 6144, 8), (5120, 6144, 13), (8256, 2048, 32),
                                      (2048, 2048, 8)],
                         ids = ["vector", "byte-code-nax", "wide", "split", "unsplit", "no-short-batched-sample"])
def test_repacked_short_prefill_keeps_native_bits(monkeypatch, n, k, rows, bits):
    monkeypatch.setattr(repack, "_verified", {})
    if n == k == 2048:
        monkeypatch.setattr(repack, "prefill_prepare", lambda p, x, w, prepare = repack.prefill_prepare: prepare(p, x[:62], w))
    stock = _qlinear(k, n, bias = True, bits = bits, freeze = True)
    tile = repack.RepackedLinear.from_stock(stock)
    x = mx.random.normal((1, rows, k), key = mx.random.key(rows)).astype(mx.bfloat16)
    batch_borrow = n != 8256
    borrow = batch_borrow and (bits == 4 or rows > 5)   # MLX reads 4-5 byte-code rows with qmv_wide
    with patch.object(matmul, "lane_unpack", wraps = matmul.lane_unpack) as unpack:
        assert _same_bits([tile(x)], [stock(x)]) and unpack.call_count == borrow
        batched = mx.concatenate([x, x + 0.25], axis = 0)
        assert _same_bits([tile(batched)], [stock(batched)]) and unpack.call_count == borrow + batch_borrow
        repack._verified.clear()
        assert _same_bits([tile(x)], [stock(x)]) and unpack.call_count == borrow + batch_borrow + 1


@nax_only
def test_repacked_prefill_checks_the_staged_route_on_unaligned_inputs(monkeypatch):
    import numpy as np
    stock = _qlinear(2048, 8192, freeze = True)
    tile = repack.RepackedLinear.from_stock(stock)
    staged = {rows for rows in range(2, 65) if repack._prefill_route(rows, 8192, 2048) == 1}
    if tile is None or not staged:
        pytest.skip("no staged prefill route for this shape")
    for cache in ("_verified", "_checked_until", "_batched_verified"):
        monkeypatch.setattr(repack, cache, {})
    launch = repack.repacked_staged_qmm
    def unaligned_differs(values, *args, **kwargs):
        y = launch(values, *args, **kwargs)
        return y + 1 if np.asarray(values.view(mx.uint16), copy = False).ctypes.data % 16 else y
    monkeypatch.setattr(repack, "repacked_staged_qmm", unaligned_differs)
    repack.prefill_prepare(tile, mx.random.normal((64, 2048), key = mx.random.key(1)).astype(mx.bfloat16),
                           (stock.weight, stock.scales, stock.biases))
    verified = repack._verified[repack.prefill_key(tile, mx.bfloat16)]
    assert verified and not verified & staged


@nax_only
def test_repacked_routes_follow_stock_dispatch_probes(monkeypatch):
    stock = lambda x, weights: mx.quantized_matmul(x, *weights, transpose = True, group_size = 64, bits = 4)
    weights = lambda n, k, bits=4: mx.quantize(
        mx.random.uniform(shape = (n, k), key = mx.random.key(n + k)).astype(mx.bfloat16), group_size = 64, bits = bits)
    with monkeypatch.context() as unprobed:
        unprobed.setattr(repack, "_VECTOR_LIMITS", [])
        unprobed.setattr(repack.nax, "nax_available", lambda: False)
        assert repack._prefill_route(2, 5120, 6144) == -1
    assert repack._prefill_route(2, 5120, 6144) == 0 and repack._prefill_route(2, 5120, 5120) == 0
    with monkeypatch.context() as byte_only:
        byte_only.setattr(repack, "_resident_wide", lambda *a: pytest.fail("4-bit reader on 8-bit codes"))
        inputs = mx.random.normal((2, 1, 5120), key = mx.random.key(4)).astype(mx.bfloat16)
        mx.eval(repack._prefill_project(inputs, matmul.lane_pack(*weights(5120, 5120, 8), 64, bits = 8), 8))
    # Other shapes of each size class leave qmv_wide at the probed limit (an odd group count keeps stock off qmv_nax).
    for size in (2048, 4096, 8192):
        w = weights(size, size - 64)
        tile, x = matmul.lane_pack(*w, 64), mx.random.normal((64, size - 64), key = mx.random.key(size)).astype(mx.bfloat16)
        limit = repack._vector_limit(size, size - 64)
        assert [_same_bits([repack._wide_product(x[:rows], tile)], [stock(x[:rows], w)])
                for rows in (limit - 1, limit)] == [True, False], size
    # Stock scales the probed budget with K up to 256 threadgroups: it splits up to most tiles and runs unsplit past it.
    for k in (4096, 8192):
        x = mx.random.normal((64, k), key = mx.random.key(k)).astype(mx.bfloat16)
        most = min(256, repack._stock_split_budget() * (k // 2048)) // 2
        for tiles in (most, most + 1):
            w = weights(64 * tiles, k)
            unsplit = _same_bits([repack.repacked_staged_qmm(x, matmul.lane_pack(*w, 64), 64, 4, record = False)], [stock(x, w)])
            assert unsplit == (repack._native_qmm_splits(64, 64 * tiles, k, 64) == 1) == (tiles > most), (k, tiles)


@nax_only
def test_repacked_batched_singletons(monkeypatch):
    assert "wrow + ulong(g) * (32 * group_size * bits / 8 + 64 * int(sizeof(T)))" in repack._prefill_header(True)
    assert "rows + ulong(batch) * Tm * K, y + ulong(batch) * Tm * N" in repack._PREFILL_BATCH_WIDE
    mx.random.seed(17)
    stock = _qlinear(5120, 5120, freeze = True)
    tile = repack.RepackedLinear.from_stock(stock)
    x = mx.random.normal((2, 2, 2, 5120), key = mx.random.key(13)).astype(mx.bfloat16)
    strided = x[:, :, 1:2]
    contiguous = mx.contiguous(strided)
    assert not _same_bits([stock(strided)], [stock(contiguous)])
    with patch.object(matmul, "lane_unpack", wraps = matmul.lane_unpack) as borrows:
        with monkeypatch.context() as resident:
            resident.setattr(tile, "_storage_lock", None)
            for sample in (strided[:1].reshape(2, 1, 5120), contiguous[:1], strided[:1]):
                assert _same_bits([tile(sample)], [stock(sample)])
            cache = repack._compiled_project
            assert cache((5120, 5120)) is not cache((6144, 5120))
            cache.cache_clear()
            repack._resident_routes.cache_clear()
            tile._publish_serving()
            resident.setattr(repack, "_DECODE_SUBMIT_BYTES", tile.repacked.nbytes)
            wide = x.reshape(8, 1, 5120)
            gaps = x.reshape(4, 2, 5120)[:, :1]
            with (patch.object(repack, "_resident_wide", wraps = repack._resident_wide) as shared,
                  patch.object(repack, "_batch_wide", wraps = repack._batch_wide) as generic,
                  patch.object(mx, "async_eval", wraps = mx.async_eval) as submit):
                resident_rows = (2, 3)
                for rows in resident_rows:
                    batch = types.SimpleNamespace(uids = list(range(rows)))
                    sample = gaps[:rows]
                    for inputs in (sample, mx.contiguous(sample), mx.broadcast_to(sample[:1], sample.shape)):
                        generator = types.SimpleNamespace(_generation_batch = batch, next = lambda: tile(inputs))
                        assert _same_bits([generate._next_vlm_batch(generator)], [stock(inputs)])
                assert [call.args[0].shape[0] for call in shared.call_args_list] == list(resident_rows)
                assert not generic.call_count and submit.call_count == 3 * len(resident_rows)
        assert not borrows.called
        model = nn.Module()
        model.stock, model.tile = stock, tile
        with inference.nax_quantized_linear(model, False):
            assert _same_bits([tile(wide)], [stock(wide)])
        assert borrows.call_count == 1
        for sample in (strided.reshape(4, 1, 5120), contiguous, strided, -wide):
            assert _same_bits([tile(sample)], [stock(sample)])
        assert borrows.call_count == 5
    codes = mx.zeros((32, 64), mx.uint32)
    scales = mx.full((32, 8), 2.0 ** 110, mx.bfloat16)
    weights = codes, scales, mx.ones_like(scales)
    k = mx.arange(512)
    row = (2.0 ** 30 * ((k == 0).astype(mx.float32) - (k == 256)) + (k == 128)).astype(mx.bfloat16)
    inputs = mx.stack([row, -row])[:, None]
    expected = mx.quantized_matmul(inputs, *weights, transpose = True, group_size = 64, bits = 4)
    assert _same_bits([repack._prefill_project(inputs, matmul.lane_pack(*weights, 64), 4)], [expected])


@nax_only
@pytest.mark.skipif(not _stock_qmm_mirrored(), reason = "pinned MLX local NAX dispatch")
def test_repacked_strided_batch_uses_local_wide_reader(monkeypatch):
    stock = _qlinear(2048, 4096, freeze = True)
    tile = repack.RepackedLinear.from_stock(stock)
    assert tile is not None
    x = mx.random.normal((17, 9, 2048), key = mx.random.key(19)).astype(tile.dtype)[:, :8]
    n, k = tile.logical_shape
    monkeypatch.setitem(repack._batched_verified, repack.prefill_key(tile, tile.dtype), False)
    assert repack._prefill_route(8, n, k) == -1 and repack.prefill_ready(tile, x)
    wide = [repack._prefill_product(rows, tile.repacked, 0, 4) for rows in x]
    with (patch.object(repack, "_batch_wide", wraps = repack._batch_wide) as read,
          patch.object(matmul, "lane_unpack", wraps = matmul.lane_unpack) as borrow):
        got = tile(x)
        assert _same_bits([got], [mx.stack(wide)]) and not borrow.called
        read.assert_called_once()
        assert read.call_args.args[3:5] == (False, True)
    assert _same_bits([got], [stock(x)])
    columns = mx.random.normal((17, 8, 4096), key = mx.random.key(13)).astype(tile.dtype)[..., ::2]
    assert repack.prefill_ready(tile, columns)
    assert _same_bits([tile(columns)], [stock(columns)])


@nax_only
def test_repacked_conversion_warms_and_covers_staged_prefill(monkeypatch):
    monkeypatch.setattr(repack, "_REPACKED_QMM_VERIFIED", {})
    monkeypatch.setattr(repack, "_REPACKED_STAGED_VERIFIED", {})
    convert = repack.RepackedLinear.from_stock
    p = _qlinear(2048, 8192)
    with patch.object(matmul, "lane_unpack", wraps = matmul.lane_unpack) as unpack:
        q = convert(p)
        assert q is not None and unpack.call_count == 1
    x = mx.random.normal((1024, 2048), key = mx.random.key(9)).astype(q.dtype)
    with patch.object(matmul, "lane_unpack", wraps = matmul.lane_unpack) as unpack:
        assert _same_bits([q(x)], [p(x)]) and not unpack.called
    p = _qlinear(2048, 2048)
    monkeypatch.setattr(repack, "_REPACKED_QMM_VERIFIED", {})
    with patch.object(repack, "_verify_projection", wraps = repack._verify_projection) as verify:
        assert convert(p, require_prefill = True) is None
    assert verify.call_count == 1 and type(p) is nn.QuantizedLinear and set(p) == {"weight", "scales", "biases"}
    q = convert(p)
    assert q is not None
    x = mx.random.normal((1, 4096, 2048), key = mx.random.key(9)).astype(p.scales.dtype)
    assert all(_same_bits([q(x[:, :m])], [p(x[:, :m])]) for m in (1, 8, 33, 64, 65, 96, 128, 129, 256, 4096))
    with patch.object(repack.matmul, "lane_unpack", wraps = repack.matmul.lane_unpack) as unpack:
        assert _same_bits([q(x)], [p(x)]) and not unpack.called


@nax_only
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("corrupt", ["lane_unpack", "lane_packed_qmms", "qmv_rows", "packed_native_qmv", "verifier",
                                     "packed_dequantize", "staged", "int8"])
def test_repacked_per_weight_verification(monkeypatch, corrupt, bits):
    from mlx.utils import tree_map
    p, _ = _packed_pair(2048, k = 2048, bits = bits) if corrupt == "staged" else _packed_pair(bits = bits)
    assert repack.RepackedLinear.from_stock(p) is not None
    p.gain = mx.ones(1)
    assert repack.RepackedLinear.from_stock(p.freeze()) is None
    del p["gain"]
    if corrupt == "verifier":
        kernel = repack._verify_kernel
        monkeypatch.setattr(repack, "_verify_kernel", lambda *a: lambda **k: [y + 1 for y in kernel(*a)(**k)])
    elif corrupt in ("staged", "int8"):
        reader = repack.repacked_prefill_qmm
        monkeypatch.setattr(repack, "repacked_prefill_qmm",
                            lambda r, g, **kw: (lambda x, t: reader(r, g, **kw)(x, t) + 1)
                            if r == corrupt else reader(r, g, **kw))
    else:
        original = getattr(repack.matmul, corrupt)
        monkeypatch.setattr(repack.matmul, corrupt, lambda *a, **kw: tree_map(lambda x: x + 1, original(*a, **kw)))
    assert repack.RepackedLinear.from_stock(p) is None


@nax_only
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_repacked_lane_loaded_codes_repeat_the_stock_layout_reader(bits, group_size):
    keys = mx.random.split(mx.random.key(bits + group_size), 3)
    k = 16 * group_size
    x = mx.random.normal((32, k), key = keys[0]).astype(mx.bfloat16)
    w, scales, biases = mx.quantize(mx.random.normal((96, k), key = keys[1]).astype(x.dtype), group_size = group_size, bits = bits)
    tile = matmul.lane_pack(w, scales, biases, group_size, bits = bits)
    for m in (5, 8, 9, 16, 17, 32):
        y = matmul.lane_packed_qmms(x[:m], [tile], group_size, bits = bits, record = False)[0]
        assert _same_bits([y], [matmul.lane_packed_reference(x[:m], w, scales, biases, group_size, bits)])
        if (bits, group_size) == (4, 64):   # the float sums, before any rounding to the activations' type
            y = matmul.lane_packed_qmms(x[:m], [tile], 64, output_dtype = mx.float32, record = False)[0]
            assert _same_bits([y], [matmul.lane_qmm(x[:m], w, scales, biases, 64, 4, output_dtype = mx.float32)])
    if bits == 8:
        assert matmul.lane_packable(1024, 5120, 64, 8, "affine", mx.bfloat16)
        assert not matmul.lane_packable(1024, 5120, 64, 8, "affine", mx.float16)
        assert matmul._lane_packed_simdgroups(5120, 64, 8) == 8 < matmul._lane_tensor_simdgroups(5120, 64, 8)
        p = _qlinear(5120, 1024, bits = 8, group_size = group_size)
        q = repack.RepackedLinear.from_stock(p)
        assert q is not None
        x8 = mx.random.normal((32, 5120), key = mx.random.key(3)).astype(q.dtype)
        t8 = q.repacked.reshape(1024, -1)
        rows = {m: matmul.lane_packed_qmms(x8[:m], [t8], group_size, bits = 8, record = False)[0] for m in (5, 8, 9, 16, 17, 32)}
        for m, y in rows.items():
            assert _same_bits([y], [matmul.lane_packed_reference(x8[:m], p.weight, p.scales, p.biases, group_size, 8)])
            assert _same_bits([y], [rows[32][:m]])


@nax_only
def test_repacked_probe_checks_each_launch(monkeypatch):
    with patch.object(matmul, "lane_qmm", wraps = matmul.lane_qmm) as stock:
        matmul.probe_lane_qmm()
    assert {5, 6, 7, 8}.issubset(call.args[0].shape[0] for call in stock.call_args_list)
    with (patch.object(matmul, "lane_packed_qmms", wraps = matmul.lane_packed_qmms) as launched,
          patch.object(matmul, "qmv_rows", wraps = matmul.qmv_rows) as qmv):
        matmul.probe_lane_packed()
    checks = {(x.shape[0], x.dtype, w.shape[0], "prepared" if inputs else "staged" if staged else "inline")
              for (x, w, scales, _, _, _, inputs, staged), _ in qmv.call_args_list if scales is None}
    assert checks == {(m, d, n, kind) for kind in matmul.QMV_ROWS_KINDS for n in (64, 96)
                      for d in (mx.bfloat16, mx.float16) for m in (1, 4, matmul.QMV_ROWS_MAX, matmul.QMV_ROWS_STAGED_MAX)
                      if m <= matmul.qmv_rows_most(kind)}
    p, q = _packed_pair()
    bindings = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    monkeypatch.setattr(inference, "_nax_qmm_matches_native", lambda x, *args: x.shape[0] != 6)
    for projection, tile in ((q, q.repacked), (p, None)):
        for rows in (5, 6, 7, 8):
            x = mx.random.normal((1, rows, 512), key = mx.random.key(rows)).astype(q.dtype)
            got = inference._nax_small_m_qmm(projection, x, bindings, inference._LANE_QMM_ROUTE, (1, 32), tile)
            assert (got is not None) == (rows != 6)
    assert len(inference._NAX_QMM_VERIFIED) == 8
    monkeypatch.setattr(matmul.nax, "kernel_probe_passed", lambda *args: False)
    monkeypatch.setattr(matmul, "lane_pack", lambda *args: pytest.fail("probe declined"))
    assert type(q).from_stock(p) is None
    seen = {(len(call.args[1]), call.args[0].dtype, call.args[0].shape[0]) for call in launched.call_args_list}
    assert seen == {(n, dtype, m) for n in (1, 2) for dtype in (mx.bfloat16, mx.float16) for m in (5, 6, 7, 8, 9, 16, 17, matmul.LANE_QMM_MAX_ROWS)}
    with patch.object(mx.fast, "metal_kernel", side_effect = lambda **kernel: lambda **_: kernel["source"]):
        assert "constexpr int M = 16;" in matmul._lane_tensor_launch.__wrapped__(16, (64,), 512, 64, 4, p.scales.dtype, p.scales.dtype, 8, "packed")()
        for reader, bits in (("packed", 4), ("scales", 4), ("bias", 8)):
            for rows in (3, 4, 5, 7, 8, 9):
                source = matmul._lane_tensor_launch.__wrapped__(rows, (64,), 1024, 64, bits, q.dtype, q.dtype, 16, reader)()
                assert (f"constexpr int M = {rows};" in source) == (5 <= rows <= 8)
                assert (matmul._LANE_PACKED_SHORT_REDUCE in source) == (reader == "packed" and 5 <= rows <= 8)


@metal_only
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_repacked_native_verifier_reads_each_operand(monkeypatch, dtype):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward
    from mlx_vlm.models.qwen4_exp.language import _QWEN4_BATCH_INVARIANT_FORWARD
    pairs = [_packed_pair(n, dtype) for n in (64, 96, 128)]
    single = _packed_pair(128, dtype, True)   # a biased projection never joins mlx-vlm's grouped launch
    assert repack.install_verify()
    stock = [p for p, _ in pairs]
    mixed = [[q if i != j else p for i, (p, q) in enumerate(pairs)] for j in (1, 0)]
    monkeypatch.setattr(repack.RepackedLinear, "borrow", lambda *args: pytest.fail("restored a native verifier operand"))
    for verify in (Qwen3_5BatchInvariantForward(), _QWEN4_BATCH_INVARIANT_FORWARD):
        for b in (1, 2):
            for t in (1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 32, 38):
                x = mx.random.normal((b, t, 512), key = mx.random.key(t)).astype(dtype)
                for converted in mixed:
                    assert _same_bits(verify._linears(converted, x), verify._linears(stock, x)), (b, t)
                assert _same_bits([verify._linear(single[1], x)], [verify._linear(single[0], x)]), (b, t)
    if dtype == mx.bfloat16:
        monkeypatch.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "0")
        x = mx.random.normal((1, 3, 512), key = mx.random.key(17)).astype(dtype)
        (k, _), (v, _), (p, q) = pairs
        with repack._serving_verifier(None, q._lane_bindings) as verify:
            expected = verify._linears((p, k, v), x)
            with patch.object(repack, "_verify_kernel", wraps = repack._verify_kernel) as launch:
                observed = verify._linears((q, k, v), x)
            assert [call.args[2] for call in launch.call_args_list] == [(128,)]
        assert _same_bits(observed, expected)


@metal_only
def test_repacked_one_row_gdn_group(monkeypatch):
    from mlx_vlm.models.qwen4_exp.language import _QWEN4_BATCH_INVARIANT_FORWARD as verify
    assert repack.install_verify()
    (p, q), (k, r) = _packed_pair(96, mx.float16), _packed_pair(64, mx.float16)
    b, a = (_qlinear(512, n, dtype = mx.float16, freeze = True) for n in (16, 8))
    x = mx.random.normal((1, 1, 512)).astype(mx.float16)
    expected = verify._linears((p, k, b, a), x)
    assert "_fused_decode_linears" in p and (not _nax_available() or repack.RepackedLinear.from_stock(p) is not None)
    monkeypatch.setattr(repack.RepackedLinear, "borrow", lambda *args: pytest.fail("restored a one-row operand"))
    for group in ((q, k, b, a), (p, r, b, a), (q, r, b, a)):
        out = verify._linears(group, x)
        assert len(out) == 4 and _same_bits(out, expected) and not any("_fused_decode_linears" in m for m in group)
    b.bias = mx.ones(16, mx.float16)   # mlx-vlm declines the biased group: each member runs its own call
    assert _same_bits(verify._linears((q, r, b, a), x), verify._linears((p, k, b, a), x))


@metal_only
def test_repacked_exact_verify_consumers(monkeypatch):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward
    from mlx_vlm.models import quantized_verifier as verifier
    assert repack.install_verify()
    with monkeypatch.context() as m:   # a class built before the packed eligibility is installed
        m.setattr(verifier, "_can_optimized_affine_linear", verifier._can_optimized_affine_linear._unsloth_exact_route_of)
        verify = inference._exact_verify_class(Qwen3_5BatchInvariantForward, "qwen3_5", "packed")()
    for name in ("serving", "plain_decode"):
        monkeypatch.setattr(inference._VERIFY_STATE, name, name == "serving", raising = False)
    monkeypatch.setattr(inference, "_VERIFY_VERDICTS", {})
    (p, q), (k, r) = _packed_pair(64, mx.float16, True, 1024), _packed_pair(96, mx.float16, k = 1024)
    assert inference._qmv_rows_kernel(q) is not None
    unpack = matmul.lane_unpack
    monkeypatch.setattr(matmul, "lane_unpack", lambda *a: pytest.fail("restored a verify operand"))
    for env, t in (("1", 5), ("0", 3), ("0", 16)):
        monkeypatch.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", env)
        x = mx.random.normal((2, t, 1024), key = mx.random.key(t)).astype(q.dtype)
        assert _same_bits([verify._linear(q, x), *verify._linears((q, r), x)],
                          [verify._linear(p, x), *verify._linears((p, k), x)]), t
    # Ineligible rows keep singleton arithmetic, including the packed fallback.
    monkeypatch.setattr(verifier, "_can_optimized_affine_linear", lambda linear, x: False)
    with patch.object(matmul, "lane_unpack", wraps = unpack) as restore:
        assert _same_bits([verify._linear(q, x)], [verify._linear(p, x)]) and not restore.called


@metal_only
def test_repacked_generation_scopes(monkeypatch):
    p, q = _packed_pair(2048, mx.float16, k = 2048)
    model = nn.Module()
    model.stock, model.tile = p, q
    x = mx.random.normal((3, 1, 2048)).astype(q.dtype)
    with inference.dense_prefill_linear(model), inference.singleton_quantized_decode(model):
        assert vars(q).get("_unsloth_dense_qmm_scopes") and vars(q).get("_unsloth_singleton_scopes")
        with patch.object(matmul, "lane_unpack", lambda *a: pytest.fail("restored a singleton operand")):
            assert _same_bits([q(x)], [p(x)])
    assert not vars(q).get("_unsloth_dense_qmm_scopes") and not vars(q).get("_unsloth_singleton_scopes")
    with inference.nax_quantized_linear(model, True), inference.dense_prefill_linear(model):
        assert ("_unsloth_nax_qmm_route" in vars(type(p))) == ("_unsloth_repacked_nax_call" in vars(q))
        for rows in (1, 3, 17, 128, 1024):
            x = mx.random.normal((1, rows, 2048), key = mx.random.key(rows)).astype(q.dtype)
            assert inference.prefill_route(p, rows) == inference.prefill_route(q, rows)
            with patch.object(matmul, "lane_unpack", wraps = matmul.lane_unpack) as restore:
                assert _same_bits([q(x)], [p(x)])
                assert restore.call_count <= (rows != 1)   # a multi-row call may borrow once
    assert type(q).__name__ == "RepackedLinear" and set(q) == {"repacked"}
    assert not {"_unsloth_repacked_nax_call", "_unsloth_nax_qmm_route", "_unsloth_nax_qmm_rows"} & set(vars(q))


@metal_only
def test_repacked_lane_splits_and_shared_launches(monkeypatch):
    p, q = _packed_pair(64, mx.float16, k = 1024)
    k, _ = _packed_pair(96, mx.float16, k = 1024)
    k.__class__ = p.__class__ = inference._lane_module_class(nn.QuantizedLinear)
    for m in (p, q, k):
        m._unsloth_lane_qmm = m._unsloth_lane_verify_scopes = 1
    bindings = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
    # A declined call is stock's on one borrow.
    for shape, launches in (((5, 8), 2), ((3, 11), 1), ((1, 40), 0)):
        x = mx.random.normal((*shape, 1024), key = mx.random.key(shape[1])).astype(q.dtype)
        with (patch.object(matmul, "lane_packed_qmms", wraps = matmul.lane_packed_qmms) as lane,
              patch.object(matmul, "lane_unpack", wraps = matmul.lane_unpack) as borrows):
            assert _same_bits([q(x)], [p(x)]) and lane.call_count == launches
            assert borrows.call_count == (launches != 2)
    x = mx.random.normal((1, 8, 1024), key = mx.random.key(3)).astype(q.dtype)
    monkeypatch.setattr(matmul, "lane_unpack", lambda *a: pytest.fail("restored a lane operand"))
    stock = [m(x) for m in (p, k, k)]
    assert _same_bits([q(x)], stock[:1])
    shared = inference._lane_projections((q, k, k), x, bindings)
    assert sorted(shared) == [0, 1, 2] and _same_bits([shared[i] for i in range(3)], stock)
    assert _same_bits(list(inference._lane_projections((p, k, k), x, bindings).values()), stock)


@nax_only
@pytest.mark.parametrize("isolated", [False, True])
def test_drafter_packing_checks_context_readers_and_restores_lane_dispatch(isolated):
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
    from unsloth_zoo.mlx import speculative
    model = DFlash2DraftModel.__new__(DFlash2DraftModel)
    nn.Module.__init__(model)
    class Attention(nn.Module):
        def _project_kv(self, x):
            """Project the context for the two readers."""
            return self.q_proj(x), self.k_proj(x)
    model.layers = [layer := nn.Module()]
    layer.self_attn, layer.mlp = Attention(), nn.Module()
    for name in ("k_proj", "v_proj", "q_proj", "o_proj"):
        n, k = {"k_proj": (8192, 2048), "q_proj": (1280, 2048)}.get(name, (1280, 4096))
        layer.self_attn[name] = projection = nn.QuantizedLinear(k, n, group_size = 64, bits = 4, bias = False)
        projection.set_dtype(mx.float16 if name == "o_proj" else mx.bfloat16)
    layer.mlp.gate_proj = nn.QuantizedLinear(2048, 512, group_size = 64, bits = 4, bias = False)  # packs whatever its size
    layer.mlp.gate_proj.set_dtype(mx.bfloat16)
    model.config = types.SimpleNamespace(target_layer_ids = (), block_size = 3)
    model.candidate_selector = None
    target = nn.Module().eval()
    vars(target)[inference._FAST_VERIFY_PIN] = True
    with contextlib.ExitStack() as patches:
        patches.enter_context(patch.object(DFlash2DraftModel, "bind"))
        verify = patches.enter_context(patch.object(repack, "_verify_calls", wraps = repack._verify_calls))
        if isolated:
            # Isolate the context verdict from the projection and target-verifier admission checks.
            patches.enter_context(patch.object(repack, "_verify_projection", return_value = True))
            patches.enter_context(patch.object(repack, "_verify_verifier", return_value = True))
        speculative._build_pinned(speculative.ContextDrafter, model, target, False, False, {})
    context_calls = [call for call in verify.call_args_list if getattr(call.args[0], "func", None) is Attention._project_kv]
    if isolated:
        call, = context_calls
        candidate, reference = (partial.args[0] for partial in call.args[:2])
        assert type(candidate.k_proj) is repack.RepackedLinear and isinstance(reference.k_proj, nn.QuantizedLinear)
        assert type(reference.k_proj) is not repack.RepackedLinear and call.kwargs["reference_first"]
        names = {"k_proj", "v_proj"}
        assert layer.self_attn.k_proj._unsloth_repacked_prefill_covered
    else:
        names = {"v_proj"}
    assert {name for name, p in layer.self_attn.items() if type(p) is repack.RepackedLinear} == names
    assert type(layer.mlp.gate_proj) is repack.RepackedLinear
    q = layer.self_attn.v_proj
    data = mx.random.normal((1, 16, 4096)).astype(mx.bfloat16)
    before = q(data)
    model.train().eval()
    assert type(q) is inference._lane_module_class(nn.QuantizedLinear)
    assert set(q) == {"weight", "scales", "biases"} and _same_bits([q(data)], [before])


@nax_only
def test_repacked_admission_leaves_stock_verdicts_unchanged(monkeypatch):
    for name in ("_verified", "_checked_until", "_batched_verified", "_serving_verified"):
        monkeypatch.setattr(repack, name, type(getattr(repack, name))())
    monkeypatch.setattr(repack, "_REPACKED_QMM_VERIFIED", {})
    monkeypatch.setattr(repack, "_REPACKED_STAGED_VERIFIED", {("existing",): False})
    stock, _ = _packed_pair(2048, k = 2048)
    caches = ("_NAX_QMM_VERIFIED", "_VERIFY_VERDICTS", "_QMV_ROWS_LAYOUTS", "_DENSE_QMM_VERIFIED")
    for name in caches:
        monkeypatch.setattr(inference, name, {("existing",): False})
    convert = repack.RepackedLinear.from_stock
    assert convert(stock, require_prefill = True) is None
    verify = repack._verify_verifier
    def refuse(*args):
        verify(*args)
        return False
    with contextlib.ExitStack() as patches:
        synthetic = patches.enter_context(patch.object(inference, "_nax_qmm_matches_native", return_value = True))
        patches.enter_context(patch.object(repack, "_verify_projection", return_value = True))
        patches.enter_context(patch.object(repack, "_verify_verifier", side_effect = refuse))
        q = convert(stock, require_prefill = True)
    assert any(c.args[0].shape[0] == 6 and c.args[1] is stock.weight for c in synthetic.call_args_list)
    assert q is None
    q = convert(stock)
    assert q is not None
    assert all(getattr(inference, name) == {("existing",): False} for name in caches)
    assert repack._REPACKED_STAGED_VERIFIED == {("existing",): False}
    live = mx.ones((1, 6, 2048), dtype = q.dtype)
    with patch.object(inference, "_nax_qmm_matches_native", return_value = False) as check:
        cold = repack._lane_shadow(stock, target = True)
        assert inference._lane_rows(cold, live, q._lane_bindings) is None
        assert check.call_count == 1 and check.call_args.args[1] is stock.weight
    import numpy as np
    rows = mx.ones((1, 8, 2048), stock.scales.dtype)
    key = (stock.scales.dtype, stock.group_size, stock.bits)
    monkeypatch.setattr(inference, "_NAX_QMM_VERIFIED", {})
    monkeypatch.setattr(inference, "_QMV_ROWS_LAYOUTS", {(*key, stock.weight.shape): True})
    def snapshot():
        state = {k: v.copy() if isinstance(v, (dict, set, list)) else v for k, v in vars(stock).items()}
        leaves = [(k, id(v), np.asarray(v.view(mx.uint8)).tobytes()) if isinstance(v, mx.array) else (k, v)
                  for k, v in stock.items()]
        return type(stock), state, leaves
    stock.__class__ = inference._lane_module_class(nn.QuantizedLinear)
    stock._unsloth_lane_qmm = stock._unsloth_lane_verify_scopes = 1
    with patch.object(inference, "_nax_qmm_matches_native", return_value = True):
        mx.eval(stock(rows))
        assert inference._lane_ready_key(stock, rows) in vars(stock)["_unsloth_lane_qmm_ready"]
        before, work, verdicts = snapshot(), inference.first_use_work(), inference._NAX_QMM_VERIFIED.copy()
        shadow = repack._shadow(stock)
        def reference(x):
            assert inference._qmv_rows_kernel(shadow) == key
            return shadow(x)
        assert repack._verify_calls(lambda x: None, reference, ((rows[:, :6], None),), reference_first = True) is None
        assert inference._lane_ready_key(shadow, rows[:, :6]) in vars(shadow)["_unsloth_lane_qmm_ready"]
        assert snapshot() == before and inference.first_use_work() == work
        assert inference._NAX_QMM_VERIFIED == verdicts and inference._QMV_ROWS_LAYOUTS == {(*key, stock.weight.shape): True}


@nax_only
@pytest.mark.parametrize("scopes", ["dense", "nax", "singleton", "lane"])
def test_pin_packing_preserves_open_dense_scopes(monkeypatch, scopes):
    monkeypatch.setattr(repack, "_calibrate_tile", lambda *args, **kwargs: 0)
    monkeypatch.setattr(repack, "cached", lambda key, run, *args: run())
    monkeypatch.setattr(repack, "worth_repacking", lambda *_: True)
    model, layer = nn.Module(), nn.Module()
    model.model, layer.self_attn, layer.mlp = nn.Module(), nn.Module(), nn.Module()
    model.model.layers = [layer]
    layer.mlp.switch_mlp = nn.Identity()
    stock, _ = _packed_pair(2048, k = 2048)
    layer.self_attn.q_proj = stock
    model.eval().freeze()
    monkeypatch.setattr(inference, "_lane_coverage", lambda *a: (None, None, [model], [stock]))
    monkeypatch.setattr(repack, "_REPACKED_QMM_VERIFIED", {})
    monkeypatch.setattr(repack, "_serving_verified", set())
    x = mx.random.normal((2, 1, 2048), key = mx.random.key(2)).astype(mx.bfloat16)
    singletons = mx.concatenate([stock(v[None]) for v in x])
    mx.eval(singletons)
    with contextlib.ExitStack() as stack:
        stack.enter_context(inference.nax_quantized_linear(model, scopes == "nax"))
        stack.enter_context(inference.dense_prefill_linear(model))
        names = ["_unsloth_dense_qmm_scopes"]
        if scopes == "nax":
            names.append("_unsloth_nax_qmm_scopes")
        if scopes in ("singleton", "lane"):
            stack.enter_context(inference.singleton_quantized_decode(model))
            names.append("_unsloth_singleton_scopes")
        if scopes == "lane":
            stack.enter_context(inference.row_invariant_lane_projections(model))
            names.append("_unsloth_lane_verify_scopes")
        flags = {name: vars(stock)[name] for name in names}
        assert type(stock) is not nn.QuantizedLinear
        assert inference.pin_fast_verify(model, True)
        assert layer.self_attn.q_proj is stock and type(stock) is repack.RepackedLinear
        assert all(vars(stock).get(k) == v for k, v in flags.items())
        if scopes == "singleton":
            with inference.singleton_quantized_decode(model):
                assert type(stock) is repack.RepackedLinear
                assert vars(stock)["_unsloth_singleton_scopes"] == 2
            assert type(stock) is repack.RepackedLinear
            assert vars(stock)["_unsloth_singleton_scopes"] == 1
            assert _same_bits([stock(x)], [singletons])
        if scopes == "nax":
            assert vars(stock)["_unsloth_repacked_nax_call"] is not None
    assert layer.self_attn.q_proj is stock and type(stock) is repack.RepackedLinear
    assert not (flags.keys() | {"_unsloth_repacked_nax_call"}) & vars(stock).keys()


@real_mlx_only
@pytest.mark.parametrize("bits,gs", [(5, 32), (6, 64), (8, 128)])
def test_draft_scan_copy(monkeypatch, bits, gs):
    head = _qlinear(512, 8448, bits = bits, group_size = gs, freeze = True)
    draft = inference._SparseDrafter(Mock(lm_head = head), None, None, ())
    owner = types.SimpleNamespace(weight_bytes = 123, tree_budget = types.SimpleNamespace(widest = 16))
    monkeypatch.setattr(mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(mx, "device_info", lambda: {"max_recommended_working_set_size": 2 * draft.scan_bytes()})
    monkeypatch.setattr(draft, "_head_probe", Mock(return_value = 1.))
    work = inference._FIRST_USE_WORK[0]
    draft.finish_trial(owner, True)
    assert inference._FIRST_USE_WORK[0] == work + 1
    dense = mx.dequantize(head.weight, head.scales, head.biases, gs, bits)
    half = mx.quantize(dense[:, :256], gs, 4)
    assert _same_bits(draft.compact.weights, half)
    assert owner.weight_bytes - 123 == draft.scan_bytes() == sum(w.nbytes for w in half)
    draft._head_probe.side_effect = [1.] * draft.HEAD_TIMINGS + [MemoryError()]
    draft.finish_trial(owner, True)
    assert draft.compact is None and draft._scan_ratio is None and owner.weight_bytes == 123


@apple_gpu_only
@pytest.mark.parametrize("bits,gs,rows", [(5, 32, 7), (6, 64, 15), (8, 128, 7)])
def test_draft_scan_rescoring(bits, gs, rows):
    head = _qlinear(512, 16384, bits = bits, group_size = gs, freeze = True)
    compact = inference._DraftHeadScan(head, 16384, 512)
    x = mx.random.normal((rows, 512), key = mx.random.key(rows)).astype(mx.bfloat16)
    source = head.weight, head.scales, head.biases
    half = mx.quantize(mx.dequantize(*source, gs, bits)[:, :256], gs, 4)
    ids = matmul.radix_shortlist(matmul.lane_qmm(x[:, :256], *half, gs, 4))
    groups = 4 if rows == 15 and not nax.nax_available() else 1
    exact = matmul._lane_indexed(x, *source, ids, gs, bits, simdgroups = groups)
    got = inference._sparse_head_candidates(head, x, inference._sparse_head_shape(head), compact = compact)
    assert _same_bits(got, (ids, exact))


def _build_scan_drafter(monkeypatch, *, bits = 6, fast = True, block = 16, quantization = None, attention = True, experts = False):
    from mlx.utils import tree_flatten
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

    from unsloth_zoo.mlx import speculative

    extra = {"layer_types": ["sliding_attention"] * 2, "sliding_window": 32} if hasattr(DFlash2DraftModel, "_window_context") else {}
    model = DFlash2DraftModel(DFlash2Config(hidden_size = 256, intermediate_size = 256, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64, vocab_size = 2048,
        block_size = block, mask_token_id = 0, target_layer_ids = [0], num_target_layers = 1,
        conv_kernel_size = 3, conv_group_size = 64, selector_rank = 16, selector_top_k = 16, **extra)).eval()
    model.set_dtype(mx.bfloat16)
    base = sum(a.nbytes for _, a in tree_flatten(model.parameters()))
    target = nn.Module()
    target.config = types.SimpleNamespace(hidden_size = 256, num_hidden_layers = 1, vocab_size = 2048)
    target._config = {"quantization": quantization}
    target.rollback_speculative_cache = Mock()
    target.embed_tokens = nn.Embedding(2048, 256)
    target.lm_head = _qlinear(256, 2048, bits = bits) if bits else nn.Linear(256, 2048, bias = False)
    target.set_dtype(mx.bfloat16)
    target.eval()
    if experts:
        target.switch_mlp = nn.Module()
    monkeypatch.setattr(inference, "attention_tree_target", lambda *_: attention)
    monkeypatch.setattr(inference, "fast_verify_covers", lambda *_: False)
    owner = speculative._built(speculative.ContextDrafter, model, target, lazy = not bits, fast_verify = fast)
    assert isinstance(owner._draft, inference._SparseDrafter) and owner._draft.compact is None
    return owner, base


@apple_gpu_only
def test_draft_scan_sizing(monkeypatch):
    quant = {"bits": 4, "group_size": 64, "language_model.lm_head": {"bits": 6, "group_size": 32}}
    owner, base = _build_scan_drafter(monkeypatch, bits = None, quantization = quant)
    assert owner.weight_bytes == base + 2048 * 4 * 20
    assert owner._draft.scan_bytes() == 0
    quant["language_model.lm_head"] = {"bits": 6}
    owner, base = _build_scan_drafter(monkeypatch, bits = None, quantization = quant)
    assert owner.weight_bytes == base + 2048 * 2 * 36
    for options in ({"bits": None}, {"bits": None, "quantization": {"bits": 4, "group_size": 64}},
                    {"bits": 4}, {"fast": False}, {"block": 8}):
        owner, base = _build_scan_drafter(monkeypatch, **options)
        assert owner.weight_bytes == base
    monkeypatch.setattr(inference, "predraft_attention", lambda _: 16)
    for language, experts, block in ((False, False, 8), (True, False, 8), (True, True, 8), (True, False, 16)):
        monkeypatch.setattr(inference, "_lane_coverage", Mock(return_value = (None, None, [1] if language else [], [])))
        owner, base = _build_scan_drafter(monkeypatch, bits = None, block = block, quantization = quant,
                                          attention = False, experts = experts)
        assert owner.wide_rows == 0
        assert owner.weight_bytes == base + (2048 * 2 * 36 if language and not experts and block == 8 else 0)


@apple_gpu_only
def test_draft_scan_timings(monkeypatch):
    owner, _ = _build_scan_drafter(monkeypatch, block = 8)
    owner.tree_budget = types.SimpleNamespace(widest = 16)
    draft = owner._draft
    with patch.object(inference, "_sparse_head_candidates", wraps = inference._sparse_head_candidates) as probes:
        first = draft.head_seconds()
        draft.finish_trial(owner, True)
        assert draft._scan_ratio > 0 and draft._head_seconds == [first]
        assert draft.head_seconds(True) == min(draft._head_seconds) and len(draft._head_seconds) == 2
        calls = 3 * draft.HEAD_TIMINGS
        assert [c.args[1].shape[1] for c in probes.call_args_list] == [7] * 3 + [15] * (2 * calls) + [7] * 3
        assert [c.args[4] for c in probes.call_args_list] == [None] * (calls + 3) + [draft.compact] * calls + [None] * 3
    with patch.object(mx, "default_device", return_value = mx.cpu):
        assert draft.head_seconds(True) is None
    with (patch.object(inference, "_sparse_head_candidates", return_value = (mx.ones(1), mx.zeros(1))) as scores,
          patch.object(mx, "eval") as evaluate):
        assert draft.head_seconds() == min(draft._head_seconds) and not scores.called
        for _ in range(draft.HEAD_TIMINGS):
            draft.head_seconds(True)
        assert len(draft._head_seconds) == draft.HEAD_TIMINGS
        assert evaluate.called and all(c.args[0] is scores.return_value[0] for c in evaluate.call_args_list)
    for bad in (None, 0.0):
        draft.finish_trial(owner, False)
        with patch.object(draft, "_head_probe", side_effect = [bad] + [1.] * (2 * draft.HEAD_TIMINGS - 1)):
            draft.finish_trial(owner, True)
        assert draft.compact is not None and draft._scan_ratio is None


@real_mlx_only
def test_draft_scan_price_limits():
    base, block = inference._HEAD_SCAN_BASE, inference._HEAD_SCAN_BLOCK
    scan = inference._HeadScan(2 * base, miss_budget = 0.02)
    assert scan._skips(0.875)
    scan.note([base])
    assert not scan._skips(0.875)
    scan.note([1] * 119)
    assert scan._skips() and not scan._skips(0.875)
    scan.note(list(range(base, base + base // 2 - block, block)) * 2)
    assert not scan.below_coverage_cap() and not scan._skips(0.875)


@apple_gpu_only
@pytest.mark.parametrize("miss,prompt,drop", [
    (1, [1] * 4, True), (769, [1] * 4, False), (1, [769, 1, 1, 1], False), (1, [769, 769, 1025, 1025], False),
    (1, [769] + [1] * 299, True),
])
def test_draft_scan_rule(monkeypatch, miss, prompt, drop):
    from unsloth_zoo.mlx import speculative as S

    owner, base = _build_scan_drafter(monkeypatch, block = 8)
    owner.tree_budget = S.SizedTreeBudget({8: 1., 16: 1.5})
    draft = owner._draft
    monkeypatch.setattr(inference, "_HEAD_SCAN_BASE", 512)
    monkeypatch.setattr(inference, "_HEAD_SCAN_BLOCK", 256)
    with patch.object(draft, "_head_probe", side_effect = [9, 8, 10, 11, 15, 12, 5, 13]):
        draft.finish_trial(owner, True)
    assert draft._scan_ratio == 5 / 8 and owner.weight_bytes == base + 2048 * 2 * 36
    controller = S.DraftController(max_depth = owner.max_depth, max_window = 1)
    hidden = mx.random.normal((1, 4, 256)).astype(mx.bfloat16)

    def row(uid = 1, tokens = (1,) * 4, **kwargs):
        return S.EngineRow(cache = [], pending = 1, prompt = tokens, hidden = hidden, uid = uid, **kwargs)

    other = S.SpeculativeEngine(draft.target, S.DraftController(max_depth = owner.max_depth), owner)
    other.add(row())
    active = other._rows[0].draft.scan
    active.miss_budget = 0.02
    broad = [513, 1025, 1281, 1537]
    for ending in ["limit"] * (controller.head_misses.maxlen - 4) + ["pair", "cancel", "stream"]:
        engine = S.SpeculativeEngine(draft.target, controller, owner)
        engine.round_refusal = "plain"
        engine._step = lambda x: (mx.full((len(x),), 3, mx.int32), None, mx.broadcast_to(hidden, (len(x), 4, 256)))
        engine.add(row(tokens = broad, max_tokens = 64 if ending in ("limit", "pair") else None))
        if ending == "pair":
            engine.add(row(2, broad, stop_tokens = {3}))
        for state in engine._rows:
            owner.push(state.draft, state.take([miss] * 62), mx.zeros((62, 256), mx.bfloat16))
        steps = engine.step()
        if ending == "stream":
            assert next(steps).tokens == [3]
            steps.close()
            assert engine.rows == [1]
        else:
            assert [s.finished for s in steps] == ([True, True] if ending == "pair" else [ending == "limit"])
            if ending == "cancel":
                engine.remove(1)
            assert not engine.rows
    assert list(controller.head_misses) == [[int(miss == 769), 64]] * controller.head_misses.maxlen
    assert draft._drop_scan is None and draft.compact is not None
    engine = S.SpeculativeEngine(draft.target, controller, owner)
    draft._head_seconds = [24, 16, 32, 20]
    engine.add(row())
    assert controller.head_budget == 0. and draft._drop_scan is None and draft.compact is not None
    for i, ema in enumerate(controller.draft_acceptance):
        ema.value = float(i == 0)
    engine.token_wall_cost.value = 256.
    engine._update_scan_budget()
    assert controller.head_budget == engine._rows[0].draft.scan.miss_budget == 1 / 16
    engine.remove(1)
    # At 15 rows the budget is 1/32, so one miss in 64 ties the copy at 3/8 coverage.
    engine.add(row(tokens = prompt))
    assert engine._rows[0].draft.scan.miss_budget == 0.
    assert draft._drop_scan is drop and (draft.compact is None) == drop
    assert owner.weight_bytes == base + (0 if drop else 2048 * 2 * 36)
    draft.tree(3, hidden, owner.model.make_cache(), 8, 8, active)
    assert (active._runs is not None) == drop
    draft.finish_trial(owner, False)
    assert draft.compact is None and owner.weight_bytes == base
    draft.finish_trial(owner, True)
    controller.head_misses.extend([[0, 64]] * controller.head_misses.maxlen)
    with patch.object(inference._HeadScan, "_skips", side_effect = AssertionError):
        engine.add(row(2))
    assert (draft.compact is None) == drop and owner.weight_bytes == base + (0 if drop else 2048 * 2 * 36)


@apple_gpu_only
def test_draft_scan_trial(monkeypatch):
    from unsloth_zoo.mlx import speculative

    owner, base = _build_scan_drafter(monkeypatch)
    draft, size = owner._draft, 2048 * 2 * 36
    assert owner.weight_bytes == base + size
    engine = Mock(_rows = [Mock()], _stream = mx.default_stream(mx.gpu), _plain = lambda *_: [])
    monkeypatch.setattr(inference, "attention_tree_fits", lambda *_: True)
    monkeypatch.setattr(inference, "_tree_rows_exact", lambda *_: False)

    def warm(offered):
        before, weight = draft.compact, owner.weight_bytes
        def trial(*args):
            assert draft.compact is before and owner.weight_bytes == weight
            return offered, 1.1 if offered else 1.5
        with (patch.object(speculative, "_offer_wide_tree", side_effect = trial) as offer,
              patch.object(draft, "_head_probe", wraps = draft._head_probe) as probes):
            speculative._warm_trees(engine, owner, float)
            assert offer.call_count == bool(owner.wide_rows)
        if draft.compact is not None:
            assert owner.tree_budget.widest == (16 if offered else 8)
            assert [c.args[0] for c in probes.call_args_list] == [15 if offered else 7] * (2 * draft.HEAD_TIMINGS)
        assert owner.weight_bytes == base + (0 if draft.compact is None else sum(a.nbytes for a in draft.compact.weights))

    warm(False)
    assert draft.compact is not None and owner.weight_bytes == base + size
    with patch.object(mx, "device_info", return_value = {"max_recommended_working_set_size": 1}):
        warm(True)
        assert draft.compact is None
    with patch.object(inference, "_DraftHeadScan", side_effect = MemoryError):
        warm(True)
        assert draft.compact is None
    with patch.object(mx, "get_active_memory", return_value = 0), patch.object(
        mx, "device_info", return_value = {"max_recommended_working_set_size": 2 * size}
    ):
        warm(True)
    assert owner.weight_bytes == base + size
    monkeypatch.setattr(inference, "_HEAD_SCAN_BASE", 512)
    monkeypatch.setattr(inference, "_HEAD_SCAN_BLOCK", 256)
    scan = draft.head_scan([769])
    hidden = mx.random.normal((1, 4, 256)).astype(mx.bfloat16)
    with patch.object(draft.compact, "candidates", wraps = draft.compact.candidates) as read:
        draft.tree(3, hidden, owner.model.make_cache(), 8, 8, scan)
        mx.eval(draft(3, hidden, owner.model.make_cache(), 8, None, scan = scan))
        assert read.call_count == 2 and scan._runs is None
    with patch.object(draft.compact, "candidates", return_value = None):
        draft.tree(3, hidden, owner.model.make_cache(), 8, 8, scan)
        assert scan._runs is not None
    head, x = draft.head, hidden[0]
    head.scales = -head.scales
    shape = inference._sparse_head_shape(head)
    expected = inference._sparse_head_candidates(head, x, shape, scan)
    assert _same_bits(inference._sparse_head_candidates(head, x, shape, scan, draft.compact), expected)
    warm(False)
    assert draft.compact is not None
    warm(True)
    assert draft.compact is not None
    owner.fast_verify = False
    with patch.object(inference, "split_tree_widths", side_effect = lambda *args: args[-1]):
        warm(True)
    assert draft.compact is None and owner.weight_bytes == base
    owner.fast_verify = True
    with patch.object(inference, "attention_tree_fits", return_value = False):
        speculative._warm_trees(engine, owner, float)
    assert owner.tree_budget is None and draft.compact is None and owner.weight_bytes == base
    owner.wide_rows, owner.tree_widths = 0, (8, 16)
    warm(False)
    assert 16 in owner.tree_budget.sampled.prior_work and draft.compact is None


@apple_gpu_only
@pytest.mark.parametrize("bits,gs", [(6, 32), (6, 64), (8, 64)])
def test_draft_scan_packed(monkeypatch, bits, gs):
    if bits == 8 and not nax.nax_available():
        pytest.skip(reason = "packed byte reader requires NAX")
    n = 8448
    p, head = _packed_pair(n, bits = bits, group_size = gs)
    if bits == 6:
        head = repack.RepackedRecordLinear(head.repacked, mx.bfloat16, group_size = gs, bits = bits)
        vars(head)["_repack_profile"] = None
    compact = inference._DraftHeadScan(head, n, 512)
    monkeypatch.setattr(inference, "_HEAD_SCAN_BASE", 512)
    monkeypatch.setattr(inference, "_HEAD_SCAN_BLOCK", 256)
    scan = inference._HeadScan(n, [769])
    x = mx.random.normal((7, 512), key = mx.random.key(bits)).astype(mx.bfloat16)
    shape = inference._sparse_head_shape(head)
    if nax.nax_available() or gs == 64:
        half = mx.dequantize(p.weight, p.scales, p.biases, gs, bits)[:, :256]
        tile = matmul.lane_pack(*mx.quantize(half, gs, 4), gs)
        assert _same_bits(compact.weights, (tile,))
        ids = matmul.radix_shortlist(matmul.lane_packed_qmms(x[:, :256], (tile,), gs, record = False)[0])
        exact = (repack._record_indexed(x, head.repacked, n, bits, ids, group_size = gs) if bits == 6
                 else matmul.packed_head_scores(x, head.repacked, ids, bits, group_size = gs))
        with patch.object(matmul, "_record_packed_lanes", side_effect = AssertionError):
            assert _same_bits(inference._sparse_head_candidates(head, x, shape, scan, compact), (ids, exact))
    available = nax.nax_available()
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    if gs == 32:
        assert compact.candidates(x, (head.repacked,)) is None
        if available:
            expected = inference._sparse_head_candidates(head, x, shape, scan)
            assert scan._packed_spans is not None
            assert _same_bits(inference._sparse_head_candidates(head, x, shape, scan, compact), expected)
    elif bits == 8:
        assert inference._sparse_head_candidates(head, x, shape, scan, compact) is None
    else:
        mx.eval(inference._sparse_head_candidates(head, x, shape, scan, compact))


@nax_only
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("rows", [1, 2, 3, 15, 16])
def test_repacked_vocabulary_matches_stock_coarse_and_indexed(monkeypatch, rows, bits):
    monkeypatch.setattr(inference, "_HEAD_SCAN_BASE", 512)
    monkeypatch.setattr(inference, "_HEAD_SCAN_BLOCK", 256)
    p, tile = _packed_pair(2048, k = 512, bits = bits)
    x = mx.random.normal((rows, 512), key = mx.random.key(rows)).astype(p.scales.dtype)
    for scan in (None, inference._HeadScan(2048, [769])):
        shape = (2048, 512, mx.bfloat16)
        expected = inference._sparse_head_candidates(p, x, shape, scan)
        with patch.object(matmul, "packed_head_candidates", wraps = matmul.packed_head_candidates) as coarse:
            got = inference._sparse_head_candidates(tile, x, shape, scan)
        assert coarse.call_count == 1
        assert _same_bits(got, expected)
        with inference.dense_prefill_linear(nn.Sequential(p)):
            assert type(p) is not nn.QuantizedLinear
            assert inference._sparse_head_shape(p) == shape
            assert _same_bits(inference._sparse_head_candidates(p, x, shape, scan), expected)


@nax_only
@pytest.mark.parametrize("rows,rejected", [(6, False), (6, True), (16, False)])
def test_repacked_vocabulary_keeps_target_logits_in_fp32(rows, rejected):
    stock, tile = _packed_pair(64, k = 512)
    x = mx.random.normal((1, rows, 512), key = mx.random.key(5)).astype(mx.bfloat16)
    if rows == 6:
        tile._repack_small_rows = 1 << rows
    assert x.shape not in vars(tile).get("_unsloth_lane_qmm_ready", {})
    tile._unsloth_lane_qmm = True
    head = inference._TargetHeadFP32(tile, ())
    key = lambda m, tiled: inference._small_m_runtime_key(inference._LANE_QMM_ROUTE, m, 64, 512, 64, 4, x.dtype, tiled)
    with (patch.dict(inference._NAX_QMM_VERIFIED, {key(rows, True): False, key(rows, False): True} if rejected else {}, clear=True),
          patch.object(matmul, "lane_packed_qmms", wraps = matmul.lane_packed_qmms) as packed_read):
        logits = head(x)
    assert packed_read.call_count == 1 and packed_read.call_args.kwargs["output_dtype"] == mx.float32
    expected = matmul.lane_qmm(x[0], stock.weight, stock.scales, stock.biases, 64, 4, output_dtype = mx.float32)
    assert logits.dtype == mx.float32 and _same_bits([logits[0]], [expected])
    if rows == 16:
        assert key(16, False) != key(9, False)
        with patch.dict(inference._NAX_QMM_VERIFIED, {key(16, True): False, key(16, False): True, key(9, False): False}, clear = True):
            served, refused = head(x), head(x[:, :9])
        assert served.dtype == mx.float32 and _same_bits([served[0]], [expected])
        assert _same_bits([refused], [stock(x[:, :9])])
    tile._to_stock()
    assert _same_bits([head(x)[0]], [expected])
    if rows == 16:
        assert _same_bits([head(x[:, :9])[0]], [expected[:9]])


@metal_only
@pytest.mark.parametrize("bits, group, compact", [
    (2, 32, False), (3, 128, False), (5, 64, False), (6, 64, False), pytest.param(2, 64, True, marks = nax_only), pytest.param(5, 64, True, marks = nax_only)])
def test_a_target_head_of_any_lane_width_scores_verify_rows_accurately(bits, group, compact):
    stock = nn.QuantizedLinear(1024, 128, bias = False, group_size = group, bits = bits)
    stock.set_dtype(mx.bfloat16)
    source = tuple(stock[k] for k in repack.STOCK_FIELDS)
    if compact:
        head = repack.RepackedRecordLinear(repack.record_pack(source, bits), mx.bfloat16, group_size = group, bits = bits)
        route = (4, "contiguous", "spread", "inline", 32)
        vars(head)["_repack_profile"] = repack.RepackProfile((4, 1), repack._SMALL_ROWS, route, route, one = repack._SMALL_ROWS)
    else:
        head, stock.__class__ = stock, inference._lane_module_class(type(stock))
    head._unsloth_lane_qmm = True
    target = inference._fp32_target_head(head.eval(), inference._resolved_bindings(inference._NAX_QMM_CONTRACT))
    assert isinstance(target, inference._TargetHeadFP32)   # without it a model gets no row-invariant forward
    x = mx.random.normal((1, 8, 1024), key = mx.random.key(17)).astype(mx.bfloat16)
    exact = mx.quantized_matmul(x[0].astype(mx.float32), source[0], *(a.astype(mx.float32) for a in source[1:]), group_size = group, bits = bits)

    def scores(dtype):
        for rows in (3, 6, 8):
            y = target(x[:, :rows])
            assert y.dtype == dtype
            assert (mx.abs(y[0].astype(mx.float32) - exact[:rows]).max() < 0.01 * mx.abs(exact).max()).item(), rows

    if compact:
        with patch.object(repack, "record_prefill", side_effect = AssertionError("verify rows read by the prefill reader")):
            scores(mx.bfloat16)
        head._to_stock()
    scores(mx.float32)


@nax_only
@pytest.mark.parametrize("rows", [1, 6, 9])
def test_repacked_vocabulary_argmax_matches_native_without_a_weight_borrow(rows):
    from mlx_vlm.speculative.ops import linear
    stock, tile = _packed_pair(96, k = 5120)
    assert repack.install_verify_argmax()
    x = mx.random.normal((2, rows, 5120), key = mx.random.key(23)).astype(mx.bfloat16)
    words = mx.array([0x55555555, 0, -1], mx.int32)
    mask = mx.where((mx.arange(2 * rows) % 2)[:, None], words, ~words)
    for tokens in (None, mask):
        want = linear._target_verify_optimized_affine_argmax(linear = stock, x = x, token_mask = tokens)
        with patch.object(matmul, "lane_unpack", side_effect = AssertionError("restored vocabulary weights")):
            got = linear._target_verify_optimized_affine_argmax(linear = tile, x = x, token_mask = tokens)
            assert mx.array_equal(got, want).item()


@nax_only
def test_repacked_vocabulary_restores_the_shared_projection_once(monkeypatch):
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
    target = nn.Module()
    companion = DFlash2DraftModel.__new__(DFlash2DraftModel)
    nn.Module.__init__(companion)
    companion.config = types.SimpleNamespace(output_multiplier = 1.0, final_logit_softcapping = None, mask_token_id = 0)
    _, tile = _packed_pair(18432, k = 1024)
    target.lm_head = companion.lm_head = tile
    target._unsloth_drafter_leases = 1
    vars(target)[inference._FAST_VERIFY_PIN] = True
    target.eval()
    companion.eval()
    assert inference.share_drafter_vocabulary(companion, target)
    head = target.lm_head
    assert type(head) is repack.RepackedLinear
    assert target.lm_head is companion.lm_head
    fallback = nn.Module()
    fallback.lm_head = head
    assert inference.lane_drafter_head(fallback, head)
    assert fallback.lm_head is not head and fallback.lm_head.repacked is head.repacked
    target._unsloth_drafter_leases += 1
    second = DFlash2DraftModel.__new__(DFlash2DraftModel)
    nn.Module.__init__(second)
    second.lm_head = head
    with monkeypatch.context() as switches:
        switches.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "0")
        assert inference.share_drafter_vocabulary(second, target) and second.lm_head is target.lm_head is head
    x = mx.random.normal((1, 2, 1024), key = mx.random.key(41)).astype(mx.bfloat16)
    head._unsloth_lane_verify_scopes = 1
    with patch.object(repack.matmul, "lane_packed_qmms", wraps = repack.matmul.lane_packed_qmms) as lane:
        mx.eval(companion._logits(x))
        assert lane.call_count == 1
    shape = inference._sparse_head_shape(head)
    assert inference._sparse_head_candidates(head, mx.zeros((1, matmul.LANE_QMM_MAX_ROWS + 1, 1024), mx.bfloat16), shape) is None
    with patch.dict(vars(head), _storage_lock=None), repack.publication_lock: assert inference._nax_qmm_shape(head, inference._LANE_QMM_ROUTE) == (18432, 1024)
    with patch.object(nax, "nax_available", return_value=False): assert matmul.lane_packed_qmms(x[0], [matmul.lane_pack(*mx.quantize(mx.zeros((64, 1024), mx.bfloat16), 32, 4), 32)], 32, record=False) is None
    target.set_dtype(mx.float16)
    assert head.dtype == mx.float16 and inference._sparse_head_candidates(head, x, shape) is None
    companion._hidden = lambda *_: mx.concatenate([x[:, :1], x], axis = 1)
    companion.candidate_selector = types.SimpleNamespace(top_k = 2, select = lambda hidden, logits, *args: mx.argmax(logits, axis = -1))
    draft = inference._SparseDrafter(companion, target, companion.draft_block, ())
    expected = nn.QuantizedLinear.__call__(head, x)
    assert _same_bits([companion._logits(x)], [expected])
    with (patch.object(draft, "head_shape", return_value = shape) as admit,
          patch.object(draft, "_eligible", return_value = True)):
        assert mx.array_equal(draft(1, x, [], 3, None), mx.argmax(expected, axis = -1)).item()
        admit.return_value = None
        with patch.object(inference, "draft_tree", side_effect = lambda _, h, a, ids, values, *rest, **options: (ids, values)):
            ids, values = draft.tree(1, x, [], 3, 3)
        top = mx.argsort(expected, axis = -1)[..., -2:]
        assert mx.array_equal(mx.sort(ids, axis = -1), mx.sort(top, axis = -1)).item()
        assert _same_bits([values], [mx.take_along_axis(expected, ids, axis = -1)])
    new = DFlash2DraftModel.__new__(DFlash2DraftModel)
    nn.Module.__init__(new)
    new.lm_head = target.lm_head
    assert not inference.share_drafter_vocabulary(new, target)
    repack.restore_model(target)
    assert type(target.lm_head) is nn.QuantizedLinear and target.lm_head is companion.lm_head
    assert inference._sparse_head_candidates(head, x, shape) is None
    assert all(target.lm_head.get(k) is companion.lm_head.get(k) for k in ("weight", "scales", "biases"))


@nax_only
@pytest.mark.parametrize("rows, width, wide, thin", [
    (16, 5120, (10240, 6144), (48, 48)), (16, 3072, (320, 224), (16, 80)), (15, 3072, (320, 224), (16, 80)),
])
def test_joint_gdn_inputs_preserve_packed_and_scalar_reader_bits(monkeypatch, rows, width, wide, thin):
    _, packed = map(list, zip(*(_packed_pair(n, k = width) for n in wide)))
    q, z = (p.repacked for p in packed)
    narrow = [_qlinear(width, n) for n in thin]
    scalar = [tuple(p[name] for name in ("weight", "scales", "biases")) for p in narrow]
    x = mx.random.normal((rows, width), key = mx.random.key(47)).astype(mx.bfloat16)
    bindings = inference._resolved_bindings(inference._NAX_QMM_CONTRACT)
    for p in [*packed, *narrow]:
        p._unsloth_lane_qmm = p._unsloth_lane_verify_scopes = 1
    for ps in ([*packed, *narrow], [*packed, *reversed(narrow)]):
        expected = [inference._lane_rows(p, x[None], bindings, packed = i < 2) for i, p in enumerate(ps)]
        if rows == matmul._LANE_TENSOR_ROWS:
            with patch.object(matmul, "lane_qmms", side_effect = AssertionError("used the separate stock launch")):
                got = inference._lane_projections(ps, x[None], bindings)
            assert sorted(got) == list(range(4)) and _same_bits(got.values(), expected)
        else:
            operands = [tuple(p[k] for k in ("weight", "scales", "biases")) for p in ps[2:]]
            got = matmul.joint_gdn_inputs(x, (q, z), operands)
            assert got is not None and _same_bits(got, [y[0] for y in expected])
    w, scales, biases = scalar[1]
    assert matmul.joint_gdn_inputs(x[None], (q, z), scalar) is None
    assert matmul.joint_gdn_inputs(mx.zeros((17, width), x.dtype), (q, z), scalar) is None
    assert matmul.joint_gdn_inputs(x, (q, z), (scalar[0], (w, scales.astype(mx.float32), biases))) is None
    assert matmul.joint_gdn_inputs(x, (q.view(mx.int32), z), scalar) is None


@metal_only
def test_repacked_simd_readers_and_cache_writers_check_their_source(monkeypatch):
    # The probe's int8 check builds MetalPerformancePrimitives kernels, which paravirtual GPUs and pre-26.2 wheels cannot.
    if _apple_gpu() and matmul.nax._stock_nax_kernels():
        with monkeypatch.context() as simd_only:
            simd_only.setattr(matmul.nax, "nax_available", lambda: False)
            with patch.object(matmul, "lane_packed_simd_qmms", wraps = matmul.lane_packed_simd_qmms) as simd:
                matmul.probe_lane_packed()
            assert simd.call_count
    p, q = _packed_pair(64, mx.float16, k = 1024)
    x = mx.random.normal((1, 1024), key = mx.random.key(1)).astype(q.dtype)
    with patch.object(matmul, "lane_unpack", side_effect = AssertionError("restored a one-row operand")):
        assert _same_bits([q(x)], [p(x)])
    assert inference._qmv_rows_kernel(p) is not None and all(type(r) is not mx.array for r in p._unsloth_qmv_rows[0])
    compile_rows = matmul.compile_qmv_rows
    # A cast publishing new storage while the verdict is settled: the captured source is dropped.
    monkeypatch.setattr(matmul, "compile_qmv_rows", lambda *a: (q._to_stock(), compile_rows(*a)))
    inference._QMV_ROWS_LAYOUTS.clear()
    inference._qmv_rows_kernel(q)
    assert type(q) is nn.QuantizedLinear and "_unsloth_qmv_rows" not in vars(q)
    same = repack.same_source
    monkeypatch.setattr(repack, "same_source", lambda m, a: (m.__setitem__("scales", m.scales * 2), same(m, a))[1])
    inference._batched_weights(p)
    assert "_unsloth_batched_weights" not in vars(p)


@metal_only
@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("rejected", [False, True])
def test_repacked_publication_respects_stock_dtype_cast(monkeypatch, active, rejected):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    stock, tile = _packed_pair()
    root = nn.Module()
    root.proj = stock
    monkeypatch.setattr(nax, "kernel_probe_passed", lambda *args: True)
    monkeypatch.setattr(repack.matmul, "lane_packable", lambda *args: True)
    sampled, publish, casting, finish = (Event() for _ in range(4))
    def from_stock(cls, projection):
        sampled.set()
        assert publish.wait(5)
        return None if rejected else tile
    def predicate(dtype):
        casting.set()
        assert finish.wait(5)
        return dtype == mx.bfloat16
    monkeypatch.setattr(repack.RepackedLinear, "from_stock", classmethod(from_stock))
    owners = {id(array): 1 for array in repack.source_arrays(stock)}
    def pack():
        with repack.conversion_lock:
            repack._repack_draft_group(root, ("proj",), {id(stock)}, owners, lambda _: True)
    with ThreadPoolExecutor(2) as pool:
        packing = pool.submit(pack)
        try:
            assert sampled.wait(5)
            cast = pool.submit(root.set_dtype, mx.float16, predicate)
            assert casting.wait(5)
            if not active:
                finish.set()
                cast.result(5)
            publish.set()
            packing.result(5)
        finally:
            publish.set()
            finish.set()
        cast.result(5)
    assert root.proj is stock and stock.scales.dtype == mx.float16
    assert "_unsloth_pack_rejected" not in vars(stock)


@metal_only
@pytest.mark.parametrize("reader", ["operand", "one_row"])
def test_repacked_verifier_checks_type_after_locking(reader):
    stock, tile = _packed_pair()
    lock = tile._storage_lock
    @contextlib.contextmanager
    def restore():
        tile._storage_lock = lock
        tile._to_stock()
        with lock:
            yield
    tile._storage_lock = restore()
    if reader == "operand":
        assert repack._verify_operand(tile) is tile
    else:
        x = mx.ones((1, 1, 512), stock.scales.dtype)
        assert _same_bits([type(tile)._one_row(tile, x)], [stock(x)])
    assert type(tile) is nn.QuantizedLinear


@metal_only
@pytest.mark.parametrize("operation", ["eval", "predicate"])
def test_repacked_lock_order(operation):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    _, tile = _packed_pair()
    probe = nn.Module().train(operation == "eval")
    reading, saving = Event(), Event()
    lock = tile._storage_lock if operation == "eval" else tile._dtype_lock
    def change_mode():
        reading.set()
        assert saving.wait(5)
        probe.train(operation != "eval")
        return False
    def read():
        if operation == "eval":
            with lock:
                change_mode()
        else:
            tile.set_dtype(mx.float16, lambda _: change_mode())
    def save():
        with repack.conversion_lock:
            saving.set()
            assert reading.wait(5)
            assert lock.acquire(timeout = 2), "conversion waited on a projection holding the lower lock"
            lock.release()
    with ThreadPoolExecutor(2) as pool:
        reader, saver = pool.submit(read), pool.submit(save)
        saver.result(6)
        reader.result(6)
    assert probe.training == (operation == "predicate")


@metal_only
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_repacked_qmv_rows_keeps_checked_snapshot(monkeypatch, group_size):
    stock, tile = _packed_pair(bias = True, group_size = group_size)
    x = mx.random.normal((1, 5, 512), key = mx.random.key(0)).astype(mx.bfloat16)
    expected = mx.concatenate([stock(x[:, i:i + 1]) for i in range(x.shape[1])], axis = 1)
    monkeypatch.setattr(inference._VERIFY_STATE, "serving", True, raising = False)
    monkeypatch.setenv("UNSLOTH_MLX_VERIFY_QMV_ROWS", "1")
    original = inference._qmv_rows_kernel
    def check_then_cast(p, weight):
        kernel = original(p, weight)
        assert kernel == (mx.bfloat16, group_size, 4)
        p.set_dtype(mx.float16)
        return kernel
    monkeypatch.setattr(inference, "_qmv_rows_kernel", check_then_cast)
    monkeypatch.setattr(inference.matmul, "qmv_rows_sizes", lambda *a: pytest.fail("rows that fit one launch are not split"))
    actual = inference._verify_qmv_rows(lambda: pytest.fail("expected the packed kernel"), (tile,), x)
    assert tile.dtype == mx.float16 and _same_bits([actual], [expected])


@metal_only
@pytest.mark.parametrize("write", ["cast", "restore"])
def test_repacked_resident_call_keeps_serving_snapshot(monkeypatch, write):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace
    from threading import Event
    monkeypatch.setattr(nax, "nax_available", lambda: False)
    monkeypatch.delenv("UNSLOTH_MLX_NAX", raising = False)
    stock, tile = _packed_pair(bias = True)
    x = mx.ones((1, 1, 512), mx.bfloat16)
    expected = stock(x)
    state = tile._resident
    mx.eval(expected, x, state.bias)
    start, proceed = Event(), Event()
    def launch(x, weight):
        start.set()
        assert proceed.wait(5)
        return state.routes[1](x, weight)
    tile._resident = replace(state, routes = (None, launch, *state.routes[2:]))
    call = tile.__call__
    def read():
        with mx.stream(mx.new_stream(mx.gpu)):
            result = call(x)
            mx.eval(result)
            return result
    with ThreadPoolExecutor(1) as pool, repack.conversion_lock, tile._dtype_lock, tile._storage_lock:
        in_flight = pool.submit(read)
        try:
            assert start.wait(2), "resident reader waited on projection storage"
            if write == "cast":
                tile.set_dtype(mx.float16)
                stock.set_dtype(mx.float16)
                assert tile._resident.generation > state.generation and tile._resident.dtype == mx.float16
            else:
                tile._to_stock()
            tile.bias = stock.bias = mx.ones_like(stock.bias)
        finally:
            proceed.set()
    assert _same_bits([in_flight.result()], [expected])
    if write == "restore":
        monkeypatch.setattr(tile, "_storage_lock", None)
    assert _same_bits([call(x.astype(stock.scales.dtype))], [stock(x.astype(stock.scales.dtype))])
    if write == "cast":
        assert tile._resident.bias is tile.bias
    else:
        assert tile._resident is None


@metal_only
@pytest.mark.parametrize("boundary", ["train", "unfreeze", "scales"])
def test_repacked_inference_boundary(boundary):
    stock, packed = _packed_pair(bias = True)
    root = nn.Module()
    root.layers = [nn.Module(), packed]
    x = mx.ones((1, 512), stock.scales.dtype)
    if boundary == "train":
        root.train()
        assert packed.training
    else:
        keys = "scales" if boundary == "scales" else None
        root.unfreeze(keys = keys)
        stock.unfreeze(keys = keys)
        assert set(packed.trainable_parameters()) == set(stock.trainable_parameters())
    assert type(packed) is nn.QuantizedLinear and list(packed) == list(stock)
    assert _same_bits([*packed.values(), packed(x)], [*stock.values(), stock(x)])


@metal_only
def test_uniform_kv_quantization_leaves_nested_caches_whole_and_decodes_deepseek_v32():
    import importlib

    deepseek_v32 = pytest.importorskip("mlx_vlm.models.deepseek_v32")
    from mlx_vlm.models import cache
    from mlx_vlm.turboquant import TurboQuantKVCache
    from unsloth_zoo.mlx.generate import _install_nested_kv_quant_guard

    _install_nested_kv_quant_guard()
    public = importlib.import_module("mlx_vlm.generate")  # the package re-exports a `generate` function
    text = dict(model_type="deepseek_v32", vocab_size=128, hidden_size=64, index_head_dim=64, index_n_heads=2,
                index_topk=4, intermediate_size=128, moe_intermediate_size=32, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=2, n_shared_experts=1, n_routed_experts=4,
                num_experts_per_tok=2, kv_lora_rank=64, q_lora_rank=32, qk_rope_head_dim=64, v_head_dim=32,
                qk_nope_head_dim=32)
    model = deepseek_v32.Model(deepseek_v32.ModelConfig.from_dict({**text, "text_config": text, "vision_config": {}}))
    steps = public.generate_step(mx.random.randint(0, 128, (1, 40)), model, None, None, max_tokens=3,
                                 kv_bits=4, quantized_kv_start=8)
    assert len([token for token, _ in steps]) == 3

    def filled():
        entry = cache.KVCache()
        entry.update_and_fetch(mx.zeros((1, 2, 16, 64)), mx.zeros((1, 2, 16, 64)))
        return entry

    nested = cache.CacheList(filled(), filled())
    prompt_cache = [filled(), nested]
    public.maybe_quantize_kv_cache(prompt_cache, quantized_kv_start=8, kv_group_size=64, kv_bits=4)
    assert isinstance(prompt_cache[0], cache.QuantizedKVCache)
    assert prompt_cache[1] is nested and all(type(sub) is cache.KVCache for sub in nested.caches)
    turbo = cache.CacheList(filled(), filled())
    public.maybe_quantize_kv_cache([turbo], quantized_kv_start=8, kv_group_size=64, kv_bits=3.5,
                                   kv_quant_scheme="turboquant")
    assert len(turbo.caches) == 2 and all(isinstance(sub, TurboQuantKVCache) for sub in turbo.caches)


@metal_only
def test_prompt_step_contracts_match_the_supported_mlx_vlm():
    # A missed fingerprint fails open: int8 cache-only declines and host-fed ids silently turn off.
    for name in ("mlx_vlm.generate.ar", "mlx_vlm.models.qwen3_5.language", "mlx_vlm.models.qwen4_exp.language"):
        pytest.importorskip(name)
    assert inference._resolved_bindings(generate._CACHE_ONLY_STEP_CONTRACT, report = False) is not None
    assert inference._resolved_bindings(generate._MERGE_LAST_BATCH_CONTRACT, report = False) is not None
    assert inference._resolved_bindings(inference._CACHE_ONLY_CONTRACT, report = False) is not None


def _merge_lm(caches=None, record=lambda _: None, fail=()):
    """A model whose caches and scores show the rows of every forward; int8 checks of the forwards in `fail` fail."""
    from mlx_vlm.models.base import LanguageModelOutput
    from mlx_vlm.models.cache import ArraysCache, KVCache, QuantizedKVCache, RotatingKVCache

    class _LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls, self.seen_ids = [], []
            self.make_cache = caches or (lambda: [KVCache(), RotatingKVCache(8, keep=2)])

        def __call__(self, inputs=None, inputs_embeds=None, cache=None, **kw):
            x = inputs_embeds if inputs_embeds is not None else mx.ones((*inputs.shape, 64), mx.float32)
            checks = inference._INT8_PREFILL_CHECKS.get()
            record("fwd"), self.calls.append(x.shape[1])
            if inputs is not None and inputs.ndim == 2:
                self.seen_ids.append(inputs.tolist()[0])
            bad = isinstance(checks, list) and len(self.calls) in fail
            if isinstance(checks, list):
                checks.append(mx.array([not bad]))
            rows = (x + (mx.arange(64, dtype=mx.float32) if bad else 0.0))[:, None]
            context = mx.zeros((x.shape[0], 1, 64), mx.float32)
            for c in cache or ():
                if isinstance(c, ArraysCache):
                    c[0] = rows[:, 0, -1:]
                    continue
                fetched = c.update_and_fetch(rows, 2 * rows + 0.5)
                keys, values = c.dequantize_for_apc() if isinstance(c, QuantizedKVCache) else fetched
                if (size := getattr(c, "max_size", None)) and keys.shape[2] > size:
                    keys, values = (c._trim(a.shape[2] - size, a) for a in (keys, values))
                context = context + (keys + values).mean(axis=(1, 2))[:, None]
            keep = kw.get("logits_to_keep")
            return LanguageModelOutput(logits=(x[:, -keep:] if keep else x) + context)

    return _LM()


def _run_merge_step(fn, lm, n, step, cache=None, off=0, dtype="float32", at=None, **kw):
    """(token, scores, cache, rows of each forward, checkpoints taken `at` these lengths)"""
    lm.calls.clear(), lm.seen_ids.clear()
    marks = []
    embeds = ((mx.arange(off * 64, (off + n) * 64, dtype=mx.float32).reshape(1, n, 64) % 97) / 100.0).astype(getattr(mx, dtype))
    outer = types.SimpleNamespace(language_model=lm, get_input_embeddings=lambda *a, **k: types.SimpleNamespace(inputs_embeds=embeds, to_dict=dict))
    if at is not None:
        kw.update(prompt_cache_checkpoint=lambda p, e: marks.append((p, _snap_cache(e))), prompt_cache_checkpoint_lengths=list(at))
    cache = lm.make_cache() if cache is None else cache
    token, scores = next(fn(mx.arange(off + 1, off + n + 1, dtype=mx.int32)[None], outer, None, None, prompt_cache=cache,
                            prefill_step_size=step, max_tokens=1, temperature=0.0, **kw))
    return token, scores, cache, list(lm.calls), marks


def _snap_cache(entries):
    import copy

    out = [copy.copy(e) for e in entries]
    for e in (e for e in out if getattr(e, "keys", None) is not None):
        e.keys, e.values = (type(x)(map(mx.contiguous, x)) if isinstance(x, (list, tuple)) else mx.contiguous(x) for x in (e.keys, e.values))
    return out


@metal_only
def test_merged_last_token_tail_checkpoints_and_quantized_resume():
    from mlx_vlm.models.cache import KVCache, QuantizedKVCache
    ar = pytest.importorskip("mlx_vlm.generate.ar")
    same = lambda a, b: mx.array_equal(a, b).item()
    ordered = lambda rot, name: rot._temporal_order(getattr(rot, name))
    window = lambda rot, name: rot._trim(max(0, ordered(rot, name).shape[2] - 8), ordered(rot, name))

    def both(lms, caches, n, step, atol=1e-8, **kw):
        runs = [_run_merge_step(fn, lm, n, step, cache=cache, at=[n - 1], **kw)
                for fn, lm, cache in zip((generate._overlapped_prefill(ar.generate_step), ar.generate_step), lms, caches)]
        assert runs[0][0] == runs[1][0] and mx.allclose(runs[0][1], runs[1][1], atol=atol).item()
        assert [p for p, _ in runs[0][4]] == [n - 1]
        return runs, [run[4][0][1] for run in runs]

    for n, step, expected in ((7, 12, [7]), (9, 12, [9]), (10, 12, [10]), (13, 8, [8, 5]), (17, 8, [8, 8, 1])):
        lms = _merge_lm(), _merge_lm()
        (got, want), marks = both(lms, (None, None), n, step)
        (kv, rot), (stock_kv, stock_rot) = marks
        assert got[3][:len(expected)] == expected and kv.offset == rot.offset == n - 1 and rot.is_trimmable() is (n - 1 < 8)
        assert all(map(same, kv.state, stock_kv.state)) and (expected[-1] == 1 or rot.keys.shape[2] <= 8)
        for name in ("keys", "values"):
            assert same(window(rot, name), window(stock_rot, name)) and same(ordered(got[2][1], name), ordered(want[2][1], name))
        (got, want), _ = both(lms, marks, 4, 8, off=n - 1)
        assert got[3][0] == 4 and same(ordered(got[2][1], "values"), ordered(want[2][1], "values"))

    lms, marks = [_merge_lm(lambda: [KVCache()]) for _ in range(2)], (None, None)
    for n, off in ((10, 0), (4, 9)):
        (got, _), marks = both(lms, marks, n, 12, atol=1e-2, off=off, kv_bits=8, quantized_kv_start=0)
        (kv,), (stock_kv,) = marks
        assert got[3][0] == n and isinstance(kv, QuantizedKVCache) and kv.offset == off + n - 1
        assert all(same(a, b) for x, y in zip(kv.state, stock_kv.state) for a, b in zip(x, y))


@metal_only
def test_merged_last_token_rotating_buffers_and_fallbacks():
    import ast
    from mlx_vlm.models.cache import ArraysCache, BatchRotatingKVCache, BufferedRotatingKVCache, CacheList, KVCache
    from unsloth_zoo.mlx import offload

    rows, buffered = mx.arange(8 * 64, dtype=mx.float32).reshape(1, 1, 8, 64), BufferedRotatingKVCache(max_size=6, keep=0, buffer_size=4)
    buffered.update_and_fetch(rows, rows)
    buffered._idx = buffered.keys.shape[2]
    generate._trim_rotating_tail([buffered])
    assert buffered.start_position == 0 and not generate._can_checkpoint_previous([buffered])
    mask, (keys, _) = buffered.make_mask(1), buffered.update_and_fetch(rows[:, :, :1], rows[:, :, :1])
    assert mask is None or mask.shape[-1] == keys.shape[2]

    mx.synchronize(), mx.clear_cache()
    before, batched = mx.get_active_memory(), BatchRotatingKVCache(4, [0])
    big = mx.arange(2048 * 64, dtype=mx.bfloat16).reshape(1, 1, 2048, 64)
    batched.update_and_fetch(big, big + 1)
    del big
    generate._trim_rotating_tail([CacheList(batched)])
    mx.eval(batched.keys, batched.values), mx.synchronize()
    assert batched.keys.shape[2] == batched.values.shape[2] == 4 and batched.left_padding.tolist() == [-2044]
    assert mx.array_equal(batched.values, batched.keys + 1).item()
    assert mx.get_active_memory() - before <= 4 * (batched.keys.nbytes + batched.values.nbytes)

    ignores = _merge_lm()
    forward = type(ignores).__call__
    type(ignores).__call__ = lambda self, *args, **kw: forward(self, *args, **kw)
    run = functools.partial(_run_merge_step, generate._overlapped_prefill(pytest.importorskip("mlx_vlm.generate.ar").generate_step))
    *_, calls, marks = run(_merge_lm(), 13, 8, at=[5, 9, 12])
    assert calls[:3] == [5, 4, 4] and [(p, e[0].offset) for p, e in marks] == [(5, 5), (9, 9), (12, 12)]
    assert run(_merge_lm(lambda: [KVCache(), ArraysCache(1)]), 13, 8, at=[12])[3][:3] == [8, 4, 1]
    assert run(ignores, 13, 8)[3][:3] == [8, 4, 1] and run(_merge_lm(), 13, 0)[3][:2] == [12, 1]
    with offload.capture_prefill_rows(4, lambda e: e):
        assert not generate._can_checkpoint_previous([KVCache()])
    qwen4 = _tiny_qwen4()
    assert not generate._can_merge_last_token(qwen4, qwen4.make_cache(), None, None, 8, {})

    step = "y = model.language_model(y, inputs_embeds=inputs_embeds, cache=prompt_cache, **step_kwargs)"
    trim = "if not checkpoint_only: input_ids = input_ids[:, -1:]"
    loop = "while x: checkpoint_lengths, processed_tokens, prompt_cache_checkpoint, quantize_cache_fn"
    for first, rest, find in ((f"s={{'logits_to_keep': 1}}; {step}", f" try:\n  {trim}\n finally:\n  {loop}", lambda t: t.body[-1].finalbody[0]),
                              (step, f" {trim}\n {loop}", lambda t: t.body[-1])):
        tree = ast.parse(f"def f(draft_model, draft_kind, prefill_step_size, **kwargs):\n def _step(): {first}\n{rest}").body[0]
        assert not generate._patch_merge_last_token(tree, find(tree)) and ast.unparse(find(tree).test) == "x"


@metal_only
def test_penultimate_chunk_before_merged_tail_submits_async_and_defers_clear_cache(monkeypatch):
    from mlx_vlm.models.cache import ArraysCache, KVCache
    ar = pytest.importorskip("mlx_vlm.generate.ar")
    generate._overlapped_prefill.cache_clear()
    step_fn = generate._overlapped_prefill(ar.generate_step)
    events, waits = [], [False]

    class _Recorder:
        def __getattr__(self, name):
            fn = getattr(mx, name)
            if name not in ("eval", "async_eval", "clear_cache"):
                return fn
            return lambda *a: (events.append(name), (mx.eval if name == "async_eval" and waits[0] else fn)(*a))[1]

    def run(wait, dtype, at):
        waits[0] = wait
        events.clear()
        return _run_merge_step(step_fn, _merge_lm(), 20, 8, dtype=dtype, at=at)

    same = lambda a, b: a.dtype == b.dtype and mx.array_equal(a, b).item()
    monkeypatch.setattr(ar, "mx", _Recorder())
    for dtype, at in ((d, at) for d in ("bfloat16", "float16") for at in (None, [8, 16, 19])):
        token, scores, cache, rows, marks = run(False, dtype, at)
        assert rows[:3] == [8, 8, 4] and events[:5] == ["eval", "clear_cache", "async_eval", "async_eval", "clear_cache"]
        waited, waited_scores, waited_cache, _, waited_marks = run(True, dtype, at)
        assert token == waited and same(scores, waited_scores) and [n for n, _ in marks] == (at or [])
        for got, want in zip([cache, *(c for _, c in marks)], [waited_cache, *(c for _, c in waited_marks)], strict=True):
            assert all(a.offset == b.offset and same(a.keys, b.keys) and same(a.values, b.values) for a, b in zip(got, want, strict=True))
    waits[0] = False
    events.clear()
    rows = _run_merge_step(step_fn, _merge_lm(lambda: [KVCache(), ArraysCache(1)]), 20, 8, at=[8, 16, 19])[3]
    assert rows[:4] == [8, 8, 3, 1]
    assert events[:7] == ["eval", "clear_cache", "eval", "clear_cache", "async_eval", "async_eval", "clear_cache"]

@metal_only
def test_early_prefill_submit_flushes_milestones_and_skips_busy_or_int8(monkeypatch):
    from mlx_vlm.models.base import LanguageModelOutput
    from mlx_vlm.models.cache import KVCache
    submits, orig_submit = [], inference._submit
    done = []
    monkeypatch.setattr(inference, "_submit", lambda *a: (submits.append(len(done)), orig_submit(*a))[1])
    monkeypatch.setattr(inference, "_PREFILL_SUBMIT_THRESHOLDS", (2 * 2048, 5 * 2048))
    for dt in (mx.bfloat16, mx.float16):
        layers = [nn.QuantizedLinear(64, 64, bias=False, group_size=64, bits=4) for _ in range(7)]
        [l.set_dtype(dt) or l.eval().freeze() for l in layers]
        stack = nn.Sequential(*layers).eval()
        x, ids = mx.random.normal((1, 40, 64), key=mx.random.key(5)).astype(dt), mx.arange(40, dtype=mx.int32)[None]
        def fwd(inp=None, inputs_embeds=None, cache=None, **kw):
            h = inputs_embeds if inputs_embeds is not None else x
            done.clear()
            with inference.dense_prefill_linear(stack):
                for l in layers: h = l(h); done.append(l)
            return LanguageModelOutput(logits=h[:, -1:, :] if kw.get("logits_to_keep") else h)
        want = fwd(inputs_embeds=x).logits; mx.eval(want); submits.clear()
        got = generate._prefill_chunk(fwd, inputs_embeds=x).logits
        assert submits == [1, 4] and mx.array_equal(got.view(mx.uint16), want.view(mx.uint16)).item(); submits.clear()
        got_f = generate._prefill_final_step(fwd, ids, inputs_embeds=x, cache=[KVCache()], _gpu_busy=False, logits_to_keep=1).logits
        assert submits == [1, 4] and mx.array_equal(got_f.view(mx.uint16), want[:, -1:, :].view(mx.uint16)).item(); submits.clear()
        generate._prefill_final_step(fwd, ids, inputs_embeds=x, cache=[KVCache()], _gpu_busy=True, logits_to_keep=1); assert not submits
    with inference._early_prefill_submit():
        tok = inference._INT8_PREFILL_CHECKS.set([])
        try: inference._maybe_submit_prefill(x, 300 << 20)
        finally: inference._INT8_PREFILL_CHECKS.reset(tok)
        assert not submits and inference._PREFILL_SUBMIT_BUDGET.get() is None


@metal_only
def test_merged_last_token_batch_held_int8_and_step_growth(monkeypatch):
    from mlx_vlm.models.cache import ArraysCache, KVCache, RotatingKVCache

    Batch = generate._row_prefill_batch_class(pytest.importorskip("mlx_vlm.generate.ar").PromptProcessingBatch)
    events, marks, broken = [], [], False
    decode_first = lambda b: b.generate(lambda x: mx.argmax(x, axis=-1), lambda *_: False)
    two = lambda: [KVCache(), RotatingKVCache(6)]

    def batch(n, step, row_step=None, caches=two, fail=(), kwargs=None, **options):
        events.clear(), marks.clear()
        lm = _merge_lm(caches, events.append, fail)
        note = lambda p, c: (events.append("checkpoint"), marks.append((p, _snap_cache(c))))
        kwargs = kwargs or {generate._ROW_PREFILL_KEY: generate._RowPrefill(caches(), 0, note, frozenset({n - 1}), step=row_step)}
        embeds = (mx.arange(n * 64, dtype=mx.float32).reshape(1, n, 64) % 97) / 100.0
        return lm, Batch(lm, uids=[0], input_ids=[list(range(n))], max_tokens=[1], inputs_embeds=embeds, prompt_kwargs=kwargs,
                         prefill_step_size=step, **options)

    def passed(checks):
        events.append("read")
        if broken:
            raise RuntimeError("boom")
        return all(mx.all(c).item() for c in checks)

    monkeypatch.setattr(generate, "_qsa_prefill_verified", lambda: True)
    monkeypatch.setattr(inference, "_int8_checks_pass", passed)
    assert batch(10, 12, kwargs={"decoder_input_ids": mx.array([[1]])}, warm_cache=two())[1].needs_processing()
    unrecoverable, whole = batch(10, 6, 6, lambda: [KVCache(), ArraysCache(1)])[1], batch(10, None, 12)[1]
    assert unrecoverable.prompt_step() == 6 and unrecoverable.needs_processing()
    assert whole._unsloth_merge_plan() == (False, None)
    decode_first(whole)
    assert not marks

    def run(n, first, grown, int8, fail=()):
        lm, b = batch(n, first, fail=fail)
        with monkeypatch.context() as m:
            m.setattr(inference, "_INT8_PREFILL_CHECKS", ContextVar("checks", default=int8))
            assert b.prompt_step() == first and ("_unsloth_int8_held" in vars(b)) is int8
            b.prefill_step_size = grown
            while not fail and b.needs_processing():
                b.prompt_step()
            if broken:
                assert not b.needs_processing()
                with pytest.raises(RuntimeError, match="boom"):
                    decode_first(b)
                return b
            out = decode_first(b)
        assert out.model is lm and [p for p, _ in marks] == [n - 1]
        ordered = lambda c: [c._temporal_order(a) if hasattr(c, "_temporal_order") else a for a in c.state]
        return lm.seen_ids, list(events), [out._next_tokens, *(a for c in (*out.prompt_cache, *marks[0][1]) for a in ordered(c))]

    for n, first, grown, fail, order in (
            (10, 5, 8, (), ["fwd", "read", "fwd", "read", "checkpoint"]),
            (12, 4, 5, (1,), ["fwd", "read", "fwd", "fwd", "read", "fwd", "read", "checkpoint"])):
        ids, _, want = run(n, first, grown, False)
        seen, happened, got = run(n, first, grown, True, fail)
        assert happened == order and seen[len(fail):] == ids
        assert all(mx.array_equal(a, b).item() for a, b in zip(got, want, strict=True))

    broken = True
    b = run(10, 5, 8, True, (1,))
    kv, rotating = b.prompt_cache
    assert not marks and "_unsloth_int8_held" not in vars(b) and (b._unsloth_done, b.prefill_step_size, b._inputs_embeds.shape[1]) == (0, 5, 10)
    assert kv.offset == rotating.offset == kv.state[0].shape[2] == 0 and rotating.keys is None
